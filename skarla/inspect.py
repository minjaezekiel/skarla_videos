# SPDX-License-Identifier: AGPL-3.0-or-later
"""Seeing the output cheaply.

Two tiers, deliberately:
  1. probe()  -- pure text. Catches the common failures (black frames, nothing
                 moving, content off-canvas, clipped edges) for zero vision cost.
  2. sheet()  -- one labelled contact sheet image. A whole shot checked in a
                 single look instead of N frames.
"""
from __future__ import annotations
import math
import numpy as np
from PIL import Image, ImageDraw
from .canvas import load_font


# ---- numeric measurements ---------------------------------------------------
def _lum(arr: np.ndarray) -> np.ndarray:
    return (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2])


def frame_stats(img) -> dict:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    L = _lum(a)
    return {
        "mean_luma": round(float(L.mean()), 2),
        "min_luma": round(float(L.min()), 2),
        "max_luma": round(float(L.max()), 2),
        "contrast": round(float(L.max() - L.min()), 2),
        "unique_colors": int(len(np.unique(a.reshape(-1, 3).astype(np.uint8).view(np.void(3).dtype if False else np.uint8).reshape(-1, 3), axis=0))) if a.size < 4_000_000 else -1,
    }


def content_bbox(img, bg=None, tol=8) -> tuple | None:
    """Bounding box of pixels that differ from the background colour."""
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    if bg is None:
        corners = np.array([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]], dtype=np.int16)
        bgv = np.median(corners, axis=0)
    else:
        from . import color as _c
        bgv = np.array(_c.parse(bg)[:3], dtype=np.int16)
    mask = np.abs(a - bgv).max(axis=2) > tol
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def motion_profile(frames) -> list[float]:
    """Mean absolute luma change between consecutive frames, 0..255."""
    out, prev = [], None
    for img in frames:
        L = _lum(np.asarray(img.convert("RGB"), dtype=np.float32))
        out.append(0.0 if prev is None else round(float(np.abs(L - prev).mean()), 3))
        prev = L
    return out


def dominant_colors(img, n=5) -> list[tuple[str, float]]:
    q = img.convert("RGB").quantize(colors=n, method=Image.MEDIANCUT)
    pal = q.getpalette()[: n * 3]
    counts = np.bincount(np.asarray(q, dtype=np.uint8).ravel(), minlength=n)[:n]
    total = counts.sum() or 1
    order = np.argsort(-counts)
    return [("#%02x%02x%02x" % tuple(pal[i * 3:i * 3 + 3]), round(float(counts[i] / total), 3))
            for i in order if counts[i] > 0]


# ---- the cheap check --------------------------------------------------------
def probe(scene, samples=16, verbose=False) -> dict:
    """Render a sample of frames and report what is likely wrong, as text.

    Run this before spending a vision call. It answers: is anything on screen,
    is anything moving, is it inside the frame, is it clipped, is it too dark.
    """
    n = scene.frame_count
    idx = sorted(set(round(i * (n - 1) / max(1, samples - 1)) for i in range(min(samples, n))))
    imgs = [scene.render_frame(i) for i in idx]

    stats = [frame_stats(im) for im in imgs]
    boxes = [content_bbox(im, bg=scene.bg) for im in imgs]
    motion = motion_profile(imgs)

    W, H = scene.width, scene.height
    issues, notes = [], []

    blank = [idx[i] for i, b in enumerate(boxes) if b is None]
    if len(blank) == len(idx):
        issues.append("EVERY sampled frame is empty - nothing is drawn, or everything matches the background colour")
    elif blank:
        notes.append(f"empty frames at indices {blank}")

    moving = [m for m in motion[1:]]
    if moving and max(moving) < 0.05:
        issues.append(f"no motion detected across {n} frames (max inter-frame delta {max(moving):.4f}) - the draw function may ignore t")

    dark = [idx[i] for i, s in enumerate(stats) if s["mean_luma"] < 3]
    if len(dark) == len(idx):
        issues.append("every sampled frame is essentially black (mean luma < 3)")

    flat = [idx[i] for i, s in enumerate(stats) if s["contrast"] < 6]
    if len(flat) == len(idx):
        issues.append("every sampled frame is flat (max-min luma < 6) - likely a solid fill")

    clipped, outside = [], []
    for i, b in enumerate(boxes):
        if b is None: continue
        x0, y0, x1, y1 = b
        touching = (x0 <= 0) + (y0 <= 0) + (x1 >= W) + (y1 >= H)
        if touching >= 3:
            clipped.append(idx[i])
        if x1 - x0 < 2 or y1 - y0 < 2:
            outside.append(idx[i])
    if len(clipped) == len([b for b in boxes if b]) and clipped:
        notes.append("content fills or exceeds the frame on 3+ edges every sample (full-bleed background, or genuinely clipped)")
    if outside:
        notes.append(f"near-degenerate content bbox at {outside}")

    frozen = []
    for i in range(1, len(motion)):
        if motion[i] == 0.0:
            frozen.append((idx[i - 1], idx[i]))
    if frozen and len(frozen) > len(idx) * 0.6:
        notes.append(f"{len(frozen)}/{len(idx)-1} sampled transitions are pixel-identical")

    report = {
        "scene": scene.info(),
        "ok": not issues,
        "issues": issues,
        "notes": notes,
        "sampled_frames": idx,
        "motion": {"max": max(moving) if moving else 0.0,
                   "mean": round(sum(moving) / len(moving), 4) if moving else 0.0,
                   "profile": motion},
        "luma": {"mean": round(sum(s["mean_luma"] for s in stats) / len(stats), 2),
                 "min": min(s["min_luma"] for s in stats),
                 "max": max(s["max_luma"] for s in stats)},
        "content_bbox_first": boxes[0],
        "content_bbox_mid": boxes[len(boxes) // 2],
        "palette_mid": dominant_colors(imgs[len(imgs) // 2], 5),
    }
    if verbose:
        report["per_frame"] = [{"i": idx[i], **stats[i], "bbox": boxes[i]} for i in range(len(idx))]
    return report


def format_probe(r: dict) -> str:
    """Render a probe dict as compact text for a terminal or an agent to read."""
    s = r["scene"]
    out = [f"scene '{s['name']}'  {s['width']}x{s['height']}  {s['fps']}fps  "
           f"{s['duration']}s  {s['frames']} frames",
           f"verdict: {'OK' if r['ok'] else 'PROBLEMS FOUND'}"]
    for i in r["issues"]: out.append(f"  ! {i}")
    for nn in r["notes"]: out.append(f"  - {nn}")
    m = r["motion"]
    out.append(f"motion: mean {m['mean']}  max {m['max']}")
    l = r["luma"]
    out.append(f"luma:   mean {l['mean']}  range {l['min']}..{l['max']}")
    out.append(f"bbox:   first {r['content_bbox_first']}  mid {r['content_bbox_mid']}")
    out.append("palette: " + ", ".join(f"{c} {p:.0%}" for c, p in r["palette_mid"]))
    out.append("sampled: " + " ".join(str(i) for i in r["sampled_frames"]))
    return "\n".join(out)


# ---- the one vision call ----------------------------------------------------
def sheet(scene, count=12, cols=4, scale=None, label=True, pad=6,
          bg="#15181f", fg="#9aa4b2", indices=None) -> Image.Image:
    """A labelled contact sheet: the whole shot as one image."""
    n = scene.frame_count
    if indices is None:
        count = max(1, min(count, n))
        indices = sorted(set(round(i * (n - 1) / max(1, count - 1)) for i in range(count))) \
            if count > 1 else [0]
    imgs = [scene.render_frame(i) for i in indices]

    if scale is None:
        target = 280
        scale = min(1.0, target / max(1, scene.width))
    tw = max(1, int(scene.width * scale)); th = max(1, int(scene.height * scale))
    if scale != 1.0:
        imgs = [im.resize((tw, th), Image.LANCZOS) for im in imgs]

    cols = max(1, min(cols, len(imgs)))
    rows = math.ceil(len(imgs) / cols)
    lab = 16 if label else 0
    head = 22 if label else 0
    W = cols * tw + pad * (cols + 1)
    H = head + rows * (th + lab) + pad * (rows + 1)

    out = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(out)
    f = load_font("mono", 11)
    fh = load_font("mono-bold", 12)

    if label:
        s = scene.info()
        d.text((pad, 6), f"{s['name']}  {s['width']}x{s['height']}  {s['fps']}fps  "
                         f"{s['duration']}s  {s['frames']}f  (showing {len(imgs)})",
               font=fh, fill="#dfe6ef")

    for k, im in enumerate(imgs):
        r, c = divmod(k, cols)
        x = pad + c * (tw + pad)
        y = head + pad + r * (th + lab + pad)
        out.paste(im, (x, y))
        d.rectangle([x - 1, y - 1, x + tw, y + th], outline="#2a2f3a")
        if label:
            i = indices[k]
            d.text((x + 1, y + th + 2), f"#{i}  t={i / scene.fps:.3f}s", font=f, fill=fg)
    return out


def strip(scene, count=8, **kw) -> Image.Image:
    """Contact sheet in a single row -- good for reading timing at a glance."""
    return sheet(scene, count=count, cols=count, **kw)


def diff(a, b, amplify=4.0, mode="heat") -> Image.Image:
    """Visualise what changed between two frames."""
    x = np.asarray(a.convert("RGB"), dtype=np.float32)
    y = np.asarray(b.convert("RGB"), dtype=np.float32)
    dd = np.abs(x - y).mean(axis=2) * amplify
    dd = np.clip(dd, 0, 255)
    if mode == "gray":
        return Image.fromarray(dd.astype("uint8"), "L").convert("RGB")
    u = dd / 255.0
    rgb = np.stack([np.clip(u * 2.2, 0, 1), np.clip(u * 1.4 - 0.15, 0, 1),
                    np.clip(u * 0.9 - 0.4, 0, 1)], axis=2)
    return Image.fromarray((rgb * 255).astype("uint8"), "RGB")


def motion_chart(scene, width=None, height=70, samples=None) -> Image.Image:
    """Bar chart of inter-frame change over the whole scene -- spot dead air."""
    n = scene.frame_count
    idx = list(range(n)) if samples is None else \
        sorted(set(round(i * (n - 1) / max(1, samples - 1)) for i in range(samples)))
    prof = motion_profile(scene.render_frame(i) for i in idx)
    W = width or max(240, len(prof) * 4)
    img = Image.new("RGB", (W, height), "#15181f")
    d = ImageDraw.Draw(img)
    mx = max(prof) or 1.0
    bw = W / len(prof)
    for i, v in enumerate(prof):
        h = int((v / mx) * (height - 18))
        d.rectangle([i * bw, height - 14 - h, (i + 1) * bw - 1, height - 14],
                    fill="#5ec8f2" if v > 0 else "#3a3f4b")
    d.text((3, height - 13), f"inter-frame delta  max {mx:.2f}  frames {len(prof)}",
           font=load_font("mono", 10), fill="#9aa4b2")
    return img


# ---- hearing cheaply --------------------------------------------------------
# The same two tiers as the picture: numbers first, one look only if needed.

def _k_weight(a: np.ndarray, sr: int) -> np.ndarray:
    """Rough K-weighting (shelf + highpass) for a loudness estimate."""
    spec = np.fft.rfft(a)
    f = np.fft.rfftfreq(len(a), 1.0 / sr)
    w = np.ones_like(f)
    w *= 1.0 / (1.0 + (60.0 / np.maximum(f, 1e-6)) ** 2)      # highpass ~60 Hz
    w *= 1.0 + 1.6 / (1.0 + ((f - 3500.0) / 2600.0) ** 2)     # presence shelf
    return np.fft.irfft(spec * w, n=len(a))


def loudness(clip) -> dict:
    """Loudness and dynamics of a Clip, in the terms a mix is judged by."""
    a = clip.s.mean(axis=1).astype(np.float64)
    if a.size == 0:
        return {"error": "empty clip"}
    peak = float(np.abs(clip.s).max())
    rms = float(np.sqrt((a ** 2).mean()))
    k = _k_weight(a, clip.sample_rate)
    kr = float(np.sqrt((k ** 2).mean()))
    win = max(1, int(0.4 * clip.sample_rate))
    frames = [a[i:i + win] for i in range(0, max(1, len(a) - win), win)]
    short = [float(np.sqrt((f ** 2).mean())) for f in frames if f.size]
    db = lambda v: round(20 * math.log10(v), 2) if v > 1e-9 else -99.0
    return {
        "peak_dbfs": db(peak), "rms_dbfs": db(rms),
        "lufs_approx": round(-0.691 + 20 * math.log10(max(kr, 1e-9)), 2),
        "crest_factor_db": round(db(peak) - db(rms), 2),
        "dynamic_range_db": round(db(max(short) if short else rms)
                                  - db(min(short) if short else rms), 2),
        "clipping": bool(peak >= 0.999),
        "dc_offset": round(float(a.mean()), 5),
        "silent_fraction": round(float((np.abs(a) < 1e-4).mean()), 4),
    }


def probe_audio(clip, target_lufs=-16.0) -> dict:
    """Text diagnostics for sound, the counterpart of probe() for picture."""
    L = loudness(clip)
    issues, notes = [], []
    if clip.n == 0:
        return {"ok": False, "issues": ["clip is empty"], "notes": [], "loudness": L}
    if L["peak_dbfs"] < -40:
        issues.append(f"almost silent (peak {L['peak_dbfs']} dBFS)")
    if L["clipping"]:
        issues.append("digital clipping: samples are hitting full scale")
    if L["silent_fraction"] > 0.6:
        notes.append(f"{L['silent_fraction']:.0%} of the clip is silence")
    if abs(L["dc_offset"]) > 0.01:
        issues.append(f"DC offset {L['dc_offset']} -- the waveform is not centred")
    off = L["lufs_approx"] - target_lufs
    if abs(off) > 3:
        notes.append(f"loudness {L['lufs_approx']} LUFS is {off:+.1f} from the "
                     f"{target_lufs} target; apply .db({-off:+.1f})")
    if L["crest_factor_db"] < 5:
        notes.append("very low crest factor -- over-compressed or square-ish")
    if clip.channels == 2:
        d = float(np.abs(clip.s[:, 0] - clip.s[:, 1]).mean())
        if d < 1e-6:
            notes.append("stereo file carries identical channels (mono in disguise)")
    return {"ok": not issues, "issues": issues, "notes": notes,
            "loudness": L, "duration": round(clip.duration, 3),
            "channels": clip.channels, "sample_rate": clip.sample_rate}


def format_probe_audio(r: dict) -> str:
    L = r.get("loudness", {})
    out = [f"audio  {r.get('duration')}s  {r.get('channels')}ch  {r.get('sample_rate')}Hz",
           f"verdict: {'OK' if r.get('ok') else 'PROBLEMS FOUND'}"]
    for i in r.get("issues", []): out.append(f"  ! {i}")
    for n in r.get("notes", []):  out.append(f"  - {n}")
    out.append(f"peak {L.get('peak_dbfs')} dBFS   rms {L.get('rms_dbfs')} dBFS   "
               f"~{L.get('lufs_approx')} LUFS")
    out.append(f"crest {L.get('crest_factor_db')} dB   dynamics "
               f"{L.get('dynamic_range_db')} dB   silence {L.get('silent_fraction')}")
    return "\n".join(out)


def spectrogram(clip, width=760, height=240, fft=1024, hop=None, floor_db=-80.0):
    """STFT magnitude as an image -- the contact sheet for sound.

    One look tells you what a waveform cannot: where the energy sits, whether a
    voice is present, whether the top end is missing, where the silences are.
    """
    a = clip.s.mean(axis=1).astype(np.float32)
    if a.size < fft:
        a = np.pad(a, (0, fft - a.size))
    hop = hop or max(1, (len(a) - fft) // max(1, width - 1))
    win = np.hanning(fft).astype(np.float32)
    cols = []
    for i in range(0, len(a) - fft + 1, hop):
        cols.append(np.abs(np.fft.rfft(a[i:i + fft] * win)))
        if len(cols) >= width:
            break
    if not cols:
        cols = [np.zeros(fft // 2 + 1, np.float32)]
    S = np.stack(cols, axis=1)
    db = 20 * np.log10(np.maximum(S, 1e-9))
    db = np.clip((db - floor_db) / (-floor_db), 0, 1)

    # Log frequency axis: speech lives in the bottom few kHz.
    nb = db.shape[0]
    freqs = np.fft.rfftfreq(fft, 1.0 / clip.sample_rate)
    lo, hi = 40.0, min(clip.sample_rate / 2, 16000.0)
    targets = np.geomspace(lo, hi, height)
    idx = np.clip(np.searchsorted(freqs, targets), 0, nb - 1)
    img = db[idx][::-1]

    u = img
    rgb = np.stack([np.clip(u * 2.4 - 0.25, 0, 1),
                    np.clip(u * 1.7 - 0.45, 0, 1),
                    np.clip(u * 2.0 - 0.05, 0, 1) * 0.85 + u * 0.15], axis=2)
    im = Image.fromarray((rgb * 255).astype("uint8"), "RGB")
    if im.width != width:
        im = im.resize((width, height), Image.BILINEAR)
    return im


def waveform(clip, width=760, height=110, bg="#15181f", fg="#5ec8f2"):
    a = clip.s.mean(axis=1)
    img = Image.new("RGB", (width, height), bg)
    d = ImageDraw.Draw(img)
    if a.size:
        step = max(1, len(a) // width)
        mid = height / 2
        for x in range(min(width, len(a) // step)):
            seg = a[x * step:(x + 1) * step]
            if seg.size == 0: continue
            lo, hi = float(seg.min()), float(seg.max())
            d.line([(x, mid - hi * mid * 0.95), (x, mid - lo * mid * 0.95)], fill=fg)
    d.line([(0, height / 2), (width, height / 2)], fill="#2a3346")
    return img


def audio_sheet(clip, label="", width=760, narration=None):
    """Waveform + spectrogram + numbers in one image: the audio contact sheet."""
    wf = waveform(clip, width, 100)
    sp = spectrogram(clip, width, 220)
    pad, head = 6, 20
    foot = 46 + (16 if narration else 0)
    out = Image.new("RGB", (width + pad * 2, head + 100 + 220 + foot + pad * 4), "#15181f")
    d = ImageDraw.Draw(out)
    fh = load_font("mono-bold", 12); f = load_font("mono", 11)
    L = loudness(clip)
    d.text((pad, 4), f"{label or 'audio'}  {clip.duration:.2f}s  {clip.channels}ch  "
                     f"{clip.sample_rate}Hz", font=fh, fill="#dfe6ef")
    out.paste(wf, (pad, head))
    out.paste(sp, (pad, head + 100 + pad))
    y = head + 100 + 220 + pad * 2
    d.text((pad, y), f"peak {L['peak_dbfs']} dBFS   rms {L['rms_dbfs']} dBFS   "
                     f"~{L['lufs_approx']} LUFS   crest {L['crest_factor_db']} dB",
           font=f, fill="#9aa4b2")
    d.text((pad, y + 14), f"spectrogram 40 Hz - {min(clip.sample_rate//2, 16000)} Hz (log)   "
                          f"clipping: {L['clipping']}   silence {L['silent_fraction']:.0%}",
           font=f, fill="#6b7686")
    if narration is not None:
        d.text((pad, y + 30), "words: " + "  ".join(
            f"{w['word']}@{w['start']:.2f}" for w in narration.words[:9]),
            font=f, fill="#6b7686")
    return out
