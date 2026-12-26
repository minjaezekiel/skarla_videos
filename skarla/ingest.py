# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read a video back in: decode it, measure it, and turn it into authoring parameters.

This closes the loop. Everything else in skarla goes intent -> pixels. This goes
pixels -> description: decode any video, break it into shots, measure what makes
it look the way it does (palette, grade, grain, depth of field, camera motion,
cut rhythm), and emit a StyleProfile -- a machine-readable account that an agent
can read, reason about, and feed straight back into a scene.

The profile is not a copy of the video. It is a description of its *look*, in
exactly the parameters skarla authors with, so matching a reference becomes a
measurement task rather than a matter of taste.
"""
from __future__ import annotations
import json, math, os, shutil, subprocess, tempfile
from dataclasses import dataclass, field, asdict
import numpy as np
from PIL import Image, ImageSequence

HERE = os.path.dirname(os.path.abspath(__file__))
GRAB = os.path.join(HERE, "_grab.swift")


# ---- decoding ---------------------------------------------------------------
def _is_pillow_readable(path) -> bool:
    return os.path.splitext(path)[1].lower() in (".gif", ".apng", ".png", ".webp")


def _held_indices(im) -> list:
    """The indices of the frames a player actually holds on.

    An APNG may draw one picture as several sub-frames, each a rectangle of
    what changed, with a delay of zero on all but the last so the group lands
    together. Those zero-delay entries are *steps in drawing a frame*, not
    frames: counting them inflates the frame count and reports a frame rate
    that was never written. skarla's own writer emits them when asked for
    `bands > 1`, and so do other encoders, so this is not special-casing our
    own output.

    If every entry has zero duration -- a still PNG, or a file with no
    timing at all -- they are all kept, because then the zero means "no
    timing given" rather than "no time on screen".
    """
    durs = []
    for fr in ImageSequence.Iterator(im):
        durs.append(float(fr.info.get("duration", 0) or 0))
    held = [i for i, d in enumerate(durs) if d > 0]
    return held if held else list(range(len(durs)))


def probe_container(path) -> dict:
    """Container facts: size, fps, duration, bitrates. Uses whatever is present."""
    path = os.path.abspath(path)
    if _is_pillow_readable(path):
        im = Image.open(path)
        held = _held_indices(im)
        n = len(held)
        total = 0.0
        im.seek(0)
        for i, fr in enumerate(ImageSequence.Iterator(im)):
            total += float(fr.info.get("duration", 0) or 0)
        if total <= 0:
            total = n * 40.0
        dur_ms = total / max(n, 1)
        return {"width": im.width, "height": im.height, "frames": n,
                "fps": round(1000.0 / dur_ms, 3),
                "duration": round(total / 1000.0, 3),
                "source": "pillow", "audio": None, "held": held}
    if shutil.which("ffprobe"):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
             "-show_format", path], capture_output=True, text=True, timeout=60).stdout
        j = json.loads(out)
        v = next((s for s in j["streams"] if s["codec_type"] == "video"), {})
        a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
        num, den = (v.get("r_frame_rate", "24/1").split("/") + ["1"])[:2]
        fps = float(num) / float(den or 1)
        return {"width": int(v.get("width", 0)), "height": int(v.get("height", 0)),
                "fps": round(fps, 3), "duration": round(float(j["format"]["duration"]), 3),
                "codec": v.get("codec_name"), "source": "ffprobe",
                "audio": {"codec": a["codec_name"], "channels": a.get("channels"),
                          "sample_rate": a.get("sample_rate")} if a else None}
    if shutil.which("swift") and os.path.exists(GRAB):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(["swift", GRAB, path, td, "0"],
                               capture_output=True, text=True, timeout=240)
            info = {"source": "avfoundation", "audio": None}
            for line in r.stdout.splitlines():
                if line.startswith("SKARLA_VIDEO"):
                    for kv in line.split()[1:]:
                        k, v = kv.split("=")
                        info[k] = float(v) if k in ("fps",) else int(float(v))
                elif line.startswith("SKARLA_DURATION"):
                    info["duration"] = round(float(line.split()[1]), 3)
                elif line.startswith("SKARLA_AUDIO") and "bitrate" in line:
                    info["audio"] = {"bitrate": int(line.split("=")[1])}
            if "width" in info:
                info["frames"] = int(info.get("duration", 0) * info.get("fps", 0))
                return info
    raise RuntimeError(
        "cannot read this container. Install ffmpeg (`brew install ffmpeg`), or on "
        "macOS ensure `swift` is available, or pass a .gif/.apng/.png which Pillow reads.")


def decode(path, times=None, count=48, scale=1.0):
    """Decode frames at the given times (seconds). Returns (frames, times, info)."""
    path = os.path.abspath(path)
    info = probe_container(path)
    dur = info.get("duration") or 1.0
    if times is None:
        count = max(1, int(count))
        times = [dur * (i + 0.5) / count for i in range(count)]
    times = [float(t) for t in times]

    if info["source"] == "pillow":
        im = Image.open(path)
        fps = info["fps"] or 24
        # `held` maps frame number to the entry that finishes drawing it, so
        # a sub-framed APNG is read as the animation it is rather than as its
        # intermediate states. Iterating is what composites them.
        held = info.get("held") or list(range(info["frames"]))
        idxs = [min(len(held) - 1, max(0, int(round(t * fps)))) for t in times]
        want = {held[i] for i in idxs}
        got = {}
        for i, fr in enumerate(ImageSequence.Iterator(im)):
            if i in want:
                got[i] = fr.convert("RGB").copy()
        out = [got[held[i]] for i in idxs if held[i] in got]
        return _rescale(out, scale), times, info

    if shutil.which("ffmpeg"):
        frames = []
        for t in times:
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", path,
                 "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, timeout=120)
            if r.returncode == 0 and r.stdout:
                import io
                frames.append(Image.open(io.BytesIO(r.stdout)).convert("RGB"))
        return _rescale(frames, scale), times, info

    if shutil.which("swift") and os.path.exists(GRAB):
        td = tempfile.mkdtemp(prefix="skarla_ingest_")
        try:
            tl = ",".join(f"{t:.4f}" for t in times)
            subprocess.run(["swift", GRAB, path, td, tl],
                           capture_output=True, text=True, timeout=1800)
            files = sorted(os.listdir(td))
            frames = [Image.open(os.path.join(td, f)).convert("RGB").copy() for f in files
                      if f.endswith(".png")]
            return _rescale(frames, scale), times, info
        finally:
            shutil.rmtree(td, ignore_errors=True)
    raise RuntimeError("no decoder available")


def _rescale(frames, scale):
    if scale == 1.0 or not frames:
        return frames
    return [f.resize((max(1, int(f.width * scale)), max(1, int(f.height * scale))),
                     Image.LANCZOS) for f in frames]


# ---- measurement primitives -------------------------------------------------
def _luma(a): return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def _laplacian(L):
    k = np.zeros_like(L)
    k[1:-1, 1:-1] = (4 * L[1:-1, 1:-1] - L[:-2, 1:-1] - L[2:, 1:-1]
                     - L[1:-1, :-2] - L[1:-1, 2:])
    return k


def sharpness_map(img, tiles=(8, 8)) -> np.ndarray:
    """Per-tile focus measure. Reveals whether a frame has shallow depth of field."""
    L = _luma(np.asarray(img.convert("RGB"), np.float32))
    lap = _laplacian(L)
    th, tw = tiles
    h, w = L.shape
    out = np.zeros(tiles, np.float32)
    for r in range(th):
        for c in range(tw):
            t = lap[r*h//th:(r+1)*h//th, c*w//tw:(c+1)*w//tw]
            out[r, c] = float(t.var())
    return out


def grain_estimate(img) -> float:
    """High-frequency energy inside the flattest tiles -- i.e. noise, not detail."""
    L = _luma(np.asarray(img.convert("RGB"), np.float32))
    h, w = L.shape
    tiles, flat = [], []
    for r in range(6):
        for c in range(6):
            t = L[r*h//6:(r+1)*h//6, c*w//6:(c+1)*w//6]
            if t.size < 16: continue
            hp = t - np.pad(t, 1, mode="edge")[:-2, 1:-1] * 0.5 \
                   - np.pad(t, 1, mode="edge")[1:-1, :-2] * 0.5
            tiles.append(float(hp.std())); flat.append(float(t.std()))
    if not tiles: return 0.0
    order = np.argsort(flat)[: max(1, len(flat) // 3)]
    return round(float(np.mean([tiles[i] for i in order]) / 255.0), 5)


def vignette_estimate(img) -> float:
    """How much darker the corners are than the centre, 0..1."""
    L = _luma(np.asarray(img.convert("RGB"), np.float32))
    h, w = L.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((x - w/2) / (w/2))**2 + ((y - h/2) / (h/2))**2) / math.sqrt(2)
    inner, outer = L[r < 0.35], L[r > 0.8]
    if inner.size < 10 or outer.size < 10: return 0.0
    mi, mo = float(inner.mean()), float(outer.mean())
    return round(max(0.0, (mi - mo) / max(mi, 1e-6)), 4)


def palette(img, k=6) -> list:
    q = img.convert("RGB").quantize(colors=k, method=Image.MEDIANCUT)
    pal = q.getpalette()[: k * 3]
    counts = np.bincount(np.asarray(q, np.uint8).ravel(), minlength=k)[:k]
    tot = counts.sum() or 1
    order = np.argsort(-counts)
    return [{"hex": "#%02x%02x%02x" % tuple(pal[i*3:i*3+3]),
             "weight": round(float(counts[i] / tot), 4)} for i in order if counts[i] > 0]


def camera_motion(a, b) -> dict:
    """Global translation by FFT phase correlation, plus a zoom guess.

    Phase correlation finds the shift that best aligns two frames, which for a
    locked-off subject is the camera move. Cheap, and robust to brightness.
    """
    A = _luma(np.asarray(a.convert("RGB"), np.float32))
    B = _luma(np.asarray(b.convert("RGB"), np.float32))
    h = min(A.shape[0], B.shape[0]); w = min(A.shape[1], B.shape[1])
    A, B = A[:h, :w], B[:h, :w]
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    FA = np.fft.rfft2(A * win); FB = np.fft.rfft2(B * win)
    R = FA * np.conj(FB)
    R /= np.maximum(np.abs(R), 1e-9)
    corr = np.fft.irfft2(R, s=(h, w))
    peak = np.unravel_index(np.argmax(corr), corr.shape)
    dy = peak[0] - h if peak[0] > h // 2 else peak[0]
    dx = peak[1] - w if peak[1] > w // 2 else peak[1]
    conf = float(corr.max() / (corr.std() + 1e-9))
    # zoom: compare radial energy growth
    za, zb = float(np.abs(np.diff(A, axis=1)).mean()), float(np.abs(np.diff(B, axis=1)).mean())
    return {"dx": int(dx), "dy": int(dy), "confidence": round(conf, 2),
            "detail_delta": round((zb - za) / max(za, 1e-6), 4)}


def shot_boundaries(frames, times, threshold=0.38) -> list:
    """Split into shots by histogram distance between consecutive sampled frames."""
    hists = []
    for f in frames:
        a = np.asarray(f.convert("RGB").resize((64, 64)), np.float32)
        h = np.concatenate([np.histogram(a[..., c], bins=32, range=(0, 255))[0]
                            for c in range(3)]).astype(np.float32)
        hists.append(h / max(h.sum(), 1))
    cuts = [0]
    for i in range(1, len(hists)):
        d = 0.5 * np.sum((hists[i] - hists[i-1])**2 / (hists[i] + hists[i-1] + 1e-9))
        if d > threshold:
            cuts.append(i)
    shots = []
    for j, start in enumerate(cuts):
        end = cuts[j+1] - 1 if j + 1 < len(cuts) else len(frames) - 1
        shots.append({"first_sample": start, "last_sample": end,
                      "t_start": round(times[start], 3), "t_end": round(times[end], 3),
                      "duration": round(times[end] - times[start], 3)})
    return shots


# ---- the profile ------------------------------------------------------------
@dataclass
class StyleProfile:
    source: str = ""
    container: dict = field(default_factory=dict)
    frames_analyzed: int = 0
    shots: list = field(default_factory=list)
    palette: list = field(default_factory=list)
    luma: dict = field(default_factory=dict)
    color: dict = field(default_factory=dict)
    detail: dict = field(default_factory=dict)
    lens: dict = field(default_factory=dict)
    motion: dict = field(default_factory=dict)
    pacing: dict = field(default_factory=dict)

    def to_dict(self): return asdict(self)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return path

    @staticmethod
    def load(path):
        with open(path) as f:
            return StyleProfile(**json.load(f))

    # -- the useful part: turn observation into authoring parameters ----------
    def to_post_params(self) -> dict:
        """Parameters for post.finish() that approximate this video's look."""
        return {
            "tone": "aces",
            "exposure_stops": round(float(np.clip(
                math.log2(max(self.luma.get("mean", 110), 1) / 110.0), -2, 2)), 3),
            "saturation": round(float(np.clip(self.color.get("saturation", 0.3) / 0.3, 0.6, 1.8)), 3),
            "contrast": round(float(np.clip(self.luma.get("contrast", 200) / 200.0, 0.8, 1.35)), 3),
            "temperature": round(float(np.clip(self.color.get("temperature", 0.0), -0.5, 0.5)), 3),
            "vignette_amount": round(float(np.clip(self.lens.get("vignette", 0.2), 0, 0.7)), 3),
            "grain_amount": round(float(np.clip(self.lens.get("grain", 0.01), 0, 0.06)), 4),
            "f_stop": round(float(self.lens.get("f_stop_guess", 4.0)), 2),
            "max_blur": round(float(np.clip(self.lens.get("dof_strength", 0.2) * 24, 0, 20)), 2),
            "bloom_strength": round(float(np.clip(self.luma.get("highlight_fraction", 0.02) * 12, 0, 0.9)), 3),
            "ca": 1.0,
        }

    def summary(self) -> str:
        c = self.container
        out = [f"source      {os.path.basename(self.source)}",
               f"container   {c.get('width')}x{c.get('height')}  {c.get('fps')}fps  "
               f"{c.get('duration')}s  ({c.get('source')})",
               f"analyzed    {self.frames_analyzed} frames, {len(self.shots)} shots detected",
               f"pacing      mean shot {self.pacing.get('mean_shot_s')}s, "
               f"cuts/min {self.pacing.get('cuts_per_min')}",
               f"luma        mean {self.luma.get('mean')}  p5 {self.luma.get('p5')}  "
               f"p95 {self.luma.get('p95')}  contrast {self.luma.get('contrast')}",
               f"colour      saturation {self.color.get('saturation')}  "
               f"temperature {self.color.get('temperature')}  "
               f"unique/frame {self.color.get('unique_colors_mean')}",
               f"detail      edge energy {self.detail.get('edge_energy')}  "
               f"(skarla 2D flat fills score ~0.5)",
               f"lens        dof {self.lens.get('dof_strength')}  "
               f"vignette {self.lens.get('vignette')}  grain {self.lens.get('grain')}",
               f"motion      mean |pan| {self.motion.get('mean_pan_px')}px/sample  "
               f"static frames {self.motion.get('static_fraction')}",
               "palette     " + "  ".join(f"{p['hex']} {p['weight']:.0%}"
                                          for p in self.palette[:6])]
        return "\n".join(out)


def analyze(path, count=36, scale=0.5, verbose=False) -> StyleProfile:
    """Decode a sample of a video and measure everything skarla can author."""
    frames, times, info = decode(path, count=count, scale=scale)
    if not frames:
        raise RuntimeError(f"decoded no frames from {path}")
    n = len(frames)
    times = times[:n]

    arrs = [np.asarray(f, np.float32) for f in frames]
    lums = [_luma(a) for a in arrs]

    allL = np.concatenate([l.ravel() for l in lums])
    sats, uniq, edges = [], [], []
    for a in arrs:
        mx, mn = a.max(2), a.min(2)
        sats.append(float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
        uniq.append(len(np.unique(a.reshape(-1, 3).astype(np.uint8), axis=0)))
    for l in lums:
        edges.append(float((np.abs(np.diff(l, axis=1)).mean()
                            + np.abs(np.diff(l, axis=0)).mean()) / 2))

    rgb_mean = np.stack([a.reshape(-1, 3).mean(0) for a in arrs]).mean(0)
    temp = float((rgb_mean[0] - rgb_mean[2]) / max(rgb_mean.mean(), 1e-6))

    # depth of field: spread of per-tile sharpness within a frame
    dofs, fstops = [], []
    for f in frames[:: max(1, n // 10)]:
        sm = sharpness_map(f)
        s = sm.ravel()
        if s.max() <= 1e-9: continue
        norm = s / s.max()
        dofs.append(float(1.0 - norm.mean()))      # 0 = uniformly sharp, 1 = mostly soft
    dof = float(np.mean(dofs)) if dofs else 0.0
    f_stop = float(np.clip(8.0 - dof * 7.0, 1.2, 11.0))

    grains = [grain_estimate(f) for f in frames[:: max(1, n // 8)]]
    vigs = [vignette_estimate(f) for f in frames[:: max(1, n // 8)]]

    shots = shot_boundaries(frames, times)
    motions = []
    for i in range(1, n):
        if any(s["first_sample"] == i for s in shots):
            continue                                  # skip across cuts
        motions.append(camera_motion(frames[i-1], frames[i]))
    pans = [math.hypot(m["dx"], m["dy"]) for m in motions] or [0.0]

    dur = info.get("duration") or 1.0
    prof = StyleProfile(
        source=os.path.abspath(path),
        container=info,
        frames_analyzed=n,
        shots=shots,
        palette=palette(frames[n // 2], 6),
        luma={"mean": round(float(allL.mean()), 2),
              "p5": round(float(np.percentile(allL, 5)), 2),
              "p50": round(float(np.percentile(allL, 50)), 2),
              "p95": round(float(np.percentile(allL, 95)), 2),
              "contrast": round(float(np.percentile(allL, 99) - np.percentile(allL, 1)), 2),
              "highlight_fraction": round(float((allL > 240).mean()), 5)},
        color={"saturation": round(float(np.mean(sats)), 4),
               "temperature": round(temp, 4),
               "unique_colors_mean": int(np.mean(uniq)),
               "unique_colors_max": int(np.max(uniq))},
        detail={"edge_energy": round(float(np.mean(edges)), 3),
                "edge_energy_max": round(float(np.max(edges)), 3)},
        lens={"dof_strength": round(dof, 4), "f_stop_guess": round(f_stop, 2),
              "vignette": round(float(np.mean(vigs)), 4),
              "grain": round(float(np.mean(grains)), 5)},
        motion={"mean_pan_px": round(float(np.mean(pans)), 2),
                "max_pan_px": round(float(np.max(pans)), 2),
                "static_fraction": round(float(np.mean([p < 1.5 for p in pans])), 3)},
        pacing={"mean_shot_s": round(float(np.mean([s["duration"] for s in shots])), 2)
                if shots else dur,
                "shot_count": len(shots),
                "cuts_per_min": round(len(shots) / max(dur / 60.0, 1e-6), 2)},
    )
    return prof


# ---- from observation to authoring -----------------------------------------
SCAFFOLD = '''"""Scene scaffold generated by `skarla ingest` from:
    {source}

The measured look of that reference is encoded in PALETTE, POST and SHOTS below.
Fill in `content()` with the actual subject matter -- the grade, lens and pacing
are already matched. Check your progress at any time with:

    python3 -m skarla compare {scene_path} --profile {profile_path}
"""
import numpy as np
from skarla import Scene, three as T, post, noise, keys, tween, osc

# Dominant colours of the reference, most used first.
PALETTE = {palette}

# post.finish() parameters measured from the reference.
POST = {post}

# Shot boundaries detected in the reference (seconds). Mean shot {mean_shot}s.
SHOTS = {shots}

W, H = {w}, {h}
scene = Scene(W, H, fps={fps}, duration={duration}, bg=PALETTE[0], name="{name}")


def content(st: T.Stage, t: float):
    """Build the 3D stage for time t. Replace this with the real subject.

    The placeholder below exists so the scaffold runs and can be measured
    immediately -- swap it out, keep the lighting scale.
    """
    st.light(direction=(-0.6, -0.75, -0.4), color=PALETTE[1], intensity=2.2)
    st.light(direction=(0.5, -0.3, 0.6), color=PALETTE[3], intensity=0.6)

    def rock(p, n):
        v = 0.6 + 0.5 * noise.fbm(p[:, 0] * 1.2, p[:, 1] * 1.2, p[:, 2] * 1.2,
                                  octaves=5, seed=2)
        return np.stack([v * 1.05, v * 0.95, v * 0.85], 1)

    st.add(T.terrain(60, 60, 90, 90,
                     height_fn=lambda x, z: noise.fbm(x * 0.12, z * 0.12,
                                                      octaves=5, seed=7) * 4.0 - 3.0),
           T.Material(color=PALETTE[2], specular=0.08, texture=rock))
    st.add(T.uv_sphere(1.2, 28, 16),
           T.Material(color=PALETTE[1], specular=0.4, shininess=48, rim=0.25),
           matrix=T.translation(0, 0.4, 0))


@scene.draw
def draw(c, t, f):
    ang = {cam_speed} * t
    st = T.Stage(camera=T.Camera(position=(np.sin(ang) * 14, 4.5, np.cos(ang) * 14),
                                 target=(0, 0.5, 0), fov={fov}),
                 ambient=PALETTE[4], ground=PALETTE[0], ambient_strength=0.45,
                 background=None, fog=(PALETTE[3], 24.0, 70.0))
    content(st, t)
    rgb, depth = T.render(st, W, H, ss=2)
    focus = float(np.median(depth[np.isfinite(depth)])) if np.isfinite(depth).any() else 18.0
    c.image(post.finish(rgb, depth, focus=focus, seed=f, **POST), 0, 0, W, H)
'''


def to_scaffold(prof: "StyleProfile", name="matched", scene_path="scenes/matched.py",
                profile_path="out/profile.json", max_dim=640) -> str:
    """Generate runnable scene source pre-matched to a profile's look."""
    c = prof.container
    w, h = int(c.get("width", 854)), int(c.get("height", 480))
    if max(w, h) > max_dim:
        s = max_dim / max(w, h)
        w, h = int(w * s) // 2 * 2, int(h * s) // 2 * 2
    pal = [p["hex"] for p in prof.palette] or ["#202020"]
    while len(pal) < 6:
        pal.append(pal[-1])
    pan = prof.motion.get("mean_pan_px", 10)
    return SCAFFOLD.format(
        source=prof.source, palette=repr(pal), post=json.dumps(prof.to_post_params(), indent=4),
        shots=repr([(s["t_start"], s["t_end"]) for s in prof.shots[:12]]),
        mean_shot=prof.pacing.get("mean_shot_s"), w=w, h=h,
        fps=min(30, float(c.get("fps", 24)) or 24),
        duration=round(min(6.0, float(prof.pacing.get("mean_shot_s") or 4.0)), 2),
        name=name, fov=round(float(np.clip(50 - prof.lens.get("dof_strength", 0) * 18, 24, 55)), 1),
        cam_speed=round(float(np.clip(pan / 240.0, 0.02, 0.5)), 3),
        scene_path=scene_path, profile_path=profile_path)


# ---- scoring a candidate against a reference --------------------------------
def measure_frames(frames) -> dict:
    """The same measurements analyze() makes, on any list of PIL frames."""
    arrs = [np.asarray(f.convert("RGB"), np.float32) for f in frames]
    lums = [_luma(a) for a in arrs]
    allL = np.concatenate([l.ravel() for l in lums])
    sats, uniq, edges = [], [], []
    for a in arrs:
        mx, mn = a.max(2), a.min(2)
        sats.append(float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
        uniq.append(len(np.unique(a.reshape(-1, 3).astype(np.uint8), axis=0)))
    for l in lums:
        edges.append(float((np.abs(np.diff(l, axis=1)).mean()
                            + np.abs(np.diff(l, axis=0)).mean()) / 2))
    rgb_mean = np.stack([a.reshape(-1, 3).mean(0) for a in arrs]).mean(0)
    return {
        "luma_mean": round(float(allL.mean()), 2),
        "contrast": round(float(np.percentile(allL, 99) - np.percentile(allL, 1)), 2),
        "saturation": round(float(np.mean(sats)), 4),
        "temperature": round(float((rgb_mean[0] - rgb_mean[2]) / max(rgb_mean.mean(), 1e-6)), 4),
        "unique_colors": int(np.mean(uniq)),
        "edge_energy": round(float(np.mean(edges)), 3),
        "dof_strength": round(float(np.mean([1.0 - (sharpness_map(f).ravel() /
                              max(sharpness_map(f).max(), 1e-9)).mean()
                              for f in frames[:: max(1, len(frames)//4)]])), 4),
        "grain": round(float(np.mean([grain_estimate(f) for f in frames[:: max(1, len(frames)//4)]])), 5),
        "vignette": round(float(np.mean([vignette_estimate(f) for f in frames[:: max(1, len(frames)//4)]])), 4),
    }


# metric -> (reference accessor, tolerance as a fraction, human advice both ways)
_CHECKS = [
    ("luma_mean",     lambda p: p.luma["mean"],              0.18, "raise exposure_stops", "lower exposure_stops"),
    ("contrast",      lambda p: p.luma["contrast"],          0.15, "raise contrast",       "lower contrast"),
    ("saturation",    lambda p: p.color["saturation"],       0.22, "raise saturation",     "lower saturation"),
    ("temperature",   lambda p: p.color["temperature"],      0.40, "raise temperature (warmer)", "lower temperature (cooler)"),
    ("unique_colors", lambda p: p.color["unique_colors_mean"], 0.45, "add shading/texture detail -- more gradation", "scene is busier than the reference"),
    ("edge_energy",   lambda p: p.detail["edge_energy"],     0.40, "add surface texture or geometry", "soften: reduce sharpen_amount or texture frequency"),
    ("dof_strength",  lambda p: p.lens["dof_strength"],      0.30, "open the aperture: lower f_stop", "close the aperture: raise f_stop"),
    ("grain",         lambda p: p.lens["grain"],             0.60, "raise grain_amount",   "lower grain_amount"),
    ("vignette",      lambda p: p.lens["vignette"],          0.50, "raise vignette_amount", "lower vignette_amount"),
]


def compare(frames, prof: "StyleProfile") -> dict:
    """Score rendered frames against a reference profile, with directed advice.

    This is the matching loop: every row is a number an agent can act on, so
    'make it look like the reference' stops being a matter of taste.
    """
    got = measure_frames(frames)
    rows, score = [], 0.0
    for key, acc, tol, up, down in _CHECKS:
        try:
            want = float(acc(prof))
        except Exception:
            continue
        have = float(got[key])
        denom = max(abs(want), 1e-6)
        rel = (have - want) / denom
        ok = abs(rel) <= tol
        score += 1.0 if ok else max(0.0, 1.0 - (abs(rel) - tol) / (tol * 3))
        rows.append({"metric": key, "reference": round(want, 4), "candidate": round(have, 4),
                     "rel_error": round(rel, 3), "ok": ok,
                     "advice": "" if ok else (up if rel < 0 else down)})
    return {"score": round(score / max(len(rows), 1), 4), "metrics": rows, "measured": got}


SCENE_FIXES = {
    "vignette": "measured corner falloff is coming from the scene (fog, light falloff, "
                "dark terrain edges), not the lens -- change the lighting or fog, not vignette_amount",
    "temperature": "the scene's own albedo is off-temperature -- shift the palette or light "
                   "colours rather than the grade",
    "saturation": "base colours are too flat or too vivid -- change the materials",
    "dof_strength": "not enough depth separation in the scene -- move the camera closer or "
                    "spread the subjects in depth so the blur has something to act on",
    "edge_energy": "not enough surface detail -- add procedural texture or finer geometry",
    "unique_colors": "too little tonal gradation -- add shading variation or texture",
}


def format_compare(res: dict) -> str:
    out = [f"match score {res['score']:.1%}  ({sum(1 for m in res['metrics'] if m['ok'])}"
           f"/{len(res['metrics'])} metrics within tolerance)", "",
           f"{'metric':15} {'reference':>12} {'candidate':>12} {'err':>8}  advice"]
    for m in res["metrics"]:
        flag = "ok " if m["ok"] else "   "
        out.append(f"{flag}{m['metric']:12} {m['reference']:12.4f} {m['candidate']:12.4f} "
                   f"{m['rel_error']:+7.1%}  {m['advice']}")
    return "\n".join(out)


# ---- closing the loop automatically ----------------------------------------
def autotune(buffers, prof: "StyleProfile", rounds=8, start=None, verbose=False):
    """Fit post-processing parameters to a reference profile, by measurement.

    `buffers` is a list of (linear_rgb, depth) pairs straight from three.render.
    Because the 3D render is cached, each round only re-runs the post chain --
    milliseconds -- so the fit converges in seconds instead of re-rendering.

    Each parameter is driven by the one metric it dominates, so this is
    proportional control rather than a blind search.
    """
    from . import post as _post

    p = dict(start or prof.to_post_params())
    p.setdefault("tone", "aces")
    best, best_score = dict(p), -1.0
    history = []
    stuck = {}          # metric -> rounds spent pinned at a limit with no gain
    uncontrollable = [] # metrics post-processing cannot fix; the scene must change

    want = {
        "luma_mean": prof.luma["mean"], "contrast": prof.luma["contrast"],
        "saturation": prof.color["saturation"], "temperature": prof.color["temperature"],
        "dof_strength": prof.lens["dof_strength"], "grain": prof.lens["grain"],
        "vignette": prof.lens["vignette"],
    }

    def render(params):
        out = []
        for i, (rgb, depth) in enumerate(buffers):
            focus = float(np.median(depth[np.isfinite(depth)])) \
                if np.isfinite(depth).any() else 10.0
            out.append(_post.finish(rgb, depth, focus=focus, seed=i, **params))
        return out

    for it in range(rounds):
        frames = render(p)
        res = compare(frames, prof)
        history.append(res["score"])
        if res["score"] > best_score:
            best, best_score = dict(p), res["score"]
        if verbose:
            print(f"  round {it}: score {res['score']:.1%}")
        if res["score"] > 0.985:
            break
        g = res["measured"]
        # Controls interact (exposure shifts measured saturation, and so on), so a
        # fixed gain oscillates. Decay it so early rounds move far and later ones
        # settle instead of hunting.
        gain = 1.0 / (1.0 + 0.9 * it)

        # A control pinned at its limit while its metric stays wrong means the
        # mismatch lives in the scene, not the grade. Say so instead of
        # thrashing: measured vignette, for instance, also picks up fog and
        # lighting falloff, which no vignette setting can undo.
        for pname, metric, lo, hi in (("vignette_amount", "vignette", 0.0, 0.85),
                                      ("temperature", "temperature", -0.6, 0.6),
                                      ("saturation", "saturation", 0.0, 3.0),
                                      ("f_stop", "dof_strength", 0.9, 16.0)):
            at_limit = p.get(pname, 0) <= lo + 1e-3 or p.get(pname, 0) >= hi - 1e-3
            wrong = abs(g[metric] - want[metric]) / max(abs(want[metric]), 1e-6) > 0.3
            if at_limit and wrong:
                stuck[metric] = stuck.get(metric, 0) + 1
                if stuck[metric] >= 2 and metric not in uncontrollable:
                    uncontrollable.append(metric)
            else:
                stuck[metric] = 0

        # exposure drives mean luma (log domain)
        p["exposure_stops"] = float(np.clip(
            p.get("exposure_stops", 0) + 0.8 * gain * math.log2(
                max(want["luma_mean"], 1) / max(g["luma_mean"], 1)), -4, 4))
        # each remaining control maps to one metric, damped
        for key, metric, lo, hi in [
            ("contrast", "contrast", 0.6, 1.8),
            ("saturation", "saturation", 0.0, 3.0),
            ("grain_amount", "grain", 0.0, 0.08),
            ("vignette_amount", "vignette", 0.0, 0.85),
        ]:
            have, tgt = g[metric], want[metric.replace("luma_mean", "luma_mean")]
            tgt = want[metric] if metric in want else tgt
            if have > 1e-6 and tgt > 1e-6:
                ratio = float(np.clip(tgt / have, 0.55, 1.8)) ** (0.75 * gain)
                p[key] = float(np.clip(p.get(key, 0.5) * ratio, lo, hi))
            elif tgt > 1e-6:
                p[key] = float(np.clip(max(p.get(key, 0.0), 0.01) * 1.6, lo, hi))
        p["temperature"] = float(np.clip(
            p.get("temperature", 0.0) + 0.9 * gain * (want["temperature"] - g["temperature"]), -0.6, 0.6))
        # aperture drives depth of field
        if want["dof_strength"] > 1e-6 and g["dof_strength"] > 1e-6:
            r = float(np.clip(g["dof_strength"] / want["dof_strength"], 0.5, 2.0)) ** gain
            p["f_stop"] = float(np.clip(p.get("f_stop", 4.0) * r, 0.9, 16.0))
            p["max_blur"] = float(np.clip(p.get("max_blur", 8.0) / max(r, 0.3), 0.0, 26.0))

    return best, best_score, {"history": history, "uncontrollable": uncontrollable}
