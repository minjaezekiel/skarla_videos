# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure a real voice from a recording, and match synthesis to it.

Intended for your own voice, recorded with your consent. Analysing a recording
gives pitch, range, cadence, pause structure and timbre as numbers; those drive
the choice of synthesis voice and rate so generated narration carries your
delivery rather than a default one.

Nothing here clones a voice. It measures one and fits the closest available
synthesiser to it. On macOS the consented route to your actual voice is
Personal Voice (System Settings > Accessibility > Personal Voice), which you
train yourself and which then appears to `say` like any other voice -- so it
works with `skarla.voice.narrate` and all the timing machinery unchanged.
"""
from __future__ import annotations
import math, wave
import numpy as np

from .audio import Clip, SR


def load_wav(path) -> Clip:
    with wave.open(str(path), "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    a = np.frombuffer(raw, dtype={1: np.uint8, 2: "<i2", 4: "<i4"}[sw]).astype(np.float32)
    a = (a - 128) / 128.0 if sw == 1 else a / float(2 ** (8 * sw - 1))
    return Clip(a.reshape(-1, ch), sr)


# ---- pitch ------------------------------------------------------------------
def f0_track(clip: Clip, fmin=60.0, fmax=400.0, hop=0.010, win=0.040) -> np.ndarray:
    """Per-frame fundamental frequency by autocorrelation. NaN where unvoiced.

    Autocorrelation is the honest choice here: it is robust on a plain recording
    and needs no training data, which matters when the whole point is to measure
    rather than to model.
    """
    a = clip.s.mean(axis=1).astype(np.float32)
    sr = clip.sample_rate
    nw, nh = int(win * sr), int(hop * sr)
    lo, hi = int(sr / fmax), int(sr / fmin)
    out = []
    for i in range(0, max(0, len(a) - nw), nh):
        seg = a[i:i + nw]
        seg = seg - seg.mean()
        e = float(np.sqrt((seg ** 2).mean()))
        if e < 0.006:
            out.append(np.nan); continue
        ac = np.correlate(seg, seg, mode="full")[nw - 1:]
        ac0 = ac[0] or 1e-9
        band = ac[lo:hi]
        if band.size == 0:
            out.append(np.nan); continue
        k = int(np.argmax(band)) + lo
        if ac[k] / ac0 < 0.3:            # too weak to call voiced
            out.append(np.nan); continue
        out.append(sr / k)
    f = np.array(out, np.float32)

    # Autocorrelation picks the wrong octave now and then, which inflates any
    # range statistic. A median filter over voiced frames removes the spikes
    # without smearing real intonation.
    v = ~np.isnan(f)
    if v.sum() > 5:
        idx = np.nonzero(v)[0]
        vals = f[idx]
        med = np.median(vals)
        vals = np.where(vals > med * 1.7, vals / 2.0, vals)   # octave up
        vals = np.where(vals < med / 1.7, vals * 2.0, vals)   # octave down
        k = 5
        pad = np.pad(vals, (k // 2, k // 2), mode="edge")
        vals = np.array([np.median(pad[i:i + k]) for i in range(len(vals))], np.float32)
        f[idx] = vals
    return f


def spectral(clip: Clip, n_fft=2048) -> dict:
    """Timbre descriptors: centroid, rolloff, and the first three spectral peaks."""
    a = clip.s.mean(axis=1).astype(np.float32)
    sr = clip.sample_rate
    if len(a) < n_fft:
        a = np.pad(a, (0, n_fft - len(a)))
    win = np.hanning(n_fft).astype(np.float32)
    acc = np.zeros(n_fft // 2 + 1, np.float32)
    cnt = 0
    for i in range(0, len(a) - n_fft, n_fft // 2):
        seg = a[i:i + n_fft]
        if float(np.abs(seg).max()) < 0.01:
            continue
        acc += np.abs(np.fft.rfft(seg * win)); cnt += 1
    if cnt == 0:
        return {"centroid": 0.0, "rolloff85": 0.0, "peaks": []}
    acc /= cnt
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    tot = acc.sum() or 1e-9
    centroid = float((acc * freqs).sum() / tot)
    cum = np.cumsum(acc) / tot
    rolloff = float(freqs[int(np.searchsorted(cum, 0.85))])
    # smooth, then take peaks under 4 kHz as rough formant locations
    k = 9
    sm = np.convolve(acc, np.ones(k, np.float32) / k, mode="same")
    band = sm[(freqs > 200) & (freqs < 4000)]
    bf = freqs[(freqs > 200) & (freqs < 4000)]
    peaks = []
    for i in range(2, len(band) - 2):
        if band[i] > band[i-1] and band[i] > band[i+1] and band[i] > band.mean() * 1.25:
            peaks.append((float(bf[i]), float(band[i])))
    peaks.sort(key=lambda p: -p[1])
    return {"centroid": round(centroid, 1), "rolloff85": round(rolloff, 1),
            "peaks": [round(p[0], 1) for p in sorted(peaks[:3], key=lambda p: p[0])]}


def cadence(clip: Clip, hop=0.010, thresh=0.02) -> dict:
    """Speech rhythm: voiced fraction, pause count and length, segment lengths."""
    a = np.abs(clip.s.mean(axis=1))
    sr = clip.sample_rate
    nh = max(1, int(hop * sr))
    env = np.array([float(a[i:i + nh].max()) for i in range(0, len(a) - nh, nh)], np.float32)
    if env.size == 0:
        return {}
    loud = env > max(thresh, float(env.max()) * 0.10)
    runs, cur, val = [], 0, loud[0] if loud.size else False
    for v in loud:
        if v == val: cur += 1
        else: runs.append((val, cur)); val, cur = v, 1
    runs.append((val, cur))
    speech = [c * hop for v, c in runs if v]
    pause = [c * hop for v, c in runs if not v and c * hop > 0.12]
    return {"voiced_fraction": round(float(loud.mean()), 3),
            "segments": len(speech),
            "mean_segment_s": round(float(np.mean(speech)), 3) if speech else 0.0,
            "pauses": len(pause),
            "mean_pause_s": round(float(np.mean(pause)), 3) if pause else 0.0,
            "approx_syllables_per_s": round(len(speech) / max(clip.duration, 1e-6), 2)}


def profile(path_or_clip) -> dict:
    """Everything measurable about a voice recording, as plain numbers."""
    clip = path_or_clip if isinstance(path_or_clip, Clip) else load_wav(path_or_clip)
    f0 = f0_track(clip)
    v = f0[~np.isnan(f0)]
    from .inspect import loudness
    p = {
        "duration": round(clip.duration, 3),
        "sample_rate": clip.sample_rate,
        "f0_median_hz": round(float(np.median(v)), 1) if v.size else None,
        "f0_p10_hz": round(float(np.percentile(v, 10)), 1) if v.size else None,
        "f0_p90_hz": round(float(np.percentile(v, 90)), 1) if v.size else None,
        # p25-p75 is the robust spread: p10-p90 still catches tracker outliers.
        "f0_range_semitones": round(float(12 * np.log2(np.percentile(v, 75) /
                                    max(np.percentile(v, 25), 1e-6))), 2) if v.size else None,
        "voiced_fraction_pitch": round(float((~np.isnan(f0)).mean()), 3),
        **cadence(clip),
        "timbre": spectral(clip),
        "loudness": loudness(clip),
    }
    hz = p["f0_median_hz"] or 0
    p["pitch_class"] = ("very low" if hz and hz < 95 else "low" if hz and hz < 130 else
                        "mid" if hz and hz < 180 else "high" if hz else "unknown")
    return p


def format_profile(p: dict) -> str:
    t = p.get("timbre", {})
    return "\n".join([
        f"duration        {p.get('duration')}s @ {p.get('sample_rate')} Hz",
        f"pitch           median {p.get('f0_median_hz')} Hz ({p.get('pitch_class')}), "
        f"p10-p90 {p.get('f0_p10_hz')}-{p.get('f0_p90_hz')} Hz, "
        f"range {p.get('f0_range_semitones')} semitones",
        f"cadence         {p.get('approx_syllables_per_s')} segments/s, "
        f"{p.get('pauses')} pauses averaging {p.get('mean_pause_s')}s, "
        f"voiced {p.get('voiced_fraction')}",
        f"timbre          centroid {t.get('centroid')} Hz, 85% rolloff "
        f"{t.get('rolloff85')} Hz, peaks {t.get('peaks')}",
        f"level           {p.get('loudness', {}).get('lufs_approx')} LUFS, "
        f"peak {p.get('loudness', {}).get('peak_dbfs')} dBFS",
    ])


# ---- fitting synthesis to the measurement -----------------------------------
def match_voice(target: dict, phrase="The quick brown fox jumps over the lazy dog.",
                lang="en", candidates=None, rates=(160, 190, 220), verbose=False) -> list:
    """Try installed voices, measure each, and rank by distance to the target.

    This is the same measure-don't-guess loop used for picture: synthesise a
    candidate, measure it with the identical code that measured the reference,
    and score. No listening required.
    """
    from . import voice as V
    if not V.available():
        raise RuntimeError("system speech synthesis unavailable")
    names = candidates or [v["name"] for v in V.voices(lang)]
    tf0 = target.get("f0_median_hz") or 120.0
    tcen = (target.get("timbre") or {}).get("centroid") or 1500.0
    trate = target.get("approx_syllables_per_s") or 3.0

    rows = []
    for name in names:
        for r in rates:
            try:
                c = V.speak(phrase, voice=name, rate=r)
            except Exception:
                continue
            pr = profile(c)
            f0 = pr.get("f0_median_hz")
            cen = (pr.get("timbre") or {}).get("centroid") or 0.0
            rt = pr.get("approx_syllables_per_s") or 0.0
            if not f0:
                continue
            d_pitch = abs(12 * math.log2(f0 / tf0))              # semitones
            d_timbre = abs(cen - tcen) / max(tcen, 1e-6)
            d_rate = abs(rt - trate) / max(trate, 1e-6)
            score = d_pitch / 6.0 + d_timbre * 1.2 + d_rate * 1.0
            rows.append({"voice": name, "rate": r, "f0_hz": f0,
                         "centroid": round(cen, 1), "segments_per_s": rt,
                         "pitch_err_semitones": round(d_pitch, 2),
                         "score": round(score, 4)})
            if verbose:
                print(f"  {name:16} r={r}  f0={f0:6.1f}  score={score:.3f}")
    rows.sort(key=lambda x: x["score"])
    return rows


# ---- getting a sample out of a video ----------------------------------------
def extract_audio(video, out_wav=None, start=0.0, duration=0.0) -> Clip:
    """Pull a video's audio track out to WAV. Uses ffmpeg if present, else
    AVFoundation on macOS -- so a reference voice can come straight from
    footage with no extra install."""
    import os, shutil, subprocess, tempfile
    video = os.path.abspath(video)
    out_wav = out_wav or os.path.join(tempfile.mkdtemp(), "audio.wav")
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)) or ".", exist_ok=True)

    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-v", "error", "-y"]
        if start: cmd += ["-ss", str(start)]
        cmd += ["-i", video]
        if duration: cmd += ["-t", str(duration)]
        cmd += ["-vn", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", out_wav]
        subprocess.run(cmd, check=True, capture_output=True, timeout=900)
        return load_wav(out_wav)

    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_audio_grab.swift")
    if shutil.which("swift") and os.path.exists(helper):
        r = subprocess.run(["swift", helper, video, out_wav, str(start), str(duration)],
                           capture_output=True, text=True, timeout=1800)
        if not os.path.exists(out_wav):
            raise RuntimeError(f"audio extraction failed: {r.stdout}{r.stderr}")
        return load_wav(out_wav)
    raise RuntimeError("need ffmpeg or macOS swift to extract audio from video")


# ---- fitting prosody, not just picking a voice ------------------------------
def say_prosody(text, voice=None, pbas=None, pmod=None, rate=None, volm=None,
                sample_rate=SR):
    """Synthesise with explicit prosody using the engine's embedded commands.

    `say` accepts [[pbas n]] pitch base, [[pmod n]] pitch modulation,
    [[rate n]] words per minute and [[volm x]] volume inline. These are the
    knobs that turn a default read into one that matches a measured delivery.
    """
    from . import voice as V
    pre = ""
    if pbas is not None: pre += f"[[pbas {int(round(pbas))}]] "
    if pmod is not None: pre += f"[[pmod {int(round(pmod))}]] "
    if volm is not None: pre += f"[[volm {float(volm):.2f}]] "
    return V.speak(pre + str(text), voice=voice,
                   rate=int(round(rate)) if rate else None, sample_rate=sample_rate)


def fit_prosody(target: dict, text, voice=None, rounds=6, verbose=False) -> dict:
    """Fit pitch, pitch range and rate to a measured reference, by measurement.

    Exactly the loop used for the picture grade: synthesise, measure with the
    same code that measured the reference, correct, repeat. Each control is
    driven by the one statistic it dominates, with a decaying step so it settles
    instead of oscillating.
    """
    tf0 = target.get("f0_median_hz") or 120.0
    trange = target.get("f0_range_semitones") or 8.0
    trate = target.get("approx_syllables_per_s") or 3.2

    p = {"pbas": 50.0, "pmod": 50.0, "rate": 180.0}
    best, best_err, hist = dict(p), 1e9, []

    for it in range(rounds):
        clip = say_prosody(text, voice=voice, **p)
        got = profile(clip)
        f0 = got.get("f0_median_hz") or tf0
        rng = got.get("f0_range_semitones") or trange
        rt = got.get("approx_syllables_per_s") or trate

        e_pitch = abs(12 * math.log2(max(f0, 1e-6) / tf0))
        e_range = abs(rng - trange) / max(trange, 1e-6)
        e_rate = abs(rt - trate) / max(trate, 1e-6)
        err = e_pitch / 6.0 + e_range * 0.6 + e_rate
        hist.append(round(err, 4))
        if err < best_err:
            best, best_err = dict(p), err
        if verbose:
            print(f"  round {it}: f0 {f0:.1f}/{tf0:.1f}Hz  range {rng:.1f}/{trange:.1f}st  "
                  f"rate {rt:.2f}/{trate:.2f}  err {err:.3f}")
        if err < 0.08:
            break

        gain = 1.0 / (1.0 + 0.8 * it)
        # pbas maps roughly monotonically to pitch; correct in semitone space
        p["pbas"] = float(np.clip(p["pbas"] + gain * 9.0 *
                                  (12 * math.log2(tf0 / max(f0, 1e-6))), 1, 99))
        p["pmod"] = float(np.clip(p["pmod"] * (1 + gain * np.clip(
            trange / max(rng, 1e-6) - 1, -0.6, 0.9)), 0, 100))
        p["rate"] = float(np.clip(p["rate"] * (1 + gain * np.clip(
            trate / max(rt, 1e-6) - 1, -0.45, 0.6)), 90, 330))

    return {"params": best, "error": round(best_err, 4), "history": hist,
            "voice": voice}


def clone_delivery(target: dict, text, lang="en", top_k=3, rounds=5,
                   candidates=None, verbose=False) -> dict:
    """Reproduce a measured delivery: choose the closest base voice, then fit.

    Prosody controls cannot move a voice outside its own register -- pushing
    pitch down on a naturally high voice just pins the control at its limit.
    So the voice is chosen by measurement first and only then fine-tuned, and
    any control still pinned at the end is reported rather than hidden.
    """
    ranked = match_voice(target, lang=lang, rates=(170,), candidates=candidates)
    if not ranked:
        raise RuntimeError("no candidate voices available")
    results = []
    for cand in ranked[:top_k]:
        fit = fit_prosody(target, text, voice=cand["voice"], rounds=rounds, verbose=verbose)
        clip = say_prosody(text, voice=cand["voice"], **fit["params"])
        got = profile(clip)
        pinned = []
        pp = fit["params"]
        if pp["pbas"] <= 1.5:   pinned.append("pitch floor: this voice cannot go lower")
        if pp["pbas"] >= 98.5:  pinned.append("pitch ceiling: this voice cannot go higher")
        if pp["rate"] <= 92:    pinned.append("rate floor")
        if pp["rate"] >= 328:   pinned.append("rate ceiling")
        results.append({"voice": cand["voice"], "params": pp, "error": fit["error"],
                        "measured": {k: got.get(k) for k in
                                     ("f0_median_hz", "f0_range_semitones",
                                      "approx_syllables_per_s")},
                        "saturated": pinned, "clip": clip})
    results.sort(key=lambda r: r["error"])
    return {"best": results[0], "all": results,
            "target": {k: target.get(k) for k in
                       ("f0_median_hz", "f0_range_semitones", "approx_syllables_per_s")}}
