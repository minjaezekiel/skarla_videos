# SPDX-License-Identifier: AGPL-3.0-or-later
"""Encode preflight: what will the codec do to this, before you encode it.

The expensive loop in video work is render -> encode -> look -> discover the
gradient banded or the red titles smeared -> fix -> render again. Almost
everything that goes wrong in that loop is predictable from the frames alone,
because the damage comes from three well-understood places:

  chroma subsampling   4:2:0 throws away three quarters of the colour
                       resolution. Saturated edges with little luma contrast --
                       red on black, blue on grey -- are carried almost
                       entirely by chroma, so they are what smears.
  8-bit quantisation   a gradient that changes by less than one code value
                       over several pixels has nowhere to put the in-between,
                       so it bands. Grain is the standard cure: it dithers the
                       quantiser.
  rate starvation      how many bits a codec needs is driven by how much
                       detail there is (spatial) and how much of it changes
                       (temporal).

The last two are measured here with **ITU-T P.910** spatial and temporal
information -- SI is the standard deviation of the Sobel-filtered luma, TI the
standard deviation of successive frame differences. Those are the published
definitions used for codec test-set design, not something invented here.

This runs on the frames you already rendered and costs milliseconds, which is
the point: it is a measurement, not a vision call and not an encode.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

try:
    import cv2 as _cv2
except Exception:                                    # pragma: no cover
    _cv2 = None

# Rec.709 luma coefficients, the ones HD video actually uses.
KR, KB = 0.2126, 0.0722
KG = 1.0 - KR - KB

SCHEMES = {"4:4:4": (1, 1), "4:2:2": (2, 1), "4:2:0": (2, 2), "4:1:1": (4, 1)}


def _arr(img) -> np.ndarray:
    a = img if isinstance(img, np.ndarray) else np.asarray(img.convert("RGB"))
    return a.astype(np.float32)


def to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 full-range Y'CbCr from 0..255 R'G'B'."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = KR * r + KG * g + KB * b
    cb = (b - y) / (2 * (1 - KB)) + 128.0
    cr = (r - y) / (2 * (1 - KR)) + 128.0
    return np.stack([y, cb, cr], axis=2)


def from_ycbcr(ycc: np.ndarray) -> np.ndarray:
    y, cb, cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    r = y + 2 * (1 - KR) * cr
    b = y + 2 * (1 - KB) * cb
    g = (y - KR * r - KB * b) / KG
    return np.stack([r, g, b], axis=2)


def _down_up(ch: np.ndarray, fx: int, fy: int) -> np.ndarray:
    """Average over the subsampling block, then put it back -- what 4:2:0 does."""
    if fx == 1 and fy == 1:
        return ch
    h, w = ch.shape
    ph, pw = (-h) % fy, (-w) % fx
    p = np.pad(ch, ((0, ph), (0, pw)), mode="edge")
    small = p.reshape(p.shape[0] // fy, fy, p.shape[1] // fx, fx).mean((1, 3))
    up = np.repeat(np.repeat(small, fy, axis=0), fx, axis=1)
    return up[:h, :w]


def chroma_loss(img, scheme="4:2:0") -> dict:
    """What subsampling the chroma planes will cost this frame.

    Round-trips the frame through the subsampling and measures the error. The
    telling number is not the mean -- it is how much of the frame moves by more
    than a few code values, and where.
    """
    fx, fy = SCHEMES.get(scheme, SCHEMES["4:2:0"])
    a = _arr(img)
    ycc = to_ycbcr(a)
    ycc2 = ycc.copy()
    ycc2[..., 1] = _down_up(ycc[..., 1], fx, fy)
    ycc2[..., 2] = _down_up(ycc[..., 2], fx, fy)
    back = np.clip(from_ycbcr(ycc2), 0, 255)
    err = np.abs(back - a).max(axis=2)
    h, w = err.shape
    ty, tx = max(1, h // 16), max(1, w // 16)
    tiles = err[:ty * 16, :tx * 16].reshape(16, ty, 16, tx).mean((1, 3))
    worst = np.unravel_index(int(np.argmax(tiles)), tiles.shape)
    return {
        "scheme": scheme,
        "mean_error": round(float(err.mean()), 3),
        "p99_error": round(float(np.percentile(err, 99)), 2),
        "max_error": round(float(err.max()), 2),
        "pixels_over_8": round(float((err > 8).mean()), 5),
        "worst_tile": [int(worst[1]), int(worst[0])],   # x, y in a 16x16 grid
        "worst_tile_error": round(float(tiles[worst]), 2),
    }


def banding_risk(img, flat_threshold=2.0) -> dict:
    """How much of the frame is a gradient too shallow for 8 bits to hold.

    A ramp that climbs less than one code value per pixel has to step, and the
    step is visible in smooth areas like skies and vignettes. The fix is not
    more bits, it is dither: a little grain breaks the contour.
    """
    a = _arr(img)
    y = (KR * a[..., 0] + KG * a[..., 1] + KB * a[..., 2])
    if _cv2 is not None:
        gx = _cv2.Sobel(y, _cv2.CV_32F, 1, 0, ksize=3)
        gy = _cv2.Sobel(y, _cv2.CV_32F, 0, 1, ksize=3)
    else:
        gx = np.gradient(y, axis=1) * 4
        gy = np.gradient(y, axis=0) * 4
    grad = np.hypot(gx, gy) / 4.0                    # back to code values / pixel
    smooth = grad < flat_threshold
    ramp = smooth & (grad > 0.02)                    # shallow, but not dead flat
    frac = float(ramp.mean())
    k = max(3, min(y.shape) // 64)
    local_var = _local_std(y, k)
    quiet = float(((local_var < 1.2) & ramp).mean())
    return {
        "smooth_fraction": round(float(smooth.mean()), 4),
        "shallow_ramp_fraction": round(frac, 4),
        "undithered_ramp_fraction": round(quiet, 4),
        "risk": ("high" if quiet > 0.12 else "moderate" if quiet > 0.04 else "low"),
    }


def _local_std(y: np.ndarray, k: int) -> np.ndarray:
    if _cv2 is not None:
        m = _cv2.blur(y, (k, k))
        m2 = _cv2.blur(y * y, (k, k))
    else:
        from .image2motion import _box
        m, m2 = _box(y, k // 2), _box(y * y, k // 2)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def spatial_information(img) -> float:
    """ITU-T P.910 SI: the standard deviation of the Sobel-filtered luma."""
    a = _arr(img)
    y = KR * a[..., 0] + KG * a[..., 1] + KB * a[..., 2]
    if _cv2 is not None:
        gx = _cv2.Sobel(y, _cv2.CV_32F, 1, 0, ksize=3)
        gy = _cv2.Sobel(y, _cv2.CV_32F, 0, 1, ksize=3)
    else:
        gx = np.gradient(y, axis=1) * 4
        gy = np.gradient(y, axis=0) * 4
    return float(np.hypot(gx, gy)[1:-1, 1:-1].std())


def temporal_information(frames) -> float:
    """ITU-T P.910 TI: the standard deviation of successive frame differences."""
    lum = []
    for f in frames:
        a = _arr(f)
        lum.append(KR * a[..., 0] + KG * a[..., 1] + KB * a[..., 2])
    if len(lum) < 2:
        return 0.0
    return float(max((lum[i] - lum[i - 1]).std() for i in range(1, len(lum))))


def bitrate_advice(width, height, fps, si, ti, bitrate_kbps=None) -> dict:
    """Is the rate enough for this much detail and this much movement?

    The thresholds below are the familiar bits-per-pixel-per-frame bands for
    H.264 at normal quality; the SI/TI weighting is a heuristic on top of them,
    not a published model, and is labelled as such. It is meant to catch "you
    are about to encode a grainy handheld 4K shot at 2 Mbps", which it does.
    """
    px = max(width * height * fps, 1)
    need_bpp = 0.035 * (max(si, 1.0) / 45.0) ** 0.55 * (max(ti, 0.5) / 18.0) ** 0.35
    need_bpp = float(np.clip(need_bpp, 0.012, 0.35))
    need_kbps = need_bpp * px / 1000.0
    out = {"si": round(si, 2), "ti": round(ti, 2),
           "suggested_bitrate_kbps": int(round(need_kbps)),
           "suggested_bpp": round(need_bpp, 5)}
    if bitrate_kbps:
        have = bitrate_kbps * 1000.0 / px
        out["given_bitrate_kbps"] = bitrate_kbps
        out["given_bpp"] = round(have, 5)
        out["headroom"] = round(have / need_bpp, 2)
        out["verdict"] = ("starved" if have < need_bpp * 0.6 else
                          "tight" if have < need_bpp else
                          "comfortable" if have < need_bpp * 2.5 else "generous")
    return out


def preflight(frames, fps=24, bitrate_kbps=None, scheme="4:2:0",
              sample=8) -> dict:
    """Measure a shot for everything an encoder is about to do to it."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    idx = (list(range(len(frames))) if len(frames) <= sample else
           [int(round(i * (len(frames) - 1) / (sample - 1))) for i in range(sample)])
    picks = [frames[i] for i in idx]
    w, h = (picks[0].size if isinstance(picks[0], Image.Image)
            else (picks[0].shape[1], picks[0].shape[0]))

    cl = [chroma_loss(f, scheme) for f in picks]
    bl = [banding_risk(f) for f in picks]
    si = max(spatial_information(f) for f in picks)
    ti = temporal_information(frames if len(frames) <= 32 else picks)
    worst_c = max(cl, key=lambda d: d["p99_error"])
    worst_b = max(bl, key=lambda d: d["undithered_ramp_fraction"])

    notes = []
    if worst_c["p99_error"] > 24:
        notes.append(
            f"{scheme} will visibly smear colour: 1% of pixels move by more than "
            f"{worst_c['p99_error']:.0f}/255. This is saturated detail carried by "
            f"chroma -- red or blue edges with little luma contrast. Raise the luma "
            f"contrast of those edges, desaturate them slightly, or encode 4:2:2.")
    elif worst_c["p99_error"] > 10:
        notes.append(f"{scheme} costs some colour detail (p99 "
                     f"{worst_c['p99_error']:.0f}/255); acceptable for most content.")
    if worst_b["risk"] == "high":
        notes.append(
            f"{worst_b['undithered_ramp_fraction']:.0%} of the frame is a shallow, "
            f"undithered gradient -- it will band. Add grain around 0.004-0.010 "
            f"(camera ISO does this for free), or render and encode 10-bit.")
    elif worst_b["risk"] == "moderate":
        notes.append("some shallow gradients; a little grain would insure against "
                     "banding at low rates.")
    rate = bitrate_advice(w, h, fps, si, ti, bitrate_kbps)
    if rate.get("verdict") in ("starved", "tight"):
        notes.append(
            f"the rate is {rate['verdict']}: {rate['given_bitrate_kbps']} kbps is "
            f"{rate['headroom']:.2f}x what this much detail (SI {si:.0f}) and "
            f"movement (TI {ti:.0f}) wants. Suggested "
            f"{rate['suggested_bitrate_kbps']} kbps.")
    if not notes:
        notes.append("nothing to flag: chroma, gradients and rate all look safe.")

    return {"size": [w, h], "fps": fps, "frames": len(frames), "sampled": idx,
            "chroma": worst_c, "banding": worst_b, "rate": rate, "notes": notes}


def format_preflight(d: dict) -> str:
    r = d["rate"]
    lines = [
        f"encode preflight  {d['size'][0]}x{d['size'][1]}  {d['fps']}fps  "
        f"{d['frames']} frames",
        f"  chroma {d['chroma']['scheme']}  mean {d['chroma']['mean_error']}  "
        f"p99 {d['chroma']['p99_error']}  max {d['chroma']['max_error']}  "
        f"({d['chroma']['pixels_over_8']:.2%} of pixels move >8)",
        f"  banding risk {d['banding']['risk']}  "
        f"undithered ramp {d['banding']['undithered_ramp_fraction']:.1%}",
        f"  complexity  SI {r['si']}  TI {r['ti']}  "
        f"suggests {r['suggested_bitrate_kbps']} kbps ({r['suggested_bpp']} bpp)",
    ]
    if "verdict" in r:
        lines.append(f"  given {r['given_bitrate_kbps']} kbps -> {r['verdict']} "
                     f"({r['headroom']:.2f}x headroom)")
    lines += ["  - " + n for n in d["notes"]]
    return "\n".join(lines)
