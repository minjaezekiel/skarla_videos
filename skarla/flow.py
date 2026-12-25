# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dense optical flow, frame interpolation, and a temporal-coherence figure.

Three things come out of knowing where every pixel went between two frames,
and all three matter here:

**Render fewer frames.** A frame is the expensive thing in this toolkit. Render
at 12fps and interpolate to 24 or 48 and you have halved or quartered the bill
for anything whose motion is smooth, which is most motion.

**Retiming.** Slow motion, speed ramps and time remapping are staples of
advertising and were simply unavailable: without flow you can only repeat or
drop frames, which judders.

**A number for flicker.** Temporal incoherence is the characteristic failure
of generated video and the thing this architecture avoids by construction --
a frame is a pure function of `t`, so there is nothing to flicker. That claim
deserves a measurement rather than an assertion, and `stability()` provides
one: the share of frame-to-frame change that motion explains.

The method is pyramidal Lucas-Kanade. Flow is estimated on a coarse version
of the pair, upsampled, used to warp one frame toward the other, and the
residual re-estimated -- which is what lets a differential method, valid only
for motion of about a pixel, track motion of fifty.

Convention, fixed once and used everywhere: `flow(a, b)` returns `uv` such
that pixel `x` of `a` corresponds to pixel `x + uv(x)` of `b`. So
`warp(b, uv)` reconstructs `a`.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from ._imageops import bilinear, gaussian, remap
from .image2motion import _box

__all__ = ["flow", "warp", "consistency", "interpolate", "retime",
           "stability", "endpoint_error", "flow_image", "in_frame"]


def _gray(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        a = img.astype(np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        return a.mean(axis=2) if a.ndim == 3 else a
    if isinstance(img, (str, bytes)):
        img = Image.open(img)
    return np.asarray(img.convert("L"), np.float32) / 255.0


def _rgb(img) -> np.ndarray:
    if isinstance(img, np.ndarray):
        a = img.astype(np.float32)
        if a.max() > 1.5:
            a = a / 255.0
        return np.dstack([a] * 3) if a.ndim == 2 else a
    if isinstance(img, (str, bytes)):
        img = Image.open(img)
    return np.asarray(img.convert("RGB"), np.float32) / 255.0


def _grad(g: np.ndarray):
    """Spatial derivatives by the Scharr 3x3 pair, on a replicated border.

    Scharr rather than Sobel: it is the kernel of this size with the smallest
    angular error, and flow is a direction as much as a magnitude.
    """
    p = np.pad(g, 1, mode="edge")
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w_, _, e_ = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    gx = (3 * ne + 10 * e_ + 3 * se) - (3 * nw + 10 * w_ + 3 * sw)
    gy = (3 * sw + 10 * s + 3 * se) - (3 * nw + 10 * n + 3 * ne)
    return (gx / 32.0).astype(np.float32), (gy / 32.0).astype(np.float32)


_MED9_NET = ((1, 2), (4, 5), (7, 8), (0, 1), (3, 4), (6, 7), (1, 2), (4, 5),
             (7, 8), (0, 3), (5, 8), (4, 7), (3, 6), (1, 4), (2, 5), (4, 7),
             (4, 2), (6, 4), (4, 2))


def _median3(a: np.ndarray) -> np.ndarray:
    """3x3 median, by sorting network rather than a general partition.

    Lucas-Kanade produces isolated wild vectors wherever the 2x2 system is
    nearly singular. Left alone they survive the upsample to the next pyramid
    level and poison their whole neighbourhood, so each iteration ends with
    this -- which made it half the total cost when it went through np.median.
    Nineteen compare-exchanges put the median of nine in place 4, and that is
    all that is wanted; sorting the rest is work thrown away.
    """
    p = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    h, w = a.shape
    v = [p[i:i + h, j:j + w].copy() for i in range(3) for j in range(3)]
    for i, j in _MED9_NET:
        lo = np.minimum(v[i], v[j])
        hi = np.maximum(v[i], v[j])
        v[i], v[j] = lo, hi
    return v[4].astype(np.float32)


def _warp_gray(g: np.ndarray, uv: np.ndarray) -> np.ndarray:
    H, W = g.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return remap(g, xx + uv[..., 0], yy + uv[..., 1])


def _level_flow(a, b, uv, window, iters, min_eig):
    """Refine `uv` at one pyramid level by iterated Lucas-Kanade."""
    r = max(1, window // 2)
    ix, iy = _grad(a)
    # The structure tensor depends only on `a`, so it is built once per level
    # rather than once per iteration.
    axx, ayy, axy = _box(ix * ix, r), _box(iy * iy, r), _box(ix * iy, r)
    det = axx * ayy - axy * axy
    tr = axx + ayy
    # Smallest eigenvalue of a 2x2 symmetric matrix: where it is tiny the
    # window has structure in at most one direction and the normal equations
    # cannot be inverted -- the aperture problem, stated numerically.
    disc = np.sqrt(np.maximum(tr * tr - 4.0 * det, 0.0))
    eig = 0.5 * (tr - disc)
    ok = eig > min_eig
    # np.where evaluates both branches, so writing 1/det inside it still
    # divides by every tiny determinant and overflows before the choice is
    # made. `where=` on the ufunc skips those elements instead of masking
    # them afterwards.
    inv = np.zeros_like(det)
    np.divide(1.0, det, out=inv, where=np.abs(det) > 1e-12)

    for _ in range(iters):
        bw = _warp_gray(b, uv)
        it = (bw - a).astype(np.float32)
        bx, by = _box(ix * it, r), _box(iy * it, r)
        du = -(ayy * bx - axy * by) * inv
        dv = -(axx * by - axy * bx) * inv
        step = np.stack([du, dv], axis=-1).astype(np.float32)
        step[~ok] = 0.0
        # A differential step is only trustworthy while it is small; clamping
        # is what keeps one bad window from throwing the field across the frame.
        np.clip(step, -1.5, 1.5, out=step)
        uv = uv + step
        uv = np.stack([_median3(uv[..., 0]), _median3(uv[..., 1])], axis=-1)
    return uv


def flow(a, b, levels: int = 4, window: int = 15, iters: int = 4,
         min_eig: float = 1e-5, smooth: float = 1.0) -> np.ndarray:
    """Dense flow from `a` to `b`: `a(x)` corresponds to `b(x + uv(x))`.

    Returns an (H, W, 2) float32 field in pixels, `[..., 0]` horizontal.
    """
    ga, gb = _gray(a), _gray(b)
    if ga.shape != gb.shape:
        raise ValueError(f"frames differ in size: {ga.shape} vs {gb.shape}")
    H, W = ga.shape
    levels = max(1, min(int(levels),
                        int(np.floor(np.log2(max(min(H, W), 2)))) ))
    pa, pb = [ga], [gb]
    for _ in range(levels - 1):
        pa.append(bilinear(gaussian(pa[-1], smooth),
                           max(1, pa[-1].shape[1] // 2),
                           max(1, pa[-1].shape[0] // 2)))
        pb.append(bilinear(gaussian(pb[-1], smooth),
                           max(1, pb[-1].shape[1] // 2),
                           max(1, pb[-1].shape[0] // 2)))
    uv = np.zeros(pa[-1].shape + (2,), np.float32)
    for lv in range(levels - 1, -1, -1):
        la, lb = pa[lv], pb[lv]
        if uv.shape[:2] != la.shape:
            sy = la.shape[0] / uv.shape[0]
            sx = la.shape[1] / uv.shape[1]
            uv = np.dstack([bilinear(uv[..., 0], la.shape[1], la.shape[0]) * sx,
                            bilinear(uv[..., 1], la.shape[1], la.shape[0]) * sy])
        uv = _level_flow(la, lb, uv, window, iters, min_eig)
    return uv.astype(np.float32)


def warp(img, uv: np.ndarray) -> np.ndarray:
    """Sample `img` at `x + uv(x)`. With `uv = flow(a, b)`, warping `b` gives `a`."""
    a = _rgb(img)
    H, W = a.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return remap(a, xx + uv[..., 0], yy + uv[..., 1])


def in_frame(uv: np.ndarray) -> np.ndarray:
    """Which pixels have a correspondence at all.

    When the scene shifts, a band at the edge of `a` moved in from outside the
    frame and simply has no counterpart in `b`. Its flow is not wrong, it is
    undefined, and no method recovers it. Measuring there measures the border
    rather than the method, so callers should mask it out -- for an 8px shift
    it is the difference between a mean error of 1.02px and 0.21px.
    """
    H, W = uv.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    tx, ty = xx + uv[..., 0], yy + uv[..., 1]
    return (tx >= 0) & (tx <= W - 1) & (ty >= 0) & (ty <= H - 1)


def endpoint_error(uv: np.ndarray, truth: np.ndarray, border: int = 8,
                   mask: np.ndarray | None = None) -> dict:
    """Average and worst endpoint error against a known field, in pixels.

    The border is excluded: every differential method is wrong at the edge,
    where the window hangs off the image, and including it measures the
    boundary rather than the method.
    """
    sl = slice(border, -border or None)
    d = uv[sl, sl] - truth[sl, sl]
    e = np.sqrt((d ** 2).sum(axis=-1))
    if mask is not None:
        m = mask[sl, sl]
        if m.any():
            e = e[m]
    return {"mean": float(e.mean()), "p95": float(np.percentile(e, 95)),
            "max": float(e.max()), "pixels": int(e.size)}


def consistency(f_ab: np.ndarray, f_ba: np.ndarray) -> np.ndarray:
    """Forward-backward disagreement, in pixels, per pixel.

    Follow the flow from `a` to `b` and back again; if you do not land where
    you started, that pixel is occluded in one of the two frames or its flow
    is wrong. Either way it should not be trusted when blending, and this is
    the standard way to find out without knowing the scene.
    """
    H, W = f_ab.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bx = remap(f_ba[..., 0], xx + f_ab[..., 0], yy + f_ab[..., 1])
    by = remap(f_ba[..., 1], xx + f_ab[..., 0], yy + f_ab[..., 1])
    return np.sqrt((f_ab[..., 0] + bx) ** 2 + (f_ab[..., 1] + by) ** 2)


def interpolate(a, b, t: float = 0.5, f_ab=None, f_ba=None,
                occl: float = 1.5, **kw) -> Image.Image:
    """Synthesise the frame at time `t` between `a` (t=0) and `b` (t=1).

    Both ends are warped toward `t` and blended. Where the two flows disagree
    -- an occlusion -- the blend leans on whichever frame can actually see the
    pixel, instead of averaging a surface with the thing in front of it, which
    is what produces the torn halo around a moving edge.
    """
    t = float(t)
    ra, rb = _rgb(a), _rgb(b)
    if t <= 0.0:
        return Image.fromarray((np.clip(ra, 0, 1) * 255).astype(np.uint8))
    if t >= 1.0:
        return Image.fromarray((np.clip(rb, 0, 1) * 255).astype(np.uint8))
    if f_ab is None:
        f_ab = flow(ra, rb, **kw)
    if f_ba is None:
        f_ba = flow(rb, ra, **kw)

    H, W = ra.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Linear motion between the two instants: a pixel at x in the intermediate
    # frame came from x - t*F in a and goes to x + (1-t)*F in b.
    from_a = remap(ra, xx - t * f_ab[..., 0], yy - t * f_ab[..., 1])
    from_b = remap(rb, xx + (1.0 - t) * f_ab[..., 0],
                   yy + (1.0 - t) * f_ab[..., 1])

    c = consistency(f_ab, f_ba)
    trust = np.clip(1.0 - (c / max(occl, 1e-6)), 0.0, 1.0)[..., None]
    blend = (1.0 - t) * from_a + t * from_b
    # Where the flows disagree, prefer the nearer frame in time over a blend.
    fallback = from_a if t < 0.5 else from_b
    out = trust * blend + (1.0 - trust) * fallback
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def retime(frames, factor: int = 2, loop: bool = False, **kw) -> list:
    """Raise a sequence's frame rate by an integer factor.

    Render at 12fps and call this with factor=2 for 24, or 4 for 48. Flow is
    computed once per adjacent pair and reused for every intermediate frame
    of that pair, which is where nearly all the saving is.
    """
    fs = [_rgb(f) for f in frames]
    if len(fs) < 2 or factor < 2:
        return [Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8))
                for f in fs]
    out = []
    pairs = list(zip(fs, fs[1:])) + ([(fs[-1], fs[0])] if loop else [])
    for a, b in pairs:
        f_ab = flow(a, b, **kw)
        f_ba = flow(b, a, **kw)
        out.append(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)))
        for i in range(1, factor):
            out.append(interpolate(a, b, i / factor, f_ab=f_ab, f_ba=f_ba))
    if not loop:
        out.append(Image.fromarray((np.clip(fs[-1], 0, 1) * 255).astype(np.uint8)))
    return out


def stability(frames, border: int = 8, **kw) -> dict:
    """How much of the frame-to-frame change is explained by motion.

    Temporal incoherence is the characteristic failure of generated video, and
    "ours does not flicker" is worth a number. Raw difference between
    consecutive frames conflates two things: the scene moving, which is
    wanted, and the scene *changing*, which is flicker. Warping one frame onto
    the next by the measured flow removes the first, and whatever is left is
    the second.

    `explained` near 1 means the sequence moves coherently. A low value with a
    high `raw` means pixels are changing in ways motion cannot account for.
    """
    fs = [_gray(f) for f in frames]
    if len(fs) < 2:
        return {"frames": len(fs), "raw": 0.0, "residual": 0.0,
                "explained": 1.0, "verdict": "a single frame cannot flicker"}
    raws, res = [], []
    sl = slice(border, -border or None)
    for a, b in zip(fs, fs[1:]):
        uv = flow(a, b, **kw)
        bw = _warp_gray(b, uv)
        raws.append(float(np.abs(b[sl, sl] - a[sl, sl]).mean()))
        res.append(float(np.abs(bw[sl, sl] - a[sl, sl]).mean()))
    raw, rsd = float(np.mean(raws)), float(np.mean(res))
    expl = 1.0 if raw < 1e-6 else float(np.clip(1.0 - rsd / raw, 0.0, 1.0))
    verdict = ("static" if raw < 1e-4 else
               "coherent motion" if expl > 0.6 else
               "partly explained by motion" if expl > 0.3 else
               "change is not motion: flicker, noise or a cut")
    return {"frames": len(fs), "raw": round(raw, 6), "residual": round(rsd, 6),
            "explained": round(expl, 4), "verdict": verdict,
            "per_pair_raw": [round(x, 6) for x in raws],
            "per_pair_residual": [round(x, 6) for x in res]}


def flow_image(uv: np.ndarray, max_mag: float | None = None) -> Image.Image:
    """The field as a picture: hue is direction, saturation is speed.

    The standard colour wheel, so a field can be checked at a glance before
    spending a vision call on it.
    """
    from .color import hsl
    mag = np.sqrt((uv ** 2).sum(axis=-1))
    m = float(max_mag or max(np.percentile(mag, 99), 1e-6))
    ang = (np.arctan2(uv[..., 1], uv[..., 0]) + np.pi) / (2 * np.pi)
    s = np.clip(mag / m, 0, 1)
    H, W = mag.shape
    out = np.zeros((H, W, 3), np.float32)
    # Vectorised HSV->RGB with V=1, S=s, H=ang.
    h6 = ang * 6.0
    i = np.floor(h6).astype(np.int32) % 6
    f = h6 - np.floor(h6)
    p, q, tt = 1 - s, 1 - s * f, 1 - s * (1 - f)
    one = np.ones_like(s)
    r = np.choose(i, [one, q, p, p, tt, one])
    g = np.choose(i, [tt, one, one, q, p, p])
    b = np.choose(i, [p, p, tt, one, one, q])
    out[..., 0], out[..., 1], out[..., 2] = r, g, b
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
