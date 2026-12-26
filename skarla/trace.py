# SPDX-License-Identifier: AGPL-3.0-or-later
"""Bitmap to vector: a picture in, editable shapes out.

The other direction from [`vector.py`](VECTOR.md). A frame, a logo somebody
sent as a PNG, a still from footage -- turned into paths that can be scaled,
recoloured, animated and written back out as SVG.

    from skarla import trace

    d = trace.trace("logo.png", colors=6)
    print(d.report())
    d.save_svg("logo.svg")
    d.render(scale=4).save("logo@4x.png")

Four steps, each one measurable on its own:

1. **Quantise** to a small palette, so there are regions at all.
2. **Follow the boundary** of each region exactly, along pixel edges. The
   polygon this produces encloses precisely the pixels it came from --
   asserted, not hoped for -- so nothing is lost before anything is
   approximated.
3. **Simplify** with Ramer-Douglas-Peucker, which is where the point count
   collapses and the first real error enters.
4. **Fit cubics** to what is left, by Schneider's least-squares method with
   reparameterisation, so a traced curve is a curve rather than a polygon
   wearing one.

Steps 3 and 4 are the lossy ones and both are driven by one number,
`tolerance`, in pixels. `report()` states the error actually achieved rather
than the error asked for.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .vector import Drawing, Matrix, Path, Shape

__all__ = ["trace", "quantize", "contours", "simplify", "fit_path",
           "trace_mask", "Region"]


# ---------------------------------------------------------------------------
# 1. quantise
# ---------------------------------------------------------------------------
def quantize(img, colors: int = 8, seed: int = 0, iters: int = 12):
    """Reduce to `colors` colours. Returns `(labels, palette)`.

    k-means in RGB, started from the image's own extremes rather than at
    random, so the result is deterministic and the palette actually spans
    the picture. Started randomly, a logo of three flat colours would
    sometimes come back with two of its centres inside the same blob and a
    whole colour missing.
    """
    from PIL import Image
    if isinstance(img, (str, bytes, os.PathLike)):
        img = Image.open(os.path.expanduser(str(img)))
    a = np.asarray(img.convert("RGB"), np.float32) / 255.0
    h, w = a.shape[:2]
    px = a.reshape(-1, 3)
    k = max(1, min(int(colors), len(np.unique(px, axis=0))))

    # k-means++ seeding, but with the first centre pinned to the mean so the
    # whole thing is deterministic for a given image and seed.
    rng = np.random.default_rng(seed)
    cen = [px.mean(axis=0)]
    d2 = ((px - cen[0]) ** 2).sum(1)
    for _ in range(k - 1):
        tot = float(d2.sum())
        if tot <= 1e-12:
            cen.append(px[int(rng.integers(len(px)))])
        else:
            cen.append(px[int(np.searchsorted(np.cumsum(d2),
                                              rng.random() * tot))])
        d2 = np.minimum(d2, ((px - cen[-1]) ** 2).sum(1))
    cen = np.asarray(cen, np.float32)

    lab = np.zeros(len(px), np.int32)
    for _ in range(int(iters)):
        d = ((px[:, None, :] - cen[None, :, :]) ** 2).sum(2) \
            if len(px) * k < 4_000_000 else None
        if d is None:
            d = np.empty((len(px), k), np.float32)
            for j in range(k):
                d[:, j] = ((px - cen[j]) ** 2).sum(1)
        new = d.argmin(1).astype(np.int32)
        if np.array_equal(new, lab):
            break
        lab = new
        for j in range(k):
            m = lab == j
            if m.any():
                cen[j] = px[m].mean(axis=0)
    return lab.reshape(h, w), cen


# ---------------------------------------------------------------------------
# 2. follow the boundary, exactly
# ---------------------------------------------------------------------------
def contours(mask) -> list:
    """Every closed boundary of a binary mask, as arrays of corner points.

    The boundary of a set of pixels is a set of unit edges, each between an
    inside pixel and an outside one. Each is emitted with the interior on a
    consistent side and then chained into loops, so the polygons come back
    **exact**: the area they enclose equals the number of pixels in the
    mask, to the last pixel. That is the invariant worth having at this
    stage, because everything after it is an approximation and there is no
    way to tell a good approximation from a bad one if the thing being
    approximated was already wrong.

    Loops come back wound so an outer boundary is positive and a hole is
    negative under the same signed-area measure, which is what lets a
    region with counters be one path with the nonzero rule.
    """
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    p = np.zeros((m.shape[0] + 2, m.shape[1] + 2), bool)
    p[1:-1, 1:-1] = m
    ys, xs = np.nonzero(p)
    edges = {}

    def add(a, b):
        edges.setdefault(a, []).append(b)

    up = ~p[ys - 1, xs]
    dn = ~p[ys + 1, xs]
    lf = ~p[ys, xs - 1]
    rt = ~p[ys, xs + 1]
    # Interior on the left of travel: top edge runs right, right edge runs
    # down, bottom runs left, left runs up. In screen coordinates (y down)
    # that walks an outer boundary clockwise, which the signed area below
    # calls positive.
    for yy, xx in zip(ys[up], xs[up]):
        add((xx, yy), (xx + 1, yy))
    for yy, xx in zip(ys[rt], xs[rt]):
        add((xx + 1, yy), (xx + 1, yy + 1))
    for yy, xx in zip(ys[dn], xs[dn]):
        add((xx + 1, yy + 1), (xx, yy + 1))
    for yy, xx in zip(ys[lf], xs[lf]):
        add((xx, yy + 1), (xx, yy))

    loops = []
    while edges:
        start = next(iter(edges))
        cur = start
        pts = [cur]
        prev = None
        while True:
            opts = edges.get(cur)
            if not opts:
                break
            if len(opts) == 1 or prev is None:
                nxt = opts.pop(0)
            else:
                # A vertex where two diagonal corners touch has four edges
                # through it. Always taking the sharpest right turn keeps
                # the two loops separate instead of splicing them into a
                # figure of eight.
                din = (cur[0] - prev[0], cur[1] - prev[1])
                def turn(c):
                    d = (c[0] - cur[0], c[1] - cur[1])
                    cross = din[0] * d[1] - din[1] * d[0]
                    dot = din[0] * d[0] + din[1] * d[1]
                    return -math.atan2(cross, dot)
                nxt = min(opts, key=turn)
                opts.remove(nxt)
            if not opts:
                edges.pop(cur, None)
            prev, cur = cur, nxt
            if cur == start:
                pts.append(cur)
                break
            pts.append(cur)
        if len(pts) >= 4:
            loops.append(np.asarray(pts, np.float64) - 1.0)   # undo the pad
    return loops


def signed_area(pts) -> float:
    a = np.asarray(pts, np.float64)
    x, y = a[:, 0], a[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ---------------------------------------------------------------------------
# 3. simplify
# ---------------------------------------------------------------------------
def simplify(pts, tol: float = 1.0) -> np.ndarray:
    """Ramer-Douglas-Peucker on a closed loop.

    Iterative rather than recursive: a traced boundary can be tens of
    thousands of points long and Python's stack is not.
    """
    a = np.asarray(pts, np.float64)
    n = len(a)
    if n <= 3 or tol <= 0:
        return a
    closed = bool(np.all(a[0] == a[-1]))
    if closed:
        a = a[:-1]
        n -= 1
    if n <= 3:
        return np.vstack([a, a[:1]]) if closed else a
    keep = np.zeros(n, bool)
    # On a closed loop there is no natural pair of endpoints, so the two
    # furthest-apart points are used. Anchoring on an arbitrary pixel makes
    # the simplification depend on where the trace happened to start.
    d0 = ((a - a[0]) ** 2).sum(1)
    i0 = 0
    i1 = int(d0.argmax()) if closed else n - 1
    keep[i0] = keep[i1] = True
    stack = [(i0, i1), (i1, n - 1 + (1 if closed else 0))] if closed \
        else [(0, n - 1)]
    idx = np.arange(n)
    while stack:
        i, j = stack.pop()
        jj = j % n if closed else j
        if (j - i) < 2:
            continue
        seg = idx[i + 1:j] % n if closed else idx[i + 1:j]
        if not len(seg):
            continue
        p0, p1 = a[i % n], a[jj]
        d = p1 - p0
        L = math.hypot(d[0], d[1])
        q = a[seg]
        if L < 1e-12:
            dist = np.hypot(q[:, 0] - p0[0], q[:, 1] - p0[1])
        else:
            dist = np.abs(d[0] * (p0[1] - q[:, 1])
                          - d[1] * (p0[0] - q[:, 0])) / L
        k = int(dist.argmax())
        if dist[k] > tol:
            at = i + 1 + k
            keep[at % n] = True
            stack.append((i, at))
            stack.append((at, j))
    out = a[keep]
    if len(out) < 3:
        out = a[::max(1, n // 3)][:3]
    return np.vstack([out, out[:1]]) if closed else out


# ---------------------------------------------------------------------------
# 4. fit cubics
# ---------------------------------------------------------------------------
def _chord_params(pts):
    d = np.hypot(*(pts[1:] - pts[:-1]).T)
    u = np.concatenate([[0.0], np.cumsum(d)])
    return u / u[-1] if u[-1] > 0 else np.linspace(0, 1, len(pts))


def _bez(p0, p1, p2, p3, t):
    mt = 1 - t
    return (mt ** 3)[:, None] * p0 + (3 * mt * mt * t)[:, None] * p1 \
        + (3 * mt * t * t)[:, None] * p2 + (t ** 3)[:, None] * p3


def _fit_one(pts, t0, t1, u):
    """Least squares for the two inner control points, tangents fixed.

    The classic formulation: with the end points and tangent *directions*
    given, only the two tangent *lengths* are unknown, and they fall out of
    a 2x2 normal equation. Fitting the control points freely instead would
    give a lower residual and break tangent continuity at every join, which
    is the thing that makes a trace look hand-drawn rather than melted.
    """
    p0, p3 = pts[0], pts[-1]
    mt = 1 - u
    a0 = (3 * mt * mt * u)[:, None] * t0
    a1 = (3 * mt * u * u)[:, None] * t1
    # With p1 = p0 + a0*t0 and p2 = p3 + a1*t1 substituted in, the two
    # inner Bernstein terms each contribute a *fixed* part as well as the
    # unknown one: 3mt^2*u*p1 carries 3mt^2*u*p0 with it, and 3mt*u^2*p2
    # carries 3mt*u^2*p3. Leaving those out of `base` -- which is the easy
    # slip, because the formula then looks like the two end terms -- asks
    # the solver to cover them with the tangent lengths instead. Measured
    # on a quarter circle of radius 50 it returned 64.9 where the exact
    # answer is 27.61, an error of 19.5 pixels on a curve that one cubic
    # fits to three thousandths of one.
    base = ((mt ** 3) + 3 * mt * mt * u)[:, None] * p0 \
        + (3 * mt * u * u + u ** 3)[:, None] * p3
    r = pts - base
    c00 = float((a0 * a0).sum())
    c01 = float((a0 * a1).sum())
    c11 = float((a1 * a1).sum())
    x0 = float((a0 * r).sum())
    x1 = float((a1 * r).sum())
    det = c00 * c11 - c01 * c01
    if abs(det) < 1e-12:
        d = float(np.hypot(*(p3 - p0))) / 3.0
        alpha0 = alpha1 = d
    else:
        alpha0 = (x0 * c11 - x1 * c01) / det
        alpha1 = (c00 * x1 - c01 * x0) / det
    # A cubic never needs a tangent longer than its own chord: a half
    # circle, the worst case anything closed produces, wants 0.67 of it.
    # Allowing more lets one bad run throw a control point across the
    # picture, which is exactly what a stray loop in the artwork looked
    # like before this was clamped.
    lim = float(np.hypot(*(p3 - p0))) * 1.0 + 1e-9
    alpha0 = min(max(alpha0, 1e-6), lim)
    alpha1 = min(max(alpha1, 1e-6), lim)
    return p0 + t0 * alpha0, p3 + t1 * alpha1


def _max_err(pts, p0, p1, p2, p3, u):
    q = _bez(p0, p1, p2, p3, u)
    d = np.hypot(q[:, 0] - pts[:, 0], q[:, 1] - pts[:, 1])
    k = int(d.argmax())
    return float(d[k]), k


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _fit_run(pts, t0, t1, tol, depth, out):
    """Fit one cubic to `pts`; split at the worst point if it does not fit."""
    if len(pts) == 2:
        d = (pts[1] - pts[0]) / 3.0
        out.append((pts[0] + d, pts[1] - d, pts[1]))
        return
    u = _chord_params(pts)
    p1, p2 = _fit_one(pts, t0, t1, u)
    err, k = _max_err(pts, pts[0], p1, p2, pts[-1], u)
    if err <= tol:
        out.append((p1, p2, pts[-1]))
        return
    if depth < 6 and err <= tol * 12:
        # Newton reparameterisation: nudge each sample's t toward its
        # closest point on the curve and refit. Two rounds recover most of
        # what a bad initial chord-length guess costs, and cost nothing
        # next to splitting the run in half.
        for _ in range(2):
            u = _reparam(pts, pts[0], p1, p2, pts[-1], u)
            p1, p2 = _fit_one(pts, t0, t1, u)
            err, k = _max_err(pts, pts[0], p1, p2, pts[-1], u)
            if err <= tol:
                out.append((p1, p2, pts[-1]))
                return
    if depth >= 16 or k <= 0 or k >= len(pts) - 1:
        out.append((p1, p2, pts[-1]))
        return
    tm = _unit(pts[k + 1] - pts[k - 1])
    _fit_run(pts[:k + 1], t0, -tm, tol, depth + 1, out)
    _fit_run(pts[k:], tm, t1, tol, depth + 1, out)


def _reparam(pts, p0, p1, p2, p3, u):
    mt = 1 - u
    q = _bez(p0, p1, p2, p3, u)
    d1 = (3 * mt * mt)[:, None] * (p1 - p0) + (6 * mt * u)[:, None] * (p2 - p1) \
        + (3 * u * u)[:, None] * (p3 - p2)
    d2 = (6 * mt)[:, None] * (p2 - 2 * p1 + p0) + (6 * u)[:, None] * (p3 - 2 * p2 + p1)
    diff = q - pts
    num = (diff * d1).sum(1)
    den = (d1 * d1).sum(1) + (diff * d2).sum(1)
    step = np.where(np.abs(den) < 1e-12, 0.0, num / den)
    return np.clip(u - step, 0.0, 1.0)


#: How many unpinned smoothing passes `_corners` runs before it measures a
#: direction. See TRACE.md: one clears the single-pixel bumps, two starts
#: rounding real corners off.
PRE_SMOOTH = 1


def CORNER_WINDOW(tol: float) -> float:
    """How far apart to sample direction when looking for a corner, in px.

    Five pixels, or three times the tolerance if that is more. The floor
    matters and the reason it is a constant rather than a multiple of the
    tolerance is worth saying plainly: this window exists to average a
    *one-pixel staircase* out of the direction estimate, and the staircase
    is one pixel whatever fit you asked for. Tying it to the tolerance
    alone -- which is what the first version did -- made it three pixels at
    the default, and at three pixels a circle came back with 121 corners.

    Swept against the test logo, five is where every large shape in it
    settles on the number of corners it actually has: 4 for the canvas
    rectangle, 3 for the rounded square, 0 for both circles, 0 for the
    pill. The two letters stay over-counted at 21 and 11, which is the
    side to err on -- a spurious corner costs a segment, a missed one
    costs the shape. See TRACE.md for the full table.
    """
    return max(5.0, 3.0 * float(tol))


def _corners(a, closed, corner_cos, window):
    """Which vertices are real corners, measured over an arc-length window.

    The immediate neighbours are the wrong thing to ask. A traced boundary
    runs along pixel edges, so *every* vertex on it turns by ninety degrees
    and a corner test on adjacent points fires everywhere -- which is why
    the first version of this fitted nothing and returned the staircase it
    was given, faithfully, as 988 bezier segments.

    So the direction in and out is measured to the nearest point at least
    `window` away along the curve. Over that distance a pixel staircase
    averages out to the slope it represents and a genuine corner, where two
    straight edges meet, still turns the whole angle.
    """
    n = len(a)
    seg = np.hypot(*(np.roll(a, -1, axis=0) - a).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    # The window may not exceed a slice of the loop, or a small shape -- a
    # letter is a few dozen pixels around -- has no room left to turn in
    # and comes back with no corners at all.
    w = float(np.clip(window, 1e-9, max(total / 8.0, 1e-9)))
    k = max(1, int(np.ceil(w / max(total / n, 1e-9))))

    # The direction is taken from the *centroid* of the points within the
    # window, not from the single point at its far end. One endpoint is one
    # sample of a staircase and carries its half-pixel error whole: at a
    # three-pixel window that is an 18-degree swing, which is a fifth of
    # what `corner_cos` asks for, so the test reads the staircase instead
    # of the shape. Measured on the 25x32 pixel letter S of the test logo
    # the endpoint version found **35 corners** where the letter has about
    # six, and found *more* of them at a three-pixel window than at two --
    # the signature of noise, not geometry. Averaging the span puts that
    # at 6, and the count stops moving when the window changes.
    # One unpinned smoothing pass first. A quantised boundary carries
    # single-pixel bumps, and a bump is a genuine reversal in the data: the
    # direction goes out and comes straight back, so the test is right to
    # call it a corner and wrong about what it means. Measured on the test
    # logo's blue ring -- a circle, which has no corners at all -- the raw
    # boundary reported **43** of them at the five-pixel window this uses
    # and **0** after one pass; at the three-pixel window the first
    # version used, 121. Two passes buys nothing: identical fidelity,
    # more segments, visibly softer letter terminals -- and at a
    # three-pixel window it rounds the canvas rectangle's four real
    # corners away as well. `PRE_SMOOTH` is the knob.
    #
    # Only the directions are measured on the smoothed copy. The corner
    # indices it returns still point at the raw vertices, so nothing moves.
    for _ in range(PRE_SMOOTH if n >= 5 else 0):
        prev = np.roll(a, 1, axis=0)
        nxt = np.roll(a, -1, axis=0)
        if closed:
            a = (prev + 2.0 * a + nxt) / 4.0
        else:
            b = (prev + 2.0 * a + nxt) / 4.0
            b[0], b[-1] = a[0], a[-1]
            a = b

    off = np.arange(1, k + 1)
    if closed:
        bi = (np.arange(n)[:, None] - off[None, :]) % n
        fi = (np.arange(n)[:, None] + off[None, :]) % n
    else:
        bi = np.clip(np.arange(n)[:, None] - off[None, :], 0, n - 1)
        fi = np.clip(np.arange(n)[:, None] + off[None, :], 0, n - 1)
    pu = a - a[bi].mean(1)
    nu = a[fi].mean(1) - a
    pu = pu / np.maximum(np.hypot(pu[:, 0], pu[:, 1]), 1e-12)[:, None]
    nu = nu / np.maximum(np.hypot(nu[:, 0], nu[:, 1]), 1e-12)[:, None]
    dot = (pu * nu).sum(1)
    corner = dot < corner_cos
    # A corner found over a window smears across several vertices; keep the
    # sharpest of each run so one physical corner becomes one break.
    if corner.any():
        keep = np.zeros(n, bool)
        i = 0
        while i < n:
            if not corner[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and corner[j + 1]:
                j += 1
            keep[i + int(dot[i:j + 1].argmin())] = True
            i = j + 1
        corner = keep
    return corner


def closed_hint(a) -> bool:
    """Whether a point array looks like a closed loop (first point == last)."""
    return bool(len(a) > 2 and np.allclose(a[0], a[-1]))


def smooth_loop(a, corners, passes: int = 2):
    """Average each point with its neighbours, leaving corners where they are.

    A traced boundary is the true outline plus a staircase, and the
    staircase is zero-mean: averaging removes it and leaves the outline.
    Fitting without this step fits the staircase, faithfully, and the
    result is both lumpy and enormous -- 919 segments for a four-shape logo
    that needs 60.

    Corners are pinned, because this is the step that would otherwise round
    them. Finding them first on the raw boundary, where they are still
    sharp, is why `_corners` runs before this and not after.
    """
    a = np.asarray(a, np.float64)
    n = len(a)
    if n < 5 or passes <= 0:
        return a
    out = a.copy()
    pin = np.asarray(corners, bool)
    # A corner's immediate neighbours are pinned too. Pinning the corner
    # alone holds the point and lets the averaging pull its neighbours in,
    # so a short flat run between two nearby corners -- the cut end of a
    # letter stroke, four or five pixels across -- bows inward and the
    # terminal comes out tapered instead of square. Smoothing is here to
    # take a staircase off a long run; next to a corner there is no run to
    # speak of and nothing to gain.
    if pin.any():
        pin = pin | np.roll(pin, 1) | np.roll(pin, -1)
        if not closed_hint(a):
            pin[0] = pin[-1] = True
    for _ in range(int(passes)):
        prev = np.roll(out, 1, axis=0)
        nxt = np.roll(out, -1, axis=0)
        avg = (prev + 2.0 * out + nxt) / 4.0
        avg[pin] = out[pin]
        avg[0] = out[0] if pin[0] else avg[0]
        out = avg
    return out


def _runs(corner, n, closed):
    """The index ranges between consecutive corners, as a closed walk.

    A closed loop with no corners -- a circle, a blob -- is split into
    quarters rather than fitted in one piece. One cubic from a point back
    to the same point is degenerate: its two end tangents are opposite and
    there is no curve that satisfies them, so the fitter splits at the
    worst sample and recurses, and both halves inherit the same problem.
    Measured on a 400-point circle that produced **239 segments** for a
    shape four cubics describe to a thousandth of a pixel. A loop with one
    corner has the same trouble at that corner and is halved for the same
    reason.
    """
    idx = list(np.flatnonzero(corner))
    if not closed:
        idx = sorted(set([0] + idx + [n - 1]))
        return list(zip(idx, idx[1:]))
    if not idx:
        q = max(1, n // 4)
        idx = [0, q, 2 * q, 3 * q][:max(1, min(4, n))]
    elif len(idx) == 1:
        idx = sorted({idx[0], (idx[0] + n // 3) % n, (idx[0] + 2 * n // 3) % n})
    if len(idx) == 1:
        return [(idx[0], idx[0] + n)]
    return list(zip(idx, idx[1:] + [idx[0] + n]))


def fit_path(loops, tol: float = 1.0, corner_cos: float = 0.3,
             window=None) -> Path:
    """Fit cubic beziers to simplified loops, keeping corners sharp.

    A corner is a vertex where the direction changes by more than
    `corner_cos` allows, measured over an arc-length `window` rather than
    between neighbouring points -- see `_corners`, where the reason that
    matters is spelt out. Fitting straight through a corner rounds every
    hard angle in the picture, which is the single most recognisable sign
    of an automatic trace, so runs are cut there and each is fitted
    separately with its own end tangents.
    """
    subs = []
    win = CORNER_WINDOW(tol) if window is None else float(window)
    for loop in loops:
        a = np.asarray(loop, np.float64)
        closed = bool(np.allclose(a[0], a[-1]))
        if closed:
            a = a[:-1]
        n = len(a)
        if n < 2:
            continue
        if n == 2:
            subs.append(((a[0][0], a[0][1]),
                         [("L", (a[1][0], a[1][1]))], closed))
            continue
        corner = _corners(a, closed, corner_cos, win)
        if not closed:
            corner[0] = corner[-1] = True
        segs = []
        runs = _runs(corner, n, closed)
        start = a[runs[0][0] % n]
        for s0, e0 in runs:
            run = a[np.arange(s0, e0 + 1) % n]
            if len(run) < 2:
                continue
            t0 = _unit(run[1] - run[0])
            t1 = _unit(run[-2] - run[-1])
            out = []
            _fit_run(run, t0, t1, float(tol), 0, out)
            for c1, c2, p in out:
                segs.append(("C", ((c1[0], c1[1]), (c2[0], c2[1]),
                                   (p[0], p[1]))))
        if segs:
            subs.append(((start[0], start[1]), segs, closed))
    return Path(subs)


def prepare_loop(loop, tol: float = 1.0, corner_cos: float = 0.3,
                 smooth_passes=None):
    """Raw pixel boundary -> a polyline worth fitting, and its corners.

    Order matters and is the whole trick: find the corners while the
    boundary is still sharp, smooth the staircase off with those corners
    pinned, then drop the points that no longer carry anything. Any other
    order either rounds the corners or fits the staircase.
    """
    a = np.asarray(loop, np.float64)
    closed = bool(np.allclose(a[0], a[-1]))
    if closed:
        a = a[:-1]
    if len(a) < 5:
        return (np.vstack([a, a[:1]]) if closed else a)
    corner = _corners(a, closed, corner_cos, CORNER_WINDOW(tol))
    passes = int(round(2 + 2 * float(tol))) if smooth_passes is None         else int(smooth_passes)
    sm = smooth_loop(a, corner, passes)
    sm[corner] = a[corner]
    # The boundary is handed on at full density, undecimated, and that is
    # deliberate. Running Ramer-Douglas-Peucker here first -- which is what
    # this did, and what reads like the obvious economy -- throws away the
    # evidence the fitter needs to know when it is wrong. Least squares is
    # not hurt by extra samples; the error test that decides whether to
    # split a run is, because it can only measure error where a sample is.
    #
    # The failure is quiet and total. The test logo's dark pill, a 150x18
    # stadium, decimated to 18 points and split four ways leaves runs of
    # five. One cubic with two fixed end tangents has enough freedom to
    # pass through five points almost exactly, so the error test saw
    # nothing to split and returned four segments that **overshot the
    # shape by twelve pixels** -- it rendered as a white blob with a dark
    # crescent under it. Keeping every point: 13.2 dB -> 21.6 dB, and the
    # 95th-percentile pixel error from 0.710 to 0.031, for 164 segments
    # against 118. Decimation is the fitter's job and it does it better.
    return np.vstack([sm, sm[:1]]) if closed else sm


def _rdp_mask(a, closed, tol):
    """Which points Ramer-Douglas-Peucker would keep, as a mask."""
    pts = np.vstack([a, a[:1]]) if closed else a
    kept = simplify(pts, tol)
    n = len(a)
    mask = np.zeros(n, bool)
    # Match by position: the simplifier returns a subset of the input rows.
    j = 0
    for i in range(n):
        if j < len(kept) and np.array_equal(a[i], kept[j]):
            mask[i] = True
            j += 1
    return mask


# ---------------------------------------------------------------------------
# putting it together
# ---------------------------------------------------------------------------
@dataclass
class Region:
    """One colour's worth of the picture, before it becomes a Shape."""
    index: int
    colour: str
    pixels: int
    loops: list

    @property
    def coverage(self) -> float:
        return self.pixels


def _rgb_hex(c):
    r, g, b = (int(round(min(1.0, max(0.0, float(v))) * 255)) for v in c[:3])
    return "#%02x%02x%02x" % (r, g, b)


def trace_mask(mask, tolerance: float = 1.0, min_area: float = 4.0,
               corner_cos: float = 0.3) -> Path:
    """One binary mask straight to a path, holes included."""
    loops = [l for l in contours(mask) if abs(signed_area(l)) >= min_area]
    if not loops:
        return Path()
    simp = [prepare_loop(l, tolerance, corner_cos) for l in loops]
    return fit_path(simp, tolerance, corner_cos)


def trace(img, colors: int = 8, tolerance: float = 1.0, min_area: float = 16.0,
          corner_cos: float = 0.3, background=None, seed: int = 0,
          smooth: int = 1) -> Drawing:
    """A bitmap as a `Drawing` of filled paths, largest region first.

    `tolerance` is the fitting error in pixels and is the only quality knob
    that matters: at 0.5 a traced logo is hard to tell from the original and
    carries a lot of segments, at 3 it is obviously simplified and tiny.

    `background` names a colour to drop -- the one region you almost never
    want as a shape. Pass `"auto"` to drop whichever colour touches the most
    of the border.

    Regions are emitted back to front by area, so the largest is underneath.
    Each is one path with every contour of that colour as a subpath, filled
    nonzero, which is what makes a hole a hole: `contours` returns an outer
    boundary and a counter wound opposite ways.
    """
    from PIL import Image
    if isinstance(img, (str, bytes, os.PathLike)):
        src = os.path.expanduser(str(img))
        img = Image.open(src)
    else:
        src = ""
    rgb = img.convert("RGB")
    w, h = rgb.size
    lab, pal = quantize(rgb, colors, seed)

    if smooth:
        lab = _despeckle(lab, int(smooth))

    drop = None
    if background == "auto":
        edge = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        drop = int(np.bincount(edge, minlength=len(pal)).argmax())
    elif background is not None:
        from .vector import _hex
        want = np.asarray(_hex(background) or (0, 0, 0), np.float32)
        drop = int(((pal - want) ** 2).sum(1).argmin())

    regions = []
    for i in range(len(pal)):
        m = lab == i
        n = int(m.sum())
        if n == 0 or i == drop:
            continue
        regions.append(Region(i, _rgb_hex(pal[i]), n, contours(m)))
    regions.sort(key=lambda r: -r.pixels)

    shapes = []
    for r in regions:
        loops = [l for l in r.loops if abs(signed_area(l)) >= min_area]
        if not loops:
            continue
        simp = [prepare_loop(l, tolerance, corner_cos) for l in loops]
        p = fit_path(simp, tolerance, corner_cos)
        if len(p):
            shapes.append(Shape(path=p, fill=r.colour, stroke=None,
                                fill_rule="nonzero",
                                name=f"c{r.index}"))
    d = Drawing(shapes, float(w), float(h), (0, 0, w, h), src)
    d.palette = [_rgb_hex(c) for c in pal]
    d.dropped = None if drop is None else _rgb_hex(pal[drop])
    d.tolerance = float(tolerance)
    return d


def _despeckle(lab, rounds: int = 1):
    """Majority filter in a 3x3 window: removes single stray pixels.

    Quantisation leaves confetti along every soft edge, and each speck
    becomes its own four-point contour. On a photographic frame this is the
    difference between a few hundred shapes and several thousand, for
    nothing anybody can see.
    """
    out = np.asarray(lab).copy()
    k = int(out.max()) + 1
    for _ in range(max(0, rounds)):
        pad = np.pad(out, 1, mode="edge")
        counts = np.zeros((out.shape[0], out.shape[1], k), np.int16)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                sl = pad[dy:dy + out.shape[0], dx:dx + out.shape[1]]
                np.add.at(counts, (np.arange(out.shape[0])[:, None],
                                   np.arange(out.shape[1])[None, :], sl), 1)
        best = counts.argmax(2).astype(out.dtype)
        # Only overrule a pixel when the majority is decisive (>=5 of 9),
        # so a genuine two-pixel detail survives and confetti does not.
        strong = counts.max(2) >= 5
        out = np.where(strong, best, out)
    return out


def quality(original, drawing, samples: int = 4, background=None) -> dict:
    """How close the trace is to the picture it came from, in numbers.

    Renders the drawing at the original's size and measures the difference,
    because the only honest statement about a lossy conversion is the one
    made against the thing it replaced.

    The background matters and defaults to whichever colour the trace
    dropped. Compositing on black instead compares a cream picture against
    a black one and reports 2 dB for a trace that is actually very close --
    which is what this did until the number was looked at.
    """
    from PIL import Image
    if isinstance(original, (str, bytes, os.PathLike)):
        original = Image.open(os.path.expanduser(str(original)))
    a = np.asarray(original.convert("RGB"), np.float32) / 255.0
    bg = background or getattr(drawing, "dropped", None) or "#000000"
    got = drawing.render(size=(a.shape[1], a.shape[0]), background=bg,
                         samples=samples)
    b = np.asarray(got, np.float32) / 255.0
    d = np.abs(a - b)
    mse = float((d ** 2).mean())
    return {"mean_abs": round(float(d.mean()), 5),
            "p95_abs": round(float(np.percentile(d, 95)), 5),
            "psnr": round(float(10 * math.log10(1.0 / max(mse, 1e-12))), 2),
            "shapes": len(drawing),
            "segments": drawing.segment_count,
            "bytes_svg": len(drawing.to_svg()),
            "bytes_png": a.size}
