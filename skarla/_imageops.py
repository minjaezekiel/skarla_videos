# SPDX-License-Identifier: AGPL-3.0-or-later
"""NumPy implementations of the image operations OpenCV would otherwise do.

OpenCV is documented as an optional fast path. That claim was false until this
module existed: running the suite with cv2 removed crashed two suites and
silently changed the answer in two more. The failures were instructive, and
each one is fixed here rather than papered over:

* resizing round-tripped through uint8, which clipped everything outside
  [0, 1] and quantised the rest -- ruinous for a depth map or a linear-light
  buffer, and invisible on an ordinary photograph;
* the pyramid upsample was nearest-neighbour, so pull-push inpainting
  reconstructed a smooth gradient with 14x the error;
* `np.gradient * 4` stood in for a Sobel, which is not the same operator: a
  Sobel smooths across the gradient direction, and on noise the two disagree;
* connected components had no fallback at all and silently reported "one
  piece" for any matte, which is worse than refusing to answer.

Everything here takes and returns float32 in whatever range it was given, and
matches OpenCV's conventions closely enough that the tests pass either way.
"""
from __future__ import annotations

import numpy as np


def bilinear(a: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize to (w, h) by bilinear sampling, OpenCV's pixel-centre convention.

    No uint8 round trip: the input may hold depth in metres, luma in linear
    light, or anything else that does not fit in [0, 1].
    """
    a = np.asarray(a, np.float32)
    sh, sw = a.shape[:2]
    if (sw, sh) == (w, h):
        return a.copy()
    y = np.clip((np.arange(h, dtype=np.float64) + 0.5) * (sh / h) - 0.5, 0, sh - 1)
    x = np.clip((np.arange(w, dtype=np.float64) + 0.5) * (sw / w) - 0.5, 0, sw - 1)
    y0 = np.floor(y).astype(np.intp)
    x0 = np.floor(x).astype(np.intp)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    wy, wx = (y - y0), (x - x0)
    if a.ndim == 3:
        wy, wx = wy[:, None, None], wx[None, :, None]
    else:
        wy, wx = wy[:, None], wx[None, :]
    top = a[y0][:, x0] * (1.0 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1.0 - wx) + a[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def remap(src: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Sample `src` at float coordinates, bilinearly, replicating the border.

    Nearest-neighbour here is what makes a warped limb look chewed, so the
    fallback interpolates like `cv2.remap` does.
    """
    src = np.asarray(src, np.float32)
    sh, sw = src.shape[:2]
    x = np.clip(mx, 0, sw - 1)
    y = np.clip(my, 0, sh - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, sw - 1), np.minimum(y0 + 1, sh - 1)
    fx, fy = (x - x0), (y - y0)
    if src.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = src[y0, x0] * (1.0 - fx) + src[y0, x1] * fx
    bot = src[y1, x0] * (1.0 - fx) + src[y1, x1] * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def sobel(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The real 3x3 Sobel pair, on a replicated border.

    A central difference is not a Sobel: the Sobel kernel averages over the
    two neighbouring lines, so it answers differently on noise, which is
    exactly where ITU-T P.910's spatial-information figure is read.
    """
    y = np.asarray(y, np.float32)
    p = np.pad(y, 1, mode="edge")
    nw, n, ne = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    w_, _c, e_ = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    sw, s, se = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    gx = (ne + 2.0 * e_ + se) - (nw + 2.0 * w_ + sw)
    gy = (sw + 2.0 * s + se) - (nw + 2.0 * n + ne)
    return gx.astype(np.float32), gy.astype(np.float32)


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Grow a boolean mask by r pixels with a square structuring element.

    n iterations of a 3x3 dilation is one (2n+1) square, so this is the same
    operation `cv2.dilate(..., iterations=n)` performs, done in one pass.
    """
    if r < 1:
        return np.asarray(mask, bool)
    m = np.asarray(mask, bool).astype(np.float32)
    pad = np.pad(m, ((r, r), (r, r)))
    c = np.cumsum(np.cumsum(pad, axis=0, dtype=np.float64), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = m.shape
    k = 2 * r + 1
    tot = c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]
    return tot > 0.5


def label(binary: np.ndarray) -> tuple[int, np.ndarray]:
    """4-connected components, as (count_including_background, labels).

    Matches `cv2.connectedComponents`: label 0 is background and the return
    counts it. Implemented over row runs with union-find, so the Python-level
    work scales with the number of runs rather than the number of pixels.
    """
    b = np.asarray(binary, bool)
    h, w = b.shape
    labels = np.zeros((h, w), np.int32)
    parent: list[int] = [0]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    prev: list[tuple[int, int, int]] = []
    for yy in range(h):
        row = b[yy]
        if not row.any():
            prev = []
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        cur = []
        for s, e in zip(starts, ends):
            hit = [pl for (ps, pe, pl) in prev if ps < e and s < pe]
            if hit:
                lab = min(find(x) for x in hit)
                for x in hit:
                    union(lab, x)
            else:
                parent.append(len(parent))
                lab = len(parent) - 1
            labels[yy, s:e] = lab
            cur.append((s, e, lab))
        prev = cur

    if len(parent) == 1:
        return 1, labels
    roots = {}
    for i in range(1, len(parent)):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots) + 1
    remap_tbl = np.zeros(len(parent), np.int32)
    for i in range(1, len(parent)):
        remap_tbl[i] = roots[find(i)]
    return len(roots) + 1, remap_tbl[labels]


def gaussian(a: np.ndarray, sigma: float, ksize: int | None = None) -> np.ndarray:
    """Separable Gaussian blur on a replicated border, matching cv2's kernel.

    Without this, layer feathering was skipped entirely when cv2 was absent,
    leaving hard-edged mattes instead of soft ones -- a quiet quality loss
    rather than a crash, which is the kind that survives a long time.
    """
    a = np.asarray(a, np.float32)
    s = float(sigma)
    if s <= 0:
        return a.copy()
    r = int(ksize // 2) if ksize else max(1, int(round(3.0 * s)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * s * s))
    k /= k.sum()
    out = a
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out, dtype=np.float64)
        for i, wgt in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[axis] = slice(i, i + out.shape[axis])
            acc += wgt * p[tuple(sl)]
        out = acc
    return out.astype(np.float32)
