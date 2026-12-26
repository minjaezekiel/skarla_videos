# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exemplar texture synthesis: one sample of a material, any amount of it.

This is the part of a diffusion model that *is* cheaply engineerable. Asked for
"more of this surface", a diffusion model answers from a learned prior over
photographs. Image quilting (Efros & Freeman, SIGGRAPH 2001) answers from the
sample itself, deterministically, for about 1e-5 of the cost.

The method, and why each step is there:

1. Lay the output down in overlapping tiles. Picking each tile at random
   produces visible repetition and seams, so:
2. choose each tile by how well its overlap region *matches what is already
   written* -- sum of squared differences over the overlap, then sample from
   the near-best candidates rather than taking the single best, because always
   taking the best collapses into tiling the same patch forever;
3. do not blend the overlap. Blending a texture makes it blurry, which reads
   as wrong far more than a seam does. Instead cut along the **minimum error
   boundary**: a shortest path through the overlap's error surface, found by
   dynamic programming, so the seam runs where the two patches already agree.

Step 3 is what separates quilting from naive tiling, and it is the whole
reason the output has no visible grid.

Everything is deterministic given a seed, which is the point: a texture that
cannot be reproduced cannot be used in a shot that must be re-rendered.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ["quilt", "synthesize", "tileable", "transfer", "repeat_score",
           "min_cut_path", "TextureStats", "measure"]


def _arr(img) -> np.ndarray:
    """RGB float32 0..1, HxWx3, from a path, a PIL image or an array."""
    if isinstance(img, np.ndarray):
        a = img.astype(np.float32)
        if a.ndim == 2:
            a = np.dstack([a] * 3)
        return a / 255.0 if a.max() > 1.5 else a
    if isinstance(img, (str, bytes)):
        img = Image.open(img)
    return np.asarray(img.convert("RGB"), np.float32) / 255.0


def _patches(src: np.ndarray, k: int):
    """Every kxk patch of the sample, as a view stack and its top-left origins."""
    H, W = src.shape[:2]
    if H < k or W < k:
        raise ValueError(f"sample is {H}x{W}, smaller than the {k}px patch")
    ys = np.arange(H - k + 1)
    xs = np.arange(W - k + 1)
    return ys, xs


def _fast_len(n: int) -> int:
    """Next length that is a product of 2, 3 and 5, where the FFT is quickest."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


class _Matcher:
    """Finds, for a partially written tile, which sample patches fit it.

    Expanding the squared difference turns the search into correlations:

        SSD = SUM(src^2 . m)  -  2 SUM(src . (target.m))  +  SUM(target^2 . m)

    Done literally this cost 40s for a 384x384 texture, which is not
    meaningfully cheaper than asking a diffusion model for the same thing. Two
    observations fix it. The sample never changes, so its spectrum is computed
    once for the whole synthesis rather than once per tile; and the first term
    depends only on the overlap mask, of which there are three distinct shapes
    in an entire quilt, so it is cached as well. What remains per tile is one
    forward and one inverse transform per channel.
    """

    def __init__(self, src: np.ndarray, k: int):
        self.src = src
        self.k = k
        self.H, self.W = src.shape[:2]
        if self.H < k or self.W < k:
            raise ValueError(f"sample is {self.H}x{self.W}, smaller than the "
                             f"{k}px patch")
        self.sh = _fast_len(self.H + k - 1)
        self.sw = _fast_len(self.W + k - 1)
        self.ch = src.shape[2]
        self.F = []
        self.F2 = []
        for c in range(self.ch):
            a = src[..., c].astype(np.float64)
            self.F.append(np.fft.rfft2(a, s=(self.sh, self.sw)))
            self.F2.append(np.fft.rfft2(a * a, s=(self.sh, self.sw)))
        self._mask_term: dict[bytes, np.ndarray] = {}
        self.ys = np.arange(self.H - k + 1)
        self.xs = np.arange(self.W - k + 1)

    def _corr(self, F, kern):
        fb = np.fft.rfft2(kern[::-1, ::-1], s=(self.sh, self.sw))
        full = np.fft.irfft2(F * fb, s=(self.sh, self.sw))
        return full[self.k - 1:self.H, self.k - 1:self.W]

    def ssd(self, mask: np.ndarray, target: np.ndarray) -> np.ndarray:
        m = mask.astype(np.float64)
        key = m.tobytes()
        t1 = self._mask_term.get(key)
        if t1 is None:
            t1 = sum(self._corr(self.F2[c], m) for c in range(self.ch))
            self._mask_term[key] = t1
        out = t1.copy()
        for c in range(self.ch):
            t = target[..., c].astype(np.float64) * m
            out -= 2.0 * self._corr(self.F[c], t)
            out += float((t * target[..., c]).sum())
        return np.maximum(out, 0.0)


def _ssd(src: np.ndarray, k: int, mask: np.ndarray, target: np.ndarray):
    """Compatibility wrapper: build a one-shot matcher. Prefer `_Matcher`."""
    mt = _Matcher(src, k)
    return mt.ys, mt.xs, mt.ssd(mask, target)


def min_cut_path(err: np.ndarray, axis: int = 0) -> np.ndarray:
    """Minimum-error boundary through an error surface, by dynamic programming.

    Returns, for each row (axis=0) or column (axis=1), the index at which to
    switch from the old patch to the new one. This is the step that removes the
    seam: the cut is routed through pixels where the two patches already agree,
    instead of averaging them and going soft.
    """
    e = err if axis == 0 else err.T
    h, w = e.shape
    cost = e.astype(np.float64).copy()
    back = np.zeros((h, w), np.int8)
    for i in range(1, h):
        left = np.concatenate(([np.inf], cost[i - 1, :-1]))
        mid = cost[i - 1]
        right = np.concatenate((cost[i - 1, 1:], [np.inf]))
        stack = np.vstack([left, mid, right])
        pick = np.argmin(stack, axis=0)
        cost[i] += stack[pick, np.arange(w)]
        back[i] = pick - 1
    cut = np.empty(h, np.int64)
    cut[-1] = int(np.argmin(cost[-1]))
    for i in range(h - 1, 0, -1):
        cut[i - 1] = min(max(cut[i] + int(back[i, cut[i]]), 0), w - 1)
    return cut


def _blend_patch(canvas, patch, y, x, ov_y, ov_x):
    """Write `patch` at (y,x), cutting along the minimum-error seam."""
    k = patch.shape[0]
    mask = np.ones((k, k), np.float32)
    if ov_y > 0:
        old = canvas[y:y + ov_y, x:x + k]
        new = patch[:ov_y]
        err = ((old - new) ** 2).sum(axis=2)
        cut = min_cut_path(err, axis=1)          # a cut per column
        for c in range(k):
            mask[:cut[c], c] = 0.0
    if ov_x > 0:
        old = canvas[y:y + k, x:x + ov_x]
        new = patch[:, :ov_x]
        err = ((old - new) ** 2).sum(axis=2)
        cut = min_cut_path(err, axis=0)          # a cut per row
        for r in range(k):
            mask[r, :cut[r]] = np.minimum(mask[r, :cut[r]], 0.0)
    m = mask[..., None]
    canvas[y:y + k, x:x + k] = canvas[y:y + k, x:x + k] * (1 - m) + patch * m
    return mask


def quilt(sample, width: int, height: int, patch: int = 48, overlap=None,
          tolerance: float = 0.1, seed: int = 0, progress=None) -> Image.Image:
    """Synthesise a `width` x `height` texture from one `sample`.

    `patch` sets the scale of the structure carried over; it must be larger
    than the largest feature you want kept intact. `tolerance` controls how far
    from the best match a patch may be chosen: 0 takes the best every time and
    degenerates into tiling, so the default accepts anything within 10%.
    """
    src = _arr(sample)
    k = int(patch)
    ov = int(k // 6) if overlap is None else int(overlap)
    ov = max(1, min(ov, k - 1))
    rng = np.random.default_rng(seed)
    step = k - ov
    nx = int(np.ceil((width - ov) / step))
    ny = int(np.ceil((height - ov) / step))
    W, H = nx * step + ov, ny * step + ov
    canvas = np.zeros((H, W, 3), np.float32)

    mt = _Matcher(src, k)
    ys, xs = mt.ys, mt.xs
    total = nx * ny
    done = 0
    for gy in range(ny):
        for gx in range(nx):
            y, x = gy * step, gx * step
            ov_y = ov if gy > 0 else 0
            ov_x = ov if gx > 0 else 0
            if ov_y == 0 and ov_x == 0:
                py = int(rng.integers(len(ys)))
                px = int(rng.integers(len(xs)))
            else:
                mask = np.zeros((k, k), np.float32)
                if ov_y:
                    mask[:ov_y, :] = 1.0
                if ov_x:
                    mask[:, :ov_x] = 1.0
                target = canvas[y:y + k, x:x + k].copy()
                err = mt.ssd(mask, target)
                best = float(err.min())
                # Sampling from the near-best, not the best: taking the
                # argmin every time makes the walk deterministic in the wrong
                # way and the output becomes one patch repeated.
                thresh = best * (1.0 + tolerance) + 1e-12
                cand = np.argwhere(err <= thresh)
                pick = cand[int(rng.integers(len(cand)))]
                py, px = int(pick[0]), int(pick[1])
            p = src[ys[py]:ys[py] + k, xs[px]:xs[px] + k]
            _blend_patch(canvas, p, y, x, ov_y, ov_x)
            done += 1
            if progress:
                progress(done, total)
    out = np.clip(canvas[:height, :width] * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def synthesize(sample, size=(512, 512), **kw) -> Image.Image:
    """quilt() with a (width, height) tuple, for convenience."""
    w, h = size
    return quilt(sample, w, h, **kw)


def tileable(sample, size: int = 256, patch: int = 48, seed: int = 0,
             **kw) -> Image.Image:
    """Synthesise a texture that tiles seamlessly with itself.

    Done by synthesising oversize, then folding the overhang back onto the
    opposite edge. The margin is a quarter of the tile, which is enough for the
    seam to land inside matching structure.

    The fold is what makes it tile, and the direction matters. With `big` of
    side N+m, row N-1 of the tile is big[N-1] and the row that genuinely
    follows it is big[N] -- they were synthesised adjacent, so they already
    agree. Writing big[N] over row 0 therefore makes the wrap continuous; the
    ramp then carries row 0 back to big[m-1] over the margin, so the interior
    is reached without a step. Cross-fading the *last* m rows toward big[N:]
    instead -- the obvious-looking version -- blends toward content that never
    touches row 0, and leaves the wrap seam exactly where it was.

    The vertical fold is done across the oversize array's *full* width before
    the tile is cut, not just the part that survives. Folding the cut tile
    instead leaves the top-left corner wrong: the horizontal fold would then
    write the right-hand overhang over rows the vertical fold had already
    fixed, and that overhang has not been folded, so the top edge stops
    wrapping for the first m columns. Measured on a photographic swatch, that
    corner alone carried a wrap error of 0.25 against 0.045 for the rest of
    the same edge.
    """
    m = max(8, size // 4)
    big = quilt(sample, size + m, size + m, patch=patch, seed=seed, **kw)
    a = np.asarray(big, np.float32) / 255.0
    r = np.linspace(0.0, 1.0, m, dtype=np.float32)[:, None, None]
    b = a.copy()
    b[:m, :] = a[size:size + m, :] * (1 - r) + a[:m, :] * r
    out = b[:size, :size].copy()
    r2 = np.linspace(0.0, 1.0, m, dtype=np.float32)[None, :, None]
    out[:, :m] = b[:size, size:size + m] * (1 - r2) + out[:, :m] * r2
    return Image.fromarray(np.clip(out * 255, 0, 255).astype(np.uint8))


def transfer(sample, guide, patch: int = 36, overlap=None, alpha: float = 0.6,
             seed: int = 0) -> Image.Image:
    """Render `guide`'s luminance structure using `sample`'s material.

    Texture transfer, the second half of the quilting paper: each patch is
    chosen to match both the overlap *and* the guide's local brightness, so the
    guide's form appears built out of the sample's substance. `alpha` trades
    the two -- 1.0 follows the guide and ignores continuity, 0.0 the reverse.
    """
    src = _arr(sample)
    g = _arr(guide)
    gl = g.mean(axis=2)
    sl = src.mean(axis=2)
    H, W = gl.shape
    k = int(patch)
    ov = int(k // 6) if overlap is None else int(overlap)
    ov = max(1, min(ov, k - 1))
    step = k - ov
    rng = np.random.default_rng(seed)
    canvas = np.zeros((H, W, 3), np.float32)
    ys, xs = _patches(src, k)

    for y in range(0, max(H - ov, 1), step):
        for x in range(0, max(W - ov, 1), step):
            kh, kw = min(k, H - y), min(k, W - x)
            if kh < 2 or kw < 2:
                continue
            gt = gl[y:y + kh, x:x + kw]
            cost = np.empty((len(ys), len(xs)), np.float64)
            for i, sy in enumerate(ys):
                for j, sx in enumerate(xs):
                    d = sl[sy:sy + kh, sx:sx + kw] - gt
                    cost[i, j] = float(np.einsum("ij,ij->", d, d))
            if y > 0 or x > 0:
                mask = np.zeros((kh, kw), np.float32)
                if y > 0:
                    mask[:min(ov, kh), :] = 1.0
                if x > 0:
                    mask[:, :min(ov, kw)] = 1.0
                tgt = canvas[y:y + kh, x:x + kw]
                cont = np.empty_like(cost)
                mm = mask[..., None]
                for i, sy in enumerate(ys):
                    for j, sx in enumerate(xs):
                        d = (src[sy:sy + kh, sx:sx + kw] - tgt) * mm
                        cont[i, j] = float(np.einsum("ijk,ijk->", d, d))
                cost = alpha * cost + (1.0 - alpha) * cont
            flat = int(np.argmin(cost))
            py, px = divmod(flat, cost.shape[1])
            p = src[ys[py]:ys[py] + kh, xs[px]:xs[px] + kw]
            if (y > 0 or x > 0) and kh == k and kw == k:
                _blend_patch(canvas, p, y, x, ov if y > 0 else 0,
                             ov if x > 0 else 0)
            else:
                canvas[y:y + kh, x:x + kw] = p
    return Image.fromarray(np.clip(canvas * 255, 0, 255).astype(np.uint8))


def repeat_score(img, min_shift: int = 12) -> float:
    """How periodic an image is, 0 (no repetition) to 1 (exactly tiled).

    Synthesis collapsing into tiling is the characteristic failure of this
    method, so it needs a number. An earlier version compared fixed blocks and
    was useless: it could only see repetition at multiples of its own block
    size, and scored a literal 3x3 tiling as 0.000 because the tile period was
    not a multiple of 32.

    Autocorrelation has no such blind spot -- it answers at every lag at once.
    The image is correlated with itself by FFT, and the strongest peak that is
    not the origin is reported. A tiled image peaks at its period; a well
    quilted one has nothing to peak on.
    """
    a = _arr(img)
    g = a.mean(axis=2).astype(np.float64)
    g -= g.mean()
    if g.std() < 1e-8:
        return 1.0                                   # a flat image is maximally repetitive
    F = np.fft.rfft2(g)
    ac = np.fft.irfft2(F * np.conj(F), s=g.shape)
    ac /= ac[0, 0]
    H, W = ac.shape
    dy = np.minimum(np.arange(H), H - np.arange(H))[:, None]
    dx = np.minimum(np.arange(W), W - np.arange(W))[None, :]
    far = (dy >= min_shift) | (dx >= min_shift)
    near_origin = (dy < min_shift) & (dx < min_shift)
    far &= ~near_origin
    return float(np.clip(ac[far].max(), 0.0, 1.0)) if far.any() else 0.0


class TextureStats(dict):
    """Measured properties of a texture, so synthesis can be checked not eyed."""

    def __str__(self):
        return (f"texture {self['size'][0]}x{self['size'][1]}  "
                f"mean {self['mean']:.3f}  contrast {self['contrast']:.3f}  "
                f"detail {self['detail']:.4f}  repeat {self['repeat']:.3f}")


def measure(img, block: int = 32) -> TextureStats:
    """Mean, contrast, high-frequency detail and repetition.

    The point is comparability: a synthesised texture should sit close to its
    sample on all of these. Drifting mean means the quilt is favouring bright
    patches; collapsed detail means it went soft; high repeat means it tiled.
    """
    from ._imageops import bilinear  # noqa: F401  (kept for parity of imports)
    a = _arr(img)
    g = a.mean(axis=2)
    from .image2motion import _box
    hf = float(np.abs(g - _box(g, 2)).mean())
    return TextureStats(size=[a.shape[1], a.shape[0]],
                        mean=round(float(g.mean()), 4),
                        contrast=round(float(g.std()), 4),
                        detail=round(hf, 5),
                        repeat=round(repeat_score(a, block), 4))
