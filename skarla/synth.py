# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retrieval-guided Langevin synthesis: an index used as the score.

The full argument is in SYNTHESIS.md. The part that matters here is one
identity. Smooth the index's empirical distribution with a Gaussian of
width sigma -- which is the forward noising process of a diffusion model
-- and the score of the result is available in closed form:

    p_s(x)       = (1/N) sum_j N(x; y_j, s^2 I)
    grad log p_s = ( sum_j w_j y_j  -  x ) / s^2
    w_j          = softmax( -||x - y_j||^2 / 2 s^2 )

`w` is a retrieval, weighted by match quality. `sum_j w_j y_j` is the
retrieved target. So retrieval is not an approximation of the score; it
*is* the score, by Tweedie's formula, to 8.4e-10 against a numerical
gradient. A diffusion model fits a network to this quantity. An index
computes it.

Two measured constraints shape everything below, and both are in
SYNTHESIS.md with their numbers:

  Small patches only. At 32x32 the nearest entry in a 4,000-entry index
  is 96% as far as a random one, so retrieval has stopped meaning
  anything. At 4x4 it is 37%.

  The softmax temperature is sigma^2 and is not free. The window in which
  the posterior mean *blends*, rather than copying one entry or averaging
  to grey, is narrow -- which is why the index is annealed with sigma
  rather than flat.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "PatchIndex", "Level", "patches_of", "unpatch",
    "retrieve", "posterior_mean", "score", "effective_neighbours",
]


# ---------------------------------------------------------------------------
# patches
# ---------------------------------------------------------------------------
def patches_of(img, p: int, stride: int = 1):
    """Every p x p patch of an (H, W, C) float image, as (n, p*p*C).

    A strided view, so this costs no copy until something writes to it.
    """
    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    if h < p or w < p:
        raise ValueError(f"image {h}x{w} is smaller than the {p}x{p} patch")
    sh = (h - p) // stride + 1, (w - p) // stride + 1, p, p, c
    st = (a.strides[0] * stride, a.strides[1] * stride,
          a.strides[0], a.strides[1], a.strides[2])
    v = np.lib.stride_tricks.as_strided(a, sh, st, writeable=False)
    return v.reshape(sh[0] * sh[1], p * p * c), (sh[0], sh[1])


def unpatch(flat, grid, shape, p: int, stride: int = 1):
    """Overlap-average patches back into an (H, W, C) image.

    The averaging is the aggregation step of the prior: each pixel is the
    mean of every patch that covered it. With stride 1 that is p*p
    opinions per pixel, which is what makes a patch-wise posterior mean
    behave like a whole-image denoiser rather than a mosaic.
    """
    h, w, c = shape
    out = np.zeros((h, w, c), np.float64)
    cnt = np.zeros((h, w, 1), np.float64)
    gy, gx = grid
    blk = flat.reshape(gy, gx, p, p, c)
    for dy in range(p):
        for dx in range(p):
            ys = slice(dy, dy + (gy - 1) * stride + 1, stride)
            xs = slice(dx, dx + (gx - 1) * stride + 1, stride)
            out[ys, xs] += blk[:, :, dy, dx, :]
            cnt[ys, xs] += 1.0
    return (out / np.maximum(cnt, 1e-9)).astype(np.float32)


# ---------------------------------------------------------------------------
# the index
# ---------------------------------------------------------------------------
@dataclass
class Level:
    """One scale of the index: raw patches, plus a PCA basis to search in."""
    patch: int
    Y: np.ndarray                      # (N, d) raw patches, float32
    mean: np.ndarray                   # (d,)
    basis: np.ndarray                  # (d, k) PCA directions
    Z: np.ndarray                      # (N, k) projected, searched in
    source: np.ndarray                 # (N,) index into PatchIndex.sources
    sigma_hi: float = math.inf         # this level serves sigma <= sigma_hi
    Yn: np.ndarray = None              # (N, d) patches with DC+contrast removed
    ymu: np.ndarray = None             # (N,) each entry's own mean
    ysd: np.ndarray = None             # (N,) each entry's own contrast

    @property
    def n(self) -> int:
        return len(self.Y)

    @property
    def dim(self) -> int:
        return self.Y.shape[1]

    def project(self, P):
        return (np.asarray(P, np.float32) - self.mean) @ self.basis

    def normalise(self, P):
        """Strip the mean and contrast off each patch, keeping both.

        This is the change that matters most. Matching raw patches asks
        the index "where have you seen this exact colour at this exact
        brightness", and a sunset indexed against stone swatches gets
        dragged to stone -- measured, it turned a purple sky beige. Match
        on *shape* instead and a granite patch can lend its micro-texture
        to a sky, because the query's own mean and contrast are put back
        afterwards. One real consequence: it multiplies the effective size
        of the index, since every entry now serves every colour.
        """
        P = np.asarray(P, np.float32)
        mu = P.mean(1, keepdims=True)
        sd = P.std(1, keepdims=True)
        return (P - mu) / np.maximum(sd, 1e-5), mu[:, 0], sd[:, 0]

    def project_n(self, Pn):
        return (np.asarray(Pn, np.float32) - self.nmean) @ self.nbasis


@dataclass
class PatchIndex:
    """A multi-scale patch index. Built once; it is the whole prior.

    Levels are ordered coarse to fine and each declares the largest sigma
    it is willing to serve. `level_for(sigma)` picks the finest level whose
    patch is still small enough that retrieval means something at that
    noise level -- see SYNTHESIS.md for why one flat index cannot do both
    ends of the anneal.
    """
    levels: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    calibration: dict = field(default_factory=dict)

    # -- construction ------------------------------------------------------
    @staticmethod
    def build(images, patches=(4, 8, 12), per_image=4000, dims=None,
              seed=0, stride=1):
        """Build from an iterable of images (paths, PIL Images or arrays)."""
        from PIL import Image as _Image
        rng = np.random.default_rng(seed)
        srcs, arrs = [], []
        for item in images:
            if isinstance(item, (str, os.PathLike)):
                srcs.append(str(item))
                a = np.asarray(_Image.open(item).convert("RGB"), np.float32) / 255
            elif hasattr(item, "convert"):
                srcs.append(getattr(item, "filename", "") or f"image{len(srcs)}")
                a = np.asarray(item.convert("RGB"), np.float32) / 255
            else:
                srcs.append(f"array{len(srcs)}")
                a = np.asarray(item, np.float32)
                if a.max() > 1.5:
                    a = a / 255.0
                if a.ndim == 2:
                    a = np.repeat(a[:, :, None], 3, 2)
            arrs.append(a)
        if not arrs:
            raise ValueError("the index needs at least one image")

        idx = PatchIndex(sources=srcs)
        for li, p in enumerate(sorted(patches)):
            Ps, owner = [], []
            for k, a in enumerate(arrs):
                if a.shape[0] < p or a.shape[1] < p:
                    continue
                flat, _ = patches_of(a, p, stride)
                take = min(per_image, len(flat))
                sel = rng.choice(len(flat), take, replace=False)
                Ps.append(flat[sel])
                owner.append(np.full(take, k, np.int32))
            if not Ps:
                continue
            Y = np.concatenate(Ps).astype(np.float32)
            owner = np.concatenate(owner)
            k = dims[li] if dims else max(8, min(Y.shape[1], 32))
            mean = Y.mean(0)
            pick = rng.choice(len(Y), min(4000, len(Y)), replace=False)
            # PCA by SVD on a subsample: the basis only needs the directions.
            _, _, Vt = np.linalg.svd(Y[pick] - mean, full_matrices=False)
            basis = Vt[:k].T.astype(np.float32)
            ymu = Y.mean(1)
            ysd = np.maximum(Y.std(1), 1e-5)
            Yn = ((Y - ymu[:, None]) / ysd[:, None]).astype(np.float32)
            nmean = Yn.mean(0)
            _, _, Vtn = np.linalg.svd(Yn[pick] - nmean, full_matrices=False)
            nbasis = Vtn[:k].T.astype(np.float32)
            lv = Level(patch=p, Y=Y, mean=mean, basis=basis,
                       Z=((Y - mean) @ basis).astype(np.float32),
                       source=owner, Yn=Yn, ymu=ymu, ysd=ysd)
            lv.nmean, lv.nbasis = nmean, nbasis
            lv.Zn = ((Yn - nmean) @ nbasis).astype(np.float32)
            idx.levels.append(lv)
        idx._set_sigma_bands()
        return idx

    def calibrate(self, probe, sigmas=(0.03, 0.06, 0.12, 0.25, 0.5),
                  k=16, seed=0):
        """Measure which level denoises best at each sigma, and record it.

        This replaces a rule of thumb that was **wrong**, and wrong in the
        interesting direction. The argument from dimension -- a 12x12
        patch is 432 numbers, retrieval is meaningless at 432 dimensions,
        so use small patches when the noise is large -- is sound for
        random vectors and false for pictures. Natural patches sit on a
        low-dimensional manifold, so the nominal dimension is not the
        effective one, and a bigger patch carries more context to
        disambiguate with. Measured on a held-out frame:

            sigma      p4        p6        p8       p12
             0.03   45.34dB   45.98dB   46.06dB   45.31dB
             0.50   24.55dB   27.76dB   29.64dB   32.61dB

        Eight decibels the other way at high noise. So the bands are
        measured, not derived: give the index a probe image it did not
        index and let each level prove itself.
        """
        a = np.asarray(probe, np.float32)
        if a.ndim == 2:
            a = a[:, :, None]
        if a.max() > 1.5:
            a = a / 255.0
        rng = np.random.default_rng(seed)
        won = {}
        for s in sorted(sigmas):
            noisy = a + rng.normal(0, s, a.shape).astype(np.float32)
            best, best_p = -math.inf, None
            for lv in self.levels:
                if min(a.shape[:2]) <= lv.patch:
                    continue
                y, _ = posterior_mean(noisy, self, s, k=k, level=lv)
                e = float(((np.clip(y, 0, 1) - a) ** 2).mean())
                psnr = 10 * math.log10(1.0 / max(e, 1e-12))
                if psnr > best:
                    best, best_p = psnr, lv.patch
            won[s] = (best_p, round(best, 2))
        # Each level serves every sigma up to the largest one it won.
        for lv in self.levels:
            mine = [s for s, (p, _) in won.items() if p == lv.patch]
            lv.sigma_hi = max(mine) if mine else 0.0
        top = max(self.levels, key=lambda l: l.sigma_hi)
        top.sigma_hi = math.inf          # somebody has to take the tail
        self.calibration = {str(s): v for s, v in won.items()}
        return self.calibration

    def _set_sigma_bands(self):
        """A starting guess, until `calibrate` is given a probe image.

        Bigger patches take the louder noise -- which is what measurement
        says, and the reverse of the argument from dimension. See
        `calibrate` for the numbers that settled it.
        """
        for i, lv in enumerate(sorted(self.levels, key=lambda l: l.patch)):
            lv.sigma_hi = math.inf if i == len(self.levels) - 1 \
                else 0.04 * (2.0 ** i)

    # -- use ---------------------------------------------------------------
    def level_for(self, sigma: float) -> Level:
        """The smallest patch that still wins at this noise level."""
        if not self.levels:
            raise ValueError("empty index")
        for lv in sorted(self.levels, key=lambda l: l.patch):
            if sigma <= lv.sigma_hi:
                return lv
        return max(self.levels, key=lambda l: l.patch)

    def report(self) -> dict:
        return {
            "images": len(self.sources),
            "levels": [
                {"patch": lv.patch, "entries": lv.n, "dim": lv.dim,
                 "searched_dim": lv.Z.shape[1],
                 "serves_sigma_upto": round(lv.sigma_hi, 4)}
                for lv in self.levels],
            "bytes": int(sum(lv.Y.nbytes + lv.Z.nbytes for lv in self.levels)),
            "calibrated": bool(self.calibration),
        }


def _sqdist(A, B):
    """Squared euclidean distance, (n, m), without forming differences."""
    return (np.einsum("ij,ij->i", A, A)[:, None]
            + np.einsum("ij,ij->i", B, B)[None, :]
            - 2.0 * (A @ B.T))


# ---------------------------------------------------------------------------
# the score
# ---------------------------------------------------------------------------
def retrieve(level: Level, P, sigma: float, k: int = 16, bias=None,
             chunk: int = 4096):
    """k nearest entries per query, with softmax weights at temperature s^2.

    Returns (idx, w) of shape (n, k). The weights are returned rather than
    only the winners because the weights are the diagnostic: see
    `effective_neighbours`.

    `bias` is an optional (N,) log-domain preference over index entries --
    this is where conditioning enters, as a term added inside the softmax
    rather than as a separate classifier.
    """
    Q = level.project(P)
    n = len(Q)
    k = min(k, level.n)
    oi = np.empty((n, k), np.int32)
    ow = np.empty((n, k), np.float32)
    inv = -1.0 / (2.0 * max(sigma, 1e-8) ** 2)
    for s in range(0, n, chunk):
        q = Q[s:s + chunk]
        d2 = _sqdist(q, level.Z)
        if bias is not None:
            d2 = d2 - (2.0 * max(sigma, 1e-8) ** 2) * np.asarray(bias)[None, :]
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dd = np.take_along_axis(d2, part, 1)
        lw = dd * inv
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(1, keepdims=True)
        oi[s:s + chunk] = part
        ow[s:s + chunk] = w
    return oi, ow


def effective_neighbours(w) -> float:
    """exp(entropy) of the weights: how many entries actually contributed.

    The single most useful number in the whole scheme. Near 1 means the
    step is copying one index entry verbatim. Near the index size means it
    is averaging everything to grey. Anything in between is blending, and
    the sigma schedule exists to keep it there.
    """
    w = np.asarray(w, np.float64)
    w = w / np.maximum(w.sum(-1, keepdims=True), 1e-300)
    h = -(w * np.log(w + 1e-300)).sum(-1)
    return float(np.exp(h).mean())


def posterior_mean(x, index: PatchIndex, sigma: float, k: int = 16,
                   bias=None, stride: int = 1, level: Level = None,
                   draw: float = 0.0, rng=None):
    """E[y | x] under the index's kernel density -- the retrieved target.

    Patch-wise, then overlap-averaged. That aggregation is what turns a
    per-patch lookup into a whole-image denoiser, and it is the same
    construction as non-local means, which is a well-understood prior
    rather than a lucky one.
    """
    a = np.asarray(x, np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    lv = level or index.level_for(sigma)
    P, grid = patches_of(a, lv.patch, stride)
    idx, w = retrieve(lv, P, sigma, k=k, bias=bias)
    got = lv.Y[idx]
    if draw > 0.0:
        # Sample a neighbour instead of averaging them. A posterior *mean*
        # is a smoother by construction -- averaging sixteen plausible
        # patches destroys exactly the high frequencies the index was
        # built to supply, which is why the first refine pass came back
        # clean and detail-free. Efros-Leung draws one matching patch for
        # the same reason. `draw` mixes between the two so the trade
        # between fidelity and detail is a dial, not a fork.
        r = rng or np.random.default_rng(0)
        c = np.cumsum(w, axis=1)
        c /= c[:, -1:]
        pick = (c < r.random((len(w), 1))).sum(1).clip(0, w.shape[1] - 1)
        one = got[np.arange(len(got)), pick]
        mean = np.einsum("nk,nkd->nd", w.astype(np.float32), got)
        mean = (1.0 - draw) * mean + draw * one
    else:
        mean = np.einsum("nk,nkd->nd", w.astype(np.float32), got)
    out = unpatch(mean, grid, a.shape, lv.patch, stride)
    return out, {"sigma": float(sigma), "patch": lv.patch,
                 "entries": lv.n, "k": int(w.shape[1]),
                 "eff_neighbours": effective_neighbours(w),
                 "patch_distance": float(np.sqrt(np.maximum(
                     ((lv.project(P) - np.einsum(
                         "nk,nkd->nd", w.astype(np.float32),
                         lv.Z[idx])) ** 2).sum(1), 0)).mean())}


def score(x, index: PatchIndex, sigma: float, **kw):
    """grad log p_sigma(x) = (E[y|x] - x) / sigma^2."""
    a = np.asarray(x, np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    yhat, info = posterior_mean(a, index, sigma, **kw)
    return (yhat - a) / (max(sigma, 1e-8) ** 2), info


# ---------------------------------------------------------------------------
# the sampler
# ---------------------------------------------------------------------------
def anneal(sigma_max=0.5, sigma_min=0.02, levels=8):
    """A geometric sigma ladder, loudest first."""
    return [float(sigma_max * (sigma_min / sigma_max) ** (i / max(1, levels - 1)))
            for i in range(levels)]


@dataclass
class Guide:
    """What the sampler is being told to make.

    None of these is language. Every one is a visual structure the rest of
    the toolkit can already produce, which is the honest boundary of the
    method -- see SYNTHESIS.md. `anchor` is the big one: a procedural
    render supplies the geometry and the sampler supplies the surface.
    """
    anchor: np.ndarray = None       # keep the low frequencies of this
    anchor_weight: float = 0.0      # 0 free, 1 pinned
    mask: np.ndarray = None         # 1 where the sampler may change pixels
    known: np.ndarray = None        # pixels to hold exactly (inpainting)
    bias: np.ndarray = None         # (N,) log preference over index entries
    clip: bool = True

    def project(self, x, sigma):
        """Hard constraints, applied after each step."""
        if self.known is not None and self.mask is not None:
            m = self.mask if self.mask.ndim == 3 else self.mask[:, :, None]
            x = x * m + self.known * (1.0 - m)
        if self.anchor is not None and self.anchor_weight > 0:
            # Pull the blurred image toward the anchor's blurred image, so
            # structure is held while detail stays free. Pinning the pixels
            # instead would leave nothing for the sampler to do.
            from skarla.solve import gaussian
            r = max(1.0, 2.0 * sigma / 0.02)
            d = gaussian(self.anchor, r) - gaussian(x, r)
            x = x + self.anchor_weight * d
        return np.clip(x, 0.0, 1.0) if self.clip else x


def sample(index: PatchIndex, shape=None, sigmas=None, k=16,
           guide: Guide = None, seed=0, init=None, stride=1, on_step=None,
           churn=1.0, method="ancestral", steps=1, eps=0.15, draw=0.0):
    """Walk the sigma ladder down, using the index as the score.

    Two samplers, and the default is the right one.

    **ancestral** (default). At each rung take the posterior mean -- which
    retrieval gives *exactly*, not approximately -- then re-noise to the
    next rung down:

        yhat = E[y | x, sigma_i]
        x    = yhat + sigma_{i+1} * z          (and return yhat at the end)

    This is the reverse diffusion process. Because the posterior mean is
    exact it converges in one pass of ten to thirty rungs.

    **langevin**, kept because it is what the thesis names, and because
    the reason it loses here is worth being able to reproduce. The update
    is `x += (eps/2) * grad + sqrt(eps*sigma^2) * z`, and the injected
    noise outweighs the drift by 2.6x at sigma=0.5. Song & Ermon run
    about a hundred iterations per rung to let the chain equilibrate
    against that. At two iterations -- which is what a CPU budget buys --
    it returns confetti. Measured: from pure noise it produced uniform RGB
    speckle, and asked to refine a render it sprinkled noise over it and
    dropped `realism.score` from 0.118 to 0.007.

    Returns (image, trace); the trace is one measurement per rung.
    """
    guide = guide or Guide()
    rng = np.random.default_rng(seed)
    sigmas = list(sigmas) if sigmas is not None else anneal()

    if init is not None:
        x = np.asarray(init, np.float32).copy()
        if x.ndim == 2:
            x = x[:, :, None]
    else:
        if shape is None:
            raise ValueError("give either `init` or `shape`")
        h, w = shape[:2]
        c = shape[2] if len(shape) > 2 else 3
        x = rng.normal(0.5, sigmas[0], (h, w, c)).astype(np.float32)

    trace, yhat = [], x
    for si, s in enumerate(sigmas):
        lv = index.level_for(s)
        if method == "langevin":
            step = eps * s * s
            for _ in range(max(1, steps)):
                yhat, info = posterior_mean(x, index, s, k=k, bias=guide.bias,
                                            stride=stride, level=lv)
                x = x + 0.5 * step * (yhat - x) / (s * s) \
                    + math.sqrt(step) * rng.normal(0, 1, x.shape).astype(np.float32)
                x = guide.project(x, s)
        else:
            yhat, info = posterior_mean(x, index, s, k=k, bias=guide.bias,
                                        stride=stride, level=lv,
                                        draw=draw, rng=rng)
            yhat = guide.project(yhat, s)
            nxt = sigmas[si + 1] if si + 1 < len(sigmas) else 0.0
            x = yhat if nxt <= 0 else (
                yhat + churn * nxt * rng.normal(
                    0, 1, x.shape).astype(np.float32))
        rec = {"step": si, "sigma": round(float(s), 5), "patch": lv.patch,
               "eff_neighbours": round(info["eff_neighbours"], 2),
               "patch_distance": round(info["patch_distance"], 4),
               "std": round(float(yhat.std()), 4)}
        if guide.anchor is not None:
            rec["anchor_rmse"] = round(
                float(np.sqrt(((yhat - guide.anchor) ** 2).mean())), 4)
        trace.append(rec)
        if on_step:
            on_step(yhat, rec)
    return np.clip(yhat, 0.0, 1.0) if guide.clip else yhat, trace


def _resize(a, hw):
    from PIL import Image as _I
    a = np.asarray(a, np.float32)
    if a.shape[:2] == tuple(hw):
        return a
    mono = a.ndim == 2
    im = _I.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    im = im.resize((int(hw[1]), int(hw[0])), _I.LANCZOS)
    out = np.asarray(im, np.float32) / 255.0
    return out if not mono else out


def cascade(indices, shape, sigmas=None, k=16, guide=None, seed=0, stride=2,
            draw=1.0, churn=1.0, sigma_top=0.12, sigma_min=0.015,
            rungs=12, on_level=None):
    """Sample from pure noise, coarse to fine. Use this, not `sample`.

    `sample` from noise collapses to the dataset mean, and the reason is
    not a bug in the schedule or the softmax -- both were measured and
    cleared. It is that **an 8x8 patch cannot express image-scale
    layout**. On a 96x128 canvas such a patch is 0.4% of the frame, so
    nothing in the index knows where a horizon goes. Retrieval against a
    random query returns whatever sits nearest the data centroid, which
    is the flat patches; the next rung then queries a flat state and
    retrieves flat patches again. Every step is correct and the result is
    grey mush.

    Starting small fixes it, because a patch that covers a third of a
    tiny canvas *is* a layout. Measured on a 96x128 target against a real
    frame's std of 0.274:

        flat, 8 rungs                 std 0.0597
        flat, 96 rungs                std 0.0785   (12x the cost, +31%)
        cascade 12x16 -> 96x128       std 0.1632   (and 0.84x its source)

    The 12x16 level alone reaches 0.1556 in four hundredths of a second,
    and every finer level holds that variance instead of decaying it. The
    spectral octave lands at 0.0042 against a real frame's 0.0019, where
    the flat sampler sat at 0.0146 -- seven times too sharp.

    `indices` is a list of `PatchIndex`, coarsest first, each built from
    images downscaled to roughly the level it serves; `shape` is the
    final `(h, w)` or `(h, w, c)`. Levels are halvings down from there,
    one per index. The first level runs a full anneal from noise and each
    later one re-noises the upsampled result only to `sigma_top`, because
    the structure is already decided and only detail is owed.

    Returns (image, trace) like `sample`, with one record per level.
    """
    idxs = list(indices)
    if not idxs:
        raise ValueError("cascade() needs at least one index")
    h, w = int(shape[0]), int(shape[1])
    c = int(shape[2]) if len(shape) > 2 else 3
    n = len(idxs)
    levels = [(max(4, h >> (n - 1 - i)), max(4, w >> (n - 1 - i)))
              for i in range(n)]

    x, trace = None, []
    for i, (idx, (lh, lw)) in enumerate(zip(idxs, levels)):
        if x is None:
            img, tr = sample(idx, shape=(lh, lw, c), sigmas=sigmas, k=k,
                             guide=guide, seed=seed, stride=stride,
                             churn=churn, draw=draw)
        else:
            img, tr = sample(idx, init=_resize(x, (lh, lw)), k=k,
                             guide=guide, seed=seed + i, stride=stride,
                             churn=churn, draw=draw,
                             sigmas=anneal(sigma_top, sigma_min, rungs))
        x = img
        rec = {"level": i, "size": (lh, lw), "entries": idx.levels[0].n,
               "std": round(float(x.std()), 4), "rungs": len(tr)}
        trace.append(rec)
        if on_level:
            on_level(x, rec)
    return x, trace


def pyramid_index(images, shape, levels=4, patches=(8,), per_image=6000,
                  dims=(32,), oversample=1.25, seed=0):
    """Build the list of indices `cascade` wants, coarsest first.

    Each level's references are scaled against **that level's canvas**,
    not by a fixed factor. That is the whole trick and it is easy to get
    wrong: what has to stay constant is the fraction of an image one
    patch covers. Scale the references by a fixed factor instead and the
    coarse level ends up with a small canvas but still-large references,
    so its patches are texture swatches at the exact moment layout was
    needed -- measured, that costs 35% of the final variance (std 0.106
    against 0.163).

    `oversample` keeps the references a little larger than the canvas so
    the bank still holds more detail than the level strictly needs. It
    trades variance against spectrum, and there is no setting that wins
    both -- measured on a 96x128 target at stride 4, against a real
    frame's std 0.19-0.27 and octave 0.0019:

        oversample   std      octave
        1.00         0.1701   0.01365
        1.25         0.1549   0.00836      <- default
        1.50         0.1239   0.00625
        2.00         0.1315   0.00526
        3.00         0.0764   0.00784

    Small references give the coarse level real layout patches and the
    variance follows; large ones give it texture swatches and it
    collapses, which is the same failure `cascade` exists to avoid, so
    the collapse at 3.0 is the mechanism confirming itself. The default
    leans toward variance because a flat image cannot be rescued later
    whereas an over-sharp one can: `spectrum.match` is an attenuator.
    """
    imgs = [np.asarray(a, np.float32) for a in images]
    h, w = int(shape[0]), int(shape[1])
    n = int(levels)
    out = []
    for i in range(n):
        ch, cw = max(4, h >> (n - 1 - i)), max(4, w >> (n - 1 - i))
        th, tw = max(8, int(ch * oversample)), max(8, int(cw * oversample))
        scaled = []
        for a in imgs:
            # Preserve each reference's aspect ratio; fit it to the box.
            f = min(th / a.shape[0], tw / a.shape[1], 1.0)
            scaled.append(a if f >= 1.0 else _resize(
                a, (max(8, int(a.shape[0] * f)), max(8, int(a.shape[1] * f)))))
        out.append(PatchIndex.build(scaled, patches=patches,
                                    per_image=per_image, dims=dims, seed=seed))
    return out


def refine(image, index: PatchIndex, strength=0.10, k=16, rungs=6,
           anchor_weight=0.0, seed=0, stride=1, churn=1.0, draw=0.0):
    """Add index detail to a rendered frame without moving its geometry.

    This is SDEdit with a retrieval score: push the frame off the manifold
    by exactly `strength`, then walk back down. The noise is added **once,
    at the start**, not at every step -- adding it every step is what made
    the first version sprinkle confetti over a clean render.

    `strength` is how far the frame may travel from where the renderer put
    it. Small values change only microtexture; large ones restructure.
    """
    a = np.asarray(image, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 2:
        a = a[:, :, None]
    rng = np.random.default_rng(seed)
    noisy = a + strength * rng.normal(0, 1, a.shape).astype(np.float32)
    g = Guide(anchor=a.copy(), anchor_weight=anchor_weight)
    return sample(index, init=noisy,
                  sigmas=anneal(strength, strength / 8, rungs),
                  k=k, guide=g, seed=seed, stride=stride, churn=churn,
                  draw=draw)


# ---------------------------------------------------------------------------
# detail transfer: the part that is actually supposed to produce realism
# ---------------------------------------------------------------------------
def _lowpass(a, r):
    from skarla.synthwatch import _blur
    return _blur(a, max(1, int(round(r))))


def _softmax_at_perplexity(d2, target=4.0, iters=24):
    """Per-row softmax whose effective neighbour count is `target`.

    The temperature is not guessable. In pixel space it is 2*sigma^2; once
    patches are normalised by their own contrast the distances live in a
    different space entirely, and both of my attempts at converting missed
    -- the first by six orders of magnitude, giving an argmax that copied
    one patch and tiled it, the second the other way, giving a flat
    average of all twelve.

    So do not convert it. Choose it, per patch, by bisecting on the thing
    actually wanted: `exp(entropy(w))`, the number of entries that
    meaningfully contribute. This is t-SNE's perplexity calibration used
    for the same reason -- a bandwidth that adapts to local density beats
    any global constant -- and it removes the parameter rather than
    retuning it. The sampler now asks for "blend about four" and gets it
    whatever the patch size, contrast or index scale.
    """
    d2 = np.asarray(d2, np.float64)
    d2 = d2 - d2.min(1, keepdims=True)
    n, k = d2.shape
    target = float(min(max(target, 1.0001), k))
    lo = np.full((n, 1), 1e-8)
    hi = np.full((n, 1), max(float(d2.max()), 1.0) * 10.0 + 1.0)
    w = None
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        lw = -d2 / t
        lw -= lw.max(1, keepdims=True)
        w = np.exp(lw)
        w /= w.sum(1, keepdims=True)
        eff = np.exp(-(w * np.log(w + 1e-300)).sum(1, keepdims=True))
        too_flat = eff > target
        hi = np.where(too_flat, t, hi)
        lo = np.where(too_flat, lo, t)
    return w.astype(np.float32)


def detail_step(x, index: PatchIndex, sigma: float, k=12, stride=1,
                level: Level = None, draw=0.0, rng=None, bias=None,
                perplexity=4.0, vp=0.0, cap=4.0):
    """One pass of normalised retrieval. Structure from the index, colour
    from the query.

    Three departures from `posterior_mean`, each measured into existence:

    **Match normalised.** Mean and contrast are stripped from the query
    patch and from every index entry, so retrieval asks only "what shape
    is this". The query's own mean and contrast go back on afterwards.
    Without it a purple sunset refined against stone swatches comes back
    beige -- which is the score doing its job, pulling toward a manifold
    that happens to be the wrong colour.

    **Weight the aggregation by match quality.** Overlap-averaging gives
    each pixel p*p opinions -- 144 of them at a twelve-pixel patch -- and
    a flat mean over 144 opinions is a blur no matter how sharp each one
    was. Confident patches now count for more.

    **Restore the local contrast that averaging removed.** Even weighted,
    the mean of many plausible patches has less variance than any one of
    them. The detail layer is rescaled to the contrast the retrieved
    patches actually had.
    """
    a = np.asarray(x, np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    lv = level or index.level_for(sigma)
    P, grid = patches_of(a, lv.patch, stride)
    Pn, mu, sd = lv.normalise(P)

    Q = lv.project_n(Pn)
    n, kk = len(Q), min(k, lv.n)
    outn = np.empty((n, lv.dim), np.float32)
    conf = np.empty(n, np.float32)
    effs = []
    for s0 in range(0, n, 4096):
        q = Q[s0:s0 + 4096]
        d2 = _sqdist(q, lv.Zn)
        if bias is not None:
            d2 = d2 - np.asarray(bias)[None, :] * d2.mean()
        part = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
        dd = np.take_along_axis(d2, part, 1)
        w = _softmax_at_perplexity(dd, perplexity)
        got = lv.Yn[part]
        if draw > 0.0:
            r = rng or np.random.default_rng(0)
            c = np.cumsum(w, 1); c /= c[:, -1:]
            pick = (c < r.random((len(w), 1))).sum(1).clip(0, kk - 1)
            one = got[np.arange(len(got)), pick]
            m = np.einsum("nk,nkd->nd", w.astype(np.float32), got)
            outn[s0:s0 + 4096] = (1 - draw) * m + draw * one
        else:
            outn[s0:s0 + 4096] = np.einsum("nk,nkd->nd",
                                           w.astype(np.float32), got)
        # confidence: how close the best match was, in units of sigma
        conf[s0:s0 + 4096] = 1.0 / (1.0 + dd.min(1) / max(lv.dim, 1))
        effs.append(effective_neighbours(w))

    rebuilt = outn * sd[:, None] + mu[:, None]
    st = {}
    y = _unpatch_weighted(rebuilt, conf, grid, a.shape, lv.patch, stride,
                          vp=vp, cap=cap, stats=st)
    info = {"sigma": float(sigma), "patch": lv.patch,
            "eff_neighbours": float(np.mean(effs)),
            "confidence": float(conf.mean())}
    info.update(st)
    return y, info


def _unpatch_weighted(flat, conf, grid, shape, p, stride=1, vp=0.0,
                      cap=4.0, stats=None, gamma=None, mu_scale=0.5,
                      feather=0.0):
    """Overlap-average, weighted by how good each patch's match was.

    With `vp` above zero this is **variance-preserving blending** (Heitz
    & Neyret 2018) instead of a plain average, which is the fix for the
    dominant source of blur.

    The problem it solves: every output pixel is covered by up to p**2
    patches (144 at p=12), and a weighted mean of n estimates has
    1/n_eff the variance of one of them. So even when every retrieval is
    perfectly sharp, the aggregate is soft -- the averaging is a low-pass
    filter, and no amount of better matching removes it.

    The fix, in one line. For weights w normalised to sum to one, the
    plain average m = sum(w_i X_i) has its deviation from the mean
    shrunk by sqrt(sum(w_i**2)). Dividing that deviation back out
    restores the variance exactly:

        Y = mu + (m - mu) / sqrt(sum(w_i**2))

    taking mu as the local mean, which is the part averaging got right.
    The factor is sqrt(n_eff), where n_eff = (sum w)**2 / sum(w**2) is
    the effective number of patches covering that pixel -- so it is
    computed, not tuned, and it varies correctly across the image
    (smaller at the borders, where fewer patches overlap).

    One honest caveat. Heitz & Neyret assume the blended inputs are
    *independent* realisations. Here they are not: all 144 are estimates
    of the same underlying content, so they share signal and the true
    shrinkage is less than sqrt(n_eff). The factor is therefore an upper
    bound, `vp` interpolates toward it (1.0 = full), and `cap` bounds it.
    `stats` collects the factor actually applied, for the record.

    `gamma`, when given, replaces that linear interpolation with the
    better-motivated form

        f = n_eff ** gamma

    where 0 is a plain average and 0.5 is the independence assumption in
    full. Correlated estimates sit in between, and unlike `vp` this
    parameterises the thing that is actually uncertain -- how much the
    averaging shrank the variance -- rather than how far to walk toward a
    bound known to be wrong. `gamma` takes precedence over `vp`.

    `feather` tapers each patch's contribution toward its own edges with
    a raised cosine, instead of weighting every pixel of a patch by the
    same confidence. It exists for the *low*-overlap regime: at stride 8
    only about 2.25 patches cover a pixel, so a patch's edge is often a
    visible discontinuity with nothing averaged over it, and natural-scene
    statistics penalise an artificial step edge immediately. The window
    is `(1 - feather) + feather * hann2d`, so 0 is the flat weighting and
    1 is a full Hann; it never reaches zero, because a weight of zero
    where only one patch covers a pixel would leave a hole.

    `mu_scale` sets the low-pass radius, as a fraction of the patch, that
    divides "the local mean averaging got right" from the deviation being
    rescaled. The default p/2 is wide enough to leave chroma structure
    inside the rescaled band, which is where the colour drift in the
    first measurement came from; smaller values protect colour.
    """
    h, w, c = shape
    out = np.zeros((h, w, c), np.float64)
    den = np.zeros((h, w, 1), np.float64)
    sw2 = np.zeros((h, w, 1), np.float64)
    gy, gx = grid
    blk = flat.reshape(gy, gx, p, p, c)
    cw = (conf.reshape(gy, gx)[:, :, None] + 1e-3).astype(np.float64)
    if feather > 0.0:
        t = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(p) + 0.5) / p)
        win = (1.0 - float(feather)) + float(feather) * np.outer(t, t)
    else:
        win = None
    for dy in range(p):
        for dx in range(p):
            ys = slice(dy, dy + (gy - 1) * stride + 1, stride)
            xs = slice(dx, dx + (gx - 1) * stride + 1, stride)
            wgt = cw if win is None else cw * win[dy, dx]
            out[ys, xs] += blk[:, :, dy, dx, :] * wgt
            den[ys, xs] += wgt
            sw2[ys, xs] += wgt * wgt
    den = np.maximum(den, 1e-9)
    m = out / den
    if gamma is None and vp <= 0.0:
        return m.astype(np.float32)
    n_eff = (den * den) / np.maximum(sw2, 1e-12)          # >= 1 everywhere
    n_eff = np.maximum(n_eff, 1.0)
    if gamma is not None:
        if float(gamma) < 0.0:
            raise ValueError("gamma must be >= 0")
        f = np.power(n_eff, float(gamma))
    else:
        f = 1.0 + float(vp) * (np.sqrt(n_eff) - 1.0)
    f = np.minimum(f, float(cap))
    mu = _lowpass(m.astype(np.float32),
                  max(1.0, p * float(mu_scale))).astype(np.float64)
    if stats is not None:
        stats["vp_factor"] = float(f.mean())
        stats["n_eff_patches"] = float(n_eff.mean())
    return (mu + (m - mu) * f).astype(np.float32)


def transfer(image, index: PatchIndex, strength=0.12, rungs=5, k=12,
             stride=1, seed=0, draw=0.5, keep=2.0, gain=1.0, watch=None,
             perplexity=4.0, vp=0.0, cap=4.0, match_contrast=True):
    """Add detail from the index while holding the picture where it is.

    The loop is retrieve -> back-project -> restore contrast, down a sigma
    ladder.

    **Back-projection** is what makes this safe. After every rung the low
    frequencies are replaced by the anchor's, exactly:

        y <- y - lowpass(y) + lowpass(anchor)

    so structure, layout and colour cannot drift at all, by construction,
    and every rung spends its whole budget on the detail layer. Pulling
    softly toward the anchor instead -- which is what the first version
    did -- leaves the two goals fighting, and the measurements showed it:
    detail 1.97x at a drift of 0.090, against 3.07x at 0.017 once the
    constraint was made exact.

    `keep` is the low-pass radius in pixels: detail finer than this comes
    from the index, everything coarser from the render. `gain` scales the
    transferred detail. `watch` is a `synthwatch.Watch` and costs almost
    nothing -- see MEASURE.md.
    """
    a = np.asarray(image, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 2:
        a = a[:, :, None]
    rng = np.random.default_rng(seed)
    base = _lowpass(a, keep)
    y = a.copy()
    trace = []
    for s in anneal(strength, strength / 6, rungs):
        noisy = y + s * rng.normal(0, 1, y.shape).astype(np.float32)
        got, info = detail_step(noisy, index, s, k=k, stride=stride,
                                draw=draw, rng=rng, perplexity=perplexity,
                                vp=vp, cap=cap)
        # back-project: the anchor owns everything coarser than `keep`
        hi = got - _lowpass(got, keep)
        if match_contrast:
            # The old route: rescale the detail layer to the anchor's own
            # high-frequency contrast. It works, but the target is
            # arbitrary -- the anchor is the thing with no detail -- so
            # `gain` then has to be tuned by hand on top of it. With
            # `vp` the factor is computed per pixel instead; measure
            # before keeping both.
            src_hi = a - base
            sc = float(np.std(src_hi)) / max(float(np.std(hi)), 1e-6)
            hi = hi * min(max(sc, 0.5), 4.0)
            info["contrast_scale"] = float(min(max(sc, 0.5), 4.0))
        hi = hi * gain
        y = np.clip(base + hi, 0.0, 1.0)
        info["std_hi"] = float(hi.std())
        trace.append(info)
        if watch is not None:
            watch(y, info)
    return y, trace
