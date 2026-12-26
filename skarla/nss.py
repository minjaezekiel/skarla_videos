# SPDX-License-Identifier: AGPL-3.0-or-later
"""Natural-scene statistics: a photorealism metric that grain cannot fake.

`realism.score` measures exposure, clipping and noise balance. It is a
good *camera* check and a bad *photograph* check, and the difference
showed up the moment it was used to tune synthesis: it scored a
grain-heavy render **above the real footage the grain was stolen from**.
A statistic an output can beat its own sources on is not measuring what
it claims to.

This module measures something harder to cheat. Natural images, once
each pixel is divided by its local contrast, have a very particular
distribution: heavy-tailed, close to Gaussian but not Gaussian, and with
a specific pattern of correlation between neighbouring pixels. White
noise has none of that. It is *flatter* in the tails and *uncorrelated*
between neighbours, so adding grain moves an image away from the natural
manifold even as it adds high-frequency energy.

The construction, after Mittal, Soundararajan & Bovik's NIQE (2013) and
Mittal, Moorthy & Bovik's BRISQEE features (2012):

1. **MSCN.** Subtract the local mean, divide by the local standard
   deviation, both over a small Gaussian window:

       I'(i,j) = (I - mu) / (sigma + C)

   This is a whitening step. It removes everything about brightness and
   contrast -- which is the part a render can get right trivially -- and
   leaves only the *shape* of the local intensity distribution.

2. **Eighteen numbers per scale.** Fit a generalised Gaussian to the
   MSCN coefficients (2 parameters), and an asymmetric generalised
   Gaussian to the products of each coefficient with its neighbour in
   four directions (4 parameters each). The pairwise products are the
   part that grain destroys: neighbouring natural pixels co-vary, and
   neighbouring noise samples do not.

3. **Two scales**, because the statistics are scale-dependent and an
   image that is right at one scale and wrong at the next is wrong.

4. **A multivariate Gaussian over blocks.** NIQE's move, kept here: cut
   the image into blocks, keep the sharpest, take features per block.
   One photograph then yields dozens of samples, so a covariance can be
   fitted from a handful of images rather than a corpus.

5. **Mahalanobis distance** between a candidate's fitted Gaussian and
   the reference's. **Lower is better** -- note the sign, it is the
   opposite convention from `realism.score`.

Nothing here is trained in the machine-learning sense. The reference
model is a mean vector and a covariance matrix fitted to whatever
photographs you point it at, which takes a second, and it is honest
about what it is: *these pictures*, not photography in general.

See PROBLEM.md, problem 2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["mscn", "features", "block_features", "Model", "fit", "distance",
           "pool_distance", "blocks_for", "auto_block", "plausibility",
           "hf_ratio", "rank", "compare"]

C1 = 1.0 / 255.0        # keeps sigma out of the denominator's way
BLOCK = 96              # NIQE's block size at the native scale
SHARPEST = 0.60         # keep this fraction of blocks, by local contrast
FLOOR = 0.25            # ...and only those above this share of peak contrast
MIN_BLOCKS = 2          # blocks per feature needed for a usable covariance


def auto_block(shape, dim=36, sharpest=SHARPEST, want=MIN_BLOCKS,
               sizes=(96, 64, 48, 32, 24, 16)):
    """Largest block size that still yields enough blocks to be honest.

    This exists because of a mistake that invalidated a day of results.
    `distance` averages the candidate's own covariance with the
    reference's before inverting, which is NIQE's formulation -- and
    with a 160x240 crop at the default block size the candidate's
    covariance was estimated from **four** blocks against 36 features.
    It never raised, never produced an infinity, and never looked wrong.
    It simply added noise, and a sweep that was reading differences of
    0.1 between outputs was reading that noise.

    Re-scored with enough blocks, the sweep's conclusion reversed
    outright. So the block size is no longer a default to be left alone:
    it is chosen from the image, and a caller that overrides it is
    warned by `fit`'s report rather than silently believed.
    """
    h, w = int(shape[0]), int(shape[1])
    for b in sizes:
        n = (h // b) * (w // b)
        if max(1, int(round(n * sharpest))) >= want * dim:
            return b
    return sizes[-1]


# ---------------------------------------------------------------- windows

def _gauss1d(sigma, radius):
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)


def _sepconv(a, k):
    """Separable convolution with reflected edges, by shifted adds.

    Seven taps per axis, so a loop over taps is faster than anything
    clever and keeps the dependency list at numpy.
    """
    r = len(k) // 2
    p = np.pad(a, ((r, r), (r, r)), mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * p[i:i + a.shape[0], r:r + a.shape[1]]
    p2 = np.pad(out, ((0, 0), (r, r)), mode="reflect")
    res = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        res += w * p2[:, i:i + a.shape[1]]
    return res


def _luma(img):
    a = np.asarray(img, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return a.astype(np.float32)


def _halve(a):
    """Downscale by 2 with a box filter, which is enough for scale 2."""
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    b = a[:h, :w].reshape(h // 2, 2, w // 2, 2)
    return b.mean((1, 3)).astype(np.float32)


# ------------------------------------------------------------------- mscn

def mscn(img, sigma=7.0 / 6.0, radius=3):
    """Mean-subtracted, contrast-normalised coefficients.

    The whitening step. After this the image carries no information
    about its own brightness or contrast, only about the shape of its
    local statistics -- which is the part that is hard to fake.
    """
    a = _luma(img)
    k = _gauss1d(sigma, radius)
    mu = _sepconv(a, k)
    sq = _sepconv(a * a, k)
    sd = np.sqrt(np.maximum(sq - mu * mu, 0.0))
    return ((a - mu) / (sd + C1)).astype(np.float32)


# --------------------------------------------------- distribution fitting
# Both fits are moment matching against a table of the generalised
# Gaussian's moment ratio. Inverting that ratio by table lookup is the
# standard trick and is exact to the table's resolution.

_ALPHA = np.arange(0.20, 10.0 + 1e-9, 0.001)
_RATIO = np.array([math.lgamma(2.0 / a) * 2.0
                   - math.lgamma(1.0 / a) - math.lgamma(3.0 / a)
                   for a in _ALPHA])
_RATIO = np.exp(_RATIO)                      # Gamma(2/a)^2 / (G(1/a)G(3/a))


def _invert_ratio(r):
    """Smallest alpha whose moment ratio matches r, by table search."""
    if not np.isfinite(r):
        return float(_ALPHA[0])
    i = int(np.abs(_RATIO - float(r)).argmin())
    return float(_ALPHA[i])


def ggd(x):
    """Fit a generalised Gaussian: returns (shape, variance).

    shape 2 is exactly Gaussian, below 2 is heavier-tailed than
    Gaussian, above 2 is lighter. Natural MSCN coefficients land near
    2 but not at it; white noise drives it toward 2 from whichever side
    the image started.
    """
    x = np.asarray(x, np.float64).ravel()
    var = float((x ** 2).mean())
    mabs = float(np.abs(x).mean())
    if mabs <= 0 or var <= 0:
        return 2.0, 0.0
    return _invert_ratio((mabs ** 2) / var), var


def aggd(x):
    """Fit an asymmetric generalised Gaussian: (shape, mean, left, right).

    Used on the products of neighbouring coefficients, where the sign
    matters: natural images produce more positive products than
    negative ones (neighbours agree), and the asymmetry is the
    measurement. Noise produces a symmetric distribution, because
    independent samples agree exactly as often as they disagree.
    """
    x = np.asarray(x, np.float64).ravel()
    neg, pos = x[x < 0], x[x > 0]
    if neg.size < 2 or pos.size < 2:
        return 2.0, 0.0, 0.0, 0.0
    sl = math.sqrt(float((neg ** 2).mean()))
    sr = math.sqrt(float((pos ** 2).mean()))
    if sl <= 0 or sr <= 0:
        return 2.0, 0.0, sl ** 2, sr ** 2
    gam = sl / sr
    m2 = float((x ** 2).mean())
    rh = (float(np.abs(x).mean()) ** 2) / m2 if m2 > 0 else 0.0
    rhat = rh * (gam ** 3 + 1.0) * (gam + 1.0) / ((gam * gam + 1.0) ** 2)
    a = _invert_ratio(rhat)
    eta = (sr - sl) * math.exp(math.lgamma(2.0 / a) - math.lgamma(1.0 / a))
    return a, eta, sl ** 2, sr ** 2


_SHIFTS = ((0, 1), (1, 0), (1, 1), (1, -1))     # H, V, and both diagonals


def _one_scale(m):
    """The eighteen numbers, for one scale of one block."""
    a, v = ggd(m)
    f = [a, v]
    for dy, dx in _SHIFTS:
        pair = m * np.roll(np.roll(m, -dy, 0), -dx, 1)
        # Drop the wrapped row/column rather than let it pollute the fit.
        pair = pair[: m.shape[0] - dy, :] if dy else pair
        pair = pair[:, : m.shape[1] - dx] if dx > 0 else (
            pair[:, -dx:] if dx < 0 else pair)
        f.extend(aggd(pair))
    return f


def features(img, scales=2):
    """The feature vector of a whole image: 18 numbers per scale."""
    a = _luma(img)
    out = []
    for s in range(scales):
        out.extend(_one_scale(mscn(a)))
        a = _halve(a)
    return np.array(out, np.float64)


def block_features(img, scales=2, block=BLOCK, sharpest=SHARPEST,
                   floor=FLOOR, peak=None, return_peak=False):
    """Features per block, keeping only the blocks with real content.

    Flat sky has no statistics worth fitting and would drag every model
    toward the same point, so blocks are ranked by mean local contrast
    and the flattest are dropped -- NIQE's selection step.

    Ranking alone is not enough, and a measurement showed why. Keeping
    the sharpest 60% is a *relative* rule: in a frame that is 54% flat
    it still admits a crowd of dead blocks, whose MSCN coefficients
    collapse into a spike at zero. A spike at zero is violently
    non-Gaussian, the moment-matched shape parameter runs to its floor,
    and the Mahalanobis distance follows. On one such frame the score
    went from 1.185 to 7.371 for a change that moved the pixels by
    0.0056 in L1 and left PSNR at 38.1 dB -- the metric reporting on its
    own denominator rather than on the picture, and the giveaway was
    that it fell to 1.425 when the MSCN variance floor was raised by a
    factor of 2.5.

    So `floor` adds the absolute rule NIQE actually specifies: a block
    is kept only if its mean local contrast is at least this share of a
    peak. Both rules apply, and the absolute one can only remove blocks
    the relative one kept. Set `floor=0` for the old behaviour.

    `peak` is which peak, and it matters more than it looks. Measured
    against the image's own maximum, the threshold moves with whatever
    is being scored: refinement smooths an image, which lowers its peak
    contrast, which lowers the bar, so a frame and its own refinement
    were judged on 17 blocks and 8. Two images scored on different
    block populations are not comparable. So `fit` records a peak once,
    from the reference set, and every candidate is held to that same
    absolute level. Passing `peak=None` falls back to the image's own
    maximum, which is only right when there is no model in play.
    """
    a = _luma(img)
    h, w = a.shape
    if h < block * 2 or w < block * 2:
        block = max(32, min(h, w) // 2)
    ny, nx = h // block, w // block
    if ny < 1 or nx < 1:
        out = features(img, scales)[None, :]
        return (out, 0.0) if return_peak else out
    k = _gauss1d(7.0 / 6.0, 3)
    mu = _sepconv(a, k)
    sd = np.sqrt(np.maximum(_sepconv(a * a, k) - mu * mu, 0.0))
    rows = []
    sharp = []
    for by in range(ny):
        for bx in range(nx):
            ys = slice(by * block, (by + 1) * block)
            xs = slice(bx * block, (bx + 1) * block)
            sharp.append(float(sd[ys, xs].mean()))
            rows.append((ys, xs))
    sharp = np.asarray(sharp, np.float64)
    own = float(np.percentile(sharp, 95)) if len(sharp) else 0.0
    order = np.argsort(sharp)[::-1]
    keep = max(1, int(round(len(order) * sharpest)))
    if floor > 0.0:
        bar = own if peak is None else float(peak)
        if bar > 0.0:
            above = int((sharp >= float(floor) * bar).sum())
            keep = max(1, min(keep, above))
    feats = []
    for i in order[:keep]:
        ys, xs = rows[i]
        sub = a[ys, xs]
        f = []
        for s in range(scales):
            f.extend(_one_scale(mscn(sub)))
            sub = _halve(sub)
        feats.append(f)
    out = np.array(feats, np.float64)
    return (out, own) if return_peak else out


# ------------------------------------------------------------------ model

@dataclass
class Model:
    """A reference: what the statistics of *these* photographs look like."""
    mean: np.ndarray
    cov: np.ndarray
    scales: int = 2
    block: int = BLOCK
    n_blocks: int = 0
    n_images: int = 0
    floor: float = FLOOR
    peak: float = 0.0
    names: list = field(default_factory=list)

    @property
    def dim(self):
        return int(self.mean.size)

    def report(self):
        return {"dim": self.dim, "images": self.n_images,
                "blocks": self.n_blocks, "block": self.block,
                "scales": self.scales,
                "well_determined": bool(self.n_blocks >= 2 * self.dim),
                "sources": list(self.names)}


def fit(images, scales=2, block=None, sharpest=SHARPEST, shrink=0.05,
        floor=FLOOR,
        names=None):
    """Fit the reference Gaussian to a set of photographs.

    `shrink` pulls the covariance toward its own diagonal. With a few
    dozen blocks and 36 features the sample covariance is close to
    singular, and a small shrinkage is the difference between a usable
    distance and a divide-by-almost-zero. Ledoit-Wolf would choose the
    amount; 0.05 is enough and has no parameters to get wrong.
    """
    images = list(images)
    if not images:
        raise ValueError("no images to fit")
    if block is None:
        block = min(auto_block(np.asarray(im).shape[:2], 18 * scales,
                               sharpest) for im in images)
    peaks = [block_features(im, scales=scales, block=block, sharpest=sharpest,
                            floor=0.0, return_peak=True)[1] for im in images]
    peak = float(np.median([q for q in peaks if q > 0.0]) if any(peaks) else 0.0)
    rows, n_img = [], 0
    for im in images:
        f = block_features(im, scales=scales, block=block,
                           sharpest=sharpest, floor=floor, peak=peak)
        if len(f):
            rows.append(f)
            n_img += 1
    if not rows:
        raise ValueError("no images to fit")
    X = np.concatenate(rows, 0)
    mu = X.mean(0)
    cov = np.cov(X, rowvar=False) if len(X) > 1 else np.eye(X.shape[1])
    cov = np.atleast_2d(cov)
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov) + 1e-8)
    return Model(mean=mu, cov=cov, scales=scales, block=block,
                 n_blocks=int(len(X)), n_images=n_img, floor=float(floor),
                 peak=peak, names=list(names or []))


def blocks_for(img, model: Model):
    """How many blocks this image gives the model. Fewer than the
    feature count means the candidate covariance is rank-deficient and
    the distance carries that as noise."""
    return int(len(block_features(img, scales=model.scales, peak=model.peak,
                                  block=model.block, floor=model.floor)))


def distance(img, model: Model, mode="auto", strict=False):
    """Mahalanobis distance from an image to the reference. Lower is better.

    Two formulations, and which one is used matters more than it looks.

    **`"niqe"`** averages the candidate's own covariance with the
    reference's before inverting, which is Mittal et al.'s formulation:
    it compares *distributions*, so an image whose statistics are merely
    unusual is not punished as hard as one whose statistics are wrong.
    It needs the candidate to supply enough blocks to estimate a
    covariance — at least as many as there are features, and preferably
    three times that.

    **`"mean"`** drops the candidate covariance and measures the
    reference-only Mahalanobis distance of the candidate's mean:

        d = sqrt((mu_c - mu_r)' inv(Sigma_r) (mu_c - mu_r))

    This is well defined down to a *single* block, never rank-deficient,
    and — the part that matters — puts images of different sizes on the
    same footing, because the quantity does not depend on how many
    samples went into the mean.

    **`"auto"`**, the default, uses `"niqe"` when the candidate has at
    least `3 * dim` blocks and `"mean"` otherwise.

    Why this is not a stylistic choice. A sweep run at the default block
    size on a 160x240 crop gave the candidate **four** blocks for 36
    features. The averaging kept the matrix invertible, so nothing
    raised and nothing looked wrong; the covariance term was simply
    noise, and a sweep reading differences of 0.1 between outputs was
    reading that noise. Re-scored with enough blocks the sweep's
    conclusion reversed outright. The guard is the fix; the mode is so
    that small images can still be scored honestly rather than
    misleadingly.
    """
    X = block_features(img, scales=model.scales, block=model.block,
                       floor=model.floor, peak=model.peak)
    n = len(X)
    if mode == "auto":
        mode = "niqe" if n >= 3 * model.dim else "mean"
    if mode == "niqe" and n < model.dim:
        msg = (f"{n} blocks for {model.dim} features: the candidate "
               f"covariance is rank-deficient and this distance is noisy. "
               f"Use mode='mean', fit with a smaller block "
               f"(nss.auto_block suggests "
               f"{auto_block(np.asarray(img).shape[:2], model.dim)}), or "
               f"score a larger image.")
        if strict:
            raise ValueError(msg)
        import warnings
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    mu = X.mean(0)
    d = (mu - model.mean)[:, None]
    if mode == "mean":
        A = model.cov
    else:
        cov = np.cov(X, rowvar=False) if n > 1 else np.zeros_like(model.cov)
        cov = np.atleast_2d(cov)
        if cov.shape != model.cov.shape:
            cov = np.zeros_like(model.cov)
        A = (model.cov + cov) / 2.0
    try:
        sol = np.linalg.solve(A + 1e-8 * np.eye(len(A)), d)
    except np.linalg.LinAlgError:
        sol = np.linalg.pinv(A) @ d
    return float(math.sqrt(max(float(np.squeeze(d.T @ sol)), 0.0)))


def pool_distance(frames, model: Model, mode="niqe"):
    """Score a whole clip at once, pooling blocks across its frames.

    Eight frames of a shot give eight times the blocks, which clears the
    covariance requirement without changing the metric's definition --
    and for video it is the more meaningful question anyway, since a
    sequence that is individually plausible and collectively inconsistent
    should score badly.
    """
    X = np.concatenate([block_features(f, scales=model.scales, floor=model.floor,
                                       block=model.block, peak=model.peak)
                        for f in frames], 0)
    mu = X.mean(0)
    d = (mu - model.mean)[:, None]
    if mode == "mean" or len(X) < model.dim:
        A = model.cov
    else:
        A = (model.cov + np.atleast_2d(np.cov(X, rowvar=False))) / 2.0
    sol = np.linalg.solve(A + 1e-8 * np.eye(len(A)), d)
    return float(math.sqrt(max(float(np.squeeze(d.T @ sol)), 0.0)))


def plausibility(img, model: Model, scale=None):
    """`distance`, turned the same way round as `realism.score`: 0 to 1,
    higher is better. `scale` defaults to the reference's own spread."""
    s = float(scale if scale else max(math.sqrt(model.dim), 1.0))
    return float(math.exp(-distance(img, model) / s))


def hf_ratio(img, cut=0.25):
    """Energy in the top octave over energy in the mid band.

    The free sanity check from the brief: a grain-only render overshoots
    this badly, so it catches the obvious cheat before the Mahalanobis
    distance has to.
    """
    a = _luma(img)
    F = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) ** 2
    h, w = a.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    top = F[r > (1.0 - cut)].sum()
    mid = F[(r > 0.25) & (r <= 0.6)].sum()
    return float(top / max(mid, 1e-12))


def rank(candidates, model: Model):
    """Score several images at once. Returns rows sorted best first."""
    rows = [{"name": n, "distance": distance(im, model),
             "plausibility": plausibility(im, model), "hf_ratio": hf_ratio(im)}
            for n, im in candidates]
    return sorted(rows, key=lambda r: r["distance"])


def compare(model: Model, **named):
    """`rank`, taking images as keyword arguments, and printing a table."""
    rows = rank(list(named.items()), model)
    wide = max(len(r["name"]) for r in rows) if rows else 4
    out = [f"{'image'.ljust(wide)}  distance  plausible  hf_ratio",
           "-" * (wide + 31)]
    for r in rows:
        out.append(f"{r['name'].ljust(wide)}  {r['distance']:8.3f}  "
                   f"{r['plausibility']:9.4f}  {r['hf_ratio']:8.4f}")
    return "\n".join(out)
