# SPDX-License-Identifier: AGPL-3.0-or-later
"""PatchMatch: the nearest-neighbour field, warm-started from optical flow.

Exhaustive retrieval costs O(N) per pixel, and every pixel is a query.
Measured on a 72,000-entry index that is 14 seconds for a 96x128 frame,
which extrapolates to **3.3 hours** for 1080p over five rungs. A frame
has to cost seconds.

Two observations fix it, and neither is an approximation of the maths --
both are exploitations of structure the problem already has.

**Neighbouring patches have neighbouring matches.** If the patch at
(y, x) matched source position (sy, sx), then the patch at (y, x+1)
very probably matches (sy, sx+1), because both images are images.
Barnes et al.'s PatchMatch (2009) turns that into an algorithm: guess
randomly, then repeatedly (a) try what your neighbour matched, offset by
one, and (b) try a few random positions at shrinking radius. It
converges in three or four passes and costs about ten distance checks
per pixel instead of N.

For that to work the index must know *where* each entry came from, not
just which image -- a randomly sampled index has no neighbours to
propagate from. So this module keeps a **dense** bank: every patch
position of every source frame, laid out so that position arithmetic
works. Memory stays small because only the projected feature vector is
stored (32 numbers, not 432), and the pixels are fetched from the source
images on demand.

**The engine knows the true motion.** This is the part a diffusion model
cannot copy. skarla generated the scene, so `flow.py` gives exact
correspondence between frame t-1 and frame t. The field for frame t is
therefore initialised with the winning match from frame t-1, *warped
along that flow* -- so a surface starts the search already holding the
texture it had last frame, and a small bonus (`lam`) keeps it unless
some other patch is clearly better. That is temporal coherence and a
further large speedup in the same line of code: after frame 0 the field
starts almost converged.

Distances are computed in the PCA subspace. The measured intrinsic
dimension of normalised 12x12 patches is 18 dimensions for 95% of the
variance, out of 432, so this is a 13-24x cut in memory bandwidth for a
loss that is below the noise floor -- see `PROBLEM.md`, problem 5.

**Honest note on exactness.** PatchMatch is approximate: it finds very
good matches, not provably the best. `Bank.accuracy()` measures the gap
against brute force on a sample, so the cost of the approximation is a
number rather than a hope.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as _field

import numpy as np

__all__ = ["Bank", "Field", "search", "brute", "accuracy", "detail",
           "sequence", "hysteresis", "diversify", "warp_field", "build_bank"]

try:                                     # pragma: no cover - layout detail
    from numpy.lib.stride_tricks import sliding_window_view as _swv
except ImportError:                      # pragma: no cover
    _swv = None


def _patch_rows(img, p, y0, y1):
    """Rows y0..y1 of the dense patch matrix of one image, flattened."""
    h, w, c = img.shape
    if _swv is not None:
        v = _swv(img, (p, p), axis=(0, 1))[y0:y1]        # (n, W', c, p, p)
        v = np.moveaxis(v, 2, -1)                        # (n, W', p, p, c)
        return v.reshape(v.shape[0], v.shape[1], p * p * c)
    out = np.empty((y1 - y0, w - p + 1, p * p * c), np.float32)
    for i, y in enumerate(range(y0, y1)):
        for x in range(w - p + 1):
            out[i, x] = img[y:y + p, x:x + p, :].ravel()
    return out


# ------------------------------------------------------------------ bank

@dataclass
class Bank:
    """Dense, coordinate-aware patch features over a set of source images.

    Laid out as one flat table so a match is a single integer. Row
    `offset[j] + sy * wp[j] + sx` is the patch at (sy, sx) of image j,
    which makes propagation pure arithmetic.
    """
    patch: int
    dim: int
    Z: np.ndarray                     # (total, dim) normalised, projected
    MU: np.ndarray                    # (total,) patch mean
    SD: np.ndarray                    # (total,) patch contrast
    offset: np.ndarray                # (n_images + 1,)
    hp: np.ndarray                    # (n_images,) valid patch rows
    wp: np.ndarray                    # (n_images,) valid patch cols
    nmean: np.ndarray
    nbasis: np.ndarray
    images: list = _field(default_factory=list)
    names: list = _field(default_factory=list)

    @property
    def total(self):
        return int(self.offset[-1])

    def report(self):
        return {"patch": self.patch, "dim": self.dim, "entries": self.total,
                "images": len(self.images),
                "bytes": int(self.Z.nbytes + self.MU.nbytes + self.SD.nbytes),
                "sources": list(self.names)}

    # -- position arithmetic ------------------------------------------
    def decode(self, rows):
        """row -> (image, sy, sx). Vectorised."""
        r = np.asarray(rows, np.int64)
        j = np.searchsorted(self.offset, r, side="right") - 1
        j = np.clip(j, 0, len(self.images) - 1)
        loc = r - self.offset[j]
        wp = self.wp[j]
        return j, (loc // wp).astype(np.int32), (loc % wp).astype(np.int32)

    def encode(self, j, sy, sx):
        """(image, sy, sx) -> row, clamping to the valid region."""
        j = np.clip(np.asarray(j, np.int64), 0, len(self.images) - 1)
        sy = np.clip(np.asarray(sy, np.int64), 0, self.hp[j] - 1)
        sx = np.clip(np.asarray(sx, np.int64), 0, self.wp[j] - 1)
        return self.offset[j] + sy * self.wp[j] + sx

    def pixels(self, rows):
        """Fetch the actual patch pixels for a set of rows: (n, p*p*c).

        Fancy-indexed, not looped. The first version iterated in Python
        over every row, which at a full frame is 1.2 million iterations
        per retrieval pass and was most of a 348-second frame time.
        """
        j, sy, sx = self.decode(rows)
        p = self.patch
        c = self.images[0].shape[2]
        dy, dx = np.mgrid[0:p, 0:p]
        out = np.empty((len(j), p * p * c), np.float32)
        for im in np.unique(j):
            sel = np.where(j == im)[0]
            src = self.images[int(im)]
            ys = sy[sel][:, None, None] + dy[None, :, :]
            xs = sx[sel][:, None, None] + dx[None, :, :]
            out[sel] = src[ys, xs].reshape(len(sel), p * p * c)
        return out

    # -- construction --------------------------------------------------
    @classmethod
    def build(cls, images, patch=12, dim=32, sample=4000, seed=0,
              names=None, strip=64):
        """Project every patch position of every image into a PCA basis.

        The basis is fitted on a random sample (`sample` patches), which
        is all it needs -- a subspace does not care which points found
        it. The projection itself then runs over every position, in row
        strips so the raw patch matrix is never materialised whole: at
        1080p and p=12 that matrix would be 3.6 GB, and its projection
        is 240 MB.
        """
        imgs = []
        for im in images:
            a = np.asarray(im, np.float32)
            if a.max() > 1.5:
                a = a / 255.0
            if a.ndim == 2:
                a = a[:, :, None]
            imgs.append(np.ascontiguousarray(a))
        if not imgs:
            raise ValueError("no source images")
        p = int(patch)
        hp = np.array([im.shape[0] - p + 1 for im in imgs], np.int64)
        wp = np.array([im.shape[1] - p + 1 for im in imgs], np.int64)
        if (hp < 1).any() or (wp < 1).any():
            raise ValueError(f"patch {p} does not fit every image")
        counts = hp * wp
        offset = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        total = int(offset[-1])

        rng = np.random.default_rng(seed)
        picks = []
        for k, im in enumerate(imgs):
            n = min(max(sample // len(imgs), 64), int(counts[k]))
            ys = rng.integers(0, hp[k], n)
            xs = rng.integers(0, wp[k], n)
            picks.append(np.stack([im[y:y + p, x:x + p, :].ravel()
                                   for y, x in zip(ys, xs)]))
        Sm = np.concatenate(picks).astype(np.float32)
        Sn = (Sm - Sm.mean(1, keepdims=True)) / np.maximum(
            Sm.std(1, keepdims=True), 1e-5)
        nmean = Sn.mean(0)
        _, _, Vt = np.linalg.svd(Sn - nmean, full_matrices=False)
        d = int(min(dim, Vt.shape[0]))
        nbasis = Vt[:d].T.astype(np.float32)

        Z = np.empty((total, d), np.float32)
        MU = np.empty(total, np.float32)
        SD = np.empty(total, np.float32)
        for k, im in enumerate(imgs):
            base = int(offset[k])
            for y0 in range(0, int(hp[k]), strip):
                y1 = min(y0 + strip, int(hp[k]))
                blk = _patch_rows(im, p, y0, y1).astype(np.float32)
                flat = blk.reshape(-1, blk.shape[-1])
                mu = flat.mean(1)
                sd = np.maximum(flat.std(1), 1e-5)
                fn = (flat - mu[:, None]) / sd[:, None]
                lo = base + y0 * int(wp[k])
                hi = base + y1 * int(wp[k])
                Z[lo:hi] = (fn - nmean) @ nbasis
                MU[lo:hi] = mu
                SD[lo:hi] = sd
        return cls(patch=p, dim=d, Z=Z, MU=MU, SD=SD, offset=offset,
                   hp=hp, wp=wp, nmean=nmean, nbasis=nbasis, images=imgs,
                   names=list(names or []))

    def project(self, P):
        """Normalise and project query patches: returns (Zq, mu, sd)."""
        P = np.asarray(P, np.float32)
        mu = P.mean(1)
        sd = np.maximum(P.std(1), 1e-5)
        Pn = (P - mu[:, None]) / sd[:, None]
        return ((Pn - self.nmean) @ self.nbasis).astype(np.float32), mu, sd


def build_bank(images, **kw):
    return Bank.build(images, **kw)


# ----------------------------------------------------------------- field

@dataclass
class Field:
    """k candidate matches per query position, and their distances."""
    rows: np.ndarray                  # (gy, gx, k) int64
    d2: np.ndarray                    # (gy, gx, k) float32
    grid: tuple = (0, 0)
    stride: int = 1
    iters: int = 0
    checks: int = 0                   # distance evaluations, for the record
    held: float = 0.0                 # fraction carried over from last frame

    @property
    def k(self):
        return int(self.rows.shape[2])

    def best(self):
        return self.rows[:, :, 0]

    def report(self):
        return {"grid": tuple(self.grid), "k": self.k, "iters": self.iters,
                "checks": int(self.checks), "held": round(self.held, 4),
                "checks_per_query": round(
                    self.checks / max(self.rows[:, :, 0].size, 1), 2),
                "mean_d2": float(self.d2[:, :, 0].mean())}


STRIP = 48          # grid rows per distance-evaluation strip


def _dist(Q, bank, rows, strip=STRIP):
    """Squared distance from each query to each candidate. (gy,gx,m).

    Evaluated in strips of grid rows. The whole-array version peaked at
    **5.65 GB** on an 854x480 frame and was killed by the machine before
    a measurement finished -- the candidate tensor is
    gy * gx * m * d floats, which at m = 60 and d = 32 is 756 MB for one
    gather, and several are live at once during a merge. Striping makes
    the peak independent of frame height for the price of a Python loop
    over about ten iterations.
    """
    gy, gx, m = rows.shape
    out = np.empty((gy, gx, m), np.float32)
    d = Q.shape[-1]
    # One scratch buffer, reused. `(q - z) ** 2` would allocate the
    # difference and then its square, doubling the strip's peak for no
    # reason; subtract and square in place instead.
    buf = np.empty((min(strip, gy) * gx * m, d), np.float32)
    for y0 in range(0, gy, strip):
        y1 = min(y0 + strip, gy)
        n = (y1 - y0) * gx * m
        b = buf[:n]
        np.take(bank.Z, rows[y0:y1].reshape(-1), axis=0, out=b)
        np.subtract(np.repeat(Q[y0:y1].reshape(-1, d), m, axis=0), b, out=b)
        np.square(b, out=b)
        out[y0:y1] = b.sum(1).reshape(y1 - y0, gx, m)
    return out


def _keep_best(rows, d2, k, key=None, bank=None, sep=0.0, img_cap=0):
    """Merge candidate sets down to the k best, preferring distinct rows.

    `key` ranks the candidates while `d2` is what gets carried: that
    separation is what lets the temporal bonus bias the *choice* without
    corrupting the recorded distance. It is not optional hygiene -- the
    recorded distances become the softmax weights downstream, and a
    discounted distance there silently over-weights whatever the bonus
    favoured. It first showed up as a field reporting a distance *below*
    brute force, which is impossible and so was easy to catch; a smaller
    bonus would have gone unnoticed.

    Distinct matters because propagation converges: after a pass or two
    a position's neighbours all point at the same place, and a candidate
    set of twelve copies of one patch gives the softmax nothing to
    weight. Duplicates are therefore pushed to the back -- but they are
    *kept*, and their real distances are kept with them, so that a
    position with fewer than k distinct candidates still comes out with
    k finite distances. An earlier version marked duplicates with
    infinity instead, which poisoned the field wherever the search
    converged, which is exactly where it was working.
    """
    gy, gx, m = rows.shape
    if m <= k and not sep:
        o = np.argsort(d2 if key is None else key, axis=2, kind="stable")
        return np.take_along_axis(rows, o, 2), np.take_along_axis(d2, o, 2)
    outr = np.empty((gy, gx, k), rows.dtype)
    outd = np.empty((gy, gx, k), d2.dtype)
    idx = np.arange(m, dtype=np.int32)
    sep2 = float(sep) ** 2
    for y0 in range(0, gy, STRIP):             # strips, as in _dist
        y1 = min(y0 + STRIP, gy)
        kk = (d2 if key is None else key)[y0:y1]
        o = np.argsort(kk, axis=2, kind="stable")
        r = np.take_along_axis(rows[y0:y1], o, 2)
        d = np.take_along_axis(d2[y0:y1], o, 2)
        if sep and bank is not None:
            # Sorted by distance, so candidate i is worse than every
            # j < i. Demote i if it is within `sep` pixels of a better
            # candidate in the same source image: each spatial mode of
            # the bank then keeps exactly its sharpest representative,
            # which is the two-tier replacement rule without needing a
            # second tier. Demoted, not dropped -- a position with few
            # distinct modes still fills k slots with real distances.
            j, sy, sx = bank.decode(r.reshape(-1))
            sh = r.shape
            j = j.reshape(sh)
            sy = sy.reshape(sh).astype(np.float32)
            sx = sx.reshape(sh).astype(np.float32)
            dup = np.zeros(sh, bool)
            for i in range(1, m):
                near = (((sy[:, :, :i] - sy[:, :, i:i + 1]) ** 2
                         + (sx[:, :, :i] - sx[:, :, i:i + 1]) ** 2) < sep2)
                dup[:, :, i] = (near & (j[:, :, :i] == j[:, :, i:i + 1])).any(2)
            if img_cap:
                # Optional: stop one source image hoarding every slot.
                for i in range(1, m):
                    same = (j[:, :, :i] == j[:, :, i:i + 1])
                    dup[:, :, i] |= same.sum(2) >= int(img_cap)
        else:
            dup = np.zeros(r.shape, bool)
            for i in range(1, m):
                dup[:, :, i] = (r[:, :, :i] == r[:, :, i:i + 1]).any(2)
        o2 = np.argsort(dup.astype(np.int32) * m + idx, axis=2,
                        kind="stable")[:, :, :k]
        outr[y0:y1] = np.take_along_axis(r, o2, 2)
        outd[y0:y1] = np.take_along_axis(d, o2, 2)
    return outr, outd


def warp_field(f: Field, flow, bank: Bank, stride=1):
    """Carry a field to the next frame along known optical flow.

    `flow` is (h, w, 2) in pixels, as `skarla.flow` produces it: the
    motion from the previous frame to this one. A query position's
    candidates are taken from wherever that surface *was*, and the source
    coordinates are shifted by the same amount, so a surface keeps the
    exact patch it had -- which is the whole point.
    """
    gy, gx, k = f.rows.shape
    fl = np.asarray(flow, np.float32)
    yy = (np.arange(gy) * stride)[:, None].repeat(gx, 1)
    xx = (np.arange(gx) * stride)[None, :].repeat(gy, 0)
    v = fl[np.clip(yy, 0, fl.shape[0] - 1), np.clip(xx, 0, fl.shape[1] - 1)]
    py = np.clip(((yy - v[..., 1]) / max(stride, 1)).round().astype(np.int64),
                 0, gy - 1)
    px = np.clip(((xx - v[..., 0]) / max(stride, 1)).round().astype(np.int64),
                 0, gx - 1)
    rows = f.rows[py, px]
    j, sy, sx = bank.decode(rows.reshape(-1))
    dy = np.repeat((yy - py * stride).reshape(-1), k)
    dx = np.repeat((xx - px * stride).reshape(-1), k)
    moved = bank.encode(j, sy + dy, sx + dx).reshape(gy, gx, k)
    return Field(rows=moved, d2=np.full((gy, gx, k), np.inf, np.float32),
                 grid=f.grid, stride=stride)


def _fast_ok():
    """Is the Rust core loadable? Cached, and never fatal."""
    global _FAST
    if _FAST is None:
        try:
            from . import fast as _F
            _FAST = bool(_F.available())
        except Exception:
            _FAST = False
    return _FAST


_FAST = None


def search(Q, bank: Bank, k=12, iters=4, seed=0, warm: Field = None,
           lam=0.0, stride=1, grid=None, radius=None, sep=0.0, img_cap=0,
           core=False, core_iters=None):
    """PatchMatch over the bank. Returns a `Field`.

    `Q` is the projected query patches, shaped (gy, gx, d).
    `warm` is the previous frame's field, already warped -- its
    candidates are seeded and given a `lam` discount, in units of the
    mean distance, so a surface holds its texture unless beaten clearly.

    `core=True` hands the search to the Rust kernel, which runs Barnes
    et al.'s actual sequential scan: a match found at one position is
    available to its neighbour within the same pass. This code cannot do
    that -- a vectorised shift reads the state from before the pass
    began -- so it substitutes jump flooding instead.

    **A pass means different things on the two paths, and `iters` is
    translated so callers need not care.** A pass here bundles a whole
    log2(width) hop ladder; a pass of the scan visits immediate
    neighbours once. Measured on a 1.3M-row bank with a 211x118 grid,
    that is 405 distance evaluations per query against 44. Lined up by
    evaluations rather than passes, the two are on one curve:

        checks/q   route       d2 vs exact   secs
           405     python x1      1.660      4.13
           509     python x2      1.507      4.95
           521     rust x16       1.474      1.14
           714     python x4      1.404      7.16

    So the scan is not a worse search -- at matched evaluations it is
    marginally ahead -- it is a cheaper unit of work, and Rust makes
    each evaluation about four times cheaper again. Hence the
    translation: `iters * ceil(log2(max(gy, gx)))` scans, which predicts
    rust x16 for `iters=2` on this grid and is what the table shows.
    Because it goes by the grid, quality holds as frames get wider
    instead of drifting: a 1080p grid takes 18 scans for the same
    `iters=2`. Pass `core_iters` to set the scan count outright, which
    is worth doing on warm-seeded video, where the previous frame's
    field has already done most of the propagating.

    **It is off by default** because it does not reproduce this path's
    results -- a different search order finds a different answer -- and
    the crate's contract is that the library is optional and nothing
    changes but the clock. Turning it on by default would quietly change
    every output.

    `sep` or `img_cap` keep the whole search here regardless, since
    those constraints live in `_keep_best`.
    """
    Q = np.asarray(Q, np.float32)
    gy, gx, d = Q.shape
    rng = np.random.default_rng(seed)
    checks = 0

    j0 = rng.integers(0, len(bank.images), (gy, gx, k))
    sy0 = (rng.random((gy, gx, k)) * bank.hp[j0]).astype(np.int64)
    sx0 = (rng.random((gy, gx, k)) * bank.wp[j0]).astype(np.int64)
    rows = bank.encode(j0, sy0, sx0)
    d2 = _dist(Q, bank, rows); checks += rows.size

    if warm is not None and warm.rows.shape[:2] == (gy, gx):
        wr = warm.rows[:, :, :k] if warm.k >= k else np.concatenate(
            [warm.rows] * (k // warm.k + 1), 2)[:, :, :k]
        wd = _dist(Q, bank, wr); checks += wr.size
        # The bonus biases the choice; `wd` itself is left true.
        wk = wd - float(lam) * float(np.mean(d2)) if lam else wd
        rows, d2 = _keep_best(
            np.concatenate([rows, wr], 2),
            np.concatenate([d2, wd], 2), k,
            key=np.concatenate([d2, wk], 2), bank=bank, sep=sep,
            img_cap=img_cap)

    if (core and sep <= 0.0 and img_cap <= 0 and radius is None
            and _fast_ok()):
        from . import fast as _F
        # The kernel keeps each query's list sorted by insertion, so it
        # has to be handed one that already is. The random seeding above
        # does not sort, and an unsorted list makes the kernel compare
        # every candidate against an arbitrary element instead of the
        # worst one -- which silently rejects good matches.
        o = np.argsort(d2, axis=2)
        r = np.ascontiguousarray(np.take_along_axis(rows, o, 2), np.int32)
        dd = np.ascontiguousarray(np.take_along_axis(d2, o, 2), np.float32)
        if core_iters is None:
            rounds = max(1, int(math.ceil(math.log2(max(gy, gx, 2)))))
            scans = max(1, int(iters)) * rounds
        else:
            scans = max(1, int(core_iters))
        checks += _F.patchmatch(bank.Z, Q, r, dd, bank.offset[:-1],
                                bank.hp, bank.wp, stride=int(stride),
                                iters=scans, seed=int(seed) + 1)
        return Field(rows=r.astype(np.int64), d2=dd, grid=(gy, gx),
                     stride=int(stride), iters=scans, checks=int(checks))

    mx = int(max(bank.hp.max(), bank.wp.max()))
    rad0 = int(radius if radius else mx)

    # Propagation hop lengths, largest first: 1, 2, 4, ... past the grid.
    # PatchMatch propagates sequentially, so one scan carries a good
    # match the whole width of the image. Whole-array shifts cannot do
    # that -- a shift of one cell moves information one cell -- so a
    # naive vectorised version needs as many passes as the grid is wide.
    # Measured on a 175x235 grid it was 9x worse than brute force at four
    # passes, for exactly that reason. Jump flooding is the fix: hop by
    # halving distances, so information crosses the grid in log2(width)
    # rounds instead of width rounds, at the same cost per round.
    hops = []
    g = 1
    while g < max(gy, gx):
        hops.append(g)
        g *= 2
    hops = hops[::-1] or [1]

    for it in range(int(iters)):
        # The long hops only have to run once. Their job is to spread a
        # good match across the grid; after that the field is locally
        # consistent and the work is refinement, which single-cell hops
        # do at a fraction of the cost. Measured: all hops every pass
        # costs 507 distance checks per query, this costs 170, and the
        # match quality is the same.
        ladder = hops if it == 0 else [2, 1]
        for g in ladder:
            cands = [rows]
            dists = [d2]
            for dy, dx in ((0, g), (g, 0), (0, -g), (-g, 0)):
                # roll(a, dy, 0)[y] == a[y - dy], so the entry now
                # sitting at (y, x) belongs to the query dy*stride
                # pixels away in the other direction -- hence +dy, not
                # -dy. Getting this sign wrong does not crash; it just
                # stops the search converging, which is harder to spot.
                nb = np.roll(np.roll(rows, dy, 0), dx, 1)
                j, sy, sx = bank.decode(nb.reshape(-1))
                cand = bank.encode(j, sy + dy * stride,
                                   sx + dx * stride).reshape(gy, gx, k)
                cands.append(cand)
                dists.append(_dist(Q, bank, cand)); checks += cand.size
            rows, d2 = _keep_best(np.concatenate(cands, 2),
                                  np.concatenate(dists, 2), k,
                                  bank=bank, sep=sep, img_cap=img_cap)

        # -- random search at shrinking radius, from the current best
        #
        # One gap worth naming. Propagation and the local jumps both
        # keep the *image* fixed: they move (sy, sx) and never j. That
        # is correct for the two spatial axes, which have the coherence
        # PatchMatch exploits, and wrong for the third, which has none
        # -- nothing about matching image 3 makes image 4 a good guess.
        # So a position can only ever reach an image that its random
        # initialisation handed it, or that a neighbour passed along.
        # The widest radius therefore resamples the image too, which
        # costs nothing and restores the one axis the algorithm has no
        # structure for.
        r = max(1, rad0 >> it)
        first = True
        while r >= 1:
            j, sy, sx = bank.decode(rows[:, :, 0].reshape(-1))
            if first and len(bank.images) > 1:
                j = rng.integers(0, len(bank.images), j.shape)
                sy = (rng.random(j.shape) * bank.hp[j]).astype(np.int64)
                sx = (rng.random(j.shape) * bank.wp[j]).astype(np.int64)
            first = False
            jy = sy + rng.integers(-r, r + 1, sy.shape)
            jx = sx + rng.integers(-r, r + 1, sx.shape)
            cand = bank.encode(j, jy, jx).reshape(gy, gx, 1)
            dc = _dist(Q, bank, cand); checks += cand.size
            rows, d2 = _keep_best(np.concatenate([rows, cand], 2),
                                  np.concatenate([d2, dc], 2), k,
                                  bank=bank, sep=sep, img_cap=img_cap)
            r //= 2
    return Field(rows=rows, d2=d2, grid=grid or (gy, gx), stride=stride,
                 iters=int(iters), checks=int(checks))


def brute(Zq, bank: Bank, k=1, chunk=65536):
    """Exact nearest neighbours, by matmul. The baseline to beat.

    Written as |q|^2 + |z|^2 - 2 q.z rather than as a difference, because
    forming the differences means materialising (n_queries, n_entries, d)
    -- which at a dense bank and a full frame is tens of billions of
    floats. That mistake is easy to make and costs the machine, not just
    the clock.
    """
    Zq = np.asarray(Zq, np.float32)
    bestd = np.full((len(Zq), k), np.inf, np.float32)
    bestr = np.zeros((len(Zq), k), np.int64)
    # Chunk BOTH axes. Chunking only the bank still forms a
    # (queries, chunk) matrix -- 8,625 x 65,536 float32 is 2.3 GB, which
    # killed a measurement run. The product of the two chunk sizes is
    # what has to be bounded, not either one alone.
    qstep = max(1, 16_000_000 // max(chunk, 1))
    for q0 in range(0, len(Zq), qstep):
        Q = Zq[q0:q0 + qstep]
        qn = np.einsum("ij,ij->i", Q, Q)[:, None]
        bd = bestd[q0:q0 + qstep]
        br_ = bestr[q0:q0 + qstep]
        for s0 in range(0, bank.total, chunk):
            B = bank.Z[s0:s0 + chunk]
            d2 = qn + np.einsum("ij,ij->i", B, B)[None, :] - 2.0 * (Q @ B.T)
            kk = min(k, d2.shape[1])
            part = np.argpartition(d2, kk - 1, axis=1)[:, :kk]
            dd = np.take_along_axis(d2, part, 1)
            cr = np.concatenate([br_, (part + s0).astype(np.int64)], 1)
            cd = np.concatenate([bd, dd.astype(np.float32)], 1)
            o = np.argpartition(cd, k - 1, axis=1)[:, :k]
            bd = np.take_along_axis(cd, o, 1)
            br_ = np.take_along_axis(cr, o, 1)
        bestd[q0:q0 + qstep] = bd
        bestr[q0:q0 + qstep] = br_
    o = np.argsort(bestd, axis=1)
    return np.take_along_axis(bestr, o, 1), np.take_along_axis(bestd, o, 1)


def diversify(f: Field, bank: Bank, k=None, sep=8.0):
    """Thin a candidate set so the k kept are k *different* places.

    This exists because of a measurement that reversed an assumption.
    Searching harder makes the picture worse: on a 655k-entry bank, one
    propagation pass scored 4.441 on the NSS metric and exact k-NN
    scored 5.030, monotonically worse as the search improved. The cause
    is not the search but the bank's density. Every patch position of
    every source frame is an entry, so a patch's twelve nearest
    neighbours are largely *each other* -- the same spot in the same
    frame at one-pixel offsets. Measured: with exact k-NN the median
    distance between the twelve chosen source positions is 52 px and
    31.5% of pairs sit within 3 px; after four propagation passes the
    median collapses to 12 px. A softmax over twelve copies of one patch
    is an argmax, and an overlap-average of a tiled argmax has the wrong
    statistics.

    PatchMatch's randomness was supplying diversity by accident -- one
    pass gives a 135 px median and 5.8% near-duplicates, which is why
    the worst search gave the best picture. Better to ask for diversity
    on purpose: keep the best candidate, then each next-best that is at
    least `sep` pixels from everything kept so far, in its own image.
    Then the search can be run as hard as is useful without the
    candidate set collapsing.

    Greedy selection against a minimum separation is the standard move
    here; it is the spatial case of maximal marginal relevance, and of
    non-maximum suppression in detection.
    """
    gy, gx, m = f.rows.shape
    k = int(k or m)
    j, sy, sx = bank.decode(f.rows.reshape(-1))
    n = gy * gx
    j = j.reshape(n, m)
    sy = sy.reshape(n, m).astype(np.float32)
    sx = sx.reshape(n, m).astype(np.float32)
    flat_r = f.rows.reshape(n, m)
    flat_d = f.d2.reshape(n, m)

    keep = np.zeros((n, k), np.int64)
    taken = np.zeros((n, m), bool)
    keep[:, 0] = 0
    taken[:, 0] = True
    sep2 = float(sep) ** 2
    for slot in range(1, k):
        # distance from every candidate to every already-kept one
        ky = np.take_along_axis(sy, keep[:, :slot], 1)
        kx = np.take_along_axis(sx, keep[:, :slot], 1)
        kj = np.take_along_axis(j, keep[:, :slot], 1)
        d = ((sy[:, :, None] - ky[:, None, :]) ** 2
             + (sx[:, :, None] - kx[:, None, :]) ** 2)
        same = j[:, :, None] == kj[:, None, :]
        clash = ((d < sep2) & same).any(2) | taken
        # best candidate that clashes with nothing kept; if every one
        # clashes, fall back to the best unused, so k slots always fill.
        order = np.where(clash, np.inf, 0.0) + np.arange(m, dtype=np.float32)
        pick = order.argmin(1)
        allclash = clash.all(1)
        if allclash.any():
            alt = np.where(taken, np.inf, 0.0) + np.arange(m, dtype=np.float32)
            pick = np.where(allclash, alt.argmin(1), pick)
        keep[:, slot] = pick
        taken[np.arange(n), pick] = True

    rows = np.take_along_axis(flat_r, keep, 1).reshape(gy, gx, k)
    d2 = np.take_along_axis(flat_d, keep, 1).reshape(gy, gx, k)
    out = Field(rows=rows, d2=d2, grid=f.grid, stride=f.stride,
                iters=f.iters, checks=f.checks)
    out.held = f.held
    return out


def hysteresis(f: Field, warm: Field, Q, bank: Bank, lam=0.15):
    """Hold the previous frame's patch unless something is clearly better.

    This has to run *after* the search, and that is the whole lesson.
    The first version gave the warped candidates a discount when they
    were seeded, then ran two full passes of propagation and random
    search on top -- which found better matches everywhere and forgot
    the preference entirely. Measured on real footage: **0.0%** of
    positions kept their previous patch, and the warm run's match
    quality was identical to a cold one (1.397 against 1.395). The
    bonus was real and the search simply out-competed it.

    Applied at the end instead, the comparison is the one actually
    intended: keep the carried-over patch where its distance is within
    `(1 + lam)` of the best found. `lam` is therefore a plain statement
    of how much sharpness a surface may give up to stop flickering.
    """
    wd = _dist(Q, bank, warm.rows[:, :, :1])
    best = f.d2[:, :, :1]
    take = (wd <= best * (1.0 + float(lam)))[:, :, 0]
    rows = f.rows.copy()
    d2 = f.d2.copy()
    rows[take, 0] = warm.rows[take, 0]
    d2[take, 0] = wd[take, 0]
    out = Field(rows=rows, d2=d2, grid=f.grid, stride=f.stride,
                iters=f.iters, checks=f.checks + warm.rows[:, :, :1].size)
    out.held = float(take.mean())
    return out


def accuracy(Q, bank: Bank, f: Field, samples=256, seed=0):
    """How much worse than brute force is this field? Measured, not hoped.

    Returns the ratio of PatchMatch's best distance to the true best, on
    a random sample of query positions. 1.0 is exact.
    """
    gy, gx, _ = Q.shape
    rng = np.random.default_rng(seed)
    n = min(samples, gy * gx)
    ys = rng.integers(0, gy, n)
    xs = rng.integers(0, gx, n)
    _, td = brute(Q[ys, xs], bank, k=1)
    true = np.maximum(td[:, 0], 0.0)
    got = np.maximum(f.d2[ys, xs, 0], 0.0)
    return {"ratio": float(np.mean(got / np.maximum(true, 1e-6))),
            "exact_fraction": float(np.mean(got <= true + 1e-4)),
            "samples": int(n)}


# ------------------------------------------------- synthesis through a field

def detail(image, bank: Bank, k=12, iters=4, stride=1, seed=0,
           perplexity=4.0, warm: Field = None, lam=0.0, vp=0.0, cap=2.0,
           keep=2.0, gain=1.0, flow=None, prev: Field = None, sep=0.0,
           img_cap=0, post_sep=0.0, jitter=0.0, gamma=None, mu_scale=0.5,
           feather=0.0):
    """One retrieval pass over an image, using PatchMatch for the search.

    Same mathematics as `synth.detail_step` -- normalised matching,
    perplexity-calibrated softmax weights, back-projection onto the
    anchor -- with the exhaustive k-NN replaced by a field. Returns
    `(image, info, field)`; pass the field back as `prev` next frame,
    with that frame's `flow`, and the surfaces keep their texture.

    **Use `stride=4`.** The default of 1 is there for compatibility and
    it is the worst setting measured. At patch 12 and stride 2 every
    output pixel is the mean of 36 overlapping patch opinions, and that
    averaging -- not the search, and not the anchor's spectrum -- is
    what destroys the output's high frequencies. A sweep over five
    frames of two kinds of content:

        stride   2     4     6     8    10    12
        top octave, as a share of the reference's
                0.11  0.26  0.33  0.52  0.54  0.60
        hf_ratio on 2D animation (reference 0.118)
               0.058 0.123 0.161 0.203 0.199 0.210

    Stride 4 lands on the reference's `hf_ratio` on both content types,
    is the best setting on the natural-scene distance for textured
    frames at every value of MSCN's variance floor, and runs about five
    times faster than stride 2. Larger strides score better still on
    that distance for some content, but push `hf_ratio` to 1.7x the
    reference, and the distance is the instrument that has twice been
    wrong here -- so a direct spectral measurement with a known target
    gets the casting vote.

    `feather` and `gamma` both help textured content and hurt flat
    content, so both default to off. See their notes in
    `synth._unpatch_weighted`.
    """
    from . import synth as _S

    a = np.asarray(image, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 2:
        a = a[:, :, None]
    p = bank.patch
    P, grid = _S.patches_of(a, p, stride)
    Zq, mu, sd = bank.project(P)
    Q = Zq.reshape(grid[0], grid[1], -1)

    if prev is not None and flow is not None:
        warm = warp_field(prev, flow, bank, stride=stride)
    if jitter:
        # Search for a patch slightly unlike the one that is there.
        #
        # This looks like sabotage and is the single most effective knob
        # in the module. Measured on a rendered anchor: exact retrieval
        # scores 5.030 on the NSS metric, which is *worse* than the
        # 4.634 of the un-refined anchor -- retrieval done correctly
        # actively harms the picture. Jittering the query by half a
        # standard deviation before searching gives 4.143, the best
        # result anything here has produced, and the curve turns: 1.0
        # gives 4.452 and 2.0 gives 4.592, so there is a real interior
        # optimum rather than "more is better".
        #
        # Why: the anchor is a render, and the bank's closest match to a
        # rendered patch is whichever real patch is most render-like --
        # flattest, smoothest, least photographic. Exact retrieval
        # therefore echoes the anchor's own defects back at it. Enough
        # mismatch to miss that cluster, not so much that the structure
        # stops being respected, samples genuine photographic texture
        # conditioned loosely on the patch's coarse shape.
        #
        # Distances are always scored against the TRUE query afterwards,
        # so the softmax weights stay honest; only the lookup is
        # perturbed.
        jr = np.random.default_rng(seed + 9176)
        Qs = Q + (float(jitter) * Q.reshape(-1, Q.shape[-1]).std(0)
                  * jr.standard_normal(Q.shape)).astype(np.float32)
    else:
        Qs = Q
    f = search(Qs, bank, k=k, iters=iters, seed=seed, warm=warm, lam=0.0,
               stride=stride, grid=grid, sep=sep, img_cap=img_cap)
    if jitter:
        z = bank.Z[f.rows.reshape(-1)].reshape(*f.rows.shape, -1)
        f.d2 = ((Q[:, :, None, :] - z) ** 2).sum(-1).astype(np.float32)
    if post_sep:
        f = diversify(f, bank, k=k, sep=post_sep)
    if warm is not None and lam:
        f = hysteresis(f, warm, Q, bank, lam=lam)

    rows = f.rows.reshape(-1, f.k)
    d2 = np.maximum(f.d2.reshape(-1, f.k), 0.0)
    w = _S._softmax_at_perplexity(d2, perplexity)
    # Strip-wise, because (queries, k, p*p*c) is 2 GB at a full frame and
    # normalising it doubles that. Peak was 6.4 GB and the machine killed
    # a measurement run; this keeps it flat in frame size.
    dim = p * p * a.shape[2]
    outn = np.empty((len(rows), dim), np.float32)
    chunk = max(1, 2_000_000 // max(f.k * dim, 1))
    for s0 in range(0, len(rows), chunk):
        r = rows[s0:s0 + chunk]
        pix = bank.pixels(r.reshape(-1)).reshape(len(r), f.k, dim)
        pix -= pix.mean(2, keepdims=True)
        pix /= np.maximum(pix.std(2, keepdims=True), 1e-5)
        outn[s0:s0 + chunk] = np.einsum(
            "nk,nkd->nd", w[s0:s0 + chunk].astype(np.float32), pix)
    rebuilt = outn * sd[:, None] + mu[:, None]

    conf = (1.0 / (1.0 + d2.min(1) / max(bank.dim, 1))).astype(np.float32)
    st = {}
    got = _S._unpatch_weighted(rebuilt, conf, grid, a.shape, p, stride,
                               vp=vp, cap=cap, stats=st, gamma=gamma,
                               mu_scale=mu_scale, feather=feather)
    base = _S._lowpass(a, keep)
    hi = (got - _S._lowpass(got, keep)) * gain
    y = np.clip(base + hi, 0.0, 1.0)

    info = {"patch": p, "k": int(f.k), "stride": int(stride),
            "eff_neighbours": float(_S.effective_neighbours(w)),
            "confidence": float(conf.mean()),
            "checks_per_query": f.report()["checks_per_query"],
            "held": round(f.held, 4), "jitter": float(jitter),
            "mean_d2": float(d2[:, 0].mean())}
    info.update(st)
    return y, info, f


def sequence(frames, bank: Bank, flows=None, lam=0.1, iters=(4, 2), **kw):
    """Refine a run of frames, each warm-started from the one before.

    `flows[i]` is the motion from frame i to frame i+1, as `skarla.flow`
    gives it. The first frame pays the full search; every later frame
    starts from its predecessor's field warped along the flow, so it
    converges in fewer passes *and* keeps the same patch on the same
    surface. Both effects come from the same line.
    """
    out, infos, prev = [], [], None
    first, rest = (iters if isinstance(iters, (tuple, list)) else (iters, iters))
    for i, fr in enumerate(frames):
        fl = None
        if prev is not None and flows is not None and i - 1 < len(flows):
            fl = flows[i - 1]
        y, info, prev = detail(fr, bank, iters=(first if i == 0 else rest),
                               lam=(0.0 if i == 0 else lam), flow=fl,
                               prev=(None if i == 0 else prev), **kw)
        info["frame"] = i
        out.append(y)
        infos.append(info)
    return out, infos
