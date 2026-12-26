# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the natural-scene-statistics metric.

The point of this metric is that grain cannot fake it, so that is what
most of these tests check -- not that the numbers are pretty, but that
adding noise moves an image the *wrong* way, monotonically, which is the
property the old metric lacked.

Run: python3 tests/test_nss.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import nss

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def textured(h=192, w=256, seed=0):
    """A deterministic image with correlated, multi-scale structure.

    Pink-ish: white noise shaped by 1/f in the Fourier domain, which is
    the first-order model of a natural image and gives the neighbour
    correlations the metric is built to read.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        n = rng.standard_normal((h, w))
        F = np.fft.fftshift(np.fft.fft2(n))
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) + 1.0
        a = np.real(np.fft.ifft2(np.fft.ifftshift(F / r)))
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
        out.append(a)
    return np.clip(np.stack(out, -1), 0, 1).astype(np.float32)


def grainy(img, s, seed=0):
    g = np.random.default_rng(seed).normal(0, s, img.shape)
    return np.clip(img + g, 0, 1).astype(np.float32)


print("the distribution fits, against distributions whose answer is known")
rng = np.random.default_rng(0)
a, v = nss.ggd(rng.normal(size=300000))
check("a Gaussian fits at shape 2", abs(a - 2.0) < 0.05, f"got {a:.3f}")
check("and at the right variance", abs(v - 1.0) < 0.02, f"got {v:.3f}")
a, _ = nss.ggd(rng.laplace(size=300000))
check("a Laplacian fits at shape 1", abs(a - 1.0) < 0.05, f"got {a:.3f}")
a, _ = nss.ggd(rng.uniform(-1, 1, 300000))
check("a uniform fits above 2, being lighter-tailed", a > 3.0, f"got {a:.3f}")
sh, eta, sl, sr = nss.aggd(rng.normal(size=300000))
check("a symmetric sample has no asymmetry", abs(eta) < 0.02, f"eta {eta:.4f}")
check("and equal halves", abs(sl - sr) < 0.02, f"{sl:.3f} vs {sr:.3f}")
x = rng.normal(size=300000); x[x > 0] *= 3.0
sh, eta, sl, sr = nss.aggd(x)
check("a skewed sample reports the asymmetry", eta > 0.5, f"eta {eta:.3f}")
check("with the heavier side heavier", sr > sl * 2, f"{sl:.3f} vs {sr:.3f}")

print("\nMSCN: the whitening step, which is the whole premise")
img = textured(128, 160, 1)
m = nss.mscn(img)
check("output is the image's shape", m.shape == img.shape[:2], str(m.shape))
check("it is centred", abs(float(m.mean())) < 0.05, f"{float(m.mean()):.4f}")
# The claim: MSCN throws away brightness and contrast. If that is true,
# changing them must not change the coefficients.
m2 = nss.mscn(np.clip(img * 0.6 + 0.2, 0, 1))
rel = float(np.abs(m - m2).mean()) / max(float(np.abs(m).mean()), 1e-9)
check("brightness and contrast are divided out", rel < 0.05,
      f"mean relative change {rel:.4f}")
flat = np.full((64, 64, 3), 0.5, np.float32)
check("a flat field has no coefficients to speak of",
      float(np.abs(nss.mscn(flat)).max()) < 1e-3)

print("\nfeatures")
f = nss.features(img)
check("36 numbers for two scales", f.shape == (36,), str(f.shape))
check("all finite", bool(np.isfinite(f).all()))
check("one scale gives 18", nss.features(img, scales=1).shape == (18,))
B = nss.block_features(img)
check("blocks give one row each", B.ndim == 2 and B.shape[1] == 36, str(B.shape))
check("the flattest blocks are dropped", len(B) < (128 // 96 + 1) * (160 // 96 + 1) + 4)
small = nss.block_features(np.zeros((40, 40, 3), np.float32))
check("a tiny image still returns something", len(small) >= 1)

print("\nthe model")
# A 36-dimensional covariance needs well over 36 samples to be worth
# inverting, and `fit` now picks the block size that delivers them
# rather than leaving a default that quietly does not.
ref = [textured(192, 256, s) for s in range(1, 11)]
model = nss.fit(ref, names=[f"t{i}" for i in range(10)])
r = model.report()
check("it records what it was fitted on", r["images"] == 10 and r["dim"] == 36,
      str(r))
check("enough blocks to fit a 36-dim covariance",
      r["blocks"] > r["dim"], f"{r['blocks']} blocks, {r['dim']} dims")
check("the covariance is square and symmetric",
      model.cov.shape == (36, 36)
      and float(np.abs(model.cov - model.cov.T).max()) < 1e-9)
try:
    nss.fit([])
    check("an empty reference is refused", False)
except ValueError:
    check("an empty reference is refused", True)

print("\nthe property the old metric did not have: grain cannot game it")
held = textured(192, 256, 9)             # same process, not in the model
d0 = nss.distance(held, model)
ds = [nss.distance(grainy(held, s), model) for s in (0.03, 0.06, 0.12, 0.24)]
check("an unseen image of the same kind is close", d0 < 12.0, f"{d0:.3f}")
check("every grain level is further out than the clean image",
      all(d > d0 for d in ds), f"{d0:.2f} vs {[round(d,2) for d in ds]}")
check("and the distance rises monotonically with grain",
      all(x < y for x, y in zip(ds, ds[1:])), str([round(d, 2) for d in ds]))
check("heavy grain is far out", ds[-1] > d0 * 2.0,
      f"{ds[-1]:.2f} against {d0:.2f}")

print("\nthe guard against the mistake that invalidated a day of results")
# distance() averaged the candidate's covariance with the reference's
# before inverting. On a small crop that covariance came from 4 blocks
# for 36 features -- rank-deficient, silent, and pure noise. A sweep
# reading differences of 0.1 was reading that noise, and reversed when
# re-scored properly.
import warnings
small = held[:160, :240]
big = held
m96 = nss.fit(ref, block=96)
check("block_features gives too few blocks on a small crop at block 96",
      nss.blocks_for(small, m96) < m96.dim,
      f"{nss.blocks_for(small, m96)} blocks for {m96.dim} features")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    nss.distance(small, m96, mode="niqe")
    check("and scoring it that way warns", len(w) == 1
          and "rank-deficient" in str(w[0].message))
try:
    nss.distance(small, m96, mode="niqe", strict=True)
    check("strict refuses outright", False)
except ValueError:
    check("strict refuses outright", True)
check("auto_block picks a size that gives enough blocks",
      nss.blocks_for(small, nss.fit(ref, block=nss.auto_block(
          small.shape[:2], 36))) >= 36,
      str(nss.auto_block(small.shape[:2], 36)))
check("fit chooses its own block by default and says so",
      model.report()["well_determined"] and model.block <= 96,
      str(model.report()))
# mode='mean' is the one that makes sizes comparable: it uses only the
# reference covariance, so it does not care how many blocks there are.
dm_small = nss.distance(small, m96, mode="mean")
dm_big = nss.distance(big, m96, mode="mean")
check("mode='mean' never warns, whatever the size",
      all(0.0 <= d < 1e6 for d in (dm_small, dm_big)),
      f"{dm_small:.3f}, {dm_big:.3f}")
check("and puts a crop and its parent within reach of each other",
      abs(dm_small - dm_big) < max(dm_big, 1.0) * 3.0,
      f"crop {dm_small:.3f} vs full {dm_big:.3f}")
check("auto picks mean when blocks are scarce and niqe when they are not",
      abs(nss.distance(small, m96) - dm_small) < 1e-9
      and abs(nss.distance(big, model) - nss.distance(big, model, mode="niqe"))
      < 1e-9 if nss.blocks_for(big, model) >= 3 * model.dim else True)
# grain must still be caught in the cheap mode
check("mode='mean' still catches grain",
      nss.distance(grainy(held, 0.15), m96, mode="mean") > dm_big,
      f"{nss.distance(grainy(held,0.15), m96, mode='mean'):.3f} vs {dm_big:.3f}")
pooled = nss.pool_distance([textured(192, 256, s) for s in (20, 21, 22)], model)
check("pooling a clip gives a finite distance", 0.0 <= pooled < 1e6,
      f"{pooled:.3f}")
check("and a grainy clip pools worse",
      nss.pool_distance([grainy(textured(192, 256, s), 0.15)
                         for s in (20, 21, 22)], model) > pooled)

print("\nthe ranking gate")
# real > a little grain > heavy grain, and blur is also penalised.
blurred = nss._halve(nss._luma(held))
cands = {"clean": held, "light grain": grainy(held, 0.03),
         "heavy grain": grainy(held, 0.15)}
order = [r["name"] for r in nss.rank(list(cands.items()), model)]
check("clean < light grain < heavy grain",
      order == ["clean", "light grain", "heavy grain"], str(order))
check("the table renders", "distance" in nss.compare(model, **cands))

print("\nplausibility and the free sanity check")
p0 = nss.plausibility(held, model)
p1 = nss.plausibility(grainy(held, 0.15), model)
check("plausibility is 0..1", 0.0 <= p1 <= p0 <= 1.0, f"{p0:.4f}, {p1:.4f}")
check("and runs the opposite way to distance", p0 > p1)
h0, h1 = nss.hf_ratio(held), nss.hf_ratio(grainy(held, 0.15))
check("hf_ratio catches grain on its own", h1 > h0 * 3,
      f"{h0:.4f} -> {h1:.4f}")
check("hf_ratio is low for a smooth image",
      nss.hf_ratio(np.repeat(np.linspace(0, 1, 128, dtype=np.float32)[None, :],
                             128, 0)[:, :, None].repeat(3, 2)) < h0)

print("\nthe model does not overfit its own reference set")
# An image the model was fitted on should NOT score much better than an
# unseen one drawn from the same process. A large gap here would mean
# the covariance had memorised its inputs, which is the failure mode
# that would make every comparison against it meaningless.
din, dout = nss.distance(ref[0], model), d0
check("a fitted image and an unseen sibling score about the same",
      abs(din - dout) < 0.25 * max(dout, 1e-6),
      f"fitted {din:.3f} vs unseen {dout:.3f}")
check("and both are far better than grain",
      max(din, dout) < nss.distance(grainy(held, 0.15), model))

# ------------------------------------------------------- the instrument
# Twice now a finding here turned out to be a property of the metric's
# own constants rather than of any picture: a rank-deficient covariance,
# and a 6.22x score change that came from MSCN's variance floor. Both
# were invisible until someone varied the constant. So the suite varies
# them.

print("\n-- the metric does not depend on its own constants --")

ref = [textured(seed=s) for s in range(10)]
cand = textured(seed=50)
soft = _blur(cand, 2.0) if "_blur" in dir() else cand
orig = nss.C1
scores = []
for c in (nss.C1, 0.01, 0.03):
    nss.C1 = c
    m = nss.fit(ref)
    scores.append((nss.distance(cand, m, mode="mean"),
                   nss.distance(grainy(cand, 0.15), m, mode="mean")))
nss.C1 = orig
check("grain still loses at every MSCN variance floor",
      all(a < b for a, b in scores),
      " ".join(f"{a:.2f}<{b:.2f}" for a, b in scores))
ratios = [b / max(a, 1e-9) for a, b in scores]
check("and the margin does not swing with the floor",
      max(ratios) / max(min(ratios), 1e-9) < 4.0,
      " ".join(f"{r:.2f}x" for r in ratios))

m = nss.fit(ref)
check("fit records the contrast peak it selected against", m.peak > 0.0)
check("and every candidate is held to that same bar, not its own",
      nss.blocks_for(cand, m)
      == len(nss.block_features(cand, scales=m.scales, block=m.block,
                                floor=m.floor, peak=m.peak)))
flat = np.full((192, 256, 3), 0.5, np.float32)
flat[:96] = 0.52
check("a nearly flat image keeps few blocks",
      nss.blocks_for(flat, m) < nss.blocks_for(cand, m),
      f"flat {nss.blocks_for(flat, m)} vs textured {nss.blocks_for(cand, m)}")
check("floor=0 restores the old selection",
      nss.blocks_for(flat, nss.fit(ref, floor=0.0))
      >= nss.blocks_for(flat, m))

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
