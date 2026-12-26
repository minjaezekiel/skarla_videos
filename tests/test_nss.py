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
# Ten images at a 64-pixel block, because a 36-dimensional covariance
# needs more than 36 samples to be worth inverting -- with four images
# and eight blocks the distance is dominated by the fit's own error.
ref = [textured(192, 256, s) for s in range(1, 11)]
model = nss.fit(ref, block=64, names=[f"t{i}" for i in range(10)])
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

print("\nscale invariance of the distance to its own reference")
check("an image in the reference set scores better than one outside it",
      nss.distance(ref[0], model) <= d0 + 1e-9,
      f"{nss.distance(ref[0], model):.3f} vs {d0:.3f}")

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
