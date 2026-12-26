# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for retrieval-guided synthesis.

The central claim is checkable against arithmetic rather than against an
opinion, so it is: **retrieval with softmax weights is exactly the score
of the kernel-smoothed empirical distribution**, and that is tested
against a numerical gradient of `log p_sigma`, not against a picture.

Everything else is tested against something that could fail: the denoiser
against PSNR on data the index does not contain, the temperature
calibration against the effective neighbour count it promises, and the
detail transfer against the two things it must not do -- move the
geometry, or change the colour.

Run: python3 tests/test_synth.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import synth as S
from skarla import synthwatch as W

PASS = FAIL = 0


def _raises(fn):
    try:
        fn(); return False
    except Exception:
        return True


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def picture(h=96, w=128, seed=0, grain=0.08):
    """A deterministic test image with structure at several scales.

    `grain` matters: an index built from grainy images cannot denoise
    below its own grain, so the denoising test asks for clean sources.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    a = np.stack([0.5 + 0.4 * np.sin(6 * xx + 2 * yy),
                  0.5 + 0.4 * np.cos(5 * yy - xx),
                  0.5 + 0.3 * np.sin(9 * (xx + yy))], -1)
    if grain:
        a = a + grain * rng.standard_normal(a.shape)
    return np.clip(a, 0, 1).astype(np.float32)


print("the identity the whole idea rests on")
# Retrieval == the score of a Gaussian KDE, by Tweedie. If this is not
# exact then nothing downstream is what it claims to be.
rng = np.random.default_rng(0)
N, D, sig = 60, 7, 0.8
Y = rng.normal(size=(N, D)) * 1.5
x = rng.normal(size=D)


def logp(q):
    d2 = ((q - Y) ** 2).sum(1)
    m = (-d2 / (2 * sig ** 2)).max()
    return m + math.log(float(np.exp(-d2 / (2 * sig ** 2) - m).sum()) / N)


num = np.array([(logp(x + 1e-6 * np.eye(D)[i]) - logp(x - 1e-6 * np.eye(D)[i]))
                / 2e-6 for i in range(D)])
d2 = ((x - Y) ** 2).sum(1)
w = np.exp(-d2 / (2 * sig ** 2) - (-d2 / (2 * sig ** 2)).max())
w /= w.sum()
ana = (w @ Y - x) / sig ** 2
err = float(np.abs(num - ana).max())
check("softmax retrieval equals grad log p_sigma, to numerical precision",
      err < 1e-6, f"max abs difference {err:.2e}")
check("and it is not trivially zero", float(np.abs(ana).max()) > 0.1)

print("\npatches")
img = picture(32, 40)
P, grid = S.patches_of(img, 6)
check("every patch is extracted", P.shape == (27 * 35, 6 * 6 * 3), str(P.shape))
check("the grid is right", grid == (27, 35), str(grid))
back = S.unpatch(P, grid, img.shape, 6)
check("overlap-averaging patches of an image returns that image",
      float(np.abs(back - img).max()) < 1e-5,
      f"max error {float(np.abs(back - img).max()):.2e}")
try:
    S.patches_of(np.zeros((4, 4, 3), np.float32), 8)
    check("a patch bigger than the image is refused", False)
except ValueError:
    check("a patch bigger than the image is refused", True)

print("\nthe temperature, which is calibrated and not guessed")
# The bug this guards: a temperature carried over from pixel space was
# 1e6 too cold, making the softmax an argmax that copied one patch.
for scale in (1e-4, 1.0, 1e4):
    d2s = np.sort(rng.random((200, 12)) * scale, axis=1)
    got = [S.effective_neighbours(S._softmax_at_perplexity(d2s, t))
           for t in (2.0, 4.0, 8.0)]
    check(f"perplexity is hit at distance scale {scale:g}",
          all(abs(g - t) < 0.1 for g, t in zip(got, (2.0, 4.0, 8.0))),
          str([round(g, 2) for g in got]))
check("weights are a distribution",
      abs(float(S._softmax_at_perplexity(np.sort(rng.random((50, 12)), 1),
                                         4.0).sum(1).mean()) - 1.0) < 1e-5)
check("effective neighbours is 1 for a one-hot weighting",
      abs(S.effective_neighbours(np.array([[1.0, 0, 0, 0]])) - 1.0) < 1e-6)
check("and k for a uniform one",
      abs(S.effective_neighbours(np.full((1, 8), 0.125)) - 8.0) < 1e-6)

print("\nthe index")
train = [picture(72, 96, s) for s in (1, 2, 3, 4)]
idx = S.PatchIndex.build(train, patches=(6, 10), per_image=1500, seed=0)
rep = idx.report()
check("it has a level per patch size", len(rep["levels"]) == 2, str(rep))
check("entries were taken from every image", rep["images"] == 4)
check("each entry remembers which image it came from",
      all(set(np.unique(lv.source)) <= set(range(4)) for lv in idx.levels))
lv = idx.levels[0]
check("normalised entries are zero-mean and unit-contrast",
      abs(float(lv.Yn.mean())) < 1e-5 and abs(float(lv.Yn.std(1).mean()) - 1) < 1e-4)
check("the search space is reduced", lv.Zn.shape[1] < lv.dim,
      f"{lv.Zn.shape[1]} of {lv.dim}")
try:
    S.PatchIndex.build([])
    check("an empty index is refused", False)
except ValueError:
    check("an empty index is refused", True)

print("\nmilestone 1: the posterior mean is a denoiser")
held = picture(64, 80, 99, grain=0.0)      # not in the index
idx2 = S.PatchIndex.build([picture(72, 96, s, grain=0.0) for s in (99, 98)],
                          patches=(8,), per_image=3000, seed=0)


def psnr(a, b):
    return 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


for s in (0.08, 0.20):
    n = held + np.random.default_rng(5).normal(0, s, held.shape).astype(np.float32)
    y, info = S.posterior_mean(n, idx2, s, k=12)
    gain = psnr(np.clip(y, 0, 1), held) - psnr(n, held)
    check(f"denoising at sigma={s} gains more than 3 dB", gain > 3.0,
          f"{gain:+.2f} dB")
    check(f"  and it reports how many entries it blended (sigma={s})",
          1.0 <= info["eff_neighbours"] <= 12.0,
          str(info["eff_neighbours"]))

print("\nmilestone 3: detail transfer holds the picture where it is")
# This index needs detail in it, so these sources keep their grain:
# transfer can only put back what the index holds.
idx3 = S.PatchIndex.build([picture(72, 96, s) for s in (11, 12)],
                          patches=(8,), per_image=3000, seed=0)
anchor = picture(64, 80, 7)
flat = W._blur(anchor, 3)            # a smooth 'render' with no detail
y, tr = S.transfer(flat, idx3, strength=0.10, rungs=3, k=12, stride=2,
                   keep=2.0, gain=1.5, perplexity=4.0)
m = W.measure(y, anchor=flat)
check("detail goes up", m["detail_x"] > 1.2, f"{m['detail_x']:.2f}x")
check("the colour does not move: back-projection pins the low frequencies",
      m["colour"] < 0.01, f"colour drift {m['colour']:.5f}")
check("the geometry barely moves", m["drift"] < 0.08, f"drift {m['drift']:.4f}")
check("every rung reports its effective neighbour count",
      all(1.0 <= r["eff_neighbours"] <= 12.5 for r in tr),
      str([round(r["eff_neighbours"], 2) for r in tr]))
check("and its sigma, descending",
      all(a["sigma"] > b["sigma"] for a, b in zip(tr, tr[1:])),
      str([r["sigma"] for r in tr]))
stronger, _ = S.transfer(flat, idx3, strength=0.10, rungs=3, k=12, stride=2,
                         keep=2.0, gain=3.0, perplexity=4.0)
check("gain is monotone: more gain, more detail",
      W.measure(stronger, anchor=flat)["detail_x"] > m["detail_x"],
      f"{W.measure(stronger, anchor=flat)['detail_x']:.2f} vs {m['detail_x']:.2f}")

print("\nthe sampler")
x0, tr0 = S.sample(idx2, shape=(32, 40, 3), sigmas=S.anneal(0.4, 0.05, 4),
                   k=8, stride=2, seed=0)
check("sampling from noise returns an image in range",
      x0.shape == (32, 40, 3) and 0.0 <= float(x0.min())
      and float(x0.max()) <= 1.0, str(x0.shape))
check("and a trace with one row per rung", len(tr0) == 4, str(len(tr0)))
check("patch distance falls as sigma falls -- it is approaching the data",
      tr0[-1]["patch_distance"] < tr0[0]["patch_distance"],
      f"{tr0[0]['patch_distance']:.3f} -> {tr0[-1]['patch_distance']:.3f}")
check("the ladder descends", S.anneal(0.5, 0.02, 6)[0] == 0.5
      and abs(S.anneal(0.5, 0.02, 6)[-1] - 0.02) < 1e-9)
check("it is reproducible for a given seed",
      float(np.abs(S.sample(idx2, shape=(16, 20, 3),
                            sigmas=S.anneal(0.3, 0.1, 2), k=8, stride=2,
                            seed=3)[0]
                   - S.sample(idx2, shape=(16, 20, 3),
                              sigmas=S.anneal(0.3, 0.1, 2), k=8, stride=2,
                              seed=3)[0]).max()) == 0.0)

print("\nwatching it, which has to be cheap or it will not be done")
m0 = W.measure(flat, anchor=anchor, ref=anchor)
check("a blurred image reports less detail than its source",
      m0["detail_x"] < 1.0, f"{m0['detail_x']:.3f}")
check("noise separates added detail from added mess",
      W.measure(anchor)["noise"]
      < W.measure(np.clip(anchor + np.random.default_rng(0).normal(
          0, 0.05, anchor.shape), 0, 1).astype(np.float32))["noise"])
check("psnr appears only when a reference is given",
      "psnr" in m0 and "psnr" not in W.measure(flat))
check("the low-pass preserves shape",
      W._blur(anchor, 4).shape == anchor.shape)
wt = W.Watch(anchor=flat, label="t")
for r in tr:
    wt(y, r)
check("a watch collects one row per call", len(wt.rows) == len(tr))
check("and can say which was best", wt.best("detail_x") is not None)
check("the table names its columns", "detail_x" in wt.table())

# ---- coarse-to-fine sampling ------------------------------------------------
print("cascade")
def _scene(h=72, w=96, seed=0):
    """Images with real layout: a bright band over a dark one, plus
    texture. A patch index built from these can only reproduce the
    layout if it is given a canvas small enough to see it."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(4):
        a = np.zeros((h, w, 3), np.float32)
        horizon = int(h * (0.35 + 0.05 * i))
        a[:horizon] = (0.62, 0.70, 0.86)
        a[horizon:] = (0.18, 0.26, 0.13)
        a += rng.normal(0, 0.06, a.shape).astype(np.float32)
        out.append(np.clip(a, 0, 1))
    return out

imgs = _scene()
idxs = S.pyramid_index(imgs, (48, 64), levels=3, per_image=1500)
check("pyramid_index returns one index per level", len(idxs) == 3, len(idxs))
check("every level has entries", all(ix.levels[0].n > 0 for ix in idxs),
      [ix.levels[0].n for ix in idxs])
check("coarse levels hold fewer patches than fine ones",
      idxs[0].levels[0].n < idxs[-1].levels[0].n,
      [ix.levels[0].n for ix in idxs])

out, tr = S.cascade(idxs, (48, 64, 3), seed=0, stride=4, draw=1.0)
check("cascade returns the requested shape", out.shape == (48, 64, 3),
      out.shape)
check("cascade reports one record per level", len(tr) == 3, len(tr))
check("cascade climbs to the target size",
      tr[-1]["size"] == (48, 64) and tr[0]["size"] == (12, 16),
      [r["size"] for r in tr])
check("cascade output is in range", out.min() >= 0.0 and out.max() <= 1.0)
check("cascade is deterministic",
      np.allclose(out, S.cascade(idxs, (48, 64, 3), seed=0, stride=4,
                                 draw=1.0)[0]))
check("a different seed gives a different image",
      not np.allclose(out, S.cascade(idxs, (48, 64, 3), seed=7, stride=4,
                                     draw=1.0)[0]))

# The claim the whole function exists for: it must beat the flat sampler
# from noise, because an 8x8 patch on a full canvas cannot place a horizon.
flat, _ = S.sample(idxs[-1], shape=(48, 64, 3), seed=0, stride=4, draw=1.0)
check("cascade holds more variance than the flat sampler from noise",
      out.std() > flat.std(), (round(float(out.std()), 4),
                               round(float(flat.std()), 4)))
check("and the coarse level is where that variance appears",
      tr[0]["std"] > flat.std(), (tr[0]["std"], round(float(flat.std()), 4)))

check("cascade refuses an empty index list", _raises(
    lambda: S.cascade([], (16, 16, 3))))
one, _ = S.cascade(idxs[-1:], (24, 32, 3), seed=1, stride=4)
check("a single level still works", one.shape == (24, 32, 3), one.shape)

# oversample is the knob that decides whether the coarse bank holds
# layouts or swatches, so it must actually change the bank.
small = S.pyramid_index(imgs, (48, 64), levels=3, per_image=1500,
                        oversample=1.0)
big = S.pyramid_index(imgs, (48, 64), levels=3, per_image=1500,
                      oversample=3.0)
check("oversample changes the coarse bank",
      small[0].levels[0].n != big[0].levels[0].n,
      (small[0].levels[0].n, big[0].levels[0].n))

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
