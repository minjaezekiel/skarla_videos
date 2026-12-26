# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the realism measurements and the grade that fits them.

The hard part of testing this is that "looks real" is not a thing a test can
assert. What *can* be asserted is that each statistic responds to the thing it
claims to measure -- add grain and the noise figure rises, clip the highlights
and the clipping figure rises -- and that the fitter improves the number it is
optimising without quietly repainting the picture to get there.

That last one has its own section, because the first version of `match` did
exactly that: it took a blue-grey render and returned a washed-out cream one
that scored twice as well and looked much worse.

Run: python3 tests/test_realism.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import realism, post

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

RNG = np.random.default_rng(3)
H, W = 120, 160
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
# a plain synthetic frame: smooth, clean, hard-edged, nothing a camera does
BASE = np.clip(np.dstack([
    0.30 + 0.35 * (xx / W), 0.34 + 0.30 * (yy / H),
    0.46 + 0.20 * (xx / W)]), 0, 1)
BASE[40:80, 50:110] = np.array([0.82, 0.80, 0.74])


print("each statistic responds to its own cause")
m = realism.measure(BASE)
check("a clean frame has no measurable noise", m["noise_luma"] < 1e-3)
noisy = np.clip(BASE + RNG.normal(0, 0.02, BASE.shape), 0, 1)
check("adding grain raises the noise figure",
      realism.measure(noisy)["noise_luma"] > m["noise_luma"] + 5e-3)
check("a clean frame clips nothing", m["clipped"] < 1e-6)
blown = np.clip(BASE * 2.2, 0, 1)
check("blowing the exposure raises the clipped fraction",
      realism.measure(blown)["clipped"] > 0.1)
check("and drops the highlight rolloff",
      realism.measure(blown)["highlight_rolloff"] < m["highlight_rolloff"])
check("vignetting raises the vignette figure",
      realism.measure(post.vignette(BASE.copy(), amount=0.3))["vignette"]
      > m["vignette"] + 0.05)
check("aberration raises the fringe figure",
      realism.measure(post.chromatic_aberration(BASE.copy(), 2.0))["chroma_fringe"]
      > m["chroma_fringe"])
from skarla._imageops import gaussian
soft = np.dstack([gaussian(BASE[..., c], 1.4) for c in range(3)])
check("softening lowers acutance", realism.measure(soft)["acutance"] <= m["acutance"])
check("chroma noise is distinguished from luma noise",
      realism.measure(np.clip(BASE + np.dstack([
          RNG.normal(0, 0.03, (H, W)), np.zeros((H, W)),
          RNG.normal(0, 0.03, (H, W))]), 0, 1))["noise_chroma_ratio"]
      > realism.measure(noisy)["noise_chroma_ratio"])
check("every statistic is finite", all(np.isfinite(v) for v in m.values()))
check("measure accepts a PIL image as well as an array",
      abs(realism.measure(Image.fromarray((BASE * 255).astype(np.uint8)))["mid_grey"]
          - m["mid_grey"]) < 0.01)

print("\nscoring")
check("a score is between 0 and 1", 0.0 <= realism.score(BASE) <= 1.0)
check("a frame scores 1.0 against itself",
      abs(realism.score(BASE, BASE) - 1.0) < 1e-9)
check("a clipped frame scores worse than a clean one",
      realism.score(blown) < realism.score(BASE))
check("distance names every statistic it judged",
      set(realism.distance(BASE)) == set(realism.distance(BASE, BASE)))
check("distance from itself is zero",
      max(realism.distance(BASE, BASE).values()) < 1e-9)

print("\nthe post chain is arithmetic, and reversible in the ways it claims")
flat = {k: 0.0 for k in realism.SPACE}
flat.update({"gamma": 1.0, "gain": 1.0, "saturation": 1.0})
out = realism.apply(BASE, flat)
check("neutral parameters leave the frame essentially unchanged",
      float(np.abs(out - BASE).mean()) < 0.01,
      f"mean change {float(np.abs(out - BASE).mean()):.4f}")
check("apply stays in range", out.min() >= 0.0 and out.max() <= 1.0)
check("exposure brightens",
      realism.apply(BASE, {**flat, "exposure": 0.8}).mean() > out.mean())
check("saturation below 1 desaturates",
      realism.measure(realism.apply(BASE, {**flat, "saturation": 0.2}))["saturation"]
      < realism.measure(out)["saturation"])
check("grain adds noise",
      realism.measure(realism.apply(BASE, {**flat, "grain": 0.03}))["noise_luma"]
      > realism.measure(out)["noise_luma"])
check("apply is deterministic for a given seed",
      np.array_equal(realism.apply(BASE, {**flat, "grain": 0.02}, seed=5),
                     realism.apply(BASE, {**flat, "grain": 0.02}, seed=5)))
check("and the seed actually changes the grain",
      not np.array_equal(realism.apply(BASE, {**flat, "grain": 0.02}, seed=1),
                         realism.apply(BASE, {**flat, "grain": 0.02}, seed=2)))

print("\nfitting")
fit = realism.match(blown, budget=120, seed=1)
check("match improves the score it is optimising",
      fit.score_after > fit.score_before,
      f"{fit.score_before:.3f} -> {fit.score_after:.3f}")
check("and fixes the fault that was actually there",
      realism.measure(realism.apply(blown, fit.params, seed=1))["clipped"]
      < realism.measure(blown)["clipped"] / 4)
check("it reports how much work it did", fit.evaluations > 0)
check("every parameter it chose is inside its declared range",
      all(realism.SPACE[k][0] - 1e-9 <= v <= realism.SPACE[k][1] + 1e-9
          for k, v in fit.params.items()))
check("Match prints readably", "realism" in str(fit))
check("fitting is reproducible",
      realism.match(blown, budget=60, seed=4).params
      == realism.match(blown, budget=60, seed=4).params)

print("\nfidelity: the cure must not be worse than the disease")
base_mean = BASE.mean(axis=(0, 1))
def drift(f):
    return float(np.abs(realism.apply(BASE, f.params, seed=1).mean(axis=(0, 1))
                        - base_mean).mean())
loose = realism.match(BASE, budget=140, seed=1, fidelity=0.0)
tight = realism.match(BASE, budget=140, seed=1, fidelity=1.4)
check("without a fidelity term the grade repaints the scene",
      drift(loose) > drift(tight),
      f"loose {drift(loose):.4f} vs tight {drift(tight):.4f}")
check("with it, the picture survives", drift(tight) < 0.05, f"{drift(tight):.4f}")
check("a higher fidelity moves the picture less",
      drift(realism.match(BASE, budget=140, seed=1, fidelity=4.0))
      <= drift(tight) + 1e-6)
check("fidelity does not stop it fixing a real fault",
      realism.measure(realism.apply(
          blown, realism.match(blown, budget=140, seed=1).params,
          seed=1))["clipped"] < 0.05)

print("\nidentity is always a candidate")
check("IDENTITY leaves a frame alone",
      float(np.abs(realism.apply(BASE, realism.IDENTITY) - BASE).max()) < 1e-5,
      f"{float(np.abs(realism.apply(BASE, realism.IDENTITY) - BASE).max()):.2e}")
check("it names every parameter the space has",
      set(realism.IDENTITY) == set(realism.SPACE))
check("and every value is inside its range",
      all(realism.SPACE[k][0] - 1e-9 <= v <= realism.SPACE[k][1] + 1e-9
          for k, v in realism.IDENTITY.items()))

# The bug this exists for: a frame matched against itself is already perfect,
# and the search -- which starts from the middle of SPACE, itself a heavy
# grade, and used not to evaluate identity at all -- would hand back whatever
# least-bad point it reached. Measured 1.0000 -> 0.6007 at budget 60.
same = realism.match(BASE, reference=BASE, budget=60, seed=0)
check("a frame matched against itself is left alone",
      same.score_after > same.score_before - 1e-6,
      f"{same.score_before:.4f} -> {same.score_after:.4f}")
check("and the parameters returned are identity, not a near miss",
      all(abs(same.params[k] - v) < 1e-9
          for k, v in realism.IDENTITY.items()), str(same.params))

# Across budgets and on frames that do need work: never worse than nothing.
worse = []
for _b in (40, 120, 240):
    for _frame, _ref in ((blown, None), (BASE, None), (blown, BASE),
                         (BASE, blown), (BASE, BASE)):
        _m = realism.match(_frame, reference=_ref, budget=_b, seed=3)
        if _m.score_after < _m.score_before - 1e-6:
            worse.append((_b, _m.score_before, _m.score_after))
check("no budget or pairing makes it return a grade worse than doing nothing",
      not worse, str(worse))

# Relative, not absolute: score is exp(-mean distance), so a badly blown
# frame sits near zero and a real fix doubles a very small number rather
# than moving it by a tenth.
_fx = realism.match(blown, budget=240, seed=1)
check("it still finds a real grade when one is worth finding",
      _fx.score_after > _fx.score_before * 1.5,
      f"{_fx.score_before:.5f} -> {_fx.score_after:.5f}")
check("identity is compared, not used as the start: starting there would "
      "freeze the search",
      realism.match(blown, budget=240, seed=1).params != realism.IDENTITY)

print("\nthe filmstrip: one vision call for a whole shot")
frames = [np.clip(BASE + i * 0.02, 0, 1) for i in range(6)]
sheet = realism.filmstrip(frames, cols=3, scale=0.5)
check("every frame is on the sheet", sheet.width > W and sheet.height > H)
check("the layout respects the column count",
      sheet.width < W * 3 + 40 and sheet.height > H)
check("it works without annotation too",
      realism.filmstrip(frames, cols=3, scale=0.5, annotate=False).height
      < sheet.height)
check("a single frame makes a sheet of one",
      realism.filmstrip([BASE], cols=4, scale=0.5) is not None)
check("the sheet is deterministic",
      np.array_equal(np.asarray(realism.filmstrip(frames, cols=3, scale=0.5)),
                     np.asarray(realism.filmstrip(frames, cols=3, scale=0.5))))

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
