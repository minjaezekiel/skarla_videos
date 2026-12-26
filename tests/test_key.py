# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for keying and compositing.

Keying is normally judged by dragging a slider and squinting, which is the
one loop an agent cannot run. So every test here is against a **synthetic
plate with known ground-truth alpha**: the subject is composited over the
backing by a formula, so the exact coverage of every pixel is known, and the
keyer's answer can be scored rather than admired.

That is also the only way to catch the failure that matters. A key is easy to
get right in the core and in the backing and hard to get right on the soft
edge -- and the soft edge is the whole shot. A keyer scoring 0.0003 in the
core and 0.37 on the edge looks perfect in a thumbnail and falls apart at
100%.

Run: python3 tests/test_key.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import key

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

H, W = 200, 280
YY, XX = np.mgrid[0:H, 0:W].astype(float)
R = np.hypot(XX - 140, YY - 100)
TRUTH = np.clip((70.0 - R) / 2.5, 0.0, 1.0)      # a genuinely soft edge
CORE = TRUTH > 0.99
EDGE = (TRUTH > 0.01) & (TRUTH < 0.99)
# Unmixing divides by coverage, so at alpha 0.02 it amplifies noise fifty
# times. The band that can actually be judged is the one that carries the
# visible edge.
USABLE = (TRUTH > 0.20) & (TRUTH < 0.90)
BACK = TRUTH < 0.01

W_LUM = np.array([0.2126, 0.7152, 0.0722])


def lin(x):
    a = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lum(x, mask):
    return float((lin(x) @ W_LUM)[mask].mean())


def subject(neutral=True):
    s = np.zeros((H, W, 3))
    s[..., 0], s[..., 1], s[..., 2] = (0.52, 0.50, 0.47) if neutral \
        else (0.72, 0.42, 0.30)
    return s + 0.04 * np.sin(XX / 7.0)[..., None]


def plate(backing="green", spill=0.14, uneven=0.025, neutral=True):
    b = np.zeros((H, W, 3)) + np.asarray(key.BACKINGS[backing])
    b = b + uneven * np.sin(YY / 23.0)[..., None]
    p = np.clip(subject(neutral) * TRUTH[..., None]
                + b * (1 - TRUTH[..., None]), 0.0, 1.0)
    if spill:
        k = int(np.argmax(key.BACKINGS[backing]))
        p[..., k] = np.clip(p[..., k]
                            + np.clip((R - 40) / 25, 0, 1) * TRUTH * spill,
                            0.0, 1.0)
    return p


P = plate()

print("reading the backing off the plate, instead of being told")
s = key.suggest(P)
check("the backing is identified", s["backing"] == "green", s["backing"])
check("its colour is close to what was used",
      abs(s["colour"][1] - key.BACKINGS["green"][1]) < 0.08, str(s["colour"]))
check("purity is reported", s["purity"] > 0.2, str(s["purity"]))
check("an even backing reads as even", s["evenness"] > 0.85, str(s["evenness"]))
check("a tolerance is proposed", 0.0 < s["tolerance"] < 0.5)
check("hex is well formed", len(s["hex"]) == 7 and s["hex"][0] == "#")
rough = plate(uneven=0.16)
check("an uneven backing reads as less even",
      key.suggest(rough)["evenness"] < s["evenness"])
check("and earns a wider tolerance",
      key.suggest(rough)["tolerance"] > s["tolerance"])
blue = plate("blue")
check("a blue screen is identified too",
      key.suggest(blue)["backing"] == "blue")
grey = np.full((H, W, 3), 0.5)
check("a grey frame is not mistaken for a backing",
      key.suggest(grey)["backing"] == "unclear")

print("\nthe key, scored against known coverage")
A = key.chroma(P)
err = np.abs(A - TRUTH)
check("alpha stays in range", A.min() >= 0.0 and A.max() <= 1.0)
check("the backing is fully removed", err[BACK].mean() < 1e-4,
      f"{err[BACK].mean():.6f}")
check("the subject core is fully opaque", err[CORE].mean() < 1e-4,
      f"{err[CORE].mean():.6f}")
check("the soft edge is recovered, not just the core",
      err[EDGE].mean() < 0.20, f"{err[EDGE].mean():.5f}")
check("overall error is small", err.mean() < 0.01, f"{err.mean():.5f}")
check("a linear unmix beats a narrow hand-set ramp on the edge",
      err[EDGE].mean() < np.abs(key.chroma(P, softness=0.08)
                                - TRUTH)[EDGE].mean())
check("the key works on blue too",
      np.abs(key.chroma(blue) - TRUTH).mean() < 0.02,
      f"{np.abs(key.chroma(blue) - TRUTH).mean():.5f}")
check("spill does not eat the subject (core threshold)",
      np.abs(key.chroma(P, core=0.45) - TRUTH)[CORE].mean()
      < np.abs(key.chroma(P, core=0.0) - TRUTH)[CORE].mean())
try:
    key.chroma(P, colour=(0.5, 0.5, 0.5))
    check("an unkeyable colour is refused", False, "no error")
except ValueError as e:
    check("an unkeyable colour is refused", "keyed" in str(e))
check("a redder subject still keys",
      np.abs(key.chroma(plate(neutral=False)) - TRUTH).mean() < 0.02)

print("\nluma and difference keys")
smoke = np.clip(np.stack([TRUTH] * 3, -1) * 0.9, 0, 1)
lk = key.luma(smoke, 0.05, 0.6)
check("a luma key follows brightness", lk[CORE].mean() > 0.9)
check("and is dark where the frame is dark", lk[BACK].mean() < 0.05)
check("invert flips it",
      key.luma(smoke, 0.05, 0.6, invert=True)[CORE].mean() < 0.1)
# Dark, so the subject is actually distinguishable from it. A difference
# matte cannot see a subject the same colour as its plate, and a fixture
# that ignores that tests nothing.
brick = np.clip(0.10 + 0.06 * np.sin(XX / 5)[..., None] * np.ones(3), 0, 1)
shot = np.clip(subject() * TRUTH[..., None] + brick * (1 - TRUTH[..., None]),
               0, 1)
d = key.difference(shot, brick)
check("a difference matte needs no backing at all",
      np.abs(d - TRUTH).mean() < 0.02, f"{np.abs(d - TRUTH).mean():.5f}")
check("and is exact where the plate is untouched",
      np.abs(d - TRUTH)[BACK].mean() < 1e-6)
try:
    key.difference(shot, brick[:10])
    check("a mismatched clean plate is refused", False, "no error")
except ValueError as e:
    check("a mismatched clean plate is refused", "does not match" in str(e))

print("\ncompositing happens in light, not in sRGB")
fg = np.ones((4, 4, 3))
bg = np.zeros((4, 4, 3))
half = np.full((4, 4), 0.5)
linear = float(key.over(fg, half, bg, linear=True)[0, 0, 0])
naive = float(key.over(fg, half, bg, linear=False)[0, 0, 0])
want = 1.055 * 0.5 ** (1 / 2.4) - 0.055
check("a half-covered pixel encodes 0.5 of LIGHT", abs(linear - want) < 1e-6,
      f"{linear:.6f} vs {want:.6f}")
check("blending sRGB directly gives the darker, wrong answer",
      abs(naive - 0.5) < 1e-9 and naive < linear)
check("alpha 1 returns the foreground exactly",
      np.allclose(key.over(fg, np.ones((4, 4)), bg), fg))
check("alpha 0 returns the background exactly",
      np.allclose(key.over(fg, np.zeros((4, 4)), bg), bg))
big = np.zeros((40, 50, 3))
placed = key.over(fg, np.ones((4, 4)), big, at=(10, 12))
hit = np.argwhere(placed[..., 0] > 0.5)
check("a foreground can be placed at an offset",
      hit[:, 0].min() == 10 and hit[:, 0].max() == 13
      and hit[:, 1].min() == 12 and hit[:, 1].max() == 15,
      f"rows {hit[:, 0].min()}..{hit[:, 0].max()}")
check("and placing it off-frame is a no-op, not a crash",
      np.allclose(key.over(fg, np.ones((4, 4)), big, at=(999, 999)), big))
check("placement is clipped at the border, not wrapped",
      float(key.over(fg, np.ones((4, 4)), big, at=(38, 48))[0, 0, 0]) < 1e-9)
pm = key.premultiply(fg, half)
check("premultiply scales by alpha", abs(float(pm[0, 0, 0]) - 0.5) < 1e-9)
check("and unpremultiply inverts it",
      np.allclose(key.unpremultiply(pm, half), fg))
check("unpremultiply is safe where alpha is zero",
      np.isfinite(key.unpremultiply(pm, np.zeros((4, 4)))).all())

print("\ndespill")
r0 = key.despill_report(P, TRUTH)
clean = key.despill(P, TRUTH)
r1 = key.despill_report(clean, TRUTH)
check("spill is measured before it is removed", r0["edge_spill"] > 0.1,
      str(r0["edge_spill"]))
check("the spilled channel is named", r0["channel"] == "green")
check("despill removes most of the edge spill",
      r1["edge_spill"] < r0["edge_spill"] * 0.25,
      f"{r0['edge_spill']:.5f} -> {r1['edge_spill']:.5f}")
check("and all of the core spill", r1["core_spill"] < 1e-6,
      str(r1["core_spill"]))
check("preserve holds subject luminance exactly",
      abs(lum(clean, CORE) - lum(P, CORE)) < 1e-6,
      f"{lum(P, CORE):.6f} -> {lum(clean, CORE):.6f}")
check("without preserve the subject goes darker",
      lum(key.despill(P, TRUTH, preserve=False), CORE) < lum(P, CORE))
check("amount=0 changes nothing",
      np.allclose(key.despill(P, TRUTH, amount=0.0, preserve=False), P))
check("despill leaves the backing alone when given alpha",
      abs(float(key.despill(P, TRUTH)[BACK].mean() - P[BACK].mean())) < 1e-9)
check("keying first then despilling beats the reverse on the edge",
      np.abs(key.chroma(P) - TRUTH)[EDGE].mean()
      < np.abs(key.chroma(key.despill(P)) - TRUTH)[EDGE].mean())

print("\nmatte repair")
holed = TRUTH.copy()
holed[95:103, 135:143] = 0.0
check("a pinhole is detected", key.quality(P, holed)["holes"] >= 1)
check("and filled", key.quality(P, key.clean_matte(holed,
                                                   fill_holes=256))["holes"] == 0)
check("filling does not close the real backing",
      key.clean_matte(holed, fill_holes=256)[BACK].mean() < 1e-6)
speckled = TRUTH.copy()
speckled[10:14, 10:14] = 1.0
check("a speck in the backing is detected",
      key.quality(P, speckled)["specks"] >= 1)
check("and dropped",
      float(key.clean_matte(speckled, drop_specks=64)[10:14, 10:14].max()) == 0.0)
check("choking shrinks the matte",
      key.shrink(TRUTH, 2).sum() < TRUTH.sum())
check("feathering softens without inventing coverage",
      key.feather(TRUTH, 1.5).max() <= 1.0 + 1e-9)
check("feather radius 0 is a no-op",
      np.allclose(key.feather(TRUTH, 0.0), TRUTH))
band = key.edge_band(TRUTH)
check("the edge band finds the soft rim", band[EDGE].mean() > 0.8)
check("and not the core", band[CORE].mean() < 0.05)

print("\nquality names the worst fault, not an average")
good = key.quality(key.despill(P, A), A)
check("a reasonable key reports its numbers",
      set(good) >= {"subject_fraction", "edge_spill", "holes", "verdict"})
check("an all-opaque matte is called out",
      key.quality(P, np.ones((H, W)))["verdict"] == "nothing-removed")
check("an empty matte is called out",
      key.quality(P, np.zeros((H, W)))["verdict"] == "nothing-keyed")
check("spill left on the edge is called out",
      key.quality(P, TRUTH)["verdict"] == "edge-spill")
check("a frame-to-frame jump is called chatter",
      "chatter" in str(key.quality(key.despill(P, A), A,
                                   previous=np.roll(A, 8, axis=1))["faults"]))
check("a steady matte reports no chatter fault",
      "chatter" not in str(key.quality(key.despill(P, A), A,
                                       previous=A)["faults"]))
check("chatter is None when there is no previous frame",
      key.quality(P, A)["chatter"] is None)
check("ok is False whenever a fault is listed",
      all((q["ok"] is False) == bool(q["faults"])
          for q in (key.quality(P, TRUTH), key.quality(P, np.ones((H, W))),
                    key.quality(key.despill(P, A), A))))

print("\nthe whole pipeline, end to end")
bg_img = np.zeros((H, W, 3))
bg_img[..., 2] = 0.45
bg_img[..., 0] = 0.15
alpha = key.clean_matte(key.chroma(P), fill_holes=128, drop_specks=64)
# Order matters: key, unmix, composite. Despill is for bounce in the core
# when there is no reliable alpha -- after an unmix it over-corrects.
comp = key.over(key.unmix(P, alpha), alpha, bg_img)
check("the composite is a valid image",
      comp.shape == (H, W, 3) and 0.0 <= comp.min() and comp.max() <= 1.0)
check("the background survives where there was backing",
      abs(float(comp[BACK][:, 2].mean() - bg_img[BACK][:, 2].mean())) < 0.02)
check("the subject survives where there was subject",
      float(comp[CORE][:, 0].mean()) > 0.3)
truth_comp = key.over(subject(), TRUTH, bg_img)
raw_e = float(np.abs(P[USABLE] - subject()[USABLE]).mean())
un_e = float(np.abs(key.unmix(P, TRUTH)[USABLE] - subject()[USABLE]).mean())
de_e = float(np.abs(key.despill(P, TRUTH)[USABLE] - subject()[USABLE]).mean())
check("unmixing recovers the subject's colour on the soft edge",
      un_e < 0.08, f"{un_e:.5f}")
check("and recovers far more of it than despill does",
      un_e < de_e * 0.8, f"unmix {un_e:.5f} vs despill {de_e:.5f}")
check("both beat leaving the plate alone", un_e < raw_e and de_e < raw_e)
ideal = np.clip(subject() * TRUTH[..., None]
                + (np.zeros((H, W, 3)) + np.asarray(key.BACKINGS["green"]))
                * (1 - TRUTH[..., None]), 0, 1)
check("on a plate with no spill the unmix is near exact",
      float(np.abs(key.unmix(ideal, TRUTH)[USABLE]
                   - subject()[USABLE]).mean()) < 0.025,
      f"{float(np.abs(key.unmix(ideal, TRUTH)[USABLE] - subject()[USABLE]).mean()):.5f}")
check("chaining despill AFTER unmix makes the edge worse, not better",
      float(np.abs(key.despill(key.unmix(P, TRUTH), TRUTH)[USABLE]
                   - subject()[USABLE]).mean()) > un_e)
check("unmix amount=0 changes nothing",
      np.allclose(key.unmix(P, TRUTH, amount=0.0), P))
# The benchmark is the composite made with the TRUE alpha and the TRUE
# subject colour, not zero: edge_spill counts green the subject legitimately
# has, so a perfect composite does not score 0 either.
# The backing must be named: these are composites over a blue background,
# and left to guess, despill_report would measure blue -- the sky -- as spill.
GREEN = key.BACKINGS["green"]
fringe = key.despill_report(comp, alpha, GREEN)["edge_spill"]
perfect = key.despill_report(truth_comp, TRUTH, GREEN)["edge_spill"]
raw_comp = key.despill_report(key.over(P, alpha, bg_img),
                              alpha, GREEN)["edge_spill"]
check("the composite's edge is no worse than compositing the raw plate",
      fringe <= raw_comp + 1e-9, f"{fringe:.5f} vs raw {raw_comp:.5f}")
check("and is within a little of a perfect composite",
      abs(fringe - perfect) < 0.05,
      f"{fringe:.5f} vs perfect {perfect:.5f}")
check("despilling after the unmix would make this worse",
      key.despill_report(key.over(key.despill(key.unmix(P, alpha), alpha),
                                  alpha, bg_img), alpha)["edge_spill"]
      >= fringe - 1e-9)
check("and the result is close to compositing with the TRUE alpha",
      float(np.abs(comp - truth_comp).mean()) < 0.02,
      f"{float(np.abs(comp - truth_comp).mean()):.5f}")

# -- the matte's ends, and naming the backing ---------------------------------
# Both of these guard one bug. A backing that keyed to 0.000165 instead of 0
# survived unmix's old 1e-4 guard, and dividing by it multiplied the residual
# six thousand times; the wreckage turned the transparent region blue, and
# quality(), re-deriving the backing from that, reported a green screen as
# blue spill. The matte must reach a true zero, and the backing must be a
# thing you can state rather than something re-guessed from each image.
A = key.chroma(P)
check("the backing keys to exactly zero, not nearly zero",
      float(A[BACK].max()) == 0.0, f"max {float(A[BACK].max()):.3e}")
check("the core keys to exactly one", float(A[CORE].min()) == 1.0)
check("the soft edge is left alone between them",
      0.0 < float(A[(A > 0) & (A < 1)].mean()) < 1.0)
check("snap leaves the middle of the range untouched",
      float(key.snap(np.array([0.5]))[0]) == 0.5)
check("snap closes both ends",
      list(key.snap(np.array([1e-9, 1.0 - 1e-9]))) == [0.0, 1.0])
check("unmix cannot touch a fully transparent pixel",
      np.array_equal(key.unmix(P, np.zeros((H, W))), P))

over_blue = key.over(key.unmix(P, A), A, bg_img)
check("spill is still reported as green after compositing over blue",
      key.despill_report(over_blue, A, key.BACKINGS["green"])["channel"]
      == "green")
check("and quality told the backing agrees",
      key.quality(over_blue, A, key.BACKINGS["green"])["spill_channel"]
      == "green")
check("while leaving it to guess picks the background instead",
      key.despill_report(over_blue, A)["channel"] != "green")
check("a clean key over a background reports no visible fringe",
      key.quality(key.unmix(P, A), A, key.BACKINGS["green"])["edge_spill"]
      < 0.02,
      f"{key.quality(key.unmix(P, A), A, key.BACKINGS['green'])['edge_spill']:.5f}")
check("transparent pixels cannot be counted as spill",
      key.despill_report(P, np.zeros((H, W)),
                         key.BACKINGS["green"])["edge_spill"] == 0.0)

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
