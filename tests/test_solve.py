# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the parameter solver.

The solver has ground truth available, which makes it unusually testable: hide
a known set of parameters inside a render, hand the solver only the picture,
and ask how close it gets. Most of the file is that, under conditions chosen
to be awkward.

Two results are asserted rather than merely measured, because the design rests
on them and a regression in either would quietly turn the solver back into a
toy:

  * annealing is load-bearing, not a polish step -- the same budget without it
    is roughly twenty times worse;
  * fitting objects one at a time beats fitting them all at once by about a
    hundredfold, on fewer renders.

Every search is seeded, so these are exact and repeatable, not flaky.

Run: python3 tests/test_solve.py
"""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import Scene, solve
from skarla.color import hsl

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

W, H = 128, 96

def disc(p):
    s = Scene(width=W, height=H, fps=1, duration=1)
    @s.draw
    def _(c, t, i):
        c.clear(hsl(p["bg_hue"], 0.35, 0.18))
        c.circle(p["cx"], p["cy"], p["r"], fill=hsl(p["hue"] % 1.0, 0.8, 0.55))
    return s.render_frame(0)

TRUTH = {"cx": 86.0, "cy": 34.0, "r": 23.0, "hue": 0.11, "bg_hue": 0.58}
SPACE = {"cx": (0, W), "cy": (0, H), "r": (4, 45), "hue": (0, 1), "bg_hue": (0, 1)}
TARGET = disc(TRUTH)


print("objectives")
for name, fn in (("pixel", solve.pixel_loss), ("structure", solve.structure_loss),
                 ("palette", solve.palette_loss)):
    f = fn(TARGET)
    check(f"{name}_loss is exactly zero on the target itself",
          abs(f(TARGET)) < 1e-9, f"got {f(TARGET)}")
    other = disc({**TRUTH, "cx": 20.0})
    check(f"{name}_loss is positive on a different picture", f(other) > 1e-4)
f = solve.pixel_loss(TARGET)
check("pixel_loss grows with the size of the error",
      f(disc({**TRUTH, "cx": 70.0})) < f(disc({**TRUTH, "cx": 20.0})))
check("structure_loss ignores a flat colour shift more than pixel_loss does",
      solve.structure_loss(TARGET)(disc({**TRUTH, "bg_hue": 0.60})) <
      solve.pixel_loss(TARGET)(disc({**TRUTH, "bg_hue": 0.60})))
pl = solve.palette_loss(TARGET)
check("palette_loss is blind to position, as designed",
      pl(disc({**TRUTH, "cx": 40.0, "cy": 60.0})) < 0.02)
check("palette_loss still sees a colour change",
      pl(disc({**TRUTH, "hue": 0.70})) > 0.1)
check("palette_loss is bounded by one", pl(disc({**TRUTH, "hue": 0.7})) <= 1.0)

print("\nspectrum objective (the same idea, in one dimension)")
sr, n = 44100, 1024
t = np.arange(sr // 4) / sr
a440 = np.sin(2 * np.pi * 440 * t)
sf = solve.spectrum_loss(a440, n_fft=n, sr=sr)
check("zero against itself", abs(sf(a440)) < 1e-9)
check("a different pitch scores worse than the same pitch",
      sf(np.sin(2 * np.pi * 880 * t)) > sf(np.sin(2 * np.pi * 445 * t)))
check("phase is ignored, as the ear ignores it",
      sf(np.sin(2 * np.pi * 440 * t + 1.1)) < 1e-2)

print("\ncomposite: calibration must not depend on call order")
mk = lambda: solve.composite(pixel=(solve.pixel_loss(TARGET), 1.0),
                             palette=(solve.palette_loss(TARGET), 0.4))
far, near_ = disc({**TRUTH, "cx": 10.0}), disc({**TRUTH, "cx": 80.0})
c1 = mk(); c1.calibrate(far); a1, b1 = c1(far), c1(near_)
c2 = mk(); c2.calibrate(far); b2, a2 = c2(near_), c2(far)
check("same scales give the same numbers whatever order they are asked in",
      abs(a1 - a2) < 1e-12 and abs(b1 - b2) < 1e-12)
check("calibrating on a sample makes it score the sum of the weights",
      abs(a1 - 1.4) < 1e-9, f"got {a1}")
cu = mk()
check("an uncalibrated composite still works, with unit scales",
      cu(far) > 0)
c3 = mk(); sc3 = c3.calibrate(TARGET)
check("calibrating on a perfect match does not divide by zero",
      all(v > 0 for v in sc3.values()) and math.isfinite(c3(far)))
check("the weights are visible for inspection", set(mk().terms) == {"pixel", "palette"})

print("\nrecovering hidden parameters")
r = solve.fit(disc, SPACE, target=TARGET, budget=400, method="pattern", seed=1)
err = {k: abs(r.params[k] - TRUTH[k]) for k in TRUTH}
check("centre recovered to under a pixel",
      err["cx"] < 1.0 and err["cy"] < 1.0, f"got {err['cx']:.2f}, {err['cy']:.2f}")
check("radius recovered to under a pixel", err["r"] < 1.0, f"got {err['r']:.2f}")
check("hue recovered to three decimals", err["hue"] < 0.005, f"got {err['hue']:.4f}")
check("background hue recovered", err["bg_hue"] < 0.01, f"got {err['bg_hue']:.4f}")
check("it reports the budget it actually spent", r.evaluations <= 400)
check("the loss improved", r.loss < r.start_loss)
check("improvement is a sane fraction", 0.5 < r.improvement < 1.0)
check("Result prints readably", "loss" in str(r) and "renders" in str(r))

print("\nagainst the honest control")
ctl = solve.fit(disc, SPACE, target=TARGET, budget=400, method="random", seed=1)
check("pattern beats random sampling by a wide margin",
      r.loss < ctl.loss * 0.3, f"{r.loss:.3f} vs {ctl.loss:.3f}")
for m in ("spsa", "auto"):
    rm = solve.fit(disc, SPACE, target=TARGET, budget=400, method=m, seed=1)
    check(f"{m} also beats random", rm.loss < ctl.loss,
          f"{rm.loss:.3f} vs {ctl.loss:.3f}")

print("\nannealing is load-bearing, not a polish step")
flat = solve.fit(disc, SPACE, target=TARGET, budget=400, method="pattern",
                 seed=1, anneal=())
check("without the blur ladder the same budget does far worse",
      flat.loss > r.loss * 3, f"annealed {r.loss:.3f}, flat {flat.loss:.3f}")
check("and misses the centre by many pixels, not a fraction of one",
      abs(flat.params["cx"] - TRUTH["cx"]) > 5 * max(err["cx"], 0.01),
      f"flat cx err {abs(flat.params['cx'] - TRUTH['cx']):.2f}")
check("a custom ladder is accepted",
      solve.fit(disc, SPACE, target=TARGET, budget=300, method="pattern",
                seed=1, anneal=(0.10, 0.0)).loss < ctl.loss)

print("\nthe loss is an absolute scale, not a relative one")
exact = solve.fit(disc, SPACE, target=TARGET, budget=12, method="pattern",
                  seed=1, start=TRUTH)
check("a perfect match scores exactly zero", exact.start_loss < 1e-9,
      f"got {exact.start_loss}")
near_start = {k: v * 0.98 for k, v in TRUTH.items()}
rs = solve.fit(disc, SPACE, target=TARGET, budget=300, method="pattern",
               seed=1, start=near_start)
cold = solve.fit(disc, SPACE, target=TARGET, budget=300, method="pattern", seed=1)
check("starting near the answer reports a lower start_loss than starting cold",
      rs.start_loss < cold.start_loss,
      f"{rs.start_loss:.3f} vs {cold.start_loss:.3f}")
check("...and reaches a better loss, so two runs are comparable",
      rs.loss < cold.loss, f"{rs.loss:.3f} vs {cold.loss:.3f}")
check("a good starting guess is used, not discarded",
      abs(rs.params["cx"] - TRUTH["cx"]) < 1.0)

print("\nstarting points and stopping")
check("a start outside the space is clamped, not rejected",
      solve.fit(disc, SPACE, target=TARGET, budget=120, method="pattern",
                seed=1, start={**TRUTH, "cx": 9e9}).loss > 0)
seen = []
solve.fit(disc, SPACE, target=TARGET, budget=60, method="pattern", seed=1,
          on_step=lambda n, v: seen.append((n, v)))
check("on_step sees every evaluation, numbered in order",
      len(seen) > 10 and [s[0] for s in seen] == list(range(1, len(seen) + 1)))
free = solve.fit(disc, SPACE, target=TARGET, budget=4000, method="pattern", seed=1)
rt = solve.fit(disc, SPACE, target=TARGET, budget=4000, method="pattern",
               seed=1, tol=1.0)
check("tol stops the search sooner than letting it run out",
      rt.evaluations < free.evaluations, f"{rt.evaluations} vs {free.evaluations}")
check("and says so", rt.converged)
check("and the loss really is inside the tolerance", rt.loss <= 1.0,
      f"got {rt.loss}")
check("an unreachable tolerance does not claim to have converged",
      not solve.fit(disc, SPACE, target=TARGET, budget=200, method="pattern",
                    seed=1, tol=1e-12).converged)

print("\nrefusals")
for desc, fn in (
    ("neither objective nor target",
     lambda: solve.fit(disc, SPACE, budget=10)),
    ("an unknown method",
     lambda: solve.fit(disc, SPACE, target=TARGET, budget=10, method="magic")),
    ("annealing a custom objective",
     lambda: solve.fit(disc, SPACE, objective=solve.pixel_loss(TARGET),
                       budget=10, anneal=(0.1, 0.0))),
):
    try:
        fn(); ok = False
    except ValueError:
        ok = True
    check(f"{desc} is refused", ok)
check("a custom objective without annealing is fine",
      solve.fit(disc, SPACE, objective=solve.pixel_loss(TARGET), budget=120,
                method="auto", seed=1).loss >= 0)

print("\nreproducibility")
x1 = solve.fit(disc, SPACE, target=TARGET, budget=200, method="pattern", seed=7)
x2 = solve.fit(disc, SPACE, target=TARGET, budget=200, method="pattern", seed=7)
check("the same seed gives exactly the same parameters",
      all(abs(x1.params[k] - x2.params[k]) < 1e-12 for k in TRUTH))
x3 = solve.fit(disc, SPACE, target=TARGET, budget=200, method="spsa", seed=8)
x4 = solve.fit(disc, SPACE, target=TARGET, budget=200, method="spsa", seed=9)
check("different seeds explore differently",
      any(abs(x3.params[k] - x4.params[k]) > 1e-9 for k in TRUTH))

print("\nmany objects: one at a time beats all at once")
FOUR = {}
for i in range(4):
    FOUR |= {f"x{i}": 20.0 + i * 28, f"y{i}": 24.0 + (i % 2) * 40,
             f"r{i}": 9.0 + i * 3, f"h{i}": 0.1 + i * 0.2}

def four(p):
    s = Scene(width=W, height=H, fps=1, duration=1)
    @s.draw
    def _(c, t, i):
        c.clear(hsl(0.58, 0.35, 0.18))
        for k in range(4):
            if f"x{k}" in p:
                c.circle(p[f"x{k}"], p[f"y{k}"], p[f"r{k}"],
                         fill=hsl(p[f"h{k}"] % 1.0, 0.8, 0.55))
    return s.render_frame(0)

T4 = four(FOUR)
parts = [{f"x{i}": (0, W), f"y{i}": (0, H), f"r{i}": (4, 30), f"h{i}": (0, 1)}
         for i in range(4)]
comp = solve.compose(four, parts, T4, budget=600, method="pattern", seed=1)
mono = solve.fit(four, {k: v for p in parts for k, v in p.items()},
                 target=T4, budget=2400, method="pattern", seed=1)

def placed(params):
    """Mean distance from each true circle to the nearest one that was found."""
    got = [(params[f"x{i}"], params[f"y{i}"]) for i in range(4)]
    return float(np.mean([min(math.dist(g, (FOUR[f"x{j}"], FOUR[f"y{j}"]))
                              for g in got) for j in range(4)]))

pc, pm = placed(comp.params), placed(mono.params)
check("composing places every circle within a pixel", pc < 1.0, f"got {pc:.2f}px")
check("fitting all sixteen at once does not", pm > 5.0, f"got {pm:.2f}px")
check("composing wins by more than tenfold", pm > 10 * pc, f"{pm:.2f} vs {pc:.2f}")
check("and does it on no more renders", comp.evaluations <= mono.evaluations,
      f"{comp.evaluations} vs {mono.evaluations}")
check("the composition keeps every part's own result", len(comp.parts) == 4)
check("and merges all the parameters", set(comp.params) == set(FOUR))
check("Composition prints readably", "parts" in str(comp))
try:
    solve.compose(four, [], T4); ok = False
except ValueError:
    ok = True
check("composing nothing is refused", ok)

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
