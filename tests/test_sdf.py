# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for signed distance fields.

SDFs are unusually testable because almost every answer has a closed form: the
distance from a point to a sphere is arithmetic, not opinion. Most of this file
checks against that.

Two invariants get their own sections because breaking either produces a
picture that is wrong in a way no amount of staring explains:

  * **Far from everything, a field must return a large positive number.** A
    `smooth_subtract` with its blend factor driven by (a - b) instead of
    (a + b) returns a large *negative* value out in open space, which reads as
    "deep inside a surface", so every ray terminates on its first step. That
    bug rendered a whole frame as black swirls and is the reason this invariant
    is tested on every operator.

  * **The field must be Lipschitz-1**: moving one unit may not change the
    distance by more than one unit. Sphere tracing steps by the reported
    distance, so a field that over-reports lets rays pass through surfaces.
    The operators that knowingly break this are tested for *documented*
    breakage rather than correctness.

Run: python3 tests/test_sdf.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import sdf
from skarla.three import Camera, Light, Material

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

def near(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol

P = lambda *pts: np.array(pts, dtype=np.float64)
RNG = np.random.default_rng(7)
CLOUD = RNG.uniform(-4.0, 4.0, (3000, 3))


print("primitives against closed forms")
s = sdf.sphere(2.0)
check("sphere: centre is minus the radius", near(s(P([0, 0, 0]))[0], -2.0))
check("sphere: on the surface is zero", near(s(P([2, 0, 0]))[0], 0.0))
check("sphere: outside is the gap", near(s(P([5, 0, 0]))[0], 3.0))
check("sphere: 3-4-5 triangle", near(s(P([3, 4, 0]))[0], 3.0))
check("sphere works in 2D as a circle",
      near(sdf.sphere(1.0)(np.array([[3.0, 4.0]]))[0], 4.0))
check("sphere works in 4D too",
      near(sdf.sphere(1.0)(np.array([[1.0, 1.0, 1.0, 1.0]]))[0], 1.0))

b = sdf.box((2.0, 2.0, 2.0))
check("box: size is the full extent, not the half", near(b(P([1, 0, 0]))[0], 0.0))
check("box: centre is minus the half-extent", near(b(P([0, 0, 0]))[0], -1.0))
check("box: outside a face", near(b(P([3, 0, 0]))[0], 2.0))
check("box: outside a corner is the diagonal",
      near(b(P([2, 2, 2]))[0], math.sqrt(3), 1e-12))
check("box: outside an edge",
      near(b(P([2, 2, 0]))[0], math.sqrt(2), 1e-12))

rb = sdf.rounded_box((2.0, 2.0, 2.0), 0.5)
check("rounded_box: a face sits where the plain box's does",
      near(rb(P([1, 0, 0]))[0], 0.0, 1e-12))
check("rounded_box: the corner is pushed in by the radius",
      rb(P([1, 1, 1]))[0] > 0)

c = sdf.capsule((0, 0, 0), (0, 2, 0), 0.5)
check("capsule: on the axis is minus the radius", near(c(P([0, 1, 0]))[0], -0.5))
check("capsule: beside the shaft", near(c(P([2, 1, 0]))[0], 1.5))
check("capsule: past the end cap is spherical",
      near(c(P([0, 4, 0]))[0], 1.5))
check("capsule: a degenerate one is a sphere",
      near(sdf.capsule((0, 0, 0), (0, 0, 0), 1.0)(P([3, 0, 0]))[0], 2.0))

cy = sdf.cylinder(2.0, 1.0)
check("cylinder: on the axis", near(cy(P([0, 0, 0]))[0], -1.0))
check("cylinder: beside it", near(cy(P([3, 0, 0]))[0], 2.0))
check("cylinder: above the cap", near(cy(P([0, 3, 0]))[0], 2.0))
t = sdf.torus(2.0, 0.5)
check("torus: on the ring centreline", near(t(P([2, 0, 0]))[0], -0.5))
check("torus: at the hole centre", near(t(P([0, 0, 0]))[0], 1.5))
pl = sdf.plane((0, 1, 0), 0.0)
check("plane: above the ground is the height", near(pl(P([9, 3, -4]))[0], 3.0))
check("plane: below is negative", near(pl(P([0, -2, 0]))[0], -2.0))
check("plane normalises a non-unit normal",
      near(sdf.plane((0, 5, 0), 0.0)(P([0, 3, 0]))[0], 3.0))
check("hexagon returns finite values", np.isfinite(sdf.hexagon(1, 1)(CLOUD)).all())


print("\nthe invariant that caught the real bug: far away must be far away")
far = P([0, 0, 40.0])
a_, b_ = sdf.sphere(1.0), sdf.translate(sdf.sphere(0.8), (0.3, 0, 0))
ops = {
    "union": sdf.union(a_, b_),
    "intersect": sdf.intersect(a_, b_),
    "subtract": sdf.subtract(a_, b_),
    "smooth_union": sdf.smooth_union(a_, b_, 0.1),
    "smooth_subtract": sdf.smooth_subtract(a_, b_, 0.1),
    "smooth_intersect": sdf.smooth_intersect(a_, b_, 0.1),
    "shell": sdf.shell(a_, 0.05),
    "round_off": sdf.round_off(a_, 0.05),
    "elongate": sdf.elongate(a_, (0.2, 0, 0)),
    "mirror": sdf.mirror(a_, 0),
    "scale": sdf.scale(a_, 1.5),
    "translate": sdf.translate(a_, (0.1, 0, 0)),
}
for name, f in ops.items():
    v = float(f(far)[0])
    check(f"{name} reports a large positive distance 40 units out",
          v > 30.0, f"got {v:.3f}")

print("\nsmooth operators must agree with the hard ones as k -> 0")
for name, soft, hard in (("union", sdf.smooth_union, sdf.union),
                         ("intersect", sdf.smooth_intersect, sdf.intersect)):
    d = np.abs(soft(a_, b_, 1e-12)(CLOUD) - hard(a_, b_)(CLOUD)).max()
    check(f"smooth_{name} -> {name}", d < 1e-9, f"max diff {d}")
d = np.abs(sdf.smooth_subtract(a_, b_, 1e-12)(CLOUD) - sdf.subtract(a_, b_)(CLOUD)).max()
check("smooth_subtract -> subtract", d < 1e-9, f"max diff {d}")
seam = P([0.15, 0.95, 0.0])          # between the two spheres, near both skins
check("a positive k pulls the seam in, rounding the crease",
      sdf.smooth_union(a_, b_, 0.3)(seam)[0] < sdf.union(a_, b_)(seam)[0] - 1e-6)
# Smoothing acts wherever the two distances are within k of each other, which
# at a distant point they are -- both spheres are nearly equidistant from it.
# The invariant that matters is not "no effect far away" but that the effect is
# bounded by k/4 and always *reduces* the distance, so the field never
# over-reports and stays safe to march.
k_ = 0.3
delta = sdf.union(a_, b_)(CLOUD) - sdf.smooth_union(a_, b_, k_)(CLOUD)
check("smoothing only ever shortens the reported distance", float(delta.min()) >= -1e-12)
check("and by no more than k/4, so the field stays safe to march",
      float(delta.max()) <= k_ / 4 + 1e-9, f"max {float(delta.max()):.5f}")

print("\nLipschitz: distance may not change faster than you move")
def lipschitz(f, n=2000, h=0.05):
    p = RNG.uniform(-3, 3, (n, 3))
    q = p + RNG.normal(0, 1, (n, 3)) * h
    step = np.linalg.norm(q - p, axis=-1)
    return float(np.max(np.abs(f(q) - f(p)) / np.maximum(step, 1e-12)))
for name in ("union", "intersect", "subtract", "smooth_union",
             "smooth_subtract", "smooth_intersect", "mirror", "elongate",
             "round_off", "scale"):
    r = lipschitz(ops[name])
    check(f"{name} stays within 1", r <= 1.0001, f"ratio {r:.4f}")
check("shell is Lipschitz-1 too (abs preserves it)", lipschitz(ops["shell"]) <= 1.0001)
bad = sdf.displace(a_, lambda p: np.sin(p[..., 0] * 12.0), 0.3)
check("displace is DOCUMENTED to break it, and does", lipschitz(bad) > 1.0001,
      "if this passes, the warning in the docstring is now wrong")

print("\ntransforms move the shape, not the space it is measured in")
check("translate shifts the surface exactly",
      near(sdf.translate(sdf.sphere(1.0), (5, 0, 0))(P([5, 0, 0]))[0], -1.0))
check("rotating a sphere changes nothing",
      near(sdf.rotate(sdf.sphere(1.0), (0, 1, 0), 37.0)(P([3, 0, 0]))[0], 2.0, 1e-9))
check("rotating a box by 90 degrees maps x onto z",
      near(sdf.rotate(sdf.box((4, 1, 1)), (0, 1, 0), 90.0)(P([0, 0, 1.9]))[0],
           sdf.box((4, 1, 1))(P([1.9, 0, 0]))[0], 1e-9))
check("uniform scale scales the distance",
      near(sdf.scale(sdf.sphere(1.0), 3.0)(P([6, 0, 0]))[0], 3.0, 1e-9))
try:
    sdf.scale(sdf.sphere(1.0), 0.0); ok = False
except ValueError:
    ok = True
check("a zero or negative scale is refused", ok)
check("mirror gives the same answer either side of the plane",
      near(sdf.mirror(sdf.translate(sdf.sphere(1.0), (2, 0, 0)), 0)(P([-2, 0, 0]))[0],
           -1.0))
q = P([-2.0, 1.0, 0.0])
before = q.copy(); sdf.mirror(sdf.sphere(1.0), 0)(q)
check("mirror does not scribble on the caller's array", np.array_equal(before, q))
check("repeat makes copies on a lattice",
      near(sdf.repeat(sdf.sphere(0.3), (2, 2, 2))(P([4, 0, 0]))[0], -0.3, 1e-9))
check("repeat with a limit stops making them",
      sdf.repeat(sdf.sphere(0.3), (2, 2, 2), limit=(1, 1, 1))(P([20, 0, 0]))[0] > 10)
check("shell hollows a solid",
      sdf.shell(sdf.sphere(1.0), 0.1)(P([0, 0, 0]))[0] > 0)
check("round_off inflates by the radius",
      near(sdf.round_off(sdf.sphere(1.0), 0.25)(P([3, 0, 0]))[0], 1.75))

print("\nbound: faster, and provably safe")
expensive = sdf.union(*[sdf.translate(sdf.sphere(0.2), (x * 0.3, 0, 0))
                        for x in range(-3, 4)])
bf = sdf.bound(expensive, (0, 0, 0), 1.2, 0.1)
over = bf(CLOUD) - expensive(CLOUD)
check("bound never over-reports the distance", float(over.max()) <= 1e-9,
      f"max over-report {float(over.max()):.3e}")
inside = np.linalg.norm(CLOUD, axis=-1) <= 1.2 + 0.1   # radius + margin
check("and is exact everywhere it hands over to the real field",
      float(np.abs(over[inside]).max()) <= 1e-12)
nb = sdf.near_surface(sdf.sphere(1.0), lambda p: np.ones(p.shape[:-1]), 0.05)
check("near_surface changes the field close to the skin",
      not near(nb(P([1.0, 0, 0]))[0], 0.0))
check("and leaves it alone far away",
      near(nb(P([9.0, 0, 0]))[0], 8.0))

print("\nnormals come from the gradient, with no mesh in sight")
n = sdf.normal(sdf.sphere(1.0), P([1, 0, 0], [0, 2, 0], [0, 0, -3]))
check("a sphere's normal points straight out", np.allclose(n[0], [1, 0, 0], atol=1e-4))
check("...in every direction", np.allclose(n[1], [0, 1, 0], atol=1e-4)
      and np.allclose(n[2], [0, 0, -1], atol=1e-4))
check("normals are unit length",
      np.allclose(np.linalg.norm(sdf.normal(sdf.box((2, 2, 2)), CLOUD[:200]), axis=-1),
                  1.0, atol=1e-6))
nb_ = sdf.normal(sdf.plane((0, 1, 0), 0.0), P([3, 0, 4]))
check("a plane's normal is its normal", np.allclose(nb_[0], [0, 1, 0], atol=1e-5))

print("\nsphere tracing")
ro = np.array([0.0, 0.0, -5.0])
rd = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
h = sdf.raymarch(sdf.sphere(1.0), ro, rd)
check("a ray aimed at the sphere hits it", bool(h.hit[0]))
check("at the exact front surface", near(h.t[0], 4.0, 2e-3), f"got {h.t[0]}")
check("a ray that misses does not hit", not bool(h.hit[1]))
check("a ray aimed away does not hit", not bool(h.hit[2]))
check("Hit prints readably", "rays hit" in str(h))
check("steps are counted", h.steps[0] > 0)
far_h = sdf.raymarch(sdf.translate(sdf.sphere(1.0), (0, 0, 500)), ro,
                     np.array([[0.0, 0.0, 1.0]]), max_dist=50.0)
check("max_dist gives up rather than marching forever", not bool(far_h.hit[0]))
check("empty space is crossed in few steps, not many",
      int(sdf.raymarch(sdf.sphere(1.0), np.array([0.0, 0.0, -40.0]),
                       np.array([[0.0, 0.0, 1.0]])).steps[0]) < 40)

print("\ncollision: the same algorithm as the renderer")
wall = sdf.translate(sdf.box((0.2, 10, 10)), (5, 0, 0))
check("clearance is just the field", near(sdf.clearance(wall, P([0, 0, 0]))[0], 4.9))
check("occupancy sees a ball touching", bool(sdf.occupancy(wall, P([4.95, 0, 0]), 0.1)[0]))
check("and not one that is clear", not bool(sdf.occupancy(wall, P([0, 0, 0]), 0.1)[0]))
ct = sdf.contact(wall, (0, 0, 0), (10, 0, 0), radius=0.5)
check("contact finds the wall", ct is not None)
check("at the exact face: 5 - 0.1 - 0.5 = 4.4 of a 10 unit move",
      near(ct, 0.44, 2e-3), f"got {ct}")
check("a move that stops short reports nothing",
      sdf.contact(wall, (0, 0, 0), (3, 0, 0), radius=0.1) is None)
touching = sdf.contact(wall, (4.85, 0, 0), (4.9, 0, 0), radius=0.1)
check("a body already touching reports zero, not None",
      touching is not None and near(touching, 0.0, 1e-3), f"got {touching}")
# the tunnelling case, now against an SDF instead of a polygon
thin = sdf.translate(sdf.box((0.05, 10, 10)), (500, 0, 0))
for speed in (1_000, 1_000_000):
    tt = sdf.contact(thin, (0, 0, 0), (float(speed), 0, 0), radius=1.0)
    check(f"a ball crossing a 0.05-unit wall at {speed:,}/frame cannot tunnel",
          tt is not None and abs(tt * speed - 498.975) < 1.0,
          f"got {None if tt is None else tt * speed}")

print("\nrendering")
scene = sdf.union(sdf.translate(sdf.sphere(0.6), (0, 0.6, 0)), sdf.plane((0, 1, 0), 0))
img = sdf.render(scene, width=64, height=48)
check("render returns an image of the asked-for size", img.size == (64, 48))
check("something was actually hit", img.info["hit_fraction"] > 0.1)
check("and not everything, so the background survives",
      img.info["hit_fraction"] < 0.99)
arr = np.asarray(img, np.float64)
check("the image is not flat", float(np.ptp(arr)) > 40)
check("supersampling returns the same size, not a bigger one",
      sdf.render(scene, width=48, height=32, ss=2).size == (48, 32))
check("rendering is deterministic",
      np.array_equal(np.asarray(sdf.render(scene, width=48, height=32)),
                     np.asarray(sdf.render(scene, width=48, height=32))))
dark = sdf.render(scene, width=48, height=32,
                  lights=[Light(direction=(-0.4, -1, -0.5), intensity=0.05)])
bright = sdf.render(scene, width=48, height=32,
                    lights=[Light(direction=(-0.4, -1, -0.5), intensity=1.6)])
check("more light makes a brighter picture",
      np.asarray(bright, np.float64).mean() > np.asarray(dark, np.float64).mean())
check("a toon material quantises the shading",
      len(np.unique(np.asarray(sdf.render(
          scene, width=48, height=32, shadows=False, ao=False,
          material=Material(color="#ffffff", toon=3, specular=0.0)),
          np.float64).round(2))) <
      len(np.unique(np.asarray(sdf.render(
          scene, width=48, height=32, shadows=False, ao=False,
          material=Material(color="#ffffff", specular=0.0)), np.float64).round(2))))
key = [Light(direction=(-0.5, -0.8, -0.3), intensity=1.2, shadows=True)]
check("shadows change the picture",
      not np.array_equal(
          np.asarray(sdf.render(scene, width=48, height=32, lights=key,
                                shadows=True, ao=False)),
          np.asarray(sdf.render(scene, width=48, height=32, lights=key,
                                shadows=False, ao=False))))
check("a light that does not opt in casts none, even with shadows on",
      np.array_equal(
          np.asarray(sdf.render(scene, width=48, height=32, ao=False, shadows=True,
                                lights=[Light(direction=(-0.5, -0.8, -0.3))])),
          np.asarray(sdf.render(scene, width=48, height=32, ao=False, shadows=False,
                                lights=[Light(direction=(-0.5, -0.8, -0.3))]))))

print("\nrefusals")
for desc, fn in (("an empty union", lambda: sdf.union()),
                 ("an empty intersect", lambda: sdf.intersect())):
    try:
        fn(); ok = False
    except ValueError:
        ok = True
    check(f"{desc} is refused", ok)

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
