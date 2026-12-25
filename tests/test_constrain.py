# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the constraint layer.

The module claims "cannot", not "usually does not", so the tests are built to
break that word. Most of the geometry has a closed form -- the distance from a
circle to a square corner, the exact instant a moving disc touches a wall --
and is checked against it rather than against a previous run of itself.

The tunnelling tests are the point of the file. A collision check that only
looks at frames passes every one of them while an object walks through a wall,
so each test here that could be satisfied by a per-frame check is paired with
the per-frame answer, to show the two disagree.

Run: python3 tests/test_constrain.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import constrain as K

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

def near(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


print("shapes")
sq = K.box(0, 0, 10, 4)
check("box area is width times height", near(sq.area, 40.0))
tri = K.polygon([(0, 0), (6, 0), (0, 8)])
check("triangle area by the shoelace formula", near(tri.area, 24.0))
check("circle area is pi r squared", near(K.circle(3, 3, 2).area, math.pi * 4))
check("bounds of a circle are its diameter box",
      K.circle(5, 5, 2).bounds == (3.0, 3.0, 7.0, 7.0))
check("bounds of a polygon are its extremes", sq.bounds == (0.0, 0.0, 10.0, 4.0))
check("moving a shape moves its bounds exactly",
      sq.moved(3, -2).bounds == (3.0, -2.0, 13.0, 2.0))
check("a circle's anchor is its centre", K.circle(7, 9, 1).anchor == (7.0, 9.0))
check("at() places the anchor where asked",
      near(K.circle(0, 0, 3).at(20, 30).center[0], 20.0))
check("at() on a polygon moves it rigidly",
      near(K.box(0, 0, 4, 4).at(10, 10).area, 16.0))
try:
    K.polygon([(0, 0), (1, 1)]); ok = False
except ValueError:
    ok = True
check("a two-point polygon is refused", ok)

print("\nexact distance and overlap")
check("two separated circles: gap is centre distance minus radii",
      near(K.gap(K.circle(0, 0, 5), K.circle(20, 0, 3)), 12.0))
check("touching circles have zero gap",
      near(K.gap(K.circle(0, 0, 5), K.circle(8, 0, 3)), 0.0))
check("overlapping circles report penetration depth",
      near(K.overlap(K.circle(0, 0, 5), K.circle(6, 0, 5)), 4.0))
check("separated shapes report zero penetration",
      near(K.overlap(K.circle(0, 0, 1), K.circle(50, 0, 1)), 0.0))
# the closest feature is a corner, so no edge normal is the separating axis
d = K.gap(K.circle(0, 0, 1), K.box(10, 10, 10, 10))
check("circle to square corner uses the vertex axis, not an edge normal",
      near(d, math.hypot(10, 10) - 1, 1e-6), f"got {d}")
check("a circle inside a box overlaps it",
      K.overlap(K.circle(5, 2, 1), K.box(0, 0, 10, 4)) > 0)
check("squares side by side with a gap are apart",
      near(K.gap(K.box(0, 0, 4, 4), K.box(9, 0, 4, 4)), 5.0))
check("gap is symmetric",
      near(K.gap(K.box(0, 0, 4, 4), K.circle(20, 2, 3)),
           K.gap(K.circle(20, 2, 3), K.box(0, 0, 4, 4))))

print("\nminimum translation")
a, b = K.circle(0, 0, 5), K.circle(6, 0, 5)
dx, dy = K.mtv(a, b)
check("mtv separates the pair", K.gap(a.moved(dx, dy), b) >= -1e-6)
check("mtv is the smallest such move: 4 along x", near(dx, -4.0, 1e-6))
check("mtv does not move along y when the overlap is along x", near(dy, 0.0, 1e-6))
check("mtv of a disjoint pair is zero",
      K.mtv(K.circle(0, 0, 1), K.circle(90, 0, 1)) == (0.0, 0.0))

print("\ncontinuous collision: the whole point")
wall = K.box(50, 0, 10, 100)
ball = K.circle(0, 50, 4)
h = K.swept_hit(ball, (0, 50), (100, 50), wall, "wall")
check("a swept disc stops at the face, not inside it", h is not None)
check("contact time is exact", near(h.t, 0.46, 1e-6), f"got {h.t}")
check("contact point is exact: face 50 minus radius 4",
      near(h.point[0], 46.0, 1e-4), f"got {h.point[0]}")
check("a move that falls short reports no hit",
      K.swept_hit(ball, (0, 50), (20, 50), wall, "wall") is None)
check("a move that misses in y reports no hit",
      K.swept_hit(K.circle(0, 200, 4), (0, 200), (100, 200), wall, "wall") is None)
check("a body already touching reports a hit at t=0",
      (lambda r: r is not None and near(r.t, 0.0, 1e-3))(
          K.swept_hit(K.circle(46, 50, 4), (46, 50), (48, 50), wall, "wall")))
check("a zero-length move on a clear body is clear",
      K.swept_hit(ball, (0, 50), (0, 50), wall, "wall") is None)

print("\n...and it cannot be outrun")
thin = K.box(500, 0, 1, 100)
dot = K.circle(0, 50, 2)
for speed in (1_000, 100_000, 10_000_000):
    hh = K.swept_hit(dot, (0, 50), (float(speed), 50.0), thin, "thin")
    check(f"a 2px disc crossing a 1px wall at {speed:,}px/frame is stopped",
          hh is not None and abs(hh.t * speed - 498.0) < 1.0,
          f"got {None if hh is None else hh.t * speed}")

print("\na world of rules")
w = K.World(region=(0, 0, 128, 96))
w.add("trunk", K.box(60, 0, 12, 96), static=True)
w.add("ball", K.circle(20, 48, 6), max_speed=50)
check("a legal state has no violations", w.ok({"ball": (20, 48)}))
check("a ball inside the trunk is illegal", not w.ok({"ball": (66, 48)}))
v = w.check({"ball": (66, 48)})
check("and it says which rule and which pair",
      any(x.rule == "interpenetration" and x.other == "trunk" for x in v))
check("the violation blames the body that can move, not the static one",
      all(x.body == "ball" for x in v if x.rule == "interpenetration"))
check("a ball off the left edge is outside the region",
      any(x.rule == "outside-region" for x in w.check({"ball": (2, 48)})))
check("two statics are never compared with each other",
      not any(x.rule == "interpenetration"
              for x in K.World(bodies={
                  "a": K.Body("a", K.box(0, 0, 9, 9), static=True),
                  "b": K.Body("b", K.box(1, 1, 9, 9), static=True)}).check({})))
check("a body marked not solid passes through on purpose",
      not any(x.rule == "interpenetration" for x in
              (lambda ww: (ww.add("ghost", K.circle(66, 48, 6), solid=False),
                           ww.check({}))[1])(
                  K.World(bodies={"t": K.Body("t", K.box(60, 0, 12, 96), True)}))))
w2 = K.World()
w2.add("x", K.circle(0, 0, 1))
try:
    w2.add("x", K.circle(5, 5, 1)); ok = False
except ValueError:
    ok = True
check("duplicate body names raise", ok)

print("\nsupport")
ws = K.World()
ws.add("ground", K.box(0, 90, 128, 6), static=True)
ws.add("crate", K.box(0, 0, 10, 10), rests_on=("ground",))
check("a crate on the ground is supported", ws.ok({"crate": (20, 85)}))
check("a crate in mid-air is not",
      any(x.rule == "unsupported" for x in ws.check({"crate": (20, 20)})))

print("\nresolving an illegal state")
wr = K.World(region=(0, 0, 128, 96))
wr.add("trunk", K.box(60, 0, 12, 96), static=True)
wr.add("ball", K.circle(0, 0, 6))
fixed = wr.resolve({"ball": (63, 48)})     # trunk spans x 60..72, centre 66
check("resolve pushes a ball out of a trunk", wr.ok(fixed))
check("and moves it the short way: out of the near face, not across",
      fixed["ball"][0] < 63, f"got {fixed['ball'][0]}")
check("resolve leaves a legal state alone",
      near(wr.resolve({"ball": (20, 48)})["ball"][0], 20.0, 1e-6))
inside = wr.resolve({"ball": (-30, 48)})
check("resolve pulls a body back inside the region", wr.ok(inside))

print("\na whole shot")
wt = K.World()
wt.add("trunk", K.box(60, 0, 12, 96), static=True)
wt.add("ball", K.circle(0, 48, 6), max_speed=50)
slow = [(float(x), 48.0) for x in range(0, 60, 6)]
check("a shot that stops short of the tree is clean",
      not wt.trajectory({"ball": slow}))
fast = [(0.0, 48.0), (40.0, 48.0), (80.0, 48.0), (120.0, 48.0)]
per_frame = [x for x in wt.trajectory({"ball": fast}, substep=False)
             if x.rule == "interpenetration"]
swept = [x for x in wt.trajectory({"ball": fast}) if x.rule == "passes-through"]
check("the per-frame check finds nothing wrong with the fast shot",
      len(per_frame) == 0)
check("the swept check catches it passing through", len(swept) == 1)
check("and names the frame it happened on", swept[0].frame == 1)
check("a frame-by-frame overlap is still reported",
      any(x.rule == "interpenetration"
          for x in wt.trajectory({"ball": [(66.0, 48.0), (66.0, 48.0)]})))
check("exceeding the speed limit is its own violation",
      any(x.rule == "too-fast"
          for x in wt.trajectory({"ball": [(0.0, 10.0), (0.0, 90.0)]})))
check("travelling at exactly the limit is allowed",
      not any(x.rule == "too-fast"
              for x in wt.trajectory({"ball": [(0.0, 10.0), (0.0, 60.0)]})))

print("\nfirst contact along a path")
hit = wt.path("ball", [(0, 48), (128, 48)])
check("path finds the trunk", hit is not None and hit.other == "trunk")
check("at the exact face", near(hit.point[0], 54.0, 1e-3), f"got {hit.point[0]}")
check("a clear path returns None",
      wt.path("ball", [(0, 48), (40, 48)]) is None)
check("Hit prints readably", "trunk" in str(hit) and "t=" in str(hit))
check("Violation prints readably",
      "interpenetration" in str(K.Violation("interpenetration", "a", "b", 1.5, 3)))

print("\npenalty for the solver")
pen = K.penalty(wt)
check("a legal state costs nothing", near(pen({"ball": (20, 48)}), 0.0))
check("an illegal state costs something", pen({"ball": (66, 48)}) > 0)
check("deeper penetration costs more",
      pen({"ball": (66, 48)}) > pen({"ball": (62, 48)}))
check("the scale argument scales it",
      near(K.penalty(wt, 10.0)({"ball": (66, 48)}),
           10.0 * pen({"ball": (66, 48)}), 1e-9))

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
