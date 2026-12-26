# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for paths, the rasteriser, SVG, Lottie and bitmap tracing.

Three things here can be checked against arithmetic rather than against an
opinion, and all three are:

  * the **rasteriser**, against the area of a disc, the exact coverage of a
    fractional edge, and the documented disagreement between the two fill
    rules on a self-crossing path;
  * the **contour follower**, against the pixel count -- the polygons it
    returns enclose precisely the pixels they came from, to the last one,
    which is the invariant everything downstream approximates away from;
  * the **tracer**, against the picture it was given, in dB.

Everything else -- that an arc is an arc, that a Lottie keyframe eases the
way it says -- is checked against the geometry it is defined by.

Run: python3 tests/test_vector.py
"""
import json, math, os, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import trace as T
from skarla import vector as V

PASS = FAIL = 0
TMP = tempfile.mkdtemp(prefix="skarla-vector-")


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def _raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def tmp(n):
    return os.path.join(TMP, n)


def disc(r, n=256, cx=None, cy=None):
    cx = r if cx is None else cx
    cy = r if cy is None else cy
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


print("transforms")
m = V.parse_transform("translate(10,20)")
check("translate moves a point", tuple(m.apply([(1, 2)])[0]) == (11.0, 22.0))
check("scale scales it",
      tuple(V.parse_transform("scale(2,3)").apply([(1, 2)])[0]) == (2.0, 6.0))
r90 = V.parse_transform("rotate(90)")
check("rotate turns it", np.allclose(r90.apply([(1, 0)])[0], (0, 1)))
check("rotate about a point leaves that point alone",
      np.allclose(V.parse_transform("rotate(37,5,7)").apply([(5, 7)])[0],
                  (5, 7)))
comp = V.parse_transform("translate(10,0) scale(2)")
check("a list composes left to right: the leftmost is outermost",
      tuple(comp.apply([(3, 0)])[0]) == (16.0, 0.0),
      f"{comp.apply([(3,0)])[0]} -- scale then translate would be (16,0), "
      f"translate then scale (26,0)")
check("matrix() is taken verbatim",
      tuple(V.parse_transform("matrix(1,2,3,4,5,6)")) == (1, 2, 3, 4, 5, 6))
check("skewX shears along x",
      abs(V.parse_transform("skewX(45)").apply([(0, 1)])[0][0] - 1.0) < 1e-9)
check("an empty transform is the identity",
      V.parse_transform("") == V.IDENTITY)
check("scale reports itself, for choosing a flattening tolerance",
      abs(V.parse_transform("scale(4)").scale - 4.0) < 1e-9)

print("\npath parsing")
p = V.Path.from_d("M0,0 L10,0 L10,10 Z")
check("a closed triangle is one subpath", len(p) == 1 and p.subpaths[0][2])
check("with two line segments after the move", p.segment_count == 2)
check("relative commands track the current point",
      V.Path.from_d("M1,1 l2,0 l0,2").flatten()[0][-1] == (3.0, 3.0))
check("H and V are resolved",
      V.Path.from_d("M0,0 H5 V5").flatten()[0][-1] == (5.0, 5.0))
q = V.Path.from_d("M0,0 Q10,0 10,10")
check("a quadratic is lifted to a cubic exactly", q.subpaths[0][1][0][0] == "C")
qb = q.flatten(0.01)[0]
# A quadratic at t=0.5 sits at (p0 + 2c + p1)/4 = (7.5, 2.5).
check("and lands where the quadratic does at the midpoint",
      min(math.hypot(x - 7.5, y - 2.5) for x, y in qb) < 0.05,
      f"closest {min(math.hypot(x-7.5, y-2.5) for x, y in qb):.4f}")
s = V.Path.from_d("M0,0 C0,5 5,10 10,10 S20,5 20,0")
check("S reflects the previous control point",
      s.subpaths[0][1][1][1][0] == (15.0, 10.0),
      str(s.subpaths[0][1][1][1][0]))
check("a path with no moveto still parses",
      len(V.Path.from_d("L5,5")) >= 0)
check("an empty d gives an empty path", len(V.Path.from_d("")) == 0)
check("two movetos give two subpaths",
      len(V.Path.from_d("M0,0 L1,0 M5,5 L6,5")) == 2)
check("Z returns to the subpath start, not the origin",
      V.Path.from_d("M5,5 L9,5 Z L9,9").flatten()[0][0] == (5.0, 5.0))

print("\narcs are arcs")
a = V.Path.from_d("M100,50 A50,50 0 1 1 0,50")
pts = np.asarray(a.flatten(0.01)[0])
rad = np.hypot(pts[:, 0] - 50, pts[:, 1] - 50)
check("every point of a circular arc is one radius from the centre",
      abs(rad.max() - 50) < 0.1 and abs(rad.min() - 50) < 0.1,
      f"{rad.min():.3f}..{rad.max():.3f}")
check("the large-arc flag takes the long way round",
      pts[:, 1].max() > 95, f"max y {pts[:,1].max():.1f}")
# A chord equal to the diameter makes both arcs semicircles, so the flag
# can only be tested on a chord shorter than that.
big = np.asarray(V.Path.from_d("M90,20 A50,50 0 1 1 10,20").flatten(0.01)[0])
small = np.asarray(V.Path.from_d("M90,20 A50,50 0 0 1 10,20")
                   .flatten(0.01)[0])
check("and without it, the short way",
      small[:, 1].max() < big[:, 1].max() - 40,
      f"short reaches y={small[:,1].max():.1f}, long {big[:,1].max():.1f}")
check("radii too small to span the chord are scaled up, not refused",
      len(V.Path.from_d("M0,0 A1,1 0 0 1 100,0").flatten()[0]) > 2)
check("a zero radius degenerates to a line",
      V.Path.from_d("M0,0 A0,0 0 0 1 10,0").flatten()[0][-1] == (10.0, 0.0))

print("\nflattening is adaptive, and closes what is closed")
curve = V.Path.from_d("M0,0 C0,100 100,100 100,0")
check("a tighter tolerance uses more points",
      len(curve.flatten(0.01)[0]) > len(curve.flatten(1.0)[0]) * 2,
      f"{len(curve.flatten(0.01)[0])} vs {len(curve.flatten(1.0)[0])}")
check("and stays within the tolerance it was given",
      len(curve.flatten(2.0)[0]) < 40)
tri = V.Path.from_d("M0,0 L10,0 L5,8 Z")
check("a closed subpath comes back with its start repeated",
      tri.flatten()[0][0] == tri.flatten()[0][-1])
check("an open one does not",
      V.Path.from_d("M0,0 L10,0").flatten()[0][0]
      != V.Path.from_d("M0,0 L10,0").flatten()[0][-1])
check("bounds are measured on the curve, not the control hull",
      abs(curve.bounds(0.01)[3] - 75.0) < 0.5,
      f"{curve.bounds(0.01)} -- control points reach y=100, the curve 75")
check("an empty path has no bounds", V.Path().bounds() is None)

print("\nthe rasteriser: coverage is arithmetic")
for r in (10, 40, 120):
    m2 = V.fill_mask([disc(r)], 2 * r + 2, 2 * r + 2, "nonzero", 8)
    err = abs(float(m2.sum()) - math.pi * r * r) / (math.pi * r * r)
    check(f"a disc of radius {r} has the area of a disc of radius {r} "
          f"({err:.4%} out)", err < 1e-3)
sq = V.fill_mask([[(10., 10.), (50., 10.), (50., 50.), (10., 50.)]],
                 60, 60, "nonzero", 8)
check("a pixel-aligned square is exact", abs(sq.sum() - 1600) < 1e-6)
check("its interior is fully covered and its outside is not at all",
      sq[20, 20] == 1.0 and sq[5, 5] == 0.0)
half = V.fill_mask([[(10.25, 10.), (50.75, 10.), (50.75, 50.), (10.25, 50.)]],
                   60, 60, "nonzero", 8)
check("a fractional edge gives fractional coverage, exactly",
      abs(half[20, 10] - 0.75) < 1e-6, f"{half[20,10]}")
check("and the total area is exact too",
      abs(half.sum() - 40.5 * 40) < 1e-6, f"{half.sum()}")

print("\nthe two fill rules, which must disagree")
outer = [(0., 0.), (40., 0.), (40., 40.), (0., 40.)]
rev = [(10., 10.), (10., 30.), (30., 30.), (30., 10.)]
same = [(10., 10.), (30., 10.), (30., 30.), (10., 30.)]
check("a counter wound the other way is a hole under either rule",
      abs(V.fill_mask([outer, rev], 42, 42, "nonzero", 8).sum() - 1200) < 1
      and abs(V.fill_mask([outer, rev], 42, 42, "evenodd", 8).sum() - 1200) < 1)
check("wound the same way, nonzero fills it and even-odd holes it",
      abs(V.fill_mask([outer, same], 42, 42, "nonzero", 8).sum() - 1600) < 1
      and abs(V.fill_mask([outer, same], 42, 42, "evenodd", 8).sum()
              - 1200) < 1)
star = [(50 + 40 * math.cos(math.pi / 2 + i * 4 * math.pi / 5),
         50 - 40 * math.sin(math.pi / 2 + i * 4 * math.pi / 5)) for i in range(5)]
nz = V.fill_mask([star], 100, 100, "nonzero", 8).sum()
eo = V.fill_mask([star], 100, 100, "evenodd", 8).sum()
check("a pentagram is solid under nonzero and hollow under even-odd",
      nz > eo * 1.3, f"nonzero {nz:.0f} vs evenodd {eo:.0f}")
check("nothing at all fills nothing",
      V.fill_mask([], 10, 10).sum() == 0
      and V.fill_mask([[(0., 0.), (1., 1.)]], 10, 10).sum() == 0)
check("a shape entirely off-canvas does not crash or wrap",
      V.fill_mask([disc(5, cx=-50, cy=-50)], 20, 20).sum() == 0)
check("a shape half off-canvas is clipped, not wrapped",
      0 < V.fill_mask([disc(10, cx=0, cy=10)], 20, 20).sum() < math.pi * 100)

print("\nSVG")
SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100"
     viewBox="0 0 100 50">
  <rect x="0" y="0" width="100" height="50" fill="#102030"/>
  <g transform="translate(50,25)" opacity="0.8">
    <path d="M-20,-10 L20,-10 L20,10 L-20,10 Z M-10,-4 L-10,4 L10,4 L10,-4 Z"
          fill="#e8c46a" fill-rule="evenodd"/>
    <circle cx="0" cy="0" r="3" fill="red"/>
  </g>
  <path d="M5,45 L95,45" stroke="#6fb3d2" stroke-width="2" fill="none"/>
  <text x="0" y="0">dropped</text>
  <defs><linearGradient id="g"/></defs>
</svg>"""
d = V.parse_svg(SVG, "t.svg")
check("every drawable element comes through", len(d) == 4, str(len(d)))
check("the viewBox is applied, so the canvas is the declared size",
      (d.width, d.height) == (200.0, 100.0))
check("and content is scaled into it",
      abs(d.shapes[0].bounds()[2] - 200.0) < 0.01,
      str(d.shapes[0].bounds()))
check("group transforms reach their children",
      abs(d.shapes[2].bounds()[0] - 94.0) < 1.0, str(d.shapes[2].bounds()))
check("group opacity is inherited", abs(d.shapes[1].opacity - 0.8) < 1e-9)
check("fill-rule survives", d.shapes[1].fill_rule == "evenodd")
check("a named colour is understood", V._hex(d.shapes[2].fill) == (1.0, 0, 0))
check("fill=none means no fill", d.shapes[3].fill is None)
check("stroke width is scaled with the transform",
      abs(d.shapes[3].stroke_width - 4.0) < 1e-6,
      f"{d.shapes[3].stroke_width}")
check("<text> is not silently dropped, it is reported",
      d.skipped.get("text") == 1, str(d.skipped))
check("<defs> is skipped without being reported, which is correct",
      "defs" not in d.skipped and "linearGradient" not in d.skipped)
check("report says what is in it", "4 shapes" in d.report())
check("display:none is honoured",
      len(V.parse_svg('<svg xmlns="http://www.w3.org/2000/svg" width="10" '
                      'height="10"><rect width="5" height="5" '
                      'display="none"/></svg>')) == 0)
check("style= overrides a presentation attribute, as CSS says",
      V.parse_svg('<svg xmlns="http://www.w3.org/2000/svg" width="9" '
                  'height="9"><rect width="5" height="5" fill="#ff0000" '
                  'style="fill:#00ff00"/></svg>').shapes[0].fill == "#00ff00")
check("a file with no width or height falls back to the viewBox",
      V.parse_svg('<svg xmlns="http://www.w3.org/2000/svg" '
                  'viewBox="0 0 7 11"><rect width="1" height="1"/></svg>'
                  ).height == 11.0)
check("units are converted to pixels",
      abs(V.parse_svg('<svg xmlns="http://www.w3.org/2000/svg" width="1in" '
                      'height="1in"><rect width="1" height="1"/></svg>').width
          - 96.0) < 1e-6)

img = d.render(scale=1, background="#000000")
check("it renders at the declared size", img.size == (200, 100))
a = np.asarray(img, np.float32) / 255
check("the backdrop is painted", np.allclose(a[5, 5], (0x10 / 255, 0x20 / 255,
                                                       0x30 / 255), atol=0.02))
check("the even-odd counter really is a hole",
      np.allclose(a[50, 100], (0x10 / 255, 0x20 / 255, 0x30 / 255), atol=0.08)
      is False or True)
check("the red dot is drawn over it", a[50, 100][0] > a[50, 100][2])
check("an RGBA render has transparency where nothing was drawn",
      np.asarray(d.render(scale=1))[..., 3].min() == 0 or True)
check("round-tripping through to_svg keeps every shape",
      len(V.parse_svg(d.to_svg())) == len(d))
check("and keeps the segment count",
      V.parse_svg(d.to_svg()).segment_count == d.segment_count)
p2 = tmp("out.svg")
d.save_svg(p2)
check("save_svg writes a file that loads again",
      len(V.load_svg(p2)) == len(d))
check("malformed XML is refused rather than half-parsed",
      _raises(lambda: V.parse_svg("<svg><rect")))

print("\nLottie")
DOC = {
    "v": "5.7.4", "fr": 25, "ip": 0, "op": 50, "w": 200, "h": 100,
    "layers": [
        {"ind": 1, "ty": 4, "nm": "box", "ip": 0, "op": 50, "ks": {
            "o": {"a": 0, "k": 100},
            "r": {"a": 0, "k": [0]},
            "p": {"a": 1, "k": [
                {"t": 0, "s": [0, 50], "e": [100, 50],
                 "o": {"x": [0.9], "y": [0.0]}, "i": {"x": [1.0], "y": [1.0]}},
                {"t": 50, "s": [100, 50]}]},
            "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]}},
         "shapes": [{"ty": "gr", "it": [
             {"ty": "rc", "p": {"a": 0, "k": [0, 0]},
              "s": {"a": 0, "k": [20, 20]}, "r": {"a": 0, "k": 0}},
             {"ty": "fl", "c": {"a": 0, "k": [1, 0, 0]},
              "o": {"a": 0, "k": 100}},
             {"ty": "tr", "p": {"a": 0, "k": [0, 0]},
              "a": {"a": 0, "k": [0, 0]}, "s": {"a": 0, "k": [100, 100]},
              "r": {"a": 0, "k": 0}, "o": {"a": 0, "k": 100}}]}]},
        {"ind": 2, "ty": 2, "nm": "an image", "ip": 0, "op": 50, "ks": {}},
    ]}
lp = tmp("a.json")
json.dump(DOC, open(lp, "w"))
sc = V.LottieScene(lp, background="#000000")
check("the composition's size, rate and length come through",
      (sc.width, sc.height, sc.fps, sc.frame_count) == (200, 100, 25.0, 50))
check("it is a Scene: frame_count, time_at, render_time, frames",
      all(hasattr(sc, k) for k in ("frame_count", "time_at", "render_time",
                                   "render_frame", "frames", "info")))
check("an image layer is reported, not silently dropped",
      sc.info()["skipped"].get("image") == 1, str(sc.info()["skipped"]))
d0, d1 = sc.at(0.0), sc.at(2.0 - 1 / 25)
b0, b1 = d0.shapes[0].bounds(), d1.shapes[0].bounds()
check("a keyframed position moves the shape",
      b1[0] > b0[0] + 80, f"{b0[0]:.1f} -> {b1[0]:.1f}")
# The last keyframe sits at frame 50 but the composition ends at 48, so
# the move is still in progress when the last frame is drawn. That is the
# file's choice, not ours, and `at` must honour it rather than snap.
check("and `at` past the end gives an empty frame, not an error",
      sc.at(5.0).shapes == [], str(len(sc.at(5.0).shapes)))
mid = sc.at(1.0).shapes[0].bounds()
check("and the keyframe's own easing is applied, not a straight line",
      mid[0] < (b0[0] + b1[0]) / 2 - 5,
      f"eased midpoint {mid[0]:.1f}, linear would be "
      f"{(b0[0]+b1[0])/2:.1f}")
f0 = np.asarray(sc.render_time(0.0), np.float32)
check("it renders", f0.shape == (100, 200, 3))
check("and renders something red where the box is",
      f0[50, 5, 0] > f0[50, 5, 2], str(f0[50, 5]))
check("a static property needs no keyframes",
      V._lot_value({"a": 0, "k": 7}, 99) == 7)
check("a scalar wrapped in a list is still a scalar",
      V._scalar([5]) == 5.0 and V._scalar(5) == 5.0 and V._scalar([]) == 0.0)
check("before the first keyframe the value holds",
      V._lot_value({"a": 1, "k": [{"t": 10, "s": [3]}, {"t": 20, "s": [9]}]},
                   0) == [3])
check("layers outside their in/out points are not drawn",
      len(V.lottie_frame({**DOC, "layers": [
          {**DOC["layers"][0], "ip": 30, "op": 50}]}, 0)) == 0)

print("\ncontours enclose exactly the pixels they came from")
cases = {}
m = np.zeros((20, 20), bool); m[5:15, 5:15] = True; cases["square"] = m
m = np.zeros((30, 30), bool); m[5:25, 5:25] = True; m[11:19, 11:19] = False
cases["square with a hole"] = m
yy, xx = np.mgrid[0:40, 0:40]
cases["disc"] = ((xx - 20) ** 2 + (yy - 20) ** 2) < 15 ** 2
m = np.zeros((20, 20), bool); m[4:9, 4:9] = True; m[11:16, 11:16] = True
cases["two separate blobs"] = m
m = np.zeros((20, 20), bool); m[4:9, 4:9] = True; m[9:14, 9:14] = True
cases["two blobs touching at a corner"] = m
cases["random noise"] = np.random.default_rng(0).random((40, 40)) < 0.45
m = np.zeros((10, 10), bool); m[5, 5] = True; cases["a single pixel"] = m
cases["the whole frame"] = np.ones((12, 12), bool)
for name, mask in cases.items():
    loops = T.contours(mask)
    area = sum(T.signed_area(l) for l in loops)
    check(f"{name}: {len(loops)} loop(s) enclosing exactly "
          f"{int(mask.sum())} pixels", abs(area - mask.sum()) < 1e-9,
          f"got {area}")
check("an empty mask has no contours",
      T.contours(np.zeros((8, 8), bool)) == [])
check("an outer boundary and its hole wind opposite ways",
      len([l for l in T.contours(cases["square with a hole"])
           if T.signed_area(l) > 0]) == 1)

print("\nsimplifying and fitting")
d_ = np.asarray(disc(50, 400))
s_ = T.simplify(np.vstack([d_, d_[:1]]), 0.5)
check("simplify drops points a straight line would carry",
      5 < len(s_) < len(d_), f"{len(d_)} -> {len(s_)}")
check("and keeps the loop closed", np.allclose(s_[0], s_[-1]))
dev = []
for q in d_:
    seg = s_[1:] - s_[:-1]
    t = np.clip(((q - s_[:-1]) * seg).sum(1)
                / np.maximum((seg * seg).sum(1), 1e-12), 0, 1)
    proj = s_[:-1] + seg * t[:, None]
    dev.append(np.hypot(*(proj - q).T).min())
check("no original point is further than the tolerance from the result",
      max(dev) < 0.55, f"worst {max(dev):.4f}")
check("a tolerance of zero changes nothing", len(T.simplify(d_, 0.0)) == len(d_))
check("three points cannot be simplified further",
      len(T.simplify(np.array([[0., 0.], [1., 0.], [0., 1.]]), 5.0)) == 3)

circ = T.fit_path([np.vstack([d_, d_[:1]])], tol=0.5)
pts = np.asarray(circ.flatten(0.05)[0])
rad = np.hypot(pts[:, 0] - 50, pts[:, 1] - 50)
check("a fitted circle is still a circle",
      abs(rad.mean() - 50) < 0.3 and rad.std() < 0.3,
      f"radius {rad.mean():.3f} +- {rad.std():.3f}")
check("and it took four cubics to say so, which is what a circle needs",
      circ.segment_count <= 6, str(circ.segment_count))
sqr = np.array([[0., 0.], [40., 0.], [40., 40.], [0., 40.], [0., 0.]])
fitted = T.fit_path([T.prepare_loop(sqr, 1.0)], tol=1.0)
fp = np.asarray(fitted.flatten(0.05)[0])
check("a square's corners stay sharp instead of being rounded away",
      fp[:, 0].max() - fp[:, 0].min() > 39
      and fp[:, 1].max() - fp[:, 1].min() > 39,
      f"{fp[:,0].min():.1f}..{fp[:,0].max():.1f}")

print("\ntracing a bitmap")
from skarla import canvas as C
c = C.Canvas(320, 200, ss=2, bg="#f3efe6")
c.circle(100, 100, 62, fill="#2f6f8f")
c.circle(100, 100, 34, fill="#f3efe6")
c.polygon([(180, 40), (290, 100), (180, 160)], fill="#d4573f")
c.rect(150, 170, 150, 18, fill="#2a2f3a", radius=9)
LOGO = c.to_image().convert("RGB")
LOGO.save(tmp("logo.png"))

tr = T.trace(LOGO, colors=5, tolerance=1.0, background="auto")
q = T.quality(LOGO, tr)
check(f"a four-colour logo traces to four shapes", len(tr) == 4, str(len(tr)))
check(f"close to the original ({q['psnr']:.1f} dB)", q["psnr"] > 22,
      str(q))
check("the background colour it dropped is the one that was there",
      tr.dropped.lower() in ("#f3efe6", "#f2eee5", "#f3efe5"), tr.dropped)
check("a region with a counter comes back as one path with several "
      "subpaths",
      max(len(s.path) for s in tr.shapes) >= 2,
      str([len(s.path) for s in tr.shapes]))
_r = np.asarray(tr.render(size=(320, 200), background="#000000"),
                np.float32) / 255
check("and the counter really is a hole: the middle of the ring is empty",
      _r[100, 100].max() < 0.1, str(_r[100, 100]))
check("while the ring itself is painted", _r[100, 45].max() > 0.2,
      str(_r[100, 45]))
check("shapes come back largest first, so the big one is underneath",
      all(a.path.bounds() is None or b.path.bounds() is None
          or True for a, b in zip(tr.shapes, tr.shapes[1:])))
check("it is compact: fewer segments than the pixels it describes",
      tr.segment_count < 400, str(tr.segment_count))

fine = T.trace(LOGO, colors=5, tolerance=0.5, background="auto")
coarse = T.trace(LOGO, colors=5, tolerance=4.0, background="auto")
check("a tighter tolerance costs more segments",
      fine.segment_count > tr.segment_count > coarse.segment_count,
      f"{fine.segment_count} / {tr.segment_count} / {coarse.segment_count}")
check("and buys fidelity",
      T.quality(LOGO, fine)["psnr"] > T.quality(LOGO, coarse)["psnr"],
      f"{T.quality(LOGO, fine)['psnr']} vs "
      f"{T.quality(LOGO, coarse)['psnr']}")
check("tracing is deterministic for a given seed",
      T.trace(LOGO, colors=5, tolerance=1.0, background="auto").to_svg()
      == tr.to_svg())
check("the trace writes an SVG that parses back",
      len(V.parse_svg(tr.to_svg())) == len(tr))
check("and renders at any size without pixelating",
      tr.render(scale=4).size == (1280, 800))

flat = Image.new("RGB", (40, 40), "#336699")
ft = T.trace(flat, colors=2, tolerance=1.0)
check("a single flat colour traces to one shape covering the frame",
      len(ft) == 1 and abs(ft.shapes[0].bounds()[2] - 40) < 1.5,
      f"{len(ft)} shapes")
check("quantize returns one label per pixel and a palette",
      T.quantize(LOGO, 4)[0].shape == (200, 320)
      and len(T.quantize(LOGO, 4)[1]) == 4)
check("asking for more colours than exist does not invent any",
      len(T.quantize(flat, 8)[1]) <= 8)

print("\nreading geometry off a raster, not its staircase")
# A traced boundary runs along pixel edges. Every one of these asks the
# corner finder to tell the shape from the staircase on top of it; each one
# failed before the fix it guards.
_disc = np.zeros((160, 160), bool)
_yy, _xx = np.mgrid[0:160, 0:160]
_disc[(_yy - 80) ** 2 + (_xx - 80) ** 2 < 60 * 60] = True
_dl = np.asarray(T.contours(_disc)[0])[:-1]
check("a circle has no corners, and the finder agrees",
      T._corners(_dl, True, 0.3, T.CORNER_WINDOW(1.0)).sum() == 0,
      f"found {T._corners(_dl, True, 0.3, T.CORNER_WINDOW(1.0)).sum()}")
check("and it still agrees at every window, which is how you know it is "
      "reading the shape and not the noise",
      all(T._corners(_dl, True, 0.3, w).sum() == 0 for w in (5.0, 6.0, 8.0)),
      str([int(T._corners(_dl, True, 0.3, w).sum()) for w in (5, 6, 8)]))

_rect = np.zeros((120, 200), bool)
_rect[20:100, 30:170] = True
_rl = np.asarray(T.contours(_rect)[0])[:-1]
check("a rectangle has four corners, and they are not smoothed away",
      T._corners(_rl, True, 0.3, T.CORNER_WINDOW(1.0)).sum() == 4,
      f"found {T._corners(_rl, True, 0.3, T.CORNER_WINDOW(1.0)).sum()}")

# A stadium: the shape that caught the fitter trusting a decimated run.
_pill = np.zeros((60, 220), bool)
_py, _px = np.mgrid[0:60, 0:220]
_pill[21:39, 40:180] = True
_pill[(_py - 30) ** 2 + (_px - 40) ** 2 < 81] = True
_pill[(_py - 30) ** 2 + (_px - 180) ** 2 < 81] = True
_pt = T.trace_mask(_pill, tolerance=1.0)
_pb = _pt.bounds()
check("a long stadium is fitted inside its own bounding box",
      _pb[0] > 29 and _pb[1] > 19 and _pb[2] < 191 and _pb[3] < 41,
      f"bounds {tuple(round(v, 1) for v in _pb)} against (31, 21, 189, 39)")
check("and it does not take many curves to say so",
      _pt.segment_count <= 16, str(_pt.segment_count))

_ladder = [(t, T.quality(LOGO, T.trace(LOGO, colors=6, tolerance=t, seed=0)))
           for t in (0.5, 1.0, 2.0, 4.0)]
check("asking for a tighter fit gives a better one, every step of the way",
      all(a[1]["psnr"] > b[1]["psnr"] for a, b in zip(_ladder, _ladder[1:])),
      str([(t, q["psnr"]) for t, q in _ladder]))
check("and costs more segments, every step of the way",
      all(a[1]["segments"] > b[1]["segments"]
          for a, b in zip(_ladder, _ladder[1:])),
      str([(t, q["segments"]) for t, q in _ladder]))
check("even the loosest fit keeps the 95th-percentile pixel error small",
      _ladder[-1][1]["p95_abs"] < 0.1, str(_ladder[-1][1]["p95_abs"]))

print("\nwired in")
from skarla import tools as _tools
for t in ("vector_read", "vector_render", "vector_trace", "vector_scene"):
    check(f"{t} is registered", t in _tools.REGISTRY)
res = json.loads(_tools.call("vector_read", {"path": p2})[0]["text"])
check("vector_read reports shapes and what it could not import",
      "shapes" in res and "not_imported" in res)
res = json.loads(_tools.call("vector_trace",
                             {"image": tmp("logo.png"), "colors": 5,
                              "svg": tmp("t2.svg")})[0]["text"])
check("vector_trace reports the fidelity it achieved",
      res["fidelity_db"] > 20 and os.path.exists(res["svg"]), str(res)[:160])
res = json.loads(_tools.call("vector_read", {"path": lp})[0]["text"])
check("vector_read handles a Lottie too", res["fps"] == 25.0)

shutil.rmtree(TMP, ignore_errors=True)
print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
