# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the optional Rust rasteriser.

The core exists to make frames arrive sooner and for no other reason, so
there is exactly one thing to prove: **it changes nothing.** The NumPy
rasteriser in `three.py` is the reference. These tests render the same
stages both ways and compare, which is the only check that matters, because
a faster renderer that draws a slightly different picture is not a faster
renderer -- it is a second renderer, and the solver that fits parameters by
re-rendering would be searching a surface that moves under it.

Two differences are expected and bounded rather than absent:

  * **ties.** Where two triangles land at the same depth, either may win.
    The backends break ties the same way -- lowest index -- but they
    compute the depth with different rounding, so a tie can fall either
    way. Measured at one pixel in 160,000 on a composed scene.

  * **discontinuous materials.** A cellular material changes colour across
    a cell boundary, so a sample position differing in its last bits can
    land in a different cell. Three pixels in 230,400 on granite; the mean
    difference over the frame is 1.1e-07.

Everything else agrees to float32 epsilon, and the tests below pin that.

**What this file cannot do.** A differential test between a fast path and a
reference path cannot catch a bug the two of them share -- and here they
share the projection, the culling, the shading and the post chain. What
catches those is the rest of the suite, which asserts against analytic
answers, run once on each backend: `SKARLA_NO_RUST=1 python3
tests/run_all.py` as well as the ordinary run. Measured at the time of
writing: 2262 assertions with the core, 2211 without it, no failures
either way.

They are skipped, not failed, when the core is not built: it is optional,
and a machine without cargo must still be able to run the suite green.

Run: python3 tests/test_fast.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import assets, fast, materials, three

PASS = FAIL = SKIP = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

def skip(name, why):
    global SKIP
    SKIP += 1
    print(f"  skip {name} -- {why}")


def both(st, w=320, h=180, ss=2):
    """The same stage down both paths. Returns (python, rust) RGB and depth."""
    a = three.render(st, w, h, ss=ss, backend="python")
    b = three.render(st, w, h, ss=ss, backend="rust")
    return a, b


def lit(cam=(0, 2, 7), target=(0, 1, 0), shadows=False):
    st = three.Stage(camera=three.Camera(position=cam, target=target,
                                         fov=42.0))
    st.set_sky(top="#3c6aa8", horizon="#cfd8e8", sun=(-0.4, 0.55, -0.7))
    st.ambient_strength = 0.42
    st.lights = [three.Light(direction=(-0.45, -0.85, -0.4), intensity=1.15,
                             shadows=shadows, shadow_size=512)]
    return st


print("\nloading")
check("available() answers without raising", isinstance(fast.available(), bool))
check("why() explains itself either way",
      isinstance(fast.why(), str) and len(fast.why()) > 3)
check("threads() reports a count", isinstance(fast.threads(), int))

if not fast.available():
    skip("every equivalence check", fast.why())
    print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed, {SKIP} skipped"
          f"\n{'=' * 52}")
    sys.exit(1 if FAIL else 0)

check("the loaded core reports interface 3", fast.version() == 3)
check("and exposes the patchmatch kernel", hasattr(fast, "patchmatch"))
check("library_path points at a file that exists",
      os.path.exists(fast.library_path()))
try:
    three.render(three.Stage(), 8, 8, backend="nonsense")
    _bad = False
except ValueError:
    _bad = True
check("an unknown backend name is refused", _bad)


print("\nthe same picture, both ways")
scenes = []

st = lit()
assets.make("ground", size=40.0).place(st)
for i, (x, z) in enumerate(((-3, -4), (2.5, -6), (0, -2))):
    assets.make("tree", height=5.0 + i, seed=i).place(st, at=(x, 0, z))
scenes.append(("composed: ground and three trees", st, 2e-5))

st = lit(shadows=True)
assets.make("ground", size=40.0).place(st)
assets.make("building", seed=2).place(st, at=(-4, 0, -12))
assets.make("tree", height=6.0, seed=3).place(st, at=(3, 0, -6))
scenes.append(("with a shadow map", st, 2e-5))

st = three.Stage(camera=three.Camera(position=(0, 1.0, 3.2),
                                     target=(0, 0.5, 0), fov=40.0))
st.lights = [three.Light(direction=(-0.45, -0.85, -0.4), intensity=1.2)]
st.add(three.uv_sphere(0.5, 64, 48), three.Material(color="#c84a32"),
       three.translation(0, 0.5, 0))
st.add(three.plane(8, 8), three.Material(color="#9aa0a8"))
scenes.append(("a plain sphere on a plane, no sky", st, 2e-5))

st = lit()
st.fog = ("#8899aa", 6.0, 30.0)
assets.make("ground", size=40.0).place(st)
assets.make("tree", height=6.0, seed=1).place(st, at=(0, 0, -8))
scenes.append(("with fog", st, 2e-5))

st = three.Stage(camera=three.Camera(position=(0, 0.95, 2.05),
                                     target=(0, 0.42, 0), fov=38.0))
st.set_sky(top="#2b4a78", horizon="#b9c9de", sun=(-0.55, 0.85, 0.45))
st.lights = [three.Light(direction=(-0.55, -0.85, -0.45), intensity=1.25)]
_m = materials.make("marble")
st.add(three.uv_sphere(0.5, 64, 48), _m, three.translation(0, 0.5, 0))
st.add(three.plane(3.2, 3.2), _m)
scenes.append(("a procedural material, continuous", st, 2e-3))

st = three.Stage(camera=three.Camera(position=(0, 1.2, 3.0),
                                     target=(0, 0.5, 0), fov=40.0))
st.lights = [three.Light(direction=(-0.4, -0.9, -0.3), intensity=1.2)]
st.add(three.uv_sphere(0.5, 48, 32),
       three.Material(color="#44aa88", double_sided=True),
       three.translation(0, 0.5, 0))
scenes.append(("a double-sided material", st, 2e-5))

st = three.Stage(camera=three.Camera(position=(0, 1, 4)))
scenes.append(("an empty stage", st, 0.0))

st = three.Stage(camera=three.Camera(position=(0, 1, 4), target=(0, 1, 40)))
assets.make("tree", height=5.0, seed=2).place(st, at=(0, 0, -6))
scenes.append(("everything behind the camera", st, 0.0))

for name, stage, tol in scenes:
    (ca, da), (cb, db) = both(stage)
    worst = float(np.abs(ca - cb).max()) if ca.size else 0.0
    check(f"{name}: the same colours", worst <= tol, f"{worst:.3e}")
    fa, fb = np.isfinite(da), np.isfinite(db)
    check(f"{name}: the same pixels are covered",
          np.array_equal(fa, fb),
          f"{int((fa != fb).sum())} differ")
    if fa.any():
        dz = float(np.abs(da[fa & fb] - db[fa & fb]).max())
        check(f"{name}: the same depth", dz < 1e-3, f"{dz:.3e}")
    check(f"{name}: no NaN from either", np.isfinite(ca).all()
          and np.isfinite(cb).all())


print("\nwhere they are allowed to differ")
st = three.Stage(camera=three.Camera(position=(0, 0.95, 2.05),
                                     target=(0, 0.42, 0), fov=38.0))
st.set_sky(top="#2b4a78", horizon="#b9c9de", sun=(-0.55, 0.85, 0.45))
st.lights = [three.Light(direction=(-0.55, -0.85, -0.45), intensity=1.25)]
_g = materials.make("granite")
st.add(three.uv_sphere(0.5, 96, 72), _g, three.translation(0, 0.5, 0))
st.add(three.plane(3.2, 3.2), _g)
(ca, _), (cb, _) = both(st, 320, 180)
d = np.abs(ca - cb).max(2)
check("a cellular material differs at a handful of cell boundaries",
      (d > 1e-3).mean() < 0.001, f"{100 * (d > 1e-3).mean():.4f}% of pixels")
check("and the frame as a whole is still the same picture",
      float(np.abs(ca - cb).mean()) < 1e-5,
      f"{float(np.abs(ca - cb).mean()):.3e}")


print("\ndeterminism")
st = lit(shadows=True)
assets.make("ground", size=40.0).place(st)
for i in range(4):
    assets.make("tree", height=4.0 + i, seed=i).place(st, at=(i * 2 - 3, 0, -6))
base = three.render(st, 240, 135, ss=2, backend="rust")[0]
check("the core gives the same frame twice",
      np.array_equal(base, three.render(st, 240, 135, ss=2,
                                        backend="rust")[0]))
was = fast.threads()
same = True
for t in (1, 2, 3, 5, 8):
    fast.threads(t)
    same &= np.array_equal(base, three.render(st, 240, 135, ss=2,
                                              backend="rust")[0])
fast.threads(was)
check("and the same frame whatever the thread count", same)


print("\nthe kernels directly")
sx = np.array([[10.0, 90.0, 50.0]], np.float32)
sy = np.array([[10.0, 20.0, 80.0]], np.float32)
wz = np.array([[5.0, 5.0, 5.0]], np.float32)
ar = np.array([(sx[0, 1] - sx[0, 0]) * (sy[0, 2] - sy[0, 0])
               - (sx[0, 2] - sx[0, 0]) * (sy[0, 1] - sy[0, 0])], np.float32)
tri, z, bary, nrm, pos = fast.raster(sx, sy, wz, ar, 100, 100)
cov = tri >= 0
check("one triangle covers some pixels and not others",
      0 < cov.sum() < 10000, str(int(cov.sum())))
check("the covered depth is the triangle's own", np.allclose(z[cov], 5.0))
check("uncovered depth is left at infinity", np.isinf(z[~cov]).all())
check("the weights sum to one on every covered pixel",
      np.abs(bary[cov].sum(1) - 1.0).max() < 1e-5)
check("the weights are never negative", bary[cov].min() >= -1e-6)
check("attributes are not produced unless asked for",
      nrm is None and pos is None)

tn = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (3, 1))[None, :, :]
tv = np.array([[[0.0, 0.0, -5.0], [1.0, 0.0, -5.0], [0.0, 1.0, -5.0]]],
              np.float32)
_, _, _, nrm, pos = fast.raster(sx, sy, wz, ar, 100, 100,
                                normals=tn, positions=tv)
check("interpolated normals come back unit length",
      np.abs(np.linalg.norm(nrm[cov], axis=1) - 1.0).max() < 1e-5)
check("and interpolated positions stay inside the triangle",
      pos[cov][:, 2].min() >= -5.001 and pos[cov][:, 2].max() <= -4.999)

dep = fast.raster_depth(sx, sy, wz, ar, 100)
check("the depth kernel covers the same pixels",
      np.array_equal(np.isfinite(dep), cov))
check("and reports the same depth", np.allclose(dep[cov], 5.0))

z0 = np.zeros((1, 3), np.float32)
tri2, _, _, _, _ = fast.raster(sx, sy, wz, np.zeros(1, np.float32), 100, 100)
check("a degenerate triangle covers nothing", (tri2 >= 0).sum() == 0)
tri3, _, _, _, _ = fast.raster(sx * 0 - 500, sy, wz, ar, 100, 100)
check("an offscreen triangle covers nothing", (tri3 >= 0).sum() == 0)
nan = np.array([[np.nan, 90.0, 50.0]], np.float32)
tri4, z4, _, _, _ = fast.raster(nan, sy, wz, ar, 100, 100)
check("a NaN coordinate culls rather than leaking into the buffer",
      (tri4 >= 0).sum() == 0 and np.isinf(z4).all())
e = np.zeros((0, 3), np.float32)
tri5, _, _, _, _ = fast.raster(e, e, e, np.zeros(0, np.float32), 16, 16)
check("no triangles at all is not a crash", (tri5 >= 0).sum() == 0)

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed, {SKIP} skipped"
      f"\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
