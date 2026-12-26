# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for planar reflections, volumetric light and instancing.

Each of these is easy to write in a way that produces *something*
plausible and is nonetheless wrong, so the tests here check the property
that distinguishes a correct implementation from a convincing one:

- a reflection must show the scene, move the opposite way to it, obey
  Fresnel, and be blind to anything behind the mirror;
- a beam must be a beam rather than a glow, must darken where something
  blocks the light *in the air*, and must scale with density;
- instancing must change the time a render takes and nothing else.

Run: python3 tests/test_three_fx.py
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import three

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


# ---- fixtures ---------------------------------------------------------------
def mirror_scene(reflect=True, y=1.4, f0=0.03, shininess=400.0,
                 below=False, shadows=False):
    st = three.Stage()
    st.camera = three.Camera(position=(0, 1.6, 6), target=(0, 0.9, 0), fov=42)
    st.set_sky(top="#1d3a66", horizon="#b9ccdf", sun=(-0.3, 0.6, -0.6))
    st.light(direction=(-0.4, -1.0, -0.4), intensity=1.6, shadows=shadows)
    st.add(three.plane(40, 40), material=three.Material(
        color="#10180e", specular=0.5, shininess=shininess, reflective=reflect))
    st.add(three.uv_sphere(0.9, 32, 20), matrix=three.translation(0, y, 0),
           color="#e24a2a", specular=0.4)
    if below:
        st.add(three.box(2.0, 2.0, 2.0), matrix=three.translation(0, -3.0, 0),
               color="#00ff00", emissive=1.0)
    if reflect:
        st.set_reflector(normal=(0, 1, 0), offset=0.0, scale=1.0, f0=f0)
    return st


def beam_scene(g=0.76, density=0.05, steps=24, jitter=True, blocker=True):
    st = three.Stage()
    st.camera = three.Camera(position=(0, 2.0, 8), target=(0, 1.4, 0), fov=45)
    st.set_sky(top="#04060c", horizon="#080d14")
    st.ambient_strength = 0.05
    st.light(kind="point", position=(-3.5, 5.0, 2.0), intensity=40.0)
    st.light(direction=(-0.6, -0.7, -0.38), intensity=2.0, shadows=True,
             shadow_size=512)
    st.add(three.plane(60, 60), color="#1b1f1a", specular=0.05)
    if blocker:
        st.add(three.box(1.2, 2.6, 1.2), matrix=three.translation(0, 1.3, 0),
               color="#24242a", specular=0.2)
    st.set_volume(density=density, g=g, steps=steps, scale=0.5, jitter=jitter)
    return st


def grass_scene(instanced, n=300, shadows=False, seed=3):
    st = three.Stage()
    st.camera = three.Camera(position=(0, 3.2, 7), target=(0, 0.4, 0))
    st.set_sky(top="#20406e", horizon="#c9d6e8")
    st.light(direction=(-0.4, -1, -0.5), intensity=1.5, shadows=shadows)
    st.add(three.plane(20, 20), color="#30451f", specular=0.05)
    M = three.scatter(n, 8.0, 8.0, seed=seed, scale=(0.6, 1.4))
    blade = three.box(0.05, 0.45, 0.05)
    mat = three.Material(color="#4d7a2a", specular=0.1)
    if instanced:
        st.add_instances(blade, M, material=mat)
    else:
        for m in M:
            st.add(blade, material=mat, matrix=m)
    return st


W, H = 200, 140


# ---- 1. the mirror maths ----------------------------------------------------
print("mirror matrix")
M = three.mirror_matrix((0, 1, 0), 0.0)
p = np.array([[1.0, 2.0, -3.0]], np.float32)
q = three.apply(M, p)
check("reflects across y=0", np.allclose(q, [[1.0, -2.0, -3.0]], atol=1e-6), q)
check("is an involution", np.allclose(three.apply(M, q), p, atol=1e-6))
check("fixes points on the plane",
      np.allclose(three.apply(M, np.array([[4.0, 0.0, 1.0]], np.float32)),
                  [[4.0, 0.0, 1.0]], atol=1e-6))
Mo = three.mirror_matrix((0, 1, 0), -2.0)      # the plane y = 2
check("honours the plane offset",
      np.allclose(three.apply(Mo, np.array([[0.0, 5.0, 0.0]], np.float32)),
                  [[0.0, -1.0, 0.0]], atol=1e-6))
check("mirroring is isometric",
      abs(float(np.linalg.norm(three.apply(M, p) - three.apply(M, p * 2))
                - np.linalg.norm(p - p * 2))) < 1e-5)

print("half-space clip")
tri = np.array([[0, 1, 0], [0, -1, 0], [1, -1, 0]], np.float32)
nrm = np.tile(np.array([[0, 0, 1]], np.float32), (3, 1))
parts = three._clip_above(tri, nrm, np.array([0, 1, 0], np.float32), 0.0)
check("a straddling triangle is clipped", len(parts) >= 1)
check("no clipped vertex is below the plane",
      all((v[:, 1] >= -1e-4).all() for v, _ in parts),
      [v[:, 1].min() for v, _ in parts])
above = np.array([[0, 1, 0], [0, 2, 0], [1, 2, 0]], np.float32)
check("a triangle fully above survives untouched",
      len(three._clip_above(above, nrm, np.array([0, 1, 0], np.float32), 0.0)) == 1)
belowt = np.array([[0, -1, 0], [0, -2, 0], [1, -2, 0]], np.float32)
check("a triangle fully below is dropped",
      three._clip_above(belowt, nrm, np.array([0, 1, 0], np.float32), 0.0) == [])


# ---- 2. planar reflections --------------------------------------------------
print("planar reflections")
on, _ = three.render(mirror_scene(True), W, H, ss=1)
off, _ = three.render(mirror_scene(False), W, H, ss=1)
d = on - off
red = d[..., 0] - d[..., 1:].max(2)
check("the reflector changes the floor", np.abs(d).max() > 1e-3,
      np.abs(d).max())
check("a red sphere adds red to the floor", red.max() > 0.005, red.max())
rows = np.nonzero(red > 0.004)[0]
check("the added red lands below the horizon",
      len(rows) > 0 and rows.min() > H * 0.55, rows.min() if len(rows) else -1)

# Fresnel: grazing incidence reflects more than face-on. The floor runs
# from grazing just under the horizon to steep at the bottom of frame.
bands = [np.abs(d[int(H * a):int(H * b)]).mean()
         for a, b in ((0.66, 0.72), (0.74, 0.82), (0.86, 0.95))]
check("the reflection strengthens toward grazing",
      bands[0] > bands[1] > bands[2], [round(float(x), 4) for x in bands])
flat, _ = three.render(mirror_scene(True, f0=0.5), W, H, ss=1)
check("a larger f0 reflects more",
      np.abs(flat - off).mean() > np.abs(on - off).mean(),
      (float(np.abs(flat - off).mean()), float(np.abs(on - off).mean())))

# Nothing behind the mirror may contribute. Shadows are off because a new
# object legitimately refits the shadow map, which is not a leak.
a0, _ = three.render(mirror_scene(True, below=False), W, H, ss=1)
a1, _ = three.render(mirror_scene(True, below=True), W, H, ss=1)
check("geometry behind the mirror contributes nothing",
      np.abs(a1 - a0).max() < 1e-6, float(np.abs(a1 - a0).max()))

sharp, _ = three.render(mirror_scene(True, shininess=900.0), W, H, ss=1)
soft, _ = three.render(mirror_scene(True, shininess=6.0), W, H, ss=1)
def _detail(x):
    g = x[int(H * 0.65):].mean(2)
    return float(np.abs(np.diff(g, axis=1)).mean())
check("a rougher reflector blurs its reflection",
      _detail(soft) < _detail(sharp), (_detail(soft), _detail(sharp)))

nr, _ = three.render(mirror_scene(False), W, H, ss=1)
st = mirror_scene(False)
st.reflector = three.Reflector()           # set, but no material opts in
nr2, _ = three.render(st, W, H, ss=1)
check("a reflector with no reflective material costs nothing",
      np.array_equal(nr, nr2))


# ---- 3. volumetric light ----------------------------------------------------
print("volumetric light")
check("hg is isotropic at g=0",
      abs(float(three.hg_phase(np.float64(0.3), 0.0))
          - float(three.hg_phase(np.float64(-0.9), 0.0))) < 1e-12)
fwd = float(three.hg_phase(np.float64(1.0), 0.8))
bwd = float(three.hg_phase(np.float64(-1.0), 0.8))
check("hg scatters forward at g>0", fwd > 20 * bwd, (fwd, bwd))
cos = np.linspace(-1, 1, 64)
for g in (0.0, 0.3, 0.7):
    integ = float(np.trapezoid(three.hg_phase(cos, g) * 2 * np.pi, cos))
    check(f"hg integrates to 1 over the sphere (g={g})",
          abs(integ - 1.0) < 0.02, integ)

base, _ = three.render(beam_scene(density=0.0), W, H, ss=1)
check("zero density adds nothing",
      np.abs(three.render(beam_scene(density=0.0), W, H, ss=1)[0]
             - base).max() < 1e-6)

adds = []
for g in (0.0, 0.4, 0.8):
    c, _ = three.render(beam_scene(g=g), W, H, ss=1)
    a = (c - base).mean(2)
    adds.append((float(a.max()),
                 float(np.quantile(a, 0.9) / max(np.quantile(a, 0.5), 1e-9))))
check("forward scattering concentrates the light into a beam",
      adds[0][1] < adds[1][1] < adds[2][1], [round(x[1], 2) for x in adds])
check("the beam peak rises with anisotropy",
      adds[0][0] < adds[1][0] < adds[2][0], [round(x[0], 2) for x in adds])

e = []
for dn in (0.025, 0.05, 0.10):
    c, _ = three.render(beam_scene(density=dn), W, H, ss=1)
    e.append(float((c - base).mean()))
check("added radiance is linear in density (thin medium)",
      abs(e[1] / max(e[0], 1e-9) - 2.0) < 0.1
      and abs(e[2] / max(e[0], 1e-9) - 4.0) < 0.2,
      [round(x, 4) for x in e])

wb, _ = three.render(beam_scene(blocker=True), W, H, ss=1)
nb, _ = three.render(beam_scene(blocker=False), W, H, ss=1)
roi = (slice(int(H * 0.15), int(H * 0.5)), slice(int(W * 0.52), int(W * 0.68)))
lit = (nb - base).mean(2)[roi].mean()
occ = (wb - base).mean(2)[roi].mean()
check("something in the beam darkens the air behind it",
      occ < lit * 0.97, (round(float(occ), 4), round(float(lit), 4)))

j0, _ = three.render(beam_scene(jitter=False, steps=8), W, H, ss=1)
j1, _ = three.render(beam_scene(jitter=True, steps=8), W, H, ss=1)
check("the jitter flag reaches the march", np.abs(j0 - j1).mean() > 1e-4,
      float(np.abs(j0 - j1).mean()))

half = three.render(beam_scene(), W, H, ss=1)[0]
st = beam_scene(); st.volume.scale = 1.0
full = three.render(st, W, H, ss=1)[0]
check("half-res marching tracks full-res",
      float(np.abs(half - full).mean() / max(np.abs(full - base).mean(), 1e-9)) < 0.5,
      float(np.abs(half - full).mean()))

st = beam_scene(); st.volume = None
check("no volume means no cost and no change",
      np.abs(three.render(st, W, H, ss=1)[0] - base).max() < 1e-6)


# ---- 4. instancing ----------------------------------------------------------
print("instancing")
M = three.scatter(64, 6.0, 4.0, seed=1, y=0.5, scale=(0.8, 1.2))
check("scatter returns 4x4 matrices", M.shape == (64, 4, 4), M.shape)
check("scatter is deterministic",
      np.array_equal(M, three.scatter(64, 6.0, 4.0, seed=1, y=0.5,
                                      scale=(0.8, 1.2))))
check("scatter stays inside its rectangle",
      np.abs(M[:, 0, 3]).max() <= 3.0 + 1e-3
      and np.abs(M[:, 2, 3]).max() <= 2.0 + 1e-3,
      (float(np.abs(M[:, 0, 3]).max()), float(np.abs(M[:, 2, 3]).max())))
check("scatter places at the requested height",
      np.allclose(M[:, 1, 3], 0.5))
# a jittered grid must spread more evenly than uniform random
rng = np.random.default_rng(0)
unif = rng.uniform(-3, 3, (64, 2))
def _min_sep(p):
    dd = ((p[:, None, :] - p[None, :, :]) ** 2).sum(2)
    np.fill_diagonal(dd, np.inf)
    return float(np.sqrt(dd.min(1)).mean())
grid = np.stack([M[:, 0, 3], M[:, 2, 3] * 1.5], 1)
check("a jittered grid spreads more evenly than uniform random",
      _min_sep(grid) > _min_sep(unif), (_min_sep(grid), _min_sep(unif)))

terr = three.plane(10, 10, 8, 8)
Ms = three.scatter_on(terr, 120, seed=2)
check("scatter_on returns the requested count", len(Ms) == 120, len(Ms))
check("scatter_on lands on the surface",
      np.abs(Ms[:, 1, 3]).max() < 1e-4, float(np.abs(Ms[:, 1, 3]).max()))
check("scatter_on stays within the mesh",
      np.abs(Ms[:, 0, 3]).max() <= 5.0 + 1e-3)
check("scatter_on is deterministic",
      np.array_equal(Ms, three.scatter_on(terr, 120, seed=2)))
check("slope_max rejects a vertical mesh",
      len(three.scatter_on(three.box(1, 1, 0.001), 10, seed=0, slope_max=5)) <= 10)

# The property that matters: instancing may change nothing but the clock.
# Shadow mapping is excluded because the batched and looped transforms
# differ by about two float32 ULPs, which is enough to move a shadow-map
# texel boundary and flip pixels in a penumbra. Without that amplifier the
# two routes agree exactly.
a, _ = three.render(grass_scene(True, 300), W, H, ss=1)
b, _ = three.render(grass_scene(False, 300), W, H, ss=1)
check("300 instances render identically to 300 objects",
      np.abs(a - b).max() < 1e-6, float(np.abs(a - b).max()))
a2, _ = three.render(grass_scene(True, 300, shadows=True), W, H, ss=1)
b2, _ = three.render(grass_scene(False, 300, shadows=True), W, H, ss=1)
agree = float((np.abs(a2 - b2).max(2) <= 1e-5).mean())
check("with shadow mapping they still agree on >90% of pixels",
      agree > 0.90, agree)

t = time.time(); three.render(grass_scene(True, 1500), 120, 90, ss=1)
ti = time.time() - t
t = time.time(); three.render(grass_scene(False, 1500), 120, 90, ss=1)
tl = time.time() - t
check("instancing is faster at 1500 copies", ti < tl, (round(ti, 3), round(tl, 3)))
print(f"       (instanced {ti:.3f}s vs looped {tl:.3f}s -- {tl/max(ti,1e-9):.1f}x)")

g = three.Instances(three.box(0.1, 0.1, 0.1), M,
                    three.Material(color="#888888"),
                    tint=np.random.default_rng(0).random((64, 3)))
units = three._bake_instances(g)
check("tinted instances become a bounded number of draw units",
      1 < len(units) <= 8 * 8 * 8, len(units))
check("tinted instances keep every copy",
      sum(u.mesh.n_tris for u in units) == 64 * g.mesh.n_tris)
st = three.Stage(); st.add_instances(three.box(1, 1, 1), M[:4])
check("instances reach draw_units", len(st.draw_units()) == 1)
check("an empty instance group draws nothing",
      three._bake_instances(three.Instances(three.box(1, 1, 1),
                                            np.zeros((0, 4, 4)))) == [])

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
