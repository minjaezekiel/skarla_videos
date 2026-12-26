# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the procedural material library.

The library's claim is that a surface is more than a colour, and that the
difference is measurable. Three things have to hold or the claim is empty:

  * **enumerable and honest** -- the catalogue is complete and
    machine-readable, every material builds from its defaults alone, every
    choice of every choice-parameter builds, and the same seed gives
    bit-identical output, because a solver that cannot reproduce a surface
    cannot fit one;

  * **a full response** -- each material answers with albedo, roughness,
    metalness and a perturbed normal, and those channels genuinely vary
    across the surface. A material returning one roughness for every pixel
    is a colour with extra steps;

  * **actually shaded** -- the renderer honours all of it. This is the part
    that is easy to fake and the only part that matters: a roughness map
    nothing reads is a lie, so the tests below render spheres and measure
    the highlight rather than inspecting the arrays that produced it.

The last group also guards the three bugs this layer introduced: metals
rendering black for want of an environment term, a rust height field that
depended on how the frame was split into batches, and specular energy that
vanished as the highlight narrowed.

Run: python3 tests/test_materials.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import assets, materials, three

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:                                  # noqa: BLE001
        return False
    return False


def patch(k=600, spread=1.0):
    """A flat, upward-facing patch of k points, as a material sees it."""
    g = int(round(k ** 0.5))
    u, v = np.meshgrid(np.linspace(0, spread, g), np.linspace(0, spread, g))
    p = np.stack([u.ravel(), np.zeros(g * g), v.ravel()], 1).astype(np.float32)
    n = np.zeros_like(p)
    n[:, 1] = 1.0
    return p, n


def shot(mat, w=120, h=120, light=1.3, sky=False):
    """One sphere, one light, no post. Returns linear RGB."""
    st = three.Stage(
        camera=three.Camera(position=(0, 0.9, 2.0), target=(0, 0.45, 0),
                            fov=38.0),
        ambient="#5b6a86", ground="#2a2520", ambient_strength=0.42,
        background="#101216")
    if sky:
        st.set_sky(top="#2b4a78", horizon="#b9c9de", sun=(-0.55, 0.85, 0.45))
    st.add(three.uv_sphere(0.45, 64, 48), mat, three.translation(0, 0.45, 0))
    st.lights = [three.Light(direction=(-0.55, -0.85, -0.45),
                             color="#fff4e2", intensity=light)]
    return three.render(st, w, h, ss=1)[0]


print("\nthe catalogue")
P, N = patch()
cat = materials.catalog()
check("every material is in the catalogue",
      set(cat) == set(materials.REGISTRY) == set(materials.names()))
check("there are fourteen of them", len(cat) == 14, str(len(cat)))
check("every one documents itself",
      all(c["doc"] and c["tags"] for c in cat.values()))
check("every parameter documents itself",
      all(p.get("doc") for c in cat.values() for p in c["params"].values()))
check("every material builds from its defaults alone",
      all(materials.make(n) is not None for n in cat))
check("and evaluates to a Surface",
      all(isinstance(materials.make(n).surface(P, N), materials.Surface)
          for n in cat))

bad = []
for n, spec in materials.REGISTRY.items():
    for k, v in spec.params.items():
        for choice in v.choices:
            try:
                materials.make(n, **{k: choice}).surface(P[:60], N[:60])
            except Exception as e:                     # noqa: BLE001
                bad.append(f"{n}.{k}={choice}: {e}")
check("every choice of every choice-parameter builds", not bad,
      "; ".join(bad[:3]))

ends = []
for n, spec in materials.REGISTRY.items():
    for k, v in spec.params.items():
        if not v.numeric:
            continue
        for x in (v.lo, v.hi):
            try:
                materials.make(n, **{k: x}).surface(P[:60], N[:60])
            except Exception as e:                     # noqa: BLE001
                ends.append(f"{n}.{k}={x}: {e}")
check("and both ends of every numeric range", not ends, "; ".join(ends[:3]))

check("an unknown material is refused",
      raises(KeyError, lambda: materials.make("unobtainium")))
try:
    materials.make("x")
    _msg = ""
except KeyError as e:
    _msg = str(e)
check("and the error names what does exist", "wood" in _msg, _msg)
check("an unknown parameter is refused rather than ignored",
      raises(TypeError, lambda: materials.make("wood", colour="red")))
check("nonsense in a numeric parameter is clamped, not crashed",
      0.02 <= materials.make("wood", scale=-5.0).material_params["scale"]
      <= 2.0)
check("space() is in solve.fit's format",
      all(isinstance(v, tuple) and len(v) == 2 and v[0] < v[1]
          for v in materials.space("wood").values()))
check("and only offers parameters a solver can search",
      "species" not in materials.space("wood")
      and "scale" in materials.space("wood"))
check("describe() names the material and its range",
      "oak" in materials.describe("wood")
      and "0.02" in materials.describe("wood"))
check("tags partition the library",
      {"stone", "metal", "natural"} <= set(
          t for s in materials.REGISTRY.values() for t in s.tags))


print("\nthe surface response")
for n in materials.names():
    s = materials.make(n).surface(P, N)
    ok = (s.albedo.shape == (len(P), 3) and s.albedo.min() >= 0.0
          and s.albedo.max() <= 1.0)
    check(f"{n}: albedo is (K,3) inside 0..1", ok)
    check(f"{n}: roughness is (K,1) inside 0..1",
          s.roughness.shape == (len(P), 1)
          and 0.0 <= s.roughness.min() and s.roughness.max() <= 1.0)
    if s.metal is not None:
        check(f"{n}: metalness is (K,1) inside 0..1",
              s.metal.shape == (len(P), 1)
              and 0.0 <= s.metal.min() and s.metal.max() <= 1.0)
    if s.normal is not None:
        check(f"{n}: the perturbed normals are unit length",
              np.abs(np.linalg.norm(s.normal, axis=1) - 1.0).max() < 1e-4)

varies = {n: float(materials.make(n).surface(P, N).roughness.std())
          for n in materials.names()}
flat = [n for n, v in varies.items() if v < 1e-6 and n != "water"]
check("roughness genuinely varies across the surface", not flat,
      f"flat: {flat}")
check("and water is the exception, being uniformly smooth",
      varies["water"] < 1e-6 and
      float(materials.make("water").surface(P, N).roughness.mean()) < 0.12)
check("metal reports itself as metal",
      float(materials.make("metal").surface(P, N).metal.min()) == 1.0)
check("rust is metal in some places and not in others",
      (lambda m: m.min() < 0.05 and m.max() > 0.95)(
          materials.make("rust", coverage=0.5).surface(P, N).metal))
check("a dielectric does not claim to be metal",
      all(materials.make(n).surface(P, N).metal is None
          for n in ("wood", "marble", "fabric", "concrete")))


print("\nreproducibility")
for n in materials.names():
    a = materials.make(n, seed=7).surface(P, N)
    b = materials.make(n, seed=7).surface(P, N)
    check(f"{n} is bit-identical for the same seed",
          np.array_equal(a.albedo, b.albedo)
          and np.array_equal(a.roughness, b.roughness))
def fingerprint(surf):
    """The whole response, not just the colour.

    Water's pattern lives entirely in its normal -- its albedo is one tint
    -- so comparing colour alone would report that nothing had changed.
    """
    parts = [surf.albedo, surf.roughness]
    if surf.normal is not None:
        parts.append(surf.normal)
    if surf.metal is not None:
        parts.append(surf.metal)
    return np.concatenate(parts, 1)


seeded = [n for n in materials.names()
          if "seed" in materials.REGISTRY[n].params]
same = [n for n in seeded
        if np.array_equal(
            fingerprint(materials.make(n, seed=1).surface(P, N)),
            fingerprint(materials.make(n, seed=2).surface(P, N)))]
check("and a different seed gives a different surface", not same,
      f"unchanged: {same}")

scaled = []
for n in materials.names():
    sp = materials.REGISTRY[n].params
    if "scale" not in sp:
        continue
    a = fingerprint(materials.make(n, scale=sp["scale"].default).surface(P, N))
    b = fingerprint(
        materials.make(n, scale=sp["scale"].default * 3.0).surface(P, N))
    if np.allclose(a, b):
        scaled.append(n)
check("scale changes the size of the pattern", not scaled,
      f"unchanged: {scaled}")

check("a material is a pure function of position, not of batching",
      np.array_equal(
          materials.make("rust").surface(P, N).albedo[:100],
          materials.make("rust").surface(P[:100], N[:100]).albedo))
check("and so is its bump, which once averaged over the batch",
      np.allclose(
          materials.make("rust").surface(P, N).normal[:100],
          materials.make("rust").surface(P[:100], N[:100]).normal,
          atol=1e-6))


print("\nthe helpers")
u, v = np.meshgrid(np.linspace(0, 4, 60), np.linspace(0, 4, 60))
d, cid = materials.cells(u.ravel(), v.ravel(), seed=3, ids=True)
check("cell distance is never negative", d.min() >= 0.0)
check("and never larger than a couple of cells", d.max() < 2.0, f"{d.max():.3f}")
check("cell ids are in 0..1", 0.0 <= cid.min() and cid.max() <= 1.0)
check("a cell id takes few distinct values, being constant per cell",
      len(np.unique(np.round(cid, 5))) < d.size / 8,
      f"{len(np.unique(np.round(cid, 5)))} of {d.size}")
check("cells are deterministic",
      np.array_equal(materials.cells(u.ravel(), v.ravel(), seed=3), d))
check("a different seed scatters them differently",
      not np.array_equal(materials.cells(u.ravel(), v.ravel(), seed=4), d))

flat_n = np.zeros((len(P), 3), np.float32); flat_n[:, 1] = 1.0
check("bump at zero strength returns the normal untouched",
      np.array_equal(materials.bump(P, flat_n, lambda q: q[:, 0], 0.0),
                     flat_n))
tilted = materials.bump(P, flat_n, lambda q: q[:, 0] * 0.3, 1.0)
check("bump tilts away from an uphill gradient",
      tilted[:, 0].mean() < -0.1 and tilted[:, 1].min() > 0.0)
check("and returns unit normals",
      np.abs(np.linalg.norm(tilted, axis=1) - 1.0).max() < 1e-5)
check("a flat field leaves the normal alone",
      np.abs(materials.bump(P, flat_n, lambda q: np.zeros(len(q)), 1.0)
             - flat_n).max() < 1e-6)

tri = materials.triplanar(P, flat_n, lambda a, b: a * 0.0 + 1.0)
check("triplanar weights sum to one, so a constant stays constant",
      np.abs(tri - 1.0).max() < 1e-5, f"{np.abs(tri - 1.0).max():.2e}")
tri3 = materials.triplanar(P, flat_n,
                           lambda a, b: np.stack([a, b, a * 0 + 1], 1))
check("and it carries multi-channel patterns through",
      tri3.shape == (len(P), 3))


print("\nthe renderer honours it")
# Roughness. A polished surface puts the same energy into a smaller spot,
# so the peak rises sharply and the lit area shrinks. If the renderer were
# ignoring the roughness map, these three would be identical.
peaks, areas = [], []
for r in (0.03, 0.30, 0.90):
    im = shot(materials.make("metal", alloy="chrome", finish="polished",
                             rough=r, relief=0.0))
    lum = im.mean(2)
    peaks.append(float(lum.max()))
    areas.append(float((lum > lum.mean() + 3 * lum.std()).mean()))
check("a polished surface has a far brighter highlight than a rough one",
      peaks[0] > peaks[1] * 4 > peaks[2] * 16,
      " ".join(f"{x:.2f}" for x in peaks))
check("and a far smaller one",
      areas[0] < areas[1] < areas[2],
      " ".join(f"{x:.4f}" for x in areas))
check("roughness is read per pixel, not per material",
      not np.allclose(shot(materials.make("rust", coverage=0.5)),
                      shot(materials.make("rust", coverage=0.0))))

# Metalness. Same grey, same roughness: only the metal flag differs.
diel = shot(materials.make("plastic", tone="#b8bcc0", gloss=0.22, peel=0.0))
met = shot(materials.make("metal", alloy="steel", finish="polished",
                          rough=0.22, relief=0.0))
check("a metal and a dielectric of the same grey do not render alike",
      float(np.abs(diel - met).mean()) > 0.05,
      f"{float(np.abs(diel - met).mean()):.4f}")
check("a metal is not black, which is what it is without an environment",
      float(shot(materials.make("metal", alloy="gold"), sky=True).mean())
      > 0.08,
      f"{float(shot(materials.make('metal', alloy='gold'), sky=True).mean()):.4f}")
check("and a metal reflects the sky it is standing under",
      not np.allclose(shot(materials.make("metal", alloy="chrome",
                                          finish="polished"), sky=True),
                      shot(materials.make("metal", alloy="chrome",
                                          finish="polished"), sky=False)))
check("a gold and a steel ball differ in colour, not just brightness",
      (lambda a, b: abs(float((a[..., 0] / np.maximum(a[..., 2], 1e-6)).mean()
                              - (b[..., 0] / np.maximum(b[..., 2], 1e-6)).mean()))
       > 0.3)(shot(materials.make("metal", alloy="gold"), sky=True),
              shot(materials.make("metal", alloy="steel"), sky=True)))

# Relief. The albedo is held fixed and only the normal moves.
rel0 = shot(materials.make("leather", relief=0.0))
rel2 = shot(materials.make("leather", relief=2.0))
check("surface relief changes the shading on its own",
      float(np.abs(rel0 - rel2).mean()) > 0.005,
      f"{float(np.abs(rel0 - rel2).mean()):.5f}")
check("and relief=0 really is flat, not merely subtle",
      np.abs(np.degrees(np.arccos(np.clip(
          (materials.make("leather", relief=0.0).surface(P, N).normal
           * N).sum(1), -1, 1)))).max() < 1e-3)

# The old path must be untouched: a plain material has no surface at all.
check("a plain Material carries no surface, so the old path is unchanged",
      three.Material(color="#ff0000").surface is None)
plain = shot(three.Material(color="#8899aa", specular=0.3, shininess=40))
check("and still renders",
      np.isfinite(plain).all() and plain.max() > 0.05)
check("every material renders without a NaN",
      all(np.isfinite(shot(materials.make(n), w=48, h=48)).all()
          for n in materials.names()))


print("\non real geometry")
a = assets.make("crate", seed=1)
before = [p.material for p in a.parts]
materials.apply(a, "wood", species="walnut")
check("apply() replaces every part's material",
      all(p.material.surface is not None for p in a.parts))
check("and keeps the parts themselves",
      len(a.parts) == len(before) and a.n_tris > 0)
check("and records what it applied",
      all(p.material.material_name == "wood" for p in a.parts))
b = assets.make("crate", seed=1)
materials.apply(b, "wood", parts=[0])
check("parts= applies to only the parts you name",
      len(b.parts) > 1 and b.parts[0].material.surface is not None
      and all(q.material.surface is None for q in b.parts[1:]))
c = assets.make("crate", seed=1)
materials.apply(c, "plastic", tint=True)
check("tint=True keeps each part's own colour as a stain",
      c.parts[0].material.color == before[0].color)
check("an unknown material is refused at apply time",
      raises(KeyError, lambda: materials.apply(assets.make("crate"), "nope")))

img = materials.preview("wood", 64, 64, ss=1)
check("preview renders at the size asked for", img.size == (64, 64))
sh = materials.sheet(only=["wood", "marble"], cell=48, cols=2, ss=1)
check("a sheet lays out the materials it was given", sh.size == (96, 48 + 20))
check("an empty selection is refused rather than drawn",
      raises(ValueError, lambda: materials.sheet(tag="nonexistent")))

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
