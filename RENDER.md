# RENDER.md — the 3D rasteriser

`skarla/three.py` is a software 3D renderer: a z-buffered triangle rasteriser
with per-pixel shading, near-plane clipping, perspective-correct interpolation,
backface culling, shadow maps, a procedural sky, and a depth buffer the post
chain reuses. No GPU, no dependency beyond NumPy.

Three features were missing from it, and this document was written as their
specification. **All three are now built and tested** (`tests/test_three_fx.py`,
47 assertions). What follows is what each one does, how it works, and — kept
deliberately — where the measured behaviour differed from what the spec
predicted, because two of those differences are worth knowing about.

---

## 1. Planar reflections

### The gap it closed

`_shade` computed a mirror direction and sampled `sky_color` along it, so a
reflective surface reflected **the sky and nothing else** — never the
goalposts, never a figure standing on it. On a dry scene that is an acceptable
cheat, because the sky is most of what a car roof reflects. On a wet scene it
is the whole thing: a rain-soaked pitch is a half-silvered mirror, and what
makes it read as wet is seeing the white goal frame smeared vertically beneath
it.

### How it works

The camera is mirrored through the reflector plane, the scene is rendered a
second time from there, and the reflector samples that buffer **at the same
screen position**. That identity — a point on the mirror plane projects to the
same pixel in both cameras, because the mirror fixes it — is why this is a
second render rather than a ray trace.

```python
stage.set_reflector(normal=(0, 1, 0), offset=0.0, scale=0.6, f0=0.03)
stage.add(three.plane(40, 40), material=three.Material(
    color="#10180e", specular=0.5, shininess=400.0, reflective=True))
```

Four details carry the result:

**The reflector is excluded from its own pass.** This was the one real bug in
the first implementation and it is worth stating plainly, because the symptom
is baffling: the mirrored camera sits on the far side of the plane looking back
through it, so leaving the reflector in means the reflector occludes the entire
scene and the buffer comes back as a flat sheet of floor. Measured: zero red
pixels from a bright red sphere directly above the mirror.

**An oblique clip drops everything behind the plane.** `_clip_above` clips
world-space triangles to `dot(n,p)+offset >= 0`. Without it, geometry under the
floor is reflected into view. Verified exactly: with shadows disabled, adding a
2×2×2 emissive box three units below the plane changes the final image by
**0.00000**.

**Fresnel, via Schlick.** `F = f0 + (1-f0)(1-cos)^5` with `f0 ≈ 0.02–0.04` for
water. This is what sells it and the thing most often skipped. Measured mean
added radiance across the floor, near to far:

| floor band | grazing? | added radiance |
|---|---|---|
| rows 205–219 | steep, close | 0.0276 |
| rows 180–200 | | 0.0423 |
| rows 160–175 | | 0.0809 |
| rows 145–158 | grazing, far | 0.1158 |

A 4.2× rise toward grazing, monotonic. A flat blend throws that away and the
reflection reads as a decal.

**Roughness blurs the buffer**, cached per radius per frame, since every pixel
of one material shares a radius.

### Cost

One extra geometry pass at `scale**2` the pixels, plus one separable box blur.
At `scale=0.5` that is about +25% of a render. It costs nothing at all unless
`stage.reflector` is set *and* some visible material has `reflective=True`.

---

## 2. Volumetric light

### The gap it closed

`post.fog` is depth-based attenuation with no scattering — its own docstring
says so. It cannot produce a visible shaft through rain, a halo around a lamp,
or the dark gap in a beam where a body blocks it. For a floodlit rainy pitch
the beams are the subject, not a garnish.

### How it works

Ray-marched single scattering, evaluated against the shadow map that already
exists:

```python
stage.set_volume(density=0.05, g=0.76, steps=32, scale=0.5)
```

**The shadow map is the occlusion oracle, unchanged.** Nothing in
`_shadow_factor` requires its query point to lie on a surface, so handing it a
point in mid-air answers "is this piece of air lit?". That is where the dark
wedge behind a body in a floodlight comes from, and it needed no new data
structure. Measured: air behind a blocker reads 12–63% darker than air beside
it, depending on light type.

**Henyey–Greenstein is what makes a beam a beam.** Isotropic scattering gives a
flat glow no matter how density is tuned. Measured, as `g` rises:

| g | beam peak | p90/p50 radiance |
|---|---|---|
| 0.00 | 2.47 | 2.01 |
| 0.30 | 3.70 | 2.37 |
| 0.60 | 8.37 | 3.66 |
| 0.85 | 35.27 | 15.61 |

Both columns rise monotonically: the light concentrates into a beam rather than
merely getting brighter.

**Density is linear in the thin-medium limit**, as it should be — measured
added radiance 1.77 / 3.54 / 7.08 for density 0.025 / 0.05 / 0.10, which is
exactly 1× / 2× / 4×.

**It is added in linear light before tonemap**, so bloom picks the beam up and
ACES rolls it off. Added after the sRGB encode it reads as pasted on.

### Where the spec was wrong

The spec asserted that blue-noise jittered step offsets would be strictly
better than uniform ones. Measured against a 64-step reference at 8 steps:

| | error vs 64 steps |
|---|---|
| jittered, 8 steps | 0.0788 |
| **unjittered, 8 steps** | **0.0525** |

Unjittered is *numerically closer*. That is not a surprise once stated:
midpoint sampling is a deterministic quadrature rule and converges faster on a
smooth integrand, while jitter trades bias for variance. The case for jitter is
perceptual — structured banding is more objectionable than unstructured noise —
not numerical, and the spec should not have claimed otherwise. It remains the
default on that perceptual ground, and `jitter=False` is there for anyone who
wants the lower error.

---

## 3. Procedural instancing

### The gap it closed

`Stage.add` cost a Python dispatch and a separate transform per object. Fine
for sixty, ruinous for six thousand — and a football ground wants grass tufts,
a crowd, and stadium seats.

### How it works

```python
M = three.scatter(4000, 20.0, 20.0, seed=7, scale=(0.8, 1.3))
stage.add_instances(three.box(0.05, 0.45, 0.05), M, material=grass)

M2 = three.scatter_on(terrain, 20000, seed=7, slope_max=30)   # area-weighted
```

All N copies are transformed in one `einsum` and welded into a single mesh, so
the rasteriser sees one big draw unit instead of N small ones and needs to know
nothing about instancing. `scatter` uses a **jittered grid, not uniform
random**, because uniform random clumps and clumping in a grass field reads as
bald patches — tested, and the jittered grid has a larger mean
nearest-neighbour separation. `scatter_on` samples triangles **weighted by
area**, which is the difference between grass that follows terrain and grass
that pools wherever the mesh happens to be dense.

Per-instance tint is **quantised into buckets** (8 by default) rather than
carried per vertex, because the rasteriser interpolates positions and normals
but has no vertex-colour channel. Eight buckets is enough that a field stops
looking like wallpaper, at eight draw units instead of six thousand.

Measured: 2.0–2.6× faster at 300–1500 copies, and 4000 instanced blades render
in 0.34 s where the looped equivalent is unusable.

### Where the spec was wrong

The spec demanded that instanced and looped renders be **bit-identical**. They
are — but only with shadow mapping off:

| | max difference | differing pixels |
|---|---|---|
| 400 instances, no shadows | 5.96e-08 | **0** |
| 400 instances, shadows on | 3.16e-01 | 2039 |

The cause is not a bug. A batched transform and a looped one differ by about
two float32 ULPs (measured 2.4e-07), every differing pixel has *identical
depth*, and the shadow map's binary test amplifies those ULPs into flipped
penumbra pixels. Snapping the shadow map's texel grid was tried as a fix and
**measured no improvement** (0.01404 → 0.01402 flicker, 0.1%), so it was not
kept. The test now asserts exact identity without shadows and >90% agreement
with them.

---

## What is still not here

- **No GGX.** The metallic-roughness inputs are real, but the core is
  Blinn-Phong with `roughness → exp2(1 + 10(1-rough))`. No microfacet
  distribution, no energy-conserving geometry term, no split-sum IBL.
- **Reflections are planar only.** One plane per stage, no curved or
  screen-space reflections, and a mirror cannot see another mirror.
- **Single scattering only.** No multiple scattering, so a thick medium will
  look thinner than it should.
- **No SSAO.** Contact shadows come from the shadow map or not at all.
