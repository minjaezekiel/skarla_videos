# Materials

*`skarla/materials.py` — what a surface is made of, as arithmetic.*

This is the layer that replaces a diffusion model's *material* knowledge, as
distinct from its compositional knowledge. A model that can place a chair
still has to answer what the chair is made of, and "oak" is not a colour. It
is a ring structure, a grain direction, a gloss that differs between early
and late wood, and a relief you only see at a grazing angle.

```python
from skarla import materials, three

mat = materials.make("wood", species="oak", scale=0.4, seed=3)
three.Mesh(verts, faces, material=mat)
```

Fourteen materials: **wood, marble, granite, concrete, brick, tile, metal,
rust, fabric, leather, foliage, sand, water, plastic.**

```bash
skarla materials                      # the list
skarla materials metal                # one, in detail
skarla materials --preview sheet.png  # see all fourteen
```

---

## Colour is the small part

A material here returns a `Surface`, not an RGB value:

| channel | what it is | why it is not optional |
|---|---|---|
| `albedo` | (K,3) colour | the part everyone remembers |
| `roughness` | (K,1), 0 mirror to 1 chalk | **this is what makes wood look like wood and not like a photograph of wood printed on plastic** |
| `metal` | (K,1), 1 means metal | a metal has no diffuse and tints its reflection; without it, brass is a brass-coloured plastic |
| `normal` | (K,3), perturbed | the relief you read at a grazing angle, before any geometry changes |

Before this module the renderer had one `shininess` and one `specular` per
*material*, so gloss could not vary across a surface. That is the single
reason CG surfaces look painted: in the real world the latewood band in an
oak plank takes a better polish than the soft early wood beside it, the
crown of a thread in a woven cloth is shinier than the valley between
threads, and the grout between tiles is not glazed at all. All three of
those are now the material's to say, and the shader reads them per pixel.

---

## No UVs, anywhere

Every material is a function of **world position and surface normal**. There
is nothing to unwrap, no seam to hide, no pole, and no texture resolution. A
plank cut from the field and a plank twice the size are cut from the same
wood, and a material applies unchanged to imported geometry that has no UVs
at all.

Two helpers make that work, and both are public:

**`triplanar(p, n, fn)`** — brick courses and a woven cloth are flat
patterns and geometry is not. Three axis-aligned projections are blended by
how far the normal faces each axis. Three evaluations, no seam.

**`bump(p, n, height, strength)`** — perturbs a normal by the slope of a
height field with no tangent data. The field is evaluated at the point and a
step along each of two tangents; the difference *is* the surface gradient.
At `strength=0` the normal comes back bit-identical; at 2 the materials here
tilt it by 18–27° on average.

**`cells(u, v, ids=True)`** — distance to the nearest of one scattered point
per cell, and which cell won. Leather, granite and a canopy are cellular,
and layered noise cannot produce a cell: fBm has no notion of a boundary
between two neighbours, which is exactly what those surfaces are made of.
Granite built by quantising a grid is a checkerboard; built by blending, it
is marble. The cell has to be the unit of the colour because the crystal is
the unit of the rock.

---

## Three things the renderer had to learn

Adding the maps was the easy half. A roughness map nothing reads is a lie,
so `three._shade` grew three terms. All three are behind `mat.surface is not
None`, so a material without one takes the old path exactly as before.

### Roughness becomes the highlight

```python
shin = np.exp2(1.0 + 10.0 * (1.0 - rough))     # 2048 at mirror, 2 at chalk
spec = ndh ** shin * spec_amt * (shin + 8.0) / 8.0
```

Bounded at both ends on purpose: an unbounded exponent gives a highlight
narrower than a pixel, which aliases into sparkle rather than reading as
polish. The `(shin + 8) / 8` is energy normalisation, and it is not
cosmetic — narrowing the lobe without brightening it would make a polished
surface *darker* than a rough one, which is backwards. The energy goes into
a smaller spot; it does not go away.

Measured on a chrome sphere, highlight peak and area against roughness:

| roughness | peak | share of frame lit |
|---|---|---|
| 0.03 | 214.4 | 0.13% |
| 0.30 | 36.6 | 0.58% |
| 0.90 | 1.8 | 3.30% |

### Metals get an environment, or they render black

A metal has no diffuse. Suppressing it is correct and, on its own, makes
every metal charcoal: what you see in brass *is* the room, tinted by the
brass. So the reflection direction is sampled against the stage's sky when
one is set, and against the hemisphere otherwise:

```python
refl = normalize(2 * (n · v) * n - v)
env  = sky_color(stage, refl) if stage.sky else hemisphere(refl)
out += env * spec_tint * f0 * (1 - rough * 0.65)
```

This term is deliberately **not** scaled by `ambient_strength`. That
constant stands in for cosine-weighted irradiance, which is the right
quantity for a diffuse surface and the wrong one for a mirror. A mirror
reflects radiance — it reflects whatever the sky actually is.

`f0` is 0.04 for a dielectric and 1.0 for a metal, so the same line gives a
plastic its faint sky sheen and a chrome ball its whole appearance.

### Metalness splits the response

```python
diffuse   = 1 - metal
spec_tint = (1 - metal) + metal * albedo
```

`rust` is the material that needs this and the reason the channel is not a
per-material flag: where the oxide is, the metal has **stopped being
metal**, so the specular stops being tinted and the diffuse comes back. One
roughness map cannot say that. Its metalness runs the full 0 to 1 across a
single surface.

---

## Enumerable, like the assets

```python
>>> materials.catalog()["wood"]["params"]["species"]
{'default': 'oak', 'choices': ['oak','pine','walnut','mahogany','ash','ebony'],
 'doc': 'which timber'}

>>> materials.space("wood")        # solve.fit's format
{'scale': (0.02, 2.0), 'rings': (1.0, 40.0), 'wobble': (0.0, 1.5), ...}
```

Every parameter carries a default, a range in real units and a line of
documentation. The ranges are the ones over which the material still looks
like itself, which is also the space the solver searches — so a material can
be *fitted to a reference photograph* the same way an asset is.

Tested: every material builds from its defaults alone, every choice of every
choice-parameter builds, both ends of every numeric range build, and the
same seed gives bit-identical output.

---

## Applying one to an asset

```python
a = assets.make("barrel")
materials.apply(a, "rust", coverage=0.7)
```

`parts=` selects by index, because a trunk is bark and a crown is foliage
and giving both the same surface is how a composed scene gives itself away.
`tint=True` keeps each part's own colour as a stain over the material;
without it the material's own colours win, which is almost always right.

Through the agent tools:

```json
{"asset": "barrel", "at": [1.6, 0, -3.4],
 "material": {"name": "rust", "coverage": 0.7}}
```

---

## Notes on particular materials

**water** takes a `phase` parameter: advance it with time and the wave
trains travel. Its albedo is one flat tint on purpose — all of water's
appearance is in the normal and the near-zero roughness, which is why it is
the one material whose pattern does not show up in its colour at all.

**fabric** defaults to a 6 mm thread pitch. A real thread is nearer 2 mm,
which is physically right and aliases into moiré on anything but a close-up;
the parameter goes down to 0.2 mm when you are close enough to want it.

**foliage** is a canopy material, not a botanical illustration. At any
distance you would render a tree, a leaf is a few pixels, and what reads is
the clumping and the variation between leaves — not venation.

**plastic** is the honest control case. It is deliberately near-uniform:
reach for it when something *should* look moulded, and compare against it
when asking whether another material is doing any work.

**wood** on a floor shows end grain, because the default trunk axis is `y`
and a horizontal plane cuts across the rings. That is correct for a slice
through a log; set `axis` to `x` or `z` for flat-sawn boards.
