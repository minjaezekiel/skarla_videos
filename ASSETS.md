# Assets

*`skarla/assets/` — compose a scene instead of authoring every polygon.
`skarla/meshio.py` — and import the geometry you cannot derive.*

This is the layer that makes "an agent writes a video" a sentence rather than
a thousand lines. Everything below it renders geometry; nothing below it knows
*what a tree is*. A model asked to put a pine on a hillside either invents a
few hundred vertices — slowly, and wrongly — or it asks for a pine and spends
its tokens on the shot.

```python
from skarla import assets, three

stage = three.Stage()
ground = assets.make("ground", size=60.0, relief=1.4, seed=4)
ground.place(stage)

pine = assets.make("tree", height=6.0, species="pine", seed=3)
pine.place(stage, at=ground.on(2.0, -8.0), facing=30.0)
```

---

## Three properties, each tested

**Enumerable.** `catalog()` is a complete machine-readable manifest: every
asset, every parameter, its default, its range and its units. A model asks
what exists before inventing it. Everything in the manifest builds from its
defaults alone, and nothing outside it can be built.

```
$ skarla assets
  barrel        A barrel: bulged staves with two hoops
  bench         A slatted bench with legs, facing +Z
  building      A rectangular block with windows laid out by storey
  ...
  camera moves: crane, dolly, handheld, orbit, push_in, static
```

**Honest.** A parameter called `height` *is* the height. Assets stand on
y=0. The same seed gives byte-identical geometry — without that the solver
cannot search them and the critic cannot compare two renders.

**Fittable.** `space(name)` returns exactly the `{param: (lo, hi)}` dict
`solve.fit` consumes, so asset parameters are **recoverable from a
reference** rather than guessed. This is the provenance answer to diffusion:
the shape comes from measurement.

Fitting a pine to a render of a known tree, 360 renders at 128×128:

| parameter | truth | recovered | error (of range) |
|---|---|---|---|
| height | 7.40 | 7.49 | **0.3%** |
| lean | −11.00 | −10.94 | **0.2%** |
| spread | 1.45 | 1.41 | 2.1% |
| branches | 7.00 | 7.25 | 3.6% |
| trunk | 1.90 | 0.55 | **49.9%** |

Pixel error fell from 0.0590 to 0.0015. The `trunk` failure is the most
useful row in the table: on a pine the trunk is hidden behind the foliage, so
it is *unobservable*, and the solver correctly refuses to pretend otherwise.
Re-run on a bare `dead` tree, where the trunk is visible, and it recovers to
7.7%. **The method recovers what is in the picture and nothing else**, which
is the property you want from something claiming provenance.

## The catalogue

| asset | tags | notes |
|---|---|---|
| `ground` | environment | flat or rolling; `on(x, z)` gives the surface height |
| `tree` | flora | pine / oak / palm / dead — each a different *construction* |
| `bush`, `rock` | flora | noise-displaced, seeded |
| `building` | built | windows are recessed geometry, not a texture |
| `wall`, `fence`, `road`, `streetlight` | built | runs and repeats |
| `crate`, `barrel`, `bench`, `lamp` | prop | set dressing |
| `figure` | character | parametric human — **see the limits below** |

Camera moves are the other half of composing a shot, and the half a language
model is worst at inventing: `orbit`, `dolly`, `crane`, `push_in`,
`handheld`, `static`. A move is `fn(t) -> three.Camera` over `0..1`.

```python
from skarla.assets import moves
stage.camera = moves.camera_at("crane", 0.4, radius=12.0, low=1.5, high=5.0)
```

`dolly` and `push_in` will not drive the camera through the thing they are
looking at, which is the failure mode of every hand-written dolly.

## Standing on things

On rolling ground, placing anything at y=0 either buries it or floats it, and
an agent cannot see which. `surface_y(x, z)` casts a ray down through the
asset's own triangles:

```python
tree.place(stage, at=ground.on(12.0, -4.0))
```

It is not special-cased to terrain — `rock.surface_y(0, 0)` agrees with that
rock's own `top` anchor to within 1e-6, so you can stand a figure on a boulder.

## Anchors

Every asset reports named points that move with it, so putting a lamp on a
post or a figure's gaze at the camera is a lookup, not arithmetic:

```python
light.position = post.anchor("lamp", at=(3, 0, -5), facing=90)
```

## The figure, and its honest limit

The figure is **parametric and stylised**. It has a head with eyes, nose,
mouth and ears, hands with four fingers and a thumb, feet with toes, and a
ball at every joint. Every joint angle is a parameter with a range, so a pose
is fittable. `height` means *standing* height in every pose, so a seated
figure is correctly shorter rather than being a giant who happens to be
sitting. `detail="block"` drops to 2,528 triangles for crowds and distance.

**It does not look like a real person, and it will not.** This is a limit of
the method, not of the tuning:

* eyelids, lips, teeth, nostrils and eyelashes are modelled features, not
  blend radii;
* hair is a curve system of tens of thousands of strands with its own
  shading model — a subsystem in its own right;
* skin needs subsurface scattering, not the Blinn-Phong in `three.py`;
* a believable head is days of sculpting with continuous visual feedback, or
  it comes from a scan.

Procedural humans converge on *stylised*, however long you push them. Use the
figure for crowds, blocking, silhouettes, previsualisation and animation
tests. For a real person there are two honest routes, and both already exist
in this repository:

1. **Import real geometry** — below.
2. **Drive it from your own camera** — [AVATAR.md](AVATAR.md),
   [PUPPET.md](PUPPET.md), [IMAGE2MOTION.md](IMAGE2MOTION.md). Likeness comes
   from a photograph of the person, which is the only place likeness has ever
   come from.

---

# Importing geometry

`meshio.load()` reads **OBJ** (with MTL), **glTF 2.0** and **GLB**, and
returns an ordinary `Asset` — so it places, anchors, collides, measures and
renders exactly like a built-in one.

```python
from skarla import meshio

model = meshio.load("refs/person.obj", height=1.78)
model.place(stage, at=(0, 0, -4), facing=25)
print(model.summary())
```

Round-tripping this repository's own figure through OBJ, as a check that
what goes out comes back:

```
$ skarla mesh out/figure.obj --height 1.78
  source       figure.obj
  parts        1
  triangles    31844
  vertices     95532
  size         [0.5926, 1.78, 0.2689]
  min_y        0.0
  materials    ['#cccccc']
  anchors      base, centre, front, top
```

| argument | why it exists |
|---|---|
| `height` | exported models arrive in centimetres, inches or arbitrary units; a person 175 units tall will not light or collide against a 5-metre tree |
| `up="Z"` | Blender and most CAD are Z-up |
| `ground`, `centre` | stand it on y=0 and centre it, so it composes like every other asset |
| `flip_z` | for files authored facing away |

The importer is deliberately forgiving — quads and n-gons are triangulated,
missing normals computed, negative and relative OBJ indices resolved, unknown
material keys ignored, a file with no materials still loads. Geometry you did
not author is the whole point, and refusing it on a technicality helps nobody.
Corrupt containers and unsupported formats *are* refused, with the reason.

Nothing is uploaded. These are local files read with the standard library.

`save_obj()` writes geometry back out, so a composed scene can leave.

## Polygonisation: `sdf.mesh()`

The bridge between the toolkit's two halves. Raymarching an SDF is how you
*look* at one; `sdf.mesh()` is how you hand it to the rasteriser, the shadow
pass, the collision code and everything else that speaks triangles.

```python
from skarla import sdf
m = sdf.mesh(sdf.smooth_union(a, b, k=0.2), bounds=((-2,-2,-2), (2,2,2)),
             resolution=96)
```

It matters most for organic form. Assembling a face from separate overlapping
ellipsoids cannot work — two independent meshes have no way to blend, so every
intersection is a hard seam and the result reads as a pile of eggs.
`smooth_union` blends in the field, before there is any geometry to seam.

The method is **surface nets**: one vertex per cell that straddles the
surface, placed at the mean of the zero crossings on that cell's edges, then a
quad across every grid edge that changes sign. Marching cubes needs a 256-case
table to say the same thing; this needs none, is watertight and manifold by
construction, and vectorises — the whole grid is one call to the field.

Verified against closed-form volumes, which is the only test that catches
inside-out winding (a reversed mesh looks plausible and has negative volume):

| field | resolution | volume | exact | error |
|---|---|---|---|---|
| sphere r=1 | 32 | 4.1574 | 4.1888 | 0.8% |
| sphere r=1 | 64 | 4.1809 | 4.1888 | 0.2% |
| sphere r=1 | 128 | 4.1868 | 4.1888 | 0.0% |
| box 2×2×2 | 64 | 7.9562 | 8.0000 | 0.5% |
| torus | 80 | 1.7658 | 1.7765 | 0.6% |

Cost is O(n³) samples: resolution 96 is already 912,673 evaluations of the
field. Raise it only where you can see it.

## Agent tools

| tool | what it is for |
|---|---|
| `asset_catalog` | the manifest; call it **before** authoring geometry |
| `preview_asset` | see what a name means, as one render or a contact sheet |
| `import_mesh` | load a real model from disk |
| `render_scene_assets` | render a scene from a list of placements |

```json
{"placements": [
   {"asset": "ground", "params": {"size": 60, "relief": 1.2, "seed": 4}},
   {"asset": "tree", "at": [-7, 0, -9], "on_ground": true,
    "params": {"height": 7, "species": "pine", "seed": 1}},
   {"model": "refs/person.obj", "at": [1, 0, -4], "facing": 200,
    "params": {"height": 1.78}, "on_ground": true}],
 "camera": {"move": "crane", "t": 0.4, "radius": 12, "low": 1.5, "high": 4.5}}
```

## Adding an asset

```python
from skarla.assets import Asset, P, Part, asset, ground_it, mat, tapered

@asset("bollard", "A short post, for keeping cars off a pavement.",
       anchors=("base", "top"), tags=("built", "urban"),
       height=P(0.9, 0.3, 2.0, "metres"),
       colour=P("#4a4d52", doc="post colour"))
def bollard(height, colour):
    parts = ground_it([Part(tapered(0.09, 0.07, height, 12), mat(colour))])
    return Asset("bollard", parts, {},
                 {"base": (0, 0, 0), "top": (0, height, 0)})
```

Declaring a range is not validation for its own sake — it is the search space
the solver explores, so it should describe where the asset stays a believable
example of itself, not merely where it avoids crashing.

## Tests

`tests/test_assets.py` — 184 checks: the manifest's completeness, every asset
building from defaults, grounding and bounds and anchors, `height` meaning
height in every pose and detail level, byte-identical determinism per seed,
clamping of out-of-range and nonsense parameters, placement and terrain
queries, closed-form volumes for `tapered`, `capsule` and the polygoniser,
every camera move's purity and travel, and the importer against OBJ, MTL,
glTF and GLB files built byte by byte inside the test.

```
python3 tests/test_assets.py
```
