# Signed distance fields

*`skarla/sdf.py` — procedural **structure**, not just procedural texture.*

Noise and trigonometry are a vocabulary of fields: clouds, terrain, marble,
water, plasma. They give a surface a look. What they cannot give you is a
subject, because noise has no notion of a part, a joint or a silhouette. No
stack of sine waves produces an astronaut.

A signed distance field does. It is a function from a point to how far that
point is from the nearest surface — negative inside, zero on the skin,
positive outside. From that one float you get, with no mesh, no triangles and
no UV map:

- **structure**, by combining primitives with exact booleans;
- **normals**, by taking the gradient;
- **rendering**, by sphere tracing;
- **collision**, from the identical quantity.

That last point is worth stating plainly, because it is the same algorithm
twice. Sphere tracing advances a ray by the largest step that provably cannot
pass through a surface. Conservative advancement in [`CONSTRAIN.md`](CONSTRAIN.md)
advances a *body* by the largest step that provably cannot pass through an
obstacle. They are one idea, and an SDF is the oracle both of them want — so
the renderer and the physics need no adapter between them.

## A subject from a dozen equations

```python
from skarla import sdf

helmet = sdf.translate(sdf.sphere(0.30), (0, 1.62, 0))
visor  = sdf.translate(sdf.sphere(0.26), (0, 1.60, 0.20))
head   = sdf.smooth_subtract(helmet, visor, k=0.03)
torso  = sdf.translate(sdf.rounded_box((0.52, 0.72, 0.34), 0.14), (0, 1.08, 0))
arm    = sdf.mirror(sdf.capsule((0.30, 1.32, 0), (0.46, 0.98, 0.06), 0.105), axis=0)

figure = sdf.smooth_union(sdf.union(torso, head), arm, k=0.085)
img = sdf.render(figure, width=480, height=270)
```

`mirror` builds one arm and gets both. `smooth_union` grows a fillet across
every seam, which is what separates a figure from a pile of clipped tubes —
flesh, fabric and cast metal all meet that way, and a hard boolean never does.

Primitives work in **any dimension**: `sphere` is a circle in 2D and a ball in
3D, so the same code serves the 2D constraint world and the 3D renderer.

### Animation is free

Everything is done by transforming the *query point*, never the shape. Moving
a limb is a subtraction on `p`, not a rebuild of any geometry, so a joint
angle costs nothing and there is no rig to keep in sync. `repeat` folds the
point into a single lattice cell before evaluating, so a thousand bolts cost
exactly what one costs.

## The thing that will bite you

Most of these functions return a **true** distance, and sphere tracing depends
on it. If a field ever reports a distance larger than the real one, a ray
steps straight through a surface and the image grows holes. Three operations
break that guarantee, and each is marked in its docstring:

- `displace` adds noise to the distance;
- `twist` and `bend` distort the domain non-rigidly;
- non-uniform scaling — which is why it is not offered. Use `elongate`, which
  stretches a shape while keeping the distance exact.

For any of those, march with `step_scale` below 1. Measured on a displaced
figure, the picture visibly tears above 0.55:

| step_scale | time | MAE against 0.55 |
|---|---|---|
| 0.55 | 2.17s | — |
| 0.75 | 1.80s | 0.0438 |
| 1.00 | 1.46s | 0.0739 |

The functions do not silently correct for this, because the right factor
depends on how hard you distorted the field, and a wrong guess shows up as
holes rather than as an error. [`CRITIC.md`](CRITIC.md) has a check that finds
those holes automatically.

## Making it fast

A 480×270 figure with soft shadows and ambient occlusion started at **25.9s**.
Two structural changes, neither of them micro-optimisation:

| | time | speedup |
|---|---|---|
| baseline | 25.93s | — |
| `bound` the figure in a sphere | 5.51s | **4.7×** |
| `near_surface` detail only | **4.62s** | **5.6×** |

`bound` is the big one. A ray crossing empty sky otherwise pays for every
primitive and every octave of noise at every step, for nothing. If the shape
lies inside a known sphere, the distance to that sphere is a valid **lower
bound** on the distance to the shape, so it can be returned directly and the
real field evaluated only once a ray is close enough to matter. This is exact,
not an approximation — verified at 0/4000 sample points over-reporting, with a
maximum over-report of exactly 0.

`near_surface` applies micro-detail only within a band of the skin, since
displacement costs the same at every step but only changes the picture within
its own amplitude of the surface.

Together they alter 0.83% of pixels, all at silhouettes.

### Why it is marched as arrays

Every ray advances simultaneously as NumPy operations, with rays that have hit
or escaped **compacted out** each step. This is not a workaround for being in
Python: the arithmetic already runs in C either way, and batching moves the
interpreter overhead to once per march step (~96) rather than once per pixel
(~130,000). Without compaction a wide empty sky would be paid for at every
step by every pixel.

A Rust core would still be faster — a per-pixel loop has no array overhead and
diverges freely — but it would end the `py3-none-any` wheel that currently
installs anywhere with no toolchain, which the universal installer and the
Android plan both depend on. If it is added, it belongs behind a fallback, the
way `_imageops` already sits behind OpenCV.

## Lighting

`render` takes the same `three.Material` and `three.Light` as the triangle
renderer, so a look carries between them. Soft shadows come from one extra
march per light — tracking the smallest ratio of clearance to distance
travelled gives a penumbra directly, where a rasteriser needs a depth map and
a blur to fake one.

Two notes that cost an afternoon each:

- **`Light.shadows` defaults to `False`.** `render(shadows=True)` is a master
  *off* switch; each light still opts in. A light you construct yourself casts
  nothing until you ask it to.
- **`shadow_bias` must exceed your displacement amplitude.** Below it, every
  point shadows itself on its own bumps and the figure renders black except
  for the rim light — a startling way to find the bug.

## Collision, for free

```python
sdf.clearance(field, point)              # exact distance, negative inside
sdf.occupancy(field, point, radius=0.2)  # does a ball touch it
sdf.contact(field, p0, p1, radius=0.5)   # first touch along a move, or None
```

`contact` is `constrain.swept_hit` with an SDF as the oracle, deliberately the
same algorithm. A body cannot tunnel through SDF geometry any more than
through a polygon: a ball crossing a 0.05-unit wall at a **million units per
frame** is still stopped at the right place.

## Honest limits

- **Rendering cost is real.** ~18 kpx/s for a detailed figure after
  optimisation. Fine for stills and short clips; a 720p frame is seconds, not
  milliseconds.
- **Smooth operators are not exact distances.** `smooth_union` under-reports by
  up to `k/4`. That is the safe direction — it only makes marching more
  cautious — but it means `k` costs steps.
- **No global illumination.** Direct light, soft shadows and a cheap ambient
  occlusion term. No bounce light, no reflections, no refraction.
- **Translation-only sweeps.** A rotating body is not swept through its
  rotation.

## See also

- [`CONSTRAIN.md`](CONSTRAIN.md) — the same distance, used for physics.
- [`CRITIC.md`](CRITIC.md) — automatic detection of torn surfaces and more.
- [`DIFFUSION.md`](DIFFUSION.md) — why noise is a look and SDFs are a subject.
- `python3 tests/test_sdf.py` — 104 assertions.
