# The Rust core

*`rust/` — the hot kernels. `skarla/fast.py` — how Python finds them.*

Frames are pure functions of time, so they parallelise perfectly, and the
only thing between this toolkit and real-time was the constant factor on the
rasteriser. This is that constant factor.

```bash
skarla core --build     # needs cargo; rustup.rs
skarla core             # what got loaded, and why
```

```
  available  True
  path       .../rust/target/release/libskarla_core.dylib
  interface  v2
  threads    one per cpu
```

---

## It is optional, and it is not the reference

`three.py` contains a complete rasteriser in NumPy. **That one defines what
a correct frame is**, and the Rust core is tested against it, never the
reverse. If the library is missing, mis-built, or switched off, every
function in `fast.py` reports unavailable and the renderer takes the Python
path with no change to any picture.

This is not politeness. A toolkit whose claim is that it installs anywhere
with NumPy and Pillow cannot have a mandatory compiler, and a benchmark
that only runs on the machine that built the extension is not a benchmark.

```bash
SKARLA_NO_RUST=1     # take the Python path even if the library is there
SKARLA_CORE=/path    # load from somewhere specific
SKARLA_THREADS=4     # default is one per CPU
```

```python
three.render(stage, w, h, backend="python")   # force the reference
three.render(stage, w, h, backend="rust")     # raises if unavailable
three.render(stage, w, h)                     # "auto": use it if it is there
```

The crate has **no dependencies**. `std` has scoped threads, which was the
only thing here that might have needed one, and a transitive tree nobody has
read would undo the thing this project is for.

---

## What it does, and what it deliberately does not

The core answers one question: **which triangle is visible at each pixel,
and with what weights.** It does not shade.

That boundary is the whole design. Every material in this toolkit is a
Python closure — that is what makes `materials.py` extensible and what lets
`solve.fit` search a material's parameters. A renderer that could only use
materials written in Rust would have traded the thing that makes the library
worth using for a constant factor.

So the kernels are:

| | in | out |
|---|---|---|
| `skarla_raster` | screen-space triangles, optional per-vertex normals and positions | winning triangle id, depth, three perspective-correct weights, interpolated normal and position |
| `skarla_raster_depth` | the same, orthographic | depth only — the shadow map |

Interpolating the attributes inside the kernel is not a convenience. Doing
it in NumPy means gathering two `(pixels, 3, 3)` arrays, which on a 720p
frame is sixty megabytes of traffic to recompute values the rasteriser
already had in registers.

**Why this beats a careful NumPy rasteriser.** The NumPy path has to
*materialise* every candidate pixel in every triangle's bounding box as an
element of a flat array, test them all, and throw most away — a triangle
covers at best half its box, and far less when it is thin or diagonal. In
Rust the candidates never exist: each thread owns a band of scanlines and
walks only the triangles that touch it.

That also makes it deterministic. The bands partition the rows, so two
threads never hold the same pixel and the output does not depend on how many
threads ran or in what order. A frame has to be reproducible or the solver
cannot search it.

---

## What it actually bought

On this machine (Intel i7-9750H, 12 threads), 640×360 at ss=2:

| scene | triangles | python | rust | |
|---|---|---|---|---|
| one sphere, two materials | 6 146 | 0.649 s | 0.408 s | 1.59× |
| ground, four trees, a building, shadows | 1 750 | 1.306 s | 0.645 s | 2.02× |
| 40 trees and 6 buildings | 15 610 | 1.802 s | 0.745 s | **2.42×** |
| one procedural material, shading-bound | 13 826 | 2.230 s | 1.952 s | 1.14× |

**The visibility pass itself went from 0.710 s to 0.060 s on the dense
frame — about twelve times — and the kernel alone rasterises 7 543
triangles at 1280×720 in 18 ms.**

End-to-end that is 1.1× to 2.4×, and the gap between those two numbers is
the honest part. You can only speed up what you replace. Once the
rasteriser stops being the bottleneck, the bottleneck is shading, which is
NumPy by design, and the last row of that table is a scene that was already
spending nearly all its time inside a material.

Thread scaling on the kernel, 7 543 triangles at 1280×720:

| threads | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| | 45.6 ms | 30.7 ms | 28.2 ms | 18.3 ms | 18.2 ms |

It flattens after 8 because every thread still scans every triangle's
y-range, and because the frame buffer does not fit in cache.

### A finding worth keeping

Profiling the Rust path turned up something that had nothing to do with
Rust. A scene composed from assets has **one `Material` object per part** —
a building is 64 objects and 7 actual materials — and shading was grouped by
*object*, so a frame paid 35 full passes over its pixels where 7 would do.
Grouping by what a material shades *like* rather than which object it
belongs to took the Python path from 1.75 s to 1.40 s on its own, before any
Rust ran. The callables are compared by identity, never by value: two
closures with the same code are still two different materials, and merging
them would be a correctness bug rather than a slow render.

---

## Proving it changes nothing

`tests/test_fast.py` renders the same stages both ways and compares —
composed scenes, shadow maps, fog, double-sided materials, procedural
materials, an empty stage, and a stage entirely behind the camera. It skips
rather than fails when the core is not built, because a machine without
cargo must still run the suite green.

A differential test cannot catch a bug the two paths share, and these two
share the projection, the culling, the shading and the post chain. So the
real check is the whole suite run twice: **1770 assertions with the core,
1719 without it, no failures either way.** The equivalence tests below are
the second line, not the first.

Agreement is to **float32 epsilon**, with two differences that are bounded
rather than absent:

**Ties.** Where two triangles land at the same depth either may win. Both
backends break ties by lowest index, but they compute the depth with
different rounding, so a tie can fall either way. Measured: one pixel in
160,491 on a composed scene, at a relative depth gap of 1.9e-06.

**Discontinuous materials.** A cellular material changes colour across a
cell boundary, so a sample position differing in its last bits can land in a
different cell. On granite: 3 pixels in 230,400 differ by more than 1e-4,
one by more than 1e-2, and the mean difference over the whole frame is
1.1e-07. Continuous materials agree to 3e-04.

### A bug this found

The first version wrote 1609 pixels of garbage for a single NaN vertex, and
it is worth recording why, because both halves were mine.

Rust's `f32::min` returns the non-NaN operand, so a NaN vertex **vanishes
from the bounding box** and the triangle looks ordinary. Its edge functions
are then NaN, and every `< 0.0` test against NaN is false — so the pixel is
accepted rather than rejected. Then the guard `if s > 1e-12 { s } else
{ 1e-12 }`, written to avoid a division by zero, is *also* false for NaN, so
it substituted 1e-12 and produced a depth of 1e12: finite, plausible, and
wrong.

A clamp that silences NaN is worse than no clamp, because it converts a
value that would have been caught into one that will not be. NaN is now
rejected explicitly per triangle, and the depth guard refuses rather than
substitutes. The NumPy path culls these pixels, so the Rust path must.

---

## Building and shipping

`skarla core --build` (or `python3 -m skarla core --build`), or
`cargo build --release` in `rust/`. The library is looked for in
`skarla/_lib/` first, then `rust/target/release/`, so an installed wheel
never depends on a checkout and a developer's fresh build is picked up
without installing anything.

`rust/target/` and `skarla/_lib/` are not versioned. The core is built, not
committed: a binary in the repository is a binary nobody has read.


---

## The second kernel: PatchMatch

Added after the aggregation work froze the search parameters. The
rasteriser is here because NumPy has to materialise every candidate
pixel; this one is here for a different reason.

PatchMatch's actual algorithm is **sequential**. Barnes et al. scan the
grid in raster order precisely so that a good match found at one
position is available to its neighbour immediately, within the same
pass. NumPy cannot express that: a vectorised shift reads the state from
before the pass began. So `nnf.py` substitutes jump flooding, which
propagates in halving hops and needs several passes and a hop ladder to
cover the ground one scan covers.

In Rust the scan is a loop and the propagation is free. Two further
things make it quick: the distance is abandoned the moment it exceeds
the worst candidate already held, which on a converged field is after a
handful of the 32 dimensions, and the index is a flat slice of `f32` in
PCA space, so a candidate's descriptor is one contiguous read.

### What it actually bought

Expectations are cheap, so here is the measurement. A 1,309,448-row bank
at 32 dimensions, a 211x118 query grid, k=12:

| route | secs | d2 vs exact | checks/query |
|---|---:|---:|---:|
| python, jump flood x1 | 4.13 | 1.660 | 405 |
| python, jump flood x2 | 4.95 | 1.507 | 509 |
| python, jump flood x4 | 7.16 | **1.404** | 714 |
| rust, scan x1 | 0.17 | 2.296 | 44 |
| rust, scan x4 | 0.37 | 1.697 | 139 |
| rust, scan x16 | **1.14** | 1.474 | 521 |

**A pass is not the same unit of work on the two paths**, and reading
the table by passes gives the wrong answer. A Python pass bundles a
whole log2(width) hop ladder -- 405 distance evaluations per query. A
scan pass visits immediate neighbours once: 44. Lined up by evaluations
instead, the two sit on one curve:

| checks/query | route | d2 vs exact |
|---:|---|---:|
| 405 | python x1 | 1.660 |
| 509 | python x2 | 1.507 |
| **521** | **rust x16** | **1.474** |
| 714 | python x4 | 1.404 |

So the scan is not a worse search -- at matched evaluations it is
marginally ahead. It is a cheaper unit of work, and Rust makes each
evaluation about four times cheaper again. The premise that a
sequential scan would be algorithmically superior to jump flooding is
not supported either; they are equivalent per check, and the win is
entirely in the constant factor.

`nnf.search` therefore translates the pass count rather than passing it
through: `iters * ceil(log2(max(gy, gx)))` scans. On the grid above
that turns `iters=2` into 16, which is the row that matches python x2.
Because the factor comes from the grid, quality holds as frames widen
instead of drifting -- a 1080p grid takes 18 scans for the same
`iters=2`. `core_iters` overrides it outright, which is worth doing on
warm-seeded video where the previous frame's field has already done
most of the propagating.

### Why it is off by default

Unlike the rasteriser, this kernel does not reproduce the Python path's
output -- different search order, different answer. The crate's contract
is that the library is optional and nothing changes but the clock, and
silently changing every frame would break it. `nnf.search(..., core=True)`
asks for it. Diversity constraints (`sep`, `img_cap`) keep the search in
Python either way, since they live in `_keep_best`.

Version 3 of the ABI adds `skarla_patchmatch`. An older library reports
version 2, and Python takes its own path and says why.
