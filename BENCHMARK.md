# Benchmark: measured against studio CGI

A reference video was used to find out where skarla actually falls short, rather
than guessing. This records what was measured, what got fixed, and what remains
genuinely out of reach.

## The reference

`3d_anime1.mp4` — 768×576, 30fps, 206s, H.264 651kbps + AAC 128kbps stereo.
A studio-grade 3D CGI short (TikTok repost, @pickle_sama).

Read directly from the frames, it contains: rigged character animation,
subsurface-scattered skin, groomed fur and wool, ray-traced depth of field,
global illumination with visible bounce light, volumetric clouds, and physically
based materials. Thousands of artist-hours plus a render farm.

**skarla cannot reproduce this, and no honest extension of it will.** Character
rigging, groomed fur, subsurface scattering and path-traced GI are the reasons
Blender and RenderMan exist. What the benchmark is good for is separating the
gaps that are closable from the ones that are not.

## What the measurements said

Analysed with `skarla ingest`, against skarla's best 2D output at the time:

| metric | reference | skarla 2D | verdict |
|---|---|---|---|
| mean luma | 73–222 | 97–109 | competitive |
| contrast | 229–255 | 228 | competitive |
| saturation | 0.10–0.81 | 0.38–0.41 | competitive |
| **unique colours / frame** | 37k–168k | 8k–10k | **~10× short** |
| **edge energy (detail)** | 1.6–7.5 | 0.47 | **~5× short** |

Tone and colour were already fine. The deficit was entirely **continuous shading
gradation** and **surface detail** — both traceable to one cause: flat vector
fills with no lighting model and no texture.

The profile also measured what makes the reference *look* like itself:
depth-of-field strength 0.92 (f/1.55 equivalent), vignette 0.219, grain 0.0107,
temperature +0.077, 18 shots at 4.09s mean, 5.23 cuts/min.

## What was built in response

| gap | fix | result |
|---|---|---|
| no shading gradation | `three.py` — z-buffer rasteriser, perspective-correct, Lambert + Blinn-Phong + rim, optional toon banding | unique colours 8k → **51k** |
| no surface detail | `noise.py` — vectorised value noise, fBm, turbulence, ridged; materials take a procedural `texture` function | edge energy 0.47 → **3.48** |
| no lens or sensor behaviour | `post.py` — ACES/filmic tone mapping, depth-of-field from the z-buffer, bloom, chromatic aberration, vignette, film grain, lift/gamma/gain | all four metrics inside the reference range |
| 83s per frame | vectorised rasteriser: all triangles projected at once, candidate pixels expanded into one flat array, depth resolved with a single scatter-min, shading run once per material | **9× faster**, verified identical to the reference implementation (100% depth agreement, colour diff 1e-5) |
| no way to learn from footage | `ingest.py` — decode, shot detection, palette, grade, grain, DOF and camera-motion measurement, style profiles, scaffold generation, numeric matching, autotune | reference → runnable matched scene |

## Bugs the benchmark exposed

Each was found by measurement, not by looking:

1. **Backface culling kept the wrong winding.** Every object was shaded on its
   far side. Invisible on a sphere — the silhouette is identical. Caught by
   measuring N·V: mean −0.66 where it must be positive.
2. **Four of five primitives had inverted winding** after a bad "fix" of mine.
   Caught by a depth test: a sphere of radius 1 at distance 5 must report a
   nearest surface at 4.0, not 4.8. Resolved structurally by giving every
   primitive analytic normals and auto-orienting faces to match, so the class of
   bug cannot recur.
3. **Cylinder side vertices sit exactly on `y = ±h/2`**, so a height test
   misclassified them as caps and gave them axial normals.
4. **World position was reused from the unclipped triangle** when near-plane
   clipping produced a single piece, misplacing shading on clipped geometry.
5. **`grade()`'s temperature had no authority** (±0.12 channel shift). The
   autotuner drove it to its clamp without converging. Raised to ±0.35.
6. **The autotuner oscillated** (85.7% → 81.5% → 89.7% → 82.5%) because controls
   interact. Fixed with a decaying step size.
7. **Measured vignette conflates lens falloff with scene falloff.** Fog and dark
   terrain edges read as vignetting, so the control saturated uselessly. Rather
   than hide it, `autotune` now detects a pinned control whose metric will not
   move and reports the mismatch as *not fixable in post — change the scene*.

## Where it stands

Auto-generated scaffold, tuned by measurement alone, against the reference
profile: **89.7%**, 7 of 9 metrics within tolerance. The two that resisted were
correctly diagnosed as scene problems rather than grade problems.

## Still missing, honestly

Ranked by how much they cost and how hard they are:

| gap | difficulty | note |
|---|---|---|
| **shadows** | medium | the largest remaining quality gap. Shadow mapping needs a depth pass per light; the rasteriser already produces depth buffers, so the machinery exists |
| **sky / environment** | easy | background is currently flat. A gradient sky with a sun disc and simple atmospheric scattering is cheap and would help every outdoor shot |
| **ambient occlusion** | medium | contact darkening; screen-space AO from the existing depth buffer |
| **motion blur** | easy | temporal supersampling; frames are pure functions of `t`, so sub-frame sampling is trivial |
| **speed** | hard | 2.9s/frame at 640×360. A Rust core is the honest answer; frames are independent so it parallelises perfectly |
| **rigged characters** | out of scope | use Blender |
| **fur, subsurface scattering, path-traced GI** | out of scope | use Blender/Cycles |

## The conclusion the benchmark actually supports

Photoreal rendering is solved and free — Cycles, EEVEE, path tracers. The
expensive part was never the renderer; it is the *authoring*, and authoring is
code, which is what a model is good at.

So the architecture that follows is three tiers behind one authoring and
verification API:

```
skarla  (author in code · verify by measurement)
   ├── canvas2d   own, instant        → motion graphics, titles, data
   ├── soft3d     own, no deps        → stylised / toon / anime
   └── blender    Cycles · EEVEE      → photoreal
```

The verification layer — `probe`, `track`, `ingest`, `compare` — is
backend-agnostic, and is the part nobody has built well.

**Note on this machine:** the installed Blender 5.2.2 is an **arm64-only build**
and this is an **Intel Core i7-9750H**, so it cannot run here at all. The Intel
(x86_64) build of Blender is needed before the photoreal tier can be exercised.
