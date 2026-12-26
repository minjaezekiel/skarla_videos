# What diffusion has, and what of it can be engineered

An honest audit of the gap, written because "skip diffusion" is only a thesis
worth holding if you know exactly where it stops being true.

## The one thing that is not engineerable

A diffusion model is **a learned prior over natural images**. Its weights
encode what the visual world looks like: how skin scatters light, how rust
creeps along a weld, how foliage clumps. That is *data*, not algorithm. No
amount of clever mathematics derives it, because it is not derivable — it was
measured, from hundreds of millions of photographs.

So the boundary is sharp, and it is not about cost:

> **You cannot synthesise content you cannot specify.**
> Diffusion answers "what does a plausible X look like?". skarla answers
> "what does *this exact specification* look like?".

Four capabilities follow from that prior and are **not** cheaply reproducible:

| capability | why it resists engineering |
|---|---|
| **Open-domain novelty** | "a photoreal picture of a thing that never existed" requires knowing what real things look like |
| **Semantic inpainting** | inventing a plausible *face* behind an occluder, not merely plausible *pixels* |
| **Detail hallucination** | true super-resolution invents detail that was never sampled; honest upscaling cannot |
| **Material realism without reference** | photoreal skin, hair, fabric from a word rather than from a sample |

Claiming otherwise would be dishonest, and the rest of this document is only
useful because this section is here.

## The inverse weakness, which is the real opportunity

Diffusion is bad at precisely what this architecture gets for free:

| diffusion struggles with | skarla cost |
|---|---|
| exact text and typography | free — glyphs are rendered, not guessed |
| temporal coherence (flicker) | free — a frame is a pure function of `t`, so there is nothing to flicker |
| exact control (this colour, this position, this duration) | free — it is a parameter |
| reproducibility | free — deterministic by construction |
| editing one element without redrawing everything | free — it is code |
| knowing whether the output is right | free — measurement, not squinting |
| cost per frame | ~1e-4 of a diffusion inference |

**This asymmetry is the product.** The two systems fail in opposite
directions, which is why the correct architecture is not "replace diffusion"
but "pay for diffusion once, animate deterministically."

## The hybrid that makes the economics work

One diffusion inference buys a *still*. A still is an asset: a plate, a
texture, a material sample, a background. skarla then animates it across 1440
frames for free.

```
   one diffusion still  ──▶  ingest as layer / texture / material
                                        │
                        image2motion, puppet, texture synthesis
                                        │
                              1440 deterministic frames
```

Pay for **1** inference instead of **1440**. The learned prior is used where it
is irreplaceable — inventing plausible appearance once — and nowhere else. This
is the single highest-leverage idea in this document, and it requires the
features listed below rather than any new model.

## What diffusion does that *is* cheaply engineerable

| diffusion capability | engineered equivalent | status |
|---|---|---|
| text → image semantics | **the LLM is the semantic engine.** MCP and Ollama already put a model in the loop; it supplies meaning, skarla supplies pixels. No CLIP text encoder needed | present; wants an asset library |
| pose / depth / edge conditioning (ControlNet) | we *begin* from pose and depth. There is nothing to condition — a z-buffer is exact and `puppet` starts from a skeleton | present, and strictly better |
| img2img variation | a parametric scene with a seed | present |
| structural inpainting | pull-push pyramid (`fill_holes`) | present |
| style transfer, statistical | palette, grade, grain, SI/TI matching (`ingest` → `compare` → `autotune`) | present |
| **texture and material synthesis** | procedural noise, and **exemplar synthesis by image quilting** | `noise.py` present; quilting **now built**, see [TEXTURE.md](TEXTURE.md) |
| style transfer, structural | exemplar texture transfer | partial, via quilting |
| upscaling | Lanczos and edge-directed interpolation | partial |
| temporal consistency modules | determinism | present by construction |

## Features that were missing and are essential

Audited against the stated use cases — content creation, anime, advertising.

### 1. Exemplar texture synthesis — **built**

Efros & Freeman image quilting: take one sample of a material and synthesise
any quantity of it, non-repeating, by laying overlapping patches and cutting
between them along the minimum-error seam. This directly replaces the "give me
more of this surface" use of a diffusion model.

Measured, not estimated: 1024x1024 in **5.0s on this CPU**, with mean drifting
0.5% from the sample, contrast 1.3% and high-frequency detail 5.1%, and an
autocorrelation repetition score of 0.07 where a literal tiling scores 1.00.

On wall clock that is comparable to one diffusion inference on a GPU, so the
honest statement of the advantage is not "cheaper per second" but: **no GPU,
no multi-gigabyte weights to download, byte-identical output for a given
seed, and the material is yours rather than the prior's.** Reproducibility is
the one that matters in production -- a texture you cannot regenerate cannot
be used in a shot that must be re-rendered. See [TEXTURE.md](TEXTURE.md).

### 2. Optical flow and frame interpolation — **built**

Pyramidal Lucas–Kanade in `skarla/flow.py`. Median recovered flow is exact to
three decimals on known translations, including sub-pixel. Interpolation
measured against the true in-between frame errs by 0.002–0.004 MAE, against
0.023–0.046 for a cross-fade and 0.028–0.077 for holding a frame — and unlike
both, its error does not grow with the motion.

The cost claim needs stating honestly, because the first measurement
contradicted it: flow runs at 0.6 Mpx/s, so an inserted frame costs 0.25s at
×2 and 0.08s at ×8 for 320×200. **Retiming therefore saves nothing on cheap
2D scenes** — a canvas frame renders in 0.007s, making interpolation ~30×
slower than rendering. It pays only on the expensive tier, 3D with shadows,
depth of field and post, where a frame costs seconds.

It also supplies `stability()`, the flicker figure: the share of
frame-to-frame change that motion explains. A deterministic render scores
0.87–0.94; the same frames with per-frame noise score 0.22–0.50. See
[FLOW.md](FLOW.md).

### 3. Keying and compositing — **built**

`skarla/key.py`: chroma, luma and difference mattes, matte cleanup, edge
unmixing, spill suppression and a premultiplied-alpha compositor in linear
light. `image2motion` is no longer limited to what the OS segmenter
recognises as a subject.

The part that was not in the plan and turned out to matter most is `unmix`.
A half-covered pixel is a mixture of subject and backing, so the subject's
colour is recoverable — `(observed - backing*(1-a)) / a` — rather than
something to be approximated by pulling green out. Measured on a soft edge
that is 0.018 error against despill's 0.062, and it means despill *after* an
unmix makes the edge worse (0.056 → 0.085). `quality()` scores a key in
numbers and names the worst fault, so an agent can check its own composite.
See [KEY.md](KEY.md).

### 4. Procedural material library — **built**

`skarla/materials.py`: fourteen materials — wood, marble, granite,
concrete, brick, tile, metal, rust, fabric, leather, foliage, sand, water,
plastic — each a function of world position and surface normal, so there
are no UVs to unwrap and no texture resolution.

The plan said `(u, v, params) -> (albedo, roughness, normal, height)`. What
it missed is that the renderer could not *read* roughness: gloss was one
scalar per material, so a procedural surface could only tint. Three terms
were added to `three._shade` — roughness as a per-pixel Blinn-Phong
exponent with energy normalisation, metalness splitting diffuse from a
tinted specular, and an environment reflection along the mirror direction,
without which every metal renders black. `rust` is the material that proves
the metalness channel is not a per-material flag: where the oxide is, the
metal has stopped being metal. See [MATERIALS.md](MATERIALS.md).

### 5. Composable asset library — **built**

The real blocker on "an LLM writes a video from a prompt". Today a model must
author every polygon. With a library of parametric primitives — figures,
props, environments, camera moves — the LLM composes rather than constructs,
which is the difference between a paragraph and a thousand lines.

Architecture: `skarla/assets/` with a manifest the MCP layer can enumerate, so
a model can ask what exists before inventing it.

### 6. Diffusion bridge — **built**

The hybrid above is now a first-class path: `skarla/bridge.py`, and
[BRIDGE.md](BRIDGE.md) in full. `import_still(path, role=...)` measures a
generated still, says what is wrong with it *for the role it is being given*,
matches its statistics to a frame of your own footage, and records where it
came from.

Four measures exist for imported pixels specifically, each calibrated against
a positive and a negative control:

| measure | what it separates | clean | caught |
|---|---|---|---|
| `honest_size` | pixels that carry detail from pixels that do not | 1/1 native | 1/8 on content upscaled 8× |
| `blockiness` | an 8×8 codec grid from ordinary detail | 1.00 | 1.35 on a generated JPEG |
| `baked_light` | albedo from a photograph of a lit surface | 0.010 | 0.303 |
| `seam_energy` | a sample that tiles from one that does not | 1.06 | 9.76 |

Judgement is a function of the role, which is the point: baked-in lighting is
an **error** for a `material`, a **warning** for a `texture` (`delight()` can
fix it in place) and not mentioned at all for a `background`. A plate with no
alpha is an error as a `layer` and fine as a backdrop.

Provenance is written **inside** the PNG as a `tEXt` chunk, so it travels with
the file and `skarla bits` reads it back out, plus a project ledger that
answers "what in this is not ours" in one page.

**It does not detect AI-generated images, and does not try.** Origin is
declared, never inferred — see the module docstring and BRIDGE.md, which say
so first rather than last. An image with no sensor noise and no JPEG history
is unusual; that is the whole of what anyone can honestly say about it.

### 7. Timeline / sequencer — **built**

Unrelated to diffusion, and for a long time the biggest hole: every renderer
here produced exactly one shot. `skarla/timeline.py` now sequences them —
shots on numbered tracks, dissolve/fade/wipe/slide transitions that overlap
the outgoing shot, narration on a lead track and music that ducks under it.

Its `probe()` is the part worth borrowing: an edit has faults no
frame-by-frame review can reach, because every frame of a botched edit is
individually perfect. A gap between two shots is not a bad pixel, it is a
missing second. See [TIMELINE.md](TIMELINE.md).

## Render low and upscale, or render native? — measured

A reasonable proposal for cheap high resolution: evaluate a procedural field at
low resolution, then upscale with Lanczos, which reconstructs from an algebraic
kernel rather than inventing anything. The instinct against it is that
procedural functions are resolution-independent, so under-sampling throws away
detail you could have had by evaluating at the target. **The measurement says
the instinct is mostly wrong**, and it is worth knowing exactly when.

Rendering at 1/4 linear resolution and upscaling 4x, MAE against the native
evaluation of the same continuous function (float resample, so overshoot is
not clipped):

| content | MAE | halo | verdict |
|---|---|---|---|
| fBm, 4 octaves | 0.0073 | 0.002 | upscaling is fine |
| fBm, 6 octaves | 0.0087 | 0.006 | upscaling is fine |
| fBm, 9 octaves | 0.0091 | 0.006 | upscaling is fine |
| sine at 120 cycles across | **0.0886** | 0.023 | **destroys the content** |
| hard-edged shapes | 0.0026 | **0.277** | average fine, edges haloed |

and it is **~20x cheaper** at both 1080p and 4K (4067ms native vs 207ms for
low+upscale at 1920x1080; 16142ms vs 818ms at 3840x2160).

The rule that falls out is Nyquist, not taste. Rendering at 320x180 for a
1280x720 target can represent detail down to about 8px. Content finer than
that is not *blurred* by the resampler — it was never sampled at all.

- **Band-limited content — noise, soft gradients, smooth shading, atmospheric
  fields — upscale it.** Near-lossless and twenty times cheaper. Most of a
  frame's area is usually this.
- **Content with detail above the low-res Nyquist limit — fine patterns, dense
  texture, small text — render native.** The sine case loses an order of
  magnitude more accuracy than the noise cases.
- **Hard edges need care for a different reason.** Their MAE is excellent
  (0.0026) because edges are a small share of pixels, but Lanczos overshoots by
  **0.277** across them: a visible bright or dark halo. Averages hide this and
  a halo metric catches it. Logos, titles, line art and geometry silhouettes —
  exactly where this toolkit beats diffusion outright — should be rendered at
  target resolution, or supersampled down (`Scene.ss`), never up.

The practical architecture is therefore **layered**: cheap band-limited layers
evaluated small and upscaled, composited under sharp layers rendered native.
Not one resolution for the whole frame.

### Noise is a look, not a subject

The remaining limit of a purely procedural pipeline is not resolution and not
cost. Perlin, fBm, turbulence and trigonometry give clouds, terrain, marble,
water, plasma and abstract motion — a *texture and field* vocabulary. They do
not give you an object. No stack of sine waves produces an astronaut, because
noise has no notion of a part, a joint or a silhouette.

The procedural primitive that *does* make objects is the **signed distance
field**: a function returning how far any point is from a surface. SDFs are
resolution-independent like noise, compose with exact boolean union,
intersection and subtraction, give analytic normals by gradient, and — the part
that matters here — yield exact distance to a surface, which is precisely what
`constrain.py` already consumes for its conservative advancement. An SDF layer
would make procedural *modelling* available on the same mathematical footing
the rest of the toolkit stands on, and would plug into both the solver and the
constraint system without adaptation.

That is the recommended next structural piece, and it is not built.

## Summary

Of the capabilities people reach for diffusion to obtain, most are either
already here, strictly better here, or buildable from classical methods at a
tiny fraction of the cost. What genuinely requires a learned prior is the
invention of plausible novel appearance — and the right response to that is not
to reimplement it, but to buy exactly one still of it and animate that still
deterministically. That path is built: [BRIDGE.md](BRIDGE.md).
