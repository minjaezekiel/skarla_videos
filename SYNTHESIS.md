# Retrieval-guided Langevin synthesis

**Photoreal detail without a trained model, by using an index as the score.**

Thesis: Ezekiel Minja · December 2026

---

## The thesis as stated

> execute image synthesis by guiding an iterative mathematical filtering
> process, like Langevin dynamics, using a visual vector index. For every
> step, retrieve vector embeddings matching the target concept, calculate
> the loss between the current state and those embeddings, and apply the
> gradient to filter the noise toward the target visual

This document does three things: says what that *is*, in the language of
the field; proves the one part of it that turns out to be exactly right
and is the reason to build it; and then states — with measurements — the
two constraints that decide the architecture and bound what it can do.

---

## 1. The claim is stronger than it looks

The proposal is usually read as "approximate diffusion with a lookup."
It is not an approximation. It is exact, and here is why.

Let the index hold entries `y₁ … y_N`. The empirical distribution is a sum
of spikes; smooth it with a Gaussian of width σ — which is precisely the
forward noising process of a diffusion model — and you get a kernel
density estimate:

```
p_σ(x) = (1/N) Σⱼ N(x; yⱼ, σ²I)
```

Differentiate the log:

```
∇ₓ log p_σ(x) = (1/σ²) · [ Σⱼ wⱼ yⱼ  −  x ]
                                  
        where  wⱼ = softmax( −‖x − yⱼ‖² / 2σ² )
```

Read the right-hand side back in the thesis's own words. `wⱼ` is
*retrieve the entries matching the current state, weighted by how well
they match*. `Σⱼ wⱼ yⱼ` is the retrieved target. Subtracting `x` is *the
loss between the current state and those embeddings*. Dividing by σ² and
stepping along it is *applying the gradient*.

**So retrieval with softmax weights is not like the score. It is the
score** — of the kernel-smoothed data distribution, exactly, by Tweedie's
formula. Checked against a numerical gradient of `log p_σ`:

```
numerical :  0.337344  -0.940340   0.323897  -0.206796  ...
retrieval :  0.337344  -0.940340   0.323897  -0.206796  ...
max abs difference: 8.4e-10
```

A diffusion model spends GPU-months fitting a neural network to
approximate this quantity. An index computes it in closed form, for
nothing, and you can point at which entries produced any given pixel.

That is the thesis's real content, and it is correct.

---

## 2. What the network was buying, and what it costs to give it up

The honest other half. A trained score **generalises off the data
manifold**; a kernel density estimate does not. The KDE is only a good
density estimate when N grows exponentially in the dimension, and that
failure is not subtle. Nearest-neighbour distance against the median, for
4,000 samples:

| dimension | nearest | median | ratio |
|---|---|---|---|
| 12  (a 2×2 RGB patch) | 1.65 | 4.45 | **0.370** |
| 48  (a 4×4 patch) | 7.26 | 10.12 | 0.717 |
| 192 (an 8×8 patch) | 17.16 | 20.15 | 0.851 |
| 768 (a 16×16 patch) | 36.75 | 39.36 | 0.934 |
| 3072 (a 32×32 patch) | 74.74 | 78.22 | **0.956** |

At 32×32 the nearest entry is 96% as far away as a *random* entry.
Retrieval has stopped meaning anything. This is why whole-image retrieval
cannot work and why every classical method that does work — Efros–Leung,
image quilting, PatchMatch, non-local means — uses patches.

**Constraint 1: patches, not whole images, and project them down.**

> ### Correction, after measuring
>
> This table is **random Gaussian vectors**, and I first drew the wrong
> conclusion from it: that bigger patches must be worse, and worse fastest
> where the noise is loudest. Pictures are not random vectors. Natural
> patches lie on a low-dimensional manifold, so the nominal dimension is
> not the effective one, and a bigger patch carries more context to
> disambiguate with. Denoising a held-out frame, by patch size:
>
> | σ | 4×4 | 6×6 | 8×8 | 12×12 |
> |---|---|---|---|---|
> | 0.03 | 45.34 dB | 45.98 dB | **46.06 dB** | 45.31 dB |
> | 0.06 | 41.36 | 43.14 | 44.24 | **44.42** |
> | 0.12 | 36.34 | 39.08 | 40.81 | **41.98** |
> | 0.25 | 30.06 | 33.35 | 35.73 | **37.85** |
> | 0.50 | 24.55 | 27.76 | 29.64 | **32.61** |
>
> Eight decibels the *other* way at high noise. The crossover is real but
> small and sits at the quiet end, where 8×8 edges ahead.
>
> So the rule is inverted — **bigger patches take the louder noise** — and
> rather than replace one guess with another, `PatchIndex.calibrate()`
> runs this experiment at build time against a probe image the index does
> not contain, and assigns the bands from what it measures. The dimension
> argument still holds for whole images, which is why there is no level
> above about 16×16.

### The σ window is narrow

The second constraint is sharper and less widely appreciated. The softmax
temperature is σ², which is *not* a free parameter — it is fixed by where
you are in the anneal. Effective number of contributing entries,
`exp(entropy(w))`, for a 64-dimensional query against 4,000 entries:

| σ | effective neighbours | what comes out |
|---|---|---|
| 0.1 | 1.0 | one entry — **copying** |
| 0.3 | 1.0 | copying |
| 0.6 | 1.0 | copying |
| 1.0 | 1.0 | copying |
| 2.0 | 1.5 | copying |
| 5.0 | 3,717 | the dataset mean — **grey mush** |

There is almost no σ at which this blends. Below the transition it
reproduces an index entry verbatim; above it, the average of everything.
The usable band is narrow and it moves with dimension and with N.

**Constraint 2: the index has to be annealed with σ.** One flat index
cannot serve both ends. Which patch size belongs at which end is settled
by the correction above — large patches while σ is high, smaller ones as
it falls — and by `calibrate()` measuring it rather than either of us
asserting it.

---

## 3. What it can and cannot be told to make

Guidance is clean. To sample from `p(x | c)` instead of `p(x)`:

```
∇ log p_σ(x | c) = ∇ log p_σ(x) + ∇ log p(c | x)
```

and the second term does not need a separate classifier — it is a bias
inside the retrieval weights:

```
wⱼ ∝ exp( −‖x − yⱼ‖² / 2σ²  +  λ·sⱼ )
```

where `sⱼ` is how well index entry *j* matches the target concept.

**And `sⱼ` is where the honest limit sits.** Something has to map "the
target concept" onto index entries. A sentence cannot do that without a
trained text–image encoder, and there isn't one here. Writing otherwise
would be the empty claim this project exists to avoid.

What *can* produce `sⱼ`, with no training at all:

| condition | where it comes from |
|---|---|
| an exemplar image or crop | the user, or `library.py` |
| a structure map — edges, depth, normals | **a skarla render** |
| a segmentation / layout | `sdf.py`, `three.py`, the scene itself |
| a palette | `color.py`, or measured off a reference |
| the previous frame, warped | `flow.py` |

So this is **conditional on visual structure, not on language.** Text to
image is out of reach. That is a real limit and it is stated here rather
than discovered later.

### Why that limit is survivable, and actually the right fit

skarla's standing weakness is surface realism. Its strength is exact
geometry, motion, layout and timing. Those are complementary:

> **structure from code, surface from the index.**

A procedural render supplies the shapes, the camera and the motion — all
exactly, all editable, all reproducible. Retrieval-Langevin conditioned on
that render supplies the grain, the microtexture and the material response
that the renderer cannot express. The index never has to invent *what* is
in the frame; it only has to answer "what does this surface look like
close up".

And for video there is an advantage frame-independent diffusion does not
have: retrieval can be **constrained along optical flow**, so a patch
chosen for a surface in frame *n* is the patch preferred for the same
surface in frame *n+1*. Temporal coherence becomes a constraint on the
retrieval rather than something fought for afterwards.

---

## 4. Architecture

```
  condition c                     index  (built once, inspectable)
  ├── structure map               ├── level 0   4×4   coarse, high σ
  ├── exemplar / palette          ├── level 1   8×8
  ├── mask                        └── level 2  12×12  fine, low σ
  └── previous frame + flow             each: PCA-whitened, L2-normalised

        ┌──────────────────────────────────────────────┐
        │  x ← noise                                   │
        │  for σ in anneal(σ_max → σ_min):             │
        │     level = level_for(σ)                     │
        │     for k in 1..K:                           │
        │        P  = patches(x, level)                │
        │        W  = retrieve(P, σ, bias=λ·s(c))      │  ← the score
        │        ŷ  = Σ W·Y   then overlap-average     │
        │        g  = (ŷ − x) / σ²                     │
        │        x  ← x + (ε/2)·g + √ε·z               │
        │        x  ← project(x, c)                    │  ← hard constraints
        │        report(σ, eff_neighbours, drift, …)   │  ← measured, free
        └──────────────────────────────────────────────┘
```

Six pieces:

**`PatchIndex`** — built from a folder of images the user owns or licenses.
Multi-scale, PCA-whitened per level, stored with provenance so any output
pixel can be traced to the source images that produced it.

**`retrieve`** — k-nearest with softmax weights at temperature σ². Returns
the weights, not just the winners, because the weights are the diagnostic.

**`score`** — posterior mean over patches, overlap-averaged back to a
frame, minus x, over σ². This is exactly non-local means used as a
plug-and-play prior; it is a well-understood denoiser and that is a
feature, not a coincidence.

**`anneal`** — the σ schedule and the level it selects. Geometric, with
step size ε ∝ σ² so the noise term stays calibrated.

**`guide`** — turns a condition into retrieval bias `sⱼ`, plus hard
projections (keep known pixels, keep the structure map's edges, keep the
palette) applied after each step.

**`report`** — per step: σ, effective neighbour count, mean patch
distance, drift from the condition, and the realism statistics already in
`realism.py`. The effective neighbour count is the one that matters: it
says directly whether this step is copying, blending, or averaging to
mush, and it costs nothing to compute.

### Two pieces added after the first round of measurement

**`nss.py` — the objective.** The sampler cannot be tuned against
`realism.score`, which was found to rank a refined render *above* the
real footage it was assembled from. `nss` replaces it with natural-scene
statistics: divide out local contrast, fit a generalised Gaussian to
what remains and asymmetric generalised Gaussians to the products of
neighbouring coefficients, then measure Mahalanobis distance to a
reference fitted on real photographs. Grain destroys exactly the
neighbour asymmetry the statistic reads, so it cannot be faked by adding
noise — measured, a grain-only render sits 8.5× further out than
anything else. Lower is better. See `PROBLEM.md`, problem 2.

**`nnf.py` — the search.** Exact k-NN over a two-million-entry bank
costs 1,330 seconds a frame, which is not a tool. PatchMatch replaces it:
a dense, coordinate-aware bank, jump-flooding propagation, and random
search at shrinking radius, which lands within ~25% of the exact
distance at a hundredth of the cost. Crucially it accepts a **warm start
warped along `flow.py`'s output**: because skarla generated the motion,
a surface in frame *n+1* can be *required* to keep the patch it had in
frame *n*, which is temporal coherence and a further speedup from the
same line. A frame-independent diffusion model has no correspondence and
cannot do this.

---

## 5. Milestones, each with a test that can fail

Ordered so that each one is useless if the previous one did not work.

| # | milestone | passes if |
|---|---|---|
| 1 | patch index + posterior mean = a denoiser | beats the noisy input by >6 dB PSNR on held-out images — **done: +18.7 dB at σ=0.05 rising to +26.1 dB at σ=0.40**, on a frame the index does not contain |
| 2 | annealed Langevin from pure noise | reproduces an exemplar's texture statistics within the tolerance `realism.py` already uses |
| 3 | conditioning on a structure map | output keeps the structure (edge IoU > 0.8) while gaining detail |
| 4 | detail on a skarla render | `realism.score` of the refined frame beats the raw render, with the geometry unmoved |
| 5 | temporal, along flow | `flow.stability` no worse than the source render's — **done**: a warm-started field shimmers at 0.70x the rendered anchor's own floor, against 0.90x for independent searches. The hold bonus contributes 1% of that and the seed contributes the rest |
| 6 | an objective grain cannot fake | ranks real > refined > raw > grain-only on held-out frames — **done, `nss.py`**: 2.893 / 5.122 / 6.389 / 43.572 |
| 7 | a frame in seconds, not hours | PatchMatch within 25% of exact distance — **done**: 1,330 s exact against ~15 s, on a 2.0 M-entry bank |
| 9 | the output keeps the reference's high frequencies | `hf_ratio` within 20% of the reference's — **done**: stride 4 gives 0.1226 and 0.1007 on two content types against a reference 0.1181, where stride 2 gave 0.0577 |
| 8 | the anchor on the reference's own spectrum | `hf_ratio` within 10% of the reference set's — **done, `spectrum.py`**: 0.1649 → 0.1188 against 0.1252 held out, fitted in 0.29 s |

Milestone 4 is the one that justifies the work. If retrieval-Langevin
cannot make a procedural frame measurably more photographic while leaving
its geometry alone, the idea does not earn its place here, and this
document should be updated to say so.

---

## 5b. Why sampling from pure noise collapsed, and what fixed it

For a long time `sample()` from pure noise produced grey mush: standard
deviation 0.030 against a real frame's 0.274, nine times too flat, while
scoring *well* on `nss` — a flat average sits comfortably near the centre
of any distribution.

Three explanations were tested and two were wrong.

**Not the softmax.** The `draw` parameter picks one neighbour instead of
averaging k of them, and its docstring claims that is what restores lost
detail. Measured at stride 1: `draw=0` gives std 0.0325 and `draw=1.0`
gives 0.0326. A 0.3% difference. Mode-averaging was never the cause.

**Not the schedule.** Twelve times the rungs bought 31% more variance
(0.0597 → 0.0785 from 8 rungs to 96) at twelve times the cost. Whatever
was wrong, it was not that the chain had too few steps to break symmetry.

**Partly the overlap average.** Going from 64× overlap at stride 1 to no
overlap at all at stride 8 moved std 0.033 → 0.100. That is 3× of a 9×
deficit, and it is real — but at stride 8 with `draw=1.0` the output is
literally a mosaic of verbatim real patches, and it was *still* 2.7× too
flat.

The residual is structural, and once stated it is obvious. **An 8×8 patch
cannot express image-scale layout.** On a 96×128 canvas it is 0.4% of the
frame, so nothing in the index knows where a horizon goes. At σ larger
than the data's own standard deviation the posterior mean given pure noise
*is* the dataset mean — that is the correct answer, not a defect.
Retrieval against a random query returns whatever sits nearest the data
centroid, the flat patches; the next rung queries a flat state and
retrieves flat patches again. Every step is right and the fixed point is
grey.

`cascade()` fixes it by starting small, which is how texture synthesis and
cascaded diffusion both solve the same problem. On a 12×16 canvas an 8×8
patch covers a third of the frame, so it *is* a layout:

| route | std | octave |
|---|---|---|
| real frame | 0.274 | 0.0019 |
| flat, 8 rungs | 0.060 | 0.0325 |
| flat, 96 rungs | 0.079 | 0.0146 |
| **cascade 12×16 → 96×128** | **0.163** | **0.0042** |

The shape of it is the confirmation: the 12×16 level alone reaches 0.156
in four hundredths of a second, and every finer level *holds* that
variance rather than decaying it.

One caveat that matters for reading these numbers. The eight-frame bank
used here is drawn from different videos, and the sampler locks onto one
of them — a mode, which is what an unconditioned sampler should do. Scored
against the source it actually matched rather than against the
highest-contrast frame in the set, the cascade reaches **84% of the right
variance**, not 59%.

What remains is not variance, colour or spectrum. It is that the output is
plausible *texture with no objects in it*, and that is the honest ceiling
of a patch prior with no conditioning signal. The index has no concept of
a boy. Supplying one is what `concept.py` and an anchor render are for.

## 6. What this is not

It is not a diffusion model, and it is not a replacement for one. It has
no learned prior, so it cannot generalise beyond what the index contains,
and it cannot be prompted with language.

It is not free. "No trained weights" becomes "a large index of real
images", which is a different cost, not an absent one — in storage, in
licensing, and in the provenance obligations that come with using other
people's pictures. Every output carries a record of which sources it drew
on, for that reason.

And it will copy if the σ schedule is wrong. The effective-neighbour
count is reported at every step precisely so that copying is visible
rather than discovered by someone else later.

---

## Prior art

The parts are all known and none are claimed here.

Annealed Langevin and score-based generation: Song & Ermon, 2019.
Tweedie's formula and empirical Bayes denoising: Robbins, 1956; Miyasawa,
1961. Synthesis by patch retrieval: Efros & Leung, 1999; Efros & Freeman,
2001; Hertzmann et al., 2001; Barnes et al., 2009 (PatchMatch). Non-local
means and BM3D: Buades et al., 2005; Dabov et al., 2007. Using an
arbitrary denoiser as a prior inside an iterative scheme: Venkatakrishnan
et al., 2013 (Plug-and-Play); Romano et al., 2017 (RED). Retrieval
alongside a trained diffusion model: Blattmann et al., 2022; Sheynin et
al., 2022. Gradient guidance from an embedding loss: CLIP-guided diffusion.

What is put together here, and what is worth defending:

> a fully training-free sampler in which the score *is* the retrieval, the
> index is annealed with σ because the mathematics forces it, the
> conditioning comes from a procedural render rather than from language,
> and every step reports whether it is copying — running on a CPU, inside
> a toolkit that already supplies the geometry.

See [MEASURE.md](MEASURE.md) for why the reporting is not optional,
[DIFFUSION.md](DIFFUSION.md) for the gap this is meant to close, and
[BRIDGE.md](BRIDGE.md) for how foreign pixels are accounted for once they
are in a frame.
