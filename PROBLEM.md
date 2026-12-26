# Open problems: retrieval-guided synthesis

**A research brief.** What is settled, what is not, and what to go and read.

Companion to [SYNTHESIS.md](SYNTHESIS.md). Written so it can be worked on
by someone who has not read the code.

---

## Where it stands

The mechanism is built and works. `skarla/synth.py`, about 500 lines of
numpy, no trained weights, no GPU.

**Settled, with numbers.**

| claim | evidence |
|---|---|
| retrieval *is* the score of the kernel-smoothed data distribution | 8.4e-10 against a numerical gradient of `log p_σ` |
| the posterior mean is a strong denoiser | +18.7 dB at σ=0.05, +26.1 dB at σ=0.40, on a held-out frame |
| detail transfers while geometry is held exactly | detail ×2.4, drift 0.035, colour drift 0.001 |
| **the index decides realism, not the sampler** | same code, same settings: procedural index → realism 0.082 (*worse* than the 0.118 render); real-footage index → **0.211** |

That last row is the result the whole brief hangs on. Nothing about the
algorithm changed between those two numbers. Only the contents of the
index did.

**Three bugs, each found by measurement rather than by looking, each
worth knowing because they are the natural mistakes.**

1. Langevin with two iterations per rung returns confetti: the injected
   noise outweighs the drift 2.6× at σ=0.5, and Song & Ermon run ~100
   iterations per rung to absorb that. Replaced with the ancestral
   sampler, which is exact here because retrieval gives the exact
   posterior mean, and converges in one pass.
2. Matching raw patches turns a purple sunset beige, because the score is
   correctly pulling toward an index that happens to be grey stone.
   Normalising each patch by its own mean and contrast fixes it and
   multiplies the effective index size, since every entry then serves
   every colour.
3. The softmax temperature cannot be carried over from pixel space once
   patches are normalised. First attempt was 10⁶ too cold — an argmax,
   which copied one patch and tiled it. Second was too hot — a flat
   average of all twelve. Fixed by **removing the parameter**: bisect the
   per-patch temperature to hit a target `exp(entropy(w))`, which is
   t-SNE's perplexity calibration. Scale-invariant over 8 orders of
   magnitude.

---

## What the architecture already answers

Worth stating so nobody researches a solved problem.

The classical objection to local patch priors is **global coherence**: a
12×12 patch has a 12-pixel receptive field and cannot know that the thing
it is part of is a face. A diffusion U-Net has a global receptive field,
and that is a large part of what the training buys.

Here, global coherence comes from somewhere else entirely — **the
procedural render supplies it**. Geometry, layout, camera, motion and
timing are produced exactly, by code, and back-projection pins everything
coarser than a chosen radius to that render. The index is only ever asked
"what does this surface look like close up".

So the hard open problem in training-free synthesis is sidestepped rather
than solved, and the remaining problems are narrower. They are also, in
consequence, the ones actually worth money.

---

## Problem 1 — averaging is still the dominant blur — **solved, by not averaging**

> Resolved below, under "Problem 1 and 6". The fix was not a better
> blend; it was stride 4 instead of stride 2, which removes three
> quarters of the overlap. Everything in this section describing
> attempts to *restore* the lost energy is kept because all of them
> failed in the same instructive way.


**Statement.** Each output pixel is a weighted mean of up to p² patch
opinions (144 at p=12). Even with perfectly sharp retrievals, a mean of
144 plausible patches has less high-frequency energy than any one of
them. Weighting by match confidence and rescaling the detail layer's
contrast recovers some of it; neither is principled.

**Why the obvious fix fails.** Taking the single best patch per pixel
(winner-take-all) produces visible mosaic seams, which is why averaging
was adopted in the first place.

**Directions to read.**
- Efros & Freeman 2001, *Image Quilting* — minimum-error boundary cut
  through the overlap region. The classical answer, and it is a dynamic
  program, so it is cheap.
- Kwatra et al. 2003, *Graphcut Textures* — the same idea as a min-cut,
  better seams.
- Kwatra et al. 2005, *Texture Optimization* — an EM formulation that
  alternates between patch assignment and image estimate; this is close
  to what is implemented here and may just be the right objective.
- Keywords: *minimum error boundary cut*, *graph cut texture synthesis*,
  *patch-based optimisation EM*.

**What was built, and what it measured.** Variance-preserving blending
(Heitz & Neyret 2018) went in first, because it is one line and needs no
extra compute. For weights normalised to sum to one, the plain average
has its deviation from the local mean shrunk by `sqrt(sum(w**2))`;
dividing that back out restores the variance exactly:

    Y = mu + (m - mu) / sqrt(sum(w**2))

and the factor is `sqrt(n_eff)` with `n_eff = (sum w)**2 / sum(w**2)` —
the effective number of patches covering that pixel. So it is computed
per pixel, not tuned, and it correctly weakens at the borders where
fewer patches overlap. It is `synth._unpatch_weighted(..., vp=)`.

Measured against the old confidence-weighted average, scored by the new
metric from problem 2 (lower is better, real footage sits at 3.146):

| aggregation | distance | `hf_ratio` | detail | drift | factor |
|---|---|---|---|---|---|
| real footage (target) | 3.146 | 0.125 | — | — | — |
| raw render | 6.389 | 0.244 | 1.00 | — | — |
| weighted average, gain 1 | **3.959** | 0.166 | 0.72 | 0.015 | — |
| weighted average, gain 3 | 6.350 | 0.090 | 1.45 | 0.041 | — |
| variance-preserving, capped at 2 | 4.161 | 0.129 | 0.87 | 0.019 | 2.00 |
| variance-preserving, uncapped | 12.735 | 0.110 | 3.67 | 0.109 | 3.90 |

Three things fall out of that table, and two of them were not expected.

**The independence assumption is the binding one.** Heitz & Neyret blend
*independent realisations*; the 144 patches covering a pixel are 144
estimates of the same content, so they share signal and the true
shrinkage is far less than `sqrt(n_eff)`. Uncapped, the correction
triples the detail and triples the distance with it. Capped at 2 it is
competitive. The cap is doing the work the correlation structure should
be doing, which means the honest version of this needs the *effective*
shrinkage measured rather than derived — the correlation between
overlapping patch estimates is computable, and that is the next move.

**On this anchor, blur is not the problem — aliasing is.** The raw
render's `hf_ratio` is 0.244 against real footage's 0.125. It has
*twice* the high-frequency energy of a photograph, because procedural
geometry produces hard edges and the renderer's anti-aliasing is not a
camera's. So "the averaging blurs it" was the wrong diagnosis for this
image, and the sweep's winner has *less* detail than the render it came
from (0.72×) while scoring much better. Problem 1 is real where the
anchor is genuinely soft; it is not what limits this particular picture.

**What retrieval actually buys is statistical, not energetic.** The
winning run reduced detail and still moved from 6.389 to 3.959. The
score improved because the *shape* of the local statistics became
natural — MSCN tails and neighbour correlations — not because detail was
added. That is a more interesting claim than the original one, and it
suggests the right objective for aggregation is distributional
agreement, not sharpness.

**Test that would still settle the original question.** On an anchor
that is genuinely soft (a real frame, blurred, so the missing detail is
known), does seam-cut aggregation beat both routes on distance at equal
drift? That isolates blur from aliasing, which the vista anchor does
not.

---

## Problem 2 — a trustworthy objective for "photoreal" — **SOLVED**

**The statement, as it stood.** This was the blocker: nothing else could
be tuned until the metric stopped rewarding grain.

`realism.score` is a no-reference statistic over black point, white
point, clipping, highlight rolloff and the luma/chroma noise ratio. It is
a good *camera* check and a bad *photograph* check. On the best run it
reported **0.2504 for the refined render against 0.2452 for the real
footage the index was built from** — an output cannot be more
photographic than the photographs it was assembled out of, so the metric
was being gamed, and `gain=3.0` winning every sweep said how.

*(One correction to the first draft of this brief, which claimed the
failure was that grain-only scored too high. Measured: `realism.score`
ranks a grain-only render last, correctly, at 0.0042. Its actual failure
is the row above — refined above real — which is subtler and worse,
because it is the comparison every sweep is implicitly making.)*

**The fix,** in `skarla/nss.py`, following Mittal, Soundararajan & Bovik's
NIQE (2013) and the BRISQUE features (2012). Divide out the local
contrast, then measure the *shape* of what is left:

1. **MSCN.** `I' = (I - mu) / (sigma + C)` over a 7×7 Gaussian window.
   This throws away brightness and contrast — the part a render gets
   right trivially — and keeps only local distribution shape.
2. **Eighteen numbers per scale.** A generalised Gaussian fitted to the
   MSCN coefficients (2 parameters, by moment matching), and an
   asymmetric generalised Gaussian fitted to the product of each
   coefficient with its neighbour in four directions (4 each). Two
   scales, so 36 in all.
3. **Fitted per block**, keeping the sharpest 60%, so a handful of
   photographs yields enough samples for a covariance.
4. **Mahalanobis distance** to the reference Gaussian. Lower is better —
   the opposite convention from `realism.score`, deliberately, so the two
   cannot be confused.

**Why grain cannot game it.** The pairwise products are the trap. In a
natural image neighbouring coefficients co-vary, and the product
distribution is asymmetric — neighbours agree more often than they
disagree. Independent noise samples agree exactly as often as they
disagree, so grain drives that asymmetry to zero and flattens the tails
at the same time. Adding grain therefore moves an image *away* from the
natural manifold while adding high-frequency energy, which is precisely
the confusion that broke the old metric.

**The gate, run on held-out frames** — the model fitted on real frames
1–8, scored against frames 9–14 which it never saw:

| image | Mahalanobis distance | `hf_ratio` |
|---|---|---|
| real footage, held out | **2.893** (6-frame mean 3.146) | 0.138 |
| refined render | 5.122 | 0.351 |
| raw render | 6.389 | 0.244 |
| grain only | **43.572** | 1.332 |

`real < refined < raw < grain` — **PASS**, and not narrowly: the
grain-only render is 8.5× further out than anything else. The free
sanity check, `hf_ratio` (top-octave over mid-band FFT energy), catches
it independently at a 10× overshoot.

**It immediately reversed a tuning decision.** Re-scoring the aggregation
sweep, the setting the old metric liked best (`gain=3`, old score 0.1616)
is the new metric's *worst* (distance 6.350), and the setting it liked
least (`gain=1`, old score 0.0811) is the best (3.959). Every sweep run
before this was optimising the wrong thing, as suspected.

**Still open.** The metric is fitted to *these photographs*, not to
photography. That is honest but narrow: a model fitted on one piece of
footage will mark a correctly-rendered different scene as unnatural. A
pooled model over a wider corpus, or the distance-to-manifold measure
below, would generalise.

**Worth reading next.** Lee, Pedersen & Mumford 2003, which found that
high-contrast 3×3 natural patches concentrate on a 2-D Klein bottle
inside the 7-sphere; Portilla & Simoncelli 2000, a texture model as joint
wavelet statistics, which is both a metric and a synthesis method.

---

## Problem 3 — speed — **largely closed, and not by the thing expected**

> Two measurements closed most of this, and neither was the Rust kernel
> that was planned for it. Stride 4 instead of stride 2 is five times
> faster *and* better (see "Problem 1 and 6"), because the overlap it
> removes was destroying the output's high frequencies. The kernel adds
> about six times on top of that, but it is a faster implementation
> rather than a smarter search -- a pass of its sequential scan finds
> less than a pass of jump flooding, which the measurement in RUST.md
> sets out. It is therefore opt-in: `nnf.search(..., core=True)`.
>
> Together: an 854x480 frame went from 36.1 s to about 2 s in pure
> NumPy, and under a second with the kernel.

## Problem 3 — speed

**Statement.** Exact k-NN is O(N) per query and every pixel is a query.
Measured on a 72,000-entry index:

| stride | 96×128 | extrapolated 1080p, 5 rungs |
|---|---|---|
| 1 | 14.0 s | **3.3 hours** |
| 2 | 2.8 s | 0.6 h |
| 3 | 1.3 s | 0.3 h |

A frame of video has to cost seconds, not hours.

**What was built.** `skarla/nnf.py`: a dense, coordinate-aware bank and
PatchMatch over it (Barnes et al. 2009). Two details earned their place
the hard way.

*The bank has to be dense.* A randomly sampled index has no neighbours
to propagate from, so entries are stored for **every** patch position of
every source frame, laid out as one flat table where row
`offset[j] + sy*wp[j] + sx` is position (sy, sx) of image j. Matches are
then integers and propagation is arithmetic. Only the 32-dimensional
projection is stored — 267 MB for 2.0 M entries, against 3.4 GB for the
raw patches.

*Whole-array shifts are not jump flooding.* The first version propagated
by rolling the field one cell in each of four directions per pass. That
moves information one cell per pass, and the query grid is 235 cells
wide, so after four passes it was **11.2× worse** than exact search.
Hopping by halving distances (128, 64, … 1) crosses the grid in
`log2(width)` rounds at the same cost per round, and the long hops only
need running on the first pass. That one change took the ratio from
11.155 to 1.454.

**Measured**, 2.0 M-entry bank (12 frames at 480×360), 41,125 queries
per frame at stride 2:

| route | time per frame | vs exact | match quality | exact matches |
|---|---|---|---|---|
| exact k-NN (matmul) | **1,276 s** | 1× | 1.000 | 100% |
| PatchMatch, 2 passes | 10.5 s | **122×** | 1.454 | 8% |
| PatchMatch, 4 passes | 14.9 s | 86× | 1.274 | 26% |
| PatchMatch, 6 passes | 18.5 s | 69× | 1.234 | 32% |

"Match quality" is the ratio of the found squared distance to the true
nearest neighbour's, on a sample verified against brute force —
`nnf.accuracy`, so the cost of being approximate is a number rather than
a hope.

**Still open, and this is the part to research.**

1. ~~**Does an approximate match hurt the picture?**~~ **Answered, and
   the answer inverts the question** — see problem 11 below. It helps.
   One propagation pass, at 4% top-k recall, gives a *better* frame than
   exact search, and output quality degrades monotonically as the search
   improves. So the error budget is not "how much approximation can be
   tolerated" but "how little search is enough", and 1.7 seconds against
   176 is the real number.
2. **1080p is still not seconds.** 480p costs 15 s; 1080p is nine times
   the pixels, so ~135 s a frame, times the rungs. PatchMatch cut the
   per-query cost by two orders of magnitude; the per-frame cost now
   scales with pixel count and needs the next order from somewhere else.
   Coarse-to-fine is the obvious source — solve the field at quarter
   resolution and upsample it as the initialisation, which is standard
   and not yet done here.
3. **Memory, which turned out to bite before speed did.** A single
   854×480 frame peaked at **6.4 GB** and the machine killed a
   measurement run mid-sweep — silently, with no traceback, which is
   how that failure presents and why it took a deliberate
   `ru_maxrss` probe to find.

   The obvious suspect was `_dist`, which materialises a
   `(gy, gx, m, d)` candidate tensor: 756 MB per gather at m=60, with
   several live during a merge. Evaluating it in strips of grid rows is
   correct and is now done — and it moved the peak from 5.65 GB to
   6.42 GB, i.e. not at all. The binding allocation was somewhere else
   entirely: `Bank.pixels` fetches the raw pixels of all k candidates
   per query, 98,514 × 12 × 432 floats = **2.0 GB**, doubled by
   normalising them. It also did so with a Python loop over 1.2 million
   rows, which was most of a 348-second frame.

   Fancy-indexing the fetch and averaging the candidates in chunks
   takes the peak to **1.02 GB**, of which 0.54 GB is the bank itself —
   so the per-frame working set is about 480 MB and is now flat in
   frame size rather than growing with it. 1080p is a memory
   non-problem; before this it would have wanted ~30 GB.

   The lesson is the one that keeps recurring in this document: the
   plausible explanation was wrong and a five-line measurement settled
   it in a minute. Profiling beats reasoning about allocations, every
   time.

4. **The per-query cost is still 500–900 distance checks.** Classic
   PatchMatch quotes closer to 20, because its propagation is sequential
   and ours is a vectorised approximation of it. A Rust kernel doing the
   real sequential scan is the obvious fix and the project already has a
   Rust core to put it in.

**Directions to read.** Product quantisation (Jégou et al. 2011), HNSW
(Malkov & Yashunin 2016); coherence-based synthesis (Ashikhmin 2001) —
only consider candidates adjacent to the neighbours' matches; the
multi-resolution formulation in Barnes' thesis.

---

## Problem 4 — temporal coherence — **resolved: keep the seed, drop the bonus**

**Statement.** Was: untested. Each frame retrieved independently will shimmer,
because a surface's nearest patch changes between frames even when the
surface does not.

**What was built.** `nnf.warp_field` carries a field to the next frame
along `flow.py`'s output, and `nnf.hysteresis` keeps the carried-over
patch where its distance is within `(1 + lam)` of the best found.
`nnf.sequence` runs a whole shot that way: the first frame pays the full
search, every later frame starts from its predecessor, warped.

**Two bugs worth recording, because both produced encouraging numbers.**

1. *The hysteresis bonus was subtracted from the stored distance.* So
   the field reported distances below brute force's — ratio **0.838**,
   which is arithmetically impossible and therefore easy to catch. A
   smaller bonus would simply have looked like an improvement. The
   stored distances become the softmax weights downstream, so the
   corruption would have silently over-weighted whatever the bonus
   favoured. Selection key and carried value are now separate.
2. *The bonus was applied at seeding, then overwritten.* Two full passes
   of propagation and random search found better matches everywhere and
   forgot the preference: **0.0%** of positions kept their previous
   patch, and warm match quality equalled cold (1.397 against 1.395).
   The bonus was real; the search simply out-competed it. It now runs
   *after* the search, which is the comparison that was always intended.

**And one measurement error of method, which invalidated a whole run.**
The first temporal test used the twelve frames already extracted for the
index. Those were sampled *across* the video, not consecutively, so the
flow between them was meaningless — mean |v| clipped at 90 px and a
"shimmer floor" of 0.290, against 0.0075 for genuinely adjacent frames.
Every temporal number from that run was noise. Extracting consecutive
frames is a one-line change and checking that the flow is small is a
one-line assertion; neither was done until the numbers looked wrong.

**Measured**, on six consecutive frames, refining each against a
1.6 M-entry bank. Shimmer is the frame-to-frame change that the flow
does *not* explain — warp frame *n+1* back onto frame *n* and take the
mean absolute difference, so real motion cancels and only flicker is
left:

| route | shimmer | vs the footage's own floor | NSS distance |
|---|---|---|---|
| source footage | 0.00752 | 1.00× | — |
| refined, independent per frame | 0.00576 | 0.77× | **3.906** |
| refined, warm-started, `lam` 0.0 | 0.00527 | 0.70× | 4.219 |
| refined, warm-started, `lam` 0.25 | 0.00526 | 0.70× | 4.202 |
| refined, warm-started, `lam` 0.60 | 0.00525 | 0.70× | 4.219 |

**This does not support the claim this section used to make.** Warm
starting buys a **9%** shimmer reduction over independent per-frame
retrieval (0.00527 against 0.00576) and costs NSS quality (4.21 against
3.91). Raising `lam` from 0 to 0.6 takes the fraction of positions
holding their previous patch from 0% to 93% on the first step and
changes shimmer by 0.4%. The mechanism works exactly as specified and
the specification does not matter much.

Two honest readings of that, and they are not exclusive.

*The test may be the wrong one.* It refines **real footage**, whose
anchor is already temporally coherent, so there was little shimmer to
remove — both routes come out *below* the source's own floor, because
back-projection pins the low frequencies and the detail comes from a
static bank, which smooths in time by construction. The intended use is
refining a **procedural render**, where the anchor is exactly coherent
and any shimmer introduced is the method's own fault. That test has not
been run and is the next thing to do.

*Or the advantage may be smaller than claimed.* Overlap-averaging 144
patches per pixel already averages away most of the per-patch choice, so
which patch won matters less than the architecture assumed. If that is
the explanation, then "temporal coherence is this method's clearest
advantage over diffusion" is overstated, and this document should say
so — which it now does.

**What would settle it.** Refine a *rendered* shot rather than footage,
and measure shimmer against the render's own floor. If warm starting
matters anywhere it matters there, where the anchor contributes no
flicker of its own and all of it comes from retrieval.

**Partly run.** Eight consecutive frames of 2D animation — drawn, so the
anchor is rendered rather than photographed — refined against a 1.3 M
entry bank built from photographic frames:

| route | shimmer | vs the render's floor | NSS | `hf_ratio` |
|---|---|---|---|---|
| the rendered anchor | 0.00512 | 1.00× | 4.405 | 0.1658 |
| refined, independent per frame | 0.00467 | 0.91× | **3.389** | 0.0844 |

The warm-started comparison is still running; this row is reported
because it is the clearest evidence for the thesis so far, and it does
not depend on the temporal question. **On a rendered anchor the method
moves NSS distance from 4.405 to 3.389**, against real footage's own
range of 2.893–3.146 — it closes most of the gap to photographic
statistics, which it never did on footage that was already photographic.
That is the use the architecture was designed for and the first test of
it on the right kind of input.

It also reproduces problem 7 from the other side, and overshoots:
`hf_ratio` goes 0.1658 → 0.0844 where real footage sits at 0.125. The
rendered anchor has 1.33× too much high-frequency energy and the
refinement leaves it with 0.68× too little, which is the near-duplicate
blur of problem 11 arriving on cue. The two problems are the same
problem seen from either end, and a correct fix lands between them.

**A smaller finding, in passing.** The fraction of positions that hold
their patch tracks the flow magnitude almost exactly inversely — flows
of [0.47, 2.91, 1.43, 2.17, 1.11] px gave hold rates of
[0.66, 0.08, 0.18, 0.09, 0.18]. `warp_field` rounds to integer patch
positions, so at stride 2 a sub-pixel flow is rounded to the nearest
2 px and fast motion destroys the correspondence it was supposed to
preserve. Sub-pixel warping of the field is the obvious fix and is not
done.

**Resolved, by separating the two things the warm start does.** The
sweep above confounded them. Carrying a field forward does two
independent jobs: it *seeds* the next frame's search from a good guess,
and it *holds* patches whose carried distance is within `(1 + lam)` of
the best found. `lam = 0` keeps the seeding and switches the holding
off, which is the control the earlier run never had. Six consecutive
frames of `anime3.mp4` at 854x480 against a 1.31M-entry bank, scored
with `nss.pool_distance` so the sequence is judged collectively:

| route | secs | shimmer | x floor | pooled nss | hf | held |
|---|---:|---:|---:|---:|---:|---|
| anchor | — | 0.00584 | 1.00 | 2.131 | 0.1649 | — |
| independent | 214.5 | 0.00527 | 0.90 | 2.000 | 0.0590 | — |
| **warm, lam 0.0** | 236.3 | **0.00408** | **0.70** | **1.965** | 0.0500 | **0%** |
| warm, lam 0.25 | 260.9 | 0.00404 | 0.69 | 1.970 | 0.0504 | 63–96% |
| warm, lam 0.60 | 244.9 | 0.00404 | 0.69 | 1.971 | 0.0505 | 66–98% |

**The whole effect is in the seed.** `lam = 0` holds not one position
out of 205,000 and still removes 23% of the shimmer, while raising the
hold rate to 98% buys a further 1% and costs 10–20% more time. The
mechanism is not persistence; it is that PatchMatch's trajectory is
path-dependent, so two frames started from the same field converge to
similar fields even when neither keeps a single patch. Coherence comes
from the search, not from the memory.

This also retires the sub-pixel `warp_field` complaint above. Rounding
to integer patch positions degrades the *hold rate*, and the hold rate
turns out not to matter, so sub-pixel warping would be work spent on the
half of the mechanism that does nothing. The recommendation is the
simpler one: default `lam = 0`, keep `warp_field` as a seed, and leave
`hysteresis` available but off.

What remains open here is the `hf` column, not the shimmer column: every
route overshoots, 0.1649 down to 0.0500 against the reference's 0.125.
That is problem 7, and it is handled there.

**Directions to read.** Bousseau et al. 2007 on temporally coherent
stylisation; Kwatra et al. 2005 texture optimisation extended over time;
*Stylizing Video by Example* (Jamriška et al. 2019) — very close to this
architecture, with a guide channel and temporal constraints.

---

## Problem 1 and 6 — **found: it is the overlap, and the instrument**

The 2x2 in problem 7 showed the output's spectrum owes nothing to the
anchor's, so the loss had to be happening during assembly. Assembly
averages twice: spatially, where at patch 12 and stride 2 every pixel is
the mean of 36 overlapping patch opinions, and within each of those
opinions, which is itself a softmax over k=12 retrieved candidates.
Sweeping both separates them. One 854x480 frame, 1.31M-entry bank:

| stride | secs | nss | hf_ratio | top octave vs reference |
|---:|---:|---:|---:|---:|
| 2 | 36.1 | 3.076 | 0.0577 | 0.11x |
| 4 | 11.0 | 2.643 | 0.1226 | 0.26x |
| 6 | 3.6 | 2.338 | 0.1606 | 0.33x |
| 8 | 2.0 | 2.312 | 0.2032 | 0.52x |
| 12 | 1.1 | 2.800 | 0.2096 | 0.60x |

Stride moves the top octave 5.5x. Collapsing the softmax at stride 2
(perplexity 6 to 1) moves it 1.3x, 0.00034 to 0.00044. **Spatial overlap
is the guilty stage**, and the answer to problem 6 is that the
overlapping estimates are so strongly correlated that averaging them
buys nothing and costs the top octave.

There is no bank deficit behind it: at stride 12, k=1 reaches 1.22x the
reference's top-octave fraction and perplexity 1 reaches 1.25x. The bank
holds more high-frequency energy than the reference has. It is being
averaged away, not missing.

**Every attempt to put it back afterwards failed the same way.** Three
independent mechanisms, one signature -- the number lands on target and
the picture gets worse:

| route | nss | hf_ratio | octave vs ref |
|---|---:|---:|---:|
| output, stride 2 | **3.076** | 0.0577 | 0.11x |
| driven to the bank's octave spectrally | 5.910 | 0.5362 | 1.00x |
| deviation rescaled, `gamma` 0.5 | 5.365 | 0.0804 | 0.97x |
| `vp` 1.0 uncapped (measured earlier) | 12.735 | — | — |

Scaling what survived averaging restores power without restoring
structure: it amplifies residual. The only thing that has ever worked is
not destroying it, which means reducing overlap.

**Then the instrument turned out to be wrong again, and only partly.**
Five frames of two content types, scored by natural-scene distance, gave
an optimum at stride 8-10 for 2D animation and stride 4 for one 3D
frame, and on a third frame stride 2 scored 7.371 against an anchor of
1.185 -- refinement making a frame six times worse. That frame is 54%
flat (local sd below 0.01), and MSCN divides by that sd. Varying its
variance floor `C1`:

| C1 | anchor | stride 2 | stride 6 | s2 / anchor |
|---:|---:|---:|---:|---:|
| 0.00300 | 1.148 | 10.212 | 1.315 | 8.90x |
| 0.00392 (1/255, standard) | 1.185 | 7.371 | 1.319 | **6.22x** |
| 0.01000 | 0.963 | 1.425 | 1.282 | 1.48x |
| 0.03000 | 0.856 | 1.220 | 1.206 | 1.43x |

A result that moves 6x when a regularisation constant moves by a factor
of 2.5 is not a result about the picture. And the C1-free measures agree
it is not: on that frame stride 2 gives L1 0.00558 at 38.1 dB PSNR with
`hf_ratio` 0.1266 against the reference's 0.1181 -- nearly exact --
while stride 6 gives 0.00752, 35.6 dB and overshoots to 0.1745.

Re-reading the stride sweep at several `C1` says which half survives.
The textured cases hold: 2D animation picks stride 10 at C1 0.0039,
0.01 and 0.03, and the 3D textured frame picks stride 4 at all four
values tested. Only the flat frame migrates. So `C1` was biasing flat
content specifically, not every sweep.

**The settled answer is stride 4.** It is on the reference's `hf_ratio`
for both content types (0.1226 and 0.1007 against 0.1181), it is the
distance-optimal setting for the textured 3D frame at every `C1`, and it
is about five times faster than stride 2. Larger strides score better on
the distance for some content while pushing `hf_ratio` to 1.7x the
reference -- and the distance is the instrument that has now been wrong
twice, so a direct spectral measurement with a known target gets the
casting vote. Stride 12 rebounds everywhere: zero overlap leaves hard
12-pixel tile boundaries, and an artificial step edge is exactly what
natural-scene statistics punish.

**Two knobs that measured well on two frames and failed on five.** A
raised-cosine feather on each patch's own edges, and the `gamma`
exponent replacing `vp`'s linear interpolation, both improved the two
frames they were developed on and then hurt the flat frames: feather 0.5
took one from 2.079 to 4.095. Both are implemented, both default to off,
and the episode is recorded because two frames is how the mistake was
made.

**What was fixed in `nss.py`.** Block selection kept the sharpest 60%
*by rank*, which in a 54%-flat frame still admits a crowd of dead
blocks. NIQE specifies an absolute threshold as well, and `floor` adds
it: a block is kept only if its contrast reaches a share of a peak. Two
details were measured rather than assumed.

The share is 0.25, not the 0.75 that NIQE uses for selecting training
patches out of a corpus. At 0.75 the fitted model keeps 19 blocks for 36
features, which is the rank-deficient covariance that invalidated two
earlier findings arriving by another door:

| floor | model blocks | 9% flat | 54% flat | 69% flat |
|---:|---:|---:|---:|---:|
| 0.00 | 792 | 99 | 99 | 99 |
| **0.25** | **490** | 99 | 67 | 54 |
| 0.50 | 68 | 40 | 6 | 4 |
| 0.75 | 19 | 2 | 2 | 1 |

And the peak is the model's, not the candidate's. Measured against each
image's own maximum the bar moves with whatever is being scored --
refinement smooths an image, which lowers its peak contrast, which
lowers the bar -- so a frame and its own refinement were judged on 17
blocks and 8. `fit` now records one bar, the median across the reference
set of each frame's 95th-percentile block contrast, and every candidate
is held to it.

The effect: the flat frame's knife-edge flattens to 1.38x, 1.38x, 1.55x
across the same `C1` range, the 69%-flat frame's 7.294 anomaly becomes
1.107, and every real frame lands in 1.107 to 3.028 on 54 to 99 blocks.

**One thing this surfaced and did not fix.** A refined frame can score
better than the real footage it was refined from: 1.864 against 3.028 in
`mode="mean"`. That is regression to the reference mean, not a gameable
metric, and the two modes say so between them -- on a frame where
refinement wins the mean comparison 1.848 to 1.920, it *loses* the NIQE
one 1.711 to 1.372, because NIQE penalises the collapsed candidate
covariance that averaging produces. The practical rule: `mode="mean"`
for single-frame diagnostics, `pool_distance` in NIQE mode as the gate.

---

## Problem 5 — the index is the model, and that has consequences

**Statement.** "No trained weights" becomes "a large index of real
images". That is a different cost, not an absent one: storage, and
licensing and provenance for other people's pictures. Retrieval also
copies by construction — the output genuinely contains fragments of the
sources, which is a stronger claim than a diffusion model's statistical
dependence on its training set.

There is a measured reason to think the storage cost is modest. The
intrinsic dimension of normalised 12×12 real patches, by PCA:

| variance captured | dimensions needed |
|---|---|
| 90% | **8** of 432 |
| 95% | 18 |
| 99% | 61 |

The patch manifold is low-dimensional, so coverage should saturate
quickly. **Open question: how many photographs is enough?** Plot output
quality against index size and find the knee. If it is a few hundred
images, this is practical and the licensing is tractable. If it is a
million, it is not.

The provenance side is already half-built: `PatchIndex` records which
source each entry came from, so an output can in principle carry a list
of the images it drew on, and the toolkit already writes provenance into
PNG `tEXt`.

---

## New problems, found by building the fixes

Five of these did not exist before this round of work. Three are
consequences of the fixes, which is the normal way of it; two are
diagnoses that only became visible once there was a metric worth
trusting.

---

### Problem 6 — the correlation between overlapping patch estimates — **measured**

> Answered below, under "Problem 1 and 6": the estimates are correlated
> enough that averaging them buys nothing and costs the top octave, and
> the effective variance exponent that fits the data is 0 -- a plain
> mean -- which is why `gamma` defaults to off.


**Statement.** Variance-preserving blending restores
`sqrt(sum(w**2))` of lost variance on the assumption that the blended
estimates are *independent*. They are not: all 144 patches covering a
pixel are estimates of the same content, so they share signal, and the
true shrinkage is somewhere between 1 (perfectly correlated, nothing
lost) and `sqrt(n_eff)` (independent). Uncapped, the correction triples
the detail and triples the distance to the natural manifold with it; at
`cap=2` it is competitive. The cap is a fudge standing in for a quantity
that is measurable.

**What would settle it.** The pairwise correlation between the estimates
covering one pixel is directly computable — they are all in hand at
aggregation time. The variance of a weighted sum of correlated variables
is `sum_i sum_j w_i w_j rho_ij sigma_i sigma_j`, so the exact correction
factor is available for the price of one extra accumulation. The
question is whether `rho` is stable enough across an image to estimate
cheaply, or whether it has to be computed per pixel.

**Keywords.** *effective sample size under correlation*, *Kish design
effect*, *variance of correlated weighted means*.

---

### Problem 7 — the render is aliased, not blurred

**Statement.** This reverses the premise of problem 1 for
procedurally-rendered anchors, and it was invisible before the metric
existed. The raw render's `hf_ratio` is **0.244** against real footage's
**0.125**: it carries *twice* the high-frequency energy of a photograph.
Procedural geometry produces mathematically hard edges, and the
renderer's anti-aliasing is a box filter over samples, not a lens plus a
sensor plus a reconstruction filter. So the thing that reads as
"computer-generated" in a skarla frame may be excess high frequency
rather than missing detail — the opposite of what the architecture was
built to fix.

**What was built: `skarla/spectrum.py`.** A camera's modulation transfer
function is the combined frequency response of everything between the
scene and the file — lens diffraction, the optical low-pass filter, the
finite area of a photosite, the demosaic — and it rolls off smoothly to
near zero at Nyquist. A renderer that point-samples has none of it, so
energy above Nyquist folds back as aliasing instead of being attenuated
on the way in. The module measures the roll-off the reference set
actually has and applies it to the anchor before retrieval:

1. Azimuthally average the power spectrum into radial bins, out to the
   corner at `r = sqrt(2)`, using the radius convention `nss.hf_ratio`
   uses so the two modules agree about where the top octave begins.
2. Normalise each curve by its **mid-band** energy — the band
   `hf_ratio` divides by — so neither brightness nor global contrast
   leaks into the measured shape. Only the slope survives.
3. The amplitude gain carrying one shape to the other is the square root
   of their ratio, since power goes as amplitude squared. Anchor it to 1
   across the mid band and below, smooth it, and make it monotone
   non-increasing, because a real MTF is and because per-bin ratios are
   noisy enough to comb-filter if trusted literally.
4. Clip it to **at most 1 everywhere**. This is the whole difference
   between modelling a lens and inventing detail: a filter that boosts a
   deficient band amplifies whatever noise lives there, which is how an
   image gets worse while its numbers improve.

Applied radially and zero-phase, so it blurs without moving an edge —
checked directly on a step, whose 50% crossing stays at x=63 with a
symmetric residual of 4.8e-7. That matters because the anchor has to
stay pixel-aligned with a flow field measured before filtering.

**Measured, on six frames of `anime3.mp4` against the reference clip.**
The fit takes 0.29 s.

| alpha | octave | hf_ratio | pooled nss |
|---:|---:|---:|---:|
| 0.00 (raw) | 0.0036 | 0.1649 | 2.131 |
| 0.50 | 0.0032 | 0.1381 | 2.089 |
| **1.00** | 0.0029 | **0.1188** | **2.054** |
| 1.50 | 0.0026 | 0.1040 | 2.035 |
| 2.00 | 0.0023 | 0.0922 | 2.023 |

At `alpha = 1` the anchor lands on the reference's `hf_ratio` almost
exactly — 0.1188 against 0.1252 for held-out reference frames — and the
natural-scene distance improves without retrieval being involved at all.

Three controls, because a low-pass improving a sharpness statistic is
not news:

- **It is not "any blur helps".** A Lanczos 2x down-and-up, which
  destroys `hf_ratio` to 0.0097, makes the distance *worse* (2.224
  against 2.131 raw). The shaped roll-off is doing something a generic
  blur does not.
- **It does not memorise the clip it was fitted on.** The filter fitted
  on frames 1–6 and applied to unseen frames 7–10 moves them 0.1675 →
  0.1207 and 2.235 → 2.136.
- **It is a no-op on an image that already matches.** Fitted from a
  reference frame to its own set, it leaves the distance at 1.121 →
  1.122 and `hf_ratio` at 0.0896 → 0.0896.

**And then the claim that matters failed.** Measuring the anchor's own
score after filtering proves only that a low-pass changes a spectrum.
The actual claim was that retrieval wastes its budget fighting aliasing,
and that an anchor already on the reference's roll-off would let it fix
something else. The 2x2 that separates prefiltering from retrieval —
same bank, same search, one 854x480 frame of `anime3.mp4` — says no:

| anchor | anchor nss | anchor hf | out nss | out hf | out octave |
|---|---:|---:|---:|---:|---:|
| raw | 5.743 | 0.1644 | **3.076** | 0.0577 | 0.00034 |
| alpha 0.5 | 4.855 | 0.1386 | 3.096 | 0.0576 | 0.00034 |
| alpha 1.0 | 4.392 | 0.1200 | 3.114 | 0.0575 | 0.00034 |
| alpha 2.0 | 3.945 | 0.0942 | 3.130 | 0.0575 | 0.00034 |

Prefiltering buys 24% on the anchor. Retrieval buys 46%. **They do not
compose.** The output's `hf_ratio` is 0.0575–0.0577 and its top-octave
fraction is 0.00034 in every arm, identical to five decimal places,
whatever spectrum the anchor arrived with. Retrieval does not inherit
the anchor's spectrum; it overwrites it with the bank's, and then the
aggregation step decides the result.

So the blur is strictly a property of **overlapping-patch averaging** —
problems 1 and 6 — and that is now established by elimination rather
than argued. No amount of work on the anchor's spectrum will move it.

Two smaller things fall out. First, prefiltering mildly *hurts* the
output, monotonically in alpha (3.076, 3.096, 3.114, 3.130). A plausible
mechanism is that the anchor's high frequencies are what PatchMatch
discriminates candidates by, so attenuating them makes the query less
distinctive — untested, and the test is cheap: record the mean matched
`d2` against alpha. Second, the prefilter is still worth keeping for the
case where retrieval is skipped, since it is 24% for 0.29 s.

**Problem 8's control variable, used as an actuator, is a trap.** The
obvious follow-up — refine, then drive the output's top octave back to
the bank's figure — was run, and it is the module's own warning arriving
in person:

| route | nss | hf_ratio | octave |
|---|---:|---:|---:|
| output, raw anchor | 3.076 | 0.0577 | 0.00034 |
| the same, octave-matched to the bank | **5.910** | **0.5362** | 0.00311 |

It hits the target to within 0.3% and nearly doubles the distance, with
`hf_ratio` at 4.5x the reference's 0.118. Raising a band with nothing
left in it amplifies the noise that remains. `octave()` is sound as a
target to compare against and unsound as a corrector in the boost
direction; the measurement is now in its docstring.

**Still open.** The metric keeps improving past the point where
`hf_ratio` matches: `alpha = 2` scores better (2.023) while sitting at
0.0922, well below the reference's 0.125. Either the distance partly
rewards softness, or the mid band is also mis-shaped and a monotone
MTF-style filter is the wrong family to fix it with. The honest reading
is that `alpha = 1` is the defensible setting — it is the one with a
measured target — and anything beyond it is tuning to the metric.

**Why it matters more than it sounds.** Every sweep so far has been
adding detail to an image that already has too much of it in the wrong
places. If this is right, the first move on a render is to *remove*
high-frequency energy with a camera-accurate reconstruction filter, and
only then put photographic detail back.

**Directions to read.** Lens MTF and the optical low-pass filter; sensor
fill-factor as a box convolution; Mitchell-Netravali reconstruction
filters; the sampled-signal treatment in Glassner's *Principles of
Digital Image Synthesis*. skarla has `camera.py` already — the question
is whether its MTF model is being applied at render time or only as a
post effect.

**Test.** Does applying a measured MTF to the raw render move
`hf_ratio` to 0.125 and the NSS distance down, before any retrieval
runs at all?

---

### Problem 8 — detail is the wrong control variable

**Statement.** The winning run in the aggregation sweep has **less**
high-frequency detail than the render it started from (0.72x) and is
far closer to the natural manifold (3.959 against 6.389). Retrieval
improved the picture by making the *shape* of its local statistics
natural — MSCN tails, neighbour correlations — not by adding energy.

So `detail_x`, which every sweep in this project has been steered by, is
not the objective. It is not even monotonically related to the
objective. What is the right knob? Right now the parameters (`gain`,
`vp`, `cap`, `keep`) are all energy controls, and none of them is a
statistics control.

**What was built.** `spectrum.octave()` measures the fraction of a
frame's power sitting in its top octave, and `spectrum.match_octave()`
drives an image to a target value of it — solving for the band gain in
closed form, then re-solving twice on whatever the smooth shoulder left
behind, since a brick wall in the frequency domain rings in the spatial
one. Unlike `detail_x`, which compares an image to itself one step ago,
this is a property of the distribution, so the target can be measured
off the bank and held to. `Filter.at(alpha)` gives the same thing as a
continuous knob, `H(r)**alpha`, with 0 the untouched anchor and 1 the
reference's own spectrum.

That is a control variable, not yet a demonstration that steering by it
beats steering by energy. The sweep that would show it is the one in
problem 7.

**What would settle it.** A parameterisation whose knob is
distributional: match the output's MSCN distribution to the reference's
directly, by histogram or by moment, rather than scaling the detail
layer and hoping. That is close to Portilla & Simoncelli's synthesis
formulation, where the parameters *are* the statistics.

**Keywords.** *statistical constraint satisfaction*, *histogram
matching in a steerable pyramid*, *Portilla-Simoncelli texture
synthesis*.

---

### Problem 9 — the metric knows these photographs, not photography

**Statement.** `nss.fit` builds a Gaussian over the statistics of
whatever images it is given. On held-out frames of the same footage it
reports 2.893 against the fit set's own spread, which is the result
that passed the gate — but a model fitted on one piece of footage will
mark a correctly-rendered *different* scene as unnatural, because grass
and brick and skin do not share a covariance.

This bounds how far the metric can be trusted. It is a reliable judge of
"does this look like the footage in the index", which is the question
synthesis is actually asking, and an unreliable judge of "is this
photographic", which is the question the name suggests.

**What would settle it.** Fit the model on a wide corpus and check it
still separates real from grain-only; or replace the Gaussian with a
distance to the *manifold* rather than to a mean. Lee, Pedersen &
Mumford 2003 found that high-contrast 3x3 natural patches concentrate on
a 2-D Klein bottle inside the 7-sphere — a distance to that surface
would be scene-independent by construction, and grain, which spreads
uniformly over the sphere, could not fake it.

**Keywords.** *NIQE pristine model*, *Klein bottle image patches*,
*topological data analysis of natural images*.

---

### Problem 10 — approximate search has no coherence in the image axis

**Statement.** PatchMatch works because neighbouring patches have
neighbouring matches — true along the two spatial axes of a source
image. The bank has a third axis, *which* source image, and that axis
has no coherence at all: nothing about matching frame 3 makes frame 4 a
good guess. Propagation and local random jumps both hold `j` fixed, so
a query position can only ever reach an image its random initialisation
handed it or a neighbour passed along.

Resampling the image at the widest search radius patches this cheaply
and is now in. But it is a workaround for a real structural fact: as the
bank grows from 12 frames to a few thousand photographs, the fraction of
images any position ever examines falls toward zero, and the search
becomes a lottery over sources rather than a search.

**What would settle it.** Give the image axis the structure it lacks —
cluster the bank so that "nearby image" means something, then propagate
along that. This is approximate-nearest-neighbour indexing proper
(HNSW's navigable graph is exactly a learned coherence structure), used
to *seed* PatchMatch rather than to replace it: a coarse graph search
for which region of the bank, then PatchMatch for where in it.

**Keywords.** *HNSW*, *inverted file index with product quantisation*,
*coarse-to-fine ANN seeding*, *coherence in texture synthesis
(Ashikhmin 2001)*.

---

### Correction — problems 11 and the mismatch result were measurement error

**Read this before problem 11 below, which is left standing because the
reasoning in it is worth keeping and the conclusion is wrong.**

`nss.distance` averaged the candidate's own covariance with the
reference's before inverting, which is NIQE's formulation. It needs the
candidate to supply enough blocks to estimate a covariance. At the
default 96-pixel block a 160x240 crop supplies **four**, against 36
features. The matrix stayed invertible because of the averaging, so
nothing raised, nothing was infinite, and nothing looked wrong. The
covariance term was simply noise — and the sweeps below were reading
differences of 0.1 between outputs, which is to say they were reading
that noise.

How the error was found: a cross-anchor sweep returned a start distance
of **2198.8** for one anchor. That is not a plausible number for an
image, and chasing it took one five-line check of the block count.

**What survives, re-scored with a well-determined covariance** (block 32,
792 reference blocks, 99 candidate blocks):

| block size | candidate blocks | real | refined | raw | grain | gate |
|---|---|---|---|---|---|---|
| 96 | 9 | 2.233 | 5.122 | 6.389 | 43.572 | PASS |
| 48 | 42 | 1.384 | 3.669 | 4.559 | 31.137 | PASS |
| 32 | 99 | 1.132 | 2.852 | 4.327 | 23.009 | PASS |
| 16 | 396 | 0.815 | 2.225 | 2.431 | 11.131 | PASS |

The gate passes at every block size, with the ordering and the margins
intact. **Problem 2 stands.** The metric is sound; the way it was being
called was not.

**What does not survive.**

*Jitter.* Re-scored at block sizes that give the candidate enough
blocks, the interior optimum disappears and the ordering reverses:

| block | candidate blocks | j 0.0 | j 0.25 | j 0.5 | j 1.0 | j 2.0 | best |
|---|---|---|---|---|---|---|---|
| 96 | 4 | 4.811 | 5.123 | 5.212 | 4.608 | 4.662 | j 1.0 |
| 32 | 21 | **2.144** | 2.156 | 2.203 | 2.345 | 2.356 | **j 0.0** |
| 24 | 36 | **1.964** | 2.021 | 2.045 | 2.175 | 2.083 | **j 0.0** |

Those rows were themselves run on a crop, so a clean experiment was run
to settle it: one anchor, a full frame with 99 blocks, the *same* search
route throughout so only `jitter` varies, and scored in both
formulations so the choice of formulation cannot be what decides it.

| route | secs | NSS (`mean`) | NSS (`niqe`) | `hf_ratio` |
|---|---|---|---|---|
| anchor, unrefined | — | 1.833 | 1.574 | 0.1306 |
| **jitter 0.0** | 11.9 | **1.118** | **1.192** | 0.1153 |
| jitter 0.25 | 12.7 | 1.548 | 1.174 | 0.1175 |
| jitter 0.5 | 15.4 | 1.203 | 1.290 | 0.1255 |
| jitter 1.0 | 13.9 | 1.412 | 1.529 | 0.1562 |
| jitter 2.0 | 14.4 | 1.438 | 1.619 | 0.2117 |

**Deliberate mismatch does not help.** Zero is best in both
formulations. An intermediate run that appeared to show jitter 0.5
winning at 1.203 was comparing it against *exact* search rather than
against the same search without jitter — a confound of my own making,
and with the control present the same route at jitter 0 gives 1.118.

`jitter` is kept in `nnf.detail` because it is a legitimate knob, costs
nothing when zero, and is now the thing a future experiment would vary
properly. Its default is zero.

Note also that the two formulations disagree at jitter 0.25 (1.548
against 1.174) while agreeing everywhere else. At 99 blocks for 36
features the `niqe` mode is still marginal, so single rows should not be
read to three digits; only the shape of the curve should be.

**One residual signal, recorded rather than claimed.** The rank arm on
the same full frame, which is unconfounded — identical search, identical
frame, only the starting rank moved — gives rank 0 at 1.594, rank 4 at
**1.645**, rank 16 at **1.516**. The rank-16 row is better than rank 0,
which is the direction the refuted story predicted, and rank 4 is worse,
which is not. A non-monotone 0.08 spread is inside the noise floor just
demonstrated by the two formulations disagreeing by 0.37 on one row. So
there may be a small real effect from skipping the nearest match, and
this measurement cannot see it. Settling it needs a reference model
fitted to clear `3 * dim` blocks on the candidate too, which means
either 16-pixel blocks or pooling over a clip — both available now, via
`nss.auto_block` and `nss.pool_distance`, and neither yet applied to
this question.

*"Searching harder makes the picture worse."* Also gone. On a full
frame with 99 blocks:

| route | secs | NSS | `hf_ratio` |
|---|---|---|---|
| anchor, unrefined | — | 1.574 | 0.1306 |
| PatchMatch, 1 pass | 13.6 | 1.281 | 0.1291 |
| exact k-NN | 281.5 | 1.249 | 0.0999 |
| PatchMatch, 2 passes | 16.1 | **1.192** | 0.1153 |
| PatchMatch, 6 passes | 23.4 | **1.192** | 0.1077 |

One pass is now *worse* than exact, not better, and two passes equal six.
The honest statement that replaces the dramatic one: **two passes of
PatchMatch beat exact k-NN slightly, at 17x the speed.** That is a good
result and it is not a reversal of anything.

*Refinement itself survives, and that is the thing that mattered.* On
the same clean footing, the 3D render goes 1.833 to **1.118**, and a
frame of 2D animation with 234 blocks goes 5.359 to **2.305** in `mean`
mode and 2.174 to 1.904 in `niqe`. The method works. It just does not
work for the reasons the last three sections claimed.

*Everything measured in NSS on a crop.* The budget sweep, the diversity
sweep and the cross-anchor sweep were all run on crops small enough to
be affected. The *geometric* measurements in problem 11 — median
distance between candidates, near-duplicate fraction — are unaffected,
because they never touched the metric. Near-duplicate collapse is real.
Its effect on quality is unmeasured.

**What was changed so it cannot recur.**

- `nss.fit` chooses its own block size from the images, via
  `nss.auto_block`, instead of defaulting to one that may not deliver
  enough blocks. `Model.report()` carries `well_determined`.
- `nss.distance` gained `mode`. `"mean"` uses only the reference
  covariance, which is well defined down to a single block and — the
  part that matters here — lets images of different sizes be compared
  honestly. `"auto"`, the default, picks it when the candidate has fewer
  than `3 * dim` blocks.
- Scoring a too-small candidate in `"niqe"` mode warns, and refuses
  under `strict=True`.
- `nss.pool_distance` scores a whole clip at once, pooling blocks across
  frames, which clears the requirement without changing the definition
  and is the more meaningful question for video anyway.
- Eleven assertions in `tests/test_nss.py` pin all of it.

**The general lesson, which is the same one three times over in this
document.** A statistic that silently degrades is worse than one that
fails, because it is believed. The gate in problem 2 was designed to
catch a metric that could be gamed; it did not occur to me to check
whether the metric was being *fed* correctly. The check costs five
lines and should have been in the first version.

---

### Problem 11 — the candidate set must be diverse, not merely near

**This is the result of the round, and it reverses an assumption that
was never stated because it seemed too obvious to state: that a better
nearest-neighbour search gives a better picture.** It does not. It gives
a worse one.

The error-budget sweep. Same anchor, same bank (655k entries), same
perplexity, same downstream arithmetic; only the search effort varies:

| route | secs | distance ratio | **NSS distance** | L1 vs exact | top-k recall |
|---|---|---|---|---|---|
| PatchMatch, 1 pass | 1.7 | 1.433 | **4.441** | 0.0037 | 0.04 |
| PatchMatch, 2 passes | 1.9 | 1.268 | 4.462 | 0.0032 | 0.12 |
| PatchMatch, 4 passes | 2.9 | 1.178 | 4.781 | 0.0028 | 0.27 |
| PatchMatch, 6 passes | 3.7 | 1.150 | 5.220 | 0.0026 | 0.34 |
| PatchMatch, 10 passes | 5.3 | 1.136 | 5.216 | 0.0025 | 0.39 |
| exact k-NN | 176.5 | 1.000 | 5.030 | 0 | 1.00 |

Monotone, and large: the worst search produces the best frame. The L1
column says the pixels barely move at all between routes (0.0025 to
0.0037 on a 0–1 scale), so the *amount* of change is small; its
*direction* is the finding.

**The cause is the bank's density, not the search.** Every patch
position of every source frame is an entry, by design — PatchMatch needs
neighbours to propagate from. But that means a patch's twelve nearest
neighbours are largely *each other*: the same spot in the same frame at
one-pixel offsets. Measured, over 1,500 query positions:

| route | median distance between the 12 chosen source positions | pairs within 3 px | NSS |
|---|---|---|---|
| PatchMatch, 1 pass | **135.0 px** | **5.8%** | **4.441** |
| PatchMatch, 2 passes | 84.7 px | 19.6% | 4.462 |
| exact k-NN | 52.5 px | 31.5% | 5.030 |
| PatchMatch, 4 passes | 12.2 px | 33.6% | 4.781 |

At four passes the twelve candidates sit a median of **twelve pixels**
apart — they are one patch, twelve times. A softmax over twelve copies
of one patch is an argmax with extra steps, and the overlap-average of a
tiled argmax has the wrong statistics. PatchMatch's randomness had been
supplying diversity *by accident*, and improving the search took it
away.

**The fix, now in `nnf.diversify`.** Search a wider pool, then keep the
best candidate and each next-best that is at least `sep` pixels from
everything already kept, within its own image. Greedy selection against
a minimum separation — the spatial case of maximal marginal relevance,
and of non-maximum suppression in detection. The search can then be run
as hard as is useful without the candidate set collapsing.

**What this changes about the architecture.** The perplexity calibration
was introduced to fix exactly this symptom from the other end: it sets
the softmax temperature so that `exp(entropy(w))` hits a target
effective neighbour count, which guarantees the *weights* are spread
over k candidates. It cannot guarantee the *candidates* are different
from each other, and this measurement shows that is the binding
constraint. Effective neighbour count is therefore a necessary and
insufficient diagnostic, and `nnf.diversify`'s separation statistic
belongs beside it in every report.

**What the fix recovered, and what it did not.** Measured on the same
anchor, searching a pool of 3k and thinning to k:

| route | secs | NSS | `hf_ratio` (real footage = 0.125) |
|---|---|---|---|
| 1 pass, no diversify | 2.5 | **4.441** | **0.1288** |
| 6 passes, no diversify | 4.8 | 5.220 | 0.0952 |
| 6 passes, `sep` 4 | 17.2 | 4.989 | 0.1112 |
| 6 passes, `sep` 8 | 17.1 | 5.026 | 0.1107 |
| 6 passes, `sep` 16 | 17.1 | 5.002 | 0.1122 |
| 6 passes, `sep` 32 | 16.7 | 5.018 | 0.1132 |

Separation moves the six-pass output from 5.220 to about 5.00 and
`hf_ratio` from 0.0952 back toward natural — the right direction, and
roughly 30% of the gap to the one-pass result. It does not close it, and
`sep` barely matters between 4 and 32 pixels.

**The `hf_ratio` column names the mechanism outright.** The better
search produces a *smoother* image (0.0952 against 0.1288), which looks
backwards until you see what near-duplicates are: the same patch at
one-pixel offsets. Averaging a patch with shifted copies of itself **is
a low-pass filter**. That is not a metaphor for the blur in problem 1,
it is a second, independent source of it, and it gets worse the better
the search works.

**Why thinning afterwards cannot close the gap.** `diversify` selects
from the pool the search returned, and a six-pass search has *already*
collapsed that pool. So the constraint was moved **into** the search:
`_keep_best` now takes an exclusion radius and demotes any candidate
within `sep` pixels of a better one in the same source image. Sorted by
distance first, each spatial mode of the bank keeps exactly its sharpest
representative — a two-tier replacement rule that needs no second tier.

**And it does not work either.** This is the honest part.

| route | NSS | `hf_ratio` | median px between the 12 candidates | near-duplicate pairs |
|---|---|---|---|---|
| 1 pass, no separation | **4.441** | **0.1288** | 135.1 | 5.8% |
| 6 passes, no separation | 5.220 | 0.0952 | 5.1 | 38.1% |
| 6 passes, `sep` 6 | 5.113 | 0.1074 | **154.3** | **0.1%** |
| 6 passes, `sep` 12 | 5.201 | 0.1058 | 163.9 | 0.0% |
| 6 passes, `sep` 24 | 5.186 | 0.1053 | 172.1 | 0.0% |

The mechanism is fixed completely — the candidate set goes from 5 px
apart and 38% duplicates to 154 px apart and 0.1%, which is *more*
diverse than the one-pass field it was meant to imitate. And the output
barely moves: 5.220 to 5.113, against a target of 4.441.

**So the diversity hypothesis is refuted as the explanation**, while
remaining true as a description. Near-duplicate collapse is real, it is
measurable, it blurs, and removing it recovers perhaps 15% of the gap.
Something else about a weak search is doing the other 85%.

**The remaining suspect — tested, and confirmed.** The only other thing
a one-pass search has is *worse matches*. Both of the degradations
named as the test were run, holding the search at exact k-NN so nothing
else varied.

*Take the k neighbours starting at rank r instead of rank 0:*

| route | distance ratio | NSS | `hf_ratio` |
|---|---|---|---|
| exact, rank 0 | 1.000 | 5.030 | 0.0955 |
| exact, rank 2 | 1.087 | 5.014 | 0.0960 |
| exact, rank 4 | 1.149 | **4.519** | 0.0977 |
| exact, rank 8 | 1.230 | 4.473 | 0.1008 |
| exact, rank 52 | 1.559 | 4.412 | 0.1057 |

*Jitter the query before searching, by a fraction of its own standard
deviation, and score the result against the true query afterwards:*

| jitter | distance ratio | NSS | `hf_ratio` |
|---|---|---|---|
| 0.0 | 1.000 | 5.030 | 0.0955 |
| 0.25 | 1.683 | 4.917 | 0.0966 |
| **0.5** | 3.777 | **4.143** | 0.1026 |
| 1.0 | 9.605 | 4.452 | 0.1218 |
| 2.0 | 21.565 | 4.592 | 0.1647 |
| 4.0 | 30.622 | 4.526 | 0.1874 |

Three things to take from this, in order of how much they change.

**One. Exact retrieval is worse than no retrieval.** The un-refined
anchor scores 4.634; refining it with exact nearest neighbours gives
**5.030**. Retrieval done correctly actively damages the picture. Every
earlier result in this document that compared approximate against exact
was measuring the wrong contrast.

**Two. There is a real interior optimum.** Jitter 0.5 gives **4.143**,
the best figure anything in this module has produced — better than
one-pass PatchMatch's 4.441, better than rank 52's 4.412. And the curve
turns: 1.0 is worse, 2.0 worse again. So mismatch is not "noise helps",
it is a quantity with a right value, which makes it a control variable
rather than an accident. It is now `nnf.detail(..., jitter=)`.

**Three. `hf_ratio` is confirmed not to be the objective.** It rises
monotonically across the whole jitter range, straight past real
footage's 0.125 to 0.1874, while NSS turns at 0.5. Problem 8 said detail
was the wrong control variable; this shows spectral energy is the wrong
*target* as well. Only the full distributional distance tracks quality.

**Why it happens.** The anchor is a render. The bank's closest match to
a rendered patch is whichever real patch is most render-*like* —
flattest, smoothest, least photographic — so exact retrieval finds the
bank's own worst photographs and echoes the anchor's defects back at it.
Enough mismatch to miss that cluster, and the retrieval samples genuine
photographic micro-texture conditioned loosely on the patch's coarse
structure. Too much, and the coarse structure stops being respected.

**So the honest description of this module changes**, and it should be
stated plainly before it is stated anywhere else: *this is not finding
the matching texture for a patch. It is sampling plausible photographic
texture, conditioned loosely on the patch's coarse structure.* Nearest
neighbour is the sampling mechanism, not the goal, and on rendered
anchors exact nearest-neighbour search is **anti-aligned** with the
objective.

**What follows for the rest of the brief.**

- Problem 3's remaining work mostly evaporates. There is no reason to
  build a tighter search; one cheap pass plus a jitter term beats exact
  retrieval by a wide margin and costs 1.7 seconds against 176.
- Problem 11's diversity machinery is kept but demoted. It is real and
  worth ~15%; mismatch is worth the rest.
- A better question than "how do I search faster" is **"what exactly
  should the query be perturbed toward?"** Gaussian jitter in the PCA
  basis is the crudest possible choice and it already wins. Perturbing
  along the directions in which the render's statistics differ from the
  bank's — which is computable, since both covariances are in hand —
  should beat it.

**Keywords.** *stochastic retrieval*, *query expansion*, *exemplar
sampling versus nearest neighbour*, *domain gap in patch matching*.

**One thing that definitely does not help.** Capping how many of the k
may come from one source image (`img_cap`) made it worse, 5.406, and
perversely raised the near-duplicate fraction back to 28% — the demotion
rule and the cap interact badly. Dropped.

**Still open after that.**

- **Roughly 85% of the one-pass advantage is unexplained.** Named
  suspect above; untested.
- `sep` is insensitive between 6 and 24 px, which is consistent with it
  not being the binding parameter at all.
- Does the same collapse happen in `synth.PatchIndex`, whose entries are
  randomly *sampled* rather than dense? Sampling 6,000 of 121,000
  positions makes near-duplicates much less likely, which may be why the
  sampled index never showed this — and if so, the dense bank bought
  propagation at the price of candidate diversity, and the right design
  is a dense bank for *searching* and a thinned one for *averaging*.

**Keywords.** *determinantal point processes*, *maximal marginal
relevance*, *diverse k-nearest neighbours*, *non-maximum suppression*,
*submodular subset selection*.

---

## The one-line version, for anyone researching this

> A training-free sampler whose score comes from nearest-neighbour
> retrieval over a patch index is **exactly** the score of the
> kernel-smoothed data distribution, works as a denoiser and as a
> detail-transfer prior, and gets its global coherence from a procedural
> render rather than from a learned model. The open problems are: an
> aggregation that does not blur, a photorealism metric that grain cannot
> fake, sub-second retrieval, temporal coherence along known flow, and
> how few photographs the index can contain.
>
> Two of those are now closed. The metric is `nss.py`, natural-scene
> statistics fitted to real photographs, which ranks real above refined
> above raw above grain-only on held-out frames and cannot be moved by
> adding noise. The retrieval is `nnf.py`, PatchMatch over a dense
> coordinate-aware bank, at 1.7 seconds a frame against 176 exact — and
> the sweep that measured it found that the *approximate* search gives
> the better picture, because a dense bank's exact nearest neighbours
> are near-duplicates of one another and leave the softmax nothing to
> average. Candidate diversity, not candidate proximity, is the
> quantity that matters.

Of those, **the metric is the blocker** — without it the rest cannot be
tuned honestly.
