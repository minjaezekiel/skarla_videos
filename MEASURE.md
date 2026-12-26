# Measure, don't look

**A feedback channel for machine-authored video.**

Ezekiel Minja · December 2026

---

## The claim

> When a generative system is driven by an agent rather than a person, the
> binding constraint is not the quality of the renderer. It is the cost of
> the feedback channel. Build the renderer so that almost every question
> about its output can be answered by arithmetic, and the agent can iterate
> hundreds of times for the price of looking once.

I want to be precise about what is and is not being claimed, because the
individual parts of this toolkit are not new and I will not pretend they
are. Scanline rasterisation with an active edge table is from the 1970s.
Schneider's curve fitting is from *Graphics Gems*, 1990 — I reimplemented
it, and got it wrong for a while. Signed distance fields, Perlin noise,
k-means quantisation, the APNG chunk layout: all standard, all documented,
none of it mine.

What I have not seen built is a generation pipeline whose **primary output
is numbers about itself**, designed that way because the author is a
language model and looking is the expensive operation.

That is a design position, not a discovery. It is worth writing down
because it is falsifiable, it changes what you build, and as far as I can
tell nobody has argued it in this form.

---

## Why the feedback channel is the constraint

Consider what an agent actually does when it makes a video.

It writes a description, renders it, and then has to answer one question:
*is this right?* Everything else — the model's reasoning, the renderer's
quality, the prompt — is upstream of that question. How often the agent can
afford to ask it determines how good the result gets.

There are two ways to answer it.

**Look at the frame.** A vision call costs on the order of a second and a
fraction of a cent. It is general: it answers questions nobody anticipated.
It is also approximate, non-deterministic, and it cannot tell you that an
object moved 3.2 pixels when it should have moved 3.0.

**Measure the frame.** Spatial and temporal complexity of five 320×240
frames takes **6.2 ms**, no API call and no model. It is exact,
deterministic, and free. It only answers questions somebody anticipated.

The ratio is roughly a thousand to one in time and effectively infinite in
money. Any iteration loop built on the first is budget-bound after a few
dozen steps. A loop built on the second is bound only by wall-clock.

So the design follows: **anticipate the questions.** Every operation that
can report a number about its own output should report one, unprompted, as
part of its ordinary return value — not as a debug mode, not behind a flag.
Looking becomes the escalation path, used when a number says something is
wrong and the agent needs to know *what*.

---

## What this looks like when you build it

Four consequences, each of which changed code in this repository.

### 1. Every operation reports its own fidelity

`trace()` does not return paths. It returns paths, and on request the
fidelity it achieved against the original: 30.0 dB, mean error 0.0054,
95th-percentile error 0.020, 69 segments, 3,079 bytes. The agent does not
need to look at the SVG to know the trace worked.

The 95th percentile is there for a specific reason. While building the
tracer, a decimation bug made a 150×18 stadium fit as four curves that
overshot it by twelve pixels; it rendered as a white blob. Mean error moved
from 0.014 to 0.070 — easy to dismiss. The 95th percentile moved from 0.031
to **0.710**. A number that moves 23× is a number that gets noticed. Choose
statistics that are loud when something is badly wrong in a small area,
because that is the failure mode that mean error hides.

### 2. What cannot be done is counted, not dropped

`load_svg` returns `skipped = {'text': 3, 'image': 1}`. A file whose text
was silently discarded looks like a successful import until someone notices
the words are gone. An agent cannot notice; it has no prior expectation of
what was in the file. So the count is part of the return value.

This generalises: **silence is the worst possible report to an agent.** A
human reviewing output has context and will spot an absence. An agent has
only what you hand it.

### 3. Measurement gets a vocabulary, not just a score

A single quality score tells an agent that something is wrong and nothing
about what. The critic here returns sixteen separate findings — exposure,
banding, flicker, palette drift, light direction, noise floor, foot skate,
lip sync — each naming a defect and where it occurs. The agent's next
action is determined by *which* measurement failed.

This is the difference between a loss function and a diagnostic. A loss
function is for optimisation; a diagnostic is for repair, and an agent
writing code is doing repair.

### 4. Some errors can be made unrepresentable, which is better than measuring them

This is the one place where the position has more force than I initially
expected. A ball moving 40 px per frame past a 12 px trunk has zero overlap
on every single frame — per-frame measurement reports nothing wrong — yet
swept collision catches it passing through. At the limit, a 2 px disc
crossing a 1 px wall at a million pixels per frame is still stopped, at
x = 498.00 exactly.

A diffusion model cannot do this in principle, because there is no ball and
no trunk, only pixels that resemble them. Where a constraint can be stated
in the representation, enforcing it beats measuring for it — the agent
never has to detect the error because the configuration cannot exist.

---

## The honest limits

Four, and I would rather state them than have them found.

**It only answers anticipated questions.** This is the real cost and it is
not small. Every measurement is a question somebody thought to ask. "Does
this look like a product shot and not a render" is not currently expressible
as arithmetic, and may never be. The approach shifts work from inference
time to design time; it does not remove it.

**It needs a parametric representation.** Pixels are not searchable — a
512×512 RGB image has about 10^1,893,917 states. The knob has to be
parameters. This is why the position pairs naturally with procedural and
vector representations and badly with pixel-space generative models. The
[bridge](BRIDGE.md) exists precisely because the two have to meet somewhere,
and that meeting point needs its own accounting.

**Composition does not come free.** Four circles fitted as sixteen
parameters at once recover to 23.55 px, which is useless, and more budget
does not help. Fitted one at a time, freezing each before the next, the same
four come back to **0.25 px on fewer renders**. The measurement being cheap
does not make the search tractable; the search has to be structured.

**Photorealism is not addressed by any of this.** A measurement loop makes a
procedural renderer converge faster on what it can already express. It does
not teach it to express skin. I audited that honestly in
[DIFFUSION.md](DIFFUSION.md) and the conclusion did not go my way on every
point.

---

## What would falsify it

The position is wrong if any of these turn out to be true:

1. **Vision calls get cheap enough that the ratio stops mattering.** If a
   frame can be inspected for microseconds at no cost, the argument
   evaporates and you should just look. I think this is the likeliest way
   the position dies, and it would be a good outcome.

2. **Anticipated questions cover too little.** If, in practice, most
   iterations turn on judgments no measurement captures, the loop stalls at
   the same place a naive one does and the engineering bought nothing.

3. **Agents turn out to iterate badly on numeric feedback.** The whole
   argument assumes an agent handed `p95_abs: 0.710` does something useful
   with it. If models reason better from a picture than from a statistic —
   plausible, and partly an empirical question about models rather than
   about renderers — then expensive looking is simply the right channel.

4. **Structuring the search is harder than it looks.** If most real scenes
   resist being decomposed into independently fittable parts, the 23.55 px
   result is the general case and the 0.25 px result is the exception.

---

## Prior art, honestly

Differentiable rendering and inverse graphics have optimised scene
parameters against rendered output for years, and do it more rigorously
than this does — with gradients, not pattern search. Automated image quality
metrics (SSIM, VMAF, ITU-T P.910) are standard in broadcast. Property-based
testing has the same shape: assert invariants, let the machine search.
Procedural generation is as old as graphics.

What I am putting together, and what I think is the contribution:

> taking the economics of the *agent's* feedback channel as the primary
> design constraint on a generative media toolkit, and letting it decide the
> API surface — what every function returns, what gets counted, which
> statistics get reported, and which errors get designed out of the
> representation instead of measured.

That is a smaller claim than "a new way to make video". It is the one I can
defend.

---

## The measured basis for all of this

Everything cited here is reproducible on a 2019 Intel i7 laptop with no GPU:

```bash
python3 tests/thesis.py       # the founding claim, restated as 16 tests
python3 tests/run_all.py      # 2,262 assertions, 26 suites
```

See [THESIS.md](THESIS.md) for the test-by-test results,
[CRITIC.md](CRITIC.md) for the sixteen measurements,
[SOLVE.md](SOLVE.md) for the search and the two bugs that made early
results look better than they were, and [DIFFUSION.md](DIFFUSION.md) for
what this approach cannot reach.

---

*This document states a design position and the evidence for it. It is not
a claim of novelty over any of the techniques it uses, each of which is
credited where it is used in the source.*
