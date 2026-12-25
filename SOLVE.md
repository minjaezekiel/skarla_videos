# Solving for a picture

*`skarla/solve.py` — reaching an image by computing, looking, and adjusting.*

A diffusion model answers "what would an image like this look like?" by
sampling from a distribution it learned. This module answers a different
question — "what parameters make my renderer produce *this*?" — by rendering a
guess, measuring how wrong it is, and adjusting. No weights, no GPU, no
training, and the answer is a set of numbers you can read, edit and re-render.

The idea is obvious. Making it work was not, and most of this document is
about the three things that nearly killed it.

## The honest starting point: pixels are not searchable

Before any of this, the dumb version has to be ruled out. A 512×512 RGB image
has 10^1,893,917 possible states. Even 64×64 has 10^29,592; the observable
universe has about 10^80 atoms. There is no search, no annealing schedule and
no amount of compute that walks that space.

A first experiment did appear to work — a greedy per-pixel search found a
yellow disc in 200,000 mutations, loss 0.4730 → 0.0534. It was circular: the
loss function was comparing against the target, so it already knew every
pixel's correct value. Given the answer, finding the answer is not a result.

So the knob is **parameters, not pixels**. A circle is five numbers. A scene
is a few dozen. That space is searchable.

## What `fit` does

```python
from skarla import solve

def render(p):
    scene = build_my_scene(**p)
    return scene.render_frame(0)

result = solve.fit(render, space={"cx": (0, 128), "cy": (0, 96), "r": (4, 45)},
                   target="reference.png", budget=400)
print(result)            # pattern: loss 2.96300 -> 0.0481 (98.4% better) ...
print(result.params)     # {'cx': 86.0, 'cy': 33.5, 'r': 22.6}
```

`render` maps parameters to an image. `space` gives each parameter's range.
Either hand it a `target` image, or your own `objective` callable.

### The objectives

| term | measures | blind to |
|---|---|---|
| `pixel_loss` | mean absolute difference | nothing — it is exact and unforgiving |
| `structure_loss` | difference in edge energy | flat colour shifts |
| `palette_loss` | distance between colour histograms | **position**, deliberately |
| `spectrum_loss` | distance between magnitude spectra | phase, as the ear is |

With a `target`, these are combined as `structure 1.0, pixel 1.0, palette 0.4`.
Each is divided by its value on a flat mid-grey frame, so the scale is
absolute: **0 means exact, and 1.0 per unit of weight means "as wrong as a
blank frame"**. Two runs are therefore comparable.

That last point was a bug for a while. The scales were originally taken from
the *starting* render, which made `start_loss` always exactly the sum of the
weights and the final loss mean "relative to wherever you began". A fit
started near the answer then reported a *worse* number than one started cold
while producing better parameters — the one comparison everybody makes, broken.

`spectrum_loss` is the same idea in one dimension. Searching audio samples is
as hopeless as searching pixels; searching synthesiser parameters is not.

## Three things that nearly killed it

### 1. The step size never got small enough

The first SPSA schedule decayed on a fixed constant: `a = 0.18/(1+0.08k)^0.602`.
After 400 renders that is still 0.043 of each parameter's range — 5.5px on a
128px axis. The reported 5px error was not a search stuck near the answer, it
was a search **orbiting it at the step size**, and no extra budget would have
closed the gap. The schedule is now geometric in the budget, from a quarter of
the range down to 0.2% of it, so it always ends fine regardless of how long it
is given.

### 2. The loss prefers to hide the object

Sweeping `cx` across its full range with every other parameter at truth:

```
cx =      4     20     36     52     68     84    100    116
loss  0.0993 0.1212 0.1230 0.1035 0.0597 0.0076 0.0471 0.0820
```

The minimum is at 84, correctly. But look at `cx = 4`: **0.0993, better than
0.1212 at cx = 20.** Pushing the circle off the edge of the frame clips it,
leaving fewer wrong pixels than drawing it somewhere wrong but visible. "Hide
it" is a genuine local minimum at every boundary, and blurring does not remove
it — at σ=16 the edge is still preferred. A local search that wanders in there
stays there, which is exactly what compass search did, collapsing to
`cx=128, cy=0, r=4`.

### 3. The real landscape is nothing like its own cross-sections

Per-axis sweeps all looked benign — smooth, unimodal, correctly minimised at
truth. The joint landscape is not. You are only credited for drawing an object
once its position *and* size *and* colour are all close together; get any one
wrong and it is paint of the wrong colour in the wrong place, which scores
**worse than no paint at all**. The well-scoring region is roughly 0.5% of the
box for a single circle, and it shrinks geometrically with each object added.

Every method therefore converged on the same degenerate answer: shrink the
circle to `r ≈ 4` and make it disappear.

Diagnosing this needed the measurement, not the intuition. Checking each axis
in isolation said the objective was fine. It was fine. The search was being
asked to find a needle while every cross-section through the needle looked
like a gentle valley.

## What fixed it: annealing

Blur both images by a tenth of the frame and the separate basins merge into
one. At σ=10 the structure term becomes almost monotone across the entire
range, so a local search from anywhere runs downhill to the answer.

`fit` therefore runs **coarse-to-fine by default**: blur radii of 0.12, 0.06,
0.02 and 0 times the smaller frame dimension, each stage starting where the
last finished. This is not a polish step. It is what makes the search work.

Recovering five hidden parameters, 400 renders, mean of four seeds:

| method | loss | cx error | r error | hue error |
|---|---|---|---|---|
| `random` (the control) | 1.148 | 36.4px | 15.3px | 0.524 |
| **`pattern`** (default) | **0.160** | **0.00px** | **0.42px** | **0.001** |
| `spsa` | 0.492 | 0.46px | 0.55px | 0.323 |
| `auto` | 0.793 | 2.70px | 1.07px | 0.235 |

Without annealing, on the same budget, SPSA's centre error goes from 0.46px to
**13px** and `auto`'s from 2.70px to 21.6px.

`random` is kept and reported for a reason: a method that cannot beat uniform
sampling is not optimising, and it is the cheapest way to keep the others
honest.

## The result that matters: fit one object at a time

Scaling to four circles — sixteen parameters — all three methods fail, and
more budget does not help, because the problem is the geometry of the space
rather than the budget:

| approach | renders | mean position error |
|---|---|---|
| all sixteen at once (`pattern`) | 2400 | 23.55px |
| all sixteen at once (`spsa`) | 2400 | 11.12px |
| **one object at a time (`compose`)** | **2147** | **0.25px** |

A hundredfold better on *fewer* renders.

```python
parts = [{f"x{i}": (0, W), f"y{i}": (0, H), f"r{i}": (4, 30)} for i in range(4)]
result = solve.compose(render, parts, target, budget=600)
```

`compose` fits the first object, freezes it, then fits the second against the
residual, and so on. Each step is a four-parameter problem, and four-parameter
problems are solved exactly. **The cost of a scene becomes linear in the number
of objects instead of geometric**, which is the difference between a demo with
one circle and a scene with fifty objects.

This is the recommended way to use the module, and it generalises: it is also
how a person builds a scene.

## Choosing a method

- **`pattern`** (default) — with a target image. Won outright above.
- **`auto`** — when you supply your own `objective`, which cannot be evaluated
  at a coarser scale and so cannot be annealed. Surveys the space with a Latin
  hypercube, then refines the best few candidates, which is how it escapes the
  boundary trap without annealing.
- **`spsa`** — many parameters at once. Two evaluations per step regardless of
  dimension, so a twenty-knob scene costs the same per step as a three-knob one.
- **`random`** — the control. Not a recommendation.

## Honest limits

- **It fits what you can already render.** The solver recovers parameters for
  a model that exists; it does not invent the model. Fitting an astronaut needs
  a parametric astronaut.
- **Permuted answers score as errors.** Four interchangeable circles have 24
  equivalent optima. Measure recovery under best-permutation matching or you
  will mis-read a correct answer as a failure, as an early version of this
  file's benchmark did.
- **Annealing needs a target.** A custom objective cannot be evaluated at a
  coarser scale, so `fit` refuses `anneal` with one rather than silently
  ignoring it.
- **Heavy blur merges small objects.** With many small objects the first stage
  can blur them into a single blob. `compose` sidesteps this; a shorter ladder
  also helps.

## See also

- [`CONSTRAIN.md`](CONSTRAIN.md) — stopping the search from proposing
  impossible scenes in the first place.
- [`DIFFUSION.md`](DIFFUSION.md) — what diffusion does that this does not, and
  what to build next.
- `python3 tests/test_solve.py` — 57 assertions, every number above reproducible.
