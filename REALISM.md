# Making a render look photographed

*`skarla/realism.py` — the gap between CG and camera, measured and closed.*

A render looks synthetic for reasons that are entirely measurable. Real
footage is never perfectly sharp, never perfectly clean, never reaches pure
black or pure white, rolls its highlights off instead of clipping them, has
more noise in colour than in brightness, and darkens slightly toward the
corners. A renderer does none of that unless told to, and the result reads as
"CG" long before anyone can say which part is wrong.

So the gap is a set of statistics, and statistics can be matched.

```python
from skarla import realism

realism.measure(frame)      # the signature, as numbers
realism.score(frame)        # 0..1, how photographed it looks
fit = realism.match(frame)  # find the grade that gets there
better = realism.apply(frame, fit.params)
```

A clean SDF render, measured against what cameras typically do:

| statistic | render | camera |
|---|---|---|
| clipped pixels | **0.4965** | 0.0020 |
| highlight rolloff | **0.0454** | 0.9600 |
| luma noise | **0.0000** | 0.0060 |
| chroma/luma noise ratio | **0.0000** | 1.4500 |
| acutance | 0.0742 | 0.4200 |
| vignette | 0.1384 | 0.1200 |
| white point | **1.0000** | 0.9500 |

Half the frame is clipped and there is no noise at all. Those are not
aesthetic complaints, they are measurements, and they are why it looks fake.

## Fitting, not guessing

`match` is the solver from [`SOLVE.md`](SOLVE.md) pointed at a grade instead
of at geometry. The objective is the statistical distance from the target, so
the search optimises exactly the number `score` reports — there is no separate
metric to be gamed. Each evaluation is one pass of the post chain over one
frame, not a re-render, so it costs seconds.

```
realism 0.000 -> 0.364 in 242 evaluations, 10.2s
clipped fraction 0.4965 -> 0.0000
```

The chain is applied in the order a camera imposes it: optics first
(softness, aberration, vignette), then the sensor's response (exposure, tone
curve), then the grade, then grain last — because grain is added after
everything else in any real pipeline.

## The mistake worth knowing about

The first version matched camera statistics and nothing else. It took a
blue-grey render and returned a **washed-out cream one** that scored twice as
well and looked considerably worse. Nothing in the objective said the picture
had to survive, so the search repainted the scene to reach its numbers.

`fidelity` fixes that by charging for departures from the original's colour
and contrast:

| fidelity | score | mean colour drift | |
|---|---|---|---|
| 0.0 | 0.453 | 0.0699 | repaints the scene |
| 0.7 | 0.366 | 0.0107 | |
| **1.4** (default) | 0.364 | **0.0101** | keeps the picture |
| 3.0 | 0.193 | 0.0073 | barely moves |

Seven times less repainting for a 0.09 drop in score — and clipping still goes
to zero, because fixing a blown highlight is not repainting, it is the fault
you came to fix.

## Seeing a whole shot at once

```python
sheet = realism.filmstrip(frames, cols=4, scale=0.5)
```

Every frame in one image, each labelled with its realism score and whichever
statistic is furthest from target — so an agent looks at **one** picture
instead of forty, with the measurements already done beside each frame. The
label names the statistic worth acting on, which is usually not the one that
catches the eye.

## What it cannot do

It cannot make a wrong image right. If the geometry is wrong, the lighting is
implausible, or the material is flat, no grade fixes that — and `score` will
still go up, because it measures photographic *statistics* rather than whether
the picture makes sense.

Use it to close the last gap on an image that is already correct, and use
[`CRITIC.md`](CRITIC.md) to find out whether it is. The two are complementary
on purpose: `critic` asks "is anything wrong with this?", `realism` asks "does
this look like it came out of a camera?", and a frame can fail either
independently.

`CAMERA` holds the target statistics and `_TOL` the spread each is judged
over. Both are module constants, visible and overridable — they are a rough
centre of the range real footage occupies, not a law.

## See also

- `python3 tests/test_realism.py` — 38 assertions.
- [`SOLVE.md`](SOLVE.md) — the fitter.
- [`CRITIC.md`](CRITIC.md) — the other half of the question.
