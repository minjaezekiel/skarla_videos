# The thesis, tested

This project started from a claim, not a specification:

> a video is an encoding of binaries that sets images to motion with sound,
> rendered by technologies that read that encoding — so a tool is possible that
> lets an AI write that encoding directly, look at the result, and iterate,
> without a diffusion model

That is a testable claim, so it is tested. `python3 tests/thesis.py` restates
each part as something that could fail and measures it. Current result:
**16/16**. Everything below is output from that run on a 2019 Intel i7 laptop
with no GPU.

| # | claim | verdict |
|---|---|---|
| 1 | the encoding can be written directly | PASS |
| 2 | the agent can judge its output by measuring, not looking | PASS |
| 3 | an image can be reached by iterating | PASS |
| 4 | impossible pictures can be made unrepresentable | PASS |
| 5 | it is cheap, and the cost is countable | PASS |
| 6 | the same description gives the same bytes | PASS |

## 1. The encoding can be written directly

A 96×64 twelve-frame animation comes out as 10,812 bytes beginning `GIF89a`
and ending with the `;` trailer, and **Pillow — a decoder written by other
people — reads all twelve frames back**. Audio likewise: 22,094 bytes of
RIFF/WAVE at 44.1 kHz, assembled from a 44-byte canonical header and
interleaved PCM.

ffmpeg is **not installed on this machine**. Nothing external was used. The
LZW compressor, the GIF block structure, the PNG scanline filters and the RIFF
header are all in this repository.

So the first part of the thesis is simply true, and not in a hand-wavy sense:
video is a documented container format around compressed pixel data, and it can
be written with `struct.pack`.

## 2. Measuring beats looking

Spatial and temporal complexity (ITU-T P.910 SI/TI) of five 320×240 frames:
**6.2 ms**, no API call and no model. The measure discriminates — frozen
frames score TI 0.000 against 16.352 for moving ones.

This is the economic core of the whole toolkit. A vision-model call costs
seconds and money; a numeric measurement costs microseconds and nothing. An
agent can therefore check its work after *every* frame and look at the picture
only when a number says something is wrong. The pattern is used throughout:
`encode_qc`, `rig_qc`, `flow.stability`, `texture.measure`.

## 3. An image can be reached by iterating

Five hidden parameters — centre, radius, hue, background hue — recovered **from
the rendered picture alone** in 400 renders (2.9 s):

```
cx off 0.00px   cy 0.50px   r 0.42px   hue 0.0006
```

and it is genuinely searching, not getting lucky: loss 0.160 against 1.145 for
the same budget spent at random.

This part of the thesis is true but was the hardest to make true, and the
honest version has two conditions attached.

**Pixels are not searchable.** A 512×512 RGB image has 10^1,893,917 states.
The knob has to be parameters, not pixels.

**Objects must be fitted one at a time.** Four circles as sixteen parameters at
once recovers their positions to 23.55px — useless, and more budget does not
help. Fitted one at a time, freezing each before the next, the same four
circles come back to **0.25px on fewer renders**. Cost then grows linearly with
object count rather than geometrically. [`SOLVE.md`](SOLVE.md) has the full
account, including two bugs that made early results look better than they were.

## 4. Impossible pictures can be made unrepresentable

This is the claim with no diffusion equivalent at all.

A ball moving 40px per frame past a 12px trunk has **zero overlap at every
single frame** — a per-frame collision check reports nothing wrong — yet the
swept check catches it passing through. At the limit, a 2px disc crossing a
**1px** wall at 1,000,000 px per frame is still stopped, at x = 498.00, which
is the exact answer rather than a tolerance. Contact points are exact too:
x = 54.000 for a radius-6 ball against a face at 60.

Diffusion cannot do this in principle, because there is no ball and no trunk —
only pixels that resemble them. Here the configuration that would draw the ball
inside the tree is rejected before anything is rendered. See
[`CONSTRAIN.md`](CONSTRAIN.md).

## 5. It is cheap, and the cost is countable

512×288 with twelve moving objects: **11.6 ms/frame, 86 fps**, one CPU process.
No inference runtime is installed or imported — none of torch, tensorflow,
onnxruntime or jax. The entire renderer is **515 KB of source**, against 2–7 GB
of weights for a diffusion checkpoint.

The costs that matter are the ones that are *absent*: no GPU, no model
download, no training, no per-image inference. What remains is arithmetic you
can count and predict.

## 6. The same description gives the same bytes

Two independent renders of the same scene are byte-identical, and a single
frame is a pure function of time — frame 2 renders identically when asked for
twice, out of order.

This sounds minor and is not. It is what makes a result **correctable**. If a
shot is wrong you change a number and re-render; you do not re-roll a seed and
hope. It is also what makes the tests above meaningful at all.

## What the thesis does not get you

Being straight about this is more useful than a win column.

**Asset provenance is the real gap.** Diffusion ships a billion-image library
compressed into weights, so "astronaut" costs nothing. A renderer needs the
geometry to exist. This is the honest difference between the two approaches,
and it is an engineering problem rather than a ceiling — but it is unsolved
here.

It is worth being precise that the gap is *not* photorealism. Film has rendered
photoreal CG for thirty years, and a physically-based renderer's ceiling is
higher than diffusion's: it can produce a correct reflection, a consistent
shadow, and the same face from a second camera angle — three things diffusion
fundamentally cannot, having no scene to be consistent with.

**The route across that gap** is parametric assets plus the solver as the
fitting engine: a parametric model of a thing, fitted to reference images by
the method in claim 3, giving appearance from reference *with* control,
constraints and temporal consistency. The circle recovery is the proof of
concept for the mechanism, at the smallest possible scale. Scaling it to a
parametric human is the open work, and `DIFFUSION.md` lists what else is
missing.

**Timeline and sequencing are still absent.** Every renderer here produces
exactly one shot.

## Reproducing this

```
python3 tests/thesis.py      # the six claims, 16 checks
python3 tests/run_all.py     # every suite
```
