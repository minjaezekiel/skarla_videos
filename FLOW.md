# Optical flow, retiming and the flicker figure

Knowing where every pixel went between two frames buys three things.

```bash
python3 -m skarla.cli retime shot.gif -o out/48fps.apng --factor 4 --fps 48
python3 -m skarla.cli retime clip.mp4 --stability        # how much change is motion?
```

```python
from skarla import flow

uv   = flow.flow(a, b)              # a(x) corresponds to b(x + uv(x))
mid  = flow.interpolate(a, b, 0.5)  # the frame between them
more = flow.retime(frames, 4)       # 12fps in, 48fps out
print(flow.stability(frames))       # is the change motion, or flicker?
```

## The method

Pyramidal Lucas–Kanade. Flow is estimated on a coarse version of the pair,
upsampled, used to warp one frame toward the other, and the residual
re-estimated — which is what lets a differential method, valid only for motion
of about a pixel, track motion of fifty.

Per level: Scharr gradients (lowest angular error of the 3×3 kernels, and flow
is a direction as much as a magnitude), a structure tensor built once with box
sums, then iterated steps clamped to ±1.5px. Each iteration ends with a 3×3
median, because Lucas–Kanade throws isolated wild vectors wherever the 2×2
system is near-singular, and left alone they survive the upsample and poison a
whole neighbourhood.

Two implementation notes worth keeping:

* The smallest eigenvalue of the structure tensor is the aperture problem
  stated numerically. Where it is tiny the window has structure in at most one
  direction and no step is taken.
* `np.where(cond, 1/det, 0)` **evaluates both branches**, so it still divides
  by every near-zero determinant and overflows before the choice is made.
  `np.divide(..., where=)` skips those elements instead.

The 3×3 median is done by a 19-step sorting network rather than `np.median`,
which was **48% of total runtime**. Bit-identical output, 11.7× faster.

## Accuracy

A translation has an exact answer for every pixel, so this is measured rather
than eyeballed. Median recovered flow is exact to 3 decimal places in every
case, including sub-pixel:

| true shift | median recovered | mean endpoint error |
|---|---|---|
| (1, 0) | (1.00, 0.00) | 0.03 px |
| (3, 2) | (3.00, 2.00) | 0.11 px |
| (0.5, 0.25) | (0.50, 0.25) | 0.07 px |
| (2.4, −1.7) | (2.40, −1.70) | 0.13 px |
| (12, 0) | (12.00, 0.00) | 0.06 px |

**The border is not an answer.** When the scene shifts by *d*, a band *d*
pixels wide moved in from outside the frame and has no counterpart at all;
its flow is undefined, not wrong. The window straddles that band for a further
`window//2` pixels. For a 9px shift with a 15px window, error falls from
1.02px at an 8px border to 0.21px at 20px. Use `in_frame(uv)` to mask it, and
expect valid results from about `window//2 + motion` pixels inward.

## Interpolation

Both ends are warped toward *t* and blended, assuming linear motion between
the instants. Where forward and backward flow disagree — an occlusion — the
blend leans on whichever frame can actually see the pixel, rather than
averaging a surface with the thing in front of it.

Measured against the **true** in-between frame (the half-way point of an 8px
shift is a 4px shift, which can be synthesised):

| | MAE vs truth |
|---|---|
| **flow interpolation** | **0.002–0.004** |
| cross-fade | 0.023–0.046 (10–20× worse) |
| hold the nearest frame | 0.028–0.077 (14–34× worse) |

Interpolation error is **flat in the size of the motion**; both baselines
degrade as motion grows. That is the signature of real motion compensation
rather than a clever blur.

## When retiming actually saves money

Flow runs at **0.6 Mpx/s**, scaling linearly: 0.10s at 320×200, 0.37s at
640×360, 0.84s at 960×540.

A pair needs two flows (0.20s at 320×200), then each inserted frame costs one
blend (0.05s). The flow is computed once per pair and amortised over every
intermediate, so higher factors are cheaper per frame:

| factor | cost per inserted frame (320×200) |
|---|---|
| ×2 | 0.248 s |
| ×4 | 0.116 s |
| ×8 | 0.078 s |

**Retiming saves only when a rendered frame costs more than that.** This is
not a universal win and the first measurement said so loudly: a 2D canvas
frame renders in about 0.007s, so retiming a 2D scene is roughly 30× *slower*
than simply rendering every frame. Where it pays is the expensive tier — 3D
with shadows, depth of field and the full post chain, where a frame costs
seconds — and there it pays enormously.

Use it when `render_cost_per_frame > 0.25s` at ×2, or `> 0.08s` at ×8. Measure
your scene; do not assume.

## The flicker figure

Temporal incoherence is the characteristic failure of generated video, and
this architecture avoids it by construction — a frame is a pure function of
`t`, so there is nothing to flicker. That deserves a number.

Raw frame-to-frame difference conflates two things: the scene *moving*, which
is wanted, and the scene *changing*, which is not. Warping one frame onto the
next by the measured flow removes the first; whatever remains is the second.

```
explained = 1 − (residual after motion compensation) / (raw difference)
```

| sequence | explained | verdict |
|---|---|---|
| deterministic render | 0.87–0.94 | coherent motion |
| same frames, per-frame noise added | 0.22–0.50 | change is not motion |
| a frozen frame | 1.00 | static |
| alternating hard cut | 0.32 | change is not motion |

A low `explained` with a high `raw` is the signature of flicker. This is the
measurement that turns "ours is temporally stable" from a claim into a figure
you can put next to someone else's output.

## See also

[DIFFUSION.md](DIFFUSION.md) for where this sits in the broader audit of what
a diffusion model offers and what of it can be engineered.
