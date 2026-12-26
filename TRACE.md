# Trace: bitmaps back into curves

`skarla/trace.py` turns a raster image into filled bezier paths. Quantise
to a palette, follow each colour's boundary exactly, find the corners,
smooth the staircase off, fit cubics, report how close the result is.

```python
from skarla import trace as T

d = T.trace("logo.png", colors=6, tolerance=1.0, background="auto")
d.save_svg("logo.svg")
T.quality("logo.png", d)
# {'mean_abs': 0.0054, 'p95_abs': 0.020, 'psnr': 30.0, 'shapes': 5,
#  'segments': 69, 'bytes_svg': 3079, 'bytes_png': 192000}
```

```bash
python3 -m skarla vector logo.png --svg out/logo.svg --colors 6 --tolerance 1.0
```

The test logo, 320×200, six colours, 568 ms. `background="auto"` — what
the CLI does — finds the flat colour behind everything and leaves it
undrawn rather than tracing a rectangle the size of the frame:

| tolerance | segments | fidelity | 95th pct error | SVG |
|---|---|---|---|---|
| 0.5 | 102 | 33.6 dB | 0.016 | 4,461 B |
| **1.0** | **69** | **30.0 dB** | **0.020** | **3,079 B** |
| 2.0 | 47 | 26.7 dB | 0.024 | 2,118 B |
| 4.0 | 41 | 23.9 dB | 0.027 | 1,823 B |

The original PNG is 13,206 bytes, so the default row is **a quarter of the
size** and resolution-independent.

Without it, the background becomes a shape like any other, and that one
rectangle drags everything down — it is the largest region, so it is
quantised and fitted along with the rest, and every pixel of it that is
slightly off counts:

| tolerance | segments | fidelity | 95th pct error | SVG |
|---|---|---|---|---|
| 0.5 | 356 | 22.4 dB | 0.027 | 15,438 B |
| 1.0 | 171 | 21.6 dB | 0.031 | 7,362 B |
| 2.0 | 103 | 20.1 dB | 0.039 | 4,408 B |
| 4.0 | 81 | 18.9 dB | 0.051 | 3,360 B |

Two to three times the segments for 8 dB less. The second table is the one used
for the diagnostics further down, because it exercises more of the
pipeline; the first is what you actually get.

---

## The pipeline, and why each step is where it is

### 1. Quantise

Deterministic k-means++, with the first centre pinned to the mean rather
than drawn at random. Same image and same seed, same palette, always — a
tracer whose output moves between runs cannot be diffed, and a diff is how
you find out whether a change helped.

### 2. Follow the boundary

`contours` walks pixel edges and is **exact**: the polygon it returns
encloses precisely the pixels in the mask, no more and no fewer. Tested on
eight cases, all exact:

| mask | pixels | loops |
|---|---|---|
| a square | 100 | 1 |
| a square with a hole | 336 | 2 |
| a disc | 697 | 1 |
| two separate blobs | 50 | 2 |
| two blobs touching at a diagonal | 50 | 2 |
| random noise | 689 | 64 |
| one pixel | 1 | 1 |
| the whole frame | 144 | 1 |

The diagonal-touch row is the one that needs a decision. Two pixels meeting
corner to corner are either one region or two, and both answers are
defensible; this follower takes the sharpest right turn available, which
makes them two. The alternative joins blobs that no human would call
joined.

### 3. Find the corners — on the raw boundary, while they are still sharp

This step took three tries and each failure was instructive.

**The immediate neighbours are the wrong thing to ask.** A traced boundary
runs along pixel edges, so *every* vertex turns ninety degrees. A corner
test on adjacent points fires everywhere, nothing is ever fitted as a
curve, and the tracer returns the staircase it was given — faithfully, as
988 bezier segments. Direction has to be measured over an arc-length
window, far enough that the staircase averages out to the slope it
represents while a real corner still turns the whole angle.

**A three-pixel window is not far enough, and the tolerance is the wrong
thing to scale it by.** The window exists to average out a *one-pixel*
staircase, and a staircase is one pixel whatever fit you asked for — so
tying its width to the tolerance alone, which is what `3 × tolerance` did,
makes it three pixels at the default. At three pixels a **circle reports
121 corners**. The letter S of the test logo reported 35, on a glyph with
about six — and reported *more* of them at a three-pixel window than at
two, which is the signature of noise rather than geometry.
`CORNER_WINDOW` is now `max(5.0, 3 × tolerance)`, and the window is also
capped at an eighth of the loop so a small shape still has room to turn.

**The bumps are real, so a wider window alone cannot fix them.** A
quantised boundary carries single-pixel protrusions, and a bump genuinely
reverses direction: the test is right to call it a corner and wrong about
what it means. `PRE_SMOOTH` runs one unpinned smoothing pass before
measuring. Measured across the test logo at the production five-pixel
window, against the number of corners each shape actually has:

| shape | has | raw | one pass | two |
|---|---|---|---|---|
| the canvas rectangle | 4 | 4 | **4** | 4 |
| a rounded square | ~4 | 46 | **3** | 3 |
| a circle | 0 | 43 | **0** | 0 |
| a smaller circle | 0 | 28 | **0** | 0 |
| a stadium | 0 | 8 | **0** | 0 |
| the letter K | ~7 | 42 | **21** | 14 |
| the letter S | ~5 | 25 | **11** | 8 |

One pass settles every large shape onto the right answer and leaves the two
letters over-counted. That is the correct side to err on: a spurious corner
costs a segment, a missed one costs the shape. Two passes brings the
letters closer to their true counts and **does not pay for it** — at
tolerance 1.0 the fidelity is identical at 21.6 dB and it costs three more
segments, while at 8× magnification the glyph terminals are visibly
softer. Three passes is worse again, 186 segments for the same 21.6 dB.

At the old three-pixel window the same experiment reads very differently —
the raw circle reports **121** corners rather than 43, and two passes
rounds the canvas rectangle's four real corners away entirely. The window
and the pass count have to be chosen together.

Only the *directions* are measured on the smoothed copy. The indices point
at the raw vertices, so nothing moves.

### 4. Smooth, with the corners pinned

A traced boundary is the true outline plus a staircase, and the staircase
is zero-mean: averaging removes it and leaves the outline. Fitting without
this fits the staircase, and the result is both lumpy and enormous.

The corners are pinned **and so are their immediate neighbours**. Pinning
the corner alone holds that one point and lets the averaging pull the
points either side of it inward, so a short flat run between two nearby
corners — the cut end of a letter stroke, four or five pixels across —
bows and the terminal comes out tapered instead of square. Smoothing is
here to take a staircase off a long run; next to a corner there is no run
to speak of and nothing to gain.

### 5. Fit, at full density

The boundary goes to the fitter **undecimated**, and that is deliberate.

Running Ramer–Douglas–Peucker first is the obvious economy and it is a
trap. Least squares is not hurt by extra samples. The error test that
decides whether to split a run is, because it can only measure error where
there is a sample.

The failure is quiet and total. The test logo's dark pill — a 150×18
stadium — decimated to 18 points and split four ways leaves runs of five.
One cubic with two fixed end tangents has enough freedom to pass through
five points almost exactly, so the error test saw nothing to split and
returned four segments that **overshot the shape by twelve pixels**. It
rendered as a white blob with a dark crescent underneath, and every
summary number said it was fine. Keeping every point:

| | decimated | full density |
|---|---|---|
| fidelity | 13.2 dB | **21.6 dB** |
| 95th percentile pixel error | 0.710 | **0.031** |
| segments | 118 | 171 |

Twenty-three times less error at the 95th percentile for 45% more
segments. Decimation is the fitter's job and the fitter does it better.

`simplify` is still there and still Ramer–Douglas–Peucker; it is just not
in this path.

### The least-squares fit itself

Schneider's method: fixed end tangents, chord-length parameterisation,
Newton reparameterisation, recursive splitting at the worst sample when the
error is over tolerance.

One bug in it was worth more than everything else on this page. With
`p1 = p0 + α₀·t₀` and `p2 = p3 + α₁·t₁` substituted into the cubic, the two
*inner* Bernstein terms each contribute a fixed part as well as an unknown
one: `3mt²u·p1` carries `3mt²u·p0` with it, and `3mt·u²·p2` carries
`3mt·u²·p3`. Leaving those out of the fixed vector is the easy slip,
because the formula then looks exactly like the two end terms — and it asks
the solver to cover them with the tangent lengths instead.

Measured on a quarter circle of radius 50, it returned α = **64.9** where
the exact answer is 27.61. An error of 19.5 pixels on a curve that one
cubic fits to three thousandths of one.

Corrected:

```python
base = ((mt ** 3) + 3 * mt * mt * u)[:, None] * p0 \
    + (3 * mt * u * u + u ** 3)[:, None] * p3
```

A quarter circle of radius 50 now fits in **one** segment with its control
point at (49.56, 28.05) against the ideal (50.0, 27.61). A full circle
given as a clean polyline takes **four**, which is what a circle needs;
before the fix it took 228. A circle arriving as *pixels* takes 12 at
tolerance 1.0 — the extra eight are the quantised boundary, not the
fitter.

### Splitting a loop with no corners

A closed loop with no corners — a circle, a blob — is split into quarters
rather than fitted in one piece. One cubic from a point back to the same
point is degenerate: the two end tangents are opposite and no curve
satisfies them, so the fitter splits at the worst sample and recurses, and
both halves inherit the problem. On a 400-point circle that produced
**239 segments** for a shape four cubics describe to a thousandth of a
pixel. A loop with one corner has the same trouble at that corner and is
cut in thirds for the same reason.

---

## Reading the quality report

`quality()` renders the trace and compares it to the original.

`psnr` is the headline and `p95_abs` is the one that catches disasters.
Mean error hides a small region that is completely wrong — the overshooting
pill above moved `mean_abs` from 0.014 to 0.070 while `p95_abs` went from
0.031 to 0.710. A number that moves 23× is a number you notice.

It composites on `drawing.dropped` by default — the background colour the
trace decided not to draw. Passing nothing there once gave a reading of
2.0 dB on a trace that was actually at 25.7, because it was comparing a
cream picture against black.

---

## What this is for

Three things.

A logo arrives as a PNG and has to be animated, scaled, or recoloured.
Tracing it gives paths that do all three.

A diffusion model or a photograph gives pixels, and the toolkit's
[bridge](BRIDGE.md) wants something it can measure and manipulate. Curves
are that.

And it closes the loop with [VECTOR.md](VECTOR.md): artwork goes in as SVG
or Lottie, frames come out, frames go back in as curves. Nothing in the
pipeline is a dead end at the raster.
