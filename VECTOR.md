# Vector: SVG and Lottie, read and rasterised

`skarla/vector.py` turns resolution-independent artwork into frames. It
imports SVG and Lottie, holds them as paths and transforms, and fills them
with an analytic scanline rasteriser. A Lottie composition is a `Scene`, so
it goes through the timeline, the effects graph and the encoder like
anything else skarla draws.

```python
from skarla import vector as V

d = V.load_svg("logo.svg")
d.render(scale=4).save("logo@4x.png")

sc = V.LottieScene.load("intro.json")
sc.info()        # {'width': 320, 'height': 200, 'fps': 24, 'frames': 48, ...}
sc.render_time(0.75)
```

```bash
python3 -m skarla vector logo.svg -o out/logo.png --scale 4
python3 -m skarla vector intro.json -o out/intro.apng
python3 -m skarla vector photo.png --svg out/photo.svg --colors 8
```

---

## The rasteriser

An active edge table, one scanline at a time. Coverage along x is
**analytic** — the exact fraction of each pixel the span covers, not a
sample count — and y is supersampled, four rows per pixel by default.

That split is the whole design. Supersampling both axes at 4×4 costs
sixteen tests per pixel and still quantises coverage to sixteenths.
Analytic in x and sampled in y costs four, and the x error is zero.

Measured against the exact area of the **polygon** given, not of the
circle it approximates — the distinction matters, because at r=10 the
80-gon is already 0.1% smaller than its circle and charging that to the
rasteriser would flatter it on the large discs and slander it on the
small ones:

| shape | filled | polygon's exact area | error |
|---|---|---|---|
| disc r=10, 80 edges | 314.00 | 313.836 | 0.052% |
| disc r=40, 320 edges | 5,026.53 | 5,026.225 | 0.0060% |
| disc r=120, 960 edges | 45,239.11 | 45,238.611 | 0.0011% |

The remaining error is y supersampling, and it falls as the shape grows
because the sampled axis has more rows to work with.

A pixel-aligned square comes out at exactly its area, interior pixels at
exactly 1.0 and outside pixels at exactly 0.0 — no fringe, which a
sampled rasteriser cannot promise. An edge at x = 10.25 gives exactly
0.750 coverage.

A 1000×1000 fill with 512 edges takes 162 ms.

### Winding

Both rules, and they are not interchangeable. On a pentagram drawn the way a
pentagram is drawn — one closed path through every second vertex of a
pentagon, so it crosses itself — the nonzero rule covers 11,240.0 px and
even-odd 7,766.6, a ratio of **1.447**. The difference is the five-sided
core that even-odd declares a hole and nonzero fills.

Trace the same star as an outline instead, following its ten points
without crossing, and both rules give the same answer. The rules only part
company where a path crosses itself, which is worth knowing before
concluding that a renderer has them confused.

A hole only *is* a hole under the nonzero rule when it is wound the other
way. A square of 1600 px with a counter wound opposite gives 1200 under
both rules; wound the same way it gives 1600 under nonzero and 1200 under
even-odd. Importers that get this wrong produce art that looks right until
someone fills it the other way, so the trace writes its counters with the
winding the contour follower found, never a guessed one.

### Strokes

A stroke becomes a filled polygon: a quad per segment plus a disc at every
join. Two things went wrong here and both are worth knowing.

The quads and the join discs were wound in **opposite** directions, so
under the nonzero rule they cancelled where they overlapped and a stroked
curve rendered as a string of beads. Every piece is now forced
counter-clockwise before it is filled.

And a `z`-closed subpath rendered open — a closed triangle came out as a
"7" — because `flatten` did not repeat the start point. It does now, under
`close=True`.

Joins are never skipped. The first version skipped them when the turn was
small, on the reasoning that the quads already overlap; they overlap on the
inside of the turn and leave a notch on the outside, which scalloped every
curve.

---

## SVG

Paths with the full command set including elliptical arcs (`A`, by the
F.6 conversion to cubics), `rect` with corner radii, `circle`, `ellipse`,
`line`, `polyline`, `polygon`, groups and nested transforms, `matrix`,
`translate`, `scale`, `rotate` with an optional centre, `skewX`, `skewY`,
presentation attributes and `style=` with CSS precedence, `display:none`,
`fill-rule`, stroke width scaled by the transform, `#rgb`, `#rrggbb`,
`rgb()` and the named colours, units in px, pt, pc, in, cm and mm, and a
`viewBox` fallback when width and height are absent.

**What it cannot do is reported, not dropped.** `d.skipped` counts what was
not imported by kind, and `report()` prints it:

```python
>>> V.load_svg("poster.svg").skipped
{'text': 3, 'image': 1, 'filter': 2}
```

Text is the big one: rendering it needs a font engine and the glyphs the
file assumes. A file whose text was silently discarded looks like a
successful import until someone notices the words are gone, which is why
this is a count and not a warning that scrolls past. `<defs>` is skipped
*without* being reported, because that is correct — definitions are not
drawn.

Malformed XML is refused rather than half-parsed.

`to_svg()` round-trips: the same shapes, the same segment counts.

---

## Lottie

A Lottie composition becomes a `LottieScene`, which implements the whole
`Scene` interface — `frame_count`, `time_at`, `at`, `render_time`,
`render_frame`, `frames`, `info` — so everything downstream treats it as
an ordinary scene.

Shape layers, `sh` free paths, `rc` rectangles, `el` ellipses, groups,
fills, strokes, transforms, and keyframed values with the `o`/`i` bezier
timing handles honoured rather than linearised.

Two Lottie details cost time and are worth writing down:

**Scalars are wrapped.** A rotation of zero is `[0]`, not `0`. So is
opacity, stroke width, and anything else that could in principle be
multi-dimensional. `_scalar` and `_pair` unwrap them; without that, every
rotation raised a `TypeError` on the first frame.

**The composition's end and the last keyframe need not agree.** The test
file's position keyframe lands at frame 50 and the composition stops at 48,
so the move is still in progress when the last frame is drawn. That is the
file's choice and `at` honours it rather than snapping to the end value.
Past the end it returns an empty frame rather than raising.

Image layers and text layers are reported in `skipped`, same as SVG.

---

## Why this is in a video toolkit

Three reasons, all of them about cost.

A vector frame is a few kilobytes that render at any size. The test logo is
a 13,206-byte PNG at 320×200; as 171 curves it is 7,362 bytes and renders
at 4K without pixelating.

Motion graphics are already authored this way. Lottie is what a designer's
After Effects work arrives as, and importing it is cheaper than asking
anyone to rebuild it.

And a shape you can measure is a shape an agent can check. The rasteriser
returns coverage, so "does the logo overlap the lower third" is arithmetic,
not a vision call. That is the same economics as the rest of the toolkit:
measure first, look only when measurement cannot answer.

See [TRACE.md](TRACE.md) for the other direction — pixels back to curves.
