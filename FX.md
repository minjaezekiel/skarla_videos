# The effects graph

`skarla/fx.py` is the layer that takes pictures apart and puts them back
together: key a plate, blur it, glow it, warp it, pin it to something that is
moving, lay it over a background. Twenty-six operators, a graph that wires
them up, and — because this is the part that actually pays — a way to find
out what is wrong with the graph before rendering it.

```python
from skarla import fx

g = fx.Graph(960, 540, fps=24, duration=4.0)
plate = g.add("source", src="shots/actor.png")
cut   = g.add("key", input=plate)
soft  = g.add("blur", input=cut, radius=fx.ramp(0, 6, 1.0, 3.0))
bg    = g.add("gradient", start="#101828", end="#2b4a78")
g.output(g.add("over", layers=[bg, soft]))

print(fx.format_faults(g.check()))     # free
g.write("out/comp.gif")                # not free
```

Three decisions hold it up, and each one is a measurement rather than a
preference.

---

## 1. The wire format is linear, premultiplied RGBA

Between nodes an image is float32 RGBA, in **linear light**, with colour
already **multiplied by alpha**. Conversion happens exactly twice: when a
source enters the graph and when the output leaves it.

### Why linear

The same argument [KEY.md](KEY.md) makes. A half-covered white pixel over
black is 0.5 *in light*, which is **0.7354** encoded. Blend the encoded
numbers instead and you get **0.5000** — the grey fringe that gives a
composite away. The difference is 0.235, or sixty levels out of 255, on every
soft edge in the frame.

### Why premultiplied

This one only shows up the moment something *filters* a matted image, and
then it is unmissable.

A straight-alpha image stores colour and coverage separately, and says nothing
about what colour sits where coverage is zero. In practice something is always
there — most often, in this toolkit, the backing colour a keyer has just
driven the alpha to zero over. Blur that image and the filter mixes the
invisible colour into the visible edge:

| blur of a white disc, 1-pixel soft edge, green left in the transparent region | green cast at the edge |
|---|---|
| straight alpha, RGB and A blurred independently | **+0.2763** |
| premultiplied | **0.000000** |

The premultiplied form cannot carry colour where there is no coverage — the
multiply already destroyed it — so there is nothing to drag in. The recovered
edge colour after a premultiplied blur is exact to **0.00e+00**.

It is worth being honest about the shape of this argument. A *white* subject
on a *black* surround is a degenerate case: black is precisely what
premultiplied white at zero coverage looks like, so the two conventions agree
by accident. The first version of the test used that case, measured no
difference, and was wrong about why. The case that bites is the one with
colour in the transparent region, which is the case a keyer hands you.

Premultiplied also makes `over` a one-liner with no division and no special
case for empty pixels:

```python
out = top + out * (1.0 - top[..., 3:4])
```

and it is what makes `sample`, `resize` and every warp safe at an edge: a tap
that falls half outside the frame comes back half transparent rather than
smeared, because colour and coverage fall together.

### Where it does *not* apply

Two operators deliberately leave the wire format.

`grade` converts to encoded sRGB, grades, and converts back. Lift, gamma and
gain are *defined* on display-referred values; applying them to linear light
is a different operation that looks nothing like what a colourist means by
them.

`key` converts to encoded sRGB because that is the space `key.py` works in,
and that is the space a plate arrives in. Bending the maths to the pipeline
would have been the wrong way round.

---

## 2. The graph is a function of time

`g.at(2.5)` builds the frame at two and a half seconds. Nothing accumulates,
any instant can be asked for in any order, and the same graph always produces
the same bytes. Parameters may be constants or functions of time
(`ramp`, `keyframes`, `oscillate`, `wiggle`), so animation is not a separate
system bolted alongside.

This is not an aesthetic commitment. It buys two nodes that a frame-array
compositor cannot have:

**`retime`** runs the branch above it at a different rate — not by
interpolating frames, but by *asking for different instants*. A half-speed
shot is exact rather than reconstructed. The test for this does not compare
pictures; it records which instants the source was asked for, and checks that
a branch at `speed=0.5` queried `t=0.5` when the graph was asked for `t=1.0`,
and that the result is bit-identical to the source there.

**`echo`** reaches into the past for a motion trail the same way. Asking for
frame 50 does not require having rendered frames 1 to 49: a trail at `t=1.0`
with three taps at `spacing=0.1` asks for exactly `0.7, 0.8, 0.9` and the
present instant, and nothing else.

`retime(hold=True)` freezes a branch, which is interesting for a reason beyond
the obvious: it stops the subtree being time-varying at all, so the whole
thing collapses to a single evaluation for the entire render.

A `Graph` answers the whole of `anim.Scene`'s interface — same method names,
same signatures, same return types — so a comp is a shot anywhere a scene is.
`Timeline` cuts it, `inspect.sheet` lays it out, `vision.track` follows things
across it, and the preview server scrubs it, none of them knowing it is a
graph:

```
skarla sheet comp.py --attr graph        # the whole comp as one image
skarla probe comp.py --attr graph        # text diagnostics, zero vision cost
```

---

## 3. Measure the graph before you render it

A 120-frame comp costs minutes to look at and microseconds to interrogate.
Everything structural is found without computing a pixel.

### `check()` — free

Cycles, unconnected inputs, misspelt parameters, values outside their declared
range, sources that do not exist, nodes nothing uses, an `over` with one
layer, a key applied to something already keyed, a blur of radius zero. Each
fault carries the node, a severity, what is wrong and what would fix it:

```
error   hot/param:radious: glow has no parameter 'radious'
          fix: did you mean 'radius'?
error   warp/input:map: displace.map is not connected
          fix: g.connect(something, 'warp', 'map')
warning fog/orphan: nothing downstream uses this node
```

A misspelt parameter is an **error**, not a shrug. Silently ignoring an
unknown key is how a compositor lets you spend ten minutes rendering a glow
whose radius never took.

`at()` refuses to render a graph with errors at all. `strict=False` overrides
that, for diagnosis.

### `profile(t)` — one frame

Per node: how long it took, and **how much of the picture it actually
changed**. The second number is the one worth having.

```
node        op              ms   share  changed
sky         gradient      17.5   0.022        -   static
haze        blur         107.6   0.136   0.2559   static
cut         key          286.9   0.363   0.8170   static
glow        glow         159.1   0.201   0.1212
grain       grain         16.6   0.021   0.6139
```

A node reporting `changed = 0.0` did nothing: a glow thresholded above every
highlight in the shot, an empty matte, a blur that cannot blur. Finding that
costs one frame instead of a screenshot and a judgement call, and it is the
same economics as the rest of this toolkit — measure for free, look only when
measuring has run out.

### `cost()` — the caching, in numbers

A node is **static** when nothing above it varies with time, and a static node
is evaluated once for the whole render instead of once per frame. A node
feeding two branches is evaluated once per frame instead of twice.

On the eleven-node comp above (keyed subject, graded, glowed, over a blurred
and vignetted sky, with a title and grain), seven of eleven nodes are static:

| | node evaluations, 48 frames |
|---|---|
| without caching | 528 |
| planned | **199** |
| saved | **62%** |

The measured count after rendering 24 frames was **96**, which is exactly
`7 static + 4 dynamic × 24` — the plan, to the evaluation. Most of a comp's
cost usually hides in a background that does not change just because the actor
in front of it does.

---

## The operators

Twenty-six, in five kinds. `skarla fx --ops` lists them; `fx_operators` hands
the same thing to an agent as data, with every parameter's default, range and
meaning.

| kind | operators |
|---|---|
| source | `source` `solid` `gradient` `noise` `text` |
| filter | `blur` `glow` `exposure` `tonemap` `grade` `opacity` `sharpen` `vignette` `grain` `aberration` `crop` `transform` `distort` `displace` `matte` `key` `pin` |
| composite | `over` `blend` |
| time | `retime` `echo` |

Two operators carry a decision worth naming. `gradient` mixes its two
colours **as written** by default, so black-to-white meets at the mid-grey a
colour picker shows; mixing them as light is a different, brighter ramp and
is `space="linear"`. `text` takes its alpha straight from the glyph
rasteriser's coverage, because coverage is already a linear quantity —
decoding it as if it were an sRGB colour put a half-covered edge pixel at
alpha 0.214 instead of 0.5 and thinned every stroke.

`key` is the whole of [KEY.md](KEY.md) as one node. `pin` turns a
`vision.track()` measurement into a layer's motion — it takes those rows
directly — and with `stabilise=True` reads the same measurement the other way
to lock the camera onto the tracked feature instead.

Every operator is checked, mechanically, to build from its defaults alone and
return a legal frame: right shape, right dtype, finite, alpha in 0..1, no
negative light.

---

## The blur

A compositor is mostly a blur, so it is worth saying how this one works.

Pillow cannot help: `ImageFilter.GaussianBlur` rejects mode `F`, so a float
image has no fast path through PIL at all. The blur is therefore three box
passes by running sum — O(pixels), independent of radius — which is the
standard approximation and is what Pillow does internally for the integer
case.

Two things were measured rather than assumed.

**The axis matters more than the arithmetic.** Blurring `(H, W, C)` in place
means the cumulative sum runs along a strided axis. Transposing so the blurred
axis is the contiguous one, blurring, and transposing back is **1.75× faster**
despite the copies, and identical to the float32 epsilon (`5.96e-08`). The
sums are accumulated in float64; float32 was 1.3× faster again but drifts up
to `1.9e-04` at 1080p, and that is not a caveat worth 1.3×.

**Wide radii can be done at reduced resolution — but it is opt-in.** Blurring
a downsampled copy and scaling back up is exact up to σ 24, and from there:

| σ | error vs exact | speed |
|---|---|---|
| 24 | 0.0000 | 1.0× |
| 60 | 0.068 | 1.7× |
| 120 | 0.022 | 3.1× |
| 240 | 0.005 | 4.1× |

0.068 in linear light is seventeen quantisation steps, which is visible, so
`blur` does **not** do this by default. A filter that quietly approximates is
not something to discover later. `glow` turns it on, because a halo is diffuse
by definition and the error there measures **0.0011** on a real comp — well
under one quantisation step. Both are parameters, so either can be overridden.

A negative result worth recording beside it. A scalar function can often be
turned into an array operation by sampling it into a table — that is how
`gradient` applies an easing curve, and it is a large win there because the
alternative is a Python call per pixel. The same trick does **not** help the
sRGB conversions: a 4097-entry table is accurate to `1.6e-05`, a hundredth of
a quantisation step, and `np.interp` over a 1080p frame takes **481 ms**
against **136 ms** for the honest `np.power`. A table is worth it only where
what it replaces is worse.

Measured at 640×360, four channels:

| | ms |
|---|---|
| σ 4 | 74.9 |
| σ 22 | 74.5 |
| σ 88 | 86.3 |
| σ 88, reduced resolution | **32.0** |

Together these took the eleven-node demo comp from **468 ms/frame to
243 ms/frame**, with `glow` falling from 399 ms to 159 ms.

---

## Written down as data

A graph serialises to JSON, animation included, and comes back rendering
bit-identically. An animated parameter is written as a spec rather than a
function:

```json
{"name": "slide", "op": "transform", "inputs": ["cut"],
 "params": {"x": {"anim": "ramp", "from": -70, "to": 70,
                  "start": 0, "end": 1, "ease": "in_out_sine"}}}
```

Anything that genuinely cannot be written down — a live `Scene`, a numpy
array — is **named** in a `runtime_only` list rather than silently dropped,
and can be supplied again through `from_dict(..., sources=...)`.

This is what makes the graph usable by something that cannot drag a slider. An
agent reads the vocabulary with `fx_operators`, writes a comp as an object,
has it checked with `fx_check` for microseconds, diagnoses it with
`fx_profile` for one frame, and only then pays for `fx_render`.

---

## Bugs this layer introduced

Recorded because the interesting ones were all invisible from the code that
contained them.

**`pin` cached its first frame for the whole render.** A node is treated as
static when no parameter is a function of time. `pin` reads the clock
*directly*, through a parameter that is a plain list of tracked positions — so
nothing marked it time-varying, the first frame was cached, and the layer sat
still. The fix is one declaration. The lesson is that the fix is not
trustworthy on its own: the promise "static means constant" is now tested
mechanically against **every** operator, by evaluating each one at two
different instants with the cache defeated and failing any that claims to be
static while changing. That test would have caught this, and will catch the
next one.

**`check()` rendered a frame while checking.** It probed every callable
parameter at `t=0` to validate it — and a `source`'s `src` is a callable when
it is a `Scene`. So the free structural check quietly invoked the renderer.
Parameters declared as opaque are now left alone.

**`Graph.add("gradient", kind="radial")` was a TypeError.** The method's own
first parameter was called `kind`, and so is one of `gradient`'s. Making the
operator positional-only fixes the whole class of collision rather than
renaming one parameter.

**`resize` assumed four channels**, so `glow` — which blurs a three-channel
bright pass — crashed the moment it was given the reduced-resolution path.

**The premultiplied-alpha test proved nothing**, because a white subject on
black is the one case where straight and premultiplied agree. It measured a
difference of zero and was read as a passing test rather than a badly chosen
example. See §1.

**`text` thinned every stroke.** Glyph coverage was run through the sRGB
decode as though it were a colour. A font rasteriser emits coverage and the
supersampled downsample averages coverage, so the value is already linear: a
half-covered edge pixel was landing at alpha 0.214 instead of 0.5. Alpha now
matches the rasteriser's own coverage exactly (`0.00e+00`).

**`gradient` called its easing once per pixel.** `np.vectorize` is a Python
loop — two million calls to draw one 1080p ramp. It is a thousand-entry
table now, exact to `5.4e-06` — a seven-hundredth of a quantisation step.

---

## Known limits

- **Every node works at the graph's resolution.** There is no region of
  interest and no infinite canvas, so a blur near the frame edge is framed by
  the `edge` parameter rather than by data that is really there. This is a
  deliberate simplification; it is also the thing most likely to need undoing.
- **No GPU.** Everything is numpy. A 640×360 comp of eleven nodes runs at
  243 ms/frame, which is fine for authoring and slow for 1080p.
- **`echo` with many taps is linear in the taps**, because each one really does
  evaluate the branch at another instant. That is the honest cost of not
  having a frame store.
- **Smooth glows are exactly what GIF handles worst.** A clean 256-colour
  quantisation of a wide halo bands and dithers visibly; the same frame as PNG
  is clean. `encode_qc.py` already measures this.

---

## Tests

`tests/test_fx.py` — **146 assertions**, grouped by the three claims above
plus the operator sweep, the fault catalogue, serialisation and the
`Timeline` round trip.

```
python3 tests/test_fx.py
```
