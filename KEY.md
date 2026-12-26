# Keying and compositing

*`skarla/key.py` — pull a matte, recover the edge, and put the two together
in the light rather than in the numbers.*

Compositing is where a shot either survives or announces itself. Everything
else in this toolkit can be right and a grey fringe around the subject will
still tell every viewer that two images were glued together. This module is
small because the hard parts are three specific decisions, each of which has
a correct answer that can be measured.

```python
from skarla import key

plate = key.read("shot.png")
backing = key.suggest(plate)["colour"]          # ask the plate, don't guess
alpha = key.chroma(plate, colour=backing)       # pull the matte
fg = key.unmix(plate, alpha, backing)           # recover the edge colour
out = key.over(fg, alpha, key.read("sky.png"))  # composite in linear light

report = key.quality(fg, alpha, backing)        # and check your work
print(report["verdict"])                        # -> "clean"
```

---

## The three decisions

### 1. Alpha comes from the backing, not from a slider

A chroma key is usually written as a distance from a colour with a tolerance
and a softness the operator nudges until it looks right. That is unusable for
anything that cannot see, and it is also the wrong model. A pixel on a soft
edge is a *linear mixture* of the subject and the backing, in proportion to
how much of the pixel the subject covers. So coverage is recoverable
arithmetic, not taste.

`chroma` builds a discriminant — the backing channel minus a balance of the
other two — and measures it at pure backing. Alpha is then the position of
the pixel between "the discriminant the backing has" and "none at all":

```python
d  = a[..., k] - (b * a[..., o1] + (1 - b) * a[..., o2])
db = c[k] - (b * c[o1] + (1 - b) * c[o2])       # at pure backing
alpha = clip(1 - (d - tolerance) / span, 0, 1)
```

On the test plate this took the edge error from **0.3704 to 0.1364** against a
known ground-truth matte, with the backing and the core already exact.

**The core threshold.** Green bounced onto the subject raises the
discriminant there, so a single ramp reads a green-lit cheek as half backing.
Adding `core=0.45` — below 45% of the backing's discriminant a pixel cannot
*be* backing — took the core error from 0.111 to **exactly 0.000000** and the
edge to 0.1364.

**The matte reaches its ends.** `chroma` finishes with `snap`, which pushes
anything below a thousandth to exactly 0 and anything above 1−1/1000 to
exactly 1. This is not cosmetic. An earlier version left the backing at
alpha `1.651e-4` — invisible, and indistinguishable from zero to the eye —
and `unmix` divides by coverage. Dividing by 1.651e-4 multiplied the
residual six thousand times, and the transparent region of a green-screen
shot came back *blue*. A matte that is nearly transparent and a matte that is
transparent are different objects to everything downstream.

### 2. The edge colour is recoverable, and despill cannot recover it

A half-covered pixel does not contain the subject's colour dimmed. It
contains the subject's colour *mixed with the backing*. Pulling green out of
it — what a despill does — leaves the subject dark and desaturated, because
it removes light that belonged to the backing rather than returning the light
that belonged to the subject. The mixture is invertible:

```python
subject = (observed - backing * (1 - alpha)) / alpha
```

Measured on the soft edge band of the test plate, error against the true
subject colour:

| | ideal plate | with spill |
|---|---|---|
| leave it alone | 0.114 | 0.139 |
| despill | 0.062 | 0.078 |
| **unmix** | **0.018** | **0.056** |
| unmix, then despill | — | 0.085 |

That last row is the finding worth keeping: **despill after unmix makes the
edge worse.** The unmix has already accounted for the backing's share of the
pixel; despilling then removes green a second time, green that by then
belongs to the subject. Despill is for bounce in the *core*, where there is
no reliable coverage to divide by. The order is key → unmix → composite.

Despilling *before* the key is worse still (edge 0.379 against 0.162): it
strips green out of exactly the semi-transparent pixels where green is the
backing's legitimate contribution, and the matte you pull afterwards is wrong.

The divisor is floored at `0.02`. Below that there is not enough subject in
the pixel to recover and the floor stops noise being amplified; fully
transparent pixels are left untouched, which is why the matte has to reach a
true zero first.

### 3. Compositing happens in light

sRGB is not linear. A pixel of 0.5 is not half as much light as a pixel of
1.0, it is about 21% as much. Blending two sRGB values directly averages the
wrong quantity, and the error is largest exactly at the half-covered edge
pixels where the eye is looking.

A pixel half covered by white over black should be **0.7354** encoded.
Blending the encoded values gives **0.5000**. That gap, around every edge of
every composite, is the dark fringe that gives away bad compositing — and it
is not a tuning problem, it is an arithmetic one.

`over` decodes to linear, premultiplies, blends, and re-encodes. `despill`'s
`preserve` option does the same: an earlier version applied its luminance-
preserving gain to sRGB values, which scales luminance by `g**2.4` and
brightened the subject from 0.2586 to 0.3104. Applied in linear light it
preserves luminance **exactly** (0.258596 → 0.258596).

---

## Naming the backing

Every function that needs to know the backing colour takes one, and you
should give it one:

```python
key.quality(fg, alpha, colour=backing)
key.despill_report(fg, alpha, colour=backing)
```

Left to guess, they call `suggest` on whatever image they were handed. Hand
them a composite over a blue sky and they will report, with confidence, that
your green screen has blue spill. `suggest` is for reading a *plate*; once
you know the answer, pass it.

---

## Reading the plate

`suggest` reports what it found before you commit to a key:

```python
>>> key.suggest(plate)
{'backing': 'green', 'colour': (0.1059, 0.5373, 0.1725), 'hex': '#1b892c',
 'purity': 0.398, 'evenness': 1.0, 'tolerance': 0.055,
 'note': 'a clean, even backing'}
```

`purity` is how far the backing stands off its own other channels — low
purity means a dim or washed backing and a hard key. `evenness` is how
uniform it is across the frame; a lit-unevenly screen needs a garbage matte
or a per-region key, and no tolerance will fix it. The suggested `tolerance`
is derived from the spread actually measured, not a constant.

---

## Other mattes

`luma(img, low, high, invert)` for a subject against black or white.
`difference(img, plate)` when you have a clean plate of the empty set — no
backing colour required, and the only option when the subject *is* green.
A difference matte needs the subject and the plate to differ: on a fixture
where 12.9% of pixels matched by construction it is unkeyable, and no
parameter rescues that.

`clean_matte(alpha, fill_holes=, drop_specks=)` fills enclosed holes and
drops isolated islands by connected-component area. `shrink` chokes or
spreads the matte by a pixel count; `feather` softens it.

---

## Scoring the result

`quality` returns numbers rather than an opinion, and `verdict` names the
worst of them rather than averaging — one ruined edge ruins the shot.

```
subject_fraction   0.2598
backing_fraction   0.73111
edge_fraction      0.02523
edge_spill         0.00000
core_spill         0.00083
holes              0
specks             1
verdict            clean
```

**Spill is weighted by coverage.** Backing colour sitting in a transparent
pixel never reaches the composite, and the edge band deliberately includes a
dilated ring of such pixels so that a choked matte is still measured. Counted
unweighted, those pixels are two-thirds of the rim on a typical frame, and a
flawless matte scored 0.233 — a fault that existed only in the metric. The
weighted figure is what will actually be visible.

The same plate, through the three stages:

| | edge_spill | core_spill | verdict |
|---|---|---|---|
| raw plate | 0.21459 | 0.00083 | edge-spill |
| after unmix | 0.00000 | 0.00083 | clean |
| unmix + despill | 0.00000 | 0.00000 | clean |

A perfect composite does not score zero on every metric, because a subject is
allowed to be green. The benchmark in the tests is a composite built with the
*true* alpha and the *true* subject colour, not an absolute.

---

## From the command line

```
skarla key plate.png -b sky.png -o comp.png
skarla key plate.png --analyse
```

`skarla key` exits 1 when the verdict is anything but clean, so it drops into
a build without a wrapper. `--no-unmix` skips the edge recovery if you want
to see what it was doing.

---

## As a tool

`key_analyse` reads a plate and reports what it found. `key_pull` keys,
unmixes, composites and scores in one call, and returns the report alongside
the written file. Both thread the measured backing colour through every stage
rather than re-deriving it, for the reason above.
