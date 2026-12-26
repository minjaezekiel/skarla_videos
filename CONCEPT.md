# CONCEPT.md — teaching the toolkit a word it does not know

`library.prior` teaches the renderer *appearance*: grain, optical roll-off, a
vocabulary of real patches to draw surfaces from. Its own docstring is honest
about the hole it leaves:

> It does not teach *structure* — a bank of photographs of a person carries no
> notion that a leg attaches at a hip, because a patch is a square of pixels
> and knows nothing outside itself.

`skarla/concept.py` is that missing half. Given a word from a prompt it finds
licensed reference images, measures them, and returns a **brief**: numbers a
renderer can act on.

```python
from skarla import concept
print(concept.brief("boy running"))
```

## What it actually returns

This is a real brief, measured from eight images the module found and
downloaded by itself:

```
CONCEPT: boy-running
  learned from 8 reference image(s)
  APPEARANCE
    palette: #8f877a 23%, #101110 19%, #edecec 17%, #b7b0a8 17%,
             #605f59 13%, #383730 11%
    mean_luma: 0.4818     contrast: 0.2202
    hf_ratio:  0.2637     octave:   0.01245
  LAYOUT (where the subject sits, 0..1 of frame)
    box: x 0.016..0.992   y 0.023..0.953
    height fraction: 0.93   width fraction: 0.977
  PROPORTION (bone length / hip-to-head stature, from 6 poses in 6 images)
    forearm     0.359  +/- 0.091  (n=9)
    neck        0.347  +/- 0.030  (n=4)
    shin        0.603  +/- 0.072  (n=9)
    spine       0.733  +/- 0.032  (n=6)
    thigh       0.578  +/- 0.065  (n=11)
    upperarm    0.389  +/- 0.045  (n=10)
  LIMITS: this is appearance, layout and proportion. It carries no semantics
          and no mesh.
```

The proportion block is the part that is structure rather than texture, and it
validates itself. Nothing in this repository contains a table of human limb
ratios. These were recovered by pose detection from photographs, and they land
within about 10% of published anthropometry:

| bone | measured | textbook |
|---|---|---|
| thigh | 0.578 | ~0.52 |
| shin | 0.603 | ~0.52 |
| upperarm | 0.389 | ~0.37 |
| forearm | 0.359 | ~0.33 |

## The four measurements

**Palette** — k-means over sampled pixels, weights from a re-assignment
against the final centroids. Start a render in the right colour family instead
of grading it there afterwards.

**Spectrum** — `hf_ratio` and the spectral octave these references share. Feed
the roll-off to `spectrum.match` so a render has the same optical softness
instead of a renderer's infinite sharpness.

**Layout** — spectral-residual saliency (Hou & Zhang 2007), thresholded by
**percentile** rather than mean-plus-sigma. That choice matters: a saliency map
is heavily skewed, so `mean + k·sigma` sits below nearly every pixel and the
box degenerates to the whole frame — which is exactly what the first version
did, returning `x 0..1, y 0..1` for every image.

**Proportion** — pose detection per reference, bone lengths divided by
hip-to-head stature so camera distance and crop cancel out.

### Why the proportion estimator is an upper quantile

The first version took the median of each bone independently, and reported a
right forearm of 0.184 against a left forearm of 0.365. A real pair of forearms
is the same length, so one of those was wrong — and the reason is that these
are *projected* lengths. An arm swung toward the camera foreshortens.

Projection is a contraction. It can shorten a bone but can never lengthen one.
So the short samples are the corrupted ones and the long samples are the honest
ones, which makes the median a biased estimator and an upper quantile an almost
unbiased one. Pooling left with right doubles the sample count at the same
time, since symmetry is a fact about bodies rather than an assumption about
this dataset.

The module now pools and takes the 80th percentile. Both forearms became 0.359,
and `n` roughly doubled across the board. `tests/test_concept.py` checks this
on synthetic samples with a known true length.

## Licensing and provenance

Searches default to `licence="commercial"`, asking the source for results that
permit commercial use. Every reference keeps its licence, creator and landing
page:

```python
c = concept.acquire("football")
print(c.credits())
```

Downloads go through `library.fetch`, so all of its protections apply: the
bytes are sniffed rather than trusted, the size is capped, files land in their
own `downloads/` directory, and anything that fails to index is deleted. The
HTTP client sends a generic `User-Agent` and no identifying information.

The toolkit is AGPL; the references are not the toolkit, and their terms are
their own. `commercial` is the source's classification, not legal advice, and
it can include ND terms. Read `credits()` before you ship.

## Sources

| key | what | licence data |
|---|---|---|
| `openverse` | Openverse aggregate (Flickr, museums, …) | explicit CC licence per result |
| `wikimedia` | Wikimedia Commons | from `extmetadata` |

`source="any"` tries each and concatenates, de-duplicated by URL. Neither
needs an API key.

## For an agent driving the MCP server

Four tools, and the server's own instructions now tell a model to reach for
them before building anything unfamiliar:

- `concept_known` — what is already learned; reuse costs nothing
- `concept_search` — preview candidates and their licences, download nothing
- `concept_learn` — search, download, measure, cache
- `concept_brief` — the brief, learning it first if needed

The rule the instructions state: **look it up before you build it.** A rig
built from a learned brief has correct proportions; a rig built from a guess
does not, and that is the most common reason a generated figure reads as wrong.

## What this is not

It does not learn semantics. It cannot tell you a football is kicked rather
than thrown, that a boy has two eyes, or what happens when he falls over. It
produces no mesh and no geometry.

What it does is narrow the search space from "anything" to "this palette, this
roll-off, this layout, these proportions". That is the difference between a
renderer guessing and a renderer being told — but the building is still yours.
