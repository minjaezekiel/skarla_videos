# The diffusion bridge

[DIFFUSION.md](DIFFUSION.md) draws a sharp line: a learned prior over natural
images is the one thing in this project that cannot be engineered, and the
right answer is not to reimplement it but to **pay for one still and animate
it for free**. `skarla/bridge.py` is that line made into a module. It is the
door foreign pixels come through, and it is the only door.

```python
from skarla import bridge

got = bridge.import_still(
    "gen/alley.png", role="background",
    reference="shots/plate_02.png",          # a frame from your own shot
    generator={"model": "some-model", "prompt": "a wet alley at night"},
    ledger="imports")

print(got.report())
got.save("assets/alley.png")                 # written with its origin inside it
```

```
$ skarla bridge gen/alley.png --role material
gen/alley.png  384x384  as material  -> lighting
  detail      384x384
  blockiness  1.35
  baked light 0.473
  seam        18.25
  noise       0.0094 luma
  clipped     0.01%
  warning codec: an 8-pixel grid is 1.35x the surrounding detail: this has
          been through a lossy codec
          fix: re-export from the original as PNG; the blocks will survive
               every grade and show up in flat areas
  error   lighting: lighting is baked in (low-frequency luma spans 0.473)
          fix: a material is albedo, not a photograph of a lit surface;
               delight() it, or prepare(role='material') which does
```

That ran in milliseconds and used no vision call. The same image, asked for
as a backdrop instead, comes back with the codec warning only and exit code
0 — because a backdrop does not care whether the light is baked in, and a
material sample cares about nothing else.

---

## What it does not do

**It does not detect AI-generated images, and does not try.**

This needs saying first because the module measures images that often are
generated, and the temptation to turn a statistic into an accusation is
obvious. Provenance here is **declared, never inferred**. `generator=` is
recorded because you passed it. An image with no sensor noise and no JPEG
history is unusual; that is the whole of what anyone can honestly say about
it, and `inspect()` returns numbers with no field in which an opinion about
origin could live. A missing stamp is an absence of a declaration and
evidence of nothing.

The test suite asserts this rather than leaving it to good intentions:
`inspect()` is checked to return only numbers, sizes and booleans, and the
tool descriptions are checked to contain the disclaimer.

---

## 1. Measurement, because the alternative is looking

The organising principle of the whole toolkit applies here with unusual
force: a foreign still arrives with *no* guarantees, and the cheapest way to
find out what is wrong with it is to measure it. `inspect()` returns
everything [`realism.py`](REALISM.md) already knows how to read, plus four
measures that exist specifically for imported pixels.

### `honest_size` — how much of this file is real

Downsample by *k*, put it back, and compare. If nothing changed, there was
nothing there above that frequency. An image presented at 2048 that
round-trips through 512 unchanged is a 512 image in a 2048 file, and
rendering it at full size costs sixteen times the memory for no detail.

The threshold is the round-trip error as a fraction of the image's **own**
contrast — a flat image and a punchy one are then judged alike — with
`DETAIL_FLOOR = 0.01`. Measured on band-limited content:

| source | reported |
|---|---|
| native 256 render | 1/1 |
| the same, carried in 2× the pixels | 1/2 |
| carried in 4× | 1/4 |
| carried in 8× | 1/8 |

**Two limits, stated rather than discovered.** Content with energy right at
Nyquist defeats it: white noise upscaled 8× still reports 1/1, because a
bicubic upsample puts some of that energy back. And the ladder stops at the
first factor that loses something, so a soft image with one sharp caption
reports 1/1 — correctly, the caption really is there. Both errors are
*under*-reports, which cost memory rather than detail. There is a test that
asserts the white-noise blind spot, so that it stays a known limit rather
than becoming a surprise.

It also says nothing about history. A learned upscaler invents plausible
high frequencies and will not be caught by this. Nothing here pretends
otherwise.

### `blockiness` — has this been through a codec

JPEG quantises in 8×8 blocks, so a decoded JPEG steps at the block
boundaries. Compare the mean step *on* the grid with the mean step
everywhere else: 1.0 means the grid is invisible.

| | |
|---|---|
| clean render | 1.00 |
| a smooth gradient (the obvious false positive) | 1.00 |
| JPEG q22 | 1.26 |
| a real generated JPEG swatch | 1.35 |

`BLOCK_LIMIT = 1.15`. This survives re-saving as PNG, which is the point: a
decoded JPEG written to PNG is still a decoded JPEG, and the extension stops
being evidence the moment anyone converts anything.

### `baked_light` — albedo, or a photograph of a lit surface

A material sample has to be the colour the surface *is*, not the colour it
happened to be lit. This is the 5–95 spread of the low-frequency luminance:
a flat-lit swatch reads 0.010, the same swatch under a window reads 0.303.
`LIGHT_LIMIT = 0.12`.

### `seam_energy` — would this tile

Compare each pair of opposite edges with the steps just inside them. A
sample whose left edge continues naturally into its right edge scores about
1 however busy the picture is: the join is no bigger a step than the ones
the eye already accepts everywhere else.

| | |
|---|---|
| pure noise | 1.06 |
| a tile from `texture.tileable()` | 1.17–1.48 |
| an untreated photographic swatch | 9.76 |
| a left-to-right ramp | 127 |

`SEAM_LIMIT = 2.0`.

Two choices in it are worth stating, because the first version got both
wrong. It reads **all three channels**, not luminance: a seam can be purely
chromatic. The test builds a field that wraps exactly in luminance and not
at all in colour — luminance alone calls it seamless at 1.57, all three
channels score it 37.0. And the two axes are combined with **max**, not
mean: a texture that wraps across but not down does not tile, and averaging
would let the good axis pay for the bad one.

**This measure found a real bug.** Pointed at `texture.tileable()`'s own
output it scored 7.50 — worse than the untreated swatch it was made from.
The cross-fade was blending toward the oversize synthesis's *overhang*,
content that follows the tile and never touches row 0, so the seam it was
meant to remove stayed exactly where it was; and the horizontal pass then
overwrote the corner the vertical pass had just fixed. Both are fixed, the
wrap is now within 7% of the interior step, and the loose assertion that let
it through for that long has been tightened. The bridge could not honestly
ship a `fix:` line recommending a function that did not work.

---

## 2. Judgement is a function of the role

The same pixels are a fine backdrop and a useless material sample. So
`faults()` takes a role, and there are five:

| role | what it is for |
|---|---|
| `layer` | a plate to composite into a shot |
| `background` | a backdrop behind rendered content |
| `texture` | a sample to synthesise more of, with [`texture.py`](TEXTURE.md) |
| `material` | a surface sample: albedo and roughness, not a picture |
| `reference` | a style target, measured but never shown |

One image, three answers:

| | material | texture | background |
|---|---|---|---|
| baked lighting | **error** | warning | not mentioned |
| no alpha | — | — | — |
| blown highlight | warning | — | — |
| does not tile | — | warning | — |
| soft at full frame | — | — | warning |

A plate with no alpha is an **error** as a `layer` — there is nothing to
composite — and nothing at all as a background. Baked lighting is an error
for a material because a material is albedo by definition, and only a
warning for a texture because `delight()` can fix a texture in place.

Every fault carries a `fix:` naming the function that addresses it, so the
output is a next step rather than a complaint. `verdict()` collapses the
list to one word: the first error, else the first warning, else `ready`.

---

## 3. Making it belong

A generated plate dropped into a rendered shot gives itself away on
statistics before anyone looks at the content: no sensor noise, highlights
that clip flat, a different black point. `prepare()` points
[`realism.match`](REALISM.md) at a frame of your own footage and brings the
import's statistics to it.

```python
rgb, alpha, ops = bridge.prepare("gen/alley.png", role="background",
                                 reference="shots/plate_02.png")
```

`ops` is the complete list of what happened, and nothing happens that is not
in it:

```json
[{"op": "delight", "strength": 1.0, "baked_light": [0.4729, 0.11]},
 {"op": "resize", "to": [256, 256], "reason": "no detail above this size"},
 {"op": "realism.match", "score": [0.193, 0.409], "evaluations": 242,
  "params": {"grain": 0.0263, "lift": 0.02, "gamma": 1.23, "tone": 0.5,
             "softness": 0.65, "vignette": 0.17, "aberration": 1.2}}]
```

That list goes into the provenance, so what was done to an imported picture
stays recoverable.

**A grade is only applied if it helps.** `realism.score` is
`exp(-mean distance)`, so **higher is better** and 1.0 is a frame
indistinguishable from the reference. `realism.match` now carries `IDENTITY`
as one of its candidates and cannot return a grade worse than leaving the
picture alone — it used to, on exactly the case this module hits most often,
an import that already matches: measured 1.0000 → 0.6007 for a frame matched
against itself. When doing nothing is the right answer the record says so:

```json
{"op": "realism.match", "score": [1.0, 1.0], "higher_is_better": true,
 "left_alone": true, "evaluations": 50}
```

The `higher_is_better` flag is in the record because getting this backwards
is easy and silent, and a reader of the provenance should not have to guess.

`delight()` is the cheap de-lighting every texture pipeline has: whatever
varies slowly is called light, whatever varies quickly is called surface,
divide the first out and keep the mean. **It is wrong wherever the surface
itself has low-frequency colour** — a two-tone wall comes back one tone — so
it reports what it removed and leaves the judgement to you.

### What is judged on the prepared pixels, and what is not

Preparation can hide two things without undoing them, so those two are read
from the image **as it arrived**, not as it ends up:

- **blockiness.** Matching grain to your footage raises the noise floor over
  a JPEG's 8×8 grid, so the measurement stops seeing it — but the blocks are
  still in the data and will surface in the first flat area anyone grades.
- **clipped.** A clipped pixel has no value to recover, whatever is laid
  over it.

Everything else is judged on the prepared result, because that is what goes
into the shot. Both measurements are kept in the provenance.

---

## 4. Provenance, because this project has to be able to answer the question

Everything else in skarla computes its pixels from a specification.
Imported pixels are the exception, and an exception that is not written down
is a lie by omission. A project that cannot say which of its frames contain
somebody else's prior cannot answer the only question that matters when
somebody asks what in it was generated.

So there are two records, and they say the same thing.

**The ledger** is a project-level `imports/provenance.json`. Files are
recorded, never copied — the same choice [`library.py`](LIBRARY.md) makes.

```
$ skarla bridge --ledger imports
3 imported stills: 1 background, 1 material, 1 texture
  alley                  alley.png  1920x1080  background  some-model  2026-12-26
  leather                leather.jpg 384x384   material    some-model  2026-12-26
  sky                    sky.png    2048x1024  texture     undeclared  2026-12-26

no origin was declared for: sky
  pass generator={'model': ..., 'prompt': ...} at import time; nothing here
  infers it
```

**The stamp** is the same record written *inside* the PNG, as a `tEXt`
chunk. A sidecar file gets separated from its picture the first time anyone
moves anything; a chunk does not. Every decoder ignores chunks it does not
know, the payload is ASCII JSON (PNG `tEXt` is Latin-1, and a prompt is
not), and `skarla bits` already walks PNG chunks and verifies their CRCs —
so the record is both carried and inspectable with what is already here.

```
$ skarla bridge assets/alley.png --read-stamp
{
  "generator": {"model": "some-model", "prompt": "a wet alley at night"},
  "licence": "CC0",
  "ops": ["delight", "realism.match"],
  "role": "background",
  "sha256": "52ded4217892f7d2",
  "size": [1920, 1080],
  "source": "alley.png"
}
```

Stamping twice replaces rather than accumulates, the picture still decodes
pixel for pixel, and the file grows by the chunk rather than being
re-encoded — all asserted, including that the result still passes
`bitstream.verify`.

---

## 5. What an import becomes

An `Import` is not a picture, it is a picture plus what is known about it,
and it knows how to hand itself to the rest of the toolkit.

| | |
|---|---|
| `as_layer()` | `(rgb, alpha)` ready to composite; keys it with [`key.py`](KEY.md) if it has no matte |
| `as_texture(size, tileable=)` | any amount of the surface, through [`texture.py`](TEXTURE.md) |
| `as_material(scale, roughness)` | a `three.Material` projected triplanarly onto any geometry |
| `as_reference(tags=)` | handed to [`library.py`](LIBRARY.md) as a style target rather than as content |
| `as_source()` | parameters for an [`fx`](FX.md) graph `source` node |

`as_material` uses the same three-projection blend
[`materials.py`](MATERIALS.md) uses for its procedural surfaces, pointed at
a bitmap instead of a function. No UVs are unwrapped and no seam is
introduced, and the sample repeats every `scale` metres in every direction.

**`roughness` is a parameter, not a measurement, on purpose.** It is not
recoverable from one photograph of an unknown light: a matte surface under a
soft box and a gloss one under an overcast sky make the same picture. Fit it
with [`solve.fit`](SOLVE.md) against a reference, or set it and move on.

---

## The command line

```
skarla bridge IMAGE [--role R]              measure and judge; writes nothing
skarla bridge --roles                       the roles and what each needs
skarla bridge IMAGE --role material \
       --reference shots/plate.png \
       -o assets/x.png --ledger imports \
       --generator '{"model":"m","prompt":"p"}' --licence CC0
skarla bridge IMAGE --read-stamp            the provenance inside a PNG
skarla bridge --ledger DIR                  what in this project is not ours
```

Without `-o` or `--ledger` nothing is written, so the measurement is free to
run on anything. Exit code is 1 when the image has an error for its role,
which makes it usable in a build.

## The tools

`bridge_inspect`, `bridge_import`, `bridge_ledger`, `bridge_provenance` —
four of the 62 MCP tools. `bridge_inspect` is the one to reach for first: it
is the cheap half, and its description says in as many words that it cannot
tell you whether an image was AI-generated.

---

## Known limits

- **`honest_size` is blind to Nyquist-rich content**, and to learned
  upscaling. Tested and documented above, not fixed.
- **`delight` is wrong on surfaces with real low-frequency colour.** It
  reports what it removed so you can see when it was wrong.
- **`blockiness` detects an 8×8 grid, which is JPEG and MPEG-family intra
  coding.** A codec on a different transform size, or one that deblocks on
  decode, will not show up.
- **`seam_energy` compares edges, not content.** A sample whose opposite
  edges happen to be similar — a centred subject on a flat backdrop — scores
  low without tiling in any useful sense.
- **Roughness, metalness and normals are not recovered from a photograph.**
  Only albedo is, and only approximately, by de-lighting.
- **A match that cannot beat doing nothing returns identity**, and on
  genuinely dissimilar sources it often does: the fidelity term forbids
  moving far enough to close the gap. That is the honest answer, not a
  failure, but it means `reference=` is worth giving only when the import
  and the shot are the same kind of picture.
- **Nothing here infers origin**, which means the ledger is exactly as
  honest as whoever filled it in.
