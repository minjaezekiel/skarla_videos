# Learning a style from references, without training

*`skarla/library.py` — a few dozen examples you chose, instead of a few
million you did not.*

A diffusion model learns from millions of images and keeps what it learned as
weights nobody can read. The same job can be done from a handful of
references, kept as numbers you can read, edit and argue with.

The reason that works is worth being precise about. You are **not** learning
to draw — the renderer already draws. You are learning *what to aim at*: how
much grain this kind of footage carries, how far it lets highlights clip, how
saturated its palette runs, how long its shots are, what its voices sound
like. That is a few dozen numbers, and a few dozen numbers need a few dozen
examples.

```python
from skarla import library

lib = library.Library("refs/")
lib.add_folder("~/Pictures/film-stills", tags=("noir",))
lib.add("~/Movies/plate.mp4", tags=("noir",))

print(lib.summary("noir"))
```

```
20 reference(s) tagged 'plates'
  statistic                  mean       sd              range  +/- more refs
  noise_chroma_ratio       1.5429   0.0164   1.5193..1.5726            0.0037
  acutance                 0.1519   0.0381   0.0918..0.2084            0.0085
  vignette                 0.2764   0.1815  -0.1272..0.5303            0.0406
  ...
  10/12 statistics have settled (standard error under a quarter of the spread)
```

Only measurements are stored. Media stays where it is on disk and is never
copied, so a library of a hundred films costs kilobytes, and nothing is
uploaded anywhere — every file named is read from the machine it runs on.

## A distribution, not a target

One reference gives you a number. Several give you a **range**, and the range
is the useful part: it says how much variation real examples of this style
actually contain, so "wrong" means *outside what real footage does* rather
than *different from the one picture I happened to have*.

## How many references is enough?

This is the question the diffusion comparison raises, and it has a measured
answer. Watching one statistic as references are added:

| references | chroma ratio | standard error |
|---|---|---|
| 2 | 1.5590 | 0.0057 |
| 3 | 1.5536 | 0.0063 |
| 5 | 1.5507 | 0.0039 |
| 8 | 1.5498 | 0.0029 |
| 12 | 1.5454 | 0.0039 |
| 20 | **1.5429** | 0.0037 |

The mean moves 0.016 in total and is flat from about eight examples. `summary`
reports the standard error of every statistic, so you can **watch it converge
instead of guessing** — when adding another reference stops moving the mean,
you have enough.

## Finding what is wrong, specifically

```python
lib.compare(my_frames, "plates")
```

```
judged against 20 references
  noise_chroma_ratio   mine 0.0000   references 1.5429 +/- 0.0164   -94.0 sd
  mid_grey             mine 0.9474   references 0.1826 +/- 0.0518   +14.8 sd
  saturation           mine 0.0137   references 0.0860 +/- 0.0123    -5.9 sd
  white_point          mine 1.0000   references 0.5132 +/- 0.0927    +5.2 sd
```

Every difference is reported in standard deviations **of the reference set**,
which is a far better yardstick than a constant in a source file. The render
has literally zero chroma noise where every real plate has 1.54 — that is the
kind of intricate detail nobody spots by looking, and it is one of the
clearest reasons a frame reads as CG.

## Aiming the grade at it

```python
fit = realism.match(frame, target=lib.target("plates"),
                    tolerance=lib.tolerance("plates"))
```

`target` is the means, `tolerance` is the spread. Passing both means each
statistic is judged against how much real examples of *that style* vary,
rather than against a number typed into [`REALISM.md`](REALISM.md). In the run
above this took statistics outside the reference range from **11 down to 5**.

## Voices too

Audio references go to the voice profiler instead of the picture
measurements, and `lib.voices(tag)` gives the central tendency — pitch, range,
cadence, timbre — of the delivery you collected. That is the same idea applied
to performance: a handful of recordings define a target, and
[`VOICE.md`](VOICE.md) fits toward it.

## Honest limits

- **Statistics are not content.** The library learns that this style has fine
  grain and crushed blacks. It does not learn what a face looks like. It
  closes the last gap on an image that is already correct — use
  [`CRITIC.md`](CRITIC.md) to find out whether it is.
- **Matching is bounded by fidelity.** Aiming a bright render at dark
  references will not make it dark, because the fidelity term refuses to
  repaint the scene. That is deliberate; see [`REALISM.md`](REALISM.md).
- **Garbage in.** The aggregate is only as coherent as the references. Twenty
  pictures from twenty different styles produce a wide, useless range — which
  at least shows up honestly as a large spread in `summary`.
- **Only twelve statistics are judged.** They are the ones that separate
  camera from CG. Composition, performance and story are not in here and
  never will be.

## See also

- `python3 tests/test_library.py` — 48 assertions.
- [`REALISM.md`](REALISM.md) — what the statistics mean and how the grade fits.
- `skarla/ingest.py` — deeper per-video style analysis; `python3 -m skarla ingest --help`.
