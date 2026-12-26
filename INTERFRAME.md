# Inter-frame APNG: write only what changed

An APNG frame does not have to be the size of the canvas. `fcTL` carries an
offset and a size, so every frame after the first can be just the rectangle
that actually changed, with the rest of the picture left exactly as the
previous frame drew it. `skarla/codec/apng.py` does that by default.

```
$ skarla render scenes/bounce.py -o out/bounce.apng
wrote out/bounce.apng  4675.7 KiB  300 frames  640x360@60  in 14.10s
  inter-frame: 29% of the pixels never written  {'key': 1, 'rect': 295, 'full': 4}

$ skarla render scenes/bounce.py -o out/bounce.apng --bands 4
wrote out/bounce.apng  3387.1 KiB  300 frames  640x360@60  in 11.10s
  inter-frame: 81% of the pixels never written  {'key': 1, 'bands': 299}
  684 sub-frames for 300 frames: the extra ones show for no time and finish
  drawing the frame they belong to
```

The mechanism is two fields in `fcTL`: **dispose NONE** and **blend SOURCE**.
The rectangle replaces whatever is under it, nothing is cleared between
frames, and nothing is alpha-blended. There is no accumulated state to drift
and no alpha to get wrong — the canvas is simply the last thing written to
each pixel.

---

## What it is worth, measured

Every row below is a real encode of the same frames twice, and in every case
the decoded animation was compared pixel for pixel against the frames that
went in.

| content | whole frames | inter-frame | |
|---|---|---|---|
| nothing moving at all | 3,468,877 | 146,113 | **23.7×** |
| a ball on a static background | 3,438,196 | 192,400 | **17.9×** |
| a title card, one word changing | 15,061 | 2,327 | **6.5×** |
| full-frame noise | 4,154,341 | 4,154,341 | 1.00× |
| a camera pan | 3,469,070 | 3,469,070 | 1.00× |

The shape of that table is the whole story. **Where something is holding
still, the saving is an order of magnitude. Where nothing is, there is no
saving and no cost.** Those last two rows matter as much as the first three:
a crop restarts zlib with no history behind it, so a nearly-full rectangle
can compress *worse* than the whole frame it replaces. `full_above=0.9`
catches that — past 90% of the canvas the frame is written whole — and the
ratio falls smoothly to 1.00 rather than dropping below it:

| dirty share | 0.30 | 0.50 | 0.70 | 0.80 | 0.85 | 0.88 | 0.95 |
|---|---|---|---|---|---|---|---|
| ratio | 2.56× | 1.73× | 1.34× | 1.20× | 1.14× | 1.11× | 1.00× |

## Where a single rectangle is not enough

`fcTL` describes a rectangle, and a bounding box is pessimistic the moment
two things move apart. A caption at the top and a logo at the bottom give a
box the height of the frame even though almost nothing between them moved.
Measured on this project's own scenes:

| scene | pixels that truly differ | one box covers | four row bands cover |
|---|---|---|---|
| `title_card` | 14.1% | 85.8% | **41.9%** |
| `bounce` | 3.4% | 74.9% | **31.7%** |
| `parallax` | 27.1% | 87.5% | 86.1% |

`parallax` is a camera move: every row is dirty, and no amount of splitting
helps. The other two are the ordinary case, and splitting roughly halves
again what one rectangle achieves.

So `bands=N` draws one frame as up to *N* rectangles, written as consecutive
sub-frames whose delay is **zero** for all but the last, so the group lands
on screen together and the timing is exactly what was written. That is
ordinary APNG and decoders composite it correctly — tested here against
Pillow, pixel for pixel, with the durations checked to be unchanged.

The split is by **rows**, not by connected components, because a PNG
sub-image is a rectangle and rows are the axis a rectangle is cheap along.
Runs of dirty rows separated by fewer than two clean rows are merged —
splitting across a two-row gap costs more in chunk headers than the rows
save — and then the narrowest gaps are closed until the count fits.

### Why `bands` is off by default

A decoder that *counts* frames sees more of them than you wrote. `acTL` must
carry the number of sub-frames, so a file written with `bands=4` reports
however many rectangles it took rather than the number of frames in the
animation. Anything stepping frame by frame will land on half-drawn states.

That is a real cost and it is not hypothetical — skarla's own `ingest` read
frame counts straight out of `n_frames` and would have measured the pacing
of its own output wrongly. The fix there is `_held_indices`: an entry with a
duration of zero is a step in drawing a frame, not a frame. That is correct
for any APNG from any encoder, not a special case for ours, and it is why
`skarla ingest` now reads a sub-framed file as the 12-frame, 12 fps
animation it is.

Still, the rest of the world has not had that fix applied to it. One
rectangle per frame keeps the frame count exactly honest and is the default;
`--bands 4` is there when the shot is one where it pays.

---

## Using it

```python
from skarla.codec.apng import write_apng, encode_apng, plan, dirty_rect

write_apng(frames, "out/a.apng", fps=24)                  # inter-frame
write_apng(frames, "out/a.apng", fps=24, bands=4)         # sub-frames too
write_apng(frames, "out/a.apng", fps=24, inter=False)     # whole frames

data, stats = encode_apng(frames, fps=24)   # bytes, and what it did
plan(frames, bands=4)                       # the rectangles, without encoding
```

```
skarla render scene.py -o out/a.apng                 # inter-frame
skarla render scene.py -o out/a.apng --bands 4       # sub-frames
skarla render scene.py -o out/a.apng --whole-frames  # as it was before
```

`plan()` is free next to the encode, so a shot can be asked what it would
save before anything is paid for. `stats` reports `pixels_saved`,
`sub_frames`, and a count of each kind of frame — `key`, `rect`, `bands`,
`full`, `held` — which is usually enough to see why a file came out the size
it did.

## Known limits

- **A bounding box, or a few row bands, is all `fcTL` can describe.** Change
  scattered across every row is written whole, and that is the right answer
  rather than a missing feature.
- **Comparison is exact.** A pixel that moved by one level counts as dirty,
  so a per-frame grain pass defeats inter-frame coding almost completely.
  Nothing here quantises to make frames match, because that would change the
  picture, and the guarantee this file rests on is that the decoded
  animation is identical.
- **RGB only**, colour type 2, as this writer has always been. Alpha would
  need blend OVER to be thought about properly rather than assumed.
- **`bands > 1` inflates the frame count** a counting decoder reports. See
  above.
