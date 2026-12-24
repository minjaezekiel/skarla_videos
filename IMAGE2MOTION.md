# Still image → motion

One photograph already contains most of a shot. What it lacks is the camera
move and the ambient motion that make it read as footage. `image2motion.py`
recovers enough structure from the still to supply both, for about three
seconds of setup and a sixth of a second per frame.

```bash
python3 -m skarla.cli i2m photo.jpg -o clip.gif \
    --move drift --water 0.30 0.56 --duration 4 --fps 20 --scale 0.5 \
    --depth-map out/depth.png --layer-sheet out/layers.png
```

```python
from skarla import image2motion as i2m

m = i2m.ingest("photo.jpg")
print(m.stats())                      # free: matte source, depths, coverage
m.depth_preview().save("depth.png")   # red near, blue far
m.layer_sheet().save("layers.png")    # check nothing important got split
scene = m.scene(duration=4, fps=24, move="drift", water=(0.30, 0.56))
```

`scene()` returns an ordinary `Scene`, so `probe`, `sheet`, `track`, the live
preview and every exporter work on it unchanged.

## What it does, and why each part is there

### 1. Subject matte, from the operating system

The near layer is the part that matters: if a person is cut in half by a depth
band, the first frame of the move shears them apart. macOS ships a trained
segmenter for exactly this (`VNGenerateForegroundInstanceMaskRequest`, the
engine behind "lift subject from background"), so `_matte.swift` asks for it.
It is local, free, needs no model download, and returns a soft-edged mask per
instance plus face landmarks.

The Swift source is compiled once to `~/.cache/skarla/matte` — interpreting it
with `swift` costs ~25 s a call, running the compiled binary costs ~1 s.

Without macOS, matting is skipped and depth falls back to the heuristic cues
alone. It still works; the seams are just more visible, so keep `--amount`
small.

### 2. Depth, from focus and layout — weighted by confidence

The first version of this used raw local sharpness and was **wrong**: a
patterned shirt reads as high-frequency and a cheek reads as flat, so the man
in the test photo was pushed to the *far* layer and his shirt pattern to the
near one.

Sharpness is not focus. What carries focus information is high-frequency energy
*relative to local contrast*, and only where there is contrast at all:

```
sharp  = box(|L - box(L)|) / (local_contrast + eps)
conf   = (local_contrast / p90(local_contrast)) ** 1.5
depth  = (focus_weight*conf*(1-sharp) + layout_weight*layout) / (focus_weight*conf + layout_weight)
```

Flat regions get `conf ≈ 0` and are decided by the layout prior instead, then
filled in from their neighbours. The layout prior is the other cheap truth: in
a scene with ground and sky, height in frame tracks distance, hinged at a
horizon found from where row-to-row detail peaks.

The result is smoothed with a **guided filter** (He et al.), not a blur. A blur
drags the subject's depth out over the background and every frame tears along
the silhouette; the guided filter pins depth transitions to edges that are
actually in the picture.

Finally, any subject matte is stamped in at the front, ordered by how low in
frame each instance sits.

This is an *estimate*. When it is wrong, override it — `ingest(path,
depth=my_array)` or `masks=[...]` — rather than fighting the heuristic.

### 3. Layers, by quantile

Equal-width depth bands on a real photograph gave layers holding 38 % and 1 %
of the frame: the thin ones cost a composite and draw nothing. Band edges are
quantiles of the background depth instead, so every layer carries comparable
area. Where the histogram has a flat atom (a wall, an overcast sky) several
quantiles collide; those bands are **collapsed**, not nudged apart into empty
ones, so you may get fewer layers than you asked for. That is the correct
answer.

Subject mattes become layers in their own right and are never sliced by a band
edge.

### 4. Holes, filled by pyramid

Sliding a near layer aside exposes whatever was behind it. Dilating known
colour outward one ring at a time costs an iteration per pixel of travel — that
was 42 s of the original 42 s ingest. A pull–push pyramid fills the whole frame
in two passes over a geometric series: **3 s**, and a better fill.

The pyramid runs all the way to 1×1 and pads odd dimensions rather than
dropping them. Stopping at 3×2 left coarse cells with no known pixel, which
normalised to black and propagated black down the whole pyramid — that bug is
what turned the backstop into a dark gradient.

Behind every layer sits a **backstop**: the untouched photograph at full
opacity. Whatever the move exposes, it exposes real picture content.

### 5. The move

Each layer is translated and zoomed about the centre by `(1 - depth) ** 1.3`,
so near layers travel furthest — that ratio is the parallax. A `safe` zoom of
1.04 keeps the frame edges covered.

| move | what it does |
|---|---|
| `orbit` | elliptical sweep, returns exactly to its start — loops cleanly |
| `push` | straight dolly in |
| `pan` | left to right |
| `drift` | slow lissajous wander; the most natural for a held shot |
| `still` | no camera move (use with `water`/`light` only) |

`water=(top, bottom)` adds a horizontal shimmer across those rows, amplitude
graded so nearer water ripples more. `light=` breathes exposure.

## Cost

Measured on the 1024×1536 test photo, Intel i7-9750H:

| stage | cost |
|---|---|
| ingest: matte + depth + 6 layers | 3.0 s (one-off, cached per image in the tool layer) |
| frame at 471×706 | 0.164 s |
| 80-frame 4 s clip | 13 s |

Layers are resampled to the output size once and cached; compositing six
full-resolution layers and then throwing most of it away in a downsample was
3.4× the cost of doing it at the target size.

## Agent tools

| tool | cost | returns |
|---|---|---|
| `image_analyze` | cheap | matte source, face count, layer depths, coverage, advice |
| `image_depth_map` | one vision call | depth preview, red near / blue far |
| `image_layer_sheet` | one vision call | all layers as one contact sheet |
| `image_animate` | render | writes GIF/APNG/MP4, returns the measured probe |

The measure-before-you-look rule holds: `image_analyze` tells you whether the
matte was found and whether the bands are balanced without spending a vision
call. Only look at the depth map when the numbers say something is off.

## Likeness

This animates the **scene** and the **camera**. A subject keeps doing exactly
what the photograph shows them doing, the way a camera move over a still does.

It does not fabricate what a person in the frame does — a still of someone
holding a glass does not become footage of them drinking it, smiling at a
product or endorsing anything. That is a different capability and it is
deliberately absent. Your own likeness, with your consent, is a different
matter and is what the avatar pipeline is for; see `VOICE.md`.
