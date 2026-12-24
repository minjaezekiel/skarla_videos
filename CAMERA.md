# The camera layer

`post.py` gives you the knobs an image has: bloom strength, vignette amount,
blur radius. `camera.py` gives you the thing that *produces* those knobs — a
lens, a sensor and a shutter.

```python
from skarla.camera import preset, Camera, Lens, Sensor

cam = preset("cinema", f_stop=1.4, iso=1600)
print(cam.format_describe())
frames = cam.take(scene, "draft")      # iterate here
frames = cam.take(scene, "final")      # conform once, at the end
```

```bash
python3 -m skarla.cli camera --preset anamorphic
python3 -m skarla.cli camera scenes/vista3d.py --preset cinema \
        --quality draft --bitrate 1200 -o out/shot.gif
python3 -m skarla.cli preflight scenes/vista3d.py --bitrate 800
```

## Why a camera instead of more sliders

Three reasons, in order of how much work they save.

**The knobs can no longer disagree.** Depth of field, background blur,
vignetting and grain are not independent in a real camera — they all follow
from the aperture, the focal length, the sensor size and the ISO. Dialled by
hand they drift apart, and the shot stops reading as one lens. Derived from
optics they cannot.

**You can say what you mean.** "32mm at f/1.8 on Super 35, 180° shutter, ISO
1600" is one sentence that a DP would understand and that fixes twelve
numbers. It is also the form that reference footage comes described in.

**The numbers are checkable.** Every derived quantity has a published value,
so the tests assert against DOF tables and angle-of-view charts rather than
against this code's own output. A formula that agrees with a DOF table is
right; one that only agrees with itself proves nothing.

## What is modelled, and with which formula

| quantity | formula | checked against |
|---|---|---|
| angle of view | `2·atan(sensor / 2f)` | published AoV charts, 14–200mm |
| circle of confusion | `diagonal / 1500` | the Zeiss convention: 0.029mm on full frame |
| hyperfocal distance | `f²/(N·c) + f` | DOF tables |
| DOF limits | `s(H−f) / (H ± (s−f))` | DOF tables, four rigs |
| blur disc at distance | `f²·|s−u| / (N·u·(s−f))` | equals the CoC exactly at the DOF limits |
| exposure value | `log2(N²/t)` | sunny 16 is EV 15 |
| shutter time | `angle / 360 / fps` | 180° at 24fps = 1/48s |
| natural vignetting | `cos⁴` of the field angle | ~1 stop in the corner of a 35mm |
| sensor noise | `√(shot + read²)`, shot from photon statistics | rises as √ISO |
| motion blur | the shutter integral over `f(t)` | conserves energy in linear light |
| rolling shutter | row *y* exposed at `t + (y/H)·readout` | skew = velocity × readout |

Three of these are worth dwelling on, because getting them wrong is the usual
way rendered footage fails to look like footage.

### Motion blur belongs in linear light

A sensor integrates **photons**. Averaging sRGB values instead of radiance
makes every blur too dark — a half-open shutter over a white object on black
gives 128 when the right answer is 188. Because a skarla frame is a pure
function of `t`, the shutter integral is exact and needs no velocity buffers:
sample `f(t)` across the shutter-open interval, average in linear, re-encode.

This is also what forced a real change to `anim.py`. `Scene.render_at` snapped
`t` to the nearest frame index, which would have collapsed every subsample
onto the same picture and produced no blur at all. `Scene.render_time` renders
at an exact instant. That is the whole payoff of `frame = f(t)`: `t` may take
any value.

### Shutter angle, not shutter speed

Angle is the quantity that stays constant across frame rates. 180° is 1/48s at
24fps and 1/96s at 48fps, which is why footage keeps its motion character when
the frame rate changes. Shutter *speed* does not survive a frame-rate change;
angle does.

### Exposure is a deviation, not a gain

This one was a bug before it was a feature. A renderer's linear buffer has no
physical light level, so there is nothing for an absolute EV to be absolute
against — treating EV as a gain blew a mid-grey frame to pure white.

What a camera produces is the **deviation from correct exposure**. Leave
`scene_ev100` unset and the buffer is taken to be correctly exposed, so only
`exposure_compensation` moves it. Set it to meter against a real scene
brightness — 15 is sunny-16 daylight, ~5 a lit interior, ~0 candlelight — and
over- or under-exposure then follows from the aperture, shutter and ISO:

```python
Camera(Lens(50, 16), Sensor("full-frame", 100), shutter_angle=360, fps=125,
       scene_ev100=15).exposure_stops          # 0.0  -- sunny 16, correct
Camera(Lens(50, 2.8), ..., scene_ev100=15).exposure_stops   # +5.06 -- blown
```

## Presets

| preset | rig |
|---|---|
| `cinema` | 35mm f/2 on Super 35, 180°, ISO 800 |
| `anamorphic` | 40mm f/2.8, slight barrel, heavy flare and CA, 172.8° |
| `documentary` | 24mm f/4 full frame, ISO 1600, 16ms rolling shutter, 30fps |
| `phone` | 5.6mm f/1.8 tiny sensor, 300° shutter, 22ms rolling shutter |
| `macro` | 100mm f/5.6 at 0.3m — a field of field under 20mm |
| `vintage` | 50mm f/1.4, flare, strong CA, filmic tone |
| `broadcast` | 18mm f/2.8 on 1-inch, 50fps |
| `imax` | 80mm f/4 on 70mm, minimal bloom and CA |

`preset(name, **overrides)` returns an independent copy, so adjusting one does
not mutate the registry. Overrides reach the lens, the sensor or the body
automatically, and an unknown setting raises rather than being silently
dropped.

`match_look(fov_deg=40, sensor="full-frame")` builds a camera from an angle of
view when that is what you know instead of a focal length.

## The offline / online ladder

Film post has always worked offline-then-online: cut against low-resolution
proxies, conform once at full quality at the end. It is the right shape for an
agent too, because the expensive settings are exactly the ones that do not
change a decision.

| rung | scale | ss | shutter samples | rolling bands | cost vs final |
|---|---|---|---|---|---|
| `thumb` | 0.25 | 1 | 1 | 0 | 0.00006 |
| `draft` | 0.50 | 1 | 2 | 0 | 0.0005 |
| `preview` | 0.75 | 2 | 4 | 4 | 0.035 |
| `final` | 1.00 | 2 | 16 | 16 | 1.0 |

Those multiply, so the ladder spans four orders of magnitude. `cost_estimate`
reports the bill before you pay it:

```
cinema, 1920x1080, 5s at 24fps
  thumb    120 renders      129,600 px each
  final 30,720 renders    8,294,400 px each
```

Iterate on `draft`; spend `final` once.

## Encode preflight

The expensive loop in video work is render → encode → look → discover the
gradient banded or the red titles smeared → fix → render again. Almost
everything that goes wrong there is predictable from the frames alone, so
`encode_qc.py` predicts it in milliseconds, with no encode and no vision call.

```python
from skarla.encode_qc import preflight, format_preflight
print(format_preflight(preflight(frames, fps=24, bitrate_kbps=1200)))
```

It measures three things.

**Chroma subsampling damage.** 4:2:0 throws away three quarters of the colour
resolution. Saturated edges carried mostly by chroma — red on black, blue on
grey — are what smears, and the tool round-trips the frame through the
subsampling to find them, reporting the worst tile on a 16×16 grid. Red text
on black moves 100/255; the same pattern in luma moves nothing.

**Gradient banding.** A ramp that climbs less than one code value per pixel
has nowhere to put the in-between, so it steps. The fix is not more bits, it
is dither — which is one reason a camera's ISO grain is useful rather than a
defect. The tool reports the fraction of the frame that is shallow *and*
undithered.

**Rate starvation**, via **ITU-T P.910** spatial and temporal information: SI
is the standard deviation of the Sobel-filtered luma, TI the standard
deviation of successive frame differences. Those are the published definitions
used for codec test-set design. The bits-per-pixel thresholds layered on top
are the familiar H.264 bands plus an SI/TI weighting, which is a heuristic and
is labelled as one in the code — it is there to catch "you are about to encode
a grainy handheld 4K shot at 2 Mbps".

Each finding comes with the concrete fix, not just a score:

```
  - 4:2:0 will visibly smear colour: 1% of pixels move by more than 100/255 ...
    Raise the luma contrast of those edges, desaturate them slightly, or encode 4:2:2.
  - 20% of the frame is a shallow, undithered gradient -- it will band.
    Add grain around 0.004-0.010 (camera ISO does this for free), or encode 10-bit.
```

## Agent tools

| tool | cost | returns |
|---|---|---|
| `camera_describe` | free | the full spec sheet for a rig |
| `camera_shoot` | render | shoots a scene through the rig, returns cost + preflight |
| `encode_preflight` | cheap | chroma, banding and rate findings with fixes |

## Tests

`tests/test_camera.py` — 114 assertions. `tests/test_encode_qc.py` — 65.
Published values are asserted as published values; the DOF row I first typed
from memory (3.654/7.964 for 35mm f/4 at 5m) was wrong and the test caught it
— the formula's 3.407/9.392 is confirmed independently by `sH/(H±s)`.
