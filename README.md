# skarla

Generate and edit video, animation and sound as **code** — then verify it by
**measurement** instead of by looking.

An AI-native alternative to diffusion for a large class of work: deterministic,
exact, editable, and cheap. Drivable by Claude over MCP or by a local model
through Ollama.

<p align="center">
  <video src="media/hero.mp4" width="720" controls muted loop playsinline
    poster="media/scenes.png"></video>
</p>
<p align="center">
  <img src="media/hero.gif" width="560" alt="A short film: a vector logo
  assembling from traced curves, a 3D vista, and a procedural landscape,
  cut together with transitions."><br>
  <sub>▶ <b><a href="media/hero.mp4">hero.mp4</a> has the sound</b> — music
  and narration, both synthesised. 8.6s, 1.0 MiB.<br>
  <b>Every frame above is a function of time.</b> Rendered on a 2019 Intel
  i7 laptop with <b>no GPU</b>, no model, no weights and no training data,
  then measured, encoded and CRC-verified by code in this repository.</sub>
</p>

```bash
python3 -m pip install skarla            # numpy + pillow, the entire set
python3 -m skarla info
python3 -m skarla preview scenes/parallax.py
python3 tests/run_all.py                 # 2262 assertions, 26 suites
python3 tests/thesis.py                  # the founding claim, tested: 16/16
```

---

## What it makes

<p align="center">
  <img src="media/scenes.png" width="880" alt="Left: a title card with
  staggered typography and a colour-cycling ring. Right: a procedural
  sunset landscape with layered ridges and a bokeh sun.">
</p>

Typography that lands on the exact frame is the thing code is exact at and
diffusion is bad at. The landscape beside it has no assets — the ridges are
fractal noise, the haze is a scattering model, the sun is a bokeh kernel.

### Pixels in, curves out

<p align="center">
  <img src="media/trace.png" width="880" alt="A logo as a PNG beside the
  same logo traced to vector curves. 13,206 bytes becomes 4,025 bytes.">
</p>

<p align="center">
  <img src="media/trace-zoom.png" width="680" alt="The same letters at 8x:
  blocky source pixels on the left, smooth re-rendered curves on the
  right."><br>
  <sub>The right-hand side is not an upscaled image. It is 92 bezier
  curves re-rendered at 8×.</sub>
</p>

And it tells you how well it did, so an agent never has to look:

```python
>>> from skarla import trace
>>> d = trace.trace("logo.png", colors=6, background="auto")
>>> trace.quality("logo.png", d)
{'psnr': 32.9, 'mean_abs': 0.0041, 'p95_abs': 0.016,
 'shapes': 5, 'segments': 92, 'bytes_svg': 4025}
```

### Sound, from the same arithmetic

<p align="center">
  <img src="media/sound.png" width="860" alt="Waveform and spectrogram of a
  synthesised music bed, and of speech produced by formant synthesis.">
</p>

Oscillators, envelopes, a reverb and a limiter — then RIFF/WAVE written
byte by byte. No samples, no library, no recording.
▶ [`media/music.wav`](media/music.wav) ·
▶ [`media/formant.wav`](media/formant.wav)

The voice is the part worth checking rather than believing. A vowel is
three resonances over a glottal source, so the test is whether the vowels
come out where the phonetics textbook says they should. Measured out of
the synthesiser by linear prediction:

```
$ python3 examples/formants.py

vowel   reference F1/F2/F3       measured F1/F2/F3        error
  a      730 1090 2440            709 1099 2434          21   9   6 Hz
  e      530 1840 2480            518 1820 2501          12  20  21 Hz
  i      270 2290 3010            275 2280 3013           5  10   3 Hz
  o      570  840 2410            557  853 2415          13  13   5 Hz
  u      300  870 2240            305  880 2251           5  10  11 Hz

mean 11 Hz, worst 21 Hz, across 15 formants of 5 vowels
```

For narration there is a second path that drives the system voice and
extracts **exact word timings and visemes** from it — the timings are the
valuable part, because that is what lip sync and subtitles need and what
a plain TTS call will not give you. See [VOICE.md](VOICE.md).

### And 3D, which is the honest weak spot

<p align="center">
  <img src="media/vista.png" width="640" alt="A 3D terrain with per-pixel
  shading, a shadow map and atmospheric scattering.">
</p>

Real shading, real shadows, no GPU — and **seven seconds a frame**. This is
the slow tier and the one furthest from photoreal.
[DIFFUSION.md](DIFFUSION.md) is blunt about why.

---

## The idea

Video is an encoding of images in motion with sound, and a model can author it
directly. Two things make that work:

**1. Author where meaning lives.** Not in H.264 bytes — those are CABAC-coded
DCT residuals and motion vectors, where no byte corresponds to "the circle".
One layer up: code that produces pixels. Entropy coding is solved; delegate it.

**2. Verify by measurement, not by looking.** Vision calls are the expensive
operation. Numbers are free. Measure first; look only to judge craft. This is
the design position the whole toolkit is built on, and it is argued in full,
with its limits and what would falsify it, in [MEASURE.md](MEASURE.md).

**3. Where photorealism is being worked on.** Rendering gets you exact
geometry and the wrong surfaces. The current line of work is
retrieval-guided synthesis — a sampler whose score comes from
nearest-neighbour lookup over a patch index of real photographs, which is
*exactly* the score of the kernel-smoothed data distribution and needs no
trained weights. The design is in [SYNTHESIS.md](SYNTHESIS.md); what is
settled, what is not, and what to go and read is in
[PROBLEM.md](PROBLEM.md), kept honest and updated as results come in — it
records the measurement errors that produced two retracted findings as
carefully as it records the findings that survived. One result from it is
worth stating here, because it inverted the plan: a rendered frame carries
*more* high-frequency energy than a photograph, not less, so the pipeline
now fits and applies the reference material's own lens roll-off before
retrieval instead of sharpening afterwards. That is
[SPECTRUM.md](SPECTRUM.md).


| | diffusion | skarla |
|---|---|---|
| cost per second | GPU-minutes | CPU-milliseconds |
| same input → same output | no | bit-exact |
| "move it 8px left" | re-roll and hope | change an 8 |
| text renders correctly | often not | always |
| verify correctness | look at it | measure it |

That said, the from-scratch encoding is real: skarla writes **GIF89a with its
own LZW**, **PNG/APNG with its own chunk writer and adaptive scanline filters**,
and **RIFF/WAVE by hand** — verified against reference decoders. H.264 goes to
ffmpeg, which is the correct engineering call.

---

## Three renderers, one API

```
            author in code  ·  verify by measurement
   ┌────────────────────────┼────────────────────────┐
canvas2d                 soft3d                  blender
own, instant          own, no deps            Cycles · EEVEE
motion graphics       stylised / anime            photoreal
    done                   done                  planned
```

The verification layer is backend-agnostic. See [VISION.md](VISION.md) for the
full roadmap and [BENCHMARK.md](BENCHMARK.md) for what was measured against
studio CGI, including the seven bugs the benchmark exposed.

---

## Writing a scene

A scene is a pure function of time — no cross-frame state, which is what makes
scrubbing, contact sheets and partial re-renders cheap.

```python
from skarla import Scene, keys, osc

scene = Scene(640, 360, fps=24, duration=3.0, bg="#0b0e14")

@scene.draw
def draw(c, t, f):
    c.gradient("#18243a", "#0a0d14", angle=90)
    c.circle(keys(t, [(0, 90), (1.2, 550)], ease="in_out_cubic"), 230, 26, fill="#ff6b4a")
    c.text(320, 310, f"t = {t:.3f}s", size=20, family="mono", anchor="mm")
```

In 3D, with shading, shadows, sky and a cinematic post chain:

```python
from skarla import three as T, post, noise
import numpy as np

st = T.Stage(camera=T.Camera(position=(6, 2.6, 7), target=(0, 1, 0), fov=42))
st.set_sky(top="#17418a", horizon="#e6d5bd", sun=(-0.5, -0.22, -0.55))
st.light(direction=(-0.5, -0.22, -0.55), color="#ffd9a8", intensity=2.3, shadows=True)

def rock(p, n):                                  # procedural texture
    v = 0.62 + 0.45 * noise.fbm(p[:, 0], p[:, 1], p[:, 2], octaves=5)
    return np.stack([v * 1.06, v * 0.99, v * 0.9], 1)

st.add(T.terrain(70, 70, 110, 110, height_fn=lambda x, z: noise.fbm(x*.09, z*.09)*2.2),
       T.Material(color="#b9a98f", texture=rock))
st.add(T.uv_sphere(1.1), T.Material(color="#c8503a", specular=0.4, rim=0.2),
       matrix=T.translation(-2, 1, 0.3))

rgb, depth = T.render(st, 620, 370, ss=2)
img = post.finish(rgb, depth, focus=9.5, f_stop=4.5, exposure_stops=-0.55)
```

---

## Verifying without looking

```python
from skarla.inspect import probe, format_probe
from skarla.vision import track, path_summary, expect_at, expect_motion

print(format_probe(probe(scene)))        # free; catches the common failures
expect_motion(scene, min_delta=0.1)      # raises if nothing moves
expect_at(scene, t=1.2, target="#ff6b4a", cx=550, cy=230, tol_px=10)
print(path_summary(track(scene, "#ff6b4a")))   # path length, speed, ranges
```

On a broken scene, `probe` says so in plain text for the price of a few numpy
means:

```
verdict: PROBLEMS FOUND
  ! EVERY sampled frame is empty - nothing is drawn, or everything matches the background
  ! no motion detected across 24 frames (max inter-frame delta 0.0000)
  ! every sampled frame is essentially black (mean luma < 3)
```

---

## Working from existing footage

Decode any video, measure what makes it look the way it does, and turn that into
authoring parameters:

```bash
python3 -m skarla ingest ref.mp4 -o out/profile.json --scaffold scenes/matched.py
python3 -m skarla compare scenes/matched.py --profile out/profile.json
```

```
container   768x576  30.0fps  206.33s
analyzed    28 frames, 18 shots detected
pacing      mean shot 4.09s, cuts/min 5.23
lens        dof 0.9221  vignette 0.219  grain 0.01066
palette     #634e42 24%  #faefd6 21%  #b99683 20%  #f2cca9 18%
```

`compare` scores a scene against that profile per metric and says what to
change; `ingest.autotune` fits the post chain automatically by re-running only
the grade over a cached render. When a mismatch cannot be fixed in post, it says
so and points at the scene instead.

---

## Sound, voice and lip sync

```python
from skarla import voice as V, audio as A

n = V.narrate("Measure the sound. Do not merely listen to it.", voice="Samantha")
n.words        # [{'word': 'Measure', 'start': 0.0, 'end': 0.52}, ...]  exact
n.captions()   # caption cards with real timings
n.mouth_open_at(1.4)   # 0..1 jaw opening, for lip sync

mix = A.mix(n.clip.stereo(), (0.0, A.drone("C2", n.duration).db(-22))).limit()
mix.save("out/narration.wav")
```

Words are synthesised individually, so every timing is exact by construction
rather than estimated — which is what lets picture be cut to voice. 177 system
voices, plus a from-scratch glottal-source/formant synthesiser with no
dependencies.

Audio is measured, not auditioned: `probe_audio` reports LUFS, true peak, crest
factor, clipping and DC offset with concrete corrections, and `audio_sheet`
renders a waveform + spectrogram contact sheet.

---

## Shooting it like a camera

`camera.py` replaces a pile of post sliders with a lens, a sensor and a
shutter. Angle of view, depth of field, hyperfocal distance, exposure value,
cos⁴ vignetting and photon-statistics noise all follow from the optics, and
every one of them is checked against published photographic tables rather
than against this code's own output.

```bash
python3 -m skarla.cli camera --preset anamorphic
python3 -m skarla.cli camera scenes/bounce.py --preset cinema --quality draft -o out/shot.gif
python3 -m skarla.cli preflight scenes/bounce.py --bitrate 800
```

Motion blur is the real shutter integral over `f(t)`, accumulated in linear
light because a sensor integrates photons — averaging sRGB makes blur too
dark. Rolling shutter exposes row *y* at `t + (y/H)·readout`, which is what
skews a fast pan.

The quality ladder is the offline/online workflow: iterate on `draft`,
conform once on `final`, four orders of magnitude apart. `encode_qc.py`
predicts what the codec will destroy — chroma smear, gradient banding, rate
starvation by ITU-T P.910 SI/TI — before you spend minutes encoding.

See [CAMERA.md](CAMERA.md).

## Stills and avatars

`image2motion.py` turns one photograph into a moving shot: the OS segmenter
lifts the subject, depth comes from focus and layout, layers get a pyramid
hole fill, and near layers travel further than far ones. It animates the
scene and the camera; it never changes what a person in frame is doing.
See [IMAGE2MOTION.md](IMAGE2MOTION.md).

`avatar.py` puts new words in your own recorded take. It is concatenative —
every output frame is one you actually shot, re-selected and re-timed by a
Viterbi pass, with blinks drawn from your own blinks. Your likeness, your
consent, and no path for anyone else's. See [AVATAR.md](AVATAR.md).

`puppet.py` rigs a figure in a still as a 2D skeleton — body pose from
Vision, linear blend skinning, a z-buffered mesh warp — and drives it with
idle, wave, gesture or walk. It moves pixels that exist and says so when the
ones you need are missing: asked to walk a seated photograph it refuses and
shows the joint confidences, because unfolding folded legs needs pixels the
file never had. See [PUPPET.md](PUPPET.md).

`rig_qc.py` answers the question that comes before all of that: will this
photograph rig at all? Ten measured checks — detection, cropping,
foreshortening, limb separation, resolution, framing, pose, matte, sharpness,
background — each with the specific fix, and a verdict capped on the
structural facts rather than averaged, so a sharp, well-framed photo of an
unriggable pose cannot pass on the strength of what it got right. Point it at
a handful of test frames and it ranks them, so the session commits to the
framing that actually works.

```bash
python3 -m skarla.cli rigcheck shoot/*.jpg
```

See [RIGCHECK.md](RIGCHECK.md).

`texture.py` grows one sample of a material into any amount of it — exemplar
synthesis by image quilting, with the join cut along the minimum-error seam
rather than blended, so there is no visible grid. A megapixel takes 5s on a
CPU, output is byte-identical for a given seed, and repetition is measured by
autocorrelation so a collapse into tiling is a number rather than an opinion.
This is the part of a diffusion model that is cheaply engineerable.

```bash
python3 -m skarla.cli texture stone.jpg -o out/stone.png --width 2048 --height 1024
```

See [TEXTURE.md](TEXTURE.md), and [DIFFUSION.md](DIFFUSION.md) for the honest
audit of what a diffusion model offers, what of it is already here or strictly
better here, and the one thing — a learned prior over natural images — that
cannot be derived at any price.

`flow.py` measures where every pixel went between two frames — pyramidal
Lucas–Kanade, exact to three decimals on known translations — and spends it
three ways: interpolating new frames (0.002 MAE against the true in-between
frame, where a cross-fade manages 0.023), retiming and slow motion, and a
**flicker figure** that reports what share of frame-to-frame change motion
actually explains. A deterministic render scores 0.94; add per-frame noise and
it falls to 0.22.

```bash
python3 -m skarla.cli retime shot.gif -o out/48fps.apng --factor 4 --fps 48
python3 -m skarla.cli retime clip.mp4 --stability
```

Retiming is not a universal win and [FLOW.md](FLOW.md) says where the line is:
an inserted frame costs 0.08–0.25s, so it pays on the 3D-with-post tier and
loses badly on cheap 2D scenes.

## Tweaking until the picture appears

`solve.py` is the loop the whole project was started for: render a guess,
measure how wrong it is, adjust, repeat — no diffusion model, no weights, no
GPU. Given a reference image it recovers five hidden scene parameters to
**0.00px on the centre and 0.001 on the hue** in 400 renders, where the same
budget spent at random gets 36px.

```bash
python3 -m skarla fit scene.py reference.png \
    --param cx=0:128 --param cy=0:96 --param r=4:45 --budget 400
```

Two findings made it work, and both are counterintuitive enough to be worth
stating. **Blur is load-bearing**: fitting at full detail is twenty times
worse, because you are only credited for drawing an object once its position
*and* size *and* colour are all close at once, so every method otherwise
converges on shrinking the object out of existence. And **objects must be
fitted one at a time**: sixteen parameters at once recovers positions to
23.55px, while the same four objects fitted in sequence come back to **0.25px
on fewer renders**, making the cost of a scene linear in its object count
rather than geometric. [SOLVE.md](SOLVE.md) has the full account, including the
two bugs that made early results look better than they were.

## Making impossible shots impossible

`constrain.py` is the thing with no diffusion equivalent. A diffusion model has
no variable holding how many fingers a hand has, so every mitigation is a
filter applied after the fact. Here a ball is at a position and a tree occupies
a region, and whether one is inside the other has an exact answer available
*before a pixel is computed*.

The guarantee is won on **tunnelling**. A ball travelling 40px per frame past a
12px trunk has zero overlap at every single frame — a per-frame check reports
nothing wrong — and has still gone straight through it. Conservative
advancement cannot miss it, and does not degrade with speed: a 2px disc
crossing a **1px** wall at 1,000,000px per frame is still stopped at x=498.00,
the exact answer.

```bash
python3 -m skarla physics world.json                   # exit 1 if impossible
python3 -m skarla physics world.json --per-frame-only  # what a naive check misses
```

See [CONSTRAIN.md](CONSTRAIN.md), and [THESIS.md](THESIS.md) for the founding
claim restated as six falsifiable tests and measured.

## Subjects, not just surfaces

Noise gives you clouds, terrain, marble and water — a texture vocabulary. It
cannot give you an astronaut, because noise has no notion of a part or a
silhouette. `sdf.py` does: primitives, exact booleans, joints blended with a
smooth minimum, one arm mirrored into two. A figure is about a dozen
equations, with no mesh and no training data, and the **same distance that
renders it does its collision** — sphere tracing and the swept check in
`constrain.py` are the same algorithm.

```bash
python3 -m skarla critic scene.py --expect moon=#e8e4d8
```

See [SDF.md](SDF.md), including the operators that break the distance
guarantee and what happens when they do.

## Seeing your own mistakes

`critic.py` measures what is wrong with a shot instead of looking at it:
wrong colours, objects lit from disagreeing directions, torn surfaces,
flicker, a planted foot that slides, a walk that is really a hop, pops,
tunnelling, hiss, monotone narration, music fighting the picture, lip sync
late or absent. Each finding names the frame, what was measured and what to
do about it. A clean render produces **no findings at all** — a fault-finder
that cries wolf gets ignored, so every check is tested on clean material too.

`realism.py` measures the gap between a render and a photograph — clipped
pixels, highlight rolloff, luma and chroma noise, acutance, vignette,
fringing — and fits the post chain to close it. And `library.py` learns what
"real" means from references you point at on your own disk, as a
**distribution** rather than a constant:

```
noise_chroma_ratio   mine 0.0000   references 1.5429 +/- 0.0164   -94.0 sd
```

The mean settles after about eight references, not a million, because what is
being learned is a few dozen numbers rather than how to draw. See
[CRITIC.md](CRITIC.md), [REALISM.md](REALISM.md) and [LIBRARY.md](LIBRARY.md).

## Composing, instead of authoring every polygon

`assets/` is what lets a model write a scene rather than a mesh. A complete
machine-readable manifest of parametric trees, ground, buildings, walls,
props, figures and camera moves — each with declared ranges, each standing on
y=0, each byte-identical for a given seed.

Because the ranges are declared, asset parameters feed `solve.fit` directly,
so they are **recovered from a reference** rather than guessed. Fitting a
pine to a render of a known tree recovers its height to 0.3% and its lean to
0.2% of range — and leaves `trunk` 50% wrong, because on a pine the trunk is
hidden behind the foliage and is genuinely unobservable. It recovers what is
in the picture and nothing else.

The procedural `figure` is honestly a stylised one: parametric pose, fingers,
toes, a face, 2.5k triangles in `block` detail for crowds. It does not look
like a real person and it will not — eyelids, lips, hair strands and
subsurface skin are modelled or measured, not derived. So `meshio.py` imports
**OBJ, glTF and GLB**: load a scan, a sculpt or an asset pack and the toolkit
does what it is actually good at — pose, light, shadow, collide, grade,
measure. For likeness from your own camera there is the avatar pipeline,
which was always the right answer to that question.

`sdf.mesh()` is the bridge that made this possible: surface-nets
polygonisation from a distance field to triangles, verified against
closed-form volumes (unit sphere to 0.0% at resolution 128). See
[ASSETS.md](ASSETS.md).

## Faster, without becoming a different renderer

Frames are pure functions of time, so they parallelise perfectly, and the
only thing between this toolkit and real-time was the constant factor on
the rasteriser. `rust/` is a small, dependency-free crate that answers one
question — which triangle is visible at each pixel, and with what weights.

```bash
skarla core --build      # needs cargo
skarla core              # what got loaded, and why
```

It does **not** shade, on purpose. Every material is a Python closure, and
a renderer that could only use materials written in Rust would have traded
the thing that makes the library worth using for a constant factor.

It is also optional and it is not the reference. `three.py` still contains
a complete NumPy rasteriser, that one defines what a correct frame is, and
the Rust core is tested against it. Missing, mis-built or switched off with
`SKARLA_NO_RUST=1`, every picture is identical and only the clock changes.

| scene | triangles | python | rust | |
|---|---|---|---|---|
| ground, four trees, a building, shadows | 1 750 | 1.306 s | 0.645 s | 2.02× |
| 40 trees and 6 buildings | 15 610 | 1.802 s | 0.745 s | **2.42×** |
| one procedural material, shading-bound | 13 826 | 2.230 s | 1.952 s | 1.14× |

The visibility pass itself went from **0.710 s to 0.060 s** on the dense
frame. End-to-end that is 1.1× to 2.4×, and the gap is the honest part: you
can only speed up what you replace, and once the rasteriser stops being the
bottleneck the bottleneck is shading, which is NumPy by design.

The backends agree to float32 epsilon. Two differences are bounded rather
than absent — a depth tie may fall either way (one pixel in 160,491), and a
*cellular* material can land in a different cell when the sample position
differs in its last bits (3 pixels in 230,400, mean difference 1.1e-07).
See [RUST.md](RUST.md), including the NaN that `f32::min` hid and the clamp
that turned it into a plausible depth.

## What a thing is made of

`materials.py` is the layer that replaces a diffusion model's *material*
knowledge, as distinct from its compositional knowledge. A model that can
place a chair still has to say what the chair is made of, and "oak" is not
a colour.

```python
mat = materials.make("wood", species="oak", scale=0.4)
materials.apply(barrel, "rust", coverage=0.7)
```

Fourteen of them — wood, marble, granite, concrete, brick, tile, metal,
rust, fabric, leather, foliage, sand, water, plastic — each a function of
world position and surface normal, so there is nothing to unwrap, no seam,
no pole and no texture resolution.

The point is that a material answers with **roughness and metalness, not
just colour**. Before this, gloss was one number per material, which is the
single reason CG surfaces look painted: in an oak plank the hard latewood
band takes a better polish than the soft early wood beside it, and the
grout between tiles is not glazed at all. The renderer now reads all of it
per pixel. On a chrome sphere, highlight peak against roughness:

| roughness | 0.03 | 0.30 | 0.90 |
|---|---|---|---|
| peak brightness | 214.4 | 36.6 | 1.8 |
| share of frame lit | 0.13% | 0.58% | 3.30% |

Metalness had to be per-pixel too, and `rust` is why: where the oxide is,
the metal has **stopped being metal**, so the specular stops being tinted
and the diffuse comes back. One roughness map cannot say that.

Like the assets, the library is enumerable — every parameter has a default,
a range in real units and a line of documentation — so a material can be
*fitted to a reference photograph* by the same solver. See
[MATERIALS.md](MATERIALS.md).

## Reflections, beams and ten thousand blades of grass

Three things a renderer needs before a wet night scene is even arguable, and
the engine now has all three.

**Planar reflections.** The camera is mirrored through the reflector plane and
the scene rendered again, so a wet pitch reflects the goalposts rather than
only the sky. Weighted by Schlick Fresnel, which is what makes it read as
water: measured across a floor, added radiance rises 0.0276 → 0.1158 from
steep to grazing. Geometry behind the mirror is clipped away exactly — adding
an emissive box below the plane changes the image by 0.00000.

**Volumetric light.** Ray-marched single scattering against the shadow map
that was already there, so air *behind* a body in a floodlight goes dark.
Henyey–Greenstein is what turns a glow into a beam; as `g` runs 0 → 0.85 the
beam peak goes 2.47 → 35.27 and its contrast 2.01 → 15.61.

**Procedural instancing.** One mesh, N matrices, a single batched transform:
4000 grass blades in 0.34 s, 2.6× the looped route and bit-identical to it.
`scatter` uses a jittered grid because uniform random clumps, and
`scatter_on` samples a mesh weighted by triangle area so grass follows
terrain.

```python
stage.set_reflector(normal=(0, 1, 0), offset=0.0, f0=0.03)
stage.set_volume(density=0.05, g=0.8, steps=32)
stage.add_instances(blade, three.scatter_on(pitch, 20000, slope_max=30))
```

Each is opt-in and costs nothing when unset. See [RENDER.md](RENDER.md),
including the two places the design spec turned out to be wrong when measured.

## Looking a thing up before building it

A patch index knows texture and nothing else. It has no notion that a leg
attaches at a hip, so a figure built from one has guessed proportions — the
most common reason a generated body reads as wrong.

`concept.py` closes that. Give it a word and it searches licensed image
sources, downloads references, and measures them:

```python
from skarla import concept
print(concept.brief("boy running"))
```

Palette, spectral roll-off, where the subject sits in frame, and — for
anything with a body — bone lengths recovered by pose detection and
normalised by stature. Nothing in this repository contains a table of human
proportions; these came off photographs the tool found itself, and they land
within ~10% of published anthropometry:

| bone | measured | textbook |
|---|---|---|
| thigh | 0.578 | ~0.52 |
| shin | 0.603 | ~0.52 |
| upperarm | 0.389 | ~0.37 |
| forearm | 0.359 | ~0.33 |

Getting there needed one non-obvious correction. Measured limbs are
*projected*, and projection can only shorten a bone, never lengthen one — so
the short samples are the corrupted ones. Pooling left with right and taking
an upper quantile turned a right forearm of 0.184 against a left of 0.365 into
one honest 0.359.

Every reference keeps its licence, creator and landing page, and `credits()`
prints the attribution block. See [CONCEPT.md](CONCEPT.md).

## Putting two images together without saying so

A composite gives itself away at the edge. `key.py` pulls the matte, recovers
the edge, and blends in light rather than in numbers — three decisions that
each have a right answer you can measure, not a slider to nudge.

```python
backing = key.suggest(plate)["colour"]      # ask the plate
alpha   = key.chroma(plate, colour=backing)
fg      = key.unmix(plate, alpha, backing)  # recover, don't subtract
out     = key.over(fg, alpha, sky)          # blend in linear light
key.quality(fg, alpha, backing)["verdict"]  # -> "clean"
```

A half-covered pixel is a *mixture* of subject and backing, so the subject's
true colour is recoverable arithmetic: `(observed - backing*(1-a)) / a`. On
the soft edge that beats a despill three to one (error **0.018 against
0.062**), because despill removes light that belonged to the backing instead
of returning the light that belonged to the subject. It also means despill
*after* an unmix makes the edge worse, not better (0.056 → 0.085) — despill
is for bounce in the core, where there is no coverage to divide by.

And a pixel half covered by white over black is **0.7354**, not 0.5000.
Blending encoded sRGB averages the wrong quantity, and the gap is the grey
fringe around every badly composited edge. It is arithmetic, not taste.

`quality()` scores the result in numbers and names the worst one, so a key
can be checked by something that cannot look at it. See [KEY.md](KEY.md).

## A comp you can check before you render it

`fx.py` is the node graph above all of it: key a plate, blur it, glow it,
warp it, pin it to something that is moving, lay it over a background.
Twenty-six operators, and a graph that is **still a pure function of time**.

```python
g = fx.Graph(960, 540, fps=24, duration=4.0)
cut  = g.add("key",  input=g.add("source", src="shots/actor.png"))
soft = g.add("blur", input=cut, radius=fx.ramp(0, 6, 1.0, 3.0))
g.output(g.add("over", layers=[g.add("gradient", end="#2b4a78"), soft]))

g.check()     # free: cycles, dangling inputs, misspelt parameters
g.profile(1)  # one frame: what each node cost, and what it changed
g.write("out/comp.gif")
```

Between nodes an image is linear-light RGBA with colour already multiplied by
alpha, and both halves earn their keep. Blur a straight-alpha subject and the
filter drags whatever sits in the transparent region into the visible edge —
measured at **+0.2763** of green cast on a plate a keyer had just finished
with. Premultiplied, the same blur casts **0.000000**, because the multiply
already destroyed the colour there. It also makes `over` a line with no
division in it.

Being a function of time is not decoration either. `retime` runs the branch
above it at another rate by *asking for other instants* rather than
interpolating frames, and `echo` reaches into the past the same way: a trail
at t=1.0 asks for 0.7, 0.8, 0.9, 1.0 and nothing else.

The part that pays for itself is `check()`. A misspelt parameter is an error
with a suggestion, not a shrug; a graph with errors refuses to render at all.
Then `profile()` renders one frame and reports per node how long it took **and
how much of the picture it changed**, so a glow thresholded above every
highlight in the shot reports `changed = 0.0` instead of needing a screenshot.
Nodes with nothing time-varying above them are computed once for the whole
render — 7 of 11 on a realistic comp, **199 node evaluations instead of 528**.

It serialises to JSON, animation included, so an agent can write a comp as
data, have it checked for microseconds, and only then pay to render it. See
[FX.md](FX.md).

## Pay for one still, animate it for free

[DIFFUSION.md](DIFFUSION.md) is blunt about the one thing here that cannot be
engineered: a learned prior over natural images. The answer is not to
reimplement it but to buy a single still and animate it deterministically.
`bridge.py` is the door those pixels come through, and it is the only door.

```
$ skarla bridge gen/swatch.jpg --role material
gen/swatch.jpg  384x384  as material  -> lighting
  detail      384x384
  blockiness  1.35
  baked light 0.473
  seam        18.25
  warning codec: an 8-pixel grid is 1.35x the surrounding detail
          fix: re-export from the original as PNG
  error   lighting: lighting is baked in (low-frequency luma spans 0.473)
          fix: delight() it, or prepare(role='material') which does
```

Milliseconds, no vision call. Judgement is a function of the **role** — the
same image asked for as a backdrop comes back with the codec warning only,
because a backdrop does not care where the light is and a material sample
cares about nothing else. Four measures exist for imported pixels
specifically: how much real detail the file carries (a 2048 image may hold
512 of it), whether it has been through a lossy codec, how much lighting is
baked in, and whether it will tile.

`import_still()` then points `realism.match` at a frame of your own footage
so the plate stops reading as foreign, lists everything it did, and writes
the provenance **into the PNG** as a `tEXt` chunk so it travels with the
file. Everything else here computes its pixels from a specification;
imported pixels are the exception, and a project that cannot say which of
its frames contain somebody else's prior cannot answer the only question
that matters.

It does **not** detect AI-generated images and does not try. Origin is
declared, never inferred. See [BRIDGE.md](BRIDGE.md).

## Faults that are not in any frame

Everything above makes *a shot*. `timeline.py` makes the film: shots in order,
transitions, numbered tracks, narration across the top and music underneath
that gets out of the way when anyone speaks.

It needs its own fault-finder, because an edit has a class of faults the
critic can never see. If there is a half-second gap between two shots, every
frame either side of it is perfect and the frames inside it are a perfectly
rendered background. Nothing is wrong with any frame. What is wrong is the
edit. So `probe()` reads the edit rather than the pixels, costs nothing, and
runs before anything is rendered:

```
gap of 0.75s on track 0 between 'wide' and 'closer'
'detail' wants 3.40s of a source that is only 2.50s long; it will hold on its last frame
```

It also gets the arithmetic right that everyone gets wrong once: a 3-second
shot, a 4-second shot and a 0.8-second dissolve run **6.2 seconds, not 7.0**,
because a transition overlaps the shot it is leaving rather than being added
after it. See [TIMELINE.md](TIMELINE.md).

## Writing only what changed

An APNG frame does not have to be the size of the canvas, so every frame
after the first is written as just the rectangle that changed — dispose
NONE, blend SOURCE, the rest of the picture left exactly as the frame before
drew it. It is the default.

| content | whole frames | inter-frame | |
|---|---|---|---|
| nothing moving at all | 3,468,877 | 146,113 | **23.7×** |
| a ball on a static background | 3,438,196 | 192,400 | **17.9×** |
| full-frame noise | 4,154,341 | 4,154,341 | 1.00× |
| a camera pan | 3,469,070 | 3,469,070 | 1.00× |

The last two rows matter as much as the first two: a crop restarts zlib with
no history, so a nearly-full rectangle can compress *worse* than the whole
frame. Past 90% of the canvas the frame is written whole, and the ratio
falls to 1.00 rather than below it.

`--bands 4` goes further where change is scattered — a caption at the top
and a logo at the bottom give one box the height of the frame — by drawing
a frame as several rectangles with zero delay between them. It is off by
default because a decoder counting frames sees more than you wrote. See
[INTERFRAME.md](INTERFRAME.md).

## Vector art, both directions

SVG and Lottie come in; pixels go back out as curves.

```bash
python3 -m skarla vector logo.svg -o out/logo.png --scale 4
python3 -m skarla vector intro.json -o out/intro.apng     # Lottie
python3 -m skarla vector photo.png --svg out/photo.svg --colors 8
```

The rasteriser is an active edge table with **analytic** coverage in x and
supersampling in y — a 320-edge disc fills to within 0.006% of that
polygon's exact area, a pixel-aligned square is exact with no fringe, and
an edge at x = 10.25 gives exactly 0.750 coverage. Both winding rules, and they differ where they should:
a self-crossing pentagram is 11,240 px under nonzero and 7,767 under
even-odd.

A Lottie composition is a `Scene`, so it goes through the timeline, the
effects graph and the encoder like anything else. What cannot be imported
is **counted, not dropped** — `d.skipped` says `{'text': 3, 'image': 1}`
rather than quietly losing the words.

Tracing goes the other way: quantise, follow the boundary exactly, find the
corners, fit cubics, and report how close the answer is.

| tolerance | segments | fidelity | SVG |
|---|---|---|---|
| 0.5 | 102 | 33.6 dB | 4,461 B |
| **1.0** | **69** | **30.0 dB** | **3,079 B** |
| 2.0 | 47 | 26.7 dB | 2,118 B |
| 4.0 | 41 | 23.9 dB | 1,823 B |

The source PNG is 13,206 bytes, so the default row is a quarter of the
size and resolution-independent.

See [VECTOR.md](VECTOR.md) and [TRACE.md](TRACE.md) — including the
dropped Bernstein terms that made one quarter-circle control point miss by
19.5 pixels, and the decimation that let a 150×18 pill fit as four curves
that overshot it by twelve.

## Seeing the binary

```bash
python3 -m skarla bits out/render.gif
python3 -m skarla bits video.mp4 --rows 30
python3 -m skarla bits out/render.apng --verify
```

Real structure with byte offsets: MP4 atom trees, GIF blocks, PNG/APNG chunks
with **independently verified CRCs**, RIFF chunks, H.264 NAL units, plus a hex
view. For the formats skarla writes itself you can confirm byte for byte that
the output matches the spec.

What it does not pretend: inside an H.264 `mdat` the picture is entropy-coded.
You can see how the stream is organised, but editing happens by
decode → author → re-encode.

---

## Driving it with AI

**MCP** (Claude Desktop, Claude Code, any MCP host) — 66 tools, stdlib only:

```json
{"mcpServers": {"skarla": {
  "command": "python3", "args": ["-m", "skarla.mcp_server"],
  "cwd": "/path/to/skarla_videos"}}}
```

**Ollama** — the same tools, driven by a model on your own machine:

```bash
python3 -m skarla.ollama_agent --model qwen3-coder:30b \
  "Make a 3 second title card that says LAUNCH, then render it to out/launch.gif"
```

Tool arguments are normalised before dispatch, because small local models
routinely emit the function envelope as the arguments, JSON strings, or extra
keys. `write_scene` validates on write and never leaves a scene file that does
not load.

---

## CLI

```
render    export to .apng .gif .mp4 .webm .mov .png
sheet     contact sheet: the whole shot as one image
probe     text diagnostics, zero vision cost
track     measure a coloured object's motion
frame     render one frame
preview   live browser player with hot reload
ingest    decode a video and measure its look
compare   score a scene against a style profile
fx        the effects graph: list, check, profile, render
bridge    measure, judge and import a still you did not compute
bits      show a media file's binary structure
info      environment summary
```

## Layout

```
skarla/
  canvas.py    2D drawing, supersampled AA, fonts, blur/glow
  anim.py      Scene, keyframes, tweens
  ease.py      25 easing curves
  color.py     parsing, mixing, hsl
  noise.py     value noise, fBm, turbulence, ridged
  three.py     3D: z-buffer rasteriser, shading, shadow maps, sky
  post.py      tonemap, DOF, bloom, CA, vignette, grain, grade
  inspect.py   probe, contact sheets, audio measurement, spectrogram
  vision.py    colour tracking, occupancy, assertions
  solve.py     fit scene parameters to a reference by rendering and measuring
  constrain.py exact collision, swept so nothing passes through anything
  sdf.py       subjects from equations: CSG, sphere tracing, free collision
  critic.py    sixteen measurements that say what is wrong, and where
  realism.py   the statistics that separate camera from CG, and the grade
  library.py   learn a style from references you chose, no training
  timeline.py  many shots into a cut: transitions, tracks, ducked sound
  assets/      parametric trees, buildings, props, figures, camera moves
  meshio.py    import real geometry: OBJ/MTL, glTF 2.0, GLB
  key.py       chroma/luma/difference mattes, edge unmix, linear composite
  materials.py fourteen procedural surfaces: albedo, roughness, metal, relief
  fx.py        the effects graph: 26 operators, checked before it is rendered
  bridge.py    the door foreign pixels come through: measured, judged, recorded
  vector.py    SVG and Lottie in, analytic scanline fill out
  trace.py     bitmaps back into curves, with the fidelity reported
  fast.py      loads the optional Rust core; falls back in silence
  audio.py     synthesis, effects, hand-written RIFF/WAV
  voice.py     speech, exact word timings, visemes, formant synth
  ingest.py    decode, style profiles, scaffolding, matching, autotune
  bitstream.py MP4/GIF/PNG/RIFF/H.264 structure inspection
  tools.py     the agent tool registry
  mcp_server.py / ollama_agent.py     transports
  codec/       apng.py (inter-frame)  gif.py  ffmpeg.py
rust/          the optional rasteriser core: no dependencies, not required
scenes/        hello, title_card, parallax, bounce, vista3d
tests/         2262 assertions, no test framework needed
               thesis.py tests the founding claim itself
```

## This machine

- `ffmpeg` is **not installed** — `.mp4/.webm` need `brew install ffmpeg`.
  `.gif`/`.apng` work now; skarla writes them itself.
- The installed **Blender 5.2.2 is arm64-only and this is an Intel i7-9750H**,
  so it cannot run. The x86_64 build is needed for the photoreal tier.

## License

Dual-licensed: **AGPL-3.0-or-later** for open-source use, or a **commercial
licence** for embedding in closed-source applications (including Android and
iOS apps) and for running modified versions as a hosted service. See
[LICENSE](LICENSE), [NOTICE](NOTICE) and [LICENSING.md](LICENSING.md).

Dependencies are few, permissive and all AGPL-compatible: NumPy (BSD-3-Clause)
and Pillow (MIT-CMU) are required, OpenCV (Apache-2.0) is optional and every
import of it is guarded with a pure-NumPy fallback. ffmpeg, Swift and `say` are
invoked as separate processes and are never bundled.
[THIRD-PARTY.md](THIRD-PARTY.md) records the full audit, including the
codec-patent notes that apply to distributing encoded video rather than to this
source.
