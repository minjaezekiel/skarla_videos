# skarla — vision and roadmap

What this is meant to become, written down so it does not get lost between
sessions. Status is honest: **done** means built and tested in this repo.

---

## The thesis

Video is an encoding of images in motion with sound. A model can author that
directly — no diffusion — provided two things are true:

1. **Authoring happens where meaning lives.** Not in H.264 bytes (CABAC-coded
   DCT residuals and motion vectors, where no byte means "the circle"), but one
   layer up: code that produces pixels. Entropy coding is solved and delegated.
2. **Verification happens by measurement, not by looking.** Vision calls are the
   expensive operation. Numbers are free. An agent should measure first and look
   only to judge craft.

This is the cost advantage over diffusion, and it is not small:

| | diffusion | skarla |
|---|---|---|
| cost per second | GPU-minutes | CPU-milliseconds |
| same input → same output | no | bit-exact |
| "move it 8px left" | re-roll and hope | change an 8 |
| text renders correctly | often not | always |
| verify correctness | look at it | measure it |
| edit one element | impossible | it's a variable |

---

## Architecture: three renderers, one API

```
            author in code  ·  verify by measurement
                            │
   ┌────────────────────────┼────────────────────────┐
   │                        │                        │
canvas2d                 soft3d                  blender
own, instant          own, no deps            Cycles · EEVEE
motion graphics       stylised / anime            photoreal
titles, data          toon shading            characters, fur, GI
   DONE                    DONE                    PLANNED
```

The verification layer (`probe`, `track`, `ingest`, `compare`) is
backend-agnostic. That layer is the genuinely novel part.

---

## Status by capability

### Done

| capability | module | notes |
|---|---|---|
| 2D vector canvas, antialiased | `canvas.py` | 20+ primitives, layers, blur, glow, text |
| **SVG / Lottie import** | `vector.py` | analytic scanline fill; a Lottie composition is a `Scene` |
| **Bitmap→vector tracing** | `trace.py` | quantise, follow, fit cubics, report the fidelity achieved |
| Timeline as a pure function of `t` | `anim.py` | keyframes, tweens, 25 easings, stagger |
| **Own GIF89a encoder with own LZW** | `codec/gif.py` | verified against Pillow incl. dictionary-reset path |
| **Own PNG/APNG writer** | `codec/apng.py` | adaptive scanline filters, bit-exact lossless |
| MP4/WebM/ProRes export | `codec/ffmpeg.py` | rawvideo pipe; needs ffmpeg installed |
| 3D software renderer | `three.py` | z-buffer, perspective-correct, Lambert/Blinn-Phong/rim/toon, analytic normals |
| Vectorised rasteriser | `three.py` | 9× faster, verified identical to reference impl |
| Procedural noise | `noise.py` | value, fBm, turbulence, ridged |
| Cinematic post chain | `post.py` | ACES/filmic tonemap, DOF from z-buffer, bloom, CA, vignette, grain, lift/gamma/gain |
| **Cheap verification** | `inspect.py` | `probe` catches blank/static/clipped/flat for ~zero cost |
| **Numeric computer vision** | `vision.py` | colour tracking, path length, speed, occupancy, assertions |
| **Fitting a render to a reference** | `solve.py` | recovers 5 hidden parameters to 0.00px; blur ladder and one-object-at-a-time are both load-bearing |
| **Impossible states refused** | `constrain.py` | exact convex geometry, swept so nothing tunnels through anything, at any speed |
| **Subjects from equations** | `sdf.py` | CSG, smooth joints, sphere tracing; collision free from the same field |
| **Automatic fault-finding** | `critic.py` | 16 checks: colour, lighting, walk cycles, lip sync, hiss, physics — each names the frame and the fix |
| **Photographic statistics** | `realism.py` | what separates camera from CG, measured, and a grade fitted to close it |
| **Style from references** | `library.py` | learn a look from a dozen local files as a distribution; no training, nothing uploaded |
| **The edit itself** | `timeline.py` | shots in order with transitions, tracks and ducked sound, plus a check for the faults no single frame contains |
| **Composable assets** | `assets/` | an enumerable, fittable manifest of parametric geometry and camera moves, so a model composes instead of authoring polygons |
| **Imported geometry** | `meshio.py` | OBJ/MTL, glTF 2.0 and GLB, because a believable human is modelled or scanned, never derived |
| **Keying and compositing** | `key.py` | mattes, edge unmixing and a linear-light compositor, because a composite gives itself away at the edge |
| **Materials** | `materials.py` | fourteen procedural surfaces answering with roughness and metalness, not colour, because gloss is what separates a render from a photograph |
| **Effects graph** | `fx.py` | 26 operators over linear premultiplied RGBA, still a pure function of time; cycles, dangling inputs and misspelt parameters found before a pixel is computed; static subtrees rendered once |
| **Diffusion bridge** | `bridge.py` | the one door foreign pixels come through: four measures written for imported stills, judgement that is a function of the role, statistics matched to your own footage, and provenance written inside the PNG — origin declared, never inferred |
| **Inter-frame APNG** | `codec/apng.py` | every frame after the first is only the rectangle that changed: 17-24x smaller on held content, and exactly 1.00x — never worse — on content that genuinely changes everywhere |
| **The Rust core** | `rust/`, `fast.py` | the visibility pass in a dependency-free crate: optional, deterministic, and tested against the NumPy renderer that remains the reference |
| **Polygonisation** | `sdf.mesh()` | surface nets from a distance field to triangles: organic form without seams |
| Contact sheets | `inspect.py` | whole shot as one image — one vision call, not N |
| Audio synthesis | `audio.py` | oscillators, ADSR, filters, delay, reverb, limiter |
| **Own RIFF/WAV writer** | `audio.py` | 16/24/32-bit, hand-built header |
| Speech, natural + exact modes | `voice.py` | 177 system voices; continuous read for prosody, per-word for exact timings |
| **Voice measurement** | `voiceprint.py` | pitch (octave-robust), range, cadence, pauses, timbre, loudness |
| **Delivery matching** | `voiceprint.py` | picks the closest voice then fits `pbas`/`pmod`/`rate`; reports pinned controls |
| **Audio out of video** | `voiceprint.py` | AVFoundation or ffmpeg; a reference voice straight from footage |
| Visemes / lip sync | `voice.py` | mouth shapes driven from the narration |
| From-scratch voice | `voice.py` | glottal source + formant filter, no dependencies |
| Audio measurement | `inspect.py` | LUFS, peak, crest, clipping, spectrogram as contact sheet |
| **Video ingestion** | `ingest.py` | decode any video, shot detection, palette, grade, grain, DOF, camera motion |
| **Style profiles** | `ingest.py` | reference look → JSON → skarla parameters |
| **Scene scaffolding** | `ingest.py` | profile → runnable scene already matched |
| **Numeric matching + autotune** | `ingest.py` | score vs reference, directed advice, automatic convergence |
| **Still image → motion (2.5D)** | `image2motion.py` | OS subject matte, confidence-weighted depth, guided filter, pyramid hole fill, parallax, water |
| **Subject matting + face landmarks** | `_matte.swift` | macOS Vision: foreground instances, pupils, lip contours — local, free, no model download |
| **Physical camera model** | `camera.py` | lens/sensor/shutter; AoV, DOF, hyperfocal, EV, cos⁴ vignetting, photon-statistics noise — checked against published tables |
| **Motion blur + rolling shutter** | `camera.py` | the shutter integral over `f(t)`, accumulated in linear light; row-time readout skew |
| **Offline/online quality ladder** | `camera.py` | thumb→draft→preview→final, four orders of magnitude apart |
| **Encode preflight** | `encode_qc.py` | chroma-subsampling damage, gradient banding, ITU-T P.910 SI/TI rate advice — no encode needed |
| **Consented avatar** | `avatar.py` + `_face.swift` | concatenative: your own frames re-timed to new words by a Viterbi pass; blinks from your own blinks |
| **Articulated puppet** | `puppet.py` + `_pose.swift` | Vision body pose, linear blend skinning, z-buffered mesh warp, walk/gesture drivers; refuses what the pixels cannot support |
| **Motion transfer** | `motion.py` | bone angles out of reference footage onto any rig; round-trips to 1e-6 rad across a body twice the size |
| **Rig preflight** | `rig_qc.py` | ten measured checks on a candidate photo with the fix for each; the verdict is capped on structural facts, not averaged |
| **Texture synthesis** | `texture.py` | image quilting with minimum-error cuts; 1MP in 5s, deterministic, repetition measured by autocorrelation |
| **Optical flow** | `flow.py` | pyramidal Lucas-Kanade; interpolation, retiming, and a flicker figure that measures what share of change is motion |
| **Binary inspector** | `bitstream.py` | MP4 atoms, GIF blocks, PNG chunks + CRC, RIFF, H.264 NALs, hex |
| **MCP server** | `mcp_server.py` | 66 tools over stdio JSON-RPC, stdlib only |
| **Ollama connector** | `ollama_agent.py` | local models drive the same tools, no API cost |
| Live preview | `server.py` + `web/` | hot reload, scrub, step, thirds grid |
| CLI | `cli.py` | render, sheet, probe, track, frame, preview, ingest, i2m, camera, preflight, avatar, puppet, key, fx, materials, assets, mesh, edit, critic, compare, bits, vector, info |

### Next (highest value first)

Items 1, 2, 6 and 12 of the original list are **done** and moved above: shadow
mapping (PCF + normal-offset bias), sky and atmosphere, motion blur (shutter
integral over `Scene.render_time`), and 2D character rigging (`puppet.py`).
The timeline, long the single biggest gap, is **done** as well — see
[TIMELINE.md](TIMELINE.md) — along with the composable asset library
([ASSETS.md](ASSETS.md)), keying and compositing ([KEY.md](KEY.md)),
the procedural material library ([MATERIALS.md](MATERIALS.md)), the
Rust render core ([RUST.md](RUST.md)), the effects graph
([FX.md](FX.md)), the diffusion bridge ([BRIDGE.md](BRIDGE.md)),
inter-frame APNG ([INTERFRAME.md](INTERFRAME.md)), SVG and Lottie import
([VECTOR.md](VECTOR.md)) and bitmap-to-vector tracing
([TRACE.md](TRACE.md)). The design position all of it rests on is argued
in [MEASURE.md](MEASURE.md).

| # | feature | why | difficulty |
|---|---|---|---|
| 1 | **Phoneme forced alignment** | lip sync is a syllable-weighted energy estimate; this replaces it with real phoneme timings | medium |
| 2 | **Blender backend** | the photoreal tier; author via `bpy`, keep the same verify loop. Blocked on this machine: the installed build is arm64-only | medium |
| 3 | **Screen-space ambient occlusion** | contact darkening from the existing depth buffer | medium |

### Known limits of what *is* built

Not roadmap items so much as honest edges on shipped features:

| area | limit |
|---|---|
| **Export** | `.mp4/.webm/.mov` need ffmpeg, which is not installed here; `.gif/.apng/.png` are written by our own codecs and always work |
| **Voice** | `voiceprint` matches *delivery* — pitch, range, rate, pauses — by choosing and tuning a system voice. It does not reproduce vocal timbre; it will not sound like you, it will sound like a system voice speaking the way you speak |
| **Avatar** | concatenative: it can only use mouth shapes present in the take, and cannot synthesise a viseme you never recorded |
| **Image→motion** | depth is a heuristic (focus cue + layout prior) refined by the OS subject matte, not a learned monocular depth model |
| **Puppet / motion** | entirely 2D. Angles transfer, out-of-plane rotation does not |
| **Effects graph** | every node works at the graph's resolution: no region of interest, no infinite canvas, and no GPU. A 640x360 comp of eleven nodes runs at 243 ms/frame |
| **Diffusion bridge** | `honest_size` is blind to content with energy at Nyquist and to learned upscaling; `delight` is wrong on surfaces with real low-frequency colour; roughness and normals are not recovered from a photograph, only albedo. Nothing infers origin, so the ledger is exactly as honest as whoever filled it in |
| **Inter-frame APNG** | a rectangle is all `fcTL` can describe, so change scattered across every row is written whole; comparison is exact, so a per-frame grain pass defeats it almost completely; RGB only |
| **Platform** | subject matte, face landmarks and body pose all go through macOS Vision. The rest is portable; those three are not |

### Out of scope for own rendering

Groomed fur, subsurface scattering, path-traced global illumination, full
character rigging. These are why Blender and RenderMan exist. The plan is to
drive Blender for the photoreal tier, not to reimplement it.

---

## The editing story ("Premiere/Photoshop/After Effects, but it also generates")

The round trip that makes this an editor and not only a generator:

```
  any video  ──ingest──▶  style profile + shots + palette + grade
                               │
                     scaffold_from_profile
                               │
                        scene as Python  ◀──── agent edits (MCP / Ollama)
                               │
                   probe · track · compare  (free, numeric)
                               │
                        render_scene  ──▶  .gif .apng .mp4 .webm .mov
                               │
                        inspect_binary  (see the bytes you just wrote)
```

Every step of this exists today, the multi-shot timeline (#5 above) included.
What makes it different from a conventional NLE is that the project file *is*
code, so an AI can edit any part of it precisely, and every change is verifiable
by measurement rather than by rendering and squinting -- including the edit
itself, which `timeline.probe()` checks before a single frame is rendered.

**Honest boundary on "edit the binary":** you can inspect and verify real file
structure (`inspect_binary`, `verify_binary`), and edit container-level data.
You cannot meaningfully hand-edit coded picture data inside `mdat` — that is
entropy-coded. Editing is decode → author → re-encode, which is lossless at the
authoring layer and is what this toolkit does end to end.

---

## The founding claim, tested

The thesis this project started from is itself under test, not assumed:
`python3 tests/thesis.py` restates it as six falsifiable claims and measures
each. Currently **16/16**. See [THESIS.md](THESIS.md).

What that exercise settled, and what it did not:

- Writing the encoding directly, measuring instead of looking, iterating to a
  target, refusing impossible states, running without a GPU, and producing
  identical bytes twice — **all demonstrated, with numbers**.
- **Pixels are not searchable** and never will be: 10^1,893,917 states for one
  512×512 frame. The knob is parameters. An early "success" at per-pixel search
  turned out to be circular — the loss already held every target pixel.
- **Photorealism is not the gap.** Film has rendered photoreal CG for thirty
  years, and a physically-based renderer's ceiling is higher than diffusion's:
  correct reflections, consistent shadows, and the same face from a second
  camera angle are things diffusion cannot do at all, having no scene.
- **Asset provenance is the gap.** Diffusion ships a billion-image library
  compressed into weights, so "astronaut" costs nothing; a renderer needs the
  geometry to exist. The route across is parametric assets fitted to references
  by `solve.py` — the circle recovery is that mechanism at the smallest
  possible scale. This is the open work.

## Likeness policy

Your own likeness with your consent is supported and is what the voice tooling
is built for. Tooling to animate an identifiable person who has not consented —
particularly so they appear to endorse a product — is out of scope. See
[VOICE.md](VOICE.md).

## Use cases this is aimed at

- **Ads** — exact text, exact timing, brand colours, infinite variants from one
  parameterised scene. Diffusion cannot render a logo or a price correctly twice.
- **Anime / stylised animation** — toon shading is *easier* than photoreal, and
  `soft3d` already does cel banding and rim light.
- **Explainers, data, motion graphics** — the strongest case; this is where
  code beats a model outright.
- **Localisation at scale** — swap the narration, word timings update, captions
  and cuts follow automatically.

---

## Environment notes for this machine

- Intel Core i7-9750H, 6 cores, 16 GB. No CUDA.
- **ffmpeg is not installed** — `.mp4/.webm` export unavailable until
  `brew install ffmpeg`. `.gif`/`.apng` work now (skarla writes them itself).
- **Blender 5.2.2 installed is an arm64-only build and cannot run on this Intel
  machine.** The x86_64 build is needed before the photoreal tier can be used.
- Ollama is running with `qwen3-coder:30b` (18 GB — heavy on 16 GB RAM) and
  `llama3.2:1b` (too small for reliable tool calling; it emits prose instead of
  tool calls). A 7–14B coding model would be the sweet spot here.
