# The consented avatar

Record yourself speaking for a minute. The tool measures that take — your
voice, your head, the way your mouth moves — and can then put *new* words in
it: a different script, a different length, the same person.

```bash
python3 -m skarla.cli avatar take.mov                      # analyse and report
python3 -m skarla.cli avatar frames/ --say "New line." -o out/me.gif
```

```python
from skarla import avatar

perf = avatar.analyze("take.mov")      # face per frame + measured voice
print(perf.coverage())                 # what the take has, what it lacks
av = avatar.Avatar(perf)
scene, narration = av.say("Words I never actually said on camera.")
```

## It is concatenative, and that is the point

Nothing here synthesises a face. Every output frame is a frame you actually
shot, chosen and re-timed so its mouth matches the new speech, with the cuts
hidden by pose matching and short crossfades.

This is the visual analogue of what the voice layer already does.
`voiceprint` does not fabricate your voice either — it measures your delivery
and fits the closest real system voice to it. Same philosophy, same honesty.

Concatenation buys three things generation does not:

- **Fidelity.** The pixels are yours, so skin, hair, lighting and lens are
  right by construction. There is no uncanny valley to climb out of because
  nothing was invented.
- **Cost.** Selecting frames is a dynamic program over a few hundred states.
  No model, no GPU. A 95-frame take planned and composited in **0.2 s** on an
  Intel laptop.
- **Honesty.** The output can only show expressions you actually performed. It
  cannot put a face on you that you never made.

The trade is coverage: the library can only contain what you recorded, so the
analysis reports what is missing rather than quietly papering over it.

## The pipeline

### 1. Analyse the take

`_face.swift` runs AVFoundation decoding and Vision face landmarks inside a
single process. Doing it a frame at a time through the single-image helper
costs about a second each, which is hopeless for a 300-frame take; in one
launch it drops to the tens of milliseconds it should be — **40 frames in
4.3 s including startup**, on this machine.

Per frame it returns the face box, head roll/yaw/pitch, and twelve landmark
regions: face contour, both eyes, both eyebrows, both pupils, inner and outer
lips, nose, nose crest, median line. A frame with no face still gets a row, so
indices never shift.

### 2. Measure geometry that does not depend on head distance

Everything is divided by the face box. Leaning toward the camera must not read
as opening your mouth:

| measure | definition |
|---|---|
| openness | inner-lip vertical extent ÷ face-box height |
| width | outer-lip horizontal extent ÷ face-box width |
| eye aperture | mean eye vertical extent ÷ face-box height |

Then each is rescaled onto 0..1 against **your own** observed 5th–95th
percentile range. Mouth geometry varies enormously between faces; what matters
is where a frame sits within this person's range, not its absolute value.

### 3. Coverage, reported honestly

```
- thin or missing mouth shapes: L, WQ -- read a line with those sounds
  ("oh", "you", "see", "my") so the library has them
- mouth geometry barely varies across the take (range 0.038 of face height).
  This looks like a still, a silent take, or a face too small in frame --
  lip sync will have nothing to select from
- almost no blinks captured; the avatar will stare
```

Those three are the failure modes. A take that trips them produces a poor
avatar, and saying so up front is cheaper than letting someone discover it in
the render.

### 4. Choose frames: a Viterbi pass over the take

Greedy nearest-mouth selection flickers, because the best match for each
instant independently is rarely adjacent to the best match for the instant
before. The cost has three parts:

```
emission     2.4·|open − target| + 0.9·|width − target| + 0.9·|eye − target|
transition   0            if this frame is literally the next frame of the take
             0.19         to hold the same frame
             0.55 + pose  to cut anywhere else
pose         head-centre, roll and yaw distance between the two frames
```

The result prefers to play runs of real footage and cut only when it must. On
the demo take: **11 cuts across 95 frames, mean run 7.9 frames.**

### 5. Blinks come from your own blinks

Left to itself the selector keeps the eyes open, because open eyes match most
frames — and an avatar that never blinks is the single most obvious tell. So a
blink schedule is generated at a natural rate (~17/min, with jitter) and fed in
as a target eye-openness curve. The selector then reaches for the blinks that
are already in your take. Nothing is drawn.

### 6. Stabilise and composite

Without stabilisation every cut moves the head a few pixels and the result
twitches. Each chosen frame is shifted so its face box centre lands on the
take's median centre, so cuts land on a steady face and only the mouth changes
— which is what the eye forgives. Non-adjacent cuts get a short crossfade.

### 7. The voice

`Avatar.narrate` measures the take's audio with `voiceprint.profile`, runs
`clone_delivery` to pick the closest base voice and fit pitch, modulation and
rate to your measured delivery, then narrates the new text with it. The word
timings that come back are what drive the mouth targets, so picture and sound
come from one source of truth.

To go further than matching, macOS Personal Voice (System Settings →
Accessibility → Personal Voice) trains on your consented recordings and then
works with `narrate` unchanged. See `VOICE.md`.

## Likeness

This is for **your own likeness, with your consent**, and that is the only
thing it is for.

The tool cannot verify consent, so the boundary is kept by what is built
rather than by a checkbox. There is deliberately no path here that takes a
photograph or recording of someone else and makes them perform — not a
stranger, not a public figure, not a stock photo. `image2motion` animates a
scene and a camera but never changes what a person in frame is doing, and this
module only ever replays frames that were actually shot.

If you want a presenter who is not you, use a synthetic character rather than
a real person's likeness.

## API

| thing | what it does |
|---|---|
| `analyze(source, stride=1)` | video or frame directory → `Performance` |
| `Performance.coverage()` | what the take has and what it is missing |
| `Performance.atlas()` | frame indices per viseme |
| `Performance.blinks()` | frames where the eyes are closing |
| `blink_schedule(dur, fps)` | a natural target eye curve |
| `targets_from_narration(narr, fps)` | mouth and eye targets per output frame |
| `plan(perf, targets)` | the Viterbi selection |
| `plan_report(perf, chosen)` | cuts, runs, reuse ratio |
| `Avatar.say(text)` | narrate + stage, returns `(Scene, Narration)` |

`Performance.from_rows(rows)` is the portable entry point: supply analyser rows
from any source and the rest of the module works without macOS.

## Agent tools

| tool | cost | returns |
|---|---|---|
| `avatar_analyze` | seconds, once per take | summary + coverage notes |
| `avatar_say` | fast | writes video and WAV, returns the plan report |

## Tests

`tests/test_avatar.py` — 75 assertions, run against a synthetic take whose
geometry is known exactly (a mouth sweeping closed → wide → closed, with
blinks at known frames), so the planner's choices are checked against the
answer rather than against its own output. Rows are built in the analyser's
own JSON shape, so frame measurement is exercised too.
