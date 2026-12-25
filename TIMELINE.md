# The timeline

*`skarla/timeline.py` — many shots, in order, with sound: the edit itself.*

Everything else in this toolkit makes *a shot*. A scene renders, an SDF figure
marches, a reference library grades. The timeline is what turns a pile of shots
into a film: shot two follows shot one, dissolves into shot three, narration
runs across all of them, and the music sits underneath and gets out of the way
when anybody speaks.

That sounds like bookkeeping, and most of it is. The reason it needs its own
module is that **a timeline has a class of faults no frame-by-frame review can
ever see.** The critic looks at frames. If there is a half-second gap between
two shots, every frame on either side of the gap is perfect, and the frames in
the gap are a perfectly rendered background colour. Nothing is wrong with any
frame. What is wrong is the *edit*. So the timeline carries its own check.

```python
from skarla import timeline, voice, audio

tl = timeline.Timeline(width=1280, height=720, fps=24)
tl.cut(establishing, 3.0, name="wide")
tl.add(closer, 4.0, transition="dissolve", over=0.8, name="closer")
tl.add(detail, 2.5, transition="dissolve", over=0.5, name="detail")

tl.sound(voice.narrate("The lander settled onto the grey dust.").clip,
         at=0.4, track=0, name="vo")
tl.sound(bed, at=0.0, track=1, gain=-16, fade_in=1.0, duck=True, name="music")

print(tl.edl())
print(tl.probe())
tl.write("out/film.gif")
```

```
1280x720 @ 24fps, 8.20s, 197 frames
  wide [0.00..3.00] track 0
  closer [2.20..6.20] track 0 dissolve 0.80s
  detail [5.70..8.20] track 0 dissolve 0.50s
  ~ vo [0.40..4.10] track 0 +0dB
  ~ music [0.00..8.20] track 1 -16dB duck 0.75
```

```python
{'duration': 8.2, 'frames': 197, 'shots': 3, 'sounds': 2,
 'tracks': [0], 'ok': True, 'issues': []}
```

---

## A shot is still a function of time

`Timeline.at(t)` is the same kind of thing as `Scene.render_time(t)`: a pure
function of one instant. Ask for `t = 4.2` and you get the composited frame at
4.2 seconds, with whatever transition is in progress applied. Ask twice and you
get the same array. Ask out of order and nothing drifts.

This is not a stylistic preference. It is what makes an edit renderable in
pieces — frame 900 on its own, a range on each of eight cores, one frame
re-rendered because the critic flagged it — without a timeline "position" that
has to be wound forwards and backwards. The tests assert it directly, including
after the entire timeline has been rendered once.

## Sources

`add()` and `cut()` take whatever you have:

| You pass | It becomes |
|---|---|
| a `Scene` | its `render_time`, with its own duration as the natural length |
| a callable `f(t) -> array` | itself; no natural length, so give a duration |
| a list of frames | a clip at the timeline's fps |
| one `ndarray` | a still that holds for as long as you ask |
| a path | decoded through `ingest` |

A shot shorter than its source is a trim. A shot *longer* than its source holds
on the last frame rather than failing — and `probe()` tells you it is doing so,
because an unintended freeze is one of the easiest faults to ship.

`offset` starts the source part-way in. `speed` retimes it. `opacity` and
`track` stack shots over one another.

## Transitions overlap, they do not add

This is the arithmetic everyone gets wrong once. A 3-second shot followed by a
4-second shot with a 0.8-second dissolve runs **6.2 seconds, not 7.0**. The
incoming shot is pulled back over the outgoing one:

```python
start = self.end_of(track) if at is None else float(at)
if transition != "cut" and over > 0:
    start = max(start - float(over), 0.0)
```

Get this wrong and every running time you quote is long by the sum of your
dissolves. The EDL above shows it: `closer` starts at 2.20, not 3.00.

| Transition | What it does |
|---|---|
| `cut` | nothing; the default |
| `dissolve` | cross-fades the two shots |
| `fade` | out to black and back in, rather than straight across |
| `wipe` | a hard edge travelling across the frame |
| `slide` | the incoming shot pushes the outgoing one off |

`fade` passes through black at the midpoint even between two identical shots,
which is the point of it.

## `probe()` — the faults that are not in any frame

Call it before you render. It costs nothing, because it only reads the edit.

| Reported | Why it matters |
|---|---|
| a gap on a track | half a second of background nobody meant to ship |
| an overlap with no transition | two shots fighting; probably a wrong duration |
| a shot that outruns its source | it will hold on its last frame; usually an accident |
| a transition longer than its shot | the shot never reaches full opacity |
| sound running past the picture | narration cut off mid-word at the end |

An overlap that *is* a transition is not reported, which is the distinction
that makes the check usable rather than noisy.

```python
p = tl.probe()
if not p["ok"]:
    for issue in p["issues"]:
        print(issue)
```

```
gap of 0.75s on track 0 between 'wide' and 'closer'
'detail' wants 3.40s of a source that is only 2.50s long; it will hold on its last frame
```

## The mix

`mix()` sums every sound with its gain (in decibels), fades and ducking
applied, and normalises only if the result would clip — so a mix that fits is
returned at the level you asked for, bit for bit.

### Ducking

`duck=True` on a track other than 0 pulls that track down whenever anything on
track 0 is speaking. Track 0 is the lead; everything else can be told to get
out of its way.

The envelope is a property of **the voice alone**. It is built once, across the
whole timeline, from the lead track *after* its own gain and fades, and
measured against a fixed reference:

```python
duck = np.clip(sm / DUCK_REF, 0.0, 1.0)
seg = seg * (1.0 - depth * duck[i0:i0 + len(seg)])[:, None]
```

Two earlier versions of this were wrong in ways worth recording, because both
look reasonable:

* **Self-normalising the envelope** (`sm / sm.max()`) means *any* voice ducks
  the bed by the full depth — a voice 60 dB down ducks exactly as hard as a
  shout. Worse, when the normalisation is computed over the bed's own window,
  two beds that start at different times get different duck curves from the
  same voice.
* **Building the envelope from the raw clip** ignores the voice's own `gain`
  and fades, so the duck follows a level you are not going to hear.

Both are fixed, and both are tested: a near-silent voice ducks less than 2%, the
duck deepens monotonically with the voice's level, and the curve is identical
whichever second the bed starts on.

`DUCK_REF = 0.1` is not a guess. Peak-normalised narration from `voice.narrate`
has a smoothed rectified envelope with a median of **0.128** while speaking, so
at this reference the median of speech ducks fully and the bed rides back up in
the gaps between phrases — which is what a ducker is for. `DUCK_WINDOW = 0.18`
seconds is long enough that the gain does not chatter on every syllable.

`duck` also takes a number: `duck=0.5` drops the bed to 50% under the voice
instead of the default 25%.

| Constant | Default | Meaning |
|---|---|---|
| `DUCK_DEPTH` | `0.75` | how far `duck=True` pulls a track down |
| `DUCK_REF` | `0.1` | the voice level that earns a full duck |
| `DUCK_WINDOW` | `0.18` | smoothing width, in seconds |

## Writing

`write()` renders the picture and puts the mix beside it:

```python
tl.write("out/film.gif")      # -> out/film.gif + out/film.wav
```

`.gif` and `.png`/`.apng` go through this repository's own encoders and need
nothing installed. Anything else is handed to `codec.ffmpeg`. A timeline with
no sound writes no `.wav`; a timeline with no shots raises rather than writing
an empty file.

## What it does not do

* No nested timelines. A timeline is a flat list of shots on numbered tracks.
  Nest by rendering one timeline to frames and using those as a source.
* No per-shot effects graph. Grade a shot before it reaches the timeline, with
  `post` or `realism.match`.
* No keyframed parameters. `ease` and `motion` already do that inside a scene;
  the timeline's job is the order of shots, not what happens within one.

## Tests

`tests/test_timeline.py` — 98 checks: purity of `at(t)`, the overlap
arithmetic, every transition's direction of travel, each source type, holds and
offsets and speed, opacity and tracks, all five `probe()` faults plus the two
cases that must *not* be reported, decibel gain, fades, clip normalisation, and
nine properties of the duck.

```
python3 tests/test_timeline.py
```
