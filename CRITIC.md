# The critic

*`skarla/critic.py` — find what is wrong with a shot, in numbers, before
anyone looks at it.*

An agent making a video has the same problem a director has: the thing is
almost right, and the faults that remain are small, specific and easy to miss.
The moon is the wrong colour. A stone is lit from the left while everything
else is lit from the right. The planted foot slides. The mouth moves half a
beat behind the voice. There is hiss under the narration. The music is bright
and busy over a slow, dark scene.

A person spots these by looking, slowly. A vision model spots some of them,
expensively, and is vague about which frame. This module measures them —
cheaply, exactly, and with a frame number and a suggested fix attached.

```python
from skarla import critic

report = critic.review(frames=frames, audio=narration, fps=24,
                       expect={"moon": ("#e8e4d8", 14.0)})
print(critic.format_review(report))
```

```
1 finding(s): 1 error, 0 warning, 0 note
worst: colour/moon-wrong-colour

error   colour/moon-wrong-colour  frame 0
  measured #c0a060, off by 143.6, expected #e8e4d8 within 14.0
  fix: 'moon' is the wrong colour in every frame -- check its material first,
       then whether a grade, tint or light colour is shifting it
```

Every check is importable on its own, so a specific worry costs one function
call rather than a full review. `review` runs only the checks your material
supports: pass frames and you get the picture checks, add audio and the sound
is examined, so a partial shot can be reviewed as it is built.

## The sixteen checks

| area | check | catches |
|---|---|---|
| exposure | `check_exposure` | blown highlights, crushed blacks, flat contrast |
| render | `check_banding` | gradients that will step after encoding |
| render | `check_holes` | enclosed gaps where a raymarched surface tore |
| motion | `check_flicker` | change that motion does not explain |
| colour | `check_colour` | a named thing being the wrong colour, or drifting |
| colour | `check_palette_drift` | the whole grade sliding across a shot |
| lighting | `check_light_direction` | one object lit from the wrong side |
| animation | `check_foot_skate` | the planted foot sliding |
| animation | `check_walk_cycle` | feet in phase — a hop, not a walk |
| animation | `check_smoothness` | pops, teleports, missed keyframes |
| physics | `check_physics` | interpenetration and tunnelling |
| audio | `check_noise_floor` | hiss, by two different methods |
| audio | `check_levels` | loudness, peaks, clipping |
| voice | `check_voice_naturalness` | monotone delivery, no breaths |
| audio | `check_music_match` | music disagreeing with pace or mood |
| sync | `check_lip_sync` | the mouth late, early, or not following at all |

## Three that are worth explaining

### Hiss is measured two ways, on purpose

The obvious measure — the gap between the quiet and loud parts of the envelope
— only works on material that *has* quiet parts. Run it on a sustained tone or
a dense music bed and it reports about 0 dB whether the audio is pristine or
full of hiss, because there is no silence in which to hear the floor. That is
a measurement that looks like it works, which is worse than one that plainly
does not.

So the check picks its method from the signal. With real quiet passages it
measures the envelope gap. Without them it measures **spectral flatness** in
the top octaves: hiss is broadband and flat, speech and music are peaky. A
clean tone passes; the same tone with noise added reports *"the top octaves
are 1.00 flat"* — and 1.00 is exactly white noise.

### A wrong colour must not report as missing

The first version searched for an object using the colour it was *supposed* to
be, so an object wrong enough could not be located at all and came back as
"missing" — the one answer that is never useful, since being the wrong colour
is the fault the check exists to find. It now widens the search until it finds
the thing, then re-masks tightly around what it found so the measured colour is
the object's own and not a blend with its background.

### Walk cycles, without finding the period

Correlating the two feet's height signals separates a walk from a hop with no
period detection: a walk is antiphase and correlates near −1, while feet that
rise and fall together correlate near +1 and the character is bouncing on both
legs. Foot skate is reported as a *fraction of the stride*, because an absolute
number means nothing without knowing how big the character is.

## Designed not to cry wolf

A fault-finder has two ways to be useless, and they pull in opposite
directions: miss real faults, or invent ones that are not there. The second is
the one that actually kills it — an agent told about forty problems after every
render stops reading the report.

So every check is tested twice: once on material with the fault built in, which
it must catch, and once on material without it, which it must pass. A clean
render produces **no findings at all**.

The same concern shaped `check_holes`. Its first version emitted one finding per
enclosed gap, and a single noisy frame produced **5,658 findings** that buried
everything else. It now reports one finding per frame — *"184 enclosed gap(s),
largest 63px"* — and notes that many small gaps usually mean per-pixel noise
rather than a torn surface.

## What it cannot do

These are measurements, not taste.

- It can tell you the music's tempo disagrees with the cutting rate and that
  its brightness disagrees with the palette. It **cannot** tell you the music
  is wrong for the scene. Deliberate contrast trips the same check, which is
  why those are notes rather than errors.
- It can tell you a voice is unnaturally monotone by measuring pitch variance
  against the range human speech occupies. It cannot tell you the performance
  is bad.
- `check_light_direction` is a proxy. For a convex, evenly-coloured object the
  brightest part faces the light, so the offset between its brightness-weighted
  centroid and its geometric centroid points roughly toward the light. That is
  unreliable for flat or strongly textured objects. It catches the fault it is
  meant to catch — one object lit from the wrong side — and should not be
  trusted beyond that.

Every threshold is a module constant, visible at the top of the file and
overridable per call.

## See also

- `python3 tests/test_critic.py` — 55 assertions, each check tested on both
  broken and clean material.
- [`CONSTRAIN.md`](CONSTRAIN.md) — the physics checks delegate here.
- [`SDF.md`](SDF.md) — what torn surfaces look like and why.
