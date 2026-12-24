# Voice, narration and likeness

How skarla handles speech: measure a real delivery, fit synthesis to it, and get
timings precise enough to cut picture against. Same principle as the picture
side — measure rather than guess.

---

## Getting a reference

From a recording, or straight out of footage (no ffmpeg needed on macOS):

```python
from skarla import voiceprint as VP

clip = VP.extract_audio("interview.mp4", "out/ref.wav", start=12.0, duration=20.0)
profile = VP.profile(clip)
print(VP.format_profile(profile))
```

```
duration        20.0s @ 44100 Hz
pitch           median 109.4 Hz (low), p10-p90 92.3-131.1 Hz, range 2.78 semitones
cadence         3.11 segments/s, 4 pauses averaging 0.31s, voiced 0.834
timbre          centroid 1670.9 Hz, 85% rolloff 3359.2 Hz, peaks [279.9, 387.6, 1162.8]
level           -14.76 LUFS, peak -1.47 dBFS
```

Pitch is tracked by autocorrelation with octave-error correction and median
filtering — without that, tracker spikes inflate every range statistic and make
the measurement useless for fitting.

---

## Reproducing a delivery

Prosody controls cannot move a voice outside its own register, so the base voice
is chosen by measurement **first**, then fine-tuned:

```python
res = VP.clone_delivery(profile, "An entirely different sentence.", lang="en_GB")
best = res["best"]
best["clip"].save("out/matched.wav")
```

```
  Flo (English (UK))   err 0.088  ->  pitch 109.4 Hz  range 2.37 st  rate 3.11/s
        saturated: pitch floor: this voice cannot go lower
  Daniel               err 1.143  ->  pitch 148.0 Hz  range 2.45 st  rate 3.73/s
```

Target was 109.4 Hz at 3.11 segments/s; the fit reached 109.4 Hz at 3.11/s.

When a control is pinned at its limit it says so rather than hiding it — the
same honesty rule as the picture grade, where a mismatch that post cannot fix is
reported as a scene problem instead.

Under the hood this drives the engine's embedded prosody commands — `[[pbas n]]`
pitch base, `[[pmod n]]` modulation, `[[rate n]]` words per minute — in a
measure-correct-repeat loop with a decaying step.

---

## Narration modes

```python
from skarla import voice as V

n = V.narrate("Welcome aboard. The sea is calm today.", voice="Daniel",
              mode="natural", prosody=best["params"])
```

| mode | delivery | timings | use for |
|---|---|---|---|
| `natural` (default) | one continuous utterance, intonation carries across the phrase | derived from the audio, ±~100ms | anything anyone listens to |
| `exact` | each word synthesised separately | exact by construction | frame-accurate cuts where sound matters less |

The same line: **4.21s natural vs 6.75s exact**. Exact mode inserts a fixed gap
between every word, which is what makes it sound robotic.

Natural-mode timings come from splitting the audio at real silences and dividing
each stretch between its words by syllable count. Relative word durations
correlate ~0.66 with the exact-mode ground truth — good enough for captions and
lip sync, not good enough to claim it is forced alignment.

---

## What you get from a narration

```python
n.words                 # [{'word': 'Welcome', 'start': 0.0, 'end': 0.42}, ...]
n.captions(max_chars=42)
n.word_at(1.3)
n.spoken_so_far(1.3)
n.mouth_open_at(1.3)    # 0..1 jaw opening, for lip sync
n.viseme_at(1.3)        # 'AI' 'O' 'U' 'E' 'MBP' 'FV' 'L' 'WQ' 'etc' 'rest'
```

Because the timings exist, picture can be cut to the voice rather than guessed
against it — captions, beat cuts and mouth shapes all read from the same source.

---

## Measuring the result

Never ship audio you only listened to once:

```python
from skarla.inspect import probe_audio, format_probe_audio, audio_sheet
print(format_probe_audio(probe_audio(n.clip)))
audio_sheet(n.clip, "narration", narration=n).save("out/audio_sheet.png")
```

Reports LUFS, true peak, crest factor, clipping, DC offset and silence, each
with a concrete correction (`loudness -11.9 LUFS is +4.1 from the -16.0 target;
apply .db(-4.1)`). The contact sheet pairs a waveform with a log-frequency
spectrogram.

---

## Actually cloning your own voice

skarla **measures** voices; it does not clone them. The consented route to your
real voice on macOS is **Personal Voice**:

> System Settings → Accessibility → Personal Voice → Create a Personal Voice

You record ~150 phrases, the model is trained and stays on your device. It then
appears to `say` like any other voice, so it works with `narrate`,
`clone_delivery` and all the timing machinery with no code changes:

```python
V.narrate("Hello, this is me.", voice="My Personal Voice", mode="natural")
```

That is the honest local path: your voice, your consent, no data leaving the
machine, no per-second API cost.

---

## Likeness and consent

Two different things, treated differently.

**Your own likeness, with your consent** — recording yourself, measuring your
voice and delivery, generating narration in your manner, driving a character
with your timings: supported, and the tooling above is built for it.

**Someone else's likeness** — animating an identifiable person who has not
consented, especially so they appear to use or endorse a product, is a
fabricated endorsement. skarla will not ship tooling aimed at that, and I won't
build it. The nearest things that are fine:

- animate the **scene** around a subject (camera move, water, light, parallax)
  without synthesising their behaviour
- use a **synthetic character** that is not a real person
- use **your own** likeness, or footage of someone who has agreed

---

## Honest limits

| | status |
|---|---|
| measuring pitch, range, cadence, pauses, timbre | solid |
| matching an existing synthetic voice to a reference | works; validated by blind recovery |
| exact word timings | exact in `exact` mode, ±~100ms in `natural` |
| true voice cloning from a sample | **not here** — use Personal Voice, or a neural TTS |
| emotional delivery, emphasis, laughter | not modelled |
| multi-speaker separation in a recording | not implemented |
| phoneme-level forced alignment | not implemented; syllable-weighted estimate only |
