# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the timeline -- the sequencer that turns shots into a cut.

A timeline is where the faults stop being per-frame and start being structural.
Every individual frame of a botched edit can be perfect: the gap between two
shots is not a bad pixel, it is a missing second. So the properties under test
here are about the *edit*, not the picture:

  * `at(t)` stays a pure function of time, so any frame can be rendered alone,
    out of order, or twice, and nothing drifts;
  * a transition overlaps the shot it is leaving, which is the arithmetic
    everyone gets wrong by one shot-length;
  * `probe()` finds the structural faults before anything is rendered;
  * the duck follows the voice and nothing else -- not the bed's start time,
    not its own loudness, and not a voice that is not there.

Everything is synthesised in-process, so no file outside the repository is
touched and no encoder needs to exist.

Run: python3 tests/test_timeline.py
"""
import os, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import audio, timeline
from skarla.anim import Scene

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

TMP = tempfile.mkdtemp(prefix="skarla-tl-")
SR = 44100
W, H, FPS = 48, 32, 24


def flat(rgb, duration=2.0, fps=FPS):
    """A scene of one unchanging colour: easy to identify in a blend."""
    s = Scene(width=W, height=H, fps=fps, duration=duration, ss=1)
    @s.draw
    def _(c, t, i):
        c.clear(rgb)
    return s


def ramp(duration=2.0):
    """A scene whose colour encodes its own time, so holds and speed show up."""
    s = Scene(width=W, height=H, fps=FPS, duration=duration, ss=1)
    @s.draw
    def _(c, t, i):
        v = int(round(255 * min(t / max(duration, 1e-9), 1.0)))
        c.clear((v, v, v))
    return s


def mean_of(tl, t):
    return tl.at(t).mean(axis=(0, 1))


print("construction")
tl = timeline.Timeline(width=W, height=H, fps=FPS)
a = tl.cut(flat((255, 0, 0)), 2.0, name="a")
b = tl.cut(flat((0, 0, 255)), 2.0, name="b")
check("cut() appends in order", [s.name for s in tl.shots] == ["a", "b"])
check("the second shot starts where the first ends", abs(b.start - a.end) < 1e-9)
check("duration is the end of the last shot", abs(tl.duration - 4.0) < 1e-9)
check("frame_count follows duration and fps", tl.frame_count == 96)
check("len() counts shots", len(tl) == 2)
check("repr names the size and the shot count",
      "48x32" in repr(tl) and "2 shots" in repr(tl))
check("a timeline with nothing in it has no duration",
      timeline.Timeline(width=W, height=H, fps=FPS).duration == 0.0)
check("and no frames",
      timeline.Timeline(width=W, height=H, fps=FPS).frame_count == 0)

print("\nwhat is on screen when")
check("the first shot covers its own span", tl.active(0.5) == [a])
check("the second covers its own span", tl.active(2.5) == [b])
check("the boundary belongs to the incoming shot", tl.active(2.0) == [b])
check("nothing is active past the end", tl.active(9.0) == [])
check("red shot renders red", mean_of(tl, 0.5)[0] > 0.9 and mean_of(tl, 0.5)[2] < 0.1)
check("blue shot renders blue", mean_of(tl, 2.5)[2] > 0.9 and mean_of(tl, 2.5)[0] < 0.1)

print("\nat(t) is a pure function of time")
first = tl.at(1.0).copy()
_ = [tl.at(x) for x in (3.9, 0.1, 2.2, 0.0)]      # wander about
check("the same instant renders identically out of order",
      np.array_equal(tl.at(1.0), first))
for _ in tl.frames():
    pass
check("and again after the whole timeline has been rendered",
      np.array_equal(tl.at(1.0), first))
check("sub-frame instants are distinct from frame boundaries",
      not np.array_equal(tl.at(2.0), tl.at(1.999)))
check("render_frame agrees with at() at the same instant",
      np.abs(np.asarray(tl.render_frame(12), np.float64) / 255.0
             - tl.at(12 / FPS)).max() < 1.1 / 255.0)
check("frames() yields exactly frame_count images",
      sum(1 for _ in tl.frames()) == tl.frame_count)
check("frames() can render a slice", sum(1 for _ in tl.frames(10, 20)) == 10)

print("\ntransitions overlap the outgoing shot")
t2 = timeline.Timeline(width=W, height=H, fps=FPS)
t2.cut(flat((255, 0, 0)), 2.0, name="first")
mid = t2.add(flat((0, 0, 255)), 2.0, transition="dissolve", over=1.0, name="mid")
check("a transition pulls the incoming shot back over the outgoing one",
      abs(mid.start - 1.0) < 1e-9, f"start {mid.start}")
check("so the cut is shorter than the sum of its shots",
      abs(t2.duration - 3.0) < 1e-9, f"{t2.duration}")
check("both shots are live during the overlap", len(t2.active(1.5)) == 2)
check("a zero-length transition behaves as a cut",
      timeline.Timeline(width=W, height=H, fps=FPS).add(
          flat((1, 2, 3)), 1.0, transition="dissolve", over=0.0).start == 0.0)
before, half, after = mean_of(t2, 1.01), mean_of(t2, 1.5), mean_of(t2, 1.99)
check("the dissolve starts on the outgoing colour", before[0] > before[2])
check("passes through a mixture", 0.2 < half[0] < 0.8 and 0.2 < half[2] < 0.8)
check("and ends on the incoming one", after[2] > after[0])
check("the blend is monotonic across the overlap",
      before[2] < half[2] < after[2], f"{before[2]} {half[2]} {after[2]}")
check("every named transition is callable or an explicit cut",
      all(v is None or callable(v) for v in timeline.TRANSITIONS.values()))
try:
    timeline.Timeline(width=W, height=H, fps=FPS).add(
        flat((1, 1, 1)), 1.0, transition="swoosh")
    check("an unknown transition raises", False, "no error")
except (ValueError, KeyError) as e:
    check("an unknown transition raises", "swoosh" in str(e), str(e))

print("\nfade and wipe")
for kind in ("fade", "wipe", "slide"):
    t3 = timeline.Timeline(width=W, height=H, fps=FPS)
    t3.cut(flat((255, 0, 0)), 1.5)
    t3.add(flat((0, 0, 255)), 1.5, transition=kind, over=0.6)
    s, e = mean_of(t3, 0.95), mean_of(t3, 1.45)
    check(f"{kind} begins on the outgoing shot", s[0] > s[2], f"{s}")
    check(f"{kind} ends on the incoming shot", e[2] > e[0], f"{e}")
t4 = timeline.Timeline(width=W, height=H, fps=FPS)
t4.cut(flat((255, 255, 255)), 1.0)
t4.add(flat((255, 255, 255)), 1.0, transition="fade", over=0.5)
check("a fade dips through black even between identical shots",
      mean_of(t4, 0.75).mean() < 0.05, f"{mean_of(t4, 0.75).mean()}")
check("and is back to full by the end of the transition",
      mean_of(t4, 0.99).mean() > 0.9, f"{mean_of(t4, 0.99).mean()}")

print("\nsources a timeline accepts")
plain = timeline.Timeline(width=W, height=H, fps=FPS)
plain.cut(lambda t: np.full((H, W, 3), 0.5), 1.0, name="callable")
check("a bare callable of time is a source",
      abs(plain.at(0.5).mean() - 0.5) < 1e-6)
arr = np.zeros((H, W, 3)); arr[..., 1] = 1.0
plain.cut(arr, 1.0, name="still")
check("a single array is a still that holds",
      plain.at(1.5)[..., 1].mean() > 0.99)
seq = [np.full((H, W, 3), v / 4.0) for v in range(5)]
plain.cut(seq, 1.0, name="frames")
check("a list of frames is a source",
      plain.at(2.0).mean() < plain.at(2.9).mean())
check("a shot at a different size is fitted to the timeline",
      plain.at(0.5).shape == (H, W, 3))
small = timeline.Timeline(width=W, height=H, fps=FPS)
small.cut(flat((10, 200, 10), duration=1.0, fps=12), 1.0)
check("a scene at another fps still renders", small.at(0.5).shape == (H, W, 3))

print("\nholds, offsets and speed")
hold = timeline.Timeline(width=W, height=H, fps=FPS)
hold.cut(ramp(1.0), 2.0, name="overrun")
check("a shot longer than its source holds on the last frame",
      abs(hold.at(1.2).mean() - hold.at(1.9).mean()) < 1e-6)
off = timeline.Timeline(width=W, height=H, fps=FPS)
off.cut(ramp(2.0), 1.0, offset=1.0, name="offset")
check("offset starts the source part-way in", off.at(0.0).mean() > 0.45)
fast = timeline.Timeline(width=W, height=H, fps=FPS)
fast.cut(ramp(2.0), 1.0, speed=2.0, name="fast")
check("speed 2 covers the source in half the time",
      fast.at(0.99).mean() > 0.9, f"{fast.at(0.99).mean()}")
check("speed is visible against the same source at speed 1",
      fast.at(0.5).mean() > timeline.Timeline(
          width=W, height=H, fps=FPS).cut(ramp(2.0), 1.0).at(0.5).mean())

print("\nopacity and tracks")
lay = timeline.Timeline(width=W, height=H, fps=FPS, bg=(0, 0, 0))
lay.cut(flat((0, 0, 0)), 1.0, name="base")
lay.add(flat((255, 255, 255)), 1.0, track=1, opacity=0.5, name="over")
check("a half-opaque shot on a higher track blends with what is under it",
      0.4 < lay.at(0.5).mean() < 0.6, f"{lay.at(0.5).mean()}")
check("tracks are listed in probe", lay.probe()["tracks"] == [0, 1])
check("end_of() can be asked about one track",
      abs(lay.end_of(track=1) - 1.0) < 1e-9)
check("the background shows where no shot covers",
      timeline.Timeline(width=W, height=H, fps=FPS, bg=(255, 0, 0))
      .at(0.0)[..., 0].mean() > 0.99)

print("\nmarkers")
mk = timeline.Timeline(width=W, height=H, fps=FPS)
mk.cut(flat((1, 1, 1)), 2.0)
mk.mark(1.5, "beat"); mk.mark(0.5, "in")
check("markers are kept in time order", [m.label for m in mk.markers] == ["in", "beat"])
check("markers appear in the edl", "beat" in mk.edl())

print("\nprobe finds what a frame-by-frame review cannot")
good = timeline.Timeline(width=W, height=H, fps=FPS)
good.cut(flat((1, 1, 1)), 1.0); good.cut(flat((2, 2, 2)), 1.0)
check("a sound edit reports ok", good.probe()["ok"], good.probe()["issues"])
check("and lists no issues", good.probe()["issues"] == [])

gap = timeline.Timeline(width=W, height=H, fps=FPS)
gap.cut(flat((1, 1, 1)), 1.0)
gap.add(flat((2, 2, 2)), 1.0, at=2.0)
check("a gap is reported", any("gap" in s for s in gap.probe()["issues"]),
      gap.probe()["issues"])
check("a gap makes the edit not ok", not gap.probe()["ok"])

lap = timeline.Timeline(width=W, height=H, fps=FPS)
lap.cut(flat((1, 1, 1)), 2.0)
lap.add(flat((2, 2, 2)), 2.0, at=1.0)
check("an overlap with no transition is reported",
      any("overlap" in s for s in lap.probe()["issues"]), lap.probe()["issues"])
ok_lap = timeline.Timeline(width=W, height=H, fps=FPS)
ok_lap.cut(flat((1, 1, 1)), 2.0)
ok_lap.add(flat((2, 2, 2)), 2.0, transition="dissolve", over=1.0)
check("an overlap that is a transition is not reported",
      not any("overlap" in s for s in ok_lap.probe()["issues"]),
      ok_lap.probe()["issues"])

over = timeline.Timeline(width=W, height=H, fps=FPS)
over.cut(ramp(1.0), 3.0, name="overrun")
check("a shot that outruns its source is reported",
      any("only 1.00s long" in s for s in over.probe()["issues"]),
      over.probe()["issues"])
check("and the message names the shot", any("overrun" in s
      for s in over.probe()["issues"]))
within = timeline.Timeline(width=W, height=H, fps=FPS)
within.cut(ramp(3.0), 1.0, name="short enough")
check("a shot within its source is not reported",
      not any("only" in s for s in within.probe()["issues"]),
      within.probe()["issues"])

longt = timeline.Timeline(width=W, height=H, fps=FPS)
longt.cut(flat((1, 1, 1)), 2.0)
longt.add(flat((2, 2, 2)), 0.5, transition="dissolve", over=1.5)
check("a transition longer than its shot is reported",
      any("transition but is only" in s for s in longt.probe()["issues"]),
      longt.probe()["issues"])

late = timeline.Timeline(width=W, height=H, fps=FPS)
late.cut(flat((1, 1, 1)), 1.0)
late.sound(audio.sine(440, 3.0), at=0.0, name="tail")
check("sound running past the picture is reported",
      any("past the picture" in s for s in late.probe()["issues"]),
      late.probe()["issues"])
check("the message says by how much",
      any("2.00s past" in s for s in late.probe()["issues"]),
      late.probe()["issues"])
check("probe counts shots and sounds", late.probe()["shots"] == 1
      and late.probe()["sounds"] == 1)

print("\nthe edl is the shape of the edit in one glance")
txt = ok_lap.edl()
check("the edl states format and length", "48x32 @ 24fps" in txt)
check("the edl lists every shot", txt.count("\n") >= 2)
snd = timeline.Timeline(width=W, height=H, fps=FPS)
snd.cut(flat((1, 1, 1)), 2.0)
snd.sound(audio.sine(440, 1.0), at=0.5, gain=-6, track=1, duck=True, name="bed")
check("the edl shows a sound's placement and gain",
      "[0.50..1.50]" in snd.edl() and "-6dB" in snd.edl(), snd.edl())
check("and how far it ducks", "duck 0.75" in snd.edl(), snd.edl())

print("\nthe mix")
m = snd.mix(SR)
check("the mix is as long as the timeline",
      abs(m.duration - snd.duration) < 0.01, f"{m.duration}")
check("the mix never clips", np.abs(np.asarray(m.s)).max() <= 1.0)
check("an empty timeline still mixes to silence",
      float(np.abs(np.asarray(
          timeline.Timeline(width=W, height=H, fps=FPS).mix(SR).s)).max()) == 0.0)
quiet = timeline.Timeline(width=W, height=H, fps=FPS)
quiet.cut(flat((1, 1, 1)), 1.0)
quiet.sound(audio.sine(440, 0.5), at=0.0, gain=-20)
check("gain is in decibels",
      abs(float(np.abs(np.asarray(quiet.mix(SR).s)).max()) - 0.1) < 0.01,
      f"{float(np.abs(np.asarray(quiet.mix(SR).s)).max())}")
fade = timeline.Timeline(width=W, height=H, fps=FPS)
fade.cut(flat((1, 1, 1)), 2.0)
fade.sound(audio.sine(440, 2.0), at=0.0, fade_in=0.5, fade_out=0.5)
fx = np.asarray(fade.mix(SR).s, np.float64)[:, 0]
check("a fade in starts from nothing", abs(fx[0]) < 1e-6)
check("a fade out ends at nothing", abs(fx[-1]) < 1e-3, f"{fx[-1]}")
check("and the middle is left alone",
      abs(np.abs(fx[int(0.9 * SR):int(1.1 * SR)]).max() - 1.0) < 0.02)
loud = timeline.Timeline(width=W, height=H, fps=FPS)
loud.cut(flat((1, 1, 1)), 1.0)
for _ in range(4):
    loud.sound(audio.sine(440, 1.0), at=0.0)
check("a mix that would clip is normalised, not wrapped",
      abs(float(np.abs(np.asarray(loud.mix(SR).s)).max()) - 1.0) < 1e-6)

print("\nducking follows the voice and nothing else")
def mono(tl):
    x = np.asarray(tl.mix(SR).s, np.float64)[:, 0]
    assert np.abs(x).max() <= 1.0 + 1e-9
    return x

def bed_only(voice_db, duck, bed_at=0.0, bed_dur=4.0, voice=True):
    """The bed's own contribution, by differencing against a voice-only mix.

    Measuring the summed mix would measure the voice, which is far louder than
    the bed and would hide the duck entirely.
    """
    def build(with_bed):
        t = timeline.Timeline(width=W, height=H, fps=FPS)
        t.cut(flat((1, 1, 1), duration=4.0), 4.0)
        if voice:
            t.sound(audio.sine(220, 1.5).db(voice_db), at=1.0, track=0)
        if with_bed:
            t.sound(audio.sine(110, bed_dur), at=bed_at, track=1,
                    gain=-14.0, duck=duck)
        return mono(t)
    return build(True) - build(False)

def rms(x, a, b):
    return float(np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2)))

under_off = rms(bed_only(-6.0, False), 1.4, 2.1)
under_on = rms(bed_only(-6.0, True), 1.4, 2.1)
after_off = rms(bed_only(-6.0, False), 3.2, 3.9)
after_on = rms(bed_only(-6.0, True), 3.2, 3.9)
check("the bed is pulled down under the voice",
      abs(under_on / under_off - (1 - timeline.DUCK_DEPTH)) < 0.02,
      f"{under_on / under_off:.3f}")
check("and comes back up after the voice stops",
      abs(after_on / after_off - 1.0) < 0.02, f"{after_on / after_off:.3f}")
check("with no voice on the lead track, ducking changes nothing at all",
      float(np.abs(bed_only(0.0, True, voice=False)
                   - bed_only(0.0, False, voice=False)).max()) == 0.0)
quiet_r = (rms(bed_only(-60.0, True), 1.4, 2.1)
           / rms(bed_only(-60.0, False), 1.4, 2.1))
check("a near-silent voice barely ducks at all", quiet_r > 0.98, f"{quiet_r:.3f}")
levels = [rms(bed_only(db, True), 1.4, 2.1) / rms(bed_only(db, False), 1.4, 2.1)
          for db in (-6.0, -20.0, -30.0, -40.0, -60.0)]
check("the duck deepens as the voice gets louder",
      all(x < y + 1e-6 for x, y in zip(levels, levels[1:])),
      " ".join(f"{x:.2f}" for x in levels))
check("a loud voice cannot duck past DUCK_DEPTH", min(levels) >= 1 - timeline.DUCK_DEPTH - 1e-6)
starts = [rms(bed_only(-6.0, True, bed_at=s, bed_dur=3.0), 1.4, 2.1)
          / rms(bed_only(-6.0, False, bed_at=s, bed_dur=3.0), 1.4, 2.1)
          for s in (0.0, 0.5, 1.0)]
check("the duck does not depend on when the bed starts",
      max(starts) - min(starts) < 0.01, " ".join(f"{x:.3f}" for x in starts))
for want in (0.5, 0.25):
    got = rms(bed_only(-6.0, want), 1.4, 2.1) / under_off
    check(f"duck={want} drops the bed to {1 - want:.0%}",
          abs(got - (1 - want)) < 0.02, f"{got:.3f}")
check("duck=False leaves the bed alone",
      abs(rms(bed_only(-6.0, False), 1.4, 2.1) / under_off - 1.0) < 1e-9)
def lead_marked(duck):
    t = timeline.Timeline(width=W, height=H, fps=FPS)
    t.cut(flat((1, 1, 1), duration=2.0), 2.0)
    t.sound(audio.sine(220, 1.5).db(-6), at=0.0, track=0, duck=duck)
    return mono(t)
check("a clip on the lead track does not duck itself",
      float(np.abs(lead_marked(True) - lead_marked(False)).max()) == 0.0)
check("duck_depth maps False, True and ratios",
      (timeline.duck_depth(False), timeline.duck_depth(True),
       timeline.duck_depth(0.5)) == (0.0, timeline.DUCK_DEPTH, 0.5))
check("duck_depth clamps out-of-range values",
      timeline.duck_depth(5.0) == 1.0 and timeline.duck_depth(-1.0) == 0.0)

print("\nwriting")
out = os.path.join(TMP, "cut.gif")
res = snd.write(out, fps=12)
check("write() returns the file it wrote", res["file"] == out)
check("the picture is on disk", os.path.getsize(out) > 0)
check("the frame count matches the timeline", res["frames"] == snd.frame_count)
check("the mix is written beside it", os.path.exists(res["audio"]))
check("and is a RIFF/WAVE file",
      open(res["audio"], "rb").read(4) == b"RIFF")
silent = timeline.Timeline(width=W, height=H, fps=FPS)
silent.cut(flat((1, 1, 1)), 0.5)
check("a timeline with no sound writes no wav",
      "audio" not in silent.write(os.path.join(TMP, "mute.gif")))
try:
    timeline.Timeline(width=W, height=H, fps=FPS).write(
        os.path.join(TMP, "empty.gif"))
    check("writing an empty timeline raises", False, "no error")
except ValueError as e:
    check("writing an empty timeline raises", "no shots" in str(e), str(e))

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
