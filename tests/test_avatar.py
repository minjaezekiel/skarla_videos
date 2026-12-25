# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the consented avatar pipeline.

The selection algorithm is tested against a synthetic take whose geometry is
known exactly -- a mouth that sweeps from closed to wide open and back -- so
the planner's choices can be checked against the answer rather than against
its own output. Rows are built in the analyser's own JSON shape, so
`measure_frame` is exercised too.

Run: python3 tests/test_avatar.py
"""
import os, sys, tempfile, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import avatar as AV
from skarla.voice import VISEME_OPEN

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def row(i, open_frac, wide_frac, eye_frac=1.0, cx=0.5, cy=0.6,
        bw=0.20, bh=0.26, roll=0.0, face=True):
    """One analyser row with exactly the geometry we ask for."""
    if not face:
        return {"index": i, "time": i / 30.0, "width": 640, "height": 480, "faces": []}
    oy = open_frac * bh / 2
    ox = wide_frac * bw / 2
    ey = eye_frac * bh * 0.06
    return {"index": i, "time": i / 30.0, "width": 640, "height": 480, "faces": [{
        "bbox": [cx - bw / 2, cy - bh / 2, bw, bh], "confidence": 1.0,
        "roll": roll, "yaw": 0.0, "pitch": 0.0,
        "landmarks": {
            "innerLips": [[cx, cy - oy], [cx, cy + oy]],
            "outerLips": [[cx - ox, cy], [cx + ox, cy]],
            "leftEye": [[cx - 0.05, cy + 0.08 - ey], [cx - 0.05, cy + 0.08 + ey]],
            "rightEye": [[cx + 0.05, cy + 0.08 - ey], [cx + 0.05, cy + 0.08 + ey]],
        }}]}


def sweep_perf(n=40, blink_at=(12, 13, 14)):
    """A take whose mouth opens from shut to wide and closes again."""
    rows = []
    for i in range(n):
        u = i / (n - 1)
        o = math.sin(u * math.pi)                  # 0 -> 1 -> 0
        w = 0.25 + 0.6 * o
        e = 0.08 if i in blink_at else 1.0
        rows.append(row(i, o * 0.55, w, e))
    return AV.Performance.from_rows(rows, fps=30.0)


print("\nmeasuring a frame")
f = AV.measure_frame(row(0, 0.5, 0.8))
check("a face is found", f.ok)
check("mouth openness is relative to the face box",
      abs(f.open_raw - 0.5) < 1e-5, f"{f.open_raw:.5f}")
check("mouth width is relative to the face box",
      abs(f.wide_raw - 0.8) < 1e-5, f"{f.wide_raw:.5f}")
big = AV.measure_frame(row(0, 0.5, 0.8, bw=0.40, bh=0.52))
check("leaning toward the camera does not read as opening your mouth",
      abs(big.open_raw - f.open_raw) < 1e-5,
      f"{big.open_raw:.5f} vs {f.open_raw:.5f}")
check("a frame with no face is marked unusable", not AV.measure_frame(row(1, 0, 0, face=False)).ok)
check("the face box is carried through", abs(f.bbox[2] - 0.20) < 1e-6)
check("the centre is the middle of the box",
      abs(f.centre[0] - 0.5) < 1e-6 and abs(f.centre[1] - 0.6) < 1e-6)
multi = AV.measure_frame({"index": 0, "time": 0, "width": 9, "height": 9, "faces": [
    row(0, 0.2, 0.4, bw=0.1, bh=0.1)["faces"][0],
    row(0, 0.9, 0.9, bw=0.5, bh=0.5)["faces"][0]]})
check("the largest face wins when several are present", abs(multi.bbox[2] - 0.5) < 1e-6)

print("\nperson-relative rescaling")
check("a constant signal maps to the middle, not to a divide by zero",
      np.allclose(AV._rescale(np.full(20, 7.0, np.float32)), 0.5))
r = AV._rescale(np.linspace(0, 1, 101, dtype=np.float32))
check("rescale spans 0..1", abs(r.min()) < 1e-6 and abs(r.max() - 1) < 1e-6)
check("rescale is monotone", bool(np.all(np.diff(r) >= -1e-6)))
check("rescale clips the tails", float(AV._rescale(
    np.concatenate([np.linspace(0, 1, 100), [50.0]]).astype(np.float32))[-1]) == 1.0)

print("\nviseme classification")
check("a shut mouth is MBP", AV.classify(0.0, 0.48) == "MBP", AV.classify(0.0, 0.48))
check("a wide open mouth is AI", AV.classify(0.9, 0.76) == "AI", AV.classify(0.9, 0.76))
check("an open round mouth is O", AV.classify(0.7, 0.33) == "O", AV.classify(0.7, 0.33))
check("a small round mouth is U", AV.classify(0.3, 0.30) == "U", AV.classify(0.3, 0.30))
for v in VISEME_OPEN:
    got = AV.classify(VISEME_OPEN[v], AV.VISEME_WIDE[v])
    check(f"the exact target for {v} classifies as itself or a tie", got in VISEME_OPEN
          and abs(VISEME_OPEN[got] - VISEME_OPEN[v]) < 0.12, f"got {got}")

print("\nthe performance")
perf = sweep_perf()
check("every frame is usable", len(perf.usable) == 40)
op = np.array([f.open_n for f in perf.usable])
check("normalised openness spans the range", op.min() < 0.05 and op.max() > 0.95,
      f"{op.min():.3f}..{op.max():.3f}")
check("blinks are detected", set(perf.blinks()) >= {12, 13, 14}, str(perf.blinks()))
check("open eyes are not flagged as blinks", 0 not in perf.blinks())
check("the atlas covers several visemes",
      sum(1 for v in perf.atlas().values() if v) >= 4, str(perf.coverage()["per_viseme"]))
cov = perf.coverage()
check("coverage counts usable frames", cov["usable"] == 40)
check("coverage reports a healthy take", "coverage looks good" in cov["notes"]
      or not any("barely varies" in n for n in cov["notes"]), str(cov["notes"]))

still = AV.Performance.from_rows([row(i, 0.30, 0.5) for i in range(30)])
check("a still take is called out",
      any("barely varies" in n for n in still.coverage()["notes"]),
      str(still.coverage()["notes"]))
noblink = AV.Performance.from_rows([row(i, 0.2 + 0.4 * (i % 7) / 6, 0.5) for i in range(30)])
check("a take with no blinks is called out",
      any("blink" in n for n in noblink.coverage()["notes"]))
empty = AV.Performance.from_rows([row(i, 0, 0, face=False) for i in range(5)])
check("a take with no face reports no usable frames", empty.summary()["usable"] == 0)
check("coverage survives a take with no face", empty.coverage()["usable"] == 0)

print("\nblink schedule")
bs = AV.blink_schedule(60.0, 30.0, per_minute=17, seed=1)
check("the schedule is one value per frame", len(bs) == 1800)
check("values stay in 0..1", bs.min() >= 0 and bs.max() <= 1.0)
closed = int((bs < 0.2).sum())
check("blinks are actually scheduled", closed > 5, f"{closed} closed frames")
check("mostly open", float((bs > 0.9).mean()) > 0.85, f"{(bs>0.9).mean():.3f}")
check("the schedule is deterministic for a seed",
      np.array_equal(bs, AV.blink_schedule(60.0, 30.0, per_minute=17, seed=1)))
check("a different seed gives different blinks",
      not np.array_equal(bs, AV.blink_schedule(60.0, 30.0, per_minute=17, seed=2)))
fast = AV.blink_schedule(60.0, 30.0, per_minute=40, seed=1)
check("a higher rate blinks more often", int((fast < 0.2).sum()) > closed)


class FakeNarr:
    """A narration stand-in: speech synthesis is not what is under test here."""
    def __init__(self, seq, dur):
        self.seq, self.duration = seq, dur
    def viseme_at(self, t):
        i = min(int(t / self.duration * len(self.seq)), len(self.seq) - 1)
        return self.seq[i]


print("\ntargets from a narration")
narr = FakeNarr(["MBP", "AI", "O", "MBP", "E", "AI"], 2.0)
tg = AV.targets_from_narration(narr, 30.0, seed=0)
check("one target per output frame", len(tg["open"]) == 60 and len(tg["eye"]) == 60)
check("targets stay in range", tg["open"].min() >= 0 and tg["open"].max() <= 1)
check("openness follows the visemes", tg["open"][5] < tg["open"][15],
      f"MBP {tg['open'][5]:.2f} vs AI {tg['open'][15]:.2f}")
check("width follows the visemes too", tg["wide"][45] > tg["wide"][35],
      f"E {tg['wide'][45]:.2f} vs MBP {tg['wide'][35]:.2f}")
jumps = np.abs(np.diff(tg["open"])).max()
raw = max(abs(VISEME_OPEN["AI"] - VISEME_OPEN["MBP"]), 0)
check("lips are given mass: no instant snap between shapes", jumps < raw * 0.9,
      f"max step {jumps:.3f} vs raw {raw:.3f}")
check("blinks can be turned off",
      float(AV.targets_from_narration(narr, 30.0, blinks=False)["eye"].min()) == 1.0)

print("\nframe selection")
tgt = {"open": np.linspace(0, 1, 30, dtype=np.float32),
       "wide": np.full(30, 0.5, np.float32), "eye": np.ones(30, np.float32)}
chosen = AV.plan(perf, tgt)
check("one source frame per output frame", len(chosen) == 30)
valid = {f.index for f in perf.usable}
check("every chosen frame exists in the take", all(c in valid for c in chosen))
by_index = {f.index: f for f in perf.usable}
got = np.array([by_index[c].open_n for c in chosen])
corr = float(np.corrcoef(got, tgt["open"])[0, 1])
check("the chosen mouths track the requested mouths", corr > 0.9, f"r={corr:.3f}")
rep = AV.plan_report(perf, chosen)
check("the plan prefers runs of real footage over isolated frames",
      rep["mean_run_frames"] > 1.5, str(rep))
check("plan_report counts frames", rep["output_frames"] == 30)

flat = {"open": np.full(24, 0.5, np.float32), "wide": np.full(24, 0.5, np.float32),
        "eye": np.ones(24, np.float32)}
frep = AV.plan_report(perf, AV.plan(perf, flat))
check("a constant target produces very few cuts", frep["cuts"] <= 3, str(frep))
check("holding a frame is not counted as a cut",
      AV.plan_report(perf, [5, 5, 5, 5])["cuts"] == 0)
check("a jump is counted as a cut", AV.plan_report(perf, [5, 6, 20, 21])["cuts"] == 1)
check("consecutive frames are one run",
      AV.plan_report(perf, [1, 2, 3, 4])["runs"] == 1)

blinky = {"open": np.full(30, 0.5, np.float32), "wide": np.full(30, 0.5, np.float32),
          "eye": np.ones(30, np.float32)}
blinky["eye"][14:17] = 0.05
picked = AV.plan(perf, blinky, eye_weight=4.0)
check("a scheduled blink reaches for the take's own blink frames",
      any(p in (12, 13, 14) for p in picked[13:19]), str(picked[12:20]))
check("the eyes stay open the rest of the time",
      not any(p in (12, 13, 14) for p in picked[:10]), str(picked[:10]))
try:
    AV.plan(AV.Performance.from_rows([row(0, 0, 0, face=False)]), tgt); ok = False
except ValueError:
    ok = True
check("planning an empty take is refused, not guessed", ok)

print("\ncompositing")
with tempfile.TemporaryDirectory() as td:
    paths = {}
    for i in range(40):
        p = os.path.join(td, f"f{i:03d}.png")
        Image.new("RGB", (64, 48), (i * 6 % 256, 80, 160)).save(p)
        paths[i] = p
    perf.images = paths
    av = AV.Avatar(perf, stabilise=False, crossfade=0)
    frames = av.frames_for([0, 1, 2, 3])
    check("one output image per planned frame", len(frames) == 4)
    check("output keeps the source size", frames[0].size == (64, 48))
    check("different source frames give different pictures",
          np.asarray(frames[0]).mean() != np.asarray(frames[3]).mean())

    moved = AV.Performance.from_rows(
        [row(i, 0.3, 0.5, cx=0.5 + 0.08 * (i % 2)) for i in range(6)], fps=30)
    moved.images = {i: paths[i] for i in range(6)}
    off = AV.Avatar(moved, stabilise=True, crossfade=0)
    ref = (float(np.median([f.centre[0] for f in moved.usable])),
           float(np.median([f.centre[1] for f in moved.usable])))
    shifted = off._place(moved.usable[0], Image.new("RGB", (64, 48), "white"), ref)
    check("stabilisation shifts a frame whose face is off the reference",
          np.asarray(shifted).mean() < 255.0)
    steady = off._place(moved.usable[0], Image.new("RGB", (64, 48), "white"),
                        moved.usable[0].centre)
    check("a frame already on the reference is left untouched",
          np.asarray(steady).mean() == 255.0)

    sc = AV.Avatar(perf, stabilise=False, crossfade=0).scene(narr, fps=20)
    check("the scene runs for the narration's length",
          abs(sc.duration - len(sc.plan) / 20) < 1e-6, f"{sc.duration}")
    check("the scene carries its plan", len(sc.plan) == sc.frame_count)
    check("the scene renders", sc.render_frame(0).size == (64, 48))
    check("the scene keeps a reference to the narration", sc.narration is narr)
    check("frames change over the scene",
          not np.array_equal(np.asarray(sc.render_frame(0)),
                             np.asarray(sc.render_frame(sc.frame_count - 1))))

print("\nthe analyser helper")
check("the face analyser compiles and caches", AV._face_binary() is not None)
check("a take with no usable frames is summarised, not crashed",
      "note" in AV.Performance.from_rows([row(0, 0, 0, face=False)]).summary())
try:
    AV.Performance.from_rows([row(0, 0.3, 0.5)]).image(0); ok = False
except KeyError:
    ok = True
check("a missing frame image raises KeyError rather than returning nothing", ok)

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
