# SPDX-License-Identifier: AGPL-3.0-or-later
"""Consented avatar: your own recording in, your own frames out, re-timed.

You record yourself speaking for a minute. The tool measures that take -- your
voice, your head, the way your mouth moves -- and can then put *new* words in
it: a different script, a different length, the same person.

The important design decision is that this is **concatenative**. Nothing here
synthesises a face. Every output frame is a frame you actually shot, chosen
and re-timed so its mouth matches the new speech, with the cuts hidden by pose
matching and short crossfades. That is exactly the visual analogue of what the
voice layer already does: `voiceprint` does not fabricate your voice either,
it measures your delivery and fits the closest real voice to it.

Concatenation buys three things that generation does not:

  fidelity   the pixels are yours, so skin, hair, lighting and lens are right
             by construction, with no uncanny valley to climb out of
  cost       selecting frames is a dynamic program over a few hundred states.
             There is no model to run, no GPU, and a take renders in seconds
  honesty    the output can only show expressions you actually performed. It
             cannot make you say something with a face you never made

What it needs from you is coverage: a take where you speak a varied minute, so
the frame library contains a wide mouth, a rounded mouth, a closed mouth and a
few blinks. `Performance.coverage()` tells you what is missing.

## Likeness

This is for your own likeness, with your consent, and that is the only thing
it is for. The tool cannot verify consent, so the boundary is kept by what is
built rather than by a checkbox: there is deliberately no path here that takes
a photograph of someone else and makes them perform. See the likeness section
of VOICE.md.
"""
from __future__ import annotations
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .anim import Scene
from .voice import VISEMES, VISEME_OPEN

HERE = os.path.dirname(os.path.abspath(__file__))
FACE_SRC = os.path.join(HERE, "_face.swift")
CACHE = os.path.expanduser("~/.cache/skarla")

# How wide the mouth sits for each viseme, on the same 0..1 person-relative
# scale as `VISEME_OPEN`. "O" and "U" are rounded and narrow; "E" and "AI" are
# spread. Together the pair is enough to pick a frame.
VISEME_WIDE = {"rest": 0.50, "MBP": 0.48, "FV": 0.55, "L": 0.52, "E": 0.82,
               "etc": 0.60, "WQ": 0.34, "U": 0.30, "O": 0.33, "AI": 0.76}


# ---- running the analyser ---------------------------------------------------
def _face_binary() -> str | None:
    """Compile the Vision face helper once and cache it."""
    if not os.path.exists(FACE_SRC) or not shutil.which("swiftc"):
        return None
    out = os.path.join(CACHE, "face")
    try:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(FACE_SRC):
            return out
        os.makedirs(CACHE, exist_ok=True)
        r = subprocess.run(["swiftc", "-O", "-o", out, FACE_SRC],
                           capture_output=True, timeout=300)
        return out if r.returncode == 0 and os.path.exists(out) else None
    except Exception:
        return None


def run_face_analysis(source: str, stride=1) -> list[dict]:
    """Per-frame face landmarks for a video or a directory of frames."""
    binary = _face_binary()
    if binary is None:
        raise RuntimeError(
            "face analysis needs macOS with swiftc (the Vision framework). "
            "Supply rows yourself via Performance.from_rows() on other platforms.")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "face.jsonl")
        r = subprocess.run([binary, os.path.abspath(source), out, str(int(stride))],
                           capture_output=True, timeout=1800)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"face analysis failed: {r.stderr.decode()[:400]}")
        with open(out) as fh:
            return [json.loads(l) for l in fh if l.strip()]


# ---- measuring one frame ----------------------------------------------------
def _span(pts, axis):
    if not pts:
        return 0.0
    a = np.asarray(pts, np.float32)[:, axis]
    return float(a.max() - a.min())


@dataclass
class FaceFrame:
    """One analysed frame of the source take, in person-relative units."""
    index: int
    time: float
    ok: bool = False
    bbox: tuple = (0.0, 0.0, 0.0, 0.0)      # x, y, w, h normalised, origin bottom-left
    roll: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    open_raw: float = 0.0                    # inner-lip gap / face height
    wide_raw: float = 0.0                    # outer-lip span / face width
    eye_raw: float = 0.0                     # mean eye aperture / face height
    open_n: float = 0.0                      # the same, rescaled to this person
    wide_n: float = 0.5
    eye_n: float = 1.0
    viseme: str = "rest"
    path: str | None = None

    @property
    def centre(self):
        x, y, w, h = self.bbox
        return (x + w / 2, y + h / 2)


def measure_frame(row: dict, index=None) -> FaceFrame:
    """Turn one analyser row into geometry that does not depend on head distance.

    Everything is divided by the face box, so leaning toward the camera does
    not read as opening your mouth.
    """
    i = int(row.get("index", index or 0))
    t = float(row.get("time", i))
    faces = row.get("faces") or []
    if not faces:
        return FaceFrame(index=i, time=t, ok=False)
    f = max(faces, key=lambda d: d.get("bbox", [0, 0, 0, 0])[2])   # the largest
    bx, by, bw, bh = [float(v) for v in f["bbox"]]
    lm = f.get("landmarks") or {}
    inner, outer = lm.get("innerLips", []), lm.get("outerLips", [])
    le, re = lm.get("leftEye", []), lm.get("rightEye", [])
    bh = bh or 1e-6
    bw = bw or 1e-6
    return FaceFrame(
        index=i, time=t, ok=True, bbox=(bx, by, bw, bh),
        roll=float(f.get("roll", 0.0) or 0.0),
        yaw=float(f.get("yaw", 0.0) or 0.0),
        pitch=float(f.get("pitch", 0.0) or 0.0),
        open_raw=_span(inner or outer, 1) / bh,
        wide_raw=_span(outer or inner, 0) / bw,
        eye_raw=(_span(le, 1) + _span(re, 1)) / (2 * bh) if (le or re) else 0.0,
    )


def _rescale(vals: np.ndarray, lo_pct=5, hi_pct=95) -> np.ndarray:
    """Map a person's own observed range onto 0..1.

    Mouth geometry varies enormously between faces; what matters is where this
    frame sits within *this* person's range, not its absolute value.
    """
    if vals.size == 0:
        return vals
    lo, hi = float(np.percentile(vals, lo_pct)), float(np.percentile(vals, hi_pct))
    if hi - lo < 1e-6:
        return np.full_like(vals, 0.5)
    return np.clip((vals - lo) / (hi - lo), 0, 1)


def classify(open_n: float, wide_n: float) -> str:
    """Nearest viseme in the (openness, width) plane -- for the atlas and reports."""
    best, bd = "rest", 1e9
    for v in VISEME_OPEN:
        d = (open_n - VISEME_OPEN[v]) ** 2 + 0.6 * (wide_n - VISEME_WIDE[v]) ** 2
        if d < bd:
            best, bd = v, d
    return best


# ---- the take ---------------------------------------------------------------
class Performance:
    """An analysed recording: the frame library an avatar is built from."""

    def __init__(self, frames: list[FaceFrame], source=None, fps=30.0,
                 size=(0, 0), voice=None, images=None):
        self.frames = frames
        self.source = source
        self.fps = fps
        self.size = size
        self.voice = voice
        self.images = images or {}            # index -> path, for directory takes
        self._normalise()

    def _normalise(self):
        ok = [f for f in self.frames if f.ok]
        if not ok:
            return
        o = _rescale(np.array([f.open_raw for f in ok], np.float32))
        w = _rescale(np.array([f.wide_raw for f in ok], np.float32))
        e = np.array([f.eye_raw for f in ok], np.float32)
        # Eyes: open is the norm, so scale against the *upper* part of the range;
        # a blink is a dip toward zero, not the bottom of a symmetric spread.
        eo = float(np.percentile(e, 80)) or 1e-6
        for k, f in enumerate(ok):
            f.open_n, f.wide_n = float(o[k]), float(w[k])
            f.eye_n = float(np.clip(e[k] / eo, 0, 1))
            f.viseme = classify(f.open_n, f.wide_n)

    # -- reporting -----------------------------------------------------------
    @property
    def usable(self) -> list[FaceFrame]:
        return [f for f in self.frames if f.ok]

    def atlas(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {v: [] for v in VISEME_OPEN}
        for f in self.usable:
            out[f.viseme].append(f.index)
        return out

    def blinks(self, thresh=0.55) -> list[int]:
        return [f.index for f in self.usable if f.eye_n < thresh]

    def coverage(self) -> dict:
        """What the library has, and what a good take is still missing."""
        at = self.atlas()
        miss = [v for v, ids in at.items() if v != "rest" and len(ids) < 3]
        n = len(self.usable)
        notes = []
        if n < 30:
            notes.append(f"only {n} usable frames; record a longer take")
        if miss:
            notes.append("thin or missing mouth shapes: " + ", ".join(sorted(miss))
                         + " -- read a line with those sounds "
                         "(\"oh\", \"you\", \"see\", \"my\") so the library has them")
        if n:
            spread = (max(f.open_raw for f in self.usable) -
                      min(f.open_raw for f in self.usable))
            if spread < 0.04:
                notes.append(
                    f"mouth geometry barely varies across the take (range "
                    f"{spread:.3f} of face height). This looks like a still, a "
                    f"silent take, or a face too small in frame -- lip sync will "
                    f"have nothing to select from. Fill more of the frame and "
                    f"speak through the take")
        if len(self.blinks()) < 2:
            notes.append("almost no blinks captured; the avatar will stare. "
                         "Record a few more seconds without trying not to blink")
        if not notes:
            notes.append("coverage looks good")
        return {"frames": len(self.frames), "usable": n,
                "detected_fraction": round(n / max(len(self.frames), 1), 3),
                "per_viseme": {v: len(ids) for v, ids in at.items()},
                "blink_frames": len(self.blinks()), "notes": notes}

    def summary(self) -> dict:
        u = self.usable
        if not u:
            return {"usable": 0, "note": "no face found in any frame"}
        return {
            "source": self.source, "fps": self.fps, "size": list(self.size),
            "frames": len(self.frames), "usable": len(u),
            "mouth_open_range": [round(min(f.open_raw for f in u), 4),
                                 round(max(f.open_raw for f in u), 4)],
            "head_roll_deg": round(float(np.degrees(np.std([f.roll for f in u]))), 2),
            "head_yaw_deg": round(float(np.degrees(np.std([f.yaw for f in u]))), 2),
            "blink_frames": len(self.blinks()),
            "voice": self.voice,
        }

    def image(self, index: int) -> Image.Image:
        p = self.images.get(index)
        if p is None:
            raise KeyError(f"no image for frame {index}")
        return Image.open(p).convert("RGB")

    # -- construction --------------------------------------------------------
    @classmethod
    def from_rows(cls, rows, **kw) -> "Performance":
        """Build from analyser rows directly -- the portable entry point."""
        frames = [measure_frame(r, i) for i, r in enumerate(rows)]
        size = (int(rows[0].get("width", 0)), int(rows[0].get("height", 0))) if rows else (0, 0)
        return cls(frames, size=kw.pop("size", size), **kw)


def analyze(source, stride=1, audio=None, voice_profile=True) -> Performance:
    """Analyse a take: a video file, or a directory of frames.

    Both the picture and the voice are measured here, because a convincing
    avatar needs both and they have to come from the same performance.
    """
    source = os.path.abspath(source)
    rows = run_face_analysis(source, stride=stride)
    perf = Performance.from_rows(rows, source=source)

    if os.path.isdir(source):
        files = sorted(f for f in os.listdir(source)
                       if f.lower().endswith((".png", ".jpg", ".jpeg")))
        perf.images = {i * stride: os.path.join(source, f)
                       for i, f in enumerate(files[::stride])}
        perf.fps = 30.0
    else:
        from .ingest import probe_container
        try:
            info = probe_container(source)
            perf.fps = float(info.get("fps") or 30.0)
        except Exception:
            perf.fps = 30.0

    if voice_profile:
        try:
            from .voiceprint import profile, extract_audio
            clip = extract_audio(audio or source) if not audio or audio == source \
                else __import__("skarla.voiceprint", fromlist=["load_wav"]).load_wav(audio)
            perf.voice = profile(clip)
        except Exception as e:
            perf.voice = {"error": f"no audio measured: {type(e).__name__}"}
    return perf


# ---- choosing frames --------------------------------------------------------
def blink_schedule(duration: float, fps: float, per_minute=17.0, seed=0) -> np.ndarray:
    """A target eye-openness curve: open, with blinks at a natural rate.

    Left to itself the selector keeps the eyes open, because open eyes match
    most frames -- and an avatar that never blinks is the single most obvious
    tell. Asking for closed eyes at scheduled moments makes the selector reach
    for the blinks that are already in the take.
    """
    n = max(1, int(round(duration * fps)))
    target = np.ones(n, np.float32)
    rng = np.random.default_rng(seed)
    gap = 60.0 / max(per_minute, 1e-6)
    t = rng.uniform(0.4, gap)
    while t < duration:
        c = int(t * fps)
        for k, v in enumerate((0.55, 0.12, 0.05, 0.3, 0.7)):
            if 0 <= c + k < n:
                target[c + k] = min(target[c + k], v)
        t += gap * float(rng.uniform(0.55, 1.6))
    return target


def plan(perf: Performance, targets: dict, jump_penalty=0.55, pose_weight=1.2,
         open_weight=2.4, wide_weight=0.9, eye_weight=0.9) -> list[int]:
    """Pick one source frame per output frame: a Viterbi pass over the take.

    Greedy nearest-mouth selection flickers, because the best match for each
    instant independently is rarely next to the best match for the one before.
    The cost here has three parts -- how well the frame's mouth fits the
    target, how expensive it is to cut to it from the previous frame, and free
    continuation when it simply is the next frame of the original take. The
    result prefers to play runs of real footage and cut only when it must.
    """
    cand = perf.usable
    if not cand:
        raise ValueError("no usable frames in this performance")
    n = len(cand)
    T = len(targets["open"])

    op = np.array([f.open_n for f in cand], np.float32)
    wd = np.array([f.wide_n for f in cand], np.float32)
    ey = np.array([f.eye_n for f in cand], np.float32)
    idx = np.array([f.index for f in cand])
    cx = np.array([f.centre[0] for f in cand], np.float32)
    cy = np.array([f.centre[1] for f in cand], np.float32)
    rl = np.array([f.roll for f in cand], np.float32)
    yw = np.array([f.yaw for f in cand], np.float32)

    # Transition cost: free to continue the take, otherwise pay for the cut
    # plus however far the head has to jump.
    pose = (np.abs(cx[:, None] - cx[None, :]) * 6.0 +
            np.abs(cy[:, None] - cy[None, :]) * 6.0 +
            np.abs(rl[:, None] - rl[None, :]) * 1.5 +
            np.abs(yw[:, None] - yw[None, :]) * 1.5)
    trans = jump_penalty + pose_weight * pose
    nxt = idx[:, None] + 1 == idx[None, :]
    trans[nxt] = 0.0
    np.fill_diagonal(trans, jump_penalty * 0.35)     # holding a frame is cheap-ish

    emit = np.empty((T, n), np.float32)
    for t in range(T):
        emit[t] = (open_weight * np.abs(op - targets["open"][t]) +
                   wide_weight * np.abs(wd - targets["wide"][t]) +
                   eye_weight * np.abs(ey - targets["eye"][t]))

    cost = emit[0].copy()
    back = np.zeros((T, n), np.int32)
    for t in range(1, T):
        total = cost[:, None] + trans            # from i (row) to j (col)
        back[t] = np.argmin(total, axis=0)
        cost = total[back[t], np.arange(n)] + emit[t]

    out = [int(np.argmin(cost))]
    for t in range(T - 1, 0, -1):
        out.append(int(back[t][out[-1]]))
    out.reverse()
    return [int(idx[k]) for k in out]


def targets_from_narration(narr, fps: float, blinks=True, seed=0) -> dict:
    """The per-frame mouth and eye targets a narration implies."""
    n = max(1, int(round(narr.duration * fps)))
    op = np.zeros(n, np.float32)
    wd = np.zeros(n, np.float32)
    for i in range(n):
        t = i / fps
        v = narr.viseme_at(t)
        op[i] = VISEME_OPEN.get(v, 0.3)
        wd[i] = VISEME_WIDE.get(v, 0.5)
    # Lips have mass: a mouth cannot snap between shapes at 30fps.
    k = np.array([0.25, 0.5, 0.25], np.float32)
    op = np.convolve(op, k, mode="same")
    wd = np.convolve(wd, k, mode="same")
    eye = (blink_schedule(narr.duration, fps, seed=seed) if blinks
           else np.ones(n, np.float32))
    return {"open": op, "wide": wd, "eye": eye[:n]}


# ---- the avatar -------------------------------------------------------------
class Avatar:
    """A performance, ready to be given new words."""

    def __init__(self, performance: Performance, stabilise=True, crossfade=2):
        self.perf = performance
        self.stabilise = stabilise
        self.crossfade = int(crossfade)
        self._by_index = {f.index: f for f in performance.frames}

    def narrate(self, text, **kw):
        """Speak new words in the measured delivery of the original take."""
        from .voice import narrate as _narrate
        from .voiceprint import clone_delivery
        prof = self.perf.voice
        if isinstance(prof, dict) and "error" not in prof and prof:
            try:
                d = clone_delivery(prof, text, **{k: v for k, v in kw.items()
                                                  if k in ("rounds", "top_k")})
                return _narrate(text, voice=d["voice"], prosody=d["prosody"])
            except Exception:
                pass
        return _narrate(text, **kw)

    def plan_for(self, narr, fps=None, **kw) -> list[int]:
        fps = fps or self.perf.fps
        return plan(self.perf, targets_from_narration(narr, fps), **kw)

    # -- compositing ---------------------------------------------------------
    def _place(self, frame: FaceFrame, img: Image.Image, ref) -> Image.Image:
        """Shift a chosen frame so its face sits where the last one's did.

        Without this, every cut moves the head a few pixels and the result
        twitches. With it the cuts land on a steady face and only the mouth
        changes, which is what the eye forgives.
        """
        if not self.stabilise or not frame.ok or ref is None:
            return img
        w, h = img.size
        fx, fy = frame.centre
        dx = (ref[0] - fx) * w
        dy = -(ref[1] - fy) * h              # Vision's origin is bottom-left
        if abs(dx) < 0.25 and abs(dy) < 0.25:
            return img
        return img.transform((w, h), Image.AFFINE, (1, 0, -dx, 0, 1, -dy),
                             resample=Image.BILINEAR)

    def frames_for(self, chosen: list[int]):
        """Composited output frames for a plan, with cuts crossfaded."""
        u = self.perf.usable
        ref = (float(np.median([f.centre[0] for f in u])),
               float(np.median([f.centre[1] for f in u]))) if u else None
        out, prev_idx, prev_img = [], None, None
        for k, i in enumerate(chosen):
            img = self._place(self._by_index[i], self.perf.image(i), ref)
            cut = prev_idx is not None and i != prev_idx + 1 and i != prev_idx
            if cut and self.crossfade > 0 and prev_img is not None:
                img = Image.blend(prev_img, img, 0.5 if self.crossfade == 1 else 0.6)
            out.append(img)
            prev_idx, prev_img = i, img
        return out

    def scene(self, narr, fps=None, name="avatar") -> Scene:
        """The avatar saying the narration, as a Scene."""
        fps = fps or self.perf.fps
        chosen = self.plan_for(narr, fps=fps)
        frames = self.frames_for(chosen)
        w, h = frames[0].size
        sc = Scene(w, h, fps=fps, duration=len(frames) / fps, bg="#000",
                   name=name, ss=1)

        @sc.draw
        def draw(c, t, i):
            c.image(frames[min(max(i, 0), len(frames) - 1)], 0, 0, w, h)
        sc.plan = chosen
        sc.narration = narr
        return sc

    def say(self, text, fps=None, **kw):
        """Narrate and stage in one call. Returns (scene, narration)."""
        narr = self.narrate(text, **kw)
        return self.scene(narr, fps=fps), narr


def plan_report(perf: Performance, chosen: list[int]) -> dict:
    """How much of the output is continuous original footage, and how many cuts."""
    runs, cuts = 1, 0
    for a, b in zip(chosen, chosen[1:]):
        if b == a + 1 or b == a:
            continue          # continuing the take, or holding -- neither is a cut
        cuts += 1
        runs += 1
    held = sum(1 for a, b in zip(chosen, chosen[1:]) if b == a)
    return {"output_frames": len(chosen), "cuts": cuts, "runs": runs,
            "mean_run_frames": round(len(chosen) / max(runs, 1), 2),
            "held_frames": held,
            "unique_source_frames": len(set(chosen)),
            "reuse_ratio": round(len(chosen) / max(len(set(chosen)), 1), 2)}
