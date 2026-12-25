# SPDX-License-Identifier: AGPL-3.0-or-later
"""Many shots, cut together, with sound. The thing above a single render.

Everything else in this toolkit makes one shot. A `Scene` is a function from
time to a frame, which is exactly right for a shot and says nothing at all
about what comes before or after it. A film is shots in an order, overlapping
in places, with sound running underneath that does not stop at the cuts.

A `Timeline` is that, and it keeps the property the rest of the project is
built on: **it is still a pure function of time**. `timeline.at(2.5)` composes
whatever is visible at two and a half seconds and returns a frame. Nothing is
accumulated, nothing is stateful, any instant can be asked for in any order,
and the same timeline always produces the same bytes.

    from skarla import timeline

    tl = timeline.Timeline(width=960, height=540, fps=24)
    tl.cut(opening_scene, 3.0)
    tl.cut(wide_shot, 4.0, transition="dissolve", over=0.6)
    tl.cut(close_up, 2.5, transition="dissolve", over=0.4)

    tl.sound(narration, at=0.2)
    tl.sound(music, gain=-18, fade_in=1.0, fade_out=2.0, duck=True)

    tl.write("out/film.gif")

Shots live on numbered tracks and are painted low to high, so track 0 is the
background and anything above composites over it. Audio is mixed the same
way, on its own tracks.

## Where the time comes from

A shot asks its source for a *time*, not a frame index, and the source
decides how to answer. That is what makes retiming free: a `Scene` renders
`f(t)` at whatever instant is asked for, so playing a shot at half speed does
not interpolate anything -- it evaluates the scene at the right moments in the
first place, and every frame is exact rather than reconstructed.

A source that is a list of frames cannot do that and is sampled to the nearest
frame instead, which is the honest limit of having pixels rather than a
function. `skarla.flow.interpolate` can fill the gap when it matters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Timeline", "Shot", "Sound", "Marker", "TRANSITIONS"]

EPS = 1e-9


# ---- sources ------------------------------------------------------------------
def _as_source(src, fps):
    """Normalise anything renderable into (fn(t) -> array, natural_duration).

    Accepts a Scene, a callable, a list of frames, or an image path. The
    returned function takes a time *within the source* and gives back float
    RGB in 0..1.
    """
    from PIL import Image

    def arr(x):
        a = np.asarray(x.convert("RGB") if hasattr(x, "convert") else x,
                       np.float64)
        return a / 255.0 if a.max() > 1.5 else a

    if hasattr(src, "render_time") and hasattr(src, "duration"):
        return (lambda t: arr(src.render_time(
            min(max(t, 0.0), max(src.duration - 1e-6, 0.0)))),
            float(src.duration))
    if isinstance(src, str):
        img = arr(Image.open(src))
        return (lambda t: img), math.inf
    if isinstance(src, (list, tuple)) and len(src):
        frames = [arr(f) for f in src]
        dur = len(frames) / float(fps)
        def pick(t):
            i = int(round(t * fps))
            return frames[min(max(i, 0), len(frames) - 1)]
        return pick, dur
    if isinstance(src, np.ndarray) and src.ndim == 3:
        a = arr(src)
        return (lambda t: a), math.inf
    if callable(src):
        return (lambda t: arr(src(t))), math.inf
    raise TypeError(f"cannot use {type(src).__name__} as a shot source")


# ---- transitions ----------------------------------------------------------------
def _dissolve(a, b, k):
    return a * (1.0 - k) + b * k


def _fade(a, b, k, to=0.0):
    """Out to a colour and back in, rather than straight across."""
    return (a * (1.0 - min(k * 2, 1.0)) + to * min(k * 2, 1.0) if k < 0.5
            else b * min((k - 0.5) * 2, 1.0) + to * (1.0 - min((k - 0.5) * 2, 1.0)))


def _wipe(a, b, k):
    w = a.shape[1]
    x = np.arange(w)[None, :, None]
    return np.where(x < k * w, b, a)


def _slide(a, b, k):
    w = a.shape[1]
    off = int(round(k * w))
    out = np.empty_like(a)
    if off <= 0:
        return a.copy()
    if off >= w:
        return b.copy()
    out[:, :w - off] = a[:, off:]
    out[:, w - off:] = b[:, :off]
    return out


# Ducking. A lead-track voice at DUCK_REF amplitude (-20 dBFS, an ordinary
# speaking level) pulls ducked tracks down by the full DUCK_DEPTH; a quieter
# voice pulls them down proportionally, and silence not at all. DUCK_WINDOW is
# the smoothing width, long enough that the gain does not chatter per syllable.
DUCK_DEPTH = 0.75
DUCK_REF = 0.1
DUCK_WINDOW = 0.18


def duck_depth(duck) -> float:
    """How far a ducked track drops: False none, True the default, or a ratio."""
    if duck is True:
        return DUCK_DEPTH
    if duck is False or duck is None:
        return 0.0
    return float(np.clip(float(duck), 0.0, 1.0))

TRANSITIONS = {"cut": None, "dissolve": _dissolve, "fade": _fade,
               "wipe": _wipe, "slide": _slide}


# ---- the pieces -------------------------------------------------------------------
@dataclass
class Shot:
    """One source, placed on the timeline."""
    source: object
    start: float
    duration: float
    offset: float = 0.0
    track: int = 0
    speed: float = 1.0
    opacity: float = 1.0
    transition: str = "cut"
    over: float = 0.0          # how long the transition into this shot runs
    name: str = ""
    _fn: object = field(default=None, repr=False)
    _natural: float = field(default=math.inf, repr=False)

    @property
    def end(self):
        return self.start + self.duration

    def covers(self, t):
        return self.start - EPS <= t < self.end - EPS

    def at(self, t):
        """The source's own frame for a timeline instant."""
        return self._fn(self.offset + (t - self.start) * self.speed)

    def __str__(self):
        n = self.name or type(self.source).__name__
        return (f"{n} [{self.start:.2f}..{self.end:.2f}] track {self.track}"
                + (f" {self.transition} {self.over:.2f}s"
                   if self.transition != "cut" else ""))


@dataclass
class Sound:
    """One audio clip, placed on the timeline."""
    clip: object
    at: float = 0.0
    gain: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    track: int = 0
    duck: float = False   # False, True for DUCK_DEPTH, or a 0..1 ratio
    name: str = ""

    @property
    def duration(self):
        return float(getattr(self.clip, "duration", 0.0))

    @property
    def end(self):
        return self.at + self.duration


@dataclass
class Marker:
    """A named instant: a beat, a cue, a word boundary."""
    t: float
    label: str = ""


class Timeline:
    """Shots and sound in an order. Still a pure function of time."""

    def __init__(self, width=854, height=480, fps=24, bg="#000000"):
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.bg = bg
        self.shots: list = []
        self.sounds: list = []
        self.markers: list = []

    # -- building --
    def add(self, source, duration=None, at=None, track=0, offset=0.0,
            speed=1.0, opacity=1.0, transition="cut", over=0.0,
            name="") -> Shot:
        """Place a shot at an explicit time. `cut` is usually what you want."""
        if transition not in TRANSITIONS:
            raise ValueError(f"unknown transition {transition!r}; "
                             f"have {sorted(TRANSITIONS)}")
        fn, natural = _as_source(source, self.fps)
        if duration is None:
            if not math.isfinite(natural):
                raise ValueError("this source has no natural duration; "
                                 "give one explicitly")
            duration = natural / max(speed, EPS)
        if duration <= 0:
            raise ValueError("a shot needs a positive duration")
        start = self.end_of(track) if at is None else float(at)
        if transition != "cut" and over > 0:
            # A transition overlaps the outgoing shot rather than being added
            # after it, which is what every editor does and what anyone
            # reading the running time expects.
            start = max(start - float(over), 0.0)
        s = Shot(source, start, float(duration), float(offset), int(track),
                 float(speed), float(opacity), transition, float(over),
                 name or getattr(source, "name", ""), fn, natural)
        self.shots.append(s)
        self.shots.sort(key=lambda x: (x.track, x.start))
        return s

    def cut(self, source, duration=None, **kw) -> Shot:
        """Append a shot after the last one on its track."""
        return self.add(source, duration, at=None, **kw)

    def sound(self, clip, at=0.0, gain=0.0, fade_in=0.0, fade_out=0.0,
              track=0, duck=False, name="") -> Sound:
        """Place an audio clip. `duck` pulls it under anything on track 0.

        `duck=True` uses DUCK_DEPTH; a number between 0 and 1 sets how far.
        """
        s = Sound(clip, float(at), float(gain), float(fade_in),
                  float(fade_out), int(track), duck_depth(duck), name)
        self.sounds.append(s)
        self.sounds.sort(key=lambda x: (x.track, x.at))
        return s

    def mark(self, t, label="") -> Marker:
        m = Marker(float(t), label)
        self.markers.append(m)
        self.markers.sort(key=lambda x: x.t)
        return m

    def end_of(self, track=None) -> float:
        picks = [s for s in self.shots if track is None or s.track == track]
        return max((s.end for s in picks), default=0.0)

    @property
    def duration(self) -> float:
        return max(self.end_of(), max((s.end for s in self.sounds), default=0.0))

    @property
    def frame_count(self) -> int:
        return max(int(round(self.end_of() * self.fps)), 0)

    # -- reading --
    def active(self, t, track=None) -> list:
        return [s for s in self.shots if s.covers(t)
                and (track is None or s.track == track)]

    def at(self, t: float) -> np.ndarray:
        """Composite everything visible at time `t`. Pure: no state, any order."""
        from . import color as _c
        from ._imageops import bilinear
        out = np.broadcast_to(
            np.asarray(_c.parse(self.bg)[:3], np.float64) / 255.0,
            (self.height, self.width, 3)).copy()

        def fit(a):
            if a.shape[0] != self.height or a.shape[1] != self.width:
                a = bilinear(a, self.width, self.height)
            return a

        for track in sorted({s.track for s in self.shots}):
            here = self.active(t, track)
            if not here:
                continue
            here.sort(key=lambda s: s.start)
            layer = fit(here[-1].at(t))
            # A transition only concerns the two shots meeting at this instant.
            top = here[-1]
            if top.transition != "cut" and top.over > 0 and \
                    t < top.start + top.over:
                prev = [s for s in self.shots
                        if s.track == track and s is not top
                        and s.start < top.start and s.end > t - EPS]
                k = (t - top.start) / top.over
                fn = TRANSITIONS[top.transition]
                if fn is not None:
                    under = fit(prev[-1].at(t)) if prev else out
                    layer = fn(under, layer, float(np.clip(k, 0.0, 1.0)))
            a = float(np.clip(top.opacity, 0.0, 1.0))
            out = out * (1.0 - a) + layer * a if a < 1.0 else layer
        return np.clip(out, 0.0, 1.0)

    def render_frame(self, i: int):
        from PIL import Image
        a = self.at(i / self.fps)
        return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8), "RGB")

    def frames(self, start=0, stop=None):
        stop = self.frame_count if stop is None else int(stop)
        for i in range(int(start), stop):
            yield self.render_frame(i)

    # -- sound --
    def mix(self, sample_rate=44100):
        """Everything on the audio tracks, summed, faded, and ducked."""
        from .audio import Clip
        total = max(self.duration, self.end_of())
        n = max(int(round(total * sample_rate)), 1)
        buf = np.zeros((n, 1))
        if not self.sounds:
            return Clip(buf, sample_rate)

        # One pass that places each sound: gain and fades applied, so the
        # duck follows what you will actually hear, not the raw clip.
        placed = []
        for s in self.sounds:
            a = np.asarray(s.clip.s, np.float64)
            a = a.mean(axis=-1, keepdims=True) if a.ndim > 1 else a[:, None]
            m = len(a)
            env = np.ones(m)
            if s.fade_in > 0:
                k = min(int(s.fade_in * sample_rate), m)
                if k > 0:
                    env[:k] *= np.linspace(0.0, 1.0, k)
            if s.fade_out > 0:
                k = min(int(s.fade_out * sample_rate), m)
                if k > 0:
                    env[m - k:] *= np.linspace(1.0, 0.0, k)
            i0 = int(round(s.at * sample_rate))
            room = max(min(m, n - i0), 0)
            if room <= 0:
                continue
            placed.append((s, i0, a[:room] * env[:room, None]
                           * (10.0 ** (s.gain / 20.0))))

        # The duck envelope belongs to the voice, not to whatever happens to be
        # under it: build it once, across the whole timeline, so every ducked
        # track sees the same curve whenever it starts.
        duck = None
        if any(s.track != 0 and duck_depth(s.duck) > 0 for s, _, _ in placed):
            lead = np.zeros(n)
            for s, i0, seg in placed:
                if s.track == 0:
                    lead[i0:i0 + len(seg)] += np.abs(seg).mean(axis=-1)
            w = max(int(DUCK_WINDOW * sample_rate), 1)
            sm = np.convolve(lead, np.ones(w) / w, mode="same")
            # Measured against a fixed reference, so a near-silent voice ducks
            # nothing and a loud one cannot duck more than DUCK_DEPTH.
            duck = np.clip(sm / DUCK_REF, 0.0, 1.0)

        for s, i0, seg in placed:
            depth = duck_depth(s.duck) if s.track != 0 else 0.0
            if duck is not None and depth > 0.0:
                seg = seg * (1.0 - depth * duck[i0:i0 + len(seg)])[:, None]
            buf[i0:i0 + len(seg)] += seg
        peak = float(np.abs(buf).max())
        if peak > 1.0:
            buf /= peak
        return Clip(buf, sample_rate)

    # -- output --
    def write(self, path, fps=None, audio_path=None):
        """Write the picture, and the mix beside it if there is any sound."""
        import os

        from .codec.apng import write_apng
        from .codec.gif import write_gif
        fps = float(fps or self.fps)
        frames = list(self.frames())
        if not frames:
            raise ValueError("nothing to write: the timeline has no shots")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        low = str(path).lower()
        if low.endswith(".gif"):
            write_gif(frames, path, fps=fps)
        elif low.endswith((".png", ".apng")):
            write_apng(frames, path, fps=fps)
        else:
            from .codec.ffmpeg import encode
            encode(frames, path, fps=fps)
        out = {"file": path, "frames": len(frames), "fps": fps}
        if self.sounds:
            from .audio import write_wav
            wav = audio_path or os.path.splitext(path)[0] + ".wav"
            write_wav(self.mix(), wav)
            out["audio"] = wav
        return out

    # -- checking --
    def probe(self) -> dict:
        """What is wrong with the edit itself, before anything is rendered.

        Gaps, overlaps that are not transitions, shots asking a source for
        time it does not have, and sound running past the picture. These are
        structural faults a frame-by-frame review cannot see, because each
        individual frame is fine.
        """
        issues = []
        for track in sorted({s.track for s in self.shots}):
            row = sorted((s for s in self.shots if s.track == track),
                         key=lambda s: s.start)
            for a, b in zip(row, row[1:]):
                gap = b.start - a.end
                if gap > 1.0 / self.fps:
                    issues.append(f"gap of {gap:.2f}s on track {track} "
                                  f"between '{a.name or 'shot'}' and "
                                  f"'{b.name or 'shot'}'")
                elif gap < -1.0 / self.fps and b.transition == "cut":
                    issues.append(f"shots overlap by {-gap:.2f}s on track "
                                  f"{track} with no transition set")
        for s in self.shots:
            need = s.offset + s.duration * s.speed
            if math.isfinite(s._natural) and need > s._natural + 1.0 / self.fps:
                issues.append(
                    f"'{s.name or 'shot'}' wants {need:.2f}s of a source that "
                    f"is only {s._natural:.2f}s long; it will hold on its "
                    f"last frame")
            if s.transition != "cut" and s.over > s.duration:
                issues.append(f"'{s.name or 'shot'}' has a {s.over:.2f}s "
                              f"transition but is only {s.duration:.2f}s long")
        for s in self.sounds:
            if s.end > self.end_of() + 0.5:
                issues.append(f"sound '{s.name or 'clip'}' runs "
                              f"{s.end - self.end_of():.2f}s past the picture")
        return {"duration": round(self.duration, 3),
                "frames": self.frame_count,
                "shots": len(self.shots), "sounds": len(self.sounds),
                "tracks": sorted({s.track for s in self.shots}),
                "ok": not issues, "issues": issues}

    def edl(self) -> str:
        """The edit as text, which is the fastest way to see its shape."""
        lines = [f"{self.width}x{self.height} @ {self.fps:g}fps, "
                 f"{self.duration:.2f}s, {self.frame_count} frames"]
        for s in self.shots:
            lines.append("  " + str(s))
        for s in self.sounds:
            lines.append(f"  ~ {s.name or 'sound'} [{s.at:.2f}..{s.end:.2f}] "
                         f"track {s.track} {s.gain:+g}dB"
                         + (f" duck {duck_depth(s.duck):g}" if s.duck else ""))
        for m in self.markers:
            lines.append(f"  | {m.t:.2f}s {m.label}")
        return "\n".join(lines)

    def __len__(self):
        return len(self.shots)

    def __repr__(self):
        return (f"<Timeline {self.width}x{self.height}@{self.fps:g} "
                f"{len(self.shots)} shots {self.duration:.2f}s>")
