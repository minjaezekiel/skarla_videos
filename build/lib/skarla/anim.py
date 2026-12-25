# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scene: a deterministic function of time, plus keyframe/tween helpers.

The whole model is: frame = f(t). No hidden state, so any frame can be rendered
on its own, out of order, at any resolution -- which is what makes scrubbing,
contact sheets and targeted re-renders cheap.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable
from .canvas import Canvas
from . import ease as _ease
from . import color as _color


# ---- interpolation ----------------------------------------------------------
def lerp(a, b, u):
    """Blend numbers, tuples/lists or colour strings."""
    u = float(u)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * u
    if isinstance(a, str) or isinstance(b, str):
        return _color.mix(a, b, u)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) in (3, 4) and len(b) in (3, 4) and all(isinstance(v, (int, float)) for v in a):
            # ambiguous: treat 3/4-tuples of ints as colours only if any >1
            if max(list(a) + list(b)) > 1.001:
                return _color.mix(a, b, u)
        return type(a)(lerp(x, y, u) for x, y in zip(a, b))
    return b if u >= 0.5 else a


def keys(t, pairs, ease="linear", clamp=True):
    """Evaluate a keyframe list [(time, value), ...] at time t.

        keys(t, [(0, 0), (0.5, 100), (2.0, 20)], ease="out_cubic")

    `ease` may be one name for all segments, or a list one shorter than pairs.
    """
    pairs = sorted(pairs, key=lambda p: p[0])
    if not pairs:
        raise ValueError("keys() needs at least one keyframe")
    if t <= pairs[0][0]:
        return pairs[0][1]
    if t >= pairs[-1][0]:
        return pairs[-1][1]
    for i in range(len(pairs) - 1):
        t0, v0 = pairs[i]; t1, v1 = pairs[i + 1]
        if t0 <= t <= t1:
            span = (t1 - t0) or 1e-9
            u = (t - t0) / span
            e = ease[i] if isinstance(ease, (list, tuple)) else ease
            return lerp(v0, v1, _ease.get(e)(u))
    return pairs[-1][1]


def tween(t, t0, t1, v0, v1, ease="linear"):
    """Single segment. Held at v0 before t0 and v1 after t1."""
    if t <= t0: return v0
    if t >= t1: return v1
    u = (t - t0) / ((t1 - t0) or 1e-9)
    return lerp(v0, v1, _ease.get(ease)(u))


def stagger(i, n, t, dur=0.6, overlap=0.5, ease="out_cubic"):
    """Progress 0..1 for item i of n in a staggered cascade starting at t=0."""
    step = dur * (1 - overlap)
    t0 = i * step
    return _ease.get(ease)(max(0.0, min(1.0, (t - t0) / (dur or 1e-9))))


def osc(t, period=1.0, lo=0.0, hi=1.0, phase=0.0):
    """Sine oscillation between lo and hi."""
    u = (math.sin(2 * math.pi * (t / period + phase)) + 1) / 2
    return lo + (hi - lo) * u


def pingpong(t, period=1.0):
    """Triangle wave 0..1..0."""
    u = (t / period) % 2.0
    return u if u <= 1 else 2 - u


def loop(t, period):
    """Wrap time into a repeating window."""
    return t % period


# ---- scene ------------------------------------------------------------------
@dataclass
class Scene:
    width: int = 854
    height: int = 480
    fps: float = 24
    duration: float = 3.0
    bg: str = "#000000"
    ss: int = 2
    name: str = "scene"
    draw_fn: Callable | None = None
    _hooks: list = field(default_factory=list)

    # --- authoring -----------------------------------------------------------
    def draw(self, fn):
        """Decorator: register the per-frame draw function `fn(canvas, t, frame)`."""
        self.draw_fn = fn
        return fn

    def on(self, t0, t1=None):
        """Decorator: run a draw function only during [t0, t1).

        The function receives (canvas, t, local_t) where local_t starts at 0.
        """
        def deco(fn):
            self._hooks.append((t0, t1 if t1 is not None else self.duration, fn))
            return fn
        return deco

    # --- derived -------------------------------------------------------------
    @property
    def frame_count(self) -> int:
        return max(1, int(round(self.duration * self.fps)))

    def time_at(self, i: int) -> float:
        return i / self.fps

    # --- rendering -----------------------------------------------------------
    def canvas(self, scale=1.0, ss=None) -> Canvas:
        return Canvas(max(1, int(self.width * scale)), max(1, int(self.height * scale)),
                      ss=self.ss if ss is None else ss, bg=self.bg)

    def render_time(self, t: float, scale=1.0, ss=None, index=None):
        """Render at an exact time, *not* snapped to a frame index.

        The whole point of a frame being a pure function of t is that t may
        take any value, and the shutter integral needs that: at 24fps with a
        180-degree shutter and 8 samples the instants sit 1/384s apart, so
        snapping each one to a frame index would collapse them all onto the
        same picture and yield no motion blur at all.
        """
        c = self.canvas(scale=scale, ss=ss)
        if scale != 1.0:
            c.scale_hint = scale
        i = int(round(t * self.fps)) if index is None else index
        if self.draw_fn:
            self.draw_fn(c, t, i)
        for (t0, t1, fn) in self._hooks:
            if t0 <= t < t1:
                c.push(); fn(c, t, t - t0); c.pop()
        return c.to_image()

    def render_frame(self, i: int, scale=1.0, ss=None):
        """Render frame index i to a PIL image. Pure: no cross-frame state."""
        return self.render_time(self.time_at(i), scale=scale, ss=ss, index=i)

    def render_at(self, t: float, **kw):
        """Nearest frame to time t. For sub-frame instants use `render_time`."""
        return self.render_frame(int(round(t * self.fps)), **kw)

    def frames(self, scale=1.0, ss=None, indices: Iterable[int] | None = None):
        """Lazy generator of rendered frames."""
        rng = range(self.frame_count) if indices is None else indices
        for i in rng:
            yield self.render_frame(i, scale=scale, ss=ss)

    def info(self) -> dict:
        return {"name": self.name, "width": self.width, "height": self.height,
                "fps": self.fps, "duration": round(self.duration, 4),
                "frames": self.frame_count, "bg": self.bg, "ss": self.ss}
