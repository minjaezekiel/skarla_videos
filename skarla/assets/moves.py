# SPDX-License-Identifier: AGPL-3.0-or-later
"""Camera moves as named, parametric functions of time.

A move is the other half of composing a shot, and the half a language model is
worst at inventing: "orbit the subject slowly while craning up" is one
sentence and about forty lines of trigonometry, and the forty lines are where
the camera ends up inside the subject or pointing at the sky.

A move is `fn(t) -> three.Camera` over `0..1`, so it drops straight into a
`Scene.draw` at `t / duration`, and composes with `ease` for its timing. Like
every asset these are enumerable and fittable; unlike the geometry ones they
produce no parts, so they live in their own registry.
"""
from __future__ import annotations

import math

import numpy as np

from .. import three
from . import P

__all__ = ["MOVES", "move", "camera_at", "catalog", "names", "space",
           "describe", "Move"]

MOVES: dict = {}


class Move:
    """A registered camera move: a factory for `fn(t) -> Camera`."""

    def __init__(self, name, doc, params, build):
        self.name, self.doc, self.params, self.build = name, doc, params, build

    def defaults(self):
        return {k: p.default for k, p in self.params.items()}

    def resolve(self, given):
        out = self.defaults()
        for k, v in (given or {}).items():
            if k in self.params:
                out[k] = self.params[k].clamp(v)
        return out

    def space(self):
        return {k: (float(p.lo), float(p.hi))
                for k, p in self.params.items() if p.numeric}

    def as_json(self):
        return {"doc": self.doc,
                "params": {k: v.as_json() for k, v in self.params.items()},
                "fittable": sorted(self.space())}


def _move(name, doc, **params):
    def deco(fn):
        MOVES[name] = Move(name, doc, dict(params), fn)
        return fn
    return deco


def move(name, **params):
    """Build a camera move: returns `fn(t) -> three.Camera` for t in 0..1."""
    if name not in MOVES:
        raise KeyError(f"no move {name!r}; have {', '.join(sorted(MOVES))}")
    m = MOVES[name]
    return m.build(**m.resolve(params))


def camera_at(name, t, **params) -> three.Camera:
    """One instant of a move, for a single still."""
    return move(name, **params)(float(t))


def names() -> list:
    return sorted(MOVES)


def catalog() -> dict:
    return {k: MOVES[k].as_json() for k in names()}


def space(name) -> dict:
    if name not in MOVES:
        raise KeyError(f"no move {name!r}; have {', '.join(names())}")
    return MOVES[name].space()


def describe(name) -> str:
    if name not in MOVES:
        raise KeyError(f"no move {name!r}; have {', '.join(names())}")
    m = MOVES[name]
    out = [f"{m.name}: {m.doc}"]
    for k, p in sorted(m.params.items()):
        bits = [f"default {p.default!r}"]
        if p.numeric:
            bits.append(f"range {p.lo:g}..{p.hi:g}")
        line = f"  {k}: {', '.join(bits)}"
        if p.doc:
            line += f" -- {p.doc}"
        out.append(line)
    return "\n".join(out)


def _cam(pos, target, fov, up=(0, 1, 0)):
    return three.Camera(position=tuple(float(x) for x in pos),
                        target=tuple(float(x) for x in target),
                        up=up, fov=float(fov))


@_move("orbit", "Circle the subject at a fixed height and distance, always "
       "looking at it. The safe default for showing an object off.",
       radius=P(6.0, 0.5, 80.0, "metres from the subject"),
       height=P(2.0, -10.0, 40.0, "camera height"),
       start=P(0.0, -360.0, 360.0, "degrees at t=0"),
       sweep=P(90.0, -720.0, 720.0, "degrees travelled over the move"),
       target=P((0.0, 1.0, 0.0), doc="what to look at"),
       fov=P(45.0, 12.0, 100.0, "degrees"))
def _orbit(radius, height, start, sweep, target, fov):
    tx, ty, tz = target

    def fn(t):
        a = math.radians(start + sweep * float(t))
        return _cam((tx + radius * math.sin(a), height,
                     tz + radius * math.cos(a)), target, fov)
    return fn


@_move("dolly", "Travel in a straight line, holding the same subject. "
       "Positive `distance` moves toward it.",
       start=P((0.0, 1.6, 10.0), doc="where the camera begins"),
       distance=P(5.0, -60.0, 60.0, "metres travelled toward the target"),
       target=P((0.0, 1.0, 0.0), doc="what to look at"),
       fov=P(40.0, 12.0, 100.0, "degrees"))
def _dolly(start, distance, target, fov):
    p0 = np.asarray(start, np.float64)
    tg = np.asarray(target, np.float64)
    d = tg - p0
    n = np.linalg.norm(d)
    unit = d / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
    # Never let a dolly-in drive the camera through what it is looking at.
    reach = min(float(distance), max(float(n) - 0.35, 0.0)) \
        if distance > 0 else float(distance)

    def fn(t):
        return _cam(p0 + unit * reach * float(t), tg, fov)
    return fn


@_move("crane", "Rise or fall while holding the subject, optionally swinging "
       "round at the same time. The establishing move.",
       radius=P(8.0, 0.5, 80.0, "metres from the subject"),
       low=P(0.8, -10.0, 40.0, "height at t=0"),
       high=P(6.0, -10.0, 60.0, "height at t=1"),
       angle=P(20.0, -360.0, 360.0, "degrees at t=0"),
       sweep=P(25.0, -360.0, 360.0, "degrees travelled"),
       target=P((0.0, 1.0, 0.0), doc="what to look at"),
       fov=P(42.0, 12.0, 100.0, "degrees"))
def _crane(radius, low, high, angle, sweep, target, fov):
    tx, ty, tz = target

    def fn(t):
        t = float(t)
        a = math.radians(angle + sweep * t)
        return _cam((tx + radius * math.sin(a), low + (high - low) * t,
                     tz + radius * math.cos(a)), target, fov)
    return fn


@_move("push_in", "A slow move toward the subject that also narrows the lens, "
       "so the subject grows while the background compresses.",
       start=P((0.0, 1.5, 9.0), doc="where the camera begins"),
       distance=P(3.5, 0.0, 40.0, "metres travelled in"),
       fov_from=P(52.0, 12.0, 100.0, "degrees at t=0"),
       fov_to=P(34.0, 12.0, 100.0, "degrees at t=1"),
       target=P((0.0, 1.2, 0.0), doc="what to look at"))
def _push_in(start, distance, fov_from, fov_to, target):
    p0 = np.asarray(start, np.float64)
    tg = np.asarray(target, np.float64)
    d = tg - p0
    n = float(np.linalg.norm(d))
    unit = d / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])
    reach = min(float(distance), max(n - 0.35, 0.0))

    def fn(t):
        t = float(t)
        return _cam(p0 + unit * reach * t, tg,
                    fov_from + (fov_to - fov_from) * t)
    return fn


@_move("handheld", "A locked-off camera with human unsteadiness added: a slow "
       "drift plus a faster tremor, both deterministic from `seed`. Use a "
       "small `amount`; this reads as 'operator' long before it reads as "
       "'shake'.",
       position=P((0.0, 1.6, 6.0), doc="nominal camera position"),
       target=P((0.0, 1.2, 0.0), doc="what to look at"),
       amount=P(0.035, 0.0, 0.6, "metres of wobble"),
       rate=P(2.2, 0.1, 12.0, "tremor cycles over the move"),
       drift=P(0.35, 0.0, 4.0, "metres of slow wander"),
       fov=P(40.0, 12.0, 100.0, "degrees"),
       seed=P(0, 0.0, 99999.0))
def _handheld(position, target, amount, rate, drift, fov, seed):
    p0 = np.asarray(position, np.float64)
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    ph = rng.uniform(0, 2 * np.pi, 6)

    def fn(t):
        t = float(t)
        a = 2 * np.pi * rate * t
        tremor = np.array([math.sin(a + ph[0]), math.sin(1.7 * a + ph[1]),
                           math.sin(0.8 * a + ph[2])]) * amount
        slow = np.array([math.sin(0.7 * np.pi * t + ph[3]),
                         math.sin(0.5 * np.pi * t + ph[4]) * 0.45,
                         math.sin(0.6 * np.pi * t + ph[5])]) * drift * 0.35
        return _cam(p0 + tremor + slow, target, fov)
    return fn


@_move("static", "A camera that does not move. Named so a shot list can say "
       "so explicitly rather than by omission.",
       position=P((0.0, 1.6, 6.0), doc="camera position"),
       target=P((0.0, 1.0, 0.0), doc="what to look at"),
       fov=P(40.0, 12.0, 100.0, "degrees"))
def _static(position, target, fov):
    def fn(t):
        return _cam(position, target, fov)
    return fn
