# SPDX-License-Identifier: AGPL-3.0-or-later
"""Easing curves. Every function maps 0..1 -> 0..1 (approximately)."""
import math

def linear(u): return u
def smoothstep(u): return u * u * (3 - 2 * u)
def smootherstep(u): return u * u * u * (u * (u * 6 - 15) + 10)
def in_quad(u): return u * u
def out_quad(u): return 1 - (1 - u) ** 2
def in_out_quad(u): return 2 * u * u if u < 0.5 else 1 - (-2 * u + 2) ** 2 / 2
def in_cubic(u): return u ** 3
def out_cubic(u): return 1 - (1 - u) ** 3
def in_out_cubic(u): return 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2
def in_quart(u): return u ** 4
def out_quart(u): return 1 - (1 - u) ** 4
def in_expo(u): return 0.0 if u <= 0 else 2 ** (10 * u - 10)
def out_expo(u): return 1.0 if u >= 1 else 1 - 2 ** (-10 * u)
def in_out_expo(u):
    if u <= 0: return 0.0
    if u >= 1: return 1.0
    return 2 ** (20 * u - 10) / 2 if u < 0.5 else (2 - 2 ** (-20 * u + 10)) / 2
def in_sine(u): return 1 - math.cos(u * math.pi / 2)
def out_sine(u): return math.sin(u * math.pi / 2)
def in_out_sine(u): return -(math.cos(math.pi * u) - 1) / 2
def in_back(u, s=1.70158): return (s + 1) * u ** 3 - s * u ** 2
def out_back(u, s=1.70158): return 1 + (s + 1) * (u - 1) ** 3 + s * (u - 1) ** 2
def in_out_back(u, s=1.70158 * 1.525):
    return ((2 * u) ** 2 * ((s + 1) * 2 * u - s)) / 2 if u < 0.5 \
        else ((2 * u - 2) ** 2 * ((s + 1) * (2 * u - 2) + s) + 2) / 2
def out_elastic(u, p=0.3):
    if u <= 0: return 0.0
    if u >= 1: return 1.0
    return 2 ** (-10 * u) * math.sin((u - p / 4) * (2 * math.pi) / p) + 1
def out_bounce(u):
    n, d = 7.5625, 2.75
    if u < 1 / d: return n * u * u
    if u < 2 / d: u -= 1.5 / d; return n * u * u + 0.75
    if u < 2.5 / d: u -= 2.25 / d; return n * u * u + 0.9375
    u -= 2.625 / d; return n * u * u + 0.984375
def in_bounce(u): return 1 - out_bounce(1 - u)

_NAMES = {k: v for k, v in list(globals().items()) if callable(v) and not k.startswith("_")}

def get(e):
    """Resolve an easing by name or pass through a callable."""
    if e is None: return linear
    if callable(e): return e
    key = str(e).replace("-", "_").lower()
    if key not in _NAMES:
        raise KeyError(f"unknown easing {e!r}; have: {', '.join(sorted(_NAMES))}")
    return _NAMES[key]

def names(): return sorted(_NAMES)
