# SPDX-License-Identifier: AGPL-3.0-or-later
"""The effects graph: compositing that is still a function of time.

Everything else in this toolkit makes a picture. This is the layer that takes
pictures apart and puts them back together -- key a plate, blur it, glow it,
warp it, pin it to something that is moving, and lay it over a background.

Three decisions hold the whole thing up.

## 1. The wire format is linear, premultiplied RGBA

Between nodes an image is float32 RGBA, in **linear light**, with colour
**already multiplied by alpha**. Both halves are load-bearing and both are
cheap to get wrong.

Linear light is the same argument [KEY.md](KEY.md) makes for compositing: a
half-covered pixel between white and black is 0.5 in light, which is 0.7354
encoded, and blending the encoded numbers gives 0.5000 and a grey fringe.

Premultiplied matters the moment anything *filters* a matted image. Blur a
straight-alpha subject and the filter mixes in the black that sits outside
the matte, so the edge goes dark and no amount of alpha correction brings it
back. Blur the premultiplied form and the same kernel transports light and
coverage together, which is exactly what a defocused edge does. It also makes
`over` a one-liner -- ``a + b * (1 - a.alpha)`` -- with no special case for
the zero-alpha pixels that a division would turn into noise.

So conversion happens twice and only twice: when a source enters the graph,
and when the output leaves it.

## 2. The graph is a function of time, not a list of frames

``g.at(2.5)`` builds the frame at two and a half seconds. Nothing is
accumulated, any instant can be asked for in any order, and the same graph
always produces the same bytes. A node's parameters may be constants or
functions of time, so animation is not a separate system.

The payoff is the nodes a frame-array compositor cannot have. `retime` runs
the branch above it at a different rate -- not by interpolating frames, but
by *asking for different instants* -- and `echo` reaches into the past for a
motion trail the same way. A graph is also a valid `Timeline` source, so a
composite is just another shot.

## 3. Measure the graph before you render it

A 120-frame comp is expensive to look at and nearly free to interrogate.
`check()` reports cycles, unconnected inputs, misspelt parameters and
out-of-range values as data, before a single pixel is computed. `profile(t)`
renders one frame and reports, per node, how long it took and **how much of
the picture it actually changed** -- a glow whose threshold is above every
highlight in the shot reports 0.0% and needs no screenshot to diagnose.

Caching follows from the same place. A node is *static* when nothing above it
varies with time, and a static node is evaluated once for the whole render
rather than once per frame; a node feeding two branches is evaluated once per
frame rather than twice. `cost()` says what that saved.

    from skarla import fx

    g = fx.Graph(960, 540, fps=24, duration=4.0)
    plate = g.add("source", src="shots/actor.png")
    cut   = g.add("key", input=plate, despill=True)
    soft  = g.add("blur", input=cut, radius=fx.ramp(0, 6, 1.0, 3.0))
    bg    = g.add("gradient", start="#101828", end="#2b4a78")
    out   = g.add("over", layers=[bg, soft])
    g.output(out)

    print(g.check() or "no faults")
    g.write("out/comp.gif")

Everything is JSON-serialisable, animation included, so an agent can author a
comp as data, have it checked, and only then pay to render it.
"""
from __future__ import annotations

import json
import math
import time as _time
from dataclasses import dataclass, field

import numpy as np

from . import color as _c
from . import ease as _ease
from . import noise as _noise

__all__ = ["Graph", "Node", "Op", "Fault", "OPS", "op", "ops", "describe",
           "schema", "from_dict", "ramp", "keyframes", "wiggle", "oscillate",
           "to_linear", "to_display", "blank", "sample", "gaussian", "fit_frame",
           "track_path"]

F = np.float32
EPS = 1e-9
MAX_DEPTH = 256


# ---------------------------------------------------------------------------
# the wire format
# ---------------------------------------------------------------------------
def _srgb_to_linear(a):
    a = np.clip(np.asarray(a, F), 0.0, 1.0)
    return np.where(a <= 0.04045, a / np.float32(12.92),
                    np.power((a + 0.055) / 1.055, 2.4)).astype(F)


def _linear_to_srgb(a):
    a = np.clip(np.asarray(a, F), 0.0, 1.0)
    return np.where(a <= 0.0031308, a * np.float32(12.92),
                    1.055 * np.power(a, 1.0 / 2.4) - 0.055).astype(F)


def blank(w, h) -> np.ndarray:
    """An empty frame: transparent, black, premultiplied."""
    return np.zeros((int(h), int(w), 4), F)


def _rgb_of(colour) -> np.ndarray:
    """Any colour spelling -> linear RGB in 0..1."""
    if isinstance(colour, (str, bytes)):
        c = np.asarray(_c.parse(colour)[:3], F) / 255.0
    else:
        c = np.asarray(colour, F).ravel()[:3]
        if c.max(initial=0.0) > 1.5:
            c = c / 255.0
    return _srgb_to_linear(c)


def to_linear(img, straight=True) -> np.ndarray:
    """Anything displayable -> linear premultiplied RGBA float32.

    Accepts a PIL image, an HxWx3 or HxWx4 array in 0..1 or 0..255, or a path.
    `straight=False` says the input's colour is already multiplied by its
    alpha, which is what comes back out of this module.
    """
    if isinstance(img, (str, bytes)):
        from PIL import Image
        img = Image.open(img)
    if hasattr(img, "convert"):
        from PIL import Image
        img = np.asarray(img.convert("RGBA"), np.float32) / 255.0
    a = np.asarray(img, np.float32)
    if a.ndim == 2:
        a = a[..., None].repeat(3, axis=2)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"cannot read a {a.shape} array as an image")
    if a.max(initial=0.0) > 1.5:
        a = a / 255.0
    rgb, al = a[..., :3], (a[..., 3:4] if a.shape[2] == 4
                           else np.ones(a.shape[:2] + (1,), np.float32))
    al = np.clip(al, 0.0, 1.0)
    if not straight:                       # already premultiplied, just decode
        lin = _srgb_to_linear(np.where(al > 1e-6, rgb / np.maximum(al, 1e-6), 0.0))
        return np.concatenate([lin * al, al], axis=2).astype(F)
    return np.concatenate([_srgb_to_linear(rgb) * al, al], axis=2).astype(F)


def _as_wire(img, straight=True) -> np.ndarray:
    """An array that is already linear light -> the wire format, unconverted."""
    a = np.asarray(img, F)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"cannot read a {a.shape} array as a linear image")
    if a.shape[2] == 3:
        a = np.concatenate([a, np.ones(a.shape[:2] + (1,), F)], axis=2)
    al = np.clip(a[..., 3:4], 0.0, 1.0)
    rgb = a[..., :3] * al if straight else a[..., :3]
    return np.concatenate([np.maximum(rgb, 0.0), al], axis=2).astype(F)


def to_display(rgba, bg=None, straight=True) -> np.ndarray:
    """Linear premultiplied RGBA -> encoded sRGB, ready to look at or write.

    With `bg` the image is composited over that colour and RGB comes back.
    Without it you get RGBA; `straight=True` divides the colour back out,
    which is what every image file format expects.
    """
    a = np.asarray(rgba, F)
    al = np.clip(a[..., 3:4], 0.0, 1.0)
    if bg is not None:
        lin = a[..., :3] + _rgb_of(bg)[None, None, :] * (1.0 - al)
        return _linear_to_srgb(lin)
    if straight:
        lin = np.where(al > 1e-6, a[..., :3] / np.maximum(al, 1e-6), 0.0)
        return np.concatenate([_linear_to_srgb(lin), al], axis=2)
    return np.concatenate([_linear_to_srgb(a[..., :3]), al], axis=2)


def resize(img, w, h, filt="auto") -> np.ndarray:
    """Resample premultiplied RGBA, or a bare colour field. Premultiplied is
    why this is safe: a resampled edge fades out instead of mixing in black."""
    from PIL import Image
    H, W = img.shape[:2]
    w, h = max(1, int(w)), max(1, int(h))
    if (W, H) == (w, h):
        return img
    names = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
             "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS}
    if filt == "auto":
        f = Image.LANCZOS if w * h < W * H else Image.BICUBIC
    else:
        f = names[filt]
    out = np.stack([
        np.asarray(Image.fromarray(
            np.ascontiguousarray(img[..., c], np.float32), "F").resize((w, h), f), F)
        for c in range(img.shape[2])], axis=2)
    # Lanczos and bicubic overshoot; light cannot go negative and coverage
    # cannot exceed one. Three-channel input is a bare colour field, with no
    # alpha channel to bound.
    if out.shape[2] == 4:
        out[..., 3] = np.clip(out[..., 3], 0.0, 1.0)
    return np.maximum(out, 0.0) if out.shape[2] == 3 else \
        np.concatenate([np.maximum(out[..., :3], 0.0), out[..., 3:]], axis=2)


def fit_frame(img, w, h, mode="contain") -> np.ndarray:
    """Place a premultiplied image into a w x h frame."""
    H, W = img.shape[:2]
    w, h = int(w), int(h)
    if (W, H) == (w, h):
        return img
    if mode == "stretch":
        return resize(img, w, h)
    if mode in ("contain", "cover"):
        s = (min(w / W, h / H) if mode == "contain" else max(w / W, h / H))
        img = resize(img, max(1, round(W * s)), max(1, round(H * s)))
        H, W = img.shape[:2]
    out = blank(w, h)
    ox, oy = (w - W) // 2, (h - H) // 2
    sx0, sy0 = max(0, -ox), max(0, -oy)
    dx0, dy0 = max(0, ox), max(0, oy)
    cw = min(W - sx0, w - dx0)
    ch = min(H - sy0, h - dy0)
    if cw > 0 and ch > 0:
        out[dy0:dy0 + ch, dx0:dx0 + cw] = img[sy0:sy0 + ch, sx0:sx0 + cw]
    return out


# ---------------------------------------------------------------------------
# resampling and blurring, both on premultiplied data
# ---------------------------------------------------------------------------
def sample(img, x, y, edge="zero") -> np.ndarray:
    """Bilinear sample at float coordinates. One sampler for every warp.

    `edge="zero"` weights each of the four taps by whether it exists, so a
    sample half outside the frame comes back half transparent rather than
    smeared -- which is the correct answer for premultiplied data and the
    reason transform, distort, displace and pin can share this.
    """
    h, w = img.shape[:2]
    x = np.asarray(x, np.float32)
    y = np.asarray(y, np.float32)
    if edge == "clamp":
        x, y = np.clip(x, 0.0, w - 1.0), np.clip(y, 0.0, h - 1.0)
    elif edge == "wrap":
        x, y = np.mod(x, w), np.mod(y, h)
    elif edge != "zero":
        raise ValueError(f"unknown edge mode {edge!r}")
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = (x - x0).astype(np.float32)[..., None]
    fy = (y - y0).astype(np.float32)[..., None]
    x1, y1 = x0 + 1, y0 + 1

    def tap(ix, iy, wt):
        cx, cy = np.clip(ix, 0, w - 1), np.clip(iy, 0, h - 1)
        if edge == "zero":
            ok = ((ix >= 0) & (ix < w) & (iy >= 0) & (iy < h))
            wt = wt * ok[..., None].astype(np.float32)
        return img[cy, cx] * wt

    return (tap(x0, y0, (1 - fx) * (1 - fy)) + tap(x1, y0, fx * (1 - fy)) +
            tap(x0, y1, (1 - fx) * fy) + tap(x1, y1, fx * fy)).astype(F)


def _box1d(a, r, edge):
    """A box blur along the last axis, by running sum. O(pixels), not O(r).

    The last axis is the only contiguous one, so both passes transpose the
    frame to put the axis being blurred there. That is worth a copy: it was
    1.75x faster than blurring the array in place, measured, and identical
    to the float32 epsilon.
    """
    if r <= 0:
        return a
    n = a.shape[-1]
    pad = [(0, 0)] * a.ndim
    pad[-1] = (r, r)
    b = np.pad(a, pad, mode=("edge" if edge == "edge" else "constant"))
    c = np.empty(b.shape[:-1] + (b.shape[-1] + 1,), np.float64)
    c[..., 0] = 0.0
    np.cumsum(b, axis=-1, out=c[..., 1:], dtype=np.float64)
    return (c[..., 2 * r + 1:2 * r + 1 + n] - c[..., :n]) * (1.0 / (2 * r + 1))


def _box_radii(sigma, passes=3):
    """Box widths whose repeated application approximates a gaussian."""
    ideal = math.sqrt(12.0 * sigma * sigma / passes + 1.0)
    wl = int(math.floor(ideal))
    if wl % 2 == 0:
        wl -= 1
    wu = wl + 2
    m = round((12 * sigma * sigma - passes * wl * wl - 4 * passes * wl
               - 3 * passes) / (-4 * wl - 4))
    return [max(0, ((wl if i < m else wu) - 1) // 2) for i in range(passes)]


# Below this reduced-resolution sigma the pyramid shortcut is not taken, so a
# modest blur is always computed exactly. Measured on a worst case -- hard
# block edges and a one-pixel bright line -- the shortcut is bit-exact up to
# sigma 24 and then costs at most 0.07 in linear light at sigma 60, falling
# to 0.005 by sigma 240, for 1.7x to 4.1x the speed.
PYRAMID_FLOOR = 16.0


def _blur_exact(img, sigma, edge):
    radii = _box_radii(sigma)
    o = np.ascontiguousarray(img.transpose(0, 2, 1), np.float64)   # (H,C,W)
    for r in radii:
        o = _box1d(o, r, edge)
    o = np.ascontiguousarray(o.transpose(2, 1, 0))                 # (W,C,H)
    for r in radii:
        o = _box1d(o, r, edge)
    return np.ascontiguousarray(o.transpose(2, 0, 1)).astype(F)    # (H,W,C)


def gaussian(img, sigma, edge="edge", fast=False) -> np.ndarray:
    """Separable gaussian by three box passes.

    `edge="edge"` treats the frame as extending outward, so a blurred
    background does not develop a dark border; `edge="zero"` treats
    everything outside the frame as empty, which is what a floating layer
    wants.

    `fast=True` blurs at reduced resolution when the radius is wide enough
    that the detail being discarded would not have survived the blur. It is
    off by default: a filter that quietly approximates is not something to
    discover later. `glow` turns it on, because a halo is diffuse by
    definition and the error there is measured in thousandths.
    """
    s = float(sigma)
    if not np.isfinite(s) or s <= 0.3:
        return np.asarray(img, F)
    img = np.asarray(img, F)
    if fast:
        h, w = img.shape[:2]
        k = 1
        while s / (k * 2) >= PYRAMID_FLOOR and min(h, w) // (k * 2) >= 16:
            k *= 2
        if k > 1:
            small = resize(img, w // k, h // k, "auto")
            return resize(_blur_exact(small, s / k, edge), w, h, "bicubic")
    return _blur_exact(img, s, edge)


# ---------------------------------------------------------------------------
# animated parameters
# ---------------------------------------------------------------------------
def _lerp(a, b, u):
    if isinstance(a, str) or isinstance(b, str):
        ca, cb = _c.parse(a) if isinstance(a, str) else a, \
                 _c.parse(b) if isinstance(b, str) else b
        return tuple(x + (y - x) * u for x, y in zip(ca, cb))
    if isinstance(a, (list, tuple)):
        return tuple(x + (y - x) * u for x, y in zip(a, b))
    return a + (b - a) * u


def _animated(fn, spec):
    fn.fx_anim = spec
    return fn


def ramp(start_value, end_value, start=0.0, end=1.0, ease="linear"):
    """A parameter that moves from one value to another between two times."""
    curve = _ease.get(ease)
    s, e = float(start), float(end)

    def f(t):
        u = 0.0 if e <= s else (float(t) - s) / (e - s)
        return _lerp(start_value, end_value, curve(min(max(u, 0.0), 1.0)))
    return _animated(f, {"anim": "ramp", "from": start_value, "to": end_value,
                         "start": s, "end": e, "ease": ease})


def keyframes(pairs, ease="linear"):
    """A parameter with keys: ``{0.0: 0, 1.0: 40, 2.0: 10}``."""
    items = sorted(pairs.items()) if isinstance(pairs, dict) else \
        sorted((float(a), b) for a, b in pairs)
    if not items:
        raise ValueError("keyframes needs at least one key")
    curve = _ease.get(ease)

    def f(t):
        t = float(t)
        if t <= items[0][0]:
            return items[0][1]
        if t >= items[-1][0]:
            return items[-1][1]
        for (t0, v0), (t1, v1) in zip(items, items[1:]):
            if t0 <= t <= t1:
                u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                return _lerp(v0, v1, curve(u))
        return items[-1][1]
    return _animated(f, {"anim": "keys", "keys": [[a, b] for a, b in items],
                         "ease": ease})


def wiggle(amount=1.0, freq=2.0, base=0.0, seed=0, octaves=2):
    """A parameter that drifts: smooth noise around `base`. Handheld, not jitter."""
    def f(t):
        n = float(_noise.fbm(np.float32(float(t) * freq), np.float32(0.5),
                             octaves=octaves, seed=seed))
        return base + amount * (n * 2.0 - 1.0)
    return _animated(f, {"anim": "wiggle", "amount": amount, "freq": freq,
                         "base": base, "seed": seed, "octaves": octaves})


def oscillate(lo=0.0, hi=1.0, period=1.0, phase=0.0):
    """A parameter on a sine. Loops exactly, which `wiggle` does not."""
    def f(t):
        u = 0.5 - 0.5 * math.cos(2 * math.pi * (float(t) / max(period, EPS) + phase))
        return _lerp(lo, hi, u)
    return _animated(f, {"anim": "osc", "lo": lo, "hi": hi,
                         "period": period, "phase": phase})


_ANIM = {"ramp": lambda d: ramp(d["from"], d["to"], d.get("start", 0.0),
                                d.get("end", 1.0), d.get("ease", "linear")),
         "keys": lambda d: keyframes(d["keys"], d.get("ease", "linear")),
         "wiggle": lambda d: wiggle(d.get("amount", 1.0), d.get("freq", 2.0),
                                    d.get("base", 0.0), d.get("seed", 0),
                                    d.get("octaves", 2)),
         "osc": lambda d: oscillate(d.get("lo", 0.0), d.get("hi", 1.0),
                                    d.get("period", 1.0), d.get("phase", 0.0))}


def _resolve(v):
    """Turn a JSON animation spec into a callable; pass anything else through."""
    if isinstance(v, dict) and "anim" in v:
        kind = v["anim"]
        if kind not in _ANIM:
            raise KeyError(f"unknown animation {kind!r}; "
                           f"have: {', '.join(sorted(_ANIM))}")
        return _ANIM[kind](v)
    return v


def value(v, t):
    """A parameter's value at time `t`."""
    return v(t) if callable(v) else v


# ---------------------------------------------------------------------------
# the operator registry
# ---------------------------------------------------------------------------
def prm(default, doc="", lo=None, hi=None, choices=None, kind=None):
    """One parameter's declaration: default, meaning, and what is legal."""
    if kind is None:
        kind = ("bool" if isinstance(default, bool) else
                "number" if isinstance(default, (int, float)) else
                "string" if isinstance(default, str) else
                "list" if isinstance(default, (list, tuple)) else "any")
    return {"default": default, "doc": doc, "min": lo, "max": hi,
            "choices": list(choices) if choices else None, "type": kind}


@dataclass(frozen=True)
class Op:
    """A kind of node: what it consumes, what it is told, and what it does."""
    name: str
    kind: str                       # source | filter | composite | time
    inputs: tuple
    params: dict
    fn: object
    doc: str = ""
    varargs: bool = False
    dynamic: object = None          # params -> True when inherently animated
    frozen: object = None           # params -> True when it stops time

    def port(self, i):
        return self.inputs[0] if self.varargs else self.inputs[i]


OPS: dict[str, Op] = {}


def op(name, kind, inputs=(), params=None, varargs=False, dynamic=None,
       frozen=None):
    def deco(fn):
        OPS[name] = Op(name, kind, tuple(inputs), dict(params or {}), fn,
                       (fn.__doc__ or "").strip(), varargs, dynamic, frozen)
        return fn
    return deco


@dataclass
class Ctx:
    """What a node knows besides its inputs: the instant and the frame size."""
    t: float
    w: int
    h: int
    fps: float
    graph: object = None


def ops(kind=None) -> list[str]:
    return sorted(k for k, v in OPS.items() if kind is None or v.kind == kind)


def describe(name) -> dict:
    o = OPS[name]
    return {"name": o.name, "kind": o.kind,
            "inputs": ("layers (any number)" if o.varargs else list(o.inputs)),
            "doc": o.doc.split("\n")[0],
            "params": {k: {kk: vv for kk, vv in v.items() if vv is not None}
                       for k, v in o.params.items()}}


def schema() -> dict:
    """The whole operator set as data, for an agent writing a graph."""
    return {k: describe(k) for k in ops()}


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------
def _is_dynamic_src(p):
    s = p.get("src")
    return bool(hasattr(s, "render_time") or (callable(s) and not isinstance(s, str))
                or isinstance(s, (list, tuple)))


@op("source", "source",
    params={"src": prm(None, "a scene, callable, array, PIL image or path", kind="any"),
            "fit": prm("contain", "how to place a differently-sized source",
                       choices=["contain", "cover", "stretch", "none"]),
            "speed": prm(1.0, "rate the source is asked for time at"),
            "offset": prm(0.0, "seconds added to the time asked for"),
            "straight": prm(True, "False if the source is already premultiplied"),
            "linear": prm(False, "True if the source is already linear light")},
    dynamic=_is_dynamic_src)
def _op_source(ins, ctx, src=None, fit="contain", speed=1.0, offset=0.0,
               straight=True, linear=False):
    """Bring a scene, an image or a frame sequence into the graph."""
    if src is None:
        raise ValueError("source needs src=")
    u = float(ctx.t) * float(speed) + float(offset)
    if hasattr(src, "render_time") and hasattr(src, "duration"):
        img = src.render_time(min(max(u, 0.0), max(float(src.duration) - 1e-6, 0.0)))
    elif isinstance(src, (list, tuple)):
        i = int(round(u * ctx.fps))
        img = src[min(max(i, 0), len(src) - 1)]
    elif callable(src) and not isinstance(src, str):
        img = src(u)
    else:
        img = src
    a = (_as_wire(img, straight) if linear else to_linear(img, straight=straight))
    if fit == "none":
        return a if a.shape[:2] == (ctx.h, ctx.w) else fit_frame(a, ctx.w, ctx.h, "contain")
    return fit_frame(a, ctx.w, ctx.h, fit)


@op("solid", "source",
    params={"colour": prm("#000000", "fill colour"),
            "alpha": prm(1.0, "coverage", lo=0.0, hi=1.0)})
def _op_solid(ins, ctx, colour="#000000", alpha=1.0):
    """A flat colour filling the frame."""
    a = float(np.clip(alpha, 0.0, 1.0))
    out = blank(ctx.w, ctx.h)
    out[..., :3] = _rgb_of(colour)[None, None, :] * a
    out[..., 3] = a
    return out


_LUT_CACHE: dict = {}


def _curve_lut(ease, n=1025):
    """An easing applied to a whole array, through a table.

    `np.vectorize` would call the curve once per pixel -- two million Python
    calls for a 1080p gradient. Easings are smooth scalar functions on 0..1,
    so a thousand samples with linear interpolation between them is exact to
    about 1e-6 and runs at array speed.
    """
    if ease not in _LUT_CACHE:
        fn = _ease.get(ease)
        xs = np.linspace(0.0, 1.0, n)
        table = np.asarray([fn(float(x)) for x in xs], np.float32)
        _LUT_CACHE[ease] = (xs.astype(np.float32), table)
    xs, table = _LUT_CACHE[ease]
    return lambda u: np.interp(np.clip(u, 0.0, 1.0), xs, table).astype(F)


@op("gradient", "source",
    params={"kind": prm("linear", "linear or radial", choices=["linear", "radial"]),
            "start": prm("#000000", "colour at the start"),
            "end": prm("#ffffff", "colour at the end"),
            "angle": prm(90.0, "degrees, 0 is left-to-right, 90 top-to-bottom"),
            "centre": prm([0.5, 0.5], "radial centre in frame fractions"),
            "radius": prm(0.7, "radial extent as a fraction of the frame"),
            "ease": prm("linear", "curve applied to the blend"),
            "space": prm("display", "mix the two colours as written, or as light",
                         choices=["display", "linear"])})
def _op_gradient(ins, ctx, kind="linear", start="#000000", end="#ffffff",
                 angle=90.0, centre=(0.5, 0.5), radius=0.7, ease="linear",
                 space="display"):
    """A two-colour ramp, linear or radial.

    The two colours are mixed **as written** by default, so the midpoint of
    black-to-white is the mid-grey a colour picker would show, exactly as in
    any design tool. That is a different operation from mixing light, and
    the graph is otherwise all light -- so `space="linear"` asks for the
    other one, which is what a sky or a falloff actually wants.
    """
    y, x = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    nx = x / max(ctx.w - 1, 1)
    ny = y / max(ctx.h - 1, 1)
    if kind == "radial":
        cx, cy = float(centre[0]), float(centre[1])
        u = np.sqrt(((nx - cx) * (ctx.w / max(ctx.h, 1))) ** 2 + (ny - cy) ** 2)
        u = u / max(float(radius), EPS)
    else:
        th = math.radians(float(angle))
        ux, uy = math.cos(th), math.sin(th)
        u = nx * ux + ny * uy
        lo = min(0.0, ux) + min(0.0, uy)
        hi = max(0.0, ux) + max(0.0, uy)
        u = (u - lo) / max(hi - lo, EPS)
    u = np.clip(u, 0.0, 1.0)
    if ease != "linear":
        u = _curve_lut(ease)(u)
    # A gradient is a one-parameter family, so the colour is evaluated at a
    # thousand values of u and looked up, rather than decoding six million
    # pixels through a power function to draw a 1080p ramp.
    steps = np.linspace(0.0, 1.0, 1025, dtype=np.float32)[:, None]
    c0, c1 = _rgb_of(start), _rgb_of(end)
    if space == "linear":
        ramp_rgb = c0[None, :] + (c1 - c0)[None, :] * steps
    else:
        d0, d1 = _linear_to_srgb(c0), _linear_to_srgb(c1)
        ramp_rgb = _srgb_to_linear(d0[None, :] + (d1 - d0)[None, :] * steps)
    out = blank(ctx.w, ctx.h)
    flat = np.clip(u, 0.0, 1.0).ravel()
    for c in range(3):
        out[..., c] = np.interp(flat, steps[:, 0],
                                ramp_rgb[:, c]).reshape(u.shape)
    out[..., 3] = 1.0
    return out


@op("noise", "source",
    params={"scale": prm(0.08, "cycles per pixel; smaller is larger blobs", lo=1e-4),
            "octaves": prm(4, "layers of detail", lo=1, hi=10),
            "seed": prm(0, "which noise"),
            "speed": prm(0.0, "how fast the field evolves, in z per second"),
            "contrast": prm(1.0, "steepness around the midpoint", lo=0.0),
            "colour": prm(False, "three independent channels instead of grey")},
    dynamic=lambda p: abs(float(p.get("speed", 0.0) or 0.0)) > 0.0)
def _op_noise(ins, ctx, scale=0.08, octaves=4, seed=0, speed=0.0, contrast=1.0,
              colour=False):
    """An fBm field as an opaque layer: a matte, or a map for `displace`."""
    y, x = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    x = x * float(scale)
    y = y * float(scale)
    z = np.full_like(x, float(ctx.t) * float(speed))
    out = blank(ctx.w, ctx.h)
    chans = 3 if colour else 1
    for c in range(chans):
        n = _noise.fbm(x, y, z, octaves=int(octaves), seed=int(seed) + c * 1013)
        n = np.clip(0.5 + (n - 0.5) * float(contrast), 0.0, 1.0)
        if colour:
            out[..., c] = n
        else:
            out[..., :3] = n[..., None]
    out[..., 3] = 1.0
    return out


@op("text", "source",
    params={"text": prm("", "what to write"),
            "size": prm(48.0, "point size", lo=1.0),
            "colour": prm("#ffffff", "ink colour"),
            "family": prm("sans", "font family", choices=["sans", "serif", "mono"]),
            "x": prm(0.5, "horizontal position as a frame fraction"),
            "y": prm(0.5, "vertical position as a frame fraction"),
            "anchor": prm("mm", "PIL anchor, e.g. mm, la, ms"),
            "wrap": prm(0.0, "wrap width as a frame fraction; 0 is no wrap"),
            "align": prm("center", "center, left or right",
                         choices=["center", "left", "right"])})
def _op_text(ins, ctx, text="", size=48.0, colour="#ffffff", family="sans",
             x=0.5, y=0.5, anchor="mm", wrap=0.0, align="center"):
    """A title, drawn to its own alpha rather than onto a background.

    The canvas is opaque, so the type is drawn white on black and the
    coverage is read back out of it. That is exactly what antialiased glyph
    coverage is, and it keeps the layer a floating element rather than a card.
    """
    from .canvas import Canvas
    cv = Canvas(ctx.w, ctx.h, ss=2, bg="#000000")
    if str(text):
        cv.text(float(x) * ctx.w, float(y) * ctx.h, str(text), size=float(size),
                fill="#ffffff", family=family, anchor=anchor, align=align,
                max_width=(float(wrap) * ctx.w if wrap else None))
    # A font rasteriser emits *coverage*, and the supersampled downsample
    # averages coverage, so this value is already linear. Running it through
    # the sRGB decode would treat it as a colour and thin every stroke:
    # a 50%-covered edge pixel would land at alpha 0.214 instead of 0.5.
    al = np.clip(np.asarray(cv.to_image().convert("L"), np.float32) / 255.0,
                 0.0, 1.0)
    out = blank(ctx.w, ctx.h)
    out[..., :3] = _rgb_of(colour)[None, None, :] * al[..., None]
    out[..., 3] = al
    return out


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------
@op("blur", "filter", inputs=("input",),
    params={"radius": prm(4.0, "gaussian sigma in pixels", lo=0.0, hi=500.0),
            "edge": prm("edge", "what lies outside the frame",
                        choices=["edge", "zero"]),
            "fast": prm(False, "blur wide radii at reduced resolution")})
def _op_blur(ins, ctx, radius=4.0, edge="edge", fast=False):
    """Gaussian blur, on premultiplied data, so soft edges do not go dark."""
    return gaussian(ins[0](ctx.t), float(radius), edge, fast=bool(fast))


@op("glow", "filter", inputs=("input",),
    params={"threshold": prm(0.8, "linear light above which a pixel glows", lo=0.0),
            "radius": prm(24.0, "spread in pixels", lo=0.0),
            "strength": prm(0.6, "how much of the spread is added back", lo=0.0),
            "levels": prm(3, "octaves of spread", lo=1, hi=6),
            "spread_alpha": prm(True, "let the glow extend past the matte"),
            "exact": prm(False, "compute the spread at full resolution")})
def _op_glow(ins, ctx, threshold=0.8, radius=24.0, strength=0.6, levels=3,
             spread_alpha=True, exact=False):
    """Light that spills past what emitted it. Thresholded in linear light."""
    img = ins[0](ctx.t)
    bright = np.maximum(img[..., :3] - float(threshold), 0.0)
    if float(bright.max(initial=0.0)) <= 1e-6 or strength <= 0:
        return img
    acc = np.zeros_like(bright)
    for k in range(int(levels)):
        acc += gaussian(bright, float(radius) * (2 ** k), "edge",
                        fast=not exact) / (k + 1)
    out = img.copy()
    out[..., :3] = img[..., :3] + acc * float(strength)
    if spread_alpha:
        lum = (acc * np.array([0.2126, 0.7152, 0.0722], F)).sum(2)
        out[..., 3] = np.clip(np.maximum(img[..., 3], lum * float(strength)), 0.0, 1.0)
    return out


@op("exposure", "filter", inputs=("input",),
    params={"stops": prm(0.0, "doublings of light", lo=-20.0, hi=20.0)})
def _op_exposure(ins, ctx, stops=0.0):
    """Scale the light. Premultiplied colour is light, so alpha is untouched."""
    img = ins[0](ctx.t).copy()
    img[..., :3] *= np.float32(2.0 ** float(stops))
    return img


@op("tonemap", "filter", inputs=("input",),
    params={"mode": prm("aces", "the curve",
                        choices=["aces", "reinhard", "filmic", "clip"])})
def _op_tonemap(ins, ctx, mode="aces"):
    """Roll unbounded light into 0..1 keeping highlight colour, not clipping it."""
    from .post import tonemap
    img = ins[0](ctx.t)
    al = np.clip(img[..., 3:4], 0.0, 1.0)
    straight = np.where(al > 1e-6, img[..., :3] / np.maximum(al, 1e-6), 0.0)
    out = img.copy()
    out[..., :3] = np.asarray(tonemap(straight, mode), F) * al
    return out


@op("grade", "filter", inputs=("input",),
    params={"lift": prm([0.0, 0.0, 0.0], "added to the shadows"),
            "gamma": prm([1.0, 1.0, 1.0], "midtone curve"),
            "gain": prm([1.0, 1.0, 1.0], "multiplied into the highlights"),
            "saturation": prm(1.0, "colour intensity", lo=0.0, hi=4.0),
            "contrast": prm(1.0, "spread about the midpoint", lo=0.0, hi=4.0),
            "temperature": prm(0.0, "+1 warm, -1 cool", lo=-1.0, hi=1.0)})
def _op_grade(ins, ctx, lift=(0, 0, 0), gamma=(1, 1, 1), gain=(1, 1, 1),
              saturation=1.0, contrast=1.0, temperature=0.0):
    """Lift, gamma, gain, saturation, contrast, warmth.

    Done on the *encoded* image on purpose. Lift/gamma/gain are defined on
    display-referred values; applying them to linear light is a different
    operation that looks nothing like what a colourist means by them.
    """
    from .post import grade
    img = ins[0](ctx.t)
    al = np.clip(img[..., 3:4], 0.0, 1.0)
    straight = np.where(al > 1e-6, img[..., :3] / np.maximum(al, 1e-6), 0.0)
    enc = _linear_to_srgb(straight)
    out = grade(enc, lift=tuple(lift), gamma=tuple(gamma), gain=tuple(gain),
                saturation=float(saturation), contrast=float(contrast),
                temperature=float(temperature))
    res = img.copy()
    res[..., :3] = _srgb_to_linear(np.asarray(out, F)) * al
    return res


@op("opacity", "filter", inputs=("input",),
    params={"amount": prm(1.0, "how much of the layer survives", lo=0.0, hi=1.0)})
def _op_opacity(ins, ctx, amount=1.0):
    """Fade a layer. Premultiplied, so one multiply does colour and coverage."""
    return ins[0](ctx.t) * np.float32(np.clip(amount, 0.0, 1.0))


@op("sharpen", "filter", inputs=("input",),
    params={"amount": prm(0.4, "strength", lo=0.0, hi=4.0),
            "radius": prm(1.2, "detail size in pixels", lo=0.1)})
def _op_sharpen(ins, ctx, amount=0.4, radius=1.2):
    """Unsharp mask."""
    img = ins[0](ctx.t)
    if amount <= 0:
        return img
    soft = gaussian(img, float(radius), "edge")
    out = img + (img - soft) * np.float32(amount)
    out[..., 3] = np.clip(out[..., 3], 0.0, 1.0)
    out[..., :3] = np.maximum(out[..., :3], 0.0)
    return out


@op("vignette", "filter", inputs=("input",),
    params={"amount": prm(0.35, "corner darkening", lo=0.0, hi=1.0),
            "falloff": prm(2.2, "how abruptly it arrives", lo=0.2, hi=8.0)})
def _op_vignette(ins, ctx, amount=0.35, falloff=2.2):
    """Lens falloff. Darkens light without making the frame transparent."""
    img = ins[0](ctx.t).copy()
    y, x = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    cx, cy = (ctx.w - 1) / 2.0, (ctx.h - 1) / 2.0
    r = np.sqrt(((x - cx) / max(cx, 1)) ** 2 + ((y - cy) / max(cy, 1)) ** 2) / math.sqrt(2)
    img[..., :3] *= (1.0 - float(amount) * np.power(np.clip(r, 0, 1),
                                                    float(falloff)))[..., None]
    return img


@op("grain", "filter", inputs=("input",),
    params={"amount": prm(0.018, "noise magnitude", lo=0.0, hi=0.5),
            "seed": prm(0, "which grain"),
            "per_frame": prm(True, "reseed every frame, as film does"),
            "mono": prm(True, "one grain for all three channels")},
    dynamic=lambda p: bool(p.get("per_frame", True)))
def _op_grain(ins, ctx, amount=0.018, seed=0, per_frame=True, mono=True):
    """Sensor and film noise, scaled by coverage so empty areas stay empty."""
    img = ins[0](ctx.t)
    if amount <= 0:
        return img
    s = int(seed) + (int(round(ctx.t * max(ctx.fps, 1.0))) * 7919 if per_frame else 0)
    rng = np.random.default_rng(s)
    n = rng.standard_normal((ctx.h, ctx.w, 1 if mono else 3)).astype(F)
    al = np.clip(img[..., 3:4], 0.0, 1.0)
    lum = np.clip(img[..., :3].mean(axis=2, keepdims=True), 0.0, 1.0)
    out = img.copy()
    out[..., :3] = np.maximum(
        img[..., :3] + n * np.float32(amount) * (0.35 + 0.65 * np.sqrt(lum)) * al, 0.0)
    return out


@op("aberration", "filter", inputs=("input",),
    params={"amount": prm(1.6, "channel separation in parts per thousand",
                          lo=-20.0, hi=20.0)})
def _op_aberration(ins, ctx, amount=1.6):
    """Lens dispersion: red and blue focused at slightly different scales.

    Only the colour is rescaled; coverage is left where it was. A real lens
    would disperse the matte too, but a per-channel alpha is not something
    the rest of this graph can carry, and the visible effect is the colour.
    """
    img = ins[0](ctx.t)
    if abs(float(amount)) < 1e-6:
        return img
    y, x = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    cx, cy = (ctx.w - 1) / 2.0, (ctx.h - 1) / 2.0
    out = img.copy()
    for ch, s in ((0, 1.0 + float(amount) / 1000.0), (2, 1.0 - float(amount) / 1000.0)):
        sx = cx + (x - cx) / s
        sy = cy + (y - cy) / s
        out[..., ch] = sample(img, sx, sy, "clamp")[..., ch]
    return out


@op("crop", "filter", inputs=("input",),
    params={"left": prm(0.0, "fraction cut from the left", lo=0.0, hi=1.0),
            "top": prm(0.0, "fraction cut from the top", lo=0.0, hi=1.0),
            "right": prm(0.0, "fraction cut from the right", lo=0.0, hi=1.0),
            "bottom": prm(0.0, "fraction cut from the bottom", lo=0.0, hi=1.0),
            "feather": prm(0.0, "soften the cut, in pixels", lo=0.0)})
def _op_crop(ins, ctx, left=0.0, top=0.0, right=0.0, bottom=0.0, feather=0.0):
    """Cut the frame down. The frame keeps its size; the rest goes transparent."""
    img = ins[0](ctx.t)
    m = np.zeros((ctx.h, ctx.w, 1), F)
    x0, x1 = int(round(left * ctx.w)), ctx.w - int(round(right * ctx.w))
    y0, y1 = int(round(top * ctx.h)), ctx.h - int(round(bottom * ctx.h))
    if x1 > x0 and y1 > y0:
        m[y0:y1, x0:x1] = 1.0
    if feather > 0:
        m = gaussian(m, float(feather), "zero")
    return img * m


@op("transform", "filter", inputs=("input",),
    params={"x": prm(0.0, "horizontal move in pixels"),
            "y": prm(0.0, "vertical move in pixels"),
            "scale": prm(1.0, "uniform scale", lo=1e-3),
            "scale_y": prm(0.0, "vertical scale; 0 means follow scale"),
            "rotate": prm(0.0, "degrees, clockwise"),
            "anchor": prm([0.5, 0.5], "pivot in frame fractions"),
            "edge": prm("zero", "what lies outside",
                        choices=["zero", "clamp", "wrap"])})
def _op_transform(ins, ctx, x=0.0, y=0.0, scale=1.0, scale_y=0.0, rotate=0.0,
                  anchor=(0.5, 0.5), edge="zero"):
    """Move, scale and rotate a layer, by inverse-mapping every output pixel."""
    img = ins[0](ctx.t)
    sx = float(scale)
    sy = float(scale_y) if scale_y else sx
    th = math.radians(float(rotate))
    if abs(x) < 1e-9 and abs(y) < 1e-9 and abs(sx - 1) < 1e-9 \
            and abs(sy - 1) < 1e-9 and abs(th) < 1e-12:
        return img
    ax, ay = float(anchor[0]) * ctx.w, float(anchor[1]) * ctx.h
    oy, ox = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    px = ox - ax - float(x)
    py = oy - ay - float(y)
    ct, st = math.cos(-th), math.sin(-th)
    rx = px * ct - py * st
    ry = px * st + py * ct
    return sample(img, rx / max(sx, 1e-6) + ax, ry / max(sy, 1e-6) + ay, edge)


@op("distort", "filter", inputs=("input",),
    params={"kind": prm("ripple", "which distortion",
                        choices=["ripple", "swirl", "lens", "noise"]),
            "amount": prm(8.0, "strength: pixels, or degrees for swirl"),
            "scale": prm(60.0, "wavelength or feature size in pixels", lo=1e-3),
            "centre": prm([0.5, 0.5], "where it is centred, in frame fractions"),
            "phase": prm(0.0, "advances the pattern; animate this to move it"),
            "seed": prm(0, "which noise, for kind=noise"),
            "edge": prm("clamp", "what lies outside",
                        choices=["clamp", "zero", "wrap"])})
def _op_distort(ins, ctx, kind="ripple", amount=8.0, scale=60.0, centre=(0.5, 0.5),
                phase=0.0, seed=0, edge="clamp"):
    """Bend the picture: water ripple, swirl, lens barrel, or noise warp."""
    img = ins[0](ctx.t)
    if abs(float(amount)) < 1e-9:
        return img
    oy, ox = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    cx, cy = float(centre[0]) * ctx.w, float(centre[1]) * ctx.h
    dx, dy = ox - cx, oy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-6
    if kind == "ripple":
        d = float(amount) * np.sin(2 * math.pi * (r / float(scale) - float(phase)))
        return sample(img, ox + dx / r * d, oy + dy / r * d, edge)
    if kind == "swirl":
        a = math.radians(float(amount)) * np.exp(-r / max(float(scale), 1e-6))
        ca, sa = np.cos(a), np.sin(a)
        return sample(img, cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, edge)
    if kind == "lens":
        n = r / max(float(scale), 1e-6)
        k = 1.0 + float(amount) * 1e-3 * n * n
        return sample(img, cx + dx * k, cy + dy * k, edge)
    if kind == "noise":
        s = 1.0 / max(float(scale), 1e-6)
        z = np.full_like(ox, float(phase))
        nx = _noise.fbm(ox * s, oy * s, z, octaves=3, seed=int(seed)) - 0.5
        ny = _noise.fbm(ox * s, oy * s, z, octaves=3, seed=int(seed) + 7717) - 0.5
        return sample(img, ox + nx * 2 * float(amount), oy + ny * 2 * float(amount), edge)
    raise ValueError(f"unknown distort kind {kind!r}")


@op("displace", "filter", inputs=("input", "map"),
    params={"amount": prm(12.0, "maximum shift in pixels"),
            "edge": prm("clamp", "what lies outside",
                        choices=["clamp", "zero", "wrap"])})
def _op_displace(ins, ctx, amount=12.0, edge="clamp"):
    """Push pixels around using another layer: red moves x, green moves y."""
    img = ins[0](ctx.t)
    mp = ins[1](ctx.t)
    oy, ox = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    dx = (mp[..., 0] - 0.5) * 2.0 * float(amount)
    dy = (mp[..., 1] - 0.5) * 2.0 * float(amount)
    return sample(img, ox + dx, oy + dy, edge)


@op("matte", "filter", inputs=("input", "matte"),
    params={"source": prm("alpha", "which channel of the matte to use",
                          choices=["alpha", "luma", "red"]),
            "invert": prm(False, "keep what the matte hides instead")})
def _op_matte(ins, ctx, source="alpha", invert=False):
    """Hold one layer out with another. Premultiplied, so this is a multiply."""
    img = ins[0](ctx.t)
    m = ins[1](ctx.t)
    if source == "alpha":
        k = m[..., 3:4]
    elif source == "red":
        k = m[..., 0:1]
    else:
        k = (m[..., :3] * np.array([0.2126, 0.7152, 0.0722], F)).sum(2, keepdims=True)
    k = np.clip(k, 0.0, 1.0)
    if invert:
        k = 1.0 - k
    return img * k


@op("key", "filter", inputs=("input",),
    params={"backing": prm(None, "the screen colour; measured when omitted", kind="any"),
            "tolerance": prm(None, "how far from the backing still keys", kind="any"),
            "core": prm(0.35, "beyond this distance the pixel is fully opaque",
                        lo=0.0, hi=2.0),
            "choke": prm(0.0, "shrink the matte, in pixels"),
            "soften": prm(0.0, "feather the matte, in pixels"),
            "fill_holes": prm(64, "fill subject holes up to this many pixels", lo=0),
            "drop_specks": prm(64, "drop backing specks up to this many pixels", lo=0),
            "unmix": prm(True, "recover the edge colour the backing was mixed into"),
            "despill": prm(True, "remove backing light from the subject")})
def _op_key(ins, ctx, backing=None, tolerance=None, core=0.35, choke=0.0,
            soften=0.0, fill_holes=64, drop_specks=64, unmix=True, despill=True):
    """Pull a matte off a green or blue screen. The whole of `key.py`, as a node.

    `key.py` works on encoded sRGB because that is what a plate arrives as, so
    the layer is decoded on the way out rather than the maths being bent.
    """
    from . import key as _key
    img = ins[0](ctx.t)
    al0 = np.clip(img[..., 3:4], 0.0, 1.0)
    straight = np.where(al0 > 1e-6, img[..., :3] / np.maximum(al0, 1e-6), 0.0)
    plate = np.clip(_linear_to_srgb(straight).astype(np.float64), 0.0, 1.0)
    col = backing if backing is not None else _key.suggest(plate)["colour"]
    a = _key.chroma(plate, colour=col, tolerance=tolerance, core=float(core))
    a = _key.clean_matte(a, fill_holes=int(fill_holes), drop_specks=int(drop_specks),
                         choke=float(choke), soften=float(soften))
    fg = _key.unmix(plate, a, col) if unmix else plate
    if despill:
        fg = _key.despill(fg, a, col)
    a = (a * al0[..., 0]).astype(np.float64)
    out = np.empty((ctx.h, ctx.w, 4), F)
    out[..., :3] = _srgb_to_linear(np.asarray(fg, F)) * np.asarray(a, F)[..., None]
    out[..., 3] = np.asarray(a, F)
    return out


# ---------------------------------------------------------------------------
# composites
# ---------------------------------------------------------------------------
@op("over", "composite", inputs=("layers",), varargs=True, params={})
def _op_over(ins, ctx):
    """Stack layers, first at the bottom.

    This is the whole argument for premultiplied alpha in one line: no
    division, no special case for empty pixels, and the result is itself
    premultiplied so it can be stacked again.
    """
    out = blank(ctx.w, ctx.h)
    for f in ins:
        top = f(ctx.t)
        out = top + out * (1.0 - np.clip(top[..., 3:4], 0.0, 1.0))
    return out.astype(F)


_BLEND = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "screen": lambda a, b: a + b - a * b,
    "difference": lambda a, b: np.abs(a - b),
    "max": np.maximum,
    "min": np.minimum,
}


@op("blend", "composite", inputs=("a", "b"),
    params={"mode": prm("add", "how the two are combined", choices=sorted(_BLEND)),
            "amount": prm(1.0, "how far from a towards the result", lo=0.0, hi=1.0)})
def _op_blend(ins, ctx, mode="add", amount=1.0):
    """Combine two layers arithmetically, in linear light.

    `multiply` and `screen` act on the *straight* colour, because a multiply
    weighted by coverage is not a multiply; `add`, `max` and the rest act on
    premultiplied light, where addition is what emitted light actually does.
    """
    a = ins[0](ctx.t)
    b = ins[1](ctx.t)
    if mode not in _BLEND:
        raise ValueError(f"unknown blend mode {mode!r}")
    k = float(np.clip(amount, 0.0, 1.0))
    al = np.clip(np.maximum(a[..., 3:4], b[..., 3:4]), 0.0, 1.0)
    if mode in ("multiply", "screen", "difference"):
        sa = np.where(a[..., 3:4] > 1e-6, a[..., :3] / np.maximum(a[..., 3:4], 1e-6), 0.0)
        sb = np.where(b[..., 3:4] > 1e-6, b[..., :3] / np.maximum(b[..., 3:4], 1e-6), 0.0)
        rgb = _BLEND[mode](sa, sb) * al
    else:
        rgb = _BLEND[mode](a[..., :3], b[..., :3])
    out = np.empty_like(a)
    out[..., :3] = np.maximum(rgb, 0.0)
    out[..., 3] = al[..., 0]
    return (a * (1.0 - k) + out * k).astype(F)


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------
@op("retime", "time", inputs=("input",),
    params={"speed": prm(1.0, "rate the branch above runs at"),
            "offset": prm(0.0, "seconds added before asking"),
            "hold": prm(False, "freeze: always ask for `offset`")},
    frozen=lambda p: bool(p.get("hold", False)))
def _op_retime(ins, ctx, speed=1.0, offset=0.0, hold=False):
    """Run everything above this node at a different rate, or freeze it.

    Nothing is interpolated. The branch is simply *asked for a different
    instant*, so a half-speed shot is exact rather than reconstructed. A
    frame-array compositor cannot do this, and a frozen branch stops being
    time-varying at all, so the whole subtree above it is rendered once.
    """
    t = float(offset) if hold else float(ctx.t) * float(speed) + float(offset)
    return ins[0](t)


@op("echo", "time", inputs=("input",),
    params={"taps": prm(4, "how many past samples", lo=0, hi=32),
            "spacing": prm(0.04, "seconds between samples", lo=0.0),
            "decay": prm(0.6, "opacity multiplier per step back", lo=0.0, hi=1.0),
            "mode": prm("over", "over or add", choices=["over", "add"])})
def _op_echo(ins, ctx, taps=4, spacing=0.04, decay=0.6, mode="over"):
    """A motion trail sampled from the past rather than accumulated.

    Because the branch is a function of time, the trail can be asked for
    instants that fall between frames, and asking for frame 50 does not
    require having rendered frames 1 to 49.
    """
    n = int(taps)
    if n <= 0 or spacing <= 0:
        return ins[0](ctx.t)
    out = blank(ctx.w, ctx.h)
    for k in range(n, 0, -1):
        past = ins[0](float(ctx.t) - k * float(spacing)) * np.float32(decay ** k)
        out = (past + out * (1.0 - np.clip(past[..., 3:4], 0.0, 1.0))
               if mode == "over" else out + past)
    now = ins[0](ctx.t)
    return (now + out * (1.0 - np.clip(now[..., 3:4], 0.0, 1.0))
            if mode == "over" else (out + now)).astype(F)


# ---------------------------------------------------------------------------
# tracking: a measured path becomes a layer's motion
# ---------------------------------------------------------------------------
def track_path(rows) -> list:
    """Normalise a measured track into [[t, x, y], ...].

    Accepts `vision.track()` rows directly -- the ones with `cx`/`cy` -- and
    drops the frames where the feature was not found, because a missing
    position is not the same as a position of zero.
    """
    out = []
    for r in rows or []:
        if isinstance(r, dict):
            x, y = r.get("cx", r.get("x")), r.get("cy", r.get("y"))
            if x is None or y is None:
                continue
            out.append([float(r.get("t", r.get("i", 0))), float(x), float(y)])
        else:
            out.append([float(r[0]), float(r[1]), float(r[2])])
    return sorted(out)


def _at_path(path, t):
    if not path:
        return None
    if t <= path[0][0]:
        return path[0][1], path[0][2]
    if t >= path[-1][0]:
        return path[-1][1], path[-1][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
    return path[-1][1], path[-1][2]


def _smooth_path(path, window):
    w = int(window)
    if w < 2 or len(path) < 3:
        return path
    xs = np.asarray([p[1] for p in path], np.float64)
    ys = np.asarray([p[2] for p in path], np.float64)
    k = np.ones(w) / w
    pad = w // 2
    sx = np.convolve(np.pad(xs, pad, mode="edge"), k, "same")[pad:pad + len(xs)]
    sy = np.convolve(np.pad(ys, pad, mode="edge"), k, "same")[pad:pad + len(ys)]
    return [[p[0], float(a), float(b)] for p, a, b in zip(path, sx, sy)]


@op("pin", "filter", inputs=("input",),
    params={"track": prm([], "[[t, x, y], ...] or vision.track() rows", kind="list"),
            "anchor": prm(None, "the point that follows; the track's start by default",
                          kind="any"),
            "smooth": prm(0, "average the path over this many samples", lo=0),
            "stabilise": prm(False, "hold the feature still instead of following it"),
            "scale": prm(1.0, "how much of the measured motion to apply"),
            "edge": prm("zero", "what lies outside",
                        choices=["zero", "clamp", "wrap"])},
    dynamic=lambda p: len({(x, y) for _, x, y in track_path(p.get("track") or [])}) > 1)
def _op_pin(ins, ctx, track=(), anchor=None, smooth=0, stabilise=False, scale=1.0,
            edge="zero"):
    """Attach a layer to something that was measured moving -- or lock onto it.

    Hand it `vision.track()` output. By default the layer rides the path, so
    a label stays on a moving object. With `stabilise=True` the shift is
    inverted and the *plate* moves instead, which holds the tracked feature
    still: the same measurement, read in the other direction.
    """
    img = ins[0](ctx.t)
    path = _smooth_path(track_path(track), smooth)
    if not path:
        return img
    here = _at_path(path, float(ctx.t))
    base = (float(anchor[0]), float(anchor[1])) if anchor is not None \
        else (path[0][1], path[0][2])
    dx = (here[0] - base[0]) * float(scale)
    dy = (here[1] - base[1]) * float(scale)
    if stabilise:
        dx, dy = -dx, -dy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return img
    oy, ox = np.mgrid[0:ctx.h, 0:ctx.w].astype(np.float32)
    return sample(img, ox - dx, oy - dy, edge)


# ---------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------
@dataclass
class Node:
    """One operation in the graph, with its wiring and its settings."""
    name: str
    op: str
    params: dict = field(default_factory=dict)
    inputs: list = field(default_factory=list)

    def __repr__(self):
        return f"<fx.Node {self.name}: {self.op}>"


@dataclass(frozen=True)
class Fault:
    """Something wrong with the graph, found without rendering anything."""
    node: str
    key: str
    severity: str                   # error | warning
    message: str
    fix: str = ""

    def __str__(self):
        where = f"{self.node}/" if self.node else ""
        return (f"{self.severity:<7} {where}{self.key}: {self.message}"
                + (f"\n          fix: {self.fix}" if self.fix else ""))


def _closest(name, options):
    best, score = None, 0.0
    for o in options:
        common = len(set(name) & set(o))
        s = common / max(len(set(name) | set(o)), 1)
        if s > score:
            best, score = o, s
    return best if score > 0.45 else None


class Graph:
    """A composite: nodes, wiring, and one output -- still a function of time."""

    ss = 1                       # a graph has no supersampling of its own

    def __init__(self, width=854, height=480, fps=24.0, duration=None,
                 bg="#000000", name="comp"):
        self.name = str(name)
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.duration = float(duration) if duration else None
        self.bg = bg
        self.nodes: dict[str, Node] = {}
        self._out = None
        self._dirty = True
        self._faults: list[Fault] = []
        self._static_result: dict[str, np.ndarray] = {}
        self._static_flag: dict[str, bool] = {}
        self._cache: dict = {}
        self._cache_limit = 96
        self._active: set = set()
        self.stats = {"evaluated": 0, "frame_hits": 0, "static_hits": 0}

    # -- building ----------------------------------------------------------
    def _unique(self, stem):
        i = 1
        while f"{stem}{i}" in self.nodes:
            i += 1
        return f"{stem}{i}"

    def _ref(self, v):
        """Anything that can be an input -> the name of a node in this graph."""
        if isinstance(v, Node):
            if self.nodes.get(v.name) is not v:
                raise ValueError(f"{v.name} is not a node of this graph")
            return v.name
        if isinstance(v, str):
            if v in self.nodes:
                return v
            if "." in v or "/" in v or "\\" in v:
                return self.add("source", src=v).name
            raise KeyError(f"no node named {v!r}; add it before wiring it up")
        if v is None:
            return None
        return self.add("source", src=v).name

    def add(self, kind, /, name=None, **params) -> Node:
        """Add a node. Inputs are passed by port name: ``input=``, ``layers=``.

        The operator is positional-only, so an operator may have a parameter
        called `kind` -- `gradient` does -- without the two colliding. `name`
        is reserved for the node's own name.
        """
        if kind not in OPS:
            near = _closest(kind, OPS)
            raise KeyError(f"no operator {kind!r}"
                           + (f"; did you mean {near!r}?" if near else
                              f"; have: {', '.join(ops())}"))
        o = OPS[kind]
        name = str(name) if name else self._unique(kind)
        if name in self.nodes:
            raise ValueError(f"a node named {name!r} is already in the graph")
        self.nodes[name] = Node(name, kind, {}, [])      # placeholder for _ref
        try:
            inputs = []
            if o.varargs:
                vals = params.pop(o.inputs[0], None)
                # Only a list or tuple is a stack of layers. An ndarray is
                # iterable and would otherwise be taken apart row by row.
                if vals is None:
                    vals = []
                elif not isinstance(vals, (list, tuple)):
                    vals = [vals]
                inputs = [self._ref(v) for v in vals]
            else:
                for port in o.inputs:
                    inputs.append(self._ref(params.pop(port))
                                  if port in params else None)
        except Exception:           # roll the placeholder back, then re-raise
            del self.nodes[name]
            raise
        node = Node(name, kind, {k: _resolve(v) for k, v in params.items()}, inputs)
        self.nodes[name] = node
        self._invalidate()
        if self._out is None:
            self._out = name
        return node

    def connect(self, src, dst, port=None):
        """Wire `src` into `dst`'s port (the first free one by default)."""
        d = self.nodes[dst.name if isinstance(dst, Node) else dst]
        o = OPS[d.op]
        s = self._ref(src)
        if o.varargs:
            d.inputs.append(s)
        else:
            i = (o.inputs.index(port) if port is not None else
                 next((k for k, v in enumerate(d.inputs) if v is None), 0))
            while len(d.inputs) <= i:
                d.inputs.append(None)
            d.inputs[i] = s
        self._invalidate()
        return d

    def set(self, node, **params):
        """Change a node's parameters."""
        n = self.nodes[node.name if isinstance(node, Node) else node]
        n.params.update({k: _resolve(v) for k, v in params.items()})
        self._invalidate()
        return n

    def output(self, node=None):
        """Name the node whose picture is the graph's picture."""
        if node is None:
            return self._out
        self._out = node.name if isinstance(node, Node) else str(node)
        self._invalidate()
        return self._out

    def _invalidate(self):
        self._dirty = True
        self._static_result.clear()
        self._static_flag.clear()
        self._cache.clear()

    # -- structure ---------------------------------------------------------
    def order(self, root=None) -> list[str]:
        """The nodes feeding `root`, parents before children. Cycles raise."""
        root = root or self._out
        seen, out, stack = set(), [], set()

        def walk(n):
            if n is None or n not in self.nodes:
                return
            if n in stack:
                raise RuntimeError(f"the graph has a cycle through {n!r}")
            if n in seen:
                return
            stack.add(n)
            for i in self.nodes[n].inputs:
                walk(i)
            stack.discard(n)
            seen.add(n)
            out.append(n)
        walk(root)
        return out

    def consumers(self, name) -> list[str]:
        return sorted(k for k, v in self.nodes.items() if name in v.inputs)

    def static(self, name) -> bool:
        """True when nothing above this node varies with time.

        A static node is evaluated once for an entire render instead of once
        per frame, which is where most of a comp's cost usually hides: a
        graded, blurred, vignetted background does not change just because
        the actor in front of it does.
        """
        if name in self._static_flag:
            return self._static_flag[name]
        self._static_flag[name] = False            # cycles are not static
        n = self.nodes.get(name)
        if n is None:
            return True
        o = OPS.get(n.op)
        if o is None:
            return False
        if o.frozen and o.frozen(self._literals(n)):
            self._static_flag[name] = True
            return True
        ok = not any(callable(v) for v in n.params.values())
        if ok and o.dynamic and o.dynamic(self._literals(n)):
            ok = False
        if ok:
            ok = all(self.static(i) for i in n.inputs if i)
        self._static_flag[name] = ok
        return ok

    @staticmethod
    def _literals(n):
        return {k: v for k, v in n.params.items() if not callable(v)}

    # -- evaluation --------------------------------------------------------
    def _remember(self, key, val):
        self._cache[key] = val
        if len(self._cache) > self._cache_limit:
            for k in list(self._cache)[:len(self._cache) - self._cache_limit]:
                self._cache.pop(k, None)

    def _eval(self, name, t) -> np.ndarray:
        if name is None or name not in self.nodes:
            return blank(self.width, self.height)
        if name in self._static_result:
            self.stats["static_hits"] += 1
            return self._static_result[name]
        key = (name, float(t))
        got = self._cache.get(key)
        if got is not None:
            self.stats["frame_hits"] += 1
            return got
        if key in self._active:
            raise RuntimeError(f"the graph has a cycle through {name!r}")
        if len(self._active) > MAX_DEPTH:
            # A cycle through `retime` asks for a different instant each hop,
            # so the per-instant guard above never fires on it. check() finds
            # it structurally and at() refuses; this is the backstop for
            # strict=False.
            raise RuntimeError(
                f"evaluation went {MAX_DEPTH} deep at {name!r}: "
                "the graph is almost certainly cyclic")
        self._active.add(key)
        try:
            n = self.nodes[name]
            o = OPS[n.op]
            ins = [(lambda tt, _i=i: self._eval(_i, tt)) for i in n.inputs]
            ctx = Ctx(float(t), self.width, self.height, self.fps, self)
            kw = {k: value(v, t) for k, v in n.params.items() if k in o.params}
            full = dict((k, v["default"]) for k, v in o.params.items())
            full.update(kw)
            out = o.fn(ins, ctx, **full)
        finally:
            self._active.discard(key)
        out = np.asarray(out, F)
        if out.shape != (self.height, self.width, 4):
            out = fit_frame(out, self.width, self.height, "stretch")
        self.stats["evaluated"] += 1
        if self.static(name):
            self._static_result[name] = out
        else:
            self._remember(key, out)
        return out

    def validate(self, strict=True):
        """Run `check()` once and refuse to render a graph with errors."""
        if self._dirty:
            self._faults = self.check()
            self._dirty = False
        if strict:
            bad = [f for f in self._faults if f.severity == "error"]
            if bad:
                raise ValueError("this graph will not render:\n" +
                                 "\n".join(str(f) for f in bad))
        return self._faults

    def rgba(self, t, strict=True) -> np.ndarray:
        """The frame at `t` as linear premultiplied RGBA -- the wire format."""
        self.validate(strict)
        self._cache.clear()
        return self._eval(self._out, float(t))

    def at(self, t, bg=None, strict=True) -> np.ndarray:
        """The frame at `t` as encoded sRGB in 0..1, over the graph's background."""
        return to_display(self.rgba(t, strict), bg=(self.bg if bg is None else bg))

    def image(self, t, alpha=False, bg=None):
        """The frame at `t` as a PIL image."""
        from PIL import Image
        if alpha:
            a = to_display(self.rgba(t), bg=None, straight=True)
            return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8),
                                   "RGBA")
        a = self.at(t, bg=bg)
        return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")

    # -- the Scene interface, so a comp is a shot anywhere ------------------
    # A Graph answers everything `anim.Scene` does, with the same signatures
    # and the same return types, so `Timeline`, the contact sheets, `probe`,
    # `vision.track` and the preview server all take one without knowing it
    # is not a scene.
    @property
    def frame_count(self) -> int:
        return max(1, int(round((self.duration or 1.0) * self.fps)))

    def time_at(self, i: int) -> float:
        return i / self.fps

    def render_time(self, t, scale=1.0, ss=None, index=None):
        """Render at an exact instant, not snapped to a frame index."""
        img = self.image(float(t))
        if scale != 1.0:
            from PIL import Image
            img = img.resize((max(1, int(self.width * scale)),
                              max(1, int(self.height * scale))), Image.LANCZOS)
        return img

    def render_frame(self, i: int, scale=1.0, ss=None):
        return self.render_time(self.time_at(i), scale=scale)

    def render_at(self, t: float, **kw):
        return self.render_frame(int(round(t * self.fps)), **kw)

    def frames(self, scale=1.0, ss=None, indices=None):
        rng = range(self.frame_count) if indices is None else indices
        for i in rng:
            yield self.render_frame(i, scale=scale)

    def info(self) -> dict:
        try:
            live = self.order() if self._out in self.nodes else []
        except RuntimeError:                       # a cycle: still describable
            live = []
        return {"name": self.name, "width": self.width, "height": self.height,
                "fps": self.fps, "duration": round(self.duration or 0.0, 4),
                "frames": self.frame_count, "bg": self.bg, "ss": 1,
                "nodes": len(self.nodes), "reachable": len(live),
                "static_nodes": sum(1 for k in live if self.static(k)),
                "output": self._out}

    def write(self, path, fps=None):
        """Render every frame and encode it."""
        import os
        if self.duration is None:
            raise ValueError("set duration= on the graph before writing it")
        fps = float(fps or self.fps)
        self.validate(True)
        frames = list(self.frames())
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        low = str(path).lower()
        if low.endswith(".gif"):
            from .codec.gif import write_gif
            write_gif(frames, path, fps=fps)
        elif low.endswith((".png", ".apng")):
            from .codec.apng import write_apng
            write_apng(frames, path, fps=fps)
        else:
            from .codec.ffmpeg import write_video
            write_video(frames, path, fps=fps)
        return {"file": path, "frames": len(frames), "fps": fps, **self.cost()}

    # -- checking, before anything is rendered -----------------------------
    def check(self) -> list[Fault]:
        """Every fault that can be found without computing a pixel.

        Cheap on purpose. A hundred-frame comp costs minutes to look at and
        microseconds to interrogate, so the faults that are structural --
        cycles, dangling inputs, misspelt parameters, values outside their
        range -- should never be discovered by watching a render.
        """
        import os
        f: list[Fault] = []
        if not self.nodes:
            return [Fault("", "empty", "error", "the graph has no nodes",
                          "add at least a source and an output")]
        if not self._out or self._out not in self.nodes:
            f.append(Fault("", "output", "error",
                           f"no output node ({self._out!r} is not in the graph)",
                           "call g.output(node)"))
        try:
            reachable = set(self.order())
        except RuntimeError as e:
            return f + [Fault("", "cycle", "error", str(e),
                              "a node cannot feed itself, even indirectly")]

        for name, n in sorted(self.nodes.items()):
            o = OPS.get(n.op)
            if o is None:
                f.append(Fault(name, "operator", "error",
                               f"unknown operator {n.op!r}",
                               f"one of: {', '.join(ops())}"))
                continue
            # wiring
            if o.varargs:
                if not n.inputs:
                    f.append(Fault(name, "inputs", "error",
                                   f"{n.op} has nothing to composite",
                                   "pass layers=[...]"))
                elif len(n.inputs) == 1:
                    f.append(Fault(name, "inputs", "warning",
                                   f"{n.op} has one layer, so it does nothing",
                                   "give it a background, or drop the node"))
            else:
                for port, src in zip(o.inputs, list(n.inputs) + [None] * len(o.inputs)):
                    if src is None:
                        f.append(Fault(name, f"input:{port}", "error",
                                       f"{n.op}.{port} is not connected",
                                       f"g.connect(something, {name!r}, {port!r})"))
                    elif src not in self.nodes:
                        f.append(Fault(name, f"input:{port}", "error",
                                       f"{port} points at {src!r}, which is gone",
                                       "rewire it"))
            # parameters
            for k, v in sorted(n.params.items()):
                if k not in o.params:
                    near = _closest(k, o.params)
                    f.append(Fault(name, f"param:{k}", "error",
                                   f"{n.op} has no parameter {k!r}",
                                   (f"did you mean {near!r}?" if near else
                                    f"it takes: {', '.join(sorted(o.params)) or 'none'}")))
                    continue
                spec = o.params[k]
                lit = v
                if callable(v) and spec["type"] == "any":
                    continue            # a scene or an array, not an animation
                if callable(v):
                    try:
                        lit = v(0.0)
                    except Exception:                      # noqa: BLE001
                        f.append(Fault(name, f"param:{k}", "error",
                                       "the animation for this parameter raised",
                                       "check its keys and range"))
                        continue
                if spec["choices"] and lit not in spec["choices"]:
                    f.append(Fault(name, f"param:{k}", "error",
                                   f"{lit!r} is not a choice for {k}",
                                   f"one of: {', '.join(map(str, spec['choices']))}"))
                if spec["type"] == "number" and isinstance(lit, (int, float)) \
                        and not isinstance(lit, bool):
                    if spec["min"] is not None and lit < spec["min"]:
                        f.append(Fault(name, f"param:{k}", "error",
                                       f"{k}={lit} is below the minimum {spec['min']}",
                                       "raise it"))
                    if spec["max"] is not None and lit > spec["max"]:
                        f.append(Fault(name, f"param:{k}", "error",
                                       f"{k}={lit} is above the maximum {spec['max']}",
                                       "lower it"))
                elif spec["type"] == "number" and isinstance(lit, str):
                    f.append(Fault(name, f"param:{k}", "error",
                                   f"{k} wants a number and got the string {lit!r}",
                                   "drop the quotes"))
            # things only this operator can know
            if n.op == "source":
                src = n.params.get("src")
                if src is None:
                    f.append(Fault(name, "param:src", "error",
                                   "source has no src", "pass a path, array or scene"))
                elif isinstance(src, str) and not os.path.exists(src):
                    f.append(Fault(name, "param:src", "error",
                                   f"{src!r} does not exist", "check the path"))
            if n.op in ("blur", "glow") and not callable(n.params.get("radius")) \
                    and float(n.params.get("radius", OPS[n.op].params["radius"]["default"])) <= 0:
                f.append(Fault(name, "param:radius", "warning",
                               f"{n.op} with radius 0 does nothing",
                               "give it a radius, or remove the node"))
            if n.op == "key" and n.inputs and n.inputs[0] in self.nodes \
                    and self.nodes[n.inputs[0]].op == "key":
                f.append(Fault(name, "double-key", "warning",
                               "keying something already keyed",
                               "key once, then clean the matte with choke/soften"))
            if name not in reachable:
                f.append(Fault(name, "orphan", "warning",
                               "nothing downstream uses this node",
                               f"wire it in, or it is dead weight"))
        return f

    def faults(self, severity=None) -> list[Fault]:
        got = self.check()
        return [x for x in got if severity is None or x.severity == severity]

    def profile(self, t=0.0) -> list[dict]:
        """Render one frame and report what each node cost and what it changed.

        The second number is the one worth having. A node that took 40 ms and
        changed 0.0% of the picture is a mistake you can see in text -- a
        glow thresholded above every highlight in the shot, a matte that is
        empty, a blur of radius zero -- and finding it this way costs one
        frame instead of a screenshot and a judgement call.
        """
        self.validate(False)
        self._static_result.clear()
        self._cache.clear()
        rows = []
        done = {}
        for name in self.order():
            n = self.nodes[name]
            o = OPS[n.op]
            ins = [(lambda tt, _i=i: done.get(_i, blank(self.width, self.height)))
                   for i in n.inputs]
            ctx = Ctx(float(t), self.width, self.height, self.fps, self)
            kw = dict((k, v["default"]) for k, v in o.params.items())
            kw.update({k: value(v, t) for k, v in n.params.items() if k in o.params})
            t0 = _time.perf_counter()
            try:
                out = np.asarray(o.fn(ins, ctx, **kw), F)
                err = None
            except Exception as e:                        # noqa: BLE001
                out, err = blank(self.width, self.height), f"{type(e).__name__}: {e}"
            ms = (_time.perf_counter() - t0) * 1000.0
            done[name] = out
            row = {"node": name, "op": n.op, "ms": round(ms, 2),
                   "static": self.static(name),
                   "alpha": round(float(np.clip(out[..., 3], 0, 1).mean()), 4)}
            if err:
                row["error"] = err
            if n.inputs and n.inputs[0] in done:
                d = np.abs(out - done[n.inputs[0]])
                row["changed"] = round(float((d.max(axis=2) > 1 / 255.0).mean()), 4)
                row["delta"] = round(float(d.mean()), 5)
            rows.append(row)
        total = sum(r["ms"] for r in rows) or 1.0
        for r in rows:
            r["share"] = round(r["ms"] / total, 3)
        self._static_result.clear()
        self._cache.clear()
        return rows

    def cost(self, frames=None) -> dict:
        """What the caching is worth on this graph, in node evaluations."""
        n = int(frames or self.frame_count)
        try:
            live = self.order()
        except RuntimeError:
            return {"error": "the graph has a cycle"}
        static = [k for k in live if self.static(k)]
        naive = len(live) * n
        planned = len(static) + (len(live) - len(static)) * n
        return {"nodes": len(self.nodes), "reachable": len(live),
                "static_nodes": len(static), "frames": n,
                "evaluations_without_cache": naive,
                "evaluations_planned": planned,
                "saved": round(1.0 - planned / max(naive, 1), 3),
                "measured": dict(self.stats)}

    def tree(self) -> str:
        """The graph as indented text: the cheapest way to read a comp."""
        lines = []
        seen = set()

        def walk(name, depth, port=""):
            n = self.nodes.get(name)
            if n is None:
                lines.append("  " * depth + f"{port}<missing>")
                return
            mark = "" if self.static(name) else " *"
            shown = {k: (getattr(v, "fx_anim", {"anim": "fn"})["anim"] + "()"
                         if callable(v) else v)
                     for k, v in n.params.items() if k != "src"}
            if "src" in n.params:
                s = n.params["src"]
                shown["src"] = s if isinstance(s, str) else type(s).__name__
            args = ", ".join(f"{k}={v!r}" for k, v in sorted(shown.items()))
            if name in seen:
                lines.append("  " * depth + f"{port}{name} (shared)")
                return
            seen.add(name)
            lines.append("  " * depth + f"{port}{name}: {n.op}({args}){mark}")
            o = OPS.get(n.op)
            for i, src in enumerate(n.inputs):
                p = (f"{o.port(i)}: " if o and not o.varargs and i < len(o.inputs)
                     else "")
                walk(src, depth + 1, p)
        walk(self._out, 0)
        lines.append("")
        lines.append("* = re-evaluated every frame; the rest are computed once")
        return "\n".join(lines)

    # -- serialisation -----------------------------------------------------
    def to_dict(self) -> dict:
        """The whole comp as JSON-able data, animation included."""
        runtime = []
        out = {"name": self.name, "width": self.width, "height": self.height,
               "fps": self.fps, "duration": self.duration, "bg": self.bg,
               "output": self._out, "nodes": []}
        for name, n in self.nodes.items():
            ps = {}
            for k, v in n.params.items():
                if callable(v):
                    ps[k] = getattr(v, "fx_anim", None)
                    if ps[k] is None:
                        runtime.append(f"{name}.{k}")
                        ps[k] = None
                    continue
                try:
                    json.dumps(v)
                    ps[k] = v
                except TypeError:
                    runtime.append(f"{name}.{k}")
                    ps[k] = None
            out["nodes"].append({"name": name, "op": n.op,
                                 "inputs": list(n.inputs), "params": ps})
        if runtime:
            out["runtime_only"] = sorted(runtime)
        return out

    def to_json(self, indent=2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def __len__(self):
        return len(self.nodes)

    def __repr__(self):
        return (f"<fx.Graph {self.width}x{self.height} @{self.fps:g}fps "
                f"{len(self.nodes)} nodes -> {self._out!r}>")


def from_dict(d, sources=None) -> Graph:
    """Rebuild a graph from `to_dict()` output.

    `sources` supplies anything that could not be written down -- a Scene, an
    array -- by node name or by ``node.param``.
    """
    g = Graph(d.get("width", 854), d.get("height", 480), d.get("fps", 24.0),
              d.get("duration"), d.get("bg", "#000000"), d.get("name", "comp"))
    sources = sources or {}
    for spec in d.get("nodes", []):
        n = Node(spec["name"], spec["op"],
                 {k: _resolve(v) for k, v in (spec.get("params") or {}).items()},
                 list(spec.get("inputs") or []))
        for k in list(n.params):
            key = f"{spec['name']}.{k}"
            if key in sources:
                n.params[k] = sources[key]
            elif k == "src" and spec["name"] in sources:
                n.params[k] = sources[spec["name"]]
        g.nodes[spec["name"]] = n
    g._out = d.get("output")
    g._invalidate()
    return g


def from_json(s, sources=None) -> Graph:
    return from_dict(json.loads(s), sources)


def format_faults(faults) -> str:
    if not faults:
        return "no faults"
    bad = sum(1 for f in faults if f.severity == "error")
    head = f"{bad} error{'s' * (bad != 1)}, {len(faults) - bad} warning" \
           f"{'s' * (len(faults) - bad != 1)}"
    return head + "\n" + "\n".join(str(f) for f in faults)
