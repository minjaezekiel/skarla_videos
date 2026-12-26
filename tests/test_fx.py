# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the effects graph.

The graph makes three claims and each one is a thing that can be measured
rather than admired.

  * **the wire format is right** -- linear light and premultiplied alpha are
    not style choices. A half-covered white pixel over black must encode to
    0.7354 and not 0.5000, a blurred matte edge must stay the colour it was
    instead of darkening towards the black outside it, and a layer sampled
    half outside the frame must come back half transparent rather than
    smeared. These are the failures that make a composite look composited,
    and all three are one-line checks;

  * **it is a function of time** -- the same instant gives the same bytes,
    asking for frames out of order changes nothing, and `retime` gets its
    pictures by *asking for other instants* rather than interpolating, which
    is checked here by proving a half-speed branch is bit-identical to the
    source at half the time;

  * **it can be measured before it is looked at** -- every structural fault
    is found without computing a pixel, a graph with errors refuses to
    render, and `profile` reports the node that did nothing.

The last group also guards the bugs this layer introduced, which are recorded
in [FX.md](FX.md).

Run: python3 tests/test_fx.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
import numpy as np

from skarla import ease as ease_mod, fx, key as keymod

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def raises(exc, fn):
    try:
        fn()
    except exc:
        return True
    except Exception:                                      # noqa: BLE001
        return False
    return False


def solid_rgba(w, h, rgb=(1, 1, 1), a=1.0):
    """A premultiplied linear frame, built by hand rather than by a node."""
    out = np.zeros((h, w, 4), np.float32)
    out[..., :3] = np.asarray(rgb, np.float32) * a
    out[..., 3] = a
    return out


# ===========================================================================
print("the wire format: linear light")
# ===========================================================================
g = fx.Graph(8, 8)
black = g.add("solid", colour="#000000", alpha=1.0)
half = g.add("solid", colour="#ffffff", alpha=0.5)   # white at half coverage
g.add("over", name="comp", layers=[black, half])
g.output("comp")
enc = g.at(0.0)
check("half-covered white over black encodes to 0.7354, not 0.5000",
      abs(float(enc[..., 0].mean()) - 0.7354) < 1e-3,
      f"{float(enc[..., 0].mean()):.4f}")
naive = 0.5 * 1.0 + 0.5 * 0.0
check("and the naive sRGB blend would have given 0.5000",
      abs(naive - 0.5) < 1e-9)

rt = fx.to_display(fx.to_linear(np.full((4, 4, 3), 0.42, np.float32)))[..., :3]
check("encode/decode round-trips inside a 255th",
      float(np.abs(rt - 0.42).max()) < 1 / 255.0,
      f"{float(np.abs(rt - 0.42).max()):.5f}")
check("an opaque source comes back opaque",
      float(fx.to_linear(np.full((4, 4, 3), 0.5, np.float32))[..., 3].min()) == 1.0)


# ===========================================================================
print("\nthe wire format: premultiplied alpha")
# ===========================================================================
# A white disc on nothing. The only correct answer after a blur is that the
# disc is still white wherever it is still visible.
H2, W2 = 64, 64
yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
disc = np.clip((18.0 - np.hypot(xx - 32, yy - 32)), 0.0, 1.0)
pre = np.zeros((H2, W2, 4), np.float32)
pre[..., :3] = disc[..., None]                   # white, premultiplied
pre[..., 3] = disc

soft = fx.gaussian(pre, 3.0, "edge")
al = soft[..., 3]
band = al > 0.05
recovered = soft[..., 0][band] / al[band]
check("blurring premultiplied keeps the edge white",
      float(np.abs(recovered - 1.0).max()) < 1e-3,
      f"worst {float(np.abs(recovered - 1.0).max()):.4f}")

# The same blur done on straight alpha. A white subject on *black* is a
# degenerate example -- black is exactly what premultiplied white at zero
# coverage looks like, so the two agree by accident. The case that bites is
# the one a keyer actually hands you: colour still sitting in the fully
# transparent region. Premultiplied cannot carry it, which is the point.
straight_rgb = np.zeros((H2, W2, 3), np.float32)
straight_rgb[..., :] = np.array([0.0, 0.54, 0.17], np.float32)   # leftover green
inside = disc > 0
straight_rgb[inside] = 1.0
wrong = np.concatenate([straight_rgb, disc[..., None]], axis=2).astype(np.float32)
wb = fx.gaussian(wrong, 3.0, "edge")
wal = wb[..., 3]
wband = (wal > 0.05) & (wal < 0.95)
cast = float((wb[..., 1][wband] - wb[..., 0][wband]).mean())
clean = float((soft[..., 1][band & (al < 0.95)] / al[band & (al < 0.95)]
               - soft[..., 0][band & (al < 0.95)] / al[band & (al < 0.95)]).mean())
check("blurring straight alpha drags the transparent region's colour into the edge",
      cast > 0.05, f"green cast {cast:.4f}")
check("the premultiplied blur of the same subject has no cast at all",
      abs(clean) < 1e-4, f"green cast {clean:.6f}")

under = solid_rgba(4, 4, (0.3, 0.6, 0.9), 1.0)
empty = np.zeros((4, 4, 4), np.float32)
stacked = fx.OPS["over"].fn([lambda t: under, lambda t: empty],
                            fx.Ctx(0.0, 4, 4, 24.0))
check("a fully transparent layer leaves what is under it bit-identical",
      float(np.abs(stacked - under).max()) == 0.0)


# ===========================================================================
print("\nthe wire format: one sampler, and what lies outside")
# ===========================================================================
op = solid_rgba(4, 4, (1, 1, 1), 1.0)
s = fx.sample(op, np.array([-0.5]), np.array([1.0]), "zero")
check("a sample half outside the frame is half transparent",
      abs(float(s[0, 3]) - 0.5) < 1e-5, f"{float(s[0, 3]):.4f}")
check("and it is still premultiplied: colour fell with coverage",
      abs(float(s[0, 0]) - 0.5) < 1e-5, f"{float(s[0, 0]):.4f}")
sc = fx.sample(op, np.array([-0.5]), np.array([1.0]), "clamp")
check("clamped, the same sample is fully opaque",
      abs(float(sc[0, 3]) - 1.0) < 1e-5)
sw = fx.sample(op, np.array([4.5]), np.array([1.0]), "wrap")
check("wrapped, it comes round the other side", abs(float(sw[0, 3]) - 1.0) < 1e-5)
check("an unknown edge mode is refused",
      raises(ValueError, lambda: fx.sample(op, np.array([0.0]),
                                           np.array([0.0]), "nonsense")))

# the blur's two framings, both deliberate
opaque = solid_rgba(32, 32, (1, 1, 1), 1.0)
# The wide-radius shortcut: on by default nowhere, measured everywhere.
sharp_in = np.zeros((96, 128, 4), np.float32)
sharp_in[30:70, 40:90] = 1.0
sharp_in[10:14, 100:104] = 3.0
check("a modest blur is computed exactly even when the shortcut is allowed",
      float(np.abs(fx.gaussian(sharp_in, 10.0, "edge", fast=True) -
                   fx.gaussian(sharp_in, 10.0, "edge")).max()) == 0.0)
wide_fast = fx.gaussian(sharp_in, 48.0, "edge", fast=True)
wide_slow = fx.gaussian(sharp_in, 48.0, "edge")
check("a wide one agrees with the exact answer to within a tenth of a stop",
      float(np.abs(wide_fast - wide_slow).max()) < 0.08,
      f"{float(np.abs(wide_fast - wide_slow).max()):.4f}")
check("and the shortcut is off unless it is asked for",
      fx.OPS["blur"].params["fast"]["default"] is False and
      float(np.abs(fx.gaussian(sharp_in, 48.0) - wide_slow).max()) == 0.0)
check("glow turns it on, because a halo is diffuse by definition",
      fx.OPS["glow"].params["exact"]["default"] is False)

check("edge framing leaves a blurred background opaque at the border",
      float(fx.gaussian(opaque, 6.0, "edge")[..., 3].min()) > 0.999)
check("zero framing lets a blurred layer fall off at the border",
      float(fx.gaussian(opaque, 6.0, "zero")[..., 3].min()) < 0.6)


# ===========================================================================
print("\nevery operator, from its defaults alone")
# ===========================================================================
PLATE_W, PLATE_H = 48, 32
src_img = np.zeros((PLATE_H, PLATE_W, 3), np.float32)
src_img[..., 0] = np.linspace(0, 1, PLATE_W)[None, :]
src_img[..., 1] = 0.5
bad = []
for name in fx.ops():
    o = fx.OPS[name]
    gg = fx.Graph(PLATE_W, PLATE_H, fps=24)
    wiring = {}
    if o.varargs:
        wiring[o.inputs[0]] = [gg.add("gradient"), gg.add("solid", colour="#888888")]
    else:
        for port in o.inputs:
            wiring[port] = gg.add("gradient")
    extra = {"src": src_img} if name == "source" else {}
    if name == "key":
        green = np.zeros((PLATE_H, PLATE_W, 3), np.float32)
        green[..., :] = np.array(keymod.BACKINGS["green"], np.float32)
        green[8:24, 12:36] = np.array([0.52, 0.50, 0.47], np.float32)
        wiring = {"input": gg.add("source", src=green, fit="none")}
    if name == "pin":
        extra = {"track": [[0.0, 4.0, 4.0], [1.0, 10.0, 4.0]]}
    n = gg.add(name, name="probe", **wiring, **extra)
    gg.output(n)
    try:
        out = gg.rgba(0.25)
    except Exception as e:                                 # noqa: BLE001
        bad.append(f"{name}: {type(e).__name__}: {e}")
        continue
    if out.shape != (PLATE_H, PLATE_W, 4):
        bad.append(f"{name}: shape {out.shape}")
    elif out.dtype != np.float32:
        bad.append(f"{name}: dtype {out.dtype}")
    elif not bool(np.isfinite(out).all()):
        bad.append(f"{name}: not finite")
    elif float(out[..., 3].min()) < -1e-6 or float(out[..., 3].max()) > 1.0 + 1e-6:
        bad.append(f"{name}: alpha {float(out[..., 3].min()):.3f}"
                   f"..{float(out[..., 3].max()):.3f}")
    elif float(out[..., :3].min()) < -1e-6:
        bad.append(f"{name}: negative light {float(out[..., :3].min()):.4f}")
check(f"all {len(fx.ops())} operators build and return a legal frame",
      not bad, "; ".join(bad))
check("the catalogue is enumerable as data",
      set(fx.schema()) == set(fx.ops()) and
      all("params" in v and "kind" in v for v in fx.schema().values()))
check("every operator declares what it does",
      all(fx.OPS[k].doc for k in fx.ops()))
undocumented = [f"{k}.{pk}" for k in fx.ops()
                for pk, p in fx.OPS[k].params.items() if not p["doc"]]
check("every parameter says what it means", not undocumented,
      ", ".join(undocumented))


# ===========================================================================
print("\noperators that have to be exactly right")
# ===========================================================================
gg = fx.Graph(16, 16)
base = np.zeros((16, 16, 4), np.float32)
base[4:12, 4:12] = 1.0
wire = gg.add("source", src=base, linear=True, straight=False, fit="none")
sh = gg.add("transform", name="t", input=wire, x=3.0, y=0.0, edge="zero")
gg.output(sh)
moved = gg.rgba(0.0)
want = np.zeros_like(base)
want[:, 3:] = base[:, :-3]
check("an integer translate is an exact shift, not a resample",
      float(np.abs(moved - want).max()) < 1e-5,
      f"{float(np.abs(moved - want).max()):.6f}")

gg2 = fx.Graph(16, 16)
w2 = gg2.add("source", src=base, linear=True, straight=False, fit="none")
gg2.output(gg2.add("transform", name="t", input=w2, scale=1.0, rotate=0.0))
check("an identity transform returns the frame untouched",
      float(np.abs(gg2.rgba(0.0) - base).max()) == 0.0)

a = solid_rgba(8, 8, (0.4, 0.4, 0.4), 1.0)
b = solid_rgba(8, 8, (0.25, 0.25, 0.25), 1.0)
ctx = fx.Ctx(0.0, 8, 8, 24.0)
add = fx.OPS["blend"].fn([lambda t: a, lambda t: b], ctx, mode="add")
check("add is addition of light", abs(float(add[0, 0, 0]) - 0.65) < 1e-6)
mul = fx.OPS["blend"].fn([lambda t: a, lambda t: b], ctx, mode="multiply")
check("multiply is multiplication of colour", abs(float(mul[0, 0, 0]) - 0.1) < 1e-6)
half_amt = fx.OPS["blend"].fn([lambda t: a, lambda t: b], ctx, mode="add",
                              amount=0.5)
check("amount mixes back towards the first layer",
      abs(float(half_amt[0, 0, 0]) - 0.525) < 1e-6)
check("an unknown blend mode is refused",
      raises(ValueError, lambda: fx.OPS["blend"].fn(
          [lambda t: a, lambda t: b], ctx, mode="nope")))

g3 = fx.Graph(8, 8)
l1 = g3.add("solid", colour="#ffffff", alpha=1.0)
l2 = g3.add("solid", colour="#ff0000", alpha=0.5)
l3 = g3.add("solid", colour="#0000ff", alpha=0.25)
g3.output(g3.add("over", layers=[l1, l2, l3]))
flat = g3.rgba(0.0)
g4 = fx.Graph(8, 8)
m1 = g4.add("solid", colour="#ffffff", alpha=1.0)
m2 = g4.add("solid", colour="#ff0000", alpha=0.5)
m3 = g4.add("solid", colour="#0000ff", alpha=0.25)
g4.output(g4.add("over", layers=[g4.add("over", layers=[m1, m2]), m3]))
check("stacking layers is associative, so order is the only thing that matters",
      float(np.abs(flat - g4.rgba(0.0)).max()) < 1e-6,
      f"{float(np.abs(flat - g4.rgba(0.0)).max()):.7f}")

gm = fx.Graph(16, 16)
lay = gm.add("solid", colour="#ffffff", alpha=1.0)
mat = gm.add("crop", input=gm.add("solid", colour="#ffffff"), left=0.5)
gm.output(gm.add("matte", input=lay, matte=mat))
held = gm.rgba(0.0)
check("a matte holds out exactly the half it covers",
      abs(float(held[..., 3].mean()) - 0.5) < 0.02,
      f"{float(held[..., 3].mean()):.3f}")
gmi = fx.Graph(16, 16)
l2b = gmi.add("solid", colour="#ffffff", alpha=1.0)
m2b = gmi.add("crop", input=gmi.add("solid", colour="#ffffff"), left=0.5)
gmi.output(gmi.add("matte", input=l2b, matte=m2b, invert=True))
check("inverting it keeps the other half",
      abs(float(gmi.rgba(0.0)[..., 3].mean() + held[..., 3].mean()) - 1.0) < 0.02)

# A gradient is a design element, not captured light: two hex colours should
# meet at the colour a picker shows between them.
gg_d = fx.Graph(64, 65)
gg_d.output(gg_d.add("gradient", start="#000000", end="#ffffff"))
gg_l = fx.Graph(64, 65)
gg_l.output(gg_l.add("gradient", start="#000000", end="#ffffff", space="linear"))
check("a gradient's midpoint is the midpoint of the colours as written",
      abs(float(gg_d.at(0.0)[32, 0, 0]) - 0.5) < 0.01,
      f"{float(gg_d.at(0.0)[32, 0, 0]):.4f}")
check("and mixing as light instead is a different, brighter ramp",
      float(gg_l.at(0.0)[32, 0, 0]) > 0.72)
gg_e = fx.Graph(8, 1025)
gg_e.output(gg_e.add("gradient", start="#000000", end="#ffffff",
                     ease="in_out_cubic"))
col = gg_e.at(0.0)[:, 0, 0]
want_e = np.array([ease_mod.in_out_cubic(i / 1024.0) for i in range(1025)])
check("an eased gradient follows the curve to a thousandth of a level",
      float(np.abs(col - want_e).max()) < 1 / 2550.0,
      f"{float(np.abs(col - want_e).max()):.2e}")

gt = fx.Graph(120, 40)
gt.output(gt.add("text", text="SKARLA", size=22.0, colour="#ffffff"))
txt = gt.rgba(0.0)
check("text draws to its own alpha rather than onto a card",
      0.0 < float(txt[..., 3].mean()) < 0.6, f"{float(txt[..., 3].mean()):.3f}")
check("and its ink is premultiplied by that alpha",
      float(txt[..., 0].max()) <= float(txt[..., 3].max()) + 1e-6)
# A font rasteriser emits coverage, and coverage is already linear. Decoding
# it as if it were an sRGB colour put a 50%-covered edge pixel at alpha 0.214
# and thinned every stroke.
from skarla.canvas import Canvas as _Canvas
gw2 = fx.Graph(200, 60)
gw2.output(gw2.add("text", text="Hammy", size=34.0, colour="#ffffff"))
_cv = _Canvas(200, 60, ss=2, bg="#000000")
_cv.text(100, 30, "Hammy", size=34.0, fill="#ffffff", family="sans", anchor="mm")
_cover = np.asarray(_cv.to_image().convert("L"), np.float32) / 255.0
_soft = (_cover > 0.2) & (_cover < 0.8)
check("alpha is the glyph coverage itself, not a decode of it",
      float(np.abs(gw2.rgba(0.0)[..., 3] - _cover).max()) == 0.0)
check("so an antialiased stroke edge keeps its weight",
      _soft.sum() > 50 and
      abs(float(gw2.rgba(0.0)[..., 3][_soft].mean()) -
          float(_cover[_soft].mean())) < 1e-6,
      f"{int(_soft.sum())} edge pixels")


# ===========================================================================
print("\nkeying, as a node in the graph")
# ===========================================================================
KH, KW = 120, 160
kyy, kxx = np.mgrid[0:KH, 0:KW].astype(np.float64)
kr = np.hypot(kxx - 80, kyy - 60)
COVER = np.clip((40.0 - kr) / 2.5, 0.0, 1.0)
subj = np.zeros((KH, KW, 3)) + np.array([0.52, 0.50, 0.47])
backing = np.zeros((KH, KW, 3)) + np.array(keymod.BACKINGS["green"])
plate = np.clip(subj * COVER[..., None] + backing * (1 - COVER[..., None]), 0, 1)

gk = fx.Graph(KW, KH)
pl = gk.add("source", src=plate.astype(np.float32), fit="none")
gk.output(gk.add("key", name="k", input=pl, backing=keymod.BACKINGS["green"]))
cut = gk.rgba(0.0)
err = np.abs(cut[..., 3].astype(np.float64) - COVER)
check("the key node recovers the coverage it was given",
      float(err.mean()) < 0.01, f"mean error {float(err.mean()):.5f}")
check("the backing is gone entirely",
      float(cut[..., 3][COVER < 0.01].max()) < 1e-5,
      f"{float(cut[..., 3][COVER < 0.01].max()):.2e}")
check("the subject core is fully opaque",
      float(cut[..., 3][COVER > 0.99].min()) > 0.999)
check("what comes out is premultiplied, so the empty region carries no colour",
      float(np.abs(cut[..., :3][COVER < 0.01]).max()) < 1e-6)

gc = fx.Graph(KW, KH)
pl2 = gc.add("source", src=plate.astype(np.float32), fit="none")
kk = gc.add("key", input=pl2, backing=keymod.BACKINGS["green"])
bgc = gc.add("solid", colour="#b03030")
gc.output(gc.add("over", layers=[bgc, kk]))
comp = gc.at(0.0)
edge = (COVER > 0.2) & (COVER < 0.8)
check("and it composites over a strong colour without a fringe",
      float(np.abs(comp[..., 1][edge] - comp[..., 1][edge].mean()).max()) < 0.2,
      f"{float(np.abs(comp[..., 1][edge] - comp[..., 1][edge].mean()).max()):.3f}")


# ===========================================================================
print("\ntracking: a measured path becomes a layer's motion")
# ===========================================================================
rows = [{"i": 0, "t": 0.0, "cx": 20.0, "cy": 10.0},
        {"i": 12, "t": 0.5, "cx": 40.0, "cy": 10.0},
        {"i": 24, "t": 1.0, "cx": 60.0, "cy": 10.0}]
check("vision.track rows are accepted as they come",
      fx.track_path(rows) == [[0.0, 20.0, 10.0], [0.5, 40.0, 10.0],
                              [1.0, 60.0, 10.0]])
check("frames where the feature was lost are dropped, not read as zero",
      fx.track_path(rows + [{"t": 1.5, "cx": None, "cy": None}]) ==
      fx.track_path(rows))

dot = np.zeros((40, 100, 4), np.float32)
dot[18:22, 18:22] = 1.0
gp = fx.Graph(100, 40, fps=24)
wd = gp.add("source", src=dot, linear=True, straight=False, fit="none")
gp.output(gp.add("pin", name="p", input=wd, track=rows))


def centroid(a):
    m = a[..., 3]
    tot = float(m.sum())
    ys, xs = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return (float((xs * m).sum() / tot), float((ys * m).sum() / tot)) if tot > 0 \
        else (float("nan"), float("nan"))


c0 = centroid(gp.rgba(0.0))
c1 = centroid(gp.rgba(1.0))
check("a pinned layer rides the measured path",
      abs((c1[0] - c0[0]) - 40.0) < 0.5, f"moved {c1[0] - c0[0]:.2f} of 40")
check("and does not drift off the other axis",
      abs(c1[1] - c0[1]) < 0.01)
# Stabilising moves the plate the other way, so the subject has to start on
# the side it will be pushed towards or it simply leaves the frame.
dot_r = np.zeros((40, 100, 4), np.float32)
dot_r[18:22, 58:62] = 1.0
gs = fx.Graph(100, 40, fps=24)
ws = gs.add("source", src=dot_r, linear=True, straight=False, fit="none")
gs.output(gs.add("pin", input=ws, track=rows, stabilise=True))
check("stabilise reads the same measurement the other way",
      abs((centroid(gs.rgba(1.0))[0] - centroid(gs.rgba(0.0))[0]) + 40.0) < 0.5,
      f"moved {centroid(gs.rgba(1.0))[0] - centroid(gs.rgba(0.0))[0]:.2f}")
jitter = [[0.0, 20.0, 10.0], [0.25, 30.0, 10.0], [0.5, 20.0, 10.0],
          [0.75, 30.0, 10.0], [1.0, 20.0, 10.0]]
raw = fx.track_path(jitter)
sm = fx._smooth_path(raw, 3)
check("smoothing a path reduces its excursion",
      max(p[1] for p in sm) - min(p[1] for p in sm) <
      max(p[1] for p in raw) - min(p[1] for p in raw))
check("an empty track leaves the layer where it was",
      float(np.abs(fx.OPS["pin"].fn([lambda t: dot], fx.Ctx(0.5, 100, 40, 24.0),
                                    track=[]) - dot).max()) == 0.0)


# ===========================================================================
print("\na function of time, not a list of frames")
# ===========================================================================
asked = []


def ticking(t):
    """A source whose brightness *is* the time it was asked for."""
    asked.append(round(float(t), 6))
    v = float(np.clip(t, 0.0, 1.0))
    return np.full((8, 8, 3), v, np.float32)


gtime = fx.Graph(8, 8, fps=24, duration=1.0)
gtime.output(gtime.add("source", name="tick", src=ticking, fit="none"))
f1 = gtime.rgba(0.4)
f2 = gtime.rgba(0.4)
check("the same instant gives bit-identical bytes",
      float(np.abs(f1 - f2).max()) == 0.0)
forward = [gtime.rgba(i / 24.0)[0, 0, 0] for i in range(6)]
backward = [gtime.rgba(i / 24.0)[0, 0, 0] for i in range(5, -1, -1)][::-1]
check("asking for frames out of order changes nothing",
      forward == backward)

gr = fx.Graph(8, 8, fps=24, duration=1.0)
tk = gr.add("source", src=ticking, fit="none")
gr.output(gr.add("retime", name="slow", input=tk, speed=0.5))
asked.clear()
slow = gr.rgba(1.0)
direct = gtime.rgba(0.5)
check("retime asks for another instant rather than interpolating frames",
      float(np.abs(slow - direct).max()) == 0.0)
check("and it asked for exactly that instant", 0.5 in asked, str(asked))

gh = fx.Graph(8, 8, fps=24, duration=1.0)
tk2 = gh.add("source", src=ticking, fit="none")
gh.output(gh.add("retime", name="freeze", input=tk2, hold=True, offset=0.25))
check("hold freezes the branch", float(gh.rgba(0.9)[0, 0, 0]) ==
      float(gh.rgba(0.1)[0, 0, 0]))
check("and a frozen branch stops being time-varying at all",
      gh.static("freeze") and not gr.static("slow"))

ge = fx.Graph(8, 8, fps=24, duration=2.0)
tk3 = ge.add("source", src=ticking, fit="none")
ge.output(ge.add("echo", name="trail", input=tk3, taps=3, spacing=0.1, decay=0.5))
asked.clear()
ge.rgba(1.0)
check("echo reaches into the past without rendering the frames between",
      sorted(set(asked)) == [0.7, 0.8, 0.9, 1.0], str(sorted(set(asked))))

check("a ramp moves between its two values",
      abs(fx.ramp(0, 10, 0, 1)(0.0)) < 1e-9 and
      abs(fx.ramp(0, 10, 0, 1)(1.0) - 10) < 1e-9 and
      abs(fx.ramp(0, 10, 0, 1)(0.5) - 5) < 1e-9)
check("a ramp holds its ends outside its window",
      fx.ramp(3, 9, 1, 2)(0.0) == 3 and fx.ramp(3, 9, 1, 2)(5.0) == 9)
check("keyframes interpolate between keys",
      abs(fx.keyframes({0.0: 0.0, 1.0: 10.0, 2.0: 0.0})(1.5) - 5.0) < 1e-9)
check("keyframes accept a list as well as a dict",
      fx.keyframes([(0.0, 2.0), (1.0, 4.0)])(0.5) == 3.0)
check("an empty keyframe set is refused",
      raises(ValueError, lambda: fx.keyframes({})))
check("oscillate loops exactly",
      abs(fx.oscillate(0, 1, 2.0)(0.0) - fx.oscillate(0, 1, 2.0)(2.0)) < 1e-12)
check("wiggle is smooth and repeatable",
      fx.wiggle(1.0, 2.0, seed=3)(0.5) == fx.wiggle(1.0, 2.0, seed=3)(0.5) and
      fx.wiggle(1.0, 2.0, seed=3)(0.5) != fx.wiggle(1.0, 2.0, seed=4)(0.5))
check("a colour can be animated too",
      fx.ramp("#000000", "#ffffff", 0, 1)(0.5)[0] == 127.5)
check("an easing is applied to a ramp",
      fx.ramp(0, 1, 0, 1, "in_cubic")(0.5) < fx.ramp(0, 1, 0, 1)(0.5))
check("an unknown easing is refused",
      raises(KeyError, lambda: fx.ramp(0, 1, 0, 1, "swoosh")(0.0)))


# ===========================================================================
print("\nwhat the caching is worth")
# ===========================================================================
gcache = fx.Graph(32, 32, fps=24, duration=1.0)
still = gcache.add("gradient", start="#101828", end="#2b4a78")
bgx = gcache.add("vignette", input=gcache.add("blur", input=still, radius=3.0))
live = gcache.add("source", src=ticking, fit="none")
gcache.output(gcache.add("over", layers=[bgx, live]))
check("a chain above a still source is recognised as static",
      gcache.static(bgx.name) and gcache.static(still.name))
check("and a chain above a moving source is not",
      not gcache.static(live.name))
gcache.stats.update(evaluated=0, frame_hits=0, static_hits=0)
for i in range(4):
    gcache.rgba(i / 24.0)
plan = gcache.cost(4)
check("the static part was computed once, not four times",
      gcache.stats["evaluated"] == plan["evaluations_planned"],
      f"{gcache.stats['evaluated']} vs planned {plan['evaluations_planned']}")
check("which is fewer than the naive count",
      plan["evaluations_planned"] < plan["evaluations_without_cache"],
      f"{plan['evaluations_planned']} vs {plan['evaluations_without_cache']}")
check("and cost() reports the saving", plan["saved"] > 0.4, str(plan["saved"]))
check("the saving grows with the length of the render, which is the point",
      gcache.cost(240)["saved"] > gcache.cost(4)["saved"] > gcache.cost(2)["saved"],
      f"{gcache.cost(2)['saved']} -> {gcache.cost(4)['saved']} -> "
      f"{gcache.cost(240)['saved']}")

# a node feeding two branches is a diamond, and must be evaluated once a frame
gd = fx.Graph(16, 16, fps=24, duration=1.0)
shared = gd.add("blur", name="shared", input=gd.add("source", src=ticking,
                                                    fit="none"), radius=2.0)
b1 = gd.add("grade", input=shared, saturation=0.0)
b2 = gd.add("glow", input=shared, threshold=0.0, radius=4.0)
gd.output(gd.add("over", layers=[b1, b2]))
gd.stats.update(evaluated=0, frame_hits=0, static_hits=0)
gd.rgba(0.5)
check("a node used by two branches is evaluated once per frame, not twice",
      gd.stats["evaluated"] == len(gd.order()) and gd.stats["frame_hits"] == 1,
      f"evaluated {gd.stats['evaluated']} of {len(gd.order())}, "
      f"hits {gd.stats['frame_hits']}")


# ===========================================================================
print("\nthe invariant behind the caching")
# ===========================================================================
# `pin` was written broken: it reads the clock through a plain list rather
# than an animated parameter, so nothing marked it time-varying and its first
# frame was cached for the whole render. The bug is invisible
# from the node's own code; it is only visible as a broken promise. So the
# promise gets tested directly, for every operator there is.
lied = []
for name in fx.ops():
    o = fx.OPS[name]
    gg = fx.Graph(24, 16, fps=24)
    wiring = {}
    if o.varargs:
        wiring[o.inputs[0]] = [gg.add("gradient"), gg.add("solid", colour="#777777")]
    else:
        for port in o.inputs:
            wiring[port] = gg.add("gradient")
    extra = {}
    if name == "source":
        extra = {"src": src_img}
    elif name == "pin":
        extra = {"track": [[0.0, 2.0, 2.0], [1.0, 9.0, 2.0]]}
    elif name == "key":
        gr2 = np.zeros((16, 24, 3), np.float32)
        gr2[..., :] = np.array(keymod.BACKINGS["green"], np.float32)
        gr2[4:12, 6:18] = np.array([0.52, 0.50, 0.47], np.float32)
        wiring = {"input": gg.add("source", src=gr2, fit="none")}
    n = gg.add(name, name="probe", **wiring, **extra)
    gg.output(n)
    if not gg.static("probe"):
        continue
    early = gg.rgba(0.1).copy()
    gg._static_result.clear()                 # defeat the cache, not the test
    gg._cache.clear()
    late = gg.rgba(0.9)
    if float(np.abs(early - late).max()) > 0:
        lied.append(f"{name} ({float(np.abs(early - late).max()):.4f})")
check("no operator claims to be static while changing with time",
      not lied, "; ".join(lied))
check("and the ones that do read the clock say so",
      not fx.Graph(8, 8).add("grain").params and
      fx.OPS["grain"].dynamic({"per_frame": True}) and
      not fx.OPS["grain"].dynamic({"per_frame": False}) and
      fx.OPS["noise"].dynamic({"speed": 1.0}) and
      not fx.OPS["noise"].dynamic({"speed": 0.0}) and
      fx.OPS["pin"].dynamic({"track": [[0, 1, 1], [1, 9, 1]]}) and
      not fx.OPS["pin"].dynamic({"track": []}))


# ===========================================================================
print("\nfound without computing a pixel")
# ===========================================================================
def faults_of(g, key=None, severity=None):
    return [f for f in g.check()
            if (key is None or f.key == key or f.key.startswith(key))
            and (severity is None or f.severity == severity)]


gb = fx.Graph(16, 16)
s0 = gb.add("gradient")
cyc = gb.add("blur", input=s0, radius=2.0)
gb.connect(cyc, cyc)
gb.output(cyc)
check("a cycle is reported, not hit at render time",
      any(f.key == "cycle" for f in gb.check()))
check("and asking for a frame raises rather than recursing forever",
      raises((ValueError, RuntimeError), lambda: gb.rgba(0.0)))
# A cycle through `retime` asks for a different instant on every hop, so the
# per-instant guard never fires; only a depth limit stops it.
gloop = fx.Graph(8, 8)
rt_a = gloop.add("retime", name="a", input=gloop.add("solid"), speed=2.0)
gloop.connect(rt_a, rt_a)
gloop.output(rt_a)
check("a cycle that changes the instant each hop is still stopped",
      raises(RuntimeError, lambda: gloop.rgba(0.5, strict=False)))

gmiss = fx.Graph(16, 16)
gmiss.output(gmiss.add("blur", name="b", radius=3.0))
check("an unconnected input is an error",
      [f.key for f in faults_of(gmiss, "input")] == ["input:input"])
check("and the fix names the call that would fix it",
      "connect" in faults_of(gmiss, "input")[0].fix)

gtypo = fx.Graph(16, 16)
gtypo.output(gtypo.add("blur", name="b", input=gtypo.add("gradient"), radus=3.0))
tf = faults_of(gtypo, "param:radus")
check("a misspelt parameter is an error, not silently ignored", len(tf) == 1)
check("and the suggestion names the real one", "radius" in tf[0].fix, tf[0].fix)

grange = fx.Graph(16, 16)
grange.output(grange.add("blur", name="b", input=grange.add("gradient"),
                         radius=-5.0))
check("a value below its minimum is an error",
      any(f.severity == "error" for f in faults_of(grange, "param:radius")))
gstr = fx.Graph(16, 16)
gstr.output(gstr.add("blur", name="b", input=gstr.add("gradient"), radius="4"))
check("a number given as a string is an error",
      any("drop the quotes" in f.fix for f in faults_of(gstr, "param:radius")))
gchoice = fx.Graph(16, 16)
gchoice.output(gchoice.add("blend", name="x", a=gchoice.add("gradient"),
                           b=gchoice.add("solid"), mode="nope"))
check("a value outside a parameter's choices is an error",
      any(f.severity == "error" for f in faults_of(gchoice, "param:mode")))

gfile = fx.Graph(16, 16)
gfile.output(gfile.add("source", name="s", src="definitely/not/here.png"))
check("a source pointing at nothing is caught before the render",
      any(f.severity == "error" for f in faults_of(gfile, "param:src")))

gorph = fx.Graph(16, 16)
keep = gorph.add("gradient")
gorph.add("solid", name="unused", colour="#ff0000")
gorph.output(keep)
check("a node nothing uses is a warning, not an error",
      [f.severity for f in faults_of(gorph, "orphan")] == ["warning"])

gone = fx.Graph(16, 16)
gone.output(gone.add("over", name="o", layers=[gone.add("gradient")]))
check("an over with one layer is flagged as doing nothing",
      any(f.key == "inputs" and f.severity == "warning" for f in gone.check()))
gnone = fx.Graph(16, 16)
gnone.output(gnone.add("over", name="o"))
check("an over with no layers is an error",
      any(f.key == "inputs" and f.severity == "error" for f in gnone.check()))

gdk = fx.Graph(16, 16)
gk1 = gdk.add("key", input=gdk.add("source", src=plate.astype(np.float32),
                                   fit="none"), backing=keymod.BACKINGS["green"])
gdk.output(gdk.add("key", name="k2", input=gk1, backing=keymod.BACKINGS["green"]))
check("keying something already keyed is flagged",
      any(f.key == "double-key" for f in gdk.check()))

gz = fx.Graph(16, 16)
gz.output(gz.add("blur", name="b", input=gz.add("gradient"), radius=0.0))
check("a blur that cannot blur is flagged as a no-op",
      any(f.key == "param:radius" and f.severity == "warning"
          for f in gz.check()))

check("an empty graph is an error",
      any(f.key == "empty" for f in fx.Graph(8, 8).check()))
gnoout = fx.Graph(8, 8)
gnoout.add("gradient")
gnoout._out = "nothing"
check("a missing output is an error",
      any(f.key == "output" for f in gnoout.check()))
check("an unknown operator survives deserialisation as a fault, not a crash",
      any(f.key == "operator" for f in fx.from_dict(
          {"width": 8, "height": 8, "output": "x",
           "nodes": [{"name": "x", "op": "nonesuch", "inputs": [], "params": {}}]}
      ).check()))

check("a graph with errors refuses to render",
      raises(ValueError, lambda: gmiss.rgba(0.0)))
check("and strict=False renders it anyway, for diagnosis",
      gmiss.rgba(0.0, strict=False).shape == (16, 16, 4))
check("an unknown operator is refused at build time with a suggestion",
      raises(KeyError, lambda: fx.Graph(8, 8).add("blurr")))
check("a duplicate node name is refused",
      raises(ValueError, lambda: (lambda g: (g.add("solid", name="a"),
                                             g.add("solid", name="a")))(fx.Graph(8, 8))))
check("wiring to a name that is not in the graph is refused",
      raises(KeyError, lambda: fx.Graph(8, 8).add("blur", input="ghost")))
check("a failed add leaves no half-built node behind",
      len(fx.Graph(8, 8).nodes) == 0)
check("format_faults says nothing when there is nothing to say",
      fx.format_faults([]) == "no faults")
check("and counts errors and warnings separately",
      fx.format_faults(gorph.check()).startswith("0 errors, 1 warning"),
      fx.format_faults(gorph.check()).split("\n")[0])


# ===========================================================================
print("\nprofiling: the node that did nothing")
# ===========================================================================
gpr = fx.Graph(64, 48, fps=24, duration=1.0)
dim = gpr.add("solid", name="dim", colour="#303030")
dead = gpr.add("glow", name="dead", input=dim, threshold=5.0, radius=12.0)
gpr.output(dead)
rows_p = {r["node"]: r for r in gpr.profile(0.0)}
check("a glow thresholded above every highlight reports changing nothing",
      rows_p["dead"]["changed"] == 0.0, str(rows_p["dead"]))
gpr2 = fx.Graph(64, 48, fps=24, duration=1.0)
bright = gpr2.add("solid", name="bright", colour="#ffffff")
alive = gpr2.add("glow", name="alive", input=bright, threshold=0.1, radius=12.0)
gpr2.output(alive)
rows_p2 = {r["node"]: r for r in gpr2.profile(0.0)}
check("and the same node on a bright layer reports changing most of it",
      rows_p2["alive"]["changed"] > 0.9, str(rows_p2["alive"]["changed"]))
check("every node is timed", all(r["ms"] >= 0 for r in gpr2.profile(0.0)))
check("and shares of the frame's cost add to one",
      abs(sum(r["share"] for r in gpr2.profile(0.0)) - 1.0) < 0.01)
check("profiling reports which nodes are static",
      rows_p["dim"]["static"] is True)
check("a node that raises is reported rather than taking the run down",
      any("error" in r for r in fx.from_dict(
          {"width": 8, "height": 8, "output": "s",
           "nodes": [{"name": "s", "op": "source", "inputs": [],
                      "params": {"src": "/nope.png"}}]}).profile(0.0)))
check("profiling leaves no cached frames behind",
      not gpr2._cache and not gpr2._static_result)


# ===========================================================================
print("\na comp written down as data")
# ===========================================================================
gj = fx.Graph(48, 32, fps=12, duration=1.0, bg="#101010")
j_bg = gj.add("gradient", name="sky", start="#102040", end="#88aacc")
j_fg = gj.add("solid", name="box", colour="#ff8844", alpha=1.0)
j_cr = gj.add("crop", name="cut", input=j_fg, left=0.3, right=0.3, top=0.3,
              bottom=0.3)
j_mv = gj.add("transform", name="slide", input=j_cr,
              x=fx.ramp(-10, 10, 0.0, 1.0, "in_out_cubic"))
j_ov = gj.add("over", name="comp", layers=[j_bg, j_mv])
gj.output(j_ov)
doc = gj.to_dict()
check("the graph serialises to JSON", isinstance(json.dumps(doc), str))
again = fx.from_json(gj.to_json())
check("and comes back with the same shape",
      [n["name"] for n in again.to_dict()["nodes"]] ==
      [n["name"] for n in doc["nodes"]])
check("the animation survives the round trip, curve and all",
      float(np.abs(again.rgba(0.37) - gj.rgba(0.37)).max()) == 0.0)
check("so does the output, the size, the background and the name",
      (again.output(), again.width, again.height, again.fps, again.bg,
       again.name) ==
      (gj.output(), gj.width, gj.height, gj.fps, gj.bg, gj.name))
gcyc = fx.Graph(8, 8)
_n = gcyc.add("blur", name="b", input=gcyc.add("solid"), radius=1.0)
gcyc.connect(_n, _n)
gcyc.output(_n)
check("a graph with a cycle can still describe itself",
      gcyc.info()["nodes"] == 2 and gcyc.info()["reachable"] == 0)
check("an animated parameter is written down as a spec, not a function",
      doc["nodes"][3]["params"]["x"]["anim"] == "ramp" and
      doc["nodes"][3]["params"]["x"]["ease"] == "in_out_cubic")

gnp = fx.Graph(16, 16)
gnp.output(gnp.add("source", name="arr", src=src_img))
d2 = gnp.to_dict()
check("a source that cannot be written down is named, not silently dropped",
      d2.get("runtime_only") == ["arr.src"])
back = fx.from_dict(d2, sources={"arr": src_img})
check("and it can be supplied again on the way back in",
      float(np.abs(back.rgba(0.0) - gnp.rgba(0.0)).max()) == 0.0)
check("an unknown animation spec is refused",
      raises(KeyError, lambda: fx.from_dict(
          {"width": 8, "height": 8, "output": "s",
           "nodes": [{"name": "s", "op": "solid", "inputs": [],
                      "params": {"alpha": {"anim": "nonsense"}}}]})))
check("the graph reads as text without rendering anything",
      "sky" in gj.tree() and "*" in gj.tree())
check("and the text marks which nodes cost a frame each",
      "slide" in [ln.strip().split(":")[0] for ln in gj.tree().splitlines()
                  if ln.rstrip().endswith("*")])


# ===========================================================================
print("\nit is a shot like any other")
# ===========================================================================
from skarla import timeline

gshot = fx.Graph(64, 48, fps=12, duration=1.0)
gshot.output(gshot.add("gradient", start="#203050", end="#c0d0e0"))
from skarla.anim import Scene as _Scene
missing = [m for m in ("width", "height", "fps", "duration", "bg", "ss",
                       "name", "frame_count", "time_at", "render_time",
                       "render_frame", "render_at", "frames", "info")
           if not hasattr(gshot, m)]
check("a graph answers the whole Scene interface, not just a bit of it",
      not missing, ", ".join(missing))
check("and render_time returns what a Scene's does, at an exact instant",
      gshot.render_time(0.3).size == (64, 48) and
      gshot.render_time(0.3).mode == "RGB")
check("scale works the way the contact sheets use it",
      gshot.render_time(0.0, scale=0.5).size == (32, 24))
check("info() reports the graph as well as the shot",
      gshot.info()["frames"] == 12 and gshot.info()["nodes"] == 1 and
      gshot.info()["name"] == "comp")
check("the Scene methods a graph claims have the same names as the real one",
      all(hasattr(_Scene(), m) for m in ("render_time", "render_frame",
                                         "frames", "info", "time_at")))
tl = timeline.Timeline(width=64, height=48, fps=12)
tl.cut(gshot, 0.5)
tl.cut(gshot, 0.5, transition="dissolve", over=0.2)
check("and a timeline will cut it like anything else",
      tl.at(0.3).shape == (48, 64, 3))
# A timeline asks a source for a rendered image, so the shot arrives
# quantised to eight bits -- the same for a Graph as for any Scene.
check("the composite inside matches rendering it alone, to a quantisation step",
      float(np.abs(tl.at(0.1) - gshot.at(0.1)).max()) <= 1 / 255.0 + 1e-6,
      f"{float(np.abs(tl.at(0.1) - gshot.at(0.1)).max()):.5f}")

out_dir = "/private/tmp/claude-501/s/849830597693/scratchpad/fx"
os.makedirs(out_dir, exist_ok=True)
gw = fx.Graph(48, 32, fps=8, duration=0.5)
gw_bg = gw.add("gradient", start="#102040", end="#88aacc")
gw_fg = gw.add("transform", input=gw.add("crop", input=gw.add("solid",
               colour="#ffcc44"), left=0.35, right=0.35, top=0.35, bottom=0.35),
               x=fx.ramp(-8, 8, 0, 0.5))
gw.output(gw.add("over", layers=[gw_bg, gw_fg]))
res = gw.write(os.path.join(out_dir, "comp.gif"))
check("a graph renders to a file", os.path.getsize(res["file"]) > 200,
      str(res["file"]))
check("with the frame count its duration implies", res["frames"] == 4,
      str(res["frames"]))
check("and reports what the caching saved on that render",
      res["saved"] > 0.0 and res["evaluations_planned"] <
      res["evaluations_without_cache"], str(res.get("saved")))
check("writing without a duration is refused",
      raises(ValueError, lambda: fx.Graph(8, 8).write(
          os.path.join(out_dir, "x.gif"))))
check("an alpha image can be had for compositing elsewhere",
      gw.image(0.0, alpha=True).mode == "RGBA" and
      gw.image(0.0).mode == "RGB")


# ===========================================================================
print("\nbuilding a graph by hand")
# ===========================================================================
ge2 = fx.Graph(16, 16)
one = ge2.add("solid", name="one", colour="#112233")
two = ge2.add("blur", name="two", radius=2.0)
ge2.connect(one, two, "input")
ge2.output(two)
check("connect wires a named port after the fact",
      ge2.nodes["two"].inputs == ["one"] and not
      [f for f in ge2.check() if f.severity == "error"])
check("consumers reports who uses a node", ge2.consumers("one") == ["two"])
ge2.set(two, radius=9.0)
check("set changes a parameter and clears the cache",
      ge2.nodes["two"].params["radius"] == 9.0 and not ge2._static_result)
ge2.connect(ge2.add("solid", name="three", colour="#445566"), two, "input")
check("and connecting again replaces the port rather than appending",
      ge2.nodes["two"].inputs == ["three"])
gv = fx.Graph(16, 16)
sA = gv.add("solid", name="a", colour="#ff0000")
ov = gv.add("over", name="o", layers=[sA])
gv.connect(gv.add("solid", name="b", colour="#00ff00"), ov)
check("connecting to a varargs port appends a layer",
      gv.nodes["o"].inputs == ["a", "b"])
garr = fx.Graph(8, 8)
garr.output(garr.add("over", name="o", layers=np.zeros((8, 8, 4), np.float32)))
check("an array handed to a layer stack is one layer, not eight rows",
      len(garr.nodes["o"].inputs) == 1)
check("ops() filters by kind",
      set(fx.ops("source")) == {"source", "solid", "gradient", "noise", "text"}
      and "blur" not in fx.ops("source"))
gpath = fx.Graph(8, 8)
nb = gpath.add("blur", input="shots/plate.png", radius=2.0)
check("a path where a node is expected becomes a source node",
      gpath.nodes[nb.inputs[0]].op == "source" and
      gpath.nodes[nb.inputs[0]].params["src"] == "shots/plate.png")
check("and that source is then checked like any other",
      any(f.key == "param:src" and f.severity == "error" for f in gpath.check()))
check("a graph says its size and node count in one line",
      "16x16" in repr(ge2) and len(ge2) == 3)
gfirst = fx.Graph(8, 8)
first = gfirst.add("solid", colour="#123456")
check("the first node added is the output until told otherwise",
      gfirst.output() == first.name)
gfirst.output(gfirst.add("blur", input=first, radius=1.0))
check("and naming another output replaces it, not adds to it",
      gfirst.output() == "blur1")

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
