# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the still-image-to-motion layer.
Run: python3 tests/test_image2motion.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import image2motion as M
from skarla import tools as TOOLS

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def synth(w=240, h=320):
    """Sky above a textured deck, with a bright disc as the near subject."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = np.dstack([np.full((h, w), 90.0), np.full((h, w), 140.0),
                     np.full((h, w), 230.0)]) - yy[..., None] * 0.15
    deck = np.dstack([np.full((h, w), 150.0), np.full((h, w), 110.0),
                      np.full((h, w), 70.0)])
    deck += (np.sin(xx * 0.7) * np.cos(yy * 0.9) * 28)[..., None]   # texture
    horizon = int(h * 0.42)
    img = np.where((yy < horizon)[..., None], sky, deck)
    disc = ((xx - w * 0.5) ** 2 + (yy - h * 0.55) ** 2) < (w * 0.17) ** 2
    img = np.where(disc[..., None], np.array([250.0, 240.0, 60.0]), img)
    return (Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB"),
            disc.astype(np.float32), horizon / h)


print("\nbox filter and guided filter")
a = np.arange(36, dtype=np.float32).reshape(6, 6)
ref = np.zeros_like(a)
for y in range(6):
    for x in range(6):
        ys, xs = np.clip(np.arange(y - 1, y + 2), 0, 5), np.clip(np.arange(x - 1, x + 2), 0, 5)
        ref[y, x] = a[np.ix_(ys, xs)].mean()
check("_box matches brute force", np.allclose(M._box(a, 1), ref, atol=1e-4),
      f"max dev {np.abs(M._box(a,1)-ref).max():.4f}")
check("_box r=0 is identity", np.array_equal(M._box(a, 0), a))

step = np.zeros((64, 64), np.float32); step[:, 32:] = 1.0
noisy = step + np.random.default_rng(0).normal(0, 0.05, step.shape).astype(np.float32)
g_out = M.guided_filter(noisy, step, radius=6, eps=1e-4)
b_out = M._box(noisy, 6)
edge_g = abs(float(g_out[32, 31] - g_out[32, 33]))
edge_b = abs(float(b_out[32, 31] - b_out[32, 33]))
check("guided filter keeps the edge sharper than a box blur", edge_g > edge_b * 3,
      f"guided {edge_g:.3f} vs box {edge_b:.3f}")
check("guided filter denoises the flat side",
      g_out[:, 40:].std() < noisy[:, 40:].std() * 0.5)

print("\npyramid hole filling")
check("_down2 halves even dims", M._down2(np.zeros((8, 6), np.float32)).shape == (4, 3))
check("_down2 pads odd dims instead of dropping", M._down2(np.zeros((7, 5), np.float32)).shape == (4, 3))
odd = np.zeros((7, 5), np.float32); odd[6, 4] = 1.0
check("_down2 keeps the odd row's content", M._down2(odd).sum() > 0)

grad = np.linspace(40, 220, 64, dtype=np.float32)[None, :].repeat(64, 0)
rgb = np.dstack([grad] * 3)
known = np.ones((64, 64), np.float32); known[20:44, 20:44] = 0
f = M.fill_holes(rgb, known)
hole = f[20:44, 20:44, 0]
check("fill never produces black in a bright hole", hole.min() > 60, f"min {hole.min():.1f}")
check("fill stays inside the known range", 40 <= hole.min() and hole.max() <= 220)
check("fill reconstructs the gradient", abs(hole - grad[20:44, 20:44]).mean() < 6,
      f"err {abs(hole-grad[20:44,20:44]).mean():.2f}")
check("fill keeps known pixels exact", np.allclose(f[known > 0.5], rgb[known > 0.5], atol=1e-3))
check("fill of an empty mask is black, not NaN",
      np.isfinite(M.fill_holes(rgb, np.zeros((64, 64), np.float32))).all())
check("fill handles odd dimensions",
      np.allclose(M.fill_holes(np.full((31, 17, 3), 5.0, np.float32),
                               np.ones((31, 17), np.float32)), 5.0))

print("\nband edges")
skew = np.random.default_rng(3).random(10000).astype(np.float32) ** 4   # piles up near 0
e = M.band_edges(skew, 4)
check("band_edges returns n+1 edges", len(e) == 5)
check("band_edges is strictly increasing", all(e[i] < e[i + 1] for i in range(4)), str(e))
check("band_edges spans 0..1", e[0] == 0.0 and e[-1] == 1.0)


def band_counts(d, edges):
    c = [int(((d >= edges[i]) & (d < edges[i + 1])).sum()) for i in range(len(edges) - 1)]
    c[-1] += int((d >= edges[-1]).sum())
    return c


counts = band_counts(skew, e)
wide = band_counts(skew, list(np.linspace(0, 1, 5)))
check("quantile bands are balanced where equal-width ones are not",
      max(counts) < len(skew) * 0.35 < max(wide), f"quantile {counts} vs equal-width {wide}")
atom = np.concatenate([np.full(9000, 0.9, np.float32),
                       np.linspace(0, 0.3, 1000, dtype=np.float32)])
ea = M.band_edges(atom, 4)
check("a flat region collapses to fewer bands rather than empty ones",
      len(ea) < 5 and all(c > 0 for c in band_counts(atom, ea)),
      f"edges {[round(x,3) for x in ea]} counts {band_counts(atom, ea)}")

print("\ndepth estimation")
img, disc, hz = synth()
hz_found = M.find_horizon(M._luma(np.asarray(img, np.float32) / 255.0))
check("horizon found near the real one", abs(hz_found - hz) < 0.08, f"{hz_found:.3f} vs {hz:.3f}")
d = M.estimate_depth(img)
check("depth is 0..1", 0 <= d.min() and d.max() <= 1)
check("depth matches image size", d.shape == (img.height, img.width))
check("sky reads farther than deck", d[:40].mean() > d[-40:].mean() + 0.2,
      f"sky {d[:40].mean():.2f} deck {d[-40:].mean():.2f}")
dm = M.estimate_depth(img, masks=[disc])
check("a supplied matte becomes the nearest thing in frame",
      dm[disc > 0.5].mean() < dm[disc < 0.5].min() + 0.02,
      f"subject {dm[disc>0.5].mean():.3f} vs bg min {dm[disc<0.5].min():.3f}")
check("depth is deterministic", np.array_equal(M.estimate_depth(img), d))

print("\nlayers")
L = M.make_layers(img, dm, masks=[disc], n=4)
check("backstop plus bands plus subject", len(L) == 6, f"got {len(L)}")
check("layers run far to near", all(L[i]["depth"] >= L[i + 1]["depth"] for i in range(len(L) - 1)),
      str([round(x["depth"], 2) for x in L]))
check("backstop is fully opaque", L[0]["rgba"][..., 3].min() == 255)
check("backstop is the untouched picture",
      np.array_equal(L[0]["rgba"][..., :3], np.asarray(img)))
alphas = [l["rgba"][..., 3].astype(np.float32) / 255.0 for l in L[1:]]
best = max(alphas, key=lambda a: float((a * disc).sum() / max(a.sum(), 1e-6)))
iou = float(((best > 0.5) & (disc > 0.5)).sum() / max(((best > 0.5) | (disc > 0.5)).sum(), 1))
check("the subject lands whole in one layer, not split", iou > 0.9, f"IoU {iou:.3f}")
cover = np.sum([a for a in alphas], axis=0)
check("bands plus subject cover the frame once", abs(float(cover.mean()) - 1.0) < 0.12,
      f"mean coverage {cover.mean():.3f}")
check("every layer carries real area", all(l["coverage"] > 0.02 for l in L),
      str([round(l["coverage"], 3) for l in L]))

print("\ncamera and warps")
for mv in M.MOVES:
    x, y, z = M.camera(mv, 0.5)
    check(f"camera '{mv}' bounded", all(abs(v) <= 1.0001 for v in (x, y, z)), f"{x},{y},{z}")
check("orbit returns to its start", np.allclose(M.camera("orbit", 0.0), M.camera("orbit", 1.0), atol=1e-6))
check("still does not move", M.camera("still", 0.37) == (0.0, 0.0, 0.0))

base = Image.fromarray((np.random.default_rng(1).random((80, 60, 3)) * 255).astype(np.uint8), "RGB")
w1 = M.water_warp(base.copy(), 0.4, (0.5, 0.8), amp=3.0)
a0, a1 = np.asarray(base, np.int16), np.asarray(w1, np.int16)
check("water leaves rows above the band untouched", np.array_equal(a0[:40], a1[:40]))
check("water leaves rows below the band untouched", np.array_equal(a0[64:], a1[64:]))
check("water actually moves rows inside the band", not np.array_equal(a0[40:64], a1[40:64]))
check("water is time-varying",
      not np.array_equal(np.asarray(M.water_warp(base.copy(), 1.9, (0.5, 0.8), amp=3.0)), a1))

print("\nparallax")
mo = M.ImageMotion(img, depth=dm, masks=[disc], n_layers=3, matte=False)


def centroid(im):
    a = np.asarray(im, np.float32)
    m = (a[..., 0] > 200) & (a[..., 1] > 180) & (a[..., 2] < 140)   # the yellow disc
    ys, xs = np.nonzero(m)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else (None, None)


f0 = mo.render_at(0.0, duration=4.0, move="pan", amount=0.06, zoom=0.0)
f1 = mo.render_at(4.0, duration=4.0, move="pan", amount=0.06, zoom=0.0)
c0, c1 = centroid(f0), centroid(f1)
check("the subject is still visible after the move", c0[0] is not None and c1[0] is not None)
travel = abs(c1[0] - c0[0]) if c0[0] is not None else 0
check("a pan moves the near subject across the frame", travel > img.width * 0.05,
      f"travelled {travel:.1f}px of {img.width}")
sky0 = np.asarray(f0, np.float32)[:30].mean(axis=(0, 2))
sky1 = np.asarray(f1, np.float32)[:30].mean(axis=(0, 2))
bg_shift = float(np.abs(np.argmax(sky0) - np.argmax(sky1)))
check("near layer travels further than the far background", travel > bg_shift,
      f"near {travel:.1f} vs far {bg_shift:.1f}")
check("render is deterministic",
      np.array_equal(np.asarray(mo.render_at(1.0, move="orbit")),
                     np.asarray(mo.render_at(1.0, move="orbit"))))
check("no holes punched through to black",
      float((np.asarray(mo.render_at(2.0, move="orbit")).sum(axis=2) == 0).mean()) < 0.005)
check("explicit size is honoured", mo.render_at(0.5, size=(120, 160)).size == (120, 160))
check("scaled layers match the full-size composite",
      np.abs(np.asarray(mo.render_at(0.5, size=(120, 160)), np.float32) -
             np.asarray(mo.render_at(0.5).resize((120, 160), Image.LANCZOS), np.float32)
             ).mean() < 12)

print("\nscene integration")
sc = mo.scene(duration=1.0, fps=8, move="drift", scale=0.4, water=(0.4, 0.9))
check("scene reports the right frame count", sc.frame_count == 8, str(sc.frame_count))
fr = list(sc.frames())
check("scene renders every frame", len(fr) == 8)
check("scene honours scale", fr[0].size == (int(img.width * 0.4), int(img.height * 0.4)),
      str(fr[0].size))
check("scene frames differ over time", not np.array_equal(np.asarray(fr[0]), np.asarray(fr[5])))

print("\ninspection images")
check("depth preview is an image the size of the source",
      mo.depth_preview().size == img.size)
check("layer sheet renders", mo.layer_sheet().size[0] > 0)
st = mo.stats()
check("stats report layer depths", len(st["layer_depths"]) == len(mo.layers))
check("stats report coverage per layer", len(st["coverage"]) == len(mo.layers))

print("\nagent tools")
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "still.png"); img.save(p)
    r = TOOLS.call("image_analyze", {"path": p})
    check("image_analyze returns text", r[0]["type"] == "text")
    check("image_analyze mentions layers", "layer_depths" in r[0]["text"])
    r = TOOLS.call("image_depth_map", {"path": p})
    check("image_depth_map returns an image", r[0]["type"] == "image")
    out = os.path.join(td, "clip.gif")
    r = TOOLS.call("image_animate", {"path": p, "output": out, "duration": 0.5,
                                     "fps": 8, "move": "push", "scale": 0.4})
    check("image_animate writes a file", os.path.exists(out) and os.path.getsize(out) > 1000)
    check("image_animate reports its probe", "probe" in r[0]["text"])
    r = TOOLS.call("image_animate", {"path": p, "output": out, "move": "nonsense"})
    check("image_animate rejects an unknown move", "error" in r[0]["text"])

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
