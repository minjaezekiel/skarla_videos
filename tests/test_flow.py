# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for optical flow, frame interpolation and the stability figure.

Flow has the rare luxury of exact ground truth: shift an image by a known
amount and the correct answer for every pixel is that amount. Almost every
test here is built on that, including the interpolation tests -- the true
half-way frame between a 0px and an 8px shift is the 4px shift, which can be
synthesised and compared against.

Where no ground truth exists, the test is comparative: interpolation must beat
the two things it replaces, holding the nearest frame and cross-fading.

Run: python3 tests/test_flow.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import flow as F
from skarla._imageops import remap

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def textured(h=128, w=160, seed=3):
    """Structure at several scales in both directions, which flow requires."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = np.zeros((h, w), np.float32)
    for f_, a_ in ((0.055, 1.0), (0.13, 0.5), (0.31, 0.25)):
        g += a_ * np.sin(xx * f_ + rng.random() * 6) * \
             np.cos(yy * f_ * 1.3 + rng.random() * 6)
    g += rng.normal(0, 0.08, (h, w))
    g = (g - g.min()) / (np.ptp(g) + 1e-9)
    return np.dstack([g] * 3).astype(np.float32)


def shift(img, dx, dy):
    """b such that a(x) == b(x + (dx,dy)); the flow a->b is exactly (dx,dy)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return remap(img, xx - dx, yy - dy)


def const_field(shape, dx, dy):
    f = np.zeros(shape[:2] + (2,), np.float32)
    f[..., 0], f[..., 1] = dx, dy
    return f


A = textured()

print("the 3x3 median, by sorting network")
rng = np.random.default_rng(0)
for shape in ((1, 1), (7, 9), (40, 50)):
    a = rng.normal(0, 3, shape).astype(np.float32)
    p = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    st = np.stack([p[i:i + shape[0], j:j + shape[1]]
                   for i in range(3) for j in range(3)])
    check(f"{shape} matches np.median exactly",
          np.array_equal(F._median3(a), np.median(st, axis=0).astype(np.float32)))
flat = np.full((12, 12), 2.5, np.float32)
check("a constant field is unchanged", np.allclose(F._median3(flat), 2.5))
spike = np.zeros((9, 9), np.float32); spike[4, 4] = 99.0
check("an isolated spike is removed, which is the point",
      F._median3(spike)[4, 4] == 0.0)

print("\nflow against exact ground truth")
for dx, dy in ((0, 0), (1, 0), (0, -2), (3, 2), (-4, 3), (6, -5), (0.5, 0.25),
               (2.4, -1.7)):
    uv = F.flow(A, shift(A, dx, dy))
    mx, my = float(np.median(uv[..., 0])), float(np.median(uv[..., 1]))
    check(f"shift ({dx}, {dy}) recovered (median {mx:.2f}, {my:.2f})",
          abs(mx - dx) < 0.12 and abs(my - dy) < 0.12)
uv = F.flow(A, A)
check("identical frames give exactly zero flow", float(np.abs(uv).max()) == 0.0)
uv = F.flow(A, shift(A, 5, -3))
e = F.endpoint_error(uv, const_field(A.shape, 5, -3), border=20)
check(f"per-pixel error is sub-pixel away from the border (mean {e['mean']:.3f}px)",
      e["mean"] < 0.3, str(e))
check("...and the worst pixel is too", e["p95"] < 1.0, str(e))

print("\nthe border where no answer exists")
truth = const_field(A.shape, 9, 0)
valid = F.in_frame(truth)
check("in_frame excludes pixels whose match is outside the image",
      not valid[:, -4:].any() and valid[:, 20:-20].all())
check("the excluded band is as wide as the motion",
      int((~valid[0]).sum()) == 9, str(int((~valid[0]).sum())))
near = F.endpoint_error(F.flow(A, shift(A, 9, 0)), truth, border=8)
far = F.endpoint_error(F.flow(A, shift(A, 9, 0)), truth, border=24)
check(f"error falls as the border grows ({near['mean']:.2f} -> {far['mean']:.2f}px), "
      "because the window straddles the undefined band",
      far["mean"] < near["mean"])
check("endpoint_error reports how many pixels it measured",
      far["pixels"] < near["pixels"] and near["pixels"] > 0)

print("\nthe convention: warp(b, flow(a,b)) reconstructs a")
B = shift(A, 4, -3)
rec = F.warp(B, F.flow(A, B))
sl = slice(20, -20)
err = float(np.abs(rec[sl, sl] - A[sl, sl]).mean())
raw = float(np.abs(B[sl, sl] - A[sl, sl]).mean())
check(f"warping closes the gap ({raw:.4f} -> {err:.4f})", err < raw / 5, f"{err}")
check("warping by a zero field is the identity",
      np.allclose(F.warp(A, np.zeros(A.shape[:2] + (2,), np.float32)), A, atol=1e-5))

print("\nforward-backward consistency")
f_ab, f_ba = F.flow(A, B), F.flow(B, A)
c = F.consistency(f_ab, f_ba)
check(f"a pure translation is self-consistent (median {float(np.median(c[sl, sl])):.3f}px)",
      float(np.median(c[sl, sl])) < 0.5)
# An object that appears in one frame only must break consistency somewhere.
occ = B.copy(); occ[40:70, 40:70] = 0.0
c2 = F.consistency(F.flow(A, occ), F.flow(occ, A))
check("content present in only one frame raises it",
      float(c2[45:65, 45:65].mean()) > float(c[45:65, 45:65].mean()),
      f"{float(c2[45:65,45:65].mean()):.3f} vs {float(c[45:65,45:65].mean()):.3f}")

print("\ninterpolation, against the true in-between frame")
check("t=0 returns the first frame exactly",
      np.array_equal(np.asarray(F.interpolate(A, B, 0.0)),
                     (np.clip(A, 0, 1) * 255).astype(np.uint8)))
check("t=1 returns the second frame exactly",
      np.array_equal(np.asarray(F.interpolate(A, B, 1.0)),
                     (np.clip(B, 0, 1) * 255).astype(np.uint8)))
for d in (4, 8):
    Bd = shift(A, d, 0)
    fab, fba = F.flow(A, Bd), F.flow(Bd, A)
    for t in (0.25, 0.5, 0.75):
        true_mid = shift(A, d * t, 0)
        got = np.asarray(F.interpolate(A, Bd, t, f_ab=fab, f_ba=fba),
                         np.float32) / 255.0
        err = float(np.abs(got[sl, sl] - true_mid[sl, sl]).mean())
        hold = float(np.abs((A if t < 0.5 else Bd)[sl, sl] - true_mid[sl, sl]).mean())
        fade = float(np.abs(((1 - t) * A + t * Bd)[sl, sl] - true_mid[sl, sl]).mean())
        check(f"{d}px t={t}: beats holding a frame ({err:.4f} vs {hold:.4f}) "
              f"and cross-fading ({fade:.4f})",
              err < hold / 3 and err < fade / 3, f"{err:.4f}")
check("error does not grow with the size of the motion, which cross-fading's does",
      abs(float(np.abs(np.asarray(F.interpolate(A, shift(A, 12, 0), 0.5),
                                  np.float32) / 255.0 - shift(A, 6, 0))[sl, sl].mean())
          - float(np.abs(np.asarray(F.interpolate(A, shift(A, 4, 0), 0.5),
                                    np.float32) / 255.0 - shift(A, 2, 0))[sl, sl].mean()))
      < 0.01)

print("\nretiming")
seq = [shift(A, i * 3, 0) for i in range(4)]
out = F.retime(seq, 2)
check("x2 on 4 frames gives 7", len(out) == 7, str(len(out)))
check("x3 on 4 frames gives 10", len(F.retime(seq, 3)) == 10)
check("the original frames are preserved untouched",
      np.array_equal(np.asarray(out[0]), (np.clip(seq[0], 0, 1) * 255).astype(np.uint8))
      and np.array_equal(np.asarray(out[2]),
                         (np.clip(seq[1], 0, 1) * 255).astype(np.uint8)))
check("factor 1 changes nothing", len(F.retime(seq, 1)) == len(seq))
check("a single frame cannot be retimed and is returned as is",
      len(F.retime([A], 4)) == 1)
mid = np.asarray(out[1], np.float32) / 255.0
truth_mid = shift(A, 1.5, 0)
check("an inserted frame sits where it should",
      float(np.abs(mid[sl, sl] - truth_mid[sl, sl]).mean()) < 0.02,
      f"{float(np.abs(mid[sl,sl]-truth_mid[sl,sl]).mean()):.4f}")

print("\nstability: how much change is motion")
st = F.stability([shift(A, i * 2, 0) for i in range(4)])
check(f"smooth translation reads as coherent ({st['explained']:.2f})",
      st["explained"] > 0.6 and st["verdict"] == "coherent motion", str(st["verdict"]))
frozen = F.stability([A, A, A])
check("a frozen sequence is reported static, not divided by zero",
      frozen["explained"] == 1.0 and frozen["verdict"] == "static")
rng2 = np.random.default_rng(5)
noisy = [np.clip(shift(A, i * 2, 0) + rng2.normal(0, 0.12, A.shape), 0, 1)
         for i in range(4)]
ns = F.stability(noisy)
check(f"the same motion under per-frame noise scores lower ({ns['explained']:.2f} "
      f"vs {st['explained']:.2f})", ns["explained"] < st["explained"])
check("a single frame is handled", F.stability([A])["frames"] == 1)
check("it reports each pair, not only the mean",
      len(st["per_pair_raw"]) == 3 and len(st["per_pair_residual"]) == 3)

print("\nodds and ends")
try:
    F.flow(A, textured(64, 64)); ok = False
except ValueError:
    ok = True
check("mismatched frame sizes are refused", ok)
vis = F.flow_image(F.flow(A, B))
check("flow_image returns a picture the size of the field",
      vis.size == (A.shape[1], A.shape[0]))
check("a zero field renders as white, not noise",
      np.asarray(F.flow_image(np.zeros(A.shape[:2] + (2,), np.float32))).min() == 255)

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
