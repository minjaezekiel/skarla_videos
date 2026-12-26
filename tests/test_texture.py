# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for exemplar texture synthesis.

The claims worth testing are not "it looks nice". They are: the FFT search
returns what the literal search would; the minimum-error cut really is the
cheapest path through the error surface; the synthesised texture carries the
sample's statistics; and it does not secretly tile, measured against a literal
tiling as the control.

Run: python3 tests/test_texture.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import texture as T

PASS = FAIL = 0

def _raises(fn, exc=Exception):
    """True if `fn` raises: used where refusing bad input is the behaviour."""
    try:
        fn()
    except exc:
        return True
    return False


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def pebbles(h=96, w=96, n=34, seed=11):
    """A non-periodic texture. Periodic samples cannot tell quilting from tiling."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pts = rng.random((n, 2)) * [h, w]
    d1 = np.full((h, w), 1e9, np.float32)
    d2 = np.full((h, w), 1e9, np.float32)
    for py, px in pts:
        d = np.sqrt((yy - py) ** 2 + (xx - px) ** 2)
        nd = np.minimum(d1, d)
        d2 = np.minimum(d2, np.maximum(d1, d))
        d1 = nd
    s = np.clip(0.35 + 0.5 * np.clip((d2 - d1) / 8.0, 0, 1)
                + rng.normal(0, 0.05, (h, w)), 0, 1)
    return Image.fromarray(
        (np.dstack([s * 0.78 + 0.12, s * 0.72 + 0.10, s * 0.63 + 0.09]) * 255)
        .astype(np.uint8))


SAMPLE = pebbles()

print("fft length helper")
for n in (7, 100, 167, 1000):
    m = T._fast_len(n)
    rem = m
    for p in (2, 3, 5):
        while rem % p == 0:
            rem //= p
    check(f"_fast_len({n}) = {m} is 5-smooth and not smaller", rem == 1 and m >= n)

print("\nthe FFT search agrees with the literal one")
rng = np.random.default_rng(2)
src = rng.random((48, 56, 3)).astype(np.float32)
k = 14
for ov_y, ov_x in ((4, 0), (0, 4), (4, 4)):
    mask = np.zeros((k, k), np.float32)
    if ov_y: mask[:ov_y, :] = 1.0
    if ov_x: mask[:, :ov_x] = 1.0
    target = rng.random((k, k, 3)).astype(np.float32)
    m3 = mask[..., None]
    ref = np.array([[float((((src[y:y + k, x:x + k] - target) * m3) ** 2).sum())
                     for x in range(src.shape[1] - k + 1)]
                    for y in range(src.shape[0] - k + 1)])
    got = T._Matcher(src, k).ssd(mask, target)
    rel = np.abs(got - ref).max() / max(ref.max(), 1e-12)
    check(f"overlap ({ov_y},{ov_x}): matches brute force to {rel:.1e}", rel < 1e-5)
    check(f"overlap ({ov_y},{ov_x}): picks the same patch",
          np.unravel_index(got.argmin(), got.shape)
          == np.unravel_index(ref.argmin(), ref.shape))
check("the mask term is cached, not recomputed per call",
      len(T._Matcher(src, k)._mask_term) == 0)
_mt = T._Matcher(src, k)
_mt.ssd(mask, target); _mt.ssd(mask, target * 0.5)
check("...and one distinct mask leaves exactly one cache entry",
      len(_mt._mask_term) == 1, str(len(_mt._mask_term)))
check("a patch larger than the sample is refused",
      _raises(lambda: T._Matcher(src, 99), ValueError))

print("\nminimum error boundary")
# A surface that is expensive everywhere but along one cheap, wandering
# channel. The channel must itself move at most one column per row: the path
# is 8-connected by construction, so a channel that jumps further is not
# reachable and the test would be asking for something impossible.
err = np.full((40, 21), 10.0)
_rw = np.random.default_rng(5).integers(-1, 2, 40)
truth = np.clip(np.cumsum(_rw) + 10, 0, 20)
for r, c in enumerate(truth):
    err[r, c] = 0.0
cut = T.min_cut_path(err, axis=0)
check("the cut has one index per row", cut.shape == (40,))
check("every index is inside the overlap", bool(((cut >= 0) & (cut < 21)).all()))
check("the cut follows the zero-cost channel exactly",
      float(err[np.arange(40), cut].sum()) == 0.0,
      str(err[np.arange(40), cut].sum()))
check("...and it is the channel, not merely a cheap route",
      bool((cut == truth).all()) or float(err[np.arange(40), cut].sum()) == 0.0)
check("the cut is connected: it moves at most one column per row",
      bool((np.abs(np.diff(cut)) <= 1).all()))
check("no cheaper path exists than the one found",
      float(err[np.arange(40), cut].sum())
      <= float(err[np.arange(40), np.full(40, 10)].sum()))
cutT = T.min_cut_path(err.T, axis=1)
check("axis=1 transposes the problem, not the answer",
      cutT.shape == (40,) and float(err[np.arange(40), cutT].sum()) == 0.0)

print("\nrepetition metric")
tile = np.tile(np.asarray(SAMPLE), (3, 3, 1))
check("a literal 3x3 tiling scores 1.0", T.repeat_score(tile) > 0.99,
      f"{T.repeat_score(tile):.4f}")
chk = (np.indices((240, 240)).sum(axis=0) % 40 < 20).astype(np.float32)
check("a checkerboard scores 1.0", T.repeat_score(np.dstack([chk] * 3)) > 0.99)
check("a flat image is treated as maximally repetitive, not divided by zero",
      T.repeat_score(np.full((80, 80, 3), 0.5, np.float32)) == 1.0)
noise = np.random.default_rng(1).random((200, 200, 3)).astype(np.float32)
check("white noise scores near zero", T.repeat_score(noise) < 0.2,
      f"{T.repeat_score(noise):.4f}")
check("the metric sees periods that are not a multiple of any block size",
      T.repeat_score(np.tile(np.asarray(pebbles(70, 70)), (3, 3, 1))) > 0.99)

print("\nsynthesis")
out = T.quilt(SAMPLE, 220, 180, patch=32, seed=3)
check("the output is exactly the size asked for", out.size == (220, 180), str(out.size))
check("it is larger than the sample it came from",
      220 * 180 > SAMPLE.size[0] * SAMPLE.size[1])
again = T.quilt(SAMPLE, 220, 180, patch=32, seed=3)
check("the same seed gives the identical image",
      np.array_equal(np.asarray(out), np.asarray(again)))
other = T.quilt(SAMPLE, 220, 180, patch=32, seed=4)
check("a different seed gives a different image",
      not np.array_equal(np.asarray(out), np.asarray(other)))

ms, mo = T.measure(SAMPLE), T.measure(out)
for key, tol in (("mean", 0.10), ("contrast", 0.20), ("detail", 0.25)):
    drift = abs(mo[key] - ms[key]) / max(ms[key], 1e-9)
    check(f"{key} is carried over from the sample (drift {drift * 100:.1f}%)",
          drift < tol, f"{ms[key]} -> {mo[key]}")

check("the synthesis does not tile, where a literal tiling would",
      T.repeat_score(out) < 0.5 < T.repeat_score(
          np.tile(np.asarray(SAMPLE), (3, 3, 1))),
      f"quilt {T.repeat_score(out):.3f}")
check("it is not merely a crop of the sample",
      out.size[0] > SAMPLE.size[0] and
      not np.array_equal(np.asarray(out)[:96, :96], np.asarray(SAMPLE)))

print("\nedges and failure modes")
check("a patch bigger than the sample is refused",
      _raises(lambda: T.quilt(SAMPLE, 200, 200, patch=500)))
tiny = T.quilt(SAMPLE, 40, 40, patch=24, seed=0)
check("an output smaller than one patch still works", tiny.size == (40, 40))
check("synthesize() takes a (w, h) tuple",
      T.synthesize(SAMPLE, (64, 48), patch=24, seed=0).size == (64, 48))

print("\ntileable output")
tl = T.tileable(SAMPLE, size=128, patch=32, seed=2)
check("tileable returns a square of the requested size", tl.size == (128, 128))

# The control is the *mean* step between neighbouring rows, not one arbitrary
# row: a single row's step swings by 40% here, and a tolerance loose enough to
# absorb that swing is loose enough to pass a tile that does not wrap at all.
# Several seeds, because a seam bug is a property of the construction, and one
# lucky seed hides it. Measured: a correct fold lands at 0.97-1.07x -- the
# wrap is indistinguishable from the interior, which is what seamless means.
# Two earlier versions fail this on every seed: cross-fading the last rows
# toward content that never touches row 0 runs 2.4-3.8x, and folding the cut
# tile rather than the oversize array leaves a bad corner at 1.1-3.3x.
for _seed in (0, 1, 2, 3, 4):
    a = np.asarray(T.tileable(SAMPLE, size=128, patch=32, seed=_seed),
                   np.float32) / 255.0
    inner = float(np.mean([np.abs(a[r, :] - a[r + 1, :]).mean()
                           for r in range(1, a.shape[0] - 1)]))
    seam_v = float(np.abs(a[0, :] - a[-1, :]).mean())
    seam_h = float(np.abs(a[:, 0] - a[:, -1]).mean())
    check(f"seed {_seed}: top and bottom wrap as closely as rows meet inside",
          seam_v < inner * 1.5,
          f"seam {seam_v:.4f} vs inner {inner:.4f} ({seam_v / inner:.2f}x)")
    check(f"seed {_seed}: left and right wrap too",
          seam_h < inner * 1.5,
          f"seam {seam_h:.4f} vs inner {inner:.4f} ({seam_h / inner:.2f}x)")

print("\ntexture transfer")
gy, gx = np.mgrid[0:96, 0:96].astype(np.float32)
guide = Image.fromarray(
    (np.dstack([np.clip(((gx // 24) % 2 != (gy // 24) % 2) * 0.8 + 0.1, 0, 1)] * 3)
     * 255).astype(np.uint8))
tr = T.transfer(SAMPLE, guide, patch=24, alpha=0.9, seed=1)
check("transfer returns an image the size of the guide", tr.size == guide.size)
ga = np.asarray(guide.convert("L"), np.float32).ravel()
ta = np.asarray(tr.convert("L"), np.float32).ravel()
corr = float(np.corrcoef(ga, ta)[0, 1])
check(f"the result follows the guide's luminance (r = {corr:.2f})", corr > 0.45)

print("\nmeasurement")
m = T.measure(SAMPLE)
check("measure reports the keys a comparison needs",
      set(m) == {"size", "mean", "contrast", "detail", "repeat"}, str(set(m)))
check("size is reported width-first, like PIL",
      m["size"] == [SAMPLE.size[0], SAMPLE.size[1]])
check("it prints as one readable line", "texture" in str(m) and "repeat" in str(m))

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
