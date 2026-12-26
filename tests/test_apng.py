# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for inter-frame APNG: write only what changed.

The claim is narrow and has to be shown rather than asserted: the file gets
smaller, and the animation that comes back out is *the same animation*. So
every size measurement here is paired with a decode, and the decode is
compared pixel for pixel against the frames that went in.

The second claim is that it never costs anything. Content that genuinely
changes everywhere -- full-frame noise, a camera pan -- must come out the
same size as writing whole frames, not larger, because a crop restarts zlib
with no history and can lose to the frame it replaces.

Run: python3 tests/test_apng.py
"""
import io, os, struct, sys, tempfile, shutil, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageSequence

from skarla.codec import apng as A

PASS = FAIL = 0
TMP = tempfile.mkdtemp(prefix="skarla-apng-")


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def _raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def pil(a):
    return Image.fromarray(np.clip(np.asarray(a), 0, 255).astype(np.uint8))


def played(data):
    """The frames a player actually holds on, and for how long.

    Zero-delay entries are steps in drawing a frame, not frames. Reading an
    APNG without knowing that is exactly the mistake this file exists to
    stop anyone making.
    """
    im = Image.open(io.BytesIO(data))
    out = []
    for fr in ImageSequence.Iterator(im):
        out.append((np.asarray(fr.convert("RGB"), np.uint8),
                    float(fr.info.get("duration", 0) or 0)))
    return [a for a, d in out if d > 0], [d for _a, d in out if d > 0]


def walk(raw):
    tags, i = [], 8
    while i + 8 <= len(raw):
        ln = struct.unpack(">I", raw[i:i + 4])[0]
        tag = raw[i + 4:i + 8]
        body = raw[i + 8:i + 8 + ln]
        crc = struct.unpack(">I", raw[i + 8 + ln:i + 12 + ln])[0]
        tags.append((tag, body, crc == (zlib.crc32(tag + body) & 0xFFFFFFFF)))
        i += 12 + ln
    return tags


def fctls(raw):
    """Every fcTL as (seq, w, h, x, y, delay_num, delay_den, dispose, blend)."""
    return [struct.unpack(">IIIIIHHBB", b)
            for t, b, _ in walk(raw) if t == b"fcTL"]


# ---------------------------------------------------------------------------
# fixtures, each one a different kind of change
# ---------------------------------------------------------------------------
RNG = np.random.default_rng(0)
H, W = 120, 200
BG = (RNG.random((H, W, 3)) * 60 + 30).astype(np.uint8)
YY, XX = np.mgrid[0:H, 0:W]


def ball(n=12):
    out = []
    for i in range(n):
        a = BG.copy()
        a[(XX - 18 - i * 14) ** 2 + (YY - 60) ** 2 < 11 ** 2] = (250, 80, 40)
        out.append(pil(a))
    return out


def two_balls(n=12):
    """Change at the top and change at the bottom: one box covers the lot."""
    out = []
    for i in range(n):
        a = BG.copy()
        a[(XX - 18 - i * 14) ** 2 + (YY - 20) ** 2 < 9 ** 2] = (250, 80, 40)
        a[(XX - 180 + i * 14) ** 2 + (YY - 100) ** 2 < 9 ** 2] = (40, 80, 250)
        out.append(pil(a))
    return out


HELD = [pil(BG)] * 12
NOISE = [pil(RNG.random((H, W, 3)) * 255) for _ in range(12)]
PAN = [pil(np.roll(BG, i * 5, axis=1)) for i in range(12)]
BALL = ball()
TWO = two_balls()

print("the rectangle that changed")
a0 = np.asarray(BALL[0].convert("RGB"), np.uint8)
a1 = np.asarray(BALL[1].convert("RGB"), np.uint8)
r = A.dirty_rect(a0, a1)
check("dirty_rect finds a box", r is not None and len(r) == 4)
x, y, rw, rh = r
check("the box really contains every changed pixel",
      not np.any(np.any(a0 != a1, axis=2)[
          np.r_[0:y, y + rh:H]]) and
      not np.any(np.any(a0 != a1, axis=2)[:, np.r_[0:x, x + rw:W]]))
check("and it is tight: trimming a row would drop a change",
      np.any(np.any(a0 != a1, axis=2)[y]) and
      np.any(np.any(a0 != a1, axis=2)[y + rh - 1]))
check("identical frames have no box at all", A.dirty_rect(a0, a0) is None)
check("a mismatched pair is refused rather than guessed at",
      _raises(lambda: A.dirty_rect(a0, a0[:10]), ValueError))
check("a single changed pixel gives a 1x1 box",
      A.dirty_rect(a0, np.where(
          (YY == 5)[..., None] & (XX == 7)[..., None], 255 - a0, a0))
      == (7, 5, 1, 1))

print("\nrow bands, for change that is scattered")
b0 = np.asarray(TWO[0].convert("RGB"), np.uint8)
b1 = np.asarray(TWO[1].convert("RGB"), np.uint8)
one = A.dirty_rect(b0, b1)
many = A.dirty_bands(b0, b1, bands=4)
check("two things moving far apart give one box covering both",
      one[3] > H * 0.6, f"height {one[3]} of {H}")
check("bands split them", len(many) == 2, str(many))
check("and cover less than the single box",
      sum(w * h for _x, _y, w, h in many) < one[2] * one[3] * 0.6,
      f"{sum(w*h for _x,_y,w,h in many)} vs {one[2]*one[3]}")
check("every changed pixel is inside some band",
      np.array_equal(
          np.any(b0 != b1, axis=2),
          np.any(b0 != b1, axis=2) & np.add.reduce(
              [np.zeros((H, W), bool)] +
              [((YY >= yy_) & (YY < yy_ + hh) & (XX >= xx_) & (XX < xx_ + ww))
               for xx_, yy_, ww, hh in many])))
check("bands never exceed the number asked for",
      all(len(A.dirty_bands(b0, b1, bands=k)) <= k for k in (1, 2, 3, 4, 8)))
check("bands=1 agrees with dirty_rect",
      A.dirty_bands(b0, b1, bands=1) == [one])
check("identical frames give no bands", A.dirty_bands(b0, b0) == [])

print("\nplanning is free and happens before the encode")
pl = A.plan(BALL)
check("one entry per frame", len(pl) == len(BALL))
check("the first frame is a full-size key",
      pl[0]["kind"] == "key" and pl[0]["rects"] == [(0, 0, W, H)])
check("the rest are rectangles", {p["kind"] for p in pl[1:]} == {"rect"})
check("a held clip is planned as held",
      {p["kind"] for p in A.plan(HELD)[1:]} == {"held"})
check("full-frame noise falls back to whole frames",
      {p["kind"] for p in A.plan(NOISE)[1:]} == {"full"})
check("so does a pan", {p["kind"] for p in A.plan(PAN)[1:]} == {"full"})
check("plan(bands=4) reports several rectangles where there are several",
      any(len(p["rects"]) > 1 for p in A.plan(TWO, bands=4)))

print("\nthe file is smaller, and it is the same animation")
cases = {"a ball on a static background": BALL,
         "two balls, far apart": TWO,
         "nothing moving at all": HELD,
         "full-frame noise": NOISE,
         "a camera pan": PAN}
for name, fs in cases.items():
    whole, _ = A.encode_apng(fs, fps=12, inter=False)
    inter, st = A.encode_apng(fs, fps=12, inter=True)
    ref = [np.asarray(f.convert("RGB"), np.uint8) for f in fs]
    got, durs = played(inter)
    same = len(got) == len(ref) and all(np.array_equal(p, q)
                                        for p, q in zip(got, ref))
    ratio = len(whole) / len(inter)
    check(f"{name}: {len(whole):,} -> {len(inter):,} ({ratio:.2f}x)",
          ratio >= 0.999, f"inter must never be larger")
    check(f"{name}: decodes to exactly the frames that went in", same)

ball_whole, _ = A.encode_apng(BALL, fps=12, inter=False)
ball_inter, _ = A.encode_apng(BALL, fps=12, inter=True)
check("local motion over a still background is a large win, not a token one",
      len(ball_whole) / len(ball_inter) > 5,
      f"{len(ball_whole)/len(ball_inter):.2f}x")
noise_w, _ = A.encode_apng(NOISE, fps=12, inter=False)
noise_i, _ = A.encode_apng(NOISE, fps=12, inter=True)
check("and content that truly changes everywhere costs exactly nothing",
      len(noise_w) == len(noise_i), f"{len(noise_w)} vs {len(noise_i)}")

print("\nsub-frames: several rectangles for one frame")
one_b, s1 = A.encode_apng(TWO, fps=12, bands=1)
four_b, s4 = A.encode_apng(TWO, fps=12, bands=4)
check(f"bands beat a single box on scattered change "
      f"({len(one_b):,} -> {len(four_b):,})", len(four_b) < len(one_b) * 0.8)
check("more sub-frames are written than there are frames",
      s4["sub_frames"] > s4["frames"])
check("acTL counts the sub-frames, as the spec requires",
      struct.unpack(">II", [b for t, b, _ in walk(four_b)
                            if t == b"acTL"][0])[0] == s4["sub_frames"])
got4, durs4 = played(four_b)
ref = [np.asarray(f.convert("RGB"), np.uint8) for f in TWO]
check("but the animation that plays is the one that was written",
      len(got4) == len(ref) and all(np.array_equal(p, q)
                                    for p, q in zip(got4, ref)))
check("every frame still holds for the same time",
      len(set(round(d, 3) for d in durs4)) == 1 and abs(durs4[0] - 1000 / 12) < 1,
      str(durs4[:3]))
check("the extra sub-frames show for no time",
      sum(1 for t, b, _ in walk(four_b)
          if t == b"fcTL" and struct.unpack(">IIIIIHHBB", b)[5] == 0)
      == s4["sub_frames"] - s4["frames"])
check("bands=1 writes exactly one fcTL per frame",
      s1["sub_frames"] == s1["frames"])

print("\nthe chunks are what the spec says")
raw = A.encode_apng(BALL, fps=12)[0]
tags = [t for t, _, _ in walk(raw)]
check("every CRC checks out", all(ok for _t, _b, ok in walk(raw)))
check("acTL comes before IDAT", tags.index(b"acTL") < tags.index(b"IDAT"))
check("the first frame still lives in IDAT, so a still reader sees it",
      tags.count(b"IDAT") == 1)
seqs = [f[0] for f in fctls(raw)]
fd = [struct.unpack(">I", b[:4])[0] for t, b, _ in walk(raw) if t == b"fdAT"]
allseq = sorted(seqs + fd)
check("sequence numbers are 0..n-1 with no gaps and no repeats",
      allseq == list(range(len(allseq))), str(allseq[:8]))
f0 = fctls(raw)[0]
check("the first frame is the full canvas at the origin, as required",
      (f0[1], f0[2], f0[3], f0[4]) == (W, H, 0, 0), str(f0))
check("every later frame is smaller than the canvas here",
      all(f[1] * f[2] < W * H for f in fctls(raw)[1:]))
check("dispose is NONE and blend is SOURCE on every frame",
      all((f[7], f[8]) == (A.DISPOSE_NONE, A.BLEND_SOURCE)
          for f in fctls(raw)))
check("no rectangle escapes the canvas",
      all(f[3] + f[1] <= W and f[4] + f[2] <= H for f in fctls(raw)))
check("no rectangle is empty, which the spec forbids",
      all(f[1] > 0 and f[2] > 0 for f in fctls(raw)))
held_raw = A.encode_apng(HELD, fps=12)[0]
check("a held frame is written as the smallest legal rectangle",
      all((f[1], f[2]) == (1, 1) for f in fctls(held_raw)[1:]))

print("\ntiming, and what the project's own reader makes of it")
check("delay is exact at the frame rate, not rounded to milliseconds",
      all((f[5], f[6]) == (1, 12) for f in fctls(raw)))
d = A.encode_apng(BALL, delays=[0.5] * len(BALL))[0]
check("explicit delays are honoured",
      all((f[5], f[6]) == (500, 1000) for f in fctls(d)))

from skarla import ingest
for nb in (1, 4):
    p = os.path.join(TMP, f"two{nb}.apng")
    A.write_apng(TWO, p, fps=12, bands=nb)
    info = ingest.probe_container(p)
    check(f"bands={nb}: ingest reads {len(TWO)} frames, not the sub-frames",
          info["frames"] == len(TWO), str(info))
    check(f"bands={nb}: and reads the frame rate it was written at",
          abs(info["fps"] - 12) < 0.01, str(info["fps"]))
    frames, _t, _i = ingest.decode(p, times=[0.0, 0.5])
    check(f"bands={nb}: sampling gives whole composited pictures",
          len(frames) == 2 and frames[0].size == (W, H))
    check(f"bands={nb}: and the picture is the frame, not a half-drawn one",
          np.array_equal(np.asarray(frames[0].convert("RGB"), np.uint8),
                         np.asarray(TWO[0].convert("RGB"), np.uint8)))

from skarla import bitstream as bs
p = os.path.join(TMP, "verify.apng")
A.write_apng(BALL, p, fps=12, bands=4)
v = bs.verify(p)
check("a sub-framed file passes the project's own verifier",
      v.get("ok") is not False, str(v)[:200])

print("\nedges")
check("no frames is refused", _raises(lambda: A.encode_apng([]), ValueError))
check("frames of different sizes are refused by index",
      _raises(lambda: A.encode_apng([pil(BG), pil(BG[:10])]), ValueError))
one_frame, st1 = A.encode_apng([pil(BG)], fps=12)
check("a single frame still writes a valid file",
      len(played(one_frame)[0]) == 1 and st1["sub_frames"] == 1)
two_px = A.encode_apng([pil(np.zeros((2, 2, 3))), pil(np.ones((2, 2, 3)) * 255)])[0]
check("a 2x2 animation does not fall over", len(played(two_px)[0]) == 2)
check("write_apng still returns the byte count",
      A.write_apng(BALL, os.path.join(TMP, "x.apng"), fps=12)
      == os.path.getsize(os.path.join(TMP, "x.apng")))
check("pixels_saved is reported and agrees with the plan",
      abs(A.encode_apng(BALL)[1]["pixels_saved"]
          - (1 - sum(r[2] * r[3] for s in A.plan(BALL) for r in s["rects"])
             / (W * H * len(BALL)))) < 1e-4)   # stats round to 4 places

shutil.rmtree(TMP, ignore_errors=True)
print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
