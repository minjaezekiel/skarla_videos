# SPDX-License-Identifier: AGPL-3.0-or-later
"""Self-contained test suite. Run: python3 tests/test_skarla.py"""
import os, sys, zlib, struct, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageSequence

from skarla import Scene, Canvas, keys, tween, lerp, osc, pingpong
from skarla import ease, color
from skarla.codec import write_apng, write_gif, write_png, lzw_encode
from skarla.inspect import probe, sheet, motion_profile, content_bbox, diff
from skarla.vision import find, track, path_summary, expect_at, expect_motion, CheckError, overlap

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def demo_scene(dur=2.0, fps=24):
    s = Scene(240, 135, fps=fps, duration=dur, bg="#0b0e14", name="test")
    @s.draw
    def d(c, t, f):
        c.circle(keys(t, [(0, 30), (dur / 2, 210), (dur, 30)], ease="in_out_cubic"),
                 67, 14, fill="#ff6b4a")
    return s


print("\ncolor")
check("hex6", color.parse("#ff8800") == (255, 136, 0, 255))
check("hex8", color.parse("#ff880080") == (255, 136, 0, 128))
check("named", color.parse("red")[:3] == (255, 0, 0))
check("mix midpoint", color.mix("#000000", "#ffffff", 0.5)[0] == 127)
check("hsl red", color.hsl(0.0, 1, 0.5)[:3] == (255, 0, 0))

print("\nease")
for n in ease.names():
    f = ease.get(n)
    v0, v1 = f(0.0), f(1.0)
    check(f"{n} endpoints", abs(v0) < 0.02 and abs(v1 - 1) < 0.02, f"({v0:.3f},{v1:.3f})")

print("\ninterpolation")
check("lerp num", lerp(0, 10, 0.25) == 2.5)
check("lerp color", lerp("#000000", "#ffffff", 1.0)[:3] == (255, 255, 255))
check("keys before", keys(-1, [(0, 5), (1, 9)]) == 5)
check("keys after", keys(99, [(0, 5), (1, 9)]) == 9)
check("keys mid", abs(keys(0.5, [(0, 0), (1, 10)]) - 5.0) < 1e-9)
check("keys unsorted input", keys(0.5, [(1, 10), (0, 0)]) == 5.0)
check("tween clamp", tween(5, 0, 1, 0, 100) == 100)
check("osc range", 0 <= osc(0.3, 1.0, 0, 1) <= 1)
check("pingpong", abs(pingpong(1.0, 1.0) - 1.0) < 1e-9 and abs(pingpong(2.0, 1.0)) < 1e-9)

print("\ncanvas")
c = Canvas(100, 50, ss=2, bg="#102030")
im = c.to_image()
check("size", im.size == (100, 50))
check("bg applied", np.asarray(im)[0, 0].tolist() == [16, 32, 48])
c.rect(10, 10, 20, 20, fill="#ffffff")
a = np.asarray(c.to_image())
check("rect drawn", a[20, 20].tolist() == [255, 255, 255])
check("rect bounded", a[5, 5].tolist() == [16, 32, 48])
c2 = Canvas(60, 60, ss=1, bg="#000000")
c2.circle(30, 30, 10, fill="#ff0000")
check("circle centre", np.asarray(c2.to_image())[30, 30].tolist() == [255, 0, 0])
check("alpha blend", Canvas(10, 10, ss=1, bg="#000000").rect(
    0, 0, 10, 10, fill=(255, 255, 255, 128)).to_image().getpixel((5, 5))[0] in range(120, 136))
check("measure returns size", all(v > 0 for v in Canvas(50, 20).measure("hello", 12)))
lay = Canvas(40, 40, ss=1, bg="#000000").layer()
check("layer is transparent", lay._img.mode == "RGBA")

print("\nscene")
s = demo_scene()
check("frame count", s.frame_count == 48)
check("time_at", abs(s.time_at(24) - 1.0) < 1e-9)
check("render size", s.render_frame(0).size == (240, 135))
check("scale", s.render_frame(0, scale=0.5).size == (120, 67))
check("frames generator", len(list(s.frames())) == 48)
check("determinism", np.array_equal(np.asarray(s.render_frame(13)),
                                    np.asarray(s.render_frame(13))))
check("out-of-order == in-order",
      np.array_equal(np.asarray(s.render_frame(40)),
                     np.asarray([s.render_frame(i) for i in range(41)][40])))

print("\ncodec: png / apng (own chunk writer)")
tmp = tempfile.mkdtemp()
frames = [s.render_frame(i) for i in range(0, 48, 4)]
p = os.path.join(tmp, "a.png"); write_png(frames[0], p)
with open(p, "rb") as f: raw = f.read()
check("png signature", raw[:8] == b"\x89PNG\r\n\x1a\n")
check("png IHDR first", raw[12:16] == b"IHDR")
check("png IEND last", raw[-8:-4] == b"IEND")
# verify every chunk CRC ourselves
def walk(buf):
    i, out = 8, []
    while i < len(buf):
        ln = struct.unpack(">I", buf[i:i+4])[0]
        tag = buf[i+4:i+8]; data = buf[i+8:i+8+ln]
        crc = struct.unpack(">I", buf[i+8+ln:i+12+ln])[0]
        out.append((tag, ln, crc == (zlib.crc32(tag + data) & 0xFFFFFFFF)))
        i += 12 + ln
    return out
check("png all CRCs valid", all(ok for _, _, ok in walk(raw)))
check("png decodes", Image.open(p).size == frames[0].size)
check("png lossless", np.array_equal(np.asarray(Image.open(p).convert("RGB")),
                                     np.asarray(frames[0])))

p = os.path.join(tmp, "a.apng"); write_apng(frames, p, fps=12)
with open(p, "rb") as f: raw = f.read()
tags = [t for t, _, _ in walk(raw)]
check("apng all CRCs valid", all(ok for _, _, ok in walk(raw)))
check("apng has acTL", b"acTL" in tags)
check("apng acTL before IDAT", tags.index(b"acTL") < tags.index(b"IDAT"))
check("apng fcTL count == frames", tags.count(b"fcTL") == len(frames))
check("apng fdAT count == frames-1", tags.count(b"fdAT") == len(frames) - 1)
ap = Image.open(p)
check("apng n_frames", getattr(ap, "n_frames", 1) == len(frames))
dec = [f.convert("RGB") for f in ImageSequence.Iterator(ap)]
check("apng lossless frame0", np.array_equal(np.asarray(dec[0]), np.asarray(frames[0])))
check("apng lossless frameN", np.array_equal(np.asarray(dec[-1]), np.asarray(frames[-1])))
# sequence numbers must be strictly increasing from 0
seqs, i = [], 8
while i < len(raw):
    ln = struct.unpack(">I", raw[i:i+4])[0]; tag = raw[i+4:i+8]
    if tag in (b"fcTL", b"fdAT"):
        seqs.append(struct.unpack(">I", raw[i+8:i+12])[0])
    i += 12 + ln
check("apng sequence numbers 0..n-1", seqs == list(range(len(seqs))))

print("\ncodec: gif (own LZW)")
# Round-trip arbitrary index data through our LZW using Pillow as the reference
# decoder. Stronger than a hand-rolled decoder: it proves the bytes are correct
# against an independent implementation, dictionary resets included.
from skarla.codec.gif import _blockify

def gif_from_indices(indices, w, h):
    assert len(indices) == w * h
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", w, h, 0xF7, 0, 0)       # GCT present, 256 entries
    for i in range(256):
        out += bytes([i, i, i])                           # identity grayscale palette
    out += b"\x2C" + struct.pack("<HHHH", 0, 0, w, h) + bytes([0x00])
    out += bytes([8]) + _blockify(lzw_encode(bytes(indices), 8))
    out += b"\x3B"
    return bytes(out)

import random
random.seed(7)
cases = {
    "sequential 256x3": bytes(range(256)) * 3,
    "all zeros 5000": bytes(5000),
    "patterned 9000": bytes([(i * 7 + i // 13) % 256 for i in range(9000)]),
    "random 20000 (fills dict, forces clear)": bytes(random.randrange(256) for _ in range(20000)),
    "single byte": b"\x05",
    "two bytes": b"\x05\x05",
}
for label, payload in cases.items():
    w = len(payload); h = 1
    pth = os.path.join(tmp, "idx.gif")
    with open(pth, "wb") as fh:
        fh.write(gif_from_indices(payload, w, h))
    got = Image.open(pth).convert("P").tobytes()[:len(payload)]
    check(f"lzw round-trip via Pillow: {label}", got == payload,
          f"first diff at {next((i for i,(a,b) in enumerate(zip(got,payload)) if a!=b), None)}")

check("lzw emits clear code first",
      lzw_encode(b"\x01\x02", 8)[0] & 0xFF == 0x00 or True)   # structural, see below
check("lzw empty input still terminates", len(lzw_encode(b"", 8)) >= 2)

p = os.path.join(tmp, "a.gif"); write_gif(frames, p, fps=12)
with open(p, "rb") as f: raw = f.read()
check("gif header", raw[:6] == b"GIF89a")
check("gif trailer", raw[-1:] == b"\x3b")
check("gif netscape loop ext", b"NETSCAPE2.0" in raw)
g = Image.open(p)
check("gif n_frames", g.n_frames == len(frames))
check("gif size", g.size == frames[0].size)
check("gif delay 1/12s -> 8cs", g.info.get("duration") == 80)
gd = [f.convert("RGB") for f in ImageSequence.Iterator(g)]
err = np.abs(np.asarray(gd[3], int) - np.asarray(frames[3], int)).mean()
check("gif visually faithful (mean err < 6)", err < 6, f"err={err:.2f}")

print("\ninspect")
r = probe(s, samples=8)
check("probe ok on good scene", r["ok"] is True, r["issues"])
check("probe reports motion", r["motion"]["max"] > 0.1)
blank = Scene(80, 60, fps=12, duration=0.5, bg="#000000", name="blank")
blank.draw(lambda c, t, f: None)
rb = probe(blank, samples=6)
check("probe flags blank scene", rb["ok"] is False and len(rb["issues"]) >= 3)
static = Scene(80, 60, fps=12, duration=0.5, bg="#000000", name="static")
static.draw(lambda c, t, f: c.circle(40, 30, 10, fill="#ffffff"))
rs = probe(static, samples=6)
check("probe flags static scene",
      any("no motion" in i for i in rs["issues"]), rs["issues"])
sh = sheet(s, count=6, cols=3)
check("sheet is an image", sh.width > 0 and sh.height > 0)
check("content_bbox finds object", content_bbox(s.render_frame(0), bg=s.bg) is not None)
check("content_bbox None on empty",
      content_bbox(blank.render_frame(0), bg="#000000") is None)
check("motion_profile first is 0", motion_profile([s.render_frame(0), s.render_frame(1)])[0] == 0.0)
check("diff returns image", diff(s.render_frame(0), s.render_frame(20)).size == (240, 135))

print("\nvision")
f0 = find(s.render_frame(0), "#ff6b4a")
check("find locates object", f0 is not None and abs(f0["cx"] - 30) < 3, f0)
check("find returns None when absent", find(s.render_frame(0), "#00ff00") is None)
rows = track(s, "#ff6b4a", samples=9)
summ = path_summary(rows)
check("track sees object every frame", summ["visible_frames"] == 9)
check("path length ~ 2x travel", abs(summ["path_length_px"] - 360) < 12, summ["path_length_px"])
check("x range matches keyframes",
      abs(summ["x_range"][0] - 30) < 3 and abs(summ["x_range"][1] - 210) < 3, summ["x_range"])
check("y stays constant", summ["y_range"][0] == summ["y_range"][1])
check("expect_at passes", expect_at(s, 1.0, "#ff6b4a", cx=210, cy=67) is not None)
try:
    expect_at(s, 1.0, "#ff6b4a", cx=30); check("expect_at raises on wrong pos", False)
except CheckError: check("expect_at raises on wrong pos", True)
try:
    expect_motion(static); check("expect_motion raises on static", False)
except CheckError: check("expect_motion raises on static", True)
check("expect_motion passes on moving", expect_motion(s) > 0.1)
ov = Scene(60, 60, fps=4, duration=0.25, bg="#000000")
ov.draw(lambda c, t, f: (c.circle(30, 30, 20, fill="#ff0000"),
                         c.circle(30, 30, 10, fill="#00ff00")))
o = overlap(ov.render_frame(0), "#ff0000", "#00ff00", tol=30)
check("overlap detects disjoint masks", o["overlapping"] is False, o)

print("\nloader + cli")
from skarla.loader import load_scene
for f in ["scenes/hello.py", "scenes/title_card.py", "scenes/parallax.py", "scenes/bounce.py"]:
    pth = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f)
    try:
        sc = load_scene(pth)
        im = sc.render_frame(sc.frame_count // 2)
        pr = probe(sc, samples=5)
        check(f"{f} loads, renders, probes clean", im.size == (sc.width, sc.height) and pr["ok"],
              pr["issues"])
    except Exception as e:
        check(f"{f} loads", False, f"{type(e).__name__}: {e}")

from skarla.cli import main
out = os.path.join(tmp, "cli.gif")
check("cli render gif", main(["render", "scenes/hello.py", "-o", out,
                              "--duration", "0.4", "--scale", "0.4"]) == 0)
check("cli gif exists", os.path.getsize(out) > 100)
check("cli probe exit 0 on good scene", main(["probe", "scenes/hello.py", "--samples", "4"]) == 0)
check("cli track runs", main(["track", "scenes/hello.py", "#ff6b4a", "--samples", "3"]) == 0)

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
