# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for encode preflight and the quality ladder.

Colour-space values are checked against the published Rec.709 primaries
(pure red is Y'54.2 Cb98.8 Cr255.5, which is exactly why full-range red
overflows the chroma range), and the subsampling tests check direction as well
as magnitude: 4:2:2 must lose horizontal chroma detail and keep vertical.

Run: python3 tests/test_encode_qc.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import encode_qc as Q
from skarla.camera import LADDER, Quality, preset, Camera, Lens, Sensor
from skarla.anim import Scene

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def solid(rgb, h=8, w=8):
    return np.tile(np.array(rgb, np.float32), (h, w, 1))


print("\nRec.709 Y'CbCr against the published primaries")
for name, rgb, want in [("white", (255, 255, 255), (255.0, 128.0, 128.0)),
                        ("black", (0, 0, 0), (0.0, 128.0, 128.0)),
                        ("mid grey", (128, 128, 128), (128.0, 128.0, 128.0)),
                        ("red", (255, 0, 0), (54.21, 98.79, 255.50)),
                        ("green", (0, 255, 0), (182.38, 29.71, 12.17)),
                        ("blue", (0, 0, 255), (18.41, 255.50, 116.33))]:
    got = Q.to_ycbcr(solid(rgb))[0, 0]
    check(f"{name} -> Y{want[0]} Cb{want[1]} Cr{want[2]}",
          all(abs(got[i] - want[i]) < 0.1 for i in range(3)),
          f"got {got[0]:.2f}/{got[1]:.2f}/{got[2]:.2f}")
check("a neutral grey has no chroma", abs(Q.to_ycbcr(solid((77, 77, 77)))[0, 0, 1] - 128) < 1e-4)

rng = np.random.default_rng(0)
img = (rng.random((40, 56, 3)) * 255).astype(np.float32)
check("YCbCr round-trips losslessly",
      np.abs(Q.from_ycbcr(Q.to_ycbcr(img)) - img).max() < 1e-3,
      f"max dev {np.abs(Q.from_ycbcr(Q.to_ycbcr(img)) - img).max():.2e}")
check("luma coefficients sum to one", abs(Q.KR + Q.KG + Q.KB - 1.0) < 1e-12)

print("\nchroma subsampling")
grey = np.zeros((48, 64, 3), np.float32); grey[:, ::4] = 220.0
check("a greyscale frame loses nothing to 4:2:0",
      Q.chroma_loss(grey, "4:2:0")["max_error"] < 0.01,
      str(Q.chroma_loss(grey, "4:2:0")["max_error"]))
colour = np.zeros((48, 64, 3), np.float32); colour[:, ::4] = [255, 0, 0]
check("4:4:4 is lossless by definition",
      Q.chroma_loss(colour, "4:4:4")["max_error"] < 0.01)
e420 = Q.chroma_loss(colour, "4:2:0")["mean_error"]
e422 = Q.chroma_loss(colour, "4:2:2")["mean_error"]
e411 = Q.chroma_loss(colour, "4:1:1")["mean_error"]
check("4:2:0 loses more than 4:2:2 loses more than 4:4:4", e420 >= e422 > 0,
      f"420 {e420} 422 {e422}")
check("4:1:1 loses most of all on horizontal colour detail", e411 > e420,
      f"411 {e411} vs 420 {e420}")

vert = np.zeros((48, 64, 3), np.float32); vert[:, ::2] = [255, 0, 0]
horiz = np.zeros((48, 64, 3), np.float32); horiz[::2, :] = [255, 0, 0]
check("4:2:2 destroys horizontally varying chroma",
      Q.chroma_loss(vert, "4:2:2")["mean_error"] > 10,
      str(Q.chroma_loss(vert, "4:2:2")["mean_error"]))
check("...and preserves vertically varying chroma",
      Q.chroma_loss(horiz, "4:2:2")["max_error"] < 0.01,
      str(Q.chroma_loss(horiz, "4:2:2")["max_error"]))
check("4:2:0 destroys both", Q.chroma_loss(horiz, "4:2:0")["mean_error"] > 10)

red_on_black = np.zeros((64, 64, 3), np.float32); red_on_black[:, ::3] = [255, 0, 0]
lum_matched = np.zeros((64, 64, 3), np.float32); lum_matched[:, ::3] = 54.2
check("red-on-black is the classic 4:2:0 casualty",
      Q.chroma_loss(red_on_black)["p99_error"] > 50,
      str(Q.chroma_loss(red_on_black)["p99_error"]))
check("the same pattern in luma survives untouched",
      Q.chroma_loss(lum_matched)["max_error"] < 0.01)
cl = Q.chroma_loss(red_on_black)
check("the worst tile is located on the 16x16 grid",
      0 <= cl["worst_tile"][0] < 16 and 0 <= cl["worst_tile"][1] < 16, str(cl["worst_tile"]))
check("chroma loss reports the fraction of pixels that move",
      0 < cl["pixels_over_8"] <= 1.0, str(cl["pixels_over_8"]))

print("\nbanding risk")
ramp = np.linspace(40, 62, 256, dtype=np.float32)[:, None].repeat(256, 1)
ramp3 = np.dstack([ramp] * 3)
check("a shallow gradient is flagged high risk",
      Q.banding_risk(ramp3)["risk"] == "high", Q.banding_risk(ramp3)["risk"])
dithered = np.clip(ramp3 + rng.normal(0, 2.0, ramp3.shape), 0, 255).astype(np.float32)
check("adding grain lowers the risk, which is what dither is for",
      Q.banding_risk(dithered)["undithered_ramp_fraction"] <
      Q.banding_risk(ramp3)["undithered_ramp_fraction"] * 0.5,
      f"{Q.banding_risk(dithered)['undithered_ramp_fraction']} vs "
      f"{Q.banding_risk(ramp3)['undithered_ramp_fraction']}")
flat = np.full((128, 128, 3), 90.0, np.float32)
check("a dead-flat field is not a banding risk (nothing to step through)",
      Q.banding_risk(flat)["risk"] == "low", Q.banding_risk(flat)["risk"])
steep = np.linspace(0, 255, 128, dtype=np.float32)[:, None].repeat(128, 1)
check("a steep gradient has no room to band",
      Q.banding_risk(np.dstack([steep] * 3))["risk"] == "low")
noise = (rng.random((128, 128, 3)) * 255).astype(np.float32)
check("noise is not a banding risk", Q.banding_risk(noise)["risk"] == "low")

print("\nITU-T P.910 spatial and temporal information")
check("a flat frame has no spatial information",
      Q.spatial_information(flat) < 0.01, str(Q.spatial_information(flat)))
check("noise has a lot", Q.spatial_information(noise) > 100)
check("more edges means more SI",
      Q.spatial_information(colour) > Q.spatial_information(flat))
sharp = np.zeros((64, 64, 3), np.float32); sharp[:, ::8] = 255
soft = np.asarray(Image.fromarray(sharp.astype(np.uint8)).resize((16, 16)).resize((64, 64)),
                  np.float32)
check("blurring reduces SI", Q.spatial_information(soft) < Q.spatial_information(sharp))

still = [flat.copy() for _ in range(4)]
check("a static shot has no temporal information",
      Q.temporal_information(still) < 1e-6, str(Q.temporal_information(still)))
check("a single frame has no temporal information", Q.temporal_information([flat]) == 0.0)
moving = []
for i in range(5):
    f = np.zeros((64, 64, 3), np.float32); f[:, i * 6:i * 6 + 6] = 255
    moving.append(f)
staying = [moving[0].copy() for _ in range(5)]
check("a moving bar has temporal information",
      Q.temporal_information(moving) > 20, str(Q.temporal_information(moving)))
check("...and a static one does not",
      Q.temporal_information(moving) > Q.temporal_information(staying) + 20)

print("\nbitrate advice")
base = Q.bitrate_advice(1920, 1080, 24, 45, 18)
check("more spatial detail wants more bitrate",
      Q.bitrate_advice(1920, 1080, 24, 90, 18)["suggested_bitrate_kbps"] >
      base["suggested_bitrate_kbps"])
check("more movement wants more bitrate",
      Q.bitrate_advice(1920, 1080, 24, 45, 60)["suggested_bitrate_kbps"] >
      base["suggested_bitrate_kbps"])
check("a bigger frame wants more bitrate",
      Q.bitrate_advice(3840, 2160, 24, 45, 18)["suggested_bitrate_kbps"] >
      base["suggested_bitrate_kbps"] * 3)
check("a higher frame rate wants more bitrate",
      Q.bitrate_advice(1920, 1080, 60, 45, 18)["suggested_bitrate_kbps"] >
      base["suggested_bitrate_kbps"] * 2)
starved = Q.bitrate_advice(3840, 2160, 60, 90, 60, bitrate_kbps=1500)
check("4K60 of busy content at 1.5 Mbps is starved",
      starved["verdict"] == "starved", starved["verdict"])
rich = Q.bitrate_advice(640, 360, 24, 20, 5, bitrate_kbps=20000)
check("360p of calm content at 20 Mbps is generous",
      rich["verdict"] == "generous", rich["verdict"])
check("given bpp is bitrate over pixels per second",
      abs(starved["given_bpp"] - 1500 * 1000 / (3840 * 2160 * 60)) < 1e-5)
check("headroom is the ratio of what you have to what you need",
      abs(starved["headroom"] - starved["given_bpp"] / starved["suggested_bpp"]) < 0.01)
check("no verdict is offered when no bitrate is given", "verdict" not in base)

print("\npreflight end to end")
frames = [Image.fromarray(f.astype(np.uint8)) for f in moving]
d = Q.preflight(frames, fps=24, bitrate_kbps=500)
check("preflight reports size and frame count",
      d["size"] == [64, 64] and d["frames"] == 5, str(d["size"]))
check("preflight samples valid indices",
      all(0 <= i < 5 for i in d["sampled"]) and d["sampled"] == sorted(d["sampled"]))
check("preflight always says something", len(d["notes"]) >= 1)
check("preflight carries all four measurements",
      all(k in d for k in ("chroma", "banding", "rate")))
one = Q.preflight([frames[0]], fps=24)
check("preflight works on a single frame", one["frames"] == 1 and one["rate"]["ti"] == 0.0)
check("format_preflight renders every note",
      all(n in Q.format_preflight(d) for n in d["notes"]))
try:
    Q.preflight([]); ok = False
except ValueError:
    ok = True
check("preflight refuses an empty shot", ok)

clean = [Image.fromarray(np.full((64, 64, 3), 120, np.uint8)) for _ in range(4)]
check("a safe shot is reported as safe",
      "nothing to flag" in " ".join(Q.preflight(clean, fps=24, bitrate_kbps=5000)["notes"]))
bandy = [Image.fromarray(ramp3.astype(np.uint8)) for _ in range(4)]
check("a banding shot recommends grain",
      any("grain" in n for n in Q.preflight(bandy, fps=24)["notes"]))
reddy = [Image.fromarray(red_on_black.astype(np.uint8)) for _ in range(4)]
check("a chroma-heavy shot recommends 4:2:2",
      any("4:2:2" in n for n in Q.preflight(reddy, fps=24)["notes"]))

print("\nthe offline / online quality ladder")
names = ["thumb", "draft", "preview", "final"]
costs = [LADDER[n].relative_cost for n in names]
check("the ladder is strictly ordered by cost", all(costs[i] < costs[i + 1] for i in range(3)),
      str([round(c, 5) for c in costs]))
check("final is the unit of cost", abs(LADDER["final"].relative_cost - 1.0) < 1e-12)
check("draft is at least 1000x cheaper than final", costs[1] < 1e-3, f"{costs[1]:.6f}")
check("every rung has a shutter sample", all(LADDER[n].blur_samples >= 1 for n in names))
check("only the finer rungs model rolling shutter",
      LADDER["thumb"].rolling_bands == 0 and LADDER["final"].rolling_bands > 0)

sc = Scene(32, 24, fps=24, duration=0.25, bg="#000", ss=1)
@sc.draw
def _d(c, t, f):
    c.rect(t * 60, 0, 5, 24, fill="#fff")
cam = Camera(sensor=Sensor(iso=0), shutter_angle=180, fps=24)
est = cam.cost_estimate(sc, "draft")
check("cost_estimate counts the frames", est["frames"] == sc.frame_count)
check("cost_estimate counts renders per frame",
      est["renders_per_frame"] == LADDER["draft"].blur_samples)
check("cost_estimate multiplies out",
      est["total_renders"] == est["frames"] * est["renders_per_frame"])
shots = cam.take(sc, "thumb")
check("take returns one frame per scene frame", len(shots) == sc.frame_count)
check("take honours the rung's scale",
      shots[0].size == (int(32 * 0.25), int(24 * 0.25)), str(shots[0].size))
check("take accepts an index subset", len(cam.take(sc, "thumb", indices=[0, 2])) == 2)
check("a Quality can be passed directly",
      len(cam.take(sc, Quality("custom", 0.5, 1, 1, 0), indices=[0])) == 1)
draft_f = cam.take(sc, "draft", indices=[3])[0]
thumb_f = cam.take(sc, "thumb", indices=[3])[0]
check("a finer rung renders larger", draft_f.size[0] > thumb_f.size[0])

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
