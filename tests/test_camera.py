# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the physical camera model.

Where a number has a published value -- angle of view, circle of confusion,
hyperfocal distance, depth-of-field limits, sunny-16 exposure -- the test
asserts against *that*, not against what this code happens to produce. A
formula that agrees with a DOF table is right; one that only agrees with
itself proves nothing.

Run: python3 tests/test_camera.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla.camera import Camera, Lens, Sensor, SENSORS, preset, match_look, PRESETS
from skarla.anim import Scene
from skarla import post

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def ff(focal, N=2.8, dist=3.0, iso=100):
    return Camera(Lens(focal, N, dist), Sensor("full-frame", iso))


print("\nangle of view vs published tables (full frame)")
# Standard published angles of view on 36x24mm.
for focal, h, v, d in [(14, 104.25, 81.20, 114.19), (24, 73.74, 53.13, 84.06),
                       (35, 54.43, 37.85, 63.44), (50, 39.60, 26.99, 46.79),
                       (85, 23.91, 16.07, 28.56), (135, 15.19, 10.18, 18.18),
                       (200, 10.29, 6.87, 12.33)]:
    c = ff(focal)
    gh, gv, gd = c.fov("horizontal"), c.fov("vertical"), c.fov("diagonal")
    check(f"{focal}mm = {h}h/{v}v/{d}d",
          abs(gh - h) < 0.1 and abs(gv - v) < 0.1 and abs(gd - d) < 0.1,
          f"got {gh:.2f}/{gv:.2f}/{gd:.2f}")

print("\ncircle of confusion vs the diagonal/1500 convention")
for fmt, want in [("full-frame", 0.029), ("aps-c", 0.019), ("micro43", 0.015),
                  ("super35", 0.021)]:
    got = Sensor(fmt).coc_mm
    check(f"{fmt} CoC {want}mm", abs(got - want) < 0.0011, f"got {got:.4f}")
check("crop factor of aps-c is ~1.53", abs(Sensor("aps-c").crop_factor - 1.525) < 0.01,
      f"{Sensor('aps-c').crop_factor:.3f}")
check("crop factor of full frame is 1", abs(Sensor("full-frame").crop_factor - 1) < 1e-9)
check("35mm equivalent of a 35mm lens on super35",
      abs(Camera(Lens(35), Sensor("super35")).equivalent_focal_length - 50.6) < 0.5,
      f"{Camera(Lens(35), Sensor('super35')).equivalent_focal_length:.1f}")

print("\nhyperfocal distance vs published tables")
for focal, N, want in [(50, 8, 10.88), (50, 2.8, 31.0), (24, 8, 2.52),
                       (35, 5.6, 7.62), (85, 1.4, 179.3)]:
    got = ff(focal, N).hyperfocal_m
    check(f"{focal}mm f/{N} -> {want}m", abs(got - want) / want < 0.02, f"got {got:.2f}m")

print("\ndepth of field vs published tables")
for focal, N, s, near, far in [(50, 2.8, 3.0, 2.739, 3.316),
                               (24, 8.0, 2.0, 1.116, 9.600),
                               (85, 1.4, 2.0, 1.978, 2.022),
                               (35, 4.0, 5.0, 3.407, 9.392)]:
    d = ff(focal, N, s).dof()
    check(f"{focal}mm f/{N} at {s}m -> {near}..{far}m",
          abs(d["near_m"] - near) < 0.02 and abs(d["far_m"] - far) / far < 0.02,
          f"got {d['near_m']:.3f}..{d['far_m']:.3f}")
c = ff(50, 8)
d = c.dof(c.hyperfocal_m)
check("focusing at the hyperfocal reaches infinity", d["far_m"] == math.inf)
check("...and its near limit is exactly half the hyperfocal",
      abs(d["near_m"] - c.hyperfocal_m / 2) < 0.01,
      f"{d['near_m']:.3f} vs {c.hyperfocal_m/2:.3f}")
check("beyond the hyperfocal is still infinite", c.dof(500)["far_m"] == math.inf)
check("stopping down deepens the field",
      ff(50, 11, 3).dof()["total_m"] > ff(50, 2, 3).dof()["total_m"] * 4)
check("a longer lens at the same distance shallows the field",
      ff(135, 4, 3).dof()["total_m"] < ff(24, 4, 3).dof()["total_m"])

print("\nblur disc at a distance")
c = ff(50, 2.0, 3.0)
check("nothing is blurred at the focus plane", float(c.coc_mm_at(3.0)) < 1e-9)
check("blur grows with distance from focus",
      c.coc_mm_at(10) > c.coc_mm_at(5) > c.coc_mm_at(3.5) > 0)
check("at the DOF limit the blur disc equals the CoC criterion",
      abs(float(c.coc_mm_at(c.dof()["far_m"])) - c.sensor.coc_mm) < 1e-4,
      f"{float(c.coc_mm_at(c.dof()['far_m'])):.5f} vs {c.sensor.coc_mm:.5f}")
check("near DOF limit matches the CoC criterion too",
      abs(float(c.coc_mm_at(c.dof()["near_m"])) - c.sensor.coc_mm) < 1e-4)
check("opening up two stops doubles the blur",
      abs(float(ff(50, 2.0, 3).coc_mm_at(10)) /
          float(ff(50, 4.0, 3).coc_mm_at(10)) - 2.0) < 1e-6)
px = c.blur_px_at(10.0, 1920)
check("blur converts to pixels through the sensor width",
      abs(float(px) - float(c.coc_mm_at(10.0)) / 36.0 * 1920) < 1e-6)

print("\nexposure")
sunny = Camera(Lens(50, 16), Sensor("full-frame", 100), shutter_angle=360, fps=125)
check("sunny 16 is EV 15", abs(sunny.ev100 - 15.0) < 0.05, f"{sunny.ev100:.3f}")
check("two stops down is two EV up",
      abs(Camera(Lens(50, 4.0)).ev100 - Camera(Lens(50, 2.0)).ev100 - 2.0) < 1e-9)
check("the nominal f/1.4 is one stop from f/2, to within its rounding",
      abs(Camera(Lens(50, 2.0)).ev100 - Camera(Lens(50, 1.4)).ev100 - 1.0) < 0.04)
check("halving the shutter time is one EV up",
      abs(Camera(Lens(50, 2), shutter_angle=90).ev100 -
          Camera(Lens(50, 2), shutter_angle=180).ev100 - 1.0) < 1e-9)
check("doubling ISO buys a stop",
      abs(Camera(sensor=Sensor(iso=200)).ev - Camera(sensor=Sensor(iso=100)).ev + 1.0) < 1e-9)

print("\nshutter angle is frame-rate independent")
check("180 degrees at 24fps is 1/48s",
      abs(Camera(shutter_angle=180, fps=24).shutter_seconds - 1 / 48) < 1e-12)
check("180 degrees at 48fps is 1/96s",
      abs(Camera(shutter_angle=180, fps=48).shutter_seconds - 1 / 96) < 1e-12)
check("90 degrees at 24fps is 1/96s",
      abs(Camera(shutter_angle=90, fps=24).shutter_seconds - 1 / 96) < 1e-12)
check("360 degrees exposes the whole frame interval",
      abs(Camera(shutter_angle=360, fps=25).shutter_seconds - 1 / 25) < 1e-12)

print("\nsensor noise follows photon statistics")
n100 = float(Camera(sensor=Sensor(iso=100)).noise_sigma(0.18))
n6400 = float(Camera(sensor=Sensor(iso=6400)).noise_sigma(0.18))
check("noise rises as sqrt(ISO) in the shot-limited regime",
      abs(n6400 / n100 - 8.0) < 0.25, f"ratio {n6400/n100:.3f}, want 8")
c = Camera(sensor=Sensor(iso=400))
check("brighter signal is absolutely noisier",
      c.noise_sigma(0.9) > c.noise_sigma(0.1))
check("...but relatively cleaner, as shot noise requires",
      c.noise_sigma(0.9) / 0.9 < c.noise_sigma(0.1) / 0.1)
check("read noise dominates in near-darkness",
      float(c.noise_sigma(0.0)) > 0,
      "a sensor with zero signal still reads out noise")
check("a bigger well is cleaner at the same ISO",
      Camera(sensor=Sensor(iso=400, full_well=60000)).noise_sigma(0.18) <
      Camera(sensor=Sensor(iso=400, full_well=15000)).noise_sigma(0.18))

print("\nnatural vignetting is the cos^4 law")
c = ff(35)
v = c.vignette_map(200, 133)
check("centre is unattenuated", abs(float(v[66, 100]) - 1.0) < 0.002, f"{v[66,100]:.4f}")
r = math.hypot(c.sensor.width_mm / 2, c.sensor.height_mm / 2)
want = (c.lens.focal_length / math.hypot(r, c.lens.focal_length)) ** 4
check("corner matches cos^4 of the field angle computed by hand",
      abs(float(v[0, 0]) - want) < 0.01, f"{v[0,0]:.4f} vs {want:.4f}")
check("a 35mm loses about a stop in the corner",
      0.4 < float(v[0, 0]) < 0.62, f"{v[0,0]:.3f}")
check("a wide lens vignettes more than a long one",
      ff(14).vignette_map(64, 43)[0, 0] < ff(135).vignette_map(64, 43)[0, 0])
check("vignette is radially symmetric",
      abs(float(v[0, 0]) - float(v[-1, -1])) < 1e-6)

print("\nlens distortion")
img = np.zeros((64, 64, 3), np.float32); img[32, 32] = 1.0
check("no distortion is the identity",
      np.array_equal(ff(50).distort(img), img))
cb = Camera(Lens(50, 2.8, 3.0, k1=0.15)); cp = Camera(Lens(50, 2.8, 3.0, k1=-0.15))
grid = np.zeros((64, 64, 3), np.float32); grid[::8, :] = 1.0; grid[:, ::8] = 1.0
check("barrel distortion changes the image", not np.array_equal(cb.distort(grid), grid))
check("barrel and pincushion differ", not np.array_equal(cb.distort(grid), cp.distort(grid)))
check("the centre pixel stays put under distortion",
      float(cb.distort(img)[32, 32, 0]) > 0.9)
check("distortion conserves the frame size", cb.distort(grid).shape == grid.shape)

print("\nmotion blur is the shutter integral, accumulated in linear light")
sc = Scene(24, 24, fps=24, duration=1.0, bg="#000", ss=1)
@sc.draw
def _half(c, t, f):
    c.clear("#ffffff" if t < 0.0 else "#000000")
cam = Camera(sensor=Sensor(iso=0), shutter_angle=180, fps=24)
cam.sensor.iso = 0
blurred = np.asarray(cam.shoot(sc, 0, samples=2).convert("L"), np.float32)
val = float(blurred.mean())
check("half-open shutter over white-on-black gives 188, not 128",
      abs(val - 187.5) < 2.0, f"got {val:.1f}")
check("...and is not the naive sRGB average", abs(val - 127.5) > 40, f"got {val:.1f}")
check("the correct value is srgb_encode(0.5)",
      abs(val / 255 - float(post.srgb_encode(np.array([[0.5]], np.float32))[0, 0])) < 0.01)

V = 400.0                      # px per second; frame 6 puts the bar mid-frame
sc2 = Scene(200, 24, fps=24, duration=1.0, bg="#000", ss=1)
@sc2.draw
def _slide(c, t, f):
    c.rect(t * V, 0, 6, 24, fill="#ffffff")
sharp = np.asarray(cam.shoot(sc2, 6, samples=1).convert("L"), np.float32)
blur = np.asarray(cam.shoot(sc2, 6, samples=16).convert("L"), np.float32)
lit = lambda a: int((a.max(axis=0) > 8).sum())
check("a 180 degree shutter smears a moving bar", lit(blur) > lit(sharp) + 2,
      f"sharp {lit(sharp)}px wide, blurred {lit(blur)}px")
blur90 = np.asarray(Camera(sensor=Sensor(iso=0), shutter_angle=90, fps=24)
                    .shoot(sc2, 6, samples=16).convert("L"), np.float32)
check("a narrower shutter angle smears less", lit(blur90) < lit(blur),
      f"90deg {lit(blur90)}px vs 180deg {lit(blur)}px")
check("one sample is an instant, not a blur",
      abs(lit(sharp) - 6) <= 2, f"{lit(sharp)}px for a 6px bar")
lin_sharp = float(post.srgb_decode(sharp / 255.0).sum())
lin_blur = float(post.srgb_decode(blur / 255.0).sum())
check("blur conserves energy in linear light",
      abs(lin_blur - lin_sharp) / lin_sharp < 0.08,
      f"{lin_blur:.1f} vs {lin_sharp:.1f}")
check("sample times straddle the frame instant",
      abs(sum(cam.sample_times(1.0, 8)) / 8 - 1.0) < 1e-12)
check("sample times span exactly the shutter-open interval",
      abs((max(cam.sample_times(1.0, 64)) - min(cam.sample_times(1.0, 64)))
          - cam.shutter_seconds * 63 / 64) < 1e-12)

print("\nrolling shutter")
readout = 0.02       # 20ms top-to-bottom
bands = 8
rs = Camera(sensor=Sensor(iso=0, readout_ms=readout * 1000), shutter_angle=180, fps=24)
a = np.asarray(rs.shoot(sc2, 6, samples=1, rolling_bands=bands).convert("L"), np.float32)


def bar_x(rows):
    m = rows.max(axis=0)
    xs = np.nonzero(m > 8)[0]
    return float(xs.mean()) if len(xs) else None


top, bottom = bar_x(a[:3]), bar_x(a[-3:])
want = V * readout * (1 - 1 / bands)
check("rolling shutter skews a horizontally moving bar", top is not None and bottom is not None)
skew = (bottom - top) if (top is not None and bottom is not None) else float("nan")
check(f"the skew equals velocity x readout ({want:.1f}px)",
      abs(skew - want) < 2.0, f"measured {skew:.1f}px")
flat = np.asarray(Camera(sensor=Sensor(iso=0, readout_ms=0), shutter_angle=180, fps=24)
                  .shoot(sc2, 6, samples=1, rolling_bands=bands).convert("L"), np.float32)
ft, fb = bar_x(flat[:3]), bar_x(flat[-3:])
check("a global shutter does not skew",
      ft is not None and fb is not None and abs(fb - ft) < 1.0,
      f"measured {None if ft is None else fb - ft}")

print("\nderived post parameters stay consistent with the optics")
wide_open, stopped = ff(50, 1.4, 3), ff(50, 16, 3)
check("a wider aperture asks for more defocus blur",
      wide_open.post_params(1920)["max_blur"] > stopped.post_params(1920)["max_blur"])
check("a higher ISO asks for more grain",
      ff(50, 2.8, 3, iso=6400).post_params()["grain_amount"] >
      ff(50, 2.8, 3, iso=100).post_params()["grain_amount"])
check("a wider lens asks for more vignette",
      ff(14).post_params()["vignette_amount"] > ff(135).post_params()["vignette_amount"])
check("post params carry the focus distance",
      ff(50, 2.8, 7.5).post_params()["focus"] == 7.5)
check("warm white balance pushes the grade warm",
      Camera(white_balance=3200).post_params()["temperature"] > 0)
check("cool white balance pushes the grade cool",
      Camera(white_balance=8000).post_params()["temperature"] < 0)
check("every post param is finite",
      all(np.isfinite(v) for v in ff(50).post_params().values()
          if isinstance(v, (int, float))))

print("\nexposing a linear buffer")
lin = np.full((48, 64, 3), 0.18, np.float32)
out = ff(35, 2.8, 3, iso=400).expose(lin, seed=1)
check("expose returns an image of the right size", isinstance(out, Image.Image)
      and out.size == (64, 48))
arr = np.asarray(out, np.float32)
check("expose stays in gamut", arr.min() >= 0 and arr.max() <= 255)
check("expose is deterministic for a seed",
      np.array_equal(np.asarray(ff(35, 2.8, 3, iso=400).expose(lin, seed=1)), arr))
check("a different seed moves the noise",
      not np.array_equal(np.asarray(ff(35, 2.8, 3, iso=400).expose(lin, seed=2)), arr))
check("the frame darkens toward the corners, as cos^4 requires",
      arr[0, 0].mean() < arr[24, 32].mean(), f"{arr[0,0].mean():.1f} vs {arr[24,32].mean():.1f}")
noisy = np.asarray(ff(35, 2.8, 3, iso=12800).expose(lin, seed=1), np.float32)
clean = np.asarray(ff(35, 2.8, 3, iso=100).expose(lin, seed=1), np.float32)
check("ISO 12800 is visibly grainier than ISO 100",
      noisy[8:40, 8:56].std() > clean[8:40, 8:56].std() * 1.5,
      f"{noisy[8:40,8:56].std():.2f} vs {clean[8:40,8:56].std():.2f}")
# A flat buffer cannot show defocus, and at 64px wide a 0.29mm disc is half a
# pixel -- the blur has to be measured at a resolution where it exists.
# At 400px wide a 0.27mm disc spans 3px, which barely dents an 8px pattern.
# The blur has to be measured where the optics put it: 800px wide gives ~6px.
pat = np.zeros((400, 800, 3), np.float32); pat[:, ::6] = 0.9
quiet = Camera(Lens(35, 1.4, 3.0), Sensor("full-frame", iso=0))
at_focus = np.asarray(quiet.expose(pat, depth_m=np.full((400, 800), 3.0, np.float32)),
                      np.float32)
far = np.asarray(quiet.expose(pat, depth_m=np.full((400, 800), 30.0, np.float32)),
                 np.float32)
roi = (slice(80, 320), slice(100, 700))
check("a depth buffer defocuses what is far from the focus plane",
      far[roi].std() < at_focus[roi].std() * 0.35,
      f"std {far[roi].std():.2f} vs {at_focus[roi].std():.2f}")
check("subjects at the focus plane stay sharp",
      at_focus[roi].std() > 40, f"{at_focus[roi].std():.1f}")
mid = np.asarray(quiet.expose(pat, depth_m=np.full((400, 800), 6.0, np.float32)),
                 np.float32)
check("defocus increases monotonically with distance past focus",
      at_focus[roi].std() > mid[roi].std() > far[roi].std(),
      f"{at_focus[roi].std():.1f} > {mid[roi].std():.1f} > {far[roi].std():.1f}")

print("\ncircle of confusion drives the defocus, not a tuned curve")
c = Camera(Lens(35, 1.4, 3.0), Sensor("full-frame"))
inf_coc = 35 ** 2 / (1.4 * (3000 - 35))
check("blur asymptotes to f^2/(N(s-f)) at infinity",
      abs(float(c.coc_mm_at(1e6)) - inf_coc) < 1e-3,
      f"{float(c.coc_mm_at(1e6)):.4f} vs {inf_coc:.4f}")
check("the far background cannot blur more than that asymptote",
      float(c.coc_mm_at(30)) < inf_coc)
cm = c.coc_px_map(np.array([[3.0, 10.0, 1e6]], np.float32), 1920)
check("coc_px_map is monotone in distance beyond focus",
      cm[0, 0] < cm[0, 1] < cm[0, 2], str(cm))
check("coc_px_map handles a non-finite depth without blowing up",
      np.isfinite(c.coc_px_map(np.array([[np.inf, np.nan]], np.float32), 1920)).all())
flat = np.full((64, 96, 3), 0.4, np.float32)
check("defocus of a flat field changes nothing measurable",
      abs(float(c.defocus(flat, np.full((64, 96), 50.0, np.float32)).mean()) - 0.4) < 1e-3)
check("sub-pixel blur is skipped rather than approximated",
      np.array_equal(c.defocus(pat, np.full((300, 400), 3.0, np.float32)), pat))

print("\nmetering")
sun = Camera(Lens(50, 16), Sensor("full-frame", 100), shutter_angle=360, fps=125,
             scene_ev100=15)
check("a sunny-16 rig metered at EV15 needs no correction",
      abs(sun.exposure_stops) < 0.05, f"{sun.exposure_stops:.3f}")
wide = Camera(Lens(50, 2.8), Sensor("full-frame", 100), shutter_angle=360, fps=125,
              scene_ev100=15)
check("opening from f/16 to f/2.8 overexposes by ~5 stops",
      abs(wide.exposure_stops - 5.06) < 0.1, f"{wide.exposure_stops:.2f}")
fast = Camera(Lens(50, 16), Sensor("full-frame", 1600), shutter_angle=360, fps=125,
              scene_ev100=15)
check("four times the ISO overexposes by 4 stops",
      abs(fast.exposure_stops - 4.0) < 0.05, f"{fast.exposure_stops:.2f}")
check("an unmetered camera leaves the buffer alone", Camera().exposure_stops == 0.0)
check("exposure compensation still applies when unmetered",
      Camera(exposure_compensation=-1.5).exposure_stops == -1.5)
dark = Camera(sensor=Sensor(iso=100), scene_ev100=5)
check("an interior metered against a daylight rig underexposes",
      dark.exposure_stops < 0, f"{dark.exposure_stops:.2f}")
over = np.asarray(Camera(Lens(35, 2.8, 3), Sensor("full-frame", 100),
                         scene_ev100=14).expose(lin, seed=1), np.float32)
under = np.asarray(Camera(Lens(35, 2.8, 3), Sensor("full-frame", 100),
                          scene_ev100=4).expose(lin, seed=1), np.float32)
check("metering actually changes the picture's brightness",
      over.mean() > under.mean() + 40, f"{over.mean():.1f} vs {under.mean():.1f}")

print("\npresets and construction")
check("every preset describes itself", all(PRESETS[k].describe()["lens"] for k in PRESETS))
check("preset returns an independent copy",
      (lambda a, b: (setattr(a.lens, "f_stop", 22), b.lens.f_stop != 22)[1])(
          preset("cinema"), preset("cinema")))
check("preset accepts overrides", preset("cinema", fps=48).fps == 48)
check("preset overrides reach the lens", preset("cinema", f_stop=5.6).lens.f_stop == 5.6)
check("preset overrides reach the sensor", preset("cinema", iso=3200).sensor.iso == 3200)
try:
    preset("cinema", nonsense=1); ok = False
except KeyError:
    ok = True
check("an unknown setting is rejected, not silently ignored", ok)
try:
    preset("no-such-rig"); ok = False
except KeyError:
    ok = True
check("an unknown preset is rejected", ok)
check("the phone preset is a wide lens in 35mm terms",
      18 < preset("phone").equivalent_focal_length < 30,
      f"{preset('phone').equivalent_focal_length:.1f}mm")
check("the macro preset has a razor-thin field",
      preset("macro").dof()["total_m"] < 0.02,
      f"{preset('macro').dof()['total_m']*1000:.1f}mm")
m = match_look(fov_deg=40.0, sensor="full-frame")
check("match_look hits the requested angle of view",
      abs(m.fov("vertical") - 40.0) < 0.01, f"{m.fov('vertical'):.3f}")
check("match_look accepts a focal length instead",
      match_look(focal_mm=85).lens.focal_length == 85)

print("\nhanding the optics to the 3D renderer")
c = ff(35)
check("to_three carries the vertical field of view",
      abs(c.to_three().fov - c.fov("vertical")) < 1e-9)
check("to_three carries the camera placement",
      c.to_three(position=(1, 2, 3)).position == (1, 2, 3))
check("describe is JSON-shaped", isinstance(c.describe()["fov"], dict))
check("format_describe is one readable block",
      c.format_describe().count("\n") == 4 and "mm f/" in c.format_describe())

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
