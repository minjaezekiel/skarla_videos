# SPDX-License-Identifier: AGPL-3.0-or-later
"""A camera, not a pile of sliders.

`post.py` exposes bloom strength, vignette amount, blur radius -- the knobs an
image gets. This module exposes the thing that *produces* those knobs: a lens,
a sensor and a shutter. You say "32mm at f/1.8, 180 degree shutter, ISO 1600 on
Super 35" and the depth of field, the background blur in pixels, the corner
falloff, the grain and the motion blur all follow from the optics. That is a
large cut in authoring work, and more importantly it is *consistent*: the knobs
can no longer disagree with each other, because there is only one set of facts
underneath them.

Everything here is the real formula, not a look-alike. The derived numbers
match published photographic tables, which is how the tests check them:

  field of view     2*atan(sensor / 2f)
  circle of conf.   diagonal / 1500
  hyperfocal        f^2 / (N*c) + f
  DOF limits        s(H-f) / (H +- (s-f))
  blur at distance  f^2 |s-u| / (N u (s-f))
  exposure value    log2(N^2 / t)
  natural vignette  cos^4 of the field angle
  sensor noise      sqrt(shot + read^2), shot noise from photon statistics
  motion blur       integrate the frame over the shutter-open interval
  rolling shutter   row y is exposed at t + (y/H) * readout

Two of those deserve a note, because getting them wrong is the usual way
rendered footage fails to look like footage:

* A sensor integrates **photons**, so motion blur must be averaged in linear
  light. Averaging sRGB values makes blur too dark -- a half-open shutter over
  a white object on black gives 188, not 128.
* Shutter *angle* is the quantity that stays constant across frame rates. 180
  degrees is 1/48s at 24fps and 1/96s at 48fps, which is why footage keeps its
  motion character when the frame rate changes.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2 as _cv2
except Exception:                                    # pragma: no cover
    _cv2 = None

from . import post as _post

# (width_mm, height_mm) of the imaging area.
SENSORS: dict[str, tuple[float, float]] = {
    "full-frame": (36.0, 24.0),
    "super35": (24.89, 18.66),
    "aps-c": (23.6, 15.7),
    "micro43": (17.3, 13.0),
    "1-inch": (13.2, 8.8),
    "super16": (12.52, 7.41),
    "phone": (9.6, 7.2),
    "imax": (70.41, 52.63),
    "vista-vision": (37.72, 24.92),
}

BASE_ISO = 100.0


# ---- parts ------------------------------------------------------------------
@dataclass
class Lens:
    """Focal length in mm, aperture as an f-number, focus distance in metres."""
    focal_length: float = 35.0
    f_stop: float = 2.8
    focus_distance: float = 3.0
    k1: float = 0.0            # Brown-Conrady radial distortion: - pincushion, + barrel
    k2: float = 0.0
    flare: float = 0.0         # veiling glare added to highlights
    aberration: float = 1.0    # lateral chromatic aberration, in post's units


@dataclass
class Sensor:
    """Imaging area, sensitivity and readout behaviour."""
    format: str = "super35"
    iso: float = 400.0
    read_noise: float = 2.2    # electrons RMS
    full_well: float = 30000.0  # electrons at clipping, at base ISO
    readout_ms: float = 0.0    # time to scan top to bottom; 0 = global shutter

    @property
    def size_mm(self) -> tuple[float, float]:
        return SENSORS.get(self.format, SENSORS["super35"])

    @property
    def width_mm(self) -> float:
        return self.size_mm[0]

    @property
    def height_mm(self) -> float:
        return self.size_mm[1]

    @property
    def diagonal_mm(self) -> float:
        w, h = self.size_mm
        return math.hypot(w, h)

    @property
    def coc_mm(self) -> float:
        """Acceptable circle of confusion: the Zeiss diagonal/1500 convention.

        0.029mm on full frame, which is the number every DOF table uses.
        """
        return self.diagonal_mm / 1500.0

    @property
    def crop_factor(self) -> float:
        return SENSORS["full-frame"][0] / self.width_mm


@dataclass
class Camera:
    """Lens + sensor + shutter. Everything else is derived."""
    lens: Lens = field(default_factory=Lens)
    sensor: Sensor = field(default_factory=Sensor)
    shutter_angle: float = 180.0
    fps: float = 24.0
    exposure_compensation: float = 0.0   # stops
    scene_ev100: float | None = None     # metered scene brightness; None = correct
    tone: str = "aces"
    white_balance: float = 5600.0        # kelvin of the illuminant we neutralise to
    bloom_strength: float = 0.25
    saturation: float = 1.04
    contrast: float = 1.02

    # -- geometry ------------------------------------------------------------
    def fov(self, axis="vertical") -> float:
        """Angle of view in degrees. `three.Camera.fov` is the vertical one."""
        w, h = self.sensor.size_mm
        d = {"horizontal": w, "vertical": h, "diagonal": math.hypot(w, h)}[axis]
        return math.degrees(2 * math.atan(d / (2 * self.lens.focal_length)))

    @property
    def equivalent_focal_length(self) -> float:
        """The 35mm-equivalent focal length -- what people mean by 'a 50'."""
        return self.lens.focal_length * self.sensor.crop_factor

    # -- focus ---------------------------------------------------------------
    @property
    def hyperfocal_m(self) -> float:
        """Focus here and everything from half this distance to infinity is sharp."""
        f, N, c = self.lens.focal_length, self.lens.f_stop, self.sensor.coc_mm
        return (f * f / (N * c) + f) / 1000.0

    def dof(self, distance=None) -> dict:
        """Near and far limits of acceptable sharpness, in metres."""
        s = (self.lens.focus_distance if distance is None else distance) * 1000.0
        f = self.lens.focal_length
        H = self.hyperfocal_m * 1000.0
        near = s * (H - f) / (H + s - 2 * f)
        far = math.inf if s >= H else s * (H - f) / (H - s)
        return {"near_m": near / 1000.0,
                "far_m": far if far == math.inf else far / 1000.0,
                "total_m": math.inf if far == math.inf else (far - near) / 1000.0,
                "hyperfocal_m": H / 1000.0}

    def coc_mm_at(self, distance_m) -> np.ndarray | float:
        """Blur-disc diameter on the sensor, in mm, for a subject at `distance_m`.

        c = f^2 |s - u| / (N u (s - f)), the standard thin-lens result, with u
        the subject distance and s the focus distance.
        """
        f, N = self.lens.focal_length, self.lens.f_stop
        s = self.lens.focus_distance * 1000.0
        u = np.asarray(distance_m, np.float64) * 1000.0
        u = np.maximum(u, f + 1e-6)
        return (f * f * np.abs(s - u) / (N * u * max(s - f, 1e-6)))

    def blur_px_at(self, distance_m, image_width_px: int):
        """The same blur disc, measured in output pixels."""
        return (np.asarray(self.coc_mm_at(distance_m), np.float64)
                / self.sensor.width_mm * image_width_px)

    # -- exposure ------------------------------------------------------------
    @property
    def shutter_seconds(self) -> float:
        """Shutter angle is the frame-rate-independent way to say this."""
        return (self.shutter_angle / 360.0) / max(self.fps, 1e-6)

    @property
    def ev100(self) -> float:
        """Exposure value referred to ISO 100. Sunny 16 is EV 15."""
        return math.log2(self.lens.f_stop ** 2 / max(self.shutter_seconds, 1e-9))

    @property
    def ev(self) -> float:
        """EV at the set ISO: each doubling of ISO buys a stop."""
        return self.ev100 - math.log2(self.sensor.iso / BASE_ISO)

    @property
    def exposure_stops(self) -> float:
        """Stops to apply to a scene-referred linear buffer.

        A renderer's buffer has no physical light level, so there is nothing
        for an absolute EV to be absolute against -- treating EV as a gain
        directly is what blew a mid-grey frame to pure white in testing. What
        a camera actually produces is the *deviation from correct exposure*.

        With `scene_ev100` unset the buffer is taken to be correctly exposed
        already and only `exposure_compensation` moves it. Set `scene_ev100`
        to meter against a real scene brightness (15 is sunny-16 daylight,
        ~5 is a lit interior, ~0 is candlelight) and over- or under-exposure
        then follows from the aperture, shutter and ISO as it should.
        """
        if self.scene_ev100 is None:
            return self.exposure_compensation
        return self.exposure_compensation + (self.scene_ev100 - self.ev)

    # -- sensor --------------------------------------------------------------
    def noise_sigma(self, signal):
        """Per-pixel noise standard deviation, in signal units, for a linear signal.

        Photon arrivals are Poisson, so shot noise is sqrt(electrons); read
        noise adds in quadrature. Raising ISO collects fewer electrons for the
        same output level, which is exactly why high ISO is noisy -- the model
        gives noise rising as sqrt(ISO) in the shot-limited regime, as it must.
        """
        sig = np.clip(np.asarray(signal, np.float64), 0.0, None)
        if self.sensor.iso <= 0:
            return np.zeros_like(sig)     # an ideal noiseless sensor, for tests
        gain = self.sensor.iso / BASE_ISO
        scale = self.sensor.full_well / gain          # electrons at signal == 1
        electrons = sig * scale
        sigma_e = np.sqrt(electrons + self.sensor.read_noise ** 2)
        return sigma_e / max(scale, 1e-9)

    def vignette_map(self, w: int, h: int) -> np.ndarray:
        """Natural cos^4 falloff from the field angle -- not an arbitrary curve."""
        y, x = np.mgrid[0:h, 0:w].astype(np.float64)
        mmx = self.sensor.width_mm / max(w, 1)
        mmy = self.sensor.height_mm / max(h, 1)
        rx = (x - (w - 1) / 2) * mmx
        ry = (y - (h - 1) / 2) * mmy
        r = np.hypot(rx, ry)
        cos_t = self.lens.focal_length / np.hypot(r, self.lens.focal_length)
        return (cos_t ** 4).astype(np.float32)

    def distort(self, img: np.ndarray) -> np.ndarray:
        """Brown-Conrady radial distortion: r' = r(1 + k1 r^2 + k2 r^4)."""
        k1, k2 = self.lens.k1, self.lens.k2
        if not k1 and not k2:
            return img
        h, w = img.shape[:2]
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        norm = math.hypot(cx, cy)
        nx, ny = (x - cx) / norm, (y - cy) / norm
        r2 = nx * nx + ny * ny
        f = 1 + k1 * r2 + k2 * r2 * r2
        sx = np.clip(cx + nx * f * norm, 0, w - 1)
        sy = np.clip(cy + ny * f * norm, 0, h - 1)
        x0, y0 = sx.astype(np.int32), sy.astype(np.int32)
        x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
        fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
        top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
        bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
        return top * (1 - fy) + bot * fy

    def coc_px_map(self, depth_m, image_width_px: int) -> np.ndarray:
        """Per-pixel blur-disc diameter in pixels, from the real thin-lens CoC.

        `post.depth_of_field` approximates this with |d-focus|/d scaled by a
        chosen maximum. That reads fine when it is tuned by hand, but it is not
        the optics: it has no aperture in it beyond a divisor, and it cannot
        tell you that a 35mm at f/1.4 focused at 3m throws a 0.29mm disc at
        30m. Here the blur comes from the same formula as the DOF table, so
        the defocus in the picture and the numbers in `describe()` can never
        disagree.
        """
        d = np.asarray(depth_m, np.float64)
        d = np.where(np.isfinite(d), d, self.lens.focus_distance * 1e4)
        return (self.coc_mm_at(d) / self.sensor.width_mm
                * image_width_px).astype(np.float32)

    def defocus(self, lin: np.ndarray, depth_m, levels=7) -> np.ndarray:
        """Blend a pyramid of blurs weighted by the true circle of confusion."""
        a = np.asarray(lin, np.float32)
        h, w = a.shape[:2]
        coc = self.coc_px_map(depth_m, w)
        top = float(np.percentile(coc, 99.5))
        if top < 0.6:
            return a                                   # sub-pixel: nothing to do
        top = min(top, max(4.0, w * 0.06))
        radii = np.linspace(0.0, top, levels)
        stack = []
        for r in radii:
            if r < 0.3:
                stack.append(a)
            elif _cv2 is not None:
                k = int(r * 2) * 2 + 1
                stack.append(_cv2.GaussianBlur(a, (k, k), r / 2.0))
            else:
                # Was PIL, which raised "truth value of an array is
                # ambiguous" because r comes from np.linspace and PIL compares
                # the radius against a tuple. A NumPy Gaussian avoids the
                # scalar-type trap and matches cv2 to float32 precision.
                from ._imageops import gaussian
                stack.append(gaussian(a, float(r) / 2.0))
        pos = np.clip(coc / max(top, 1e-6), 0, 1) * (levels - 1)
        lo = np.floor(pos).astype(np.int32)
        hi = np.minimum(lo + 1, levels - 1)
        fr = (pos - lo)[..., None]
        st = np.stack(stack, axis=0)
        yy, xx = np.mgrid[0:h, 0:w]
        return st[lo, yy, xx] * (1 - fr) + st[hi, yy, xx] * fr

    # -- the image-signal path ----------------------------------------------
    def post_params(self, image_width_px=1920) -> dict:
        """The `post.finish` keyword set this camera implies.

        This is the workload cut: one physical description instead of a dozen
        unrelated numbers that have to be kept consistent by hand.
        """
        far_blur = float(self.blur_px_at(self.lens.focus_distance * 40.0,
                                         image_width_px))
        corner = float(self.vignette_map(64, 64)[0, 0])
        return {
            "exposure_stops": self.exposure_stops,
            "focus": self.lens.focus_distance,
            "f_stop": self.lens.f_stop,
            "max_blur": float(np.clip(far_blur, 1.0, 48.0)),
            "bloom_strength": self.bloom_strength + self.lens.flare * 0.5,
            "tone": self.tone,
            "vignette_amount": float(np.clip(1.0 - corner, 0.0, 0.85)),
            "grain_amount": float(np.clip(self.noise_sigma(0.18) * 1.6, 0.0, 0.2)),
            "ca": self.lens.aberration,
            "saturation": self.saturation,
            "contrast": self.contrast,
            "temperature": float(np.clip((5600.0 - self.white_balance) / 6000.0, -1, 1)),
        }

    def expose(self, linear: np.ndarray, depth_m=None, seed=0) -> Image.Image:
        """Scene-referred linear radiance in, finished frame out.

        Depth, when given, is in metres and drives a real circle of confusion
        rather than a tuned blur: the same optics that produced the DOF table.
        """
        a = np.asarray(linear, np.float32)
        a = self.distort(a)
        a = a * self.vignette_map(a.shape[1], a.shape[0])[..., None]
        if self.sensor.iso > 0:
            rng = np.random.default_rng(seed)
            a = a + (rng.standard_normal(a.shape[:2]).astype(np.float32)
                     * self.noise_sigma(a.mean(axis=2)).astype(np.float32))[..., None]
        if depth_m is not None:
            a = self.defocus(a, depth_m)      # real CoC, not post's approximation
        p = self.post_params(a.shape[1])
        p["grain_amount"] = 0.0          # already applied, with real statistics
        p["vignette_amount"] = 0.0       # already applied, with the cos^4 law
        p.pop("focus", None)             # defocus is done; do not do it twice
        return _post.finish(np.clip(a, 0, None), None, seed=seed, **p)

    # -- motion --------------------------------------------------------------
    def sample_times(self, t: float, samples: int) -> list[float]:
        """Shutter-open instants for the frame starting at t, centred on it."""
        if samples <= 1:
            return [t]
        d = self.shutter_seconds
        return [t - d / 2 + d * (i + 0.5) / samples for i in range(samples)]

    def shoot(self, scene, index: int, samples=8, rolling_bands=0, scale=1.0):
        """Render one frame of a Scene the way a camera would record it.

        Motion blur is the shutter integral, taken over the real shutter-open
        interval and accumulated in **linear light** because that is what a
        sensor does. Accumulating sRGB values instead makes every blur too
        dark: a half-open shutter over white-on-black gives 128 rather than the
        correct 188.

        Rolling shutter, when the sensor has a readout time, exposes row y at
        t + (y/H)*readout. That is what skews a fast pan and wobbles a whip.
        """
        t0 = scene.time_at(index)
        if rolling_bands and self.sensor.readout_ms > 0:
            return self._rolling(scene, t0, samples, int(rolling_bands), scale)
        acc = None
        for t in self.sample_times(t0, samples):
            lin = _post.srgb_decode(
                np.asarray(scene.render_time(t, scale=scale).convert("RGB"),
                           np.float32) / 255.0)
            acc = lin if acc is None else acc + lin
        return Image.fromarray(
            (np.clip(_post.srgb_encode(acc / max(samples, 1)), 0, 1) * 255
             ).astype(np.uint8), "RGB")

    def _rolling(self, scene, t0, samples, bands, scale):
        readout = self.sensor.readout_ms / 1000.0
        out = None
        for b in range(bands):
            frac = (b + 0.5) / bands
            acc = None
            for t in self.sample_times(t0 + frac * readout, samples):
                lin = _post.srgb_decode(
                    np.asarray(scene.render_time(t, scale=scale).convert("RGB"),
                               np.float32) / 255.0)
                acc = lin if acc is None else acc + lin
            acc /= max(samples, 1)
            if out is None:
                out = np.zeros_like(acc)
            h = acc.shape[0]
            y0, y1 = int(b * h / bands), int((b + 1) * h / bands)
            out[y0:y1] = acc[y0:y1]
        return Image.fromarray(
            (np.clip(_post.srgb_encode(out), 0, 1) * 255).astype(np.uint8), "RGB")

    def take(self, scene, quality="draft", indices=None):
        """Render a whole scene through this camera at a quality rung.

        Returns a list of frames. Iterate at "draft", conform at "final".
        """
        q = quality if isinstance(quality, Quality) else LADDER[quality]
        rng = range(scene.frame_count) if indices is None else list(indices)
        return [self.shoot(scene, i, samples=q.blur_samples,
                           rolling_bands=q.rolling_bands, scale=q.scale)
                for i in rng]

    def cost_estimate(self, scene, quality="draft") -> dict:
        """What a take will cost, before paying for it."""
        q = quality if isinstance(quality, Quality) else LADDER[quality]
        renders = max(q.blur_samples, 1) * max(q.rolling_bands, 1)
        return {"quality": q.name, "frames": scene.frame_count,
                "renders_per_frame": renders,
                "total_renders": scene.frame_count * renders,
                "pixels_per_render": int(scene.width * q.scale * scene.height
                                         * q.scale * q.ss ** 2),
                "relative_cost": round(q.relative_cost, 5)}

    # -- reporting -----------------------------------------------------------
    def to_three(self, position=(0, 1.5, 5), target=(0, 0, 0), up=(0, 1, 0)):
        """A `three.Camera` whose field of view comes from the real optics."""
        from .three import Camera as ThreeCamera
        return ThreeCamera(position=position, target=target, up=up,
                           fov=self.fov("vertical"))

    def describe(self) -> dict:
        d = self.dof()
        return {
            "lens": f"{self.lens.focal_length:g}mm f/{self.lens.f_stop:g}",
            "equivalent": f"{self.equivalent_focal_length:.0f}mm (35mm equiv)",
            "sensor": f"{self.sensor.format} "
                      f"{self.sensor.width_mm:g}x{self.sensor.height_mm:g}mm",
            "fov": {k: round(self.fov(k), 2)
                    for k in ("horizontal", "vertical", "diagonal")},
            "coc_mm": round(self.sensor.coc_mm, 4),
            "focus_m": self.lens.focus_distance,
            "dof": {"near_m": round(d["near_m"], 3),
                    "far_m": ("inf" if d["far_m"] == math.inf else round(d["far_m"], 3)),
                    "total_m": ("inf" if d["total_m"] == math.inf
                                else round(d["total_m"], 3))},
            "hyperfocal_m": round(self.hyperfocal_m, 3),
            "shutter": f"{self.shutter_angle:g}deg = 1/{1/self.shutter_seconds:.0f}s "
                       f"at {self.fps:g}fps",
            "iso": self.sensor.iso,
            "ev100": round(self.ev100, 2),
            "noise_at_mid_grey": round(float(self.noise_sigma(0.18)), 5),
            "rolling_shutter_ms": self.sensor.readout_ms,
        }

    def format_describe(self) -> str:
        d = self.describe()
        return "\n".join([
            f"{d['lens']}  on {d['sensor']}  [{d['equivalent']}]",
            f"  fov        {d['fov']['horizontal']}h x {d['fov']['vertical']}v "
            f"({d['fov']['diagonal']} diag)",
            f"  focus      {d['focus_m']}m   dof {d['dof']['near_m']}..{d['dof']['far_m']}m"
            f"   hyperfocal {d['hyperfocal_m']}m",
            f"  shutter    {d['shutter']}",
            f"  sensor     ISO {d['iso']}   EV100 {d['ev100']}   "
            f"noise@grey {d['noise_at_mid_grey']}   CoC {d['coc_mm']}mm",
        ])


# ---- the offline / online ladder -------------------------------------------
@dataclass(frozen=True)
class Quality:
    """One rung of the proxy ladder.

    Film post has always worked offline-then-online: cut against low-resolution
    proxies, conform once at full quality at the end. It is the right shape for
    an agent too, because the expensive settings are exactly the ones that do
    not change a decision. Shutter samples, supersampling and resolution all
    multiply, so iterating at `draft` and conforming once at `final` is two
    orders of magnitude cheaper than working at `final` throughout.
    """
    name: str
    scale: float          # render resolution multiplier
    ss: int               # canvas supersampling
    blur_samples: int     # shutter integral samples
    rolling_bands: int    # rolling-shutter row bands, 0 = global shutter

    @property
    def relative_cost(self) -> float:
        """Roughly how much work a frame costs against `final` == 1.0."""
        f = LADDER["final"]
        mine = self.scale ** 2 * self.ss ** 2 * self.blur_samples * max(self.rolling_bands, 1)
        full = f.scale ** 2 * f.ss ** 2 * f.blur_samples * max(f.rolling_bands, 1)
        return mine / full


LADDER: dict[str, Quality] = {
    "thumb":   Quality("thumb", 0.25, 1, 1, 0),
    "draft":   Quality("draft", 0.50, 1, 2, 0),
    "preview": Quality("preview", 0.75, 2, 4, 4),
    "final":   Quality("final", 1.00, 2, 16, 16),
}


# ---- rigs you would actually ask for ---------------------------------------
PRESETS: dict[str, Camera] = {
    "cinema": Camera(Lens(35, 2.0, 3.0, aberration=0.8),
                     Sensor("super35", 800, readout_ms=0.0), 180, 24),
    "anamorphic": Camera(Lens(40, 2.8, 4.0, k1=-0.04, flare=0.6, aberration=1.6),
                         Sensor("super35", 400), 172.8, 24, bloom_strength=0.45),
    "documentary": Camera(Lens(24, 4.0, 5.0, aberration=0.6),
                          Sensor("full-frame", 1600, readout_ms=16.0), 180, 30),
    "phone": Camera(Lens(5.6, 1.8, 1.2, k1=0.03, aberration=1.2),
                    Sensor("phone", 250, read_noise=3.0, full_well=6000,
                           readout_ms=22.0), 300, 30, contrast=1.1, saturation=1.15),
    "macro": Camera(Lens(100, 5.6, 0.3), Sensor("full-frame", 200), 180, 24),
    "vintage": Camera(Lens(50, 1.4, 2.0, k1=0.02, flare=0.9, aberration=2.2),
                      Sensor("full-frame", 400), 180, 24,
                      tone="filmic", saturation=0.95, bloom_strength=0.55),
    "broadcast": Camera(Lens(18, 2.8, 6.0, aberration=0.3),
                        Sensor("1-inch", 400), 180, 50, contrast=1.0),
    "imax": Camera(Lens(80, 4.0, 8.0, aberration=0.2),
                   Sensor("imax", 200), 180, 24, bloom_strength=0.15),
}


def preset(name: str, **overrides) -> Camera:
    """A named rig, optionally adjusted: preset('cinema', fps=30)."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    cam = PRESETS[name]
    cam = replace(cam, lens=replace(cam.lens), sensor=replace(cam.sensor))
    for k, v in overrides.items():
        if hasattr(cam.lens, k):
            setattr(cam.lens, k, v)
        elif hasattr(cam.sensor, k):
            setattr(cam.sensor, k, v)
        elif hasattr(cam, k):
            setattr(cam, k, v)
        else:
            raise KeyError(f"no such camera setting: {k}")
    return cam


def match_look(focal_mm=None, fov_deg=None, sensor="super35", **kw) -> Camera:
    """Build a camera from whichever of focal length / angle of view you know."""
    if focal_mm is None:
        if fov_deg is None:
            raise ValueError("give focal_mm or fov_deg")
        h = SENSORS.get(sensor, SENSORS["super35"])[1]
        focal_mm = h / (2 * math.tan(math.radians(fov_deg) / 2))
    cam = Camera(Lens(focal_mm), Sensor(sensor))
    return preset_apply(cam, kw)


def preset_apply(cam: Camera, kw: dict) -> Camera:
    for k, v in kw.items():
        if hasattr(cam.lens, k):
            setattr(cam.lens, k, v)
        elif hasattr(cam.sensor, k):
            setattr(cam.sensor, k, v)
        elif hasattr(cam, k):
            setattr(cam, k, v)
        else:
            raise KeyError(f"no such camera setting: {k}")
    return cam
