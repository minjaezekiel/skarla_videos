# SPDX-License-Identifier: AGPL-3.0-or-later
"""Turn a still photograph into motion: matte, depth, layers, parallax, water.

A single image already contains most of a shot. What it lacks is the camera
move and the ambient motion that make it read as footage, and both can be
recovered or invented cheaply:

  matte   the subject lifted out by the OS segmenter (macOS Vision), so a
          person is never torn in half by a depth band
  depth   focus falloff and scene layout, weighted by how much each pixel
          can actually be trusted to carry a focus cue, then propagated
          along picture edges with a guided filter
  layers  the image cut into depth bands, each backed by a pyramid fill so
          sliding it aside does not reveal holes
  motion  a camera move that displaces near layers further than far ones,
          plus water shimmer and light

This animates the *scene*. It does not fabricate what a person in the frame
does: a subject keeps doing exactly what the photograph shows them doing, the
way a camera move over a still does. Synthesising someone's behaviour from a
photograph of them is a different thing and is deliberately not here -- see
the likeness section of VOICE.md.
"""
from __future__ import annotations
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from .anim import Scene

try:
    import cv2 as _cv2
except Exception:                                    # pragma: no cover
    _cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
MATTE_SRC = os.path.join(HERE, "_matte.swift")
CACHE = os.path.expanduser("~/.cache/skarla")


# ---- small numeric helpers --------------------------------------------------
def _luma(a: np.ndarray) -> np.ndarray:
    return (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.float32)


def _box(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1) square. cv2 when present, summed-area table otherwise."""
    if r < 1:
        return a.astype(np.float32)
    a = np.ascontiguousarray(a, np.float32)
    if _cv2 is not None:
        k = 2 * r + 1
        return _cv2.blur(a, (k, k), borderType=_cv2.BORDER_REPLICATE)
    pad = np.pad(a, ((r, r), (r, r)), mode="edge")
    c = np.cumsum(np.cumsum(pad, axis=0, dtype=np.float64), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    k = 2 * r + 1
    out = c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]
    return (out / float(k * k)).astype(np.float32)


def guided_filter(p: np.ndarray, guide: np.ndarray, radius=16, eps=1e-3) -> np.ndarray:
    """He et al. guided filter: smooth `p` without crossing edges in `guide`.

    This is what keeps estimated depth from bleeding across a silhouette. A
    plain blur drags the subject's depth out over the sea and every parallax
    frame tears along the outline; the guided filter pins the transition to
    where the picture itself has an edge.
    """
    I = guide.astype(np.float32)
    p = p.astype(np.float32)
    mI, mp = _box(I, radius), _box(p, radius)
    cov = _box(I * p, radius) - mI * mp
    var = _box(I * I, radius) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return _box(a, radius) * I + _box(b, radius)


def _resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    if a.shape[1] == w and a.shape[0] == h:
        return a.astype(np.float32)
    if _cv2 is not None:
        return _cv2.resize(np.ascontiguousarray(a, np.float32), (w, h),
                           interpolation=_cv2.INTER_LINEAR)
    # Not via uint8: this resizes depth maps and linear-light buffers too, and
    # a round trip through 8 bits clips everything outside [0, 1].
    from ._imageops import bilinear
    return bilinear(a, w, h)


# ---- subject matting (macOS Vision) -----------------------------------------
def _matte_binary() -> str | None:
    """Compile the Vision helper once and cache it: interpreting it costs ~25s."""
    if not os.path.exists(MATTE_SRC) or not shutil.which("swiftc"):
        return None
    out = os.path.join(CACHE, "matte")
    try:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(MATTE_SRC):
            return out
        os.makedirs(CACHE, exist_ok=True)
        r = subprocess.run(["swiftc", "-O", "-o", out, MATTE_SRC],
                           capture_output=True, timeout=300)
        return out if r.returncode == 0 and os.path.exists(out) else None
    except Exception:
        return None


def _read_f32(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        b = fh.read()
    w, h = np.frombuffer(b, "<u4", 2)
    return np.frombuffer(b, "<f4", int(w) * int(h), 8).reshape(int(h), int(w)).copy()


def subject_matte(img: Image.Image) -> dict:
    """Lift the subject(s) and locate faces using the OS segmenter.

    Returns {"masks": [HxW float 0..1], "faces": [...], "source": str}. An empty
    mask list means no segmenter was available or it found nothing -- callers
    fall back to the pure heuristic, which still works, just less cleanly.
    """
    empty = {"masks": [], "faces": [], "source": None}
    binary = _matte_binary()
    if binary is None:
        return empty
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "in.png")
        img.convert("RGB").save(src)
        try:
            r = subprocess.run([binary, src, td], capture_output=True, timeout=180)
        except Exception:
            return empty
        if r.returncode != 0:
            return empty
        try:
            rep = json.loads(r.stdout.decode() or "{}")
        except Exception:
            return empty
        masks = []
        for inst in rep.get("instances", []):
            if inst.get("index", -1) < 0:            # the union; keep only parts
                continue
            p = os.path.join(td, inst["file"])
            if os.path.exists(p):
                masks.append(_read_f32(p))
        if not masks:                                 # person-segmentation path
            for inst in rep.get("instances", []):
                p = os.path.join(td, inst["file"])
                if os.path.exists(p):
                    masks.append(_read_f32(p))
        return {"masks": masks, "faces": rep.get("faces", []),
                "source": rep.get("source")}


# ---- depth ------------------------------------------------------------------
def focus_cue(gray: np.ndarray, radius=4):
    """Local defocus estimate, with a confidence that says where to believe it.

    Sharpness alone is a trap: a patterned shirt reads as "sharp" and a cheek
    reads as "flat", so a raw sharpness map calls texture near and skin far.
    What carries focus information is high-frequency energy *relative to local
    contrast*, and only where there is contrast at all. Flat regions get
    confidence ~0 and have their depth interpolated from neighbours instead.
    """
    lo = _box(gray, radius)
    hf = _box(np.abs(gray - lo), radius)              # fine detail
    contrast = np.sqrt(np.maximum(_box(gray * gray, radius * 4) -
                                  _box(gray, radius * 4) ** 2, 0))
    conf = np.clip(contrast / (float(np.percentile(contrast, 90)) + 1e-6), 0, 1) ** 1.5
    ratio = hf / (contrast + 1e-3)
    hi = float(np.percentile(ratio[conf > 0.25], 85)) if (conf > 0.25).any() else 1.0
    return np.clip(ratio / (hi + 1e-6), 0, 1).astype(np.float32), conf.astype(np.float32)


def find_horizon(gray: np.ndarray) -> float:
    """Row (0..1) where the scene changes character -- usually sky meeting ground."""
    h = gray.shape[0]
    rows = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    k = max(3, h // 60)
    rows = np.convolve(rows, np.ones(k) / k, mode="same")
    lo, hi = int(h * 0.12), int(h * 0.88)
    return float(np.clip((lo + int(np.argmax(rows[lo:hi]))) / max(h - 1, 1), 0.12, 0.88))


def estimate_depth(img, masks=None, focus_weight=0.55, layout_weight=0.45,
                   horizon=None, work=480, subject_depth=0.08) -> np.ndarray:
    """Heuristic depth, 0 = nearest, 1 = farthest.

    Three cues, cheapest first:
      layout   -- height in frame tracks distance in a scene with ground and sky
      focus    -- what the lens resolved is what it was focused on, where the
                  pixel has enough contrast for that to mean anything
      subject  -- if the OS handed us a matte, that region *is* the foreground

    This is an estimate, not a measurement. It is good enough to drive parallax
    and it is deliberately overridable: pass your own array as `depth=`.
    """
    img = img.convert("RGB")
    full = np.asarray(img, np.float32) / 255.0
    H, W = full.shape[:2]
    w = min(work, W)
    h = max(2, int(round(H * w / W)))
    small = _resize(full, w, h)
    g = _luma(small)

    sharp, conf = focus_cue(g)
    focus_depth = 1.0 - sharp

    if horizon is None:
        horizon = find_horizon(g)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None].repeat(w, axis=1)
    above = 1.0 - (yy / max(horizon, 1e-6)) * 0.18          # sky: far, far-est up
    below = 1.0 - (yy - horizon) / max(1.0 - horizon, 1e-6)  # ground: nearer down
    layout = np.clip(np.where(yy < horizon, above, below), 0, 1).astype(np.float32)

    # Believe focus only where it is informative; elsewhere lean on layout.
    wf = focus_weight * conf
    d = (wf * focus_depth + layout_weight * layout) / (wf + layout_weight + 1e-6)
    d = guided_filter(d, g, radius=max(4, w // 28), eps=2e-3)
    d = np.clip(d, 0, 1)
    lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)

    d = _resize(d, W, H)
    if masks:
        # Make room in front, then seat each subject by how low it sits in frame.
        d = subject_depth + d * (1.0 - subject_depth)
        order = []
        for m in masks:
            mm = _resize(m, W, H) if m.shape != (H, W) else m
            ys = np.where(mm.max(axis=1) > 0.5)[0]
            order.append((float(ys.max() / H) if len(ys) else 0.5, mm))
        order.sort(key=lambda t: -t[0])               # lowest in frame = nearest
        n = len(order)
        for i, (_, mm) in enumerate(order):
            dv = subject_depth * (0.35 + 0.65 * (i / max(n - 1, 1))) if n > 1 else subject_depth * 0.5
            a = np.clip(mm, 0, 1)
            d = d * (1 - a) + dv * a
    return np.clip(d, 0, 1).astype(np.float32)


# ---- layers -----------------------------------------------------------------
def _down2(a: np.ndarray) -> np.ndarray:
    """Halve by 2x2 averaging, padding odd dimensions rather than dropping them.

    Truncating the odd row is how the pyramid lost the only known pixels in a
    coarse cell and normalised the backstop to black.
    """
    h, w = a.shape[:2]
    pad = [(0, h & 1), (0, w & 1)] + ([(0, 0)] if a.ndim == 3 else [])
    if (h & 1) or (w & 1):
        a = np.pad(a, pad, mode="edge")
        h, w = a.shape[:2]
    h2, w2 = h // 2, w // 2
    if a.ndim == 3:
        return a.reshape(h2, 2, w2, 2, a.shape[2]).mean((1, 3))
    return a.reshape(h2, 2, w2, 2).mean((1, 3))


def _up2(a: np.ndarray, shape) -> np.ndarray:
    h, w = shape
    if _cv2 is not None:
        return _cv2.resize(np.ascontiguousarray(a, np.float32), (w, h),
                           interpolation=_cv2.INTER_LINEAR)
    # Nearest-neighbour here broke pull-push inpainting: the pyramid relies on
    # a smooth upsample, and doubling pixels reconstructed a gradient with 14x
    # the error.
    from ._imageops import bilinear
    return bilinear(a, w, h)


def fill_holes(rgb: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Pull-push pyramid inpainting: extend known colour into unknown area.

    Parallax slides a near layer aside and exposes whatever was behind it. If
    the layers behind stop at the silhouette, the move reveals holes. Dilating
    outward one ring at a time costs an iteration per pixel of travel; a
    pyramid fills the whole frame in two passes over a geometric series, which
    is why ingest went from 42s to a couple of seconds.
    """
    c = (rgb * known[..., None]).astype(np.float32)
    w = known.astype(np.float32).copy()
    if w.max() <= 0:
        return np.zeros_like(rgb)
    pyr = [(c, w)]
    while max(pyr[-1][1].shape[:2]) > 1:              # all the way to 1x1
        pc, pw = pyr[-1]
        pyr.append((_down2(pc), _down2(pw)))
    out_c, out_w = pyr[-1]
    # The 1x1 top always has weight, but guard anyway: a dead top would
    # propagate black down the whole pyramid, which is the bug this replaced.
    mean = (c.reshape(-1, 3).sum(0) / max(float(w.sum()), 1e-6)).astype(np.float32)
    out_c = np.where(out_w[..., None] > 1e-6,
                     out_c / np.maximum(out_w, 1e-6)[..., None], mean)
    for pc, pw in reversed(pyr[:-1]):
        a = np.clip(pw, 0, 1)
        here = pc / np.maximum(pw, 1e-6)[..., None]
        up = _up2(out_c, pw.shape[:2])
        out_c = here * a[..., None] + up * (1 - a)[..., None]
    return np.clip(out_c, 0, 255)


def band_edges(depth: np.ndarray, n: int, weights=None) -> list[float]:
    """Quantile band edges, so every layer carries comparable area.

    Equal-width bands on a skewed depth histogram gave layers holding 1% and
    38% of the frame -- the thin ones contribute nothing but cost a composite.
    """
    d = depth.ravel()
    if weights is not None:
        d = d[weights.ravel() > 0.5]
    if d.size == 0:
        return list(np.linspace(0, 1, n + 1))
    qs = np.percentile(d, np.linspace(0, 100, n + 1))
    qs[0], qs[-1] = 0.0, 1.0
    # A depth map with a large flat region (a wall, an overcast sky) puts an
    # atom in the histogram that several quantiles land on at once. Nudging
    # them apart would mint empty bands that cost a composite and draw nothing,
    # so collapse them instead and return fewer, real bands.
    out = [float(qs[0])]
    for x in qs[1:]:
        if float(x) - out[-1] > 1e-3:
            out.append(float(x))
    if len(out) < 2:
        return [0.0, 1.0]
    out[-1] = 1.0
    return out


def make_layers(img, depth: np.ndarray, masks=None, n=4, feather=1.6,
                backstop=True) -> list[dict]:
    """Cut the image into layers, far to near, each with a filled backing.

    Subject mattes become layers of their own rather than being sliced by band
    edges: a person split across two depth bands shears apart the moment the
    camera moves.
    """
    img = img.convert("RGB")
    a = np.asarray(img, np.float32)
    H, W = a.shape[:2]
    masks = [np.clip(_resize(m, W, H) if m.shape != (H, W) else m, 0, 1)
             for m in (masks or [])]
    subject = np.zeros((H, W), np.float32)
    for m in masks:
        subject = np.maximum(subject, m)
    bg = 1.0 - subject

    specs = []                                        # (depth, alpha)
    edges = band_edges(depth, n, weights=(bg > 0.5).astype(np.float32))
    nb = len(edges) - 1                               # may be fewer than asked
    for i in range(nb - 1, -1, -1):                   # far first
        lo, hi = edges[i], edges[i + 1]
        sel = (depth >= lo) & ((depth < hi) if i < nb - 1 else (depth <= hi + 1e-6))
        alpha = sel.astype(np.float32) * bg
        if alpha.max() <= 0:
            continue
        specs.append((float((lo + hi) / 2), alpha))
    for m in masks:
        ys = np.where(m.max(axis=1) > 0.5)[0]
        dv = float((depth * m).sum() / max(m.sum(), 1e-6))
        specs.append((dv, m))
    specs.sort(key=lambda s: -s[0])                   # far -> near

    layers = []
    if backstop and specs:
        # A full-frame backdrop behind everything. Whatever the move exposes, it
        # exposes real picture content rather than a hole -- and the original
        # image is a better guess at what sits behind a near layer than colour
        # smeared outward from a thin band.
        layers.append({"depth": min(1.0, specs[0][0] + 0.05),
                       "rgba": np.dstack([a, np.full((H, W), 255.0)]).astype(np.uint8),
                       "coverage": 1.0, "role": "backstop"})
    for dv, alpha in specs:
        if feather > 0:
            r = int(feather * 2) * 2 + 1
            if _cv2 is not None:
                alpha = _cv2.GaussianBlur(alpha, (r, r), feather)
            else:
                from ._imageops import gaussian
                alpha = gaussian(alpha, feather, ksize=r)
        known = (alpha > 0.02).astype(np.float32)
        rgb = fill_holes(a, known)
        layers.append({"depth": dv,
                       "rgba": np.dstack([rgb, np.clip(alpha, 0, 1) * 255.0]).astype(np.uint8),
                       "coverage": float((known > 0).mean()), "role": "band"})
    return layers


# ---- motion -----------------------------------------------------------------
def _warp(rgba: np.ndarray, dx: float, dy: float, zoom: float) -> Image.Image:
    """Sub-pixel translate + zoom about the centre."""
    im = Image.fromarray(rgba, "RGBA")
    w, h = im.size
    s = 1.0 / max(zoom, 1e-6)
    cx, cy = w / 2.0, h / 2.0
    return im.transform((w, h), Image.AFFINE,
                        (s, 0, cx - s * cx - dx, 0, s, cy - s * cy - dy),
                        resample=Image.BILINEAR)


def water_warp(im: Image.Image, t: float, band, amp=2.6, wavelength=42.0,
               speed=0.85, seed=0.0) -> Image.Image:
    """Horizontal shimmer inside a band of rows -- enough to sell moving water."""
    a = np.asarray(im, np.float32)
    h, w = a.shape[:2]
    y0, y1 = int(max(0, band[0] * h)), int(min(h, band[1] * h))
    if y1 - y0 < 2:
        return im
    ys = np.arange(y0, y1, dtype=np.float32)
    grade = ((ys - y0) / max(y1 - y0 - 1, 1)) ** 1.5   # nearer water ripples more
    phase = ys / wavelength + t * speed
    off = (np.sin(phase * 2 * np.pi) * 0.6 +
           np.sin(phase * 3.7 * np.pi + seed) * 0.4)
    dx = off * amp * (0.25 + grade)
    xs = np.clip(np.arange(w, dtype=np.float32)[None, :] + dx[:, None], 0, w - 1)
    x0 = xs.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    fr = (xs - x0)[..., None]
    rows = a[y0:y1]
    idx = np.arange(y1 - y0)[:, None]
    a[y0:y1] = rows[idx, x0] * (1 - fr) + rows[idx, x1] * fr
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), im.mode)


MOVES = ("orbit", "push", "pan", "drift", "still")


def camera(move: str, u: float):
    """Normalised camera offset (-1..1) and zoom factor for progress u in 0..1."""
    tau = 2 * math.pi
    if move == "orbit":
        return math.sin(u * tau), math.cos(u * tau) * 0.35, 0.5 - 0.5 * math.cos(u * tau)
    if move == "push":
        return 0.0, 0.0, u
    if move == "pan":
        return u * 2 - 1, 0.0, 0.5 - 0.5 * math.cos(u * tau)
    if move == "drift":
        return (math.sin(u * tau) * 0.7, math.sin(u * 2 * tau + 1.0) * 0.25,
                0.5 - 0.5 * math.cos(u * tau))
    return 0.0, 0.0, 0.0


class ImageMotion:
    """A still prepared for motion: matte, depth, layers, and a Scene factory."""

    def __init__(self, img, depth=None, masks=None, n_layers=4, feather=1.6,
                 max_width=1100, matte=True):
        img = img if isinstance(img, Image.Image) else Image.open(img)
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, max(1, round(img.height * max_width / img.width))),
                             Image.LANCZOS)
        self.image = img
        W, H = img.size

        if masks is None and matte:
            m = subject_matte(img)
            self.faces, self.matte_source = m["faces"], m["source"]
            masks = m["masks"]
        else:
            self.faces, self.matte_source = [], ("given" if masks else None)
        self.masks = [np.clip(_resize(np.asarray(m, np.float32), W, H), 0, 1)
                      for m in (masks or [])]
        self.masks = [m for m in self.masks if m.mean() > 0.004]

        if depth is None:
            self.depth = estimate_depth(img, masks=self.masks)
        else:
            self.depth = np.clip(_resize(np.asarray(depth, np.float32), W, H), 0, 1)
        self.layers = make_layers(img, self.depth, masks=self.masks,
                                  n=n_layers, feather=feather)
        self._scaled: dict = {}

    # -- inspection ----------------------------------------------------------
    def depth_preview(self) -> Image.Image:
        d = self.depth
        rgb = np.stack([np.clip(1.6 - d * 1.6, 0, 1),
                        np.clip(1.2 - np.abs(d - 0.5) * 2.2, 0, 1),
                        np.clip(d * 1.6 - 0.1, 0, 1)], axis=2)
        return Image.fromarray((rgb * 255).astype(np.uint8), "RGB")

    def layer_sheet(self, cols=3) -> Image.Image:
        from PIL import ImageDraw
        from .canvas import load_font
        n = len(self.layers)
        tw, th = max(1, self.image.width // 3), max(1, self.image.height // 3)
        rows = max(1, math.ceil(n / cols))
        pad, lab = 6, 15
        out = Image.new("RGB", (cols * tw + pad * (cols + 1),
                                rows * (th + lab) + pad * (rows + 1)), "#15181f")
        d = ImageDraw.Draw(out)
        f = load_font("mono", 10)
        for k, L in enumerate(self.layers):
            r, c = divmod(k, cols)
            x, y = pad + c * (tw + pad), pad + r * (th + lab + pad)
            tile = Image.new("RGB", (tw, th), "#202532")
            im = Image.fromarray(L["rgba"], "RGBA").resize((tw, th), Image.LANCZOS)
            tile.paste(im, (0, 0), im)
            out.paste(tile, (x, y))
            d.text((x + 1, y + th + 2), f"{k}  depth {L['depth']:.2f}  {L['coverage']:.0%}",
                   font=f, fill="#9aa4b2")
        return out

    def stats(self) -> dict:
        return {"size": self.image.size, "layers": len(self.layers),
                "matte": self.matte_source, "subjects": len(self.masks),
                "faces": len(self.faces),
                "depth_mean": round(float(self.depth.mean()), 3),
                "layer_depths": [round(L["depth"], 3) for L in self.layers],
                "coverage": [round(L["coverage"], 3) for L in self.layers]}

    # -- the move ------------------------------------------------------------
    def _at_size(self, W: int, H: int):
        """Layers resampled to the output size, cached.

        Compositing six full-resolution layers and then discarding most of the
        result in a downsample was the bulk of the per-frame cost.
        """
        if (W, H) == self.image.size:
            return self.layers
        key = (W, H)
        got = self._scaled.get(key)
        if got is None:
            got = [{**L, "rgba": np.asarray(
                Image.fromarray(L["rgba"], "RGBA").resize((W, H), Image.LANCZOS))}
                for L in self.layers]
            self._scaled[key] = got
        return got

    def render_at(self, t, duration=5.0, move="orbit", amount=0.03, zoom=0.05,
                  water=None, water_amp=2.6, light=0.0, safe=1.04,
                  size=None) -> Image.Image:
        """Composite one frame of the move at time t (seconds)."""
        W, H = size or self.image.size
        u = (t / duration) if duration > 0 else 0.0
        px, py, pz = camera(move, max(0.0, min(1.0, u)))
        base = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        for L in self._at_size(W, H):
            k = (1.0 - L["depth"]) ** 1.3             # near layers travel furthest
            dx, dy = px * amount * W * k, py * amount * W * k
            lz = safe * (1.0 + zoom * pz * (0.35 + 0.65 * k))
            base.alpha_composite(_warp(L["rgba"], dx, dy, lz))
        out = base.convert("RGB")
        if water:
            out = water_warp(out, t, water, amp=water_amp)
        if light:
            f = 1.0 + light * math.sin(u * 2 * math.pi * 1.5)
            out = Image.fromarray(
                np.clip(np.asarray(out, np.float32) * f, 0, 255).astype(np.uint8), "RGB")
        return out

    def scene(self, duration=5.0, fps=24, move="orbit", amount=0.03, zoom=0.05,
              water=None, water_amp=2.6, light=0.0, scale=1.0,
              name="image-motion", post_params=None) -> Scene:
        """Wrap the move as a skarla Scene, so every existing tool applies to it."""
        W = max(2, int(self.image.width * scale))
        H = max(2, int(self.image.height * scale))
        sc = Scene(W, H, fps=fps, duration=duration, bg="#000000", name=name, ss=1)

        @sc.draw
        def draw(c, t, f):
            im = self.render_at(t, duration=duration, move=move, amount=amount,
                                zoom=zoom, water=water, water_amp=water_amp,
                                light=light, size=(W, H))
            if post_params:
                from . import post as _post
                arr = np.asarray(im, np.float32) / 255.0
                im = _post.finish(arr, None, seed=f, **post_params)
                if not isinstance(im, Image.Image):
                    im = Image.fromarray(np.clip(np.asarray(im) * 255, 0, 255).astype(np.uint8))
            if im.size != (W, H):
                im = im.resize((W, H), Image.LANCZOS)
            c.image(im, 0, 0, W, H)
        return sc


def ingest(path_or_image, **kw) -> ImageMotion:
    """Prepare a still for motion. Pass `depth=` or `masks=` to override guesses."""
    return ImageMotion(path_or_image, **kw)
