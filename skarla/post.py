# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-processing: the cheap half of looking rendered.

Measured against studio CGI, a flat render loses most of its ground on colour
depth and micro-detail rather than on geometry. Tone mapping, depth of field,
bloom, grain and grade recover a surprising amount of that for milliseconds a
frame, and they work on output from any backend -- canvas, soft3d or Blender.
"""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageFilter

from . import color as _c


# ---- transfer functions -----------------------------------------------------
def srgb_encode(lin: np.ndarray) -> np.ndarray:
    a = np.clip(lin, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)


def srgb_decode(enc: np.ndarray) -> np.ndarray:
    a = np.clip(enc, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, np.power((a + 0.055) / 1.055, 2.4))


def exposure(lin: np.ndarray, stops: float = 0.0) -> np.ndarray:
    return lin * (2.0 ** stops)


def tonemap(lin: np.ndarray, mode: str = "aces") -> np.ndarray:
    """Map unbounded linear light into 0..1 while keeping highlight colour.

    Clipping each channel at 1.0 is what makes a bright red read as pale pink;
    a real curve rolls off instead, which is most of the 'rendered' look.
    """
    x = np.maximum(lin, 0.0)
    if mode == "aces":                       # Narkowicz ACES approximation
        a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
        return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)
    if mode == "reinhard":
        return x / (1.0 + x)
    if mode == "filmic":
        x = np.maximum(x - 0.004, 0.0)
        return (x * (6.2 * x + 0.5)) / (x * (6.2 * x + 1.7) + 0.06)
    if mode == "clip":
        return np.clip(x, 0, 1)
    raise ValueError(mode)


# ---- depth-driven effects ---------------------------------------------------
def depth_of_field(lin: np.ndarray, depth: np.ndarray, focus: float,
                   f_stop: float = 2.8, max_blur: float = 14.0, levels: int = 6):
    """Approximate DOF by blending a pyramid of blurs by circle-of-confusion.

    Not a true scatter, but it reads correctly and costs milliseconds. The
    reference benchmark leans on DOF heavily; this is the single biggest
    perceptual win available from a depth buffer.
    """
    d = np.where(np.isfinite(depth), depth, np.float32(focus * 1e3))
    coc = np.abs(d - focus) / np.maximum(d, 1e-6) * (max_blur / max(0.5, f_stop))
    coc = np.clip(coc, 0, max_blur)

    base = Image.fromarray((np.clip(lin, 0, 8) / 8 * 255).astype(np.uint8))
    blurs = [lin]
    for k in range(1, levels):
        r = max_blur * (k / (levels - 1)) ** 1.6
        b = base.filter(ImageFilter.GaussianBlur(max(0.4, r)))
        blurs.append(np.asarray(b, np.float32) / 255.0 * 8)

    out = np.zeros_like(lin)
    edges = np.linspace(0, max_blur, levels)
    for k in range(levels):
        lo = edges[k - 1] if k > 0 else -1e9
        hi = edges[k]
        if k == levels - 1:
            w = np.clip((coc - lo) / max(1e-6, hi - lo), 0, 1)
        else:
            w = np.clip((coc - lo) / max(1e-6, hi - lo), 0, 1) * \
                np.clip((edges[k + 1] - coc) / max(1e-6, edges[k + 1] - hi), 0, 1)
        out += blurs[k] * w[..., None]
    tot = out.sum(axis=2, keepdims=True)
    fallback = lin
    return np.where(tot > 1e-6, out, fallback)


def fog(lin: np.ndarray, depth: np.ndarray, color="#8899aa", start=5.0, end=60.0,
        density=1.0):
    d = np.where(np.isfinite(depth), depth, end)
    f = np.clip((d - start) / max(1e-6, end - start), 0, 1)[..., None] * density
    c = np.asarray(_c.parse(color)[:3], np.float32) / 255.0
    return lin * (1 - f) + c[None, None, :] * f


# ---- light effects ----------------------------------------------------------
def bloom(lin: np.ndarray, threshold=1.0, radius=18.0, strength=0.55, levels=3):
    """Multi-scale glow from pixels above threshold. Energy-preserving-ish."""
    bright = np.maximum(lin - threshold, 0.0)
    if bright.max() <= 1e-6:
        return lin
    acc = np.zeros_like(lin)
    src = Image.fromarray((np.clip(bright, 0, 8) / 8 * 255).astype(np.uint8))
    for k in range(levels):
        r = radius * (2 ** k)
        b = np.asarray(src.filter(ImageFilter.GaussianBlur(r)), np.float32) / 255.0 * 8
        acc += b / (k + 1)
    return lin + acc * strength


def chromatic_aberration(img: np.ndarray, amount=1.6):
    """Scale R and B channels apart around the centre -- lens dispersion."""
    h, w = img.shape[:2]
    out = img.copy()
    for ci, s in ((0, 1.0 + amount / 1000), (2, 1.0 - amount / 1000)):
        im = Image.fromarray((np.clip(img[..., ci], 0, 1) * 255).astype(np.uint8))
        nw, nh = max(1, int(w * s)), max(1, int(h * s))
        im = im.resize((nw, nh), Image.BILINEAR)
        a = np.asarray(im, np.float32) / 255.0
        ox, oy = (nw - w) // 2, (nh - h) // 2
        if s >= 1.0:
            out[..., ci] = a[oy:oy + h, ox:ox + w]
        else:
            pad = np.zeros((h, w), np.float32)
            px, py = (w - nw) // 2, (h - nh) // 2
            pad[py:py + nh, px:px + nw] = a
            out[..., ci] = pad
    return out


def vignette(img: np.ndarray, amount=0.35, falloff=2.2):
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2) / np.sqrt(2)
    return img * (1 - amount * np.power(np.clip(r, 0, 1), falloff))[..., None]


def grain(img: np.ndarray, amount=0.018, seed=0, mono=True):
    """Film grain. Scaled by luminance so shadows stay cleaner than midtones."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    n = rng.standard_normal((h, w, 1 if mono else 3)).astype(np.float32)
    lum = img.mean(axis=2, keepdims=True)
    return img + n * amount * (0.35 + 0.65 * np.sqrt(np.clip(lum, 0, 1)))


def grade(img: np.ndarray, lift=(0, 0, 0), gamma=(1, 1, 1), gain=(1, 1, 1),
          saturation=1.0, contrast=1.0, temperature=0.0):
    """Lift/gamma/gain plus saturation, contrast and a warm-cool shift."""
    a = np.clip(img, 0, 1)
    L = np.asarray(lift, np.float32)[None, None, :]
    G = np.asarray(gamma, np.float32)[None, None, :]
    M = np.asarray(gain, np.float32)[None, None, :]
    a = np.power(np.clip(a * M + L, 1e-6, 4.0), 1.0 / np.maximum(G, 1e-3))
    if temperature:
        # +1 is warm, -1 is cool. The coefficient has to be large enough to
        # actually pull a mismatched scene back; +/-0.12 had no authority and
        # the autotuner would drive this to its clamp without converging.
        warm = np.array([1 + temperature * 0.35, 1.0 - abs(temperature) * 0.04,
                         1 - temperature * 0.35], np.float32)
        a = a * warm[None, None, :]
    if saturation != 1.0:
        lum = (a * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(2, keepdims=True)
        a = lum + (a - lum) * saturation
    if contrast != 1.0:
        a = (a - 0.5) * contrast + 0.5
    return np.clip(a, 0, 1)


def sharpen(img: np.ndarray, amount=0.4, radius=1.2):
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    blurred = np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255.0
    return np.clip(img + (img - blurred) * amount, 0, 1)


# ---- the standard chain -----------------------------------------------------
def finish(lin: np.ndarray, depth: np.ndarray | None = None, *,
           exposure_stops=0.0, focus=None, f_stop=2.8, max_blur=12.0,
           bloom_threshold=1.0, bloom_strength=0.45, tone="aces",
           vignette_amount=0.3, grain_amount=0.014, ca=1.0,
           saturation=1.05, contrast=1.02, temperature=0.0, sharpen_amount=0.25,
           seed=0) -> Image.Image:
    """Linear HDR buffer in, display-ready PIL image out.

    Order matters: everything that models the *lens and sensor* happens in
    linear light, and only then do we encode to sRGB and grade.
    """
    a = np.asarray(lin, np.float32)
    a = exposure(a, exposure_stops)
    if depth is not None and focus is not None:
        a = depth_of_field(a, depth, focus, f_stop, max_blur)
    if bloom_strength > 0:
        a = bloom(a, bloom_threshold, radius=max(2.0, a.shape[1] * 0.012),
                  strength=bloom_strength)
    a = tonemap(a, tone)
    a = srgb_encode(a)
    if ca:
        a = chromatic_aberration(a, ca)
    if sharpen_amount:
        a = sharpen(a, sharpen_amount)
    a = grade(a, saturation=saturation, contrast=contrast, temperature=temperature)
    if vignette_amount:
        a = vignette(a, vignette_amount)
    if grain_amount:
        a = grain(a, grain_amount, seed=seed)
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
