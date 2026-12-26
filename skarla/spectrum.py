# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spectral matching: make the render look like it went through a lens.

The measurement that motivates this module is short. A rendered anchor
scores `hf_ratio` 0.165 against real footage's 0.125, so retrieval is
being asked to fix an image that has **too much** high-frequency energy,
not too little. Sharpening it further -- which is what variance-
preserving blending does -- fights the wrong defect. The render is
*aliased*, not blurred.

A real camera cannot produce that spectrum. Between the scene and the
sensor sits a stack of low-pass filters: the lens's own diffraction and
aberration, the optical low-pass filter in front of the sensor, the
finite area of each photosite, and the demosaic. Their combined
frequency response is the modulation transfer function, and it rolls
off smoothly to near zero at Nyquist. A renderer that point-samples one
ray per pixel has none of that: energy above Nyquist folds back down as
aliasing instead of being attenuated on the way in.

So the fix is to measure the roll-off that the reference footage
actually has, and apply it to the render *before* retrieval:

1. Take the azimuthally averaged power spectrum of both, normalised by
   total power so the comparison is about shape and not exposure.
2. The amplitude gain that carries one shape to the other is the square
   root of their ratio, since power goes as amplitude squared.
3. Anchor that gain to 1 across the low band -- the structure the
   render already gets right must survive untouched -- and clip it to
   at most 1 everywhere, so the filter can only ever remove energy.
   A filter that *boosts* a deficient band amplifies whatever noise
   lives there, which is how you get a worse image with better numbers.
4. Make it monotone non-increasing, because a camera's MTF is, and
   because per-bin ratios are noisy enough to comb-filter if trusted
   literally.

The result is zero-phase and radially symmetric, so it blurs without
moving an edge.

The same machinery answers a second problem. `detail_x` -- the ratio of
local standard deviations before and after a synthesis step -- turned
out to be the wrong control variable: it rises while the natural-scene
distance gets worse, so the thing being steered is not the thing being
judged. `octave()` measures the fraction of power in the top octave,
which is a property of the distribution rather than of one step, and
`match_octave()` drives an image to a target value of it. Target the
bank's own figure and the output cannot drift away from the statistic
the metric cares about.

Both the radius convention and the `cut` boundary match `nss.hf_ratio`,
so the two modules agree about where "the top octave" begins.

    from skarla import spectrum, nss

    f = spectrum.fit([render], real_frames)      # measure the roll-off
    print(f.report())
    anchor = f.apply(render)                     # then retrieve against it
    nss.hf_ratio(anchor)                         # 0.165 -> ~0.125
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BINS = 64        # radial bins; ~2% of the radius each, enough to see a knee
RMAX = math.sqrt(2.0)   # the corner of the spectrum, so nothing is guessed
BAND = (0.25, 0.60)     # the mid band: hf_ratio's own denominator
CUT = 0.25       # top octave starts at r > 1 - CUT, as in nss.hf_ratio


def _luma(img):
    a = np.asarray(img, np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    if a.ndim == 3:
        a = a[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return a.astype(np.float32)


def _radius(h, w):
    """Normalised frequency radius, 1.0 at the mid-side of the spectrum.

    Elliptical rather than circular so a non-square frame is measured
    per axis -- the same convention `nss.hf_ratio` uses, which is what
    lets the two modules talk about the same octave.
    """
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((yy - h / 2.0) / (h / 2.0)) ** 2
                + ((xx - w / 2.0) / (w / 2.0)) ** 2)
    return r.astype(np.float32)


def radial_power(img, bins=BINS):
    """Azimuthally averaged power spectrum.

    Returns `(centres, power)`, both length `bins`, with `centres` in
    normalised frequency. The mean is removed first, so bin 0 is the
    lowest real frequency and not the exposure.
    """
    a = _luma(img)
    a = a - a.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    r = _radius(*a.shape)
    idx = np.clip((r / RMAX * bins).astype(np.int64), 0, bins)
    flat = idx.ravel()
    n = np.bincount(flat, minlength=bins + 1)[:bins]
    s = np.bincount(flat, weights=F.ravel().astype(np.float64),
                    minlength=bins + 1)[:bins]
    return bin_centres(bins), (s / np.maximum(n, 1)).astype(np.float64)


def bin_centres(bins=BINS):
    """The frequency each bin stands for, out to the spectrum's corner."""
    return ((np.arange(bins) + 0.5) / bins * RMAX).astype(np.float32)


def profile(images, bins=BINS):
    """The average spectral *shape* of a set of images.

    Each curve is normalised by its own **mid-band** energy before
    averaging -- the band `nss.hf_ratio` divides by -- so neither
    brightness nor global contrast can leak into the spectral shape.
    Only the roll-off slope survives, which is the part a lens decides.
    """
    if isinstance(images, np.ndarray) and images.ndim <= 3:
        images = [images]
    images = list(images)
    if not images:
        raise ValueError("profile() needs at least one image")
    acc = np.zeros(bins, np.float64)
    centres = bin_centres(bins)
    mid = (centres > BAND[0]) & (centres <= BAND[1])
    for im in images:
        _, p = radial_power(im, bins)
        acc += p / max(float(p[mid].sum()), 1e-300)
    return centres, acc / len(images)


def _smooth(g, w):
    if w <= 1:
        return g
    w = int(w) | 1                       # odd, so the window is centred
    pad = w // 2
    return np.convolve(np.pad(g, pad, mode="edge"), np.ones(w) / w, "valid")


def gain_for(src, dst, band=BAND, smooth=5, monotone=True,
             lowpass_only=True, floor=0.0, centres=None):
    """The amplitude gain carrying spectral shape `src` to shape `dst`.

    Power goes as amplitude squared, so the gain is the square root of
    the ratio. It is then anchored to 1 across the mid band and below:
    that is the structure the render already gets right, and a filter
    that rescales it is a contrast change wearing a lens's clothes.

    `lowpass_only` clips the gain to at most 1, which is the whole
    difference between modelling a lens and inventing detail -- a filter
    that boosts a deficient band amplifies whatever noise lives there,
    and that is how an image gets worse while its numbers improve.

    `monotone` and `lowpass_only=False` contradict each other: a gain
    pinned to 1 across the mid band and forced non-increasing after it
    can never rise above 1. To let a band be boosted, turn both off.
    """
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    if src.shape != dst.shape:
        raise ValueError(f"profiles disagree: {src.shape} vs {dst.shape}")
    c = bin_centres(len(src)) if centres is None else np.asarray(centres)
    g = np.sqrt(np.maximum(dst, 1e-300) / np.maximum(src, 1e-300))
    mid = (c > band[0]) & (c <= band[1])
    if mid.any():
        g = g / max(float(np.median(g[mid])), 1e-12)
    g = _smooth(g, smooth)
    g[c <= band[1]] = 1.0
    if monotone:
        g = np.minimum.accumulate(g)
    hi = 1.0 if lowpass_only else np.inf
    return np.clip(g, floor, hi).astype(np.float64)


@dataclass
class Filter:
    """A zero-phase radial filter, stored as gain against frequency."""
    centres: np.ndarray
    gain: np.ndarray

    def at(self, alpha):
        """The same filter dialled to `alpha`: H(r)**alpha.

        0 leaves the image untouched, 1 matches the reference spectrum,
        and in between is a continuous, distributional strength knob --
        which is what Problem 8 wanted and `detail_x` was not.
        """
        a = float(alpha)
        if a < 0.0:
            raise ValueError("alpha must be >= 0")
        return Filter(self.centres, np.power(self.gain, a))

    def response(self, h, w):
        """The gain as a 2D spectrum for an `h` by `w` frame."""
        r = _radius(h, w)
        G = np.interp(r.ravel(), self.centres, self.gain,
                      left=float(self.gain[0]),
                      right=float(self.gain[-1])).reshape(h, w)
        G[h // 2, w // 2] = 1.0        # DC untouched: the mean is preserved
        return G.astype(np.float32)

    def apply(self, img, pad=None, alpha=1.0):
        """Filter one image. Returns float32 in the input's own range.

        Reflect-padded before the transform, because an FFT treats the
        frame as periodic and would otherwise wrap the left edge into
        the right one.
        """
        if alpha != 1.0:
            return self.at(alpha).apply(img, pad)
        a = np.asarray(img, np.float32)
        scale = 255.0 if a.max() > 1.5 else 1.0
        a = a / scale
        mono = a.ndim == 2
        if mono:
            a = a[..., None]
        h, w = a.shape[:2]
        if pad is None:
            pad = max(8, min(h, w) // 8)
        pad = int(pad)
        b = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        G = self.response(*b.shape[:2])
        out = np.empty_like(b)
        for c in range(b.shape[2]):
            F = np.fft.fftshift(np.fft.fft2(b[..., c]))
            out[..., c] = np.real(np.fft.ifft2(np.fft.ifftshift(F * G)))
        out = out[pad:pad + h, pad:pad + w]
        if mono:
            out = out[..., 0]
        return np.clip(out * scale, 0.0, scale).astype(np.float32)

    def cutoff(self, at=0.5):
        """The frequency where the gain first falls to `at`.

        Returns 1.0 if it never does -- a filter that is barely doing
        anything has no cutoff to report.
        """
        below = np.where(self.gain <= at)[0]
        return float(self.centres[below[0]]) if len(below) else 1.0

    def report(self):
        g = self.gain
        q = [float(np.interp(f, self.centres, g))
             for f in (0.25, 0.5, 0.75, 1.0)]
        return (f"gain at r=0.25/0.50/0.75/1.00: "
                f"{q[0]:.3f} {q[1]:.3f} {q[2]:.3f} {q[3]:.3f}  "
                f"(half-gain at r={self.cutoff():.3f})")


def fit(src_images, dst_images, bins=BINS, **kw) -> Filter:
    """Measure the roll-off that carries `src_images` to `dst_images`."""
    c, src = profile(src_images, bins)
    _, dst = profile(dst_images, bins)
    return Filter(c, gain_for(src, dst, **kw))


def match(img, reference, bins=BINS, **kw):
    """Fit a filter from one image to a reference set and apply it."""
    return fit([img], reference, bins, **kw).apply(img)


def octave(img, cut=CUT):
    """Fraction of a frame's power that sits in its top octave.

    A distributional property, unlike `detail_x`: it says where an
    image's energy lives rather than how much one step added, so it can
    be driven to a target measured off the bank.
    """
    a = _luma(img)
    F = np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))) ** 2
    r = _radius(*a.shape)
    keep = r <= 1.0
    tot = float(F[keep].sum())
    top = float(F[keep & (r > (1.0 - cut))].sum())
    return top / max(tot, 1e-300)


def octave_of(images, cut=CUT):
    """The mean top-octave fraction of a set -- the target to match."""
    if isinstance(images, np.ndarray) and images.ndim <= 3:
        images = [images]
    vals = [octave(im, cut) for im in images]
    if not vals:
        raise ValueError("octave_of() needs at least one image")
    return float(np.mean(vals))


def match_octave(img, target, cut=CUT, bins=BINS, soft=0.08,
                 clamp=(0.05, 8.0), iters=3):
    """Scale an image's top octave until `octave()` hits `target`.

    Solves for the single band gain `s` that does it -- if the band
    carries power `t` out of a total `t + rest`, then

        s^2 t / (s^2 t + rest) = target

    which rearranges to `s^2 = target * rest / ((1 - target) * t)`. That
    closed form assumes a brick wall at the band edge, and a brick wall
    in the frequency domain rings in the spatial one, so the filter uses
    a smoothstep shoulder straddling the edge instead -- and then solves
    again on whatever the shoulder left behind. Three passes is plenty:
    each one removes most of the remaining gap.
    """
    if not (0.0 < target < 1.0):
        raise ValueError("target must be a fraction strictly between 0 and 1")
    y = np.asarray(img, np.float32).copy()
    edge = 1.0 - cut
    c = bin_centres(bins)
    half = max(soft, 1e-6) / 2.0
    t = np.clip((c - (edge - half)) / (2.0 * half), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)                       # smoothstep shoulder
    for _ in range(max(1, int(iters))):
        cur = octave(y, cut)
        if cur <= 0.0:
            break
        s2 = (target * (1.0 - cur)) / max((1.0 - target) * cur, 1e-300)
        s = float(np.clip(np.sqrt(s2), *clamp))
        if abs(s - 1.0) < 1e-3:
            break
        y = Filter(c, 1.0 + (s - 1.0) * t).apply(y)
    return y


def compare(images, reference, bins=BINS, cut=CUT):
    """A printable line per image: where its energy sits against the set."""
    centres, dst = profile(reference, bins)
    tgt = octave_of(reference, cut)
    out = [f"reference: octave {tgt:.4f}"]
    if isinstance(images, np.ndarray) and images.ndim <= 3:
        images = [images]
    for i, im in enumerate(images):
        _, src = profile([im], bins)
        f = Filter(centres, gain_for(src, dst))
        out.append(f"[{i}] octave {octave(im, cut):.4f}  "
                   f"excess {octave(im, cut) / max(tgt, 1e-12):6.2f}x  "
                   f"half-gain r={f.cutoff():.3f}")
    return "\n".join(out)
