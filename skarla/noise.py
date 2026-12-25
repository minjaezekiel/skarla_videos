# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vectorised value noise and fBm. The cure for flat fills.

Surface variation is what separates a vector drawing from a rendered image:
the reference benchmark carries 37k-168k unique colours per frame, a flat-fill
canvas carries ~9k. Noise-driven texture is the cheapest way to close that.
"""
from __future__ import annotations
import numpy as np

_M1, _M2, _M3 = np.uint32(374761393), np.uint32(668265263), np.uint32(2246822519)
_M4, _M5 = np.uint32(3266489917), np.uint32(668265263)


def _hash(ix, iy, iz, seed=0):
    """Integer hash -> float 0..1, fully vectorised, wraps in uint32."""
    with np.errstate(over="ignore"):
        h = (ix.astype(np.uint32) * _M1) ^ (iy.astype(np.uint32) * _M2) \
            ^ (iz.astype(np.uint32) * _M3) ^ np.uint32(seed * 2654435761 & 0xFFFFFFFF)
        h = (h ^ (h >> np.uint32(13))) * _M4
        h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(0xFFFFFF)


def _smooth(f):
    return f * f * f * (f * (f * 6 - 15) + 10)


def value3(x, y, z, seed=0):
    """3D value noise in 0..1. x/y/z are arrays of any matching shape."""
    x = np.asarray(x, np.float32); y = np.asarray(y, np.float32); z = np.asarray(z, np.float32)
    ix, iy, iz = np.floor(x), np.floor(y), np.floor(z)
    fx, fy, fz = _smooth(x - ix), _smooth(y - iy), _smooth(z - iz)
    ix = ix.astype(np.int64); iy = iy.astype(np.int64); iz = iz.astype(np.int64)

    def c(dx, dy, dz):
        return _hash(ix + dx, iy + dy, iz + dz, seed)

    c00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * fx
    c10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * fx
    c01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * fx
    c11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * fx
    c0 = c00 + (c10 - c00) * fy
    c1 = c01 + (c11 - c01) * fy
    return c0 + (c1 - c0) * fz


def value2(x, y, seed=0):
    return value3(x, y, np.zeros_like(np.asarray(x, np.float32)), seed)


def fbm(x, y, z=None, octaves=5, lacunarity=2.0, gain=0.5, seed=0):
    """Fractal Brownian motion -- layered noise. Returns roughly 0..1."""
    if z is None:
        z = np.zeros_like(np.asarray(x, np.float32))
    amp, freq, total, norm = 1.0, 1.0, 0.0, 0.0
    for o in range(octaves):
        total = total + amp * value3(np.asarray(x) * freq, np.asarray(y) * freq,
                                     np.asarray(z) * freq, seed + o * 101)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def turbulence(x, y, z=None, octaves=5, seed=0):
    """Absolute-value fBm -- creases and veins instead of smooth hills."""
    if z is None:
        z = np.zeros_like(np.asarray(x, np.float32))
    amp, freq, total, norm = 1.0, 1.0, 0.0, 0.0
    for o in range(octaves):
        total = total + amp * np.abs(value3(np.asarray(x) * freq, np.asarray(y) * freq,
                                            np.asarray(z) * freq, seed + o * 101) * 2 - 1)
        norm += amp; amp *= 0.5; freq *= 2.0
    return total / norm


def ridged(x, y, z=None, octaves=5, seed=0):
    """Inverted turbulence -- sharp ridgelines, good for rock and mountains."""
    return 1.0 - turbulence(x, y, z, octaves, seed)
