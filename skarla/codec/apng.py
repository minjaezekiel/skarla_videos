# SPDX-License-Identifier: AGPL-3.0-or-later
"""APNG writer, built byte by byte from the PNG spec. stdlib only (zlib).

An animated PNG is a normal PNG with three extra chunk types:
  acTL  animation control  (frame count, loop count)
  fcTL  frame control      (geometry, delay, dispose/blend ops)
  fdAT  frame data         (same payload as IDAT, prefixed with a sequence no.)
The first frame's pixels still live in IDAT so non-animated readers see it.
"""
from __future__ import annotations
import struct, zlib
import numpy as np

PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes) -> bytes:
    """length | type | data | crc32(type+data) -- the PNG chunk envelope."""
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _filter_scanlines(arr: np.ndarray) -> bytes:
    """Per-row adaptive filtering (None/Sub/Up), chosen by minimum absolute sum.

    This is the actual compression-prep step: we subtract a prediction from each
    byte so zlib sees mostly zeros. Picking per row is what the spec calls the
    'minimum sum of absolute differences' heuristic.
    """
    h, w, ch = arr.shape
    a = arr.astype(np.int16)
    rows = []
    prev = np.zeros((w, ch), dtype=np.int16)
    for y in range(h):
        row = a[y]
        f0 = row                                             # None
        f1 = row - np.vstack([np.zeros((1, ch), np.int16), row[:-1]])   # Sub
        f2 = row - prev                                      # Up
        cands = ((0, f0), (1, f1), (2, f2))
        ftype, best = min(cands, key=lambda c: int(np.abs(c[1].astype(np.int32)).sum()))
        rows.append(bytes([ftype]) + (best.astype(np.uint8) & 0xFF).tobytes())
        prev = row
    return b"".join(rows)


def _idat_payload(img, level=6) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return zlib.compress(_filter_scanlines(arr), level)


def write_png(img, path, level=6):
    """Write a single still PNG with our own chunk writer."""
    w, h = img.size
    out = [PNG_SIG,
           _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
           _chunk(b"IDAT", _idat_payload(img, level)),
           _chunk(b"IEND", b"")]
    data = b"".join(out)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)


def write_apng(frames, path, fps=24, loops=0, level=6, delays=None):
    """frames: iterable of same-size PIL images. delays: optional per-frame seconds."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    w, h = frames[0].size
    for i, f in enumerate(frames):
        if f.size != (w, h):
            raise ValueError(f"frame {i} is {f.size}, expected {(w, h)}")

    # Delay is a rational: numerator/denominator seconds. Use fps as denominator
    # so 24fps is exactly 1/24s, not a rounded millisecond count.
    den = max(1, int(round(fps)))
    out = [PNG_SIG,
           _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
           _chunk(b"acTL", struct.pack(">II", len(frames), loops))]

    seq = 0
    for i, img in enumerate(frames):
        if delays:
            num, dd = max(1, int(round(delays[i] * 1000))), 1000
        else:
            num, dd = 1, den
        out.append(_chunk(b"fcTL", struct.pack(
            ">IIIIIHHBB", seq, w, h, 0, 0, num, dd, 0, 0)))
        seq += 1
        payload = _idat_payload(img, level)
        if i == 0:
            out.append(_chunk(b"IDAT", payload))
        else:
            out.append(_chunk(b"fdAT", struct.pack(">I", seq) + payload))
            seq += 1

    out.append(_chunk(b"IEND", b""))
    data = b"".join(out)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)
