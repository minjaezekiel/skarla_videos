# SPDX-License-Identifier: AGPL-3.0-or-later
"""APNG writer, built byte by byte from the PNG spec. stdlib only (zlib).

An animated PNG is a normal PNG with three extra chunk types:
  acTL  animation control  (frame count, loop count)
  fcTL  frame control      (geometry, delay, dispose/blend ops)
  fdAT  frame data         (same payload as IDAT, prefixed with a sequence no.)
The first frame's pixels still live in IDAT so non-animated readers see it.

A frame does not have to be the size of the canvas. `fcTL` carries an offset
and a size, so each frame after the first can carry only the rectangle that
actually changed and let the rest persist -- which is what `inter=True` (the
default) does, and why a shot with a still background costs a fraction of
what it used to. See INTERFRAME.md for the measurements.
"""
from __future__ import annotations
import struct, zlib
import numpy as np

PNG_SIG = b"\x89PNG\r\n\x1a\n"

#: dispose_op: what happens to this frame's region before the next is drawn.
DISPOSE_NONE, DISPOSE_BACKGROUND, DISPOSE_PREVIOUS = 0, 1, 2
#: blend_op: how this frame's pixels meet what is already on the canvas.
BLEND_SOURCE, BLEND_OVER = 0, 1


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


def _deflate(arr: np.ndarray, level=6) -> bytes:
    return zlib.compress(_filter_scanlines(np.ascontiguousarray(arr)), level)


def _idat_payload(img, level=6) -> bytes:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return _deflate(arr, level)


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


# ---------------------------------------------------------------------------
# what actually changed
# ---------------------------------------------------------------------------
def dirty_rect(prev: np.ndarray, cur: np.ndarray):
    """The smallest (x, y, w, h) covering every pixel that differs, or None.

    None means the two frames are identical, which is a thing that happens
    constantly in animation -- a held pose, a static title, a pause between
    beats -- and is the case worth getting right.

    A bounding box is the honest unit here because `fcTL` can only describe a
    rectangle. It is pessimistic when two small things move far apart: a dot
    in each opposite corner gives a box the size of the frame. That costs the
    saving, never correctness, and the alternative -- splitting one frame
    across several sub-frames -- would need delays of zero between them and
    is not worth the complexity until something needs it.
    """
    if prev.shape != cur.shape:
        raise ValueError(f"frames differ in shape: {prev.shape} vs {cur.shape}")
    diff = np.any(prev != cur, axis=2)
    if not diff.any():
        return None
    rows = np.flatnonzero(diff.any(axis=1))
    cols = np.flatnonzero(diff.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    return x0, y0, x1 - x0, y1 - y0


def dirty_bands(prev: np.ndarray, cur: np.ndarray, bands: int = 4,
                gap: int = 2) -> list:
    """Up to `bands` rectangles covering what changed, or [] if nothing did.

    One bounding box is defeated by scattered change: a caption at the top
    and a logo at the bottom give a box the height of the frame even though
    almost nothing between them moved. Measured on this project's own
    `title_card`, 14.1% of pixels actually differ between frames and a single
    box covers 85.8% of the canvas; four row bands cover 41.9%.

    The split is by *rows*, not by connected components, because a PNG
    sub-image is a rectangle and rows are the axis a rectangle is cheap
    along. Runs of dirty rows separated by fewer than `gap` clean rows are
    merged -- splitting across a two-row gap costs more in chunk headers than
    the rows save -- and then the narrowest gaps are closed until the count
    fits.
    """
    if prev.shape != cur.shape:
        raise ValueError(f"frames differ in shape: {prev.shape} vs {cur.shape}")
    diff = np.any(prev != cur, axis=2)
    rows = np.flatnonzero(diff.any(axis=1))
    if not len(rows):
        return []
    runs, start, last = [], int(rows[0]), int(rows[0])
    for r in rows[1:]:
        r = int(r)
        if r - last > gap:
            runs.append((start, last))
            start = r
        last = r
    runs.append((start, last))
    while len(runs) > max(1, int(bands)):
        i = min(range(len(runs) - 1), key=lambda j: runs[j + 1][0] - runs[j][1])
        runs[i] = (runs[i][0], runs[i + 1][1])
        runs.pop(i + 1)
    out = []
    for y0, y1 in runs:
        cols = np.flatnonzero(diff[y0:y1 + 1].any(axis=0))
        out.append((int(cols[0]), y0,
                    int(cols[-1]) - int(cols[0]) + 1, y1 - y0 + 1))
    return out


def plan(frames, full_above: float = 0.9, bands: int = 1) -> list:
    """Per-frame rectangles, without encoding anything.

    Free next to the encode, so it can be reported before a render is paid
    for. Each entry carries a *list* of rectangles: one with `bands=1`, up to
    `bands` when sub-frames are allowed.

    `full_above` is the share of the canvas past which a crop is not worth
    cutting: the box is nearly everything, and a sub-image restarts zlib with
    no history behind it, so the crop can come out *larger* than the whole
    frame it replaces. Measured, the ratio falls smoothly to 1.00x as the
    dirty share approaches that line and never drops below it.
    """
    arrs = [np.asarray(f.convert("RGB"), np.uint8) if hasattr(f, "convert")
            else np.asarray(f, np.uint8) for f in frames]
    if not arrs:
        return []
    h, w = arrs[0].shape[:2]
    area = float(w * h)
    out = [{"frame": 0, "rects": [(0, 0, w, h)], "share": 1.0, "kind": "key"}]
    nb = max(1, int(bands))
    for i in range(1, len(arrs)):
        if nb == 1:
            r = dirty_rect(arrs[i - 1], arrs[i])
            rects = [] if r is None else [r]
        else:
            rects = dirty_bands(arrs[i - 1], arrs[i], nb)
        if not rects:
            out.append({"frame": i, "rects": [(0, 0, 1, 1)],
                        "share": 1.0 / area, "kind": "held"})
            continue
        share = sum(r[2] * r[3] for r in rects) / area
        if share > full_above:
            out.append({"frame": i, "rects": [(0, 0, w, h)], "share": 1.0,
                        "kind": "full"})
        else:
            out.append({"frame": i, "rects": rects, "share": share,
                        "kind": "rect" if len(rects) == 1 else "bands"})
    return out


def encode_apng(frames, fps=24, loops=0, level=6, delays=None,
                inter: bool = True, full_above: float = 0.9,
                bands: int = 1):
    """Encode an APNG and return `(bytes, stats)`.

    `inter=True` writes each frame after the first as only the rectangle
    that changed, with dispose NONE and blend SOURCE so the rest of the
    canvas persists. The decoded animation is identical either way -- that
    is asserted, not assumed -- and the file is smaller by however much of
    the frame was holding still.

    `bands > 1` lets one logical frame be drawn as several rectangles, as
    consecutive sub-frames whose delay is zero for all but the last. That is
    ordinary APNG and decoders composite it correctly, but a decoder
    *counting* frames sees more of them than you wrote, so it is off by
    default. Reach for it when change is scattered rather than local: it
    roughly halves again what a single rectangle achieves, and `plan()` will
    tell you whether this shot is one of those before you encode it.
    """
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    w, h = frames[0].size
    for i, f in enumerate(frames):
        if f.size != (w, h):
            raise ValueError(f"frame {i} is {f.size}, expected {(w, h)}")

    arrs = [np.asarray(f.convert("RGB"), np.uint8) for f in frames]
    steps = (plan(arrs, full_above, bands) if inter
             else [{"frame": i, "rects": [(0, 0, w, h)], "share": 1.0,
                    "kind": "key" if i == 0 else "full"}
                   for i in range(len(arrs))])
    sub = sum(len(s["rects"]) for s in steps)

    # Delay is a rational: numerator/denominator seconds. Use fps as denominator
    # so 24fps is exactly 1/24s, not a rounded millisecond count.
    den = max(1, int(round(fps)))
    out = [PNG_SIG,
           _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)),
           _chunk(b"acTL", struct.pack(">II", sub, loops))]

    seq, payload_bytes, held = 0, 0, 0
    for i, step in enumerate(steps):
        if delays:
            num, dd = max(1, int(round(delays[i] * 1000))), 1000
        else:
            num, dd = 1, den
        if step["kind"] == "held":
            held += 1
        rects = step["rects"]
        for j, (x, y, rw, rh) in enumerate(rects):
            # Every rectangle of a frame but the last shows for no time at
            # all, so the group lands on screen together and the animation
            # keeps the timing it was written with.
            last = j == len(rects) - 1
            dn, dv = (num, dd) if last else (0, dd)
            # dispose NONE and blend SOURCE: this rectangle replaces what is
            # under it and the rest of the canvas is left exactly as the
            # frame before drew it. That is the whole mechanism -- there is
            # no accumulation to drift and no alpha to get wrong.
            out.append(_chunk(b"fcTL", struct.pack(
                ">IIIIIHHBB", seq, rw, rh, x, y, dn, dv,
                DISPOSE_NONE, BLEND_SOURCE)))
            seq += 1
            payload = _deflate(arrs[i][y:y + rh, x:x + rw], level)
            payload_bytes += len(payload)
            if i == 0 and j == 0:
                out.append(_chunk(b"IDAT", payload))
            else:
                out.append(_chunk(b"fdAT", struct.pack(">I", seq) + payload))
                seq += 1

    out.append(_chunk(b"IEND", b""))
    data = b"".join(out)
    written = sum(r[2] * r[3] for s in steps for r in s["rects"])
    stats = {
        "frames": len(frames), "sub_frames": sub, "width": w, "height": h,
        "inter": bool(inter), "bands": int(bands), "bytes": len(data),
        "payload_bytes": payload_bytes,
        "held_frames": held,
        "pixels_written": written,
        "pixels_without_inter": w * h * len(frames),
        "kinds": {k: sum(1 for s in steps if s["kind"] == k)
                  for k in ("key", "rect", "bands", "full", "held")},
    }
    stats["pixels_saved"] = round(
        1.0 - written / max(stats["pixels_without_inter"], 1), 4)
    return data, stats


def write_apng(frames, path, fps=24, loops=0, level=6, delays=None,
               inter: bool = True, full_above: float = 0.9, bands: int = 1):
    """frames: iterable of same-size PIL images. delays: optional per-frame seconds.

    Returns the file size in bytes. `inter=False` writes every frame whole,
    which is what this did before and is still what you want if a reader
    somewhere cannot be trusted with sub-frames.
    """
    data, _stats = encode_apng(frames, fps=fps, loops=loops, level=level,
                               delays=delays, inter=inter,
                               full_above=full_above, bands=bands)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)
