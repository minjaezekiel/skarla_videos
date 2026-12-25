# SPDX-License-Identifier: AGPL-3.0-or-later
"""GIF89a writer with a from-scratch LZW compressor. stdlib only.

GIF is the one real video-ish format simple enough to emit end to end by hand,
so it is the honest demonstration of 'writing the bytes': a header, a palette,
then per frame a control extension and an LZW-compressed index stream.
"""
from __future__ import annotations
import struct
from PIL import Image


class _BitPacker:
    """GIF packs variable-width LZW codes LSB-first into a byte stream."""
    def __init__(self):
        self.out = bytearray(); self.cur = 0; self.nbits = 0

    def write(self, code: int, width: int):
        self.cur |= (code << self.nbits)
        self.nbits += width
        while self.nbits >= 8:
            self.out.append(self.cur & 0xFF)
            self.cur >>= 8
            self.nbits -= 8

    def flush(self):
        if self.nbits > 0:
            self.out.append(self.cur & 0xFF)
            self.cur = 0; self.nbits = 0
        return bytes(self.out)


def lzw_encode(indices: bytes, min_code_size: int) -> bytes:
    """Variable-width LZW exactly as GIF specifies it.

    clear_code resets the dictionary, end_code terminates. Code width grows from
    min_code_size+1 up to 12 bits, then we emit a clear and start the table over.
    """
    clear_code = 1 << min_code_size
    end_code = clear_code + 1
    code_width = min_code_size + 1
    next_code = end_code + 1
    table: dict[bytes, int] = {bytes([i]): i for i in range(clear_code)}

    bp = _BitPacker()
    bp.write(clear_code, code_width)

    if not indices:
        bp.write(end_code, code_width)
        return bp.flush()

    w = bytes([indices[0]])
    for b in indices[1:]:
        wk = w + bytes([b])
        if wk in table:
            w = wk
        else:
            bp.write(table[w], code_width)
            if next_code < 4096:
                table[wk] = next_code
                next_code += 1
                if next_code > (1 << code_width) and code_width < 12:
                    code_width += 1
            else:
                bp.write(clear_code, code_width)
                table = {bytes([i]): i for i in range(clear_code)}
                code_width = min_code_size + 1
                next_code = end_code + 1
            w = bytes([b])
    bp.write(table[w], code_width)
    bp.write(end_code, code_width)
    return bp.flush()


def _blockify(data: bytes) -> bytes:
    """GIF image data is carried in sub-blocks of at most 255 bytes."""
    out = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i:i + 255]
        out.append(len(chunk)); out += chunk
    out.append(0)  # block terminator
    return bytes(out)


def _quantize(img, colors=256, dither=True):
    q = img.convert("RGB").quantize(
        colors=min(256, max(2, colors)),
        method=Image.MEDIANCUT,
        dither=Image.FLOYDSTEINBERG if dither else Image.NONE)
    pal = q.getpalette()[: 3 * min(256, max(2, colors))]
    return q.tobytes(), pal


def _pal_bits(n_colors: int) -> int:
    bits = 1
    while (1 << bits) < n_colors and bits < 8:
        bits += 1
    return bits


def write_gif(frames, path, fps=24, loops=0, colors=256, dither=True):
    """Emit a GIF89a. Each frame gets its own local colour table (best fidelity)."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    w, h = frames[0].size
    delay_cs = max(2, int(round(100.0 / max(1, fps))))  # GIF delay unit = 1/100 s

    out = bytearray()
    out += b"GIF89a"
    # Logical screen descriptor: no global colour table (flags = 0)
    out += struct.pack("<HHBBB", w, h, 0x00, 0, 0)
    # NETSCAPE2.0 application extension -> loop count
    out += b"\x21\xFF\x0B" + b"NETSCAPE2.0" + b"\x03\x01" + struct.pack("<H", loops) + b"\x00"

    for img in frames:
        if img.size != (w, h):
            img = img.resize((w, h), Image.LANCZOS)
        idx, pal = _quantize(img, colors, dither)
        bits = _pal_bits(len(pal) // 3)
        table_size = 1 << bits
        pal = pal + [0] * (table_size * 3 - len(pal))

        # Graphic control extension: disposal=1 (leave in place), delay
        out += b"\x21\xF9\x04" + bytes([0x04]) + struct.pack("<H", delay_cs) + b"\x00\x00"
        # Image descriptor with a local colour table
        out += b"\x2C" + struct.pack("<HHHH", 0, 0, w, h) + bytes([0x80 | (bits - 1)])
        out += bytes(pal)
        min_code_size = max(2, bits)
        out += bytes([min_code_size])
        out += _blockify(lzw_encode(idx, min_code_size))

    out += b"\x3B"  # trailer
    with open(path, "wb") as f:
        f.write(bytes(out))
    return len(out)
