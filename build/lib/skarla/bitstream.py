# SPDX-License-Identifier: AGPL-3.0-or-later
"""Look inside the file: container structure, chunk by chunk, beside the picture.

This is the honest form of "see the binary". You get the real structure of a
media file -- MP4 atom tree, GIF blocks, PNG/APNG chunks with CRC verification,
RIFF chunks, H.264 NAL units -- with byte offsets and sizes, plus a hex view of
any range. For the formats skarla writes itself you can confirm, byte for byte,
that what it emitted is what the spec requires.

What it deliberately does not pretend: inside an H.264 `mdat` the picture is
CABAC-coded DCT residuals and motion vectors. You can enumerate the NAL units
and see how the stream is organised, but no byte in there corresponds to "the
circle". Editing happens by decode -> author -> re-encode, which this toolkit
does end to end and losslessly at the authoring layer.
"""
from __future__ import annotations
import os, struct, zlib

# Boxes that contain other boxes rather than payload.
MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"dinf", b"edts",
                  b"udta", b"moof", b"traf", b"mvex", b"stsd", b"wave", b"ilst"}

NAL_TYPES = {1: "non-IDR slice", 5: "IDR slice (keyframe)", 6: "SEI", 7: "SPS",
             8: "PPS", 9: "access unit delimiter", 10: "end of sequence",
             12: "filler"}


def hexdump(data: bytes, offset=0, length=128, width=16) -> str:
    """Classic offset / hex / ascii view of a byte range."""
    chunk = data[offset:offset + length]
    out = []
    for i in range(0, len(chunk), width):
        row = chunk[i:i + width]
        hx = " ".join(f"{b:02x}" for b in row).ljust(width * 3 - 1)
        asc = "".join(chr(b) if 32 <= b < 127 else "." for b in row)
        out.append(f"{offset + i:08x}  {hx}  |{asc}|")
    return "\n".join(out)


# ---- per-format walkers -----------------------------------------------------
def walk_png(data: bytes) -> list[dict]:
    """PNG/APNG chunks, with the CRC of each one verified independently."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    out, i = [], 8
    while i + 8 <= len(data):
        ln = struct.unpack(">I", data[i:i + 4])[0]
        tag = data[i + 4:i + 8]
        payload = data[i + 8:i + 8 + ln]
        stored = struct.unpack(">I", data[i + 8 + ln:i + 12 + ln])[0] \
            if i + 12 + ln <= len(data) else -1
        calc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        rec = {"offset": i, "type": tag.decode("latin1"), "length": ln,
               "crc_ok": stored == calc}
        if tag == b"IHDR" and ln >= 13:
            w, h, d, ct, _, _, il = struct.unpack(">IIBBBBB", payload[:13])
            rec["detail"] = (f"{w}x{h}  {d}-bit  colour-type {ct} "
                             f"({'RGB' if ct == 2 else 'other'})  interlace {il}")
        elif tag == b"acTL" and ln >= 8:
            nf, loops = struct.unpack(">II", payload[:8])
            rec["detail"] = f"{nf} frames, {'infinite' if loops == 0 else loops} loops"
        elif tag == b"fcTL" and ln >= 26:
            seq, w, h, x, y, dn, dd, dop, bop = struct.unpack(">IIIIIHHBB", payload[:26])
            rec["detail"] = (f"seq {seq}  {w}x{h}+{x}+{y}  delay {dn}/{dd}s"
                             f"  dispose {dop} blend {bop}")
        elif tag == b"fdAT" and ln >= 4:
            rec["detail"] = f"seq {struct.unpack('>I', payload[:4])[0]}, " \
                            f"{ln - 4} compressed bytes"
        elif tag == b"IDAT":
            rec["detail"] = f"{ln} zlib-compressed bytes"
        out.append(rec)
        i += 12 + ln
        if tag == b"IEND":
            break
    return out


def walk_gif(data: bytes) -> list[dict]:
    """GIF89a blocks: screen descriptor, palettes, control extensions, LZW data."""
    if data[:3] != b"GIF":
        raise ValueError("not a GIF")
    out = [{"offset": 0, "type": "header", "length": 6,
            "detail": data[:6].decode("latin1")}]
    w, h, flags, bg, ar = struct.unpack("<HHBBB", data[6:13])
    gct = bool(flags & 0x80)
    gct_size = 3 * (2 ** ((flags & 0x07) + 1)) if gct else 0
    out.append({"offset": 6, "type": "logical screen descriptor", "length": 7,
                "detail": f"{w}x{h}  global colour table: {'yes' if gct else 'no'}"})
    i = 13
    if gct:
        out.append({"offset": i, "type": "global colour table", "length": gct_size,
                    "detail": f"{gct_size // 3} colours"})
        i += gct_size
    frame = 0
    while i < len(data):
        b = data[i]
        if b == 0x3B:
            out.append({"offset": i, "type": "trailer", "length": 1, "detail": "end of file"})
            break
        if b == 0x21:                                   # extension
            label = data[i + 1]
            j = i + 2
            size = data[j]
            blocks = []
            while size:
                blocks.append(data[j + 1:j + 1 + size]); j += 1 + size; size = data[j]
            j += 1
            if label == 0xF9 and blocks:
                p = blocks[0]
                delay = struct.unpack("<H", p[1:3])[0]
                out.append({"offset": i, "type": "graphic control extension",
                            "length": j - i,
                            "detail": f"delay {delay} cs ({delay / 100:.3f}s)  "
                                      f"disposal {(p[0] >> 2) & 7}"})
            elif label == 0xFF:
                out.append({"offset": i, "type": "application extension", "length": j - i,
                            "detail": (blocks[0][:11].decode('latin1', 'replace')
                                       if blocks else "")})
            else:
                out.append({"offset": i, "type": f"extension 0x{label:02x}",
                            "length": j - i, "detail": ""})
            i = j
            continue
        if b == 0x2C:                                   # image descriptor
            ix, iy, iw, ih, f2 = struct.unpack("<HHHHB", data[i + 1:i + 10])
            lct = bool(f2 & 0x80)
            lct_size = 3 * (2 ** ((f2 & 0x07) + 1)) if lct else 0
            j = i + 10 + lct_size
            mcs = data[j]; j += 1
            start = j
            size = data[j]
            nblocks = 0
            while size:
                j += 1 + size; nblocks += 1; size = data[j]
            j += 1
            out.append({"offset": i, "type": f"image descriptor (frame {frame})",
                        "length": 10 + lct_size,
                        "detail": f"{iw}x{ih}+{ix}+{iy}  local palette "
                                  f"{lct_size // 3 if lct else 0} colours"})
            out.append({"offset": start, "type": f"LZW image data (frame {frame})",
                        "length": j - start,
                        "detail": f"min code size {mcs}, {nblocks} sub-blocks, "
                                  f"{j - start} bytes"})
            frame += 1
            i = j
            continue
        i += 1
    return out


def walk_riff(data: bytes) -> list[dict]:
    """RIFF/WAVE chunks."""
    if data[:4] != b"RIFF":
        raise ValueError("not a RIFF file")
    out = [{"offset": 0, "type": "RIFF", "length": struct.unpack("<I", data[4:8])[0],
            "detail": data[8:12].decode("latin1")}]
    i = 12
    while i + 8 <= len(data):
        tag = data[i:i + 4]
        ln = struct.unpack("<I", data[i + 4:i + 8])[0]
        rec = {"offset": i, "type": tag.decode("latin1", "replace"), "length": ln}
        if tag == b"fmt " and ln >= 16:
            fmt, ch, sr, br, ba, bits = struct.unpack("<HHIIHH", data[i + 8:i + 24])
            rec["detail"] = (f"{'PCM' if fmt == 1 else f'format {fmt}'}  {ch}ch  "
                             f"{sr} Hz  {bits}-bit  {br} bytes/s")
        elif tag == b"data":
            rec["detail"] = f"{ln} bytes of samples"
        out.append(rec)
        i += 8 + ln + (ln & 1)
    return out


def walk_mp4(data: bytes, start=0, end=None, depth=0, limit=400) -> list[dict]:
    """ISO base media (MP4/MOV) atom tree, recursively."""
    end = len(data) if end is None else end
    out, i = [], start
    while i + 8 <= end and len(out) < limit:
        size = struct.unpack(">I", data[i:i + 4])[0]
        typ = data[i + 4:i + 8]
        header = 8
        if size == 1:
            if i + 16 > end: break
            size = struct.unpack(">Q", data[i + 8:i + 16])[0]; header = 16
        elif size == 0:
            size = end - i
        if size < header or i + size > end:
            break
        rec = {"offset": i, "type": typ.decode("latin1", "replace"), "length": size,
               "depth": depth}
        if typ == b"ftyp":
            rec["detail"] = (f"brand {data[i+8:i+12].decode('latin1','replace')}, "
                             f"compatible: " +
                             " ".join(data[j:j+4].decode('latin1', 'replace')
                                      for j in range(i + 16, min(i + size, i + 40), 4)))
        elif typ == b"mdat":
            rec["detail"] = f"{size - header} bytes of coded media (the actual picture/sound)"
        elif typ == b"mvhd" and size >= header + 20:
            ver = data[i + header]
            off = i + header + (20 if ver == 1 else 12)
            if off + 8 <= end:
                ts, dur = struct.unpack(">II", data[off:off + 8]) if ver == 0 else (0, 0)
                if ts:
                    rec["detail"] = f"timescale {ts}, duration {dur / ts:.3f}s"
        elif typ == b"hdlr" and size >= header + 16:
            rec["detail"] = f"handler {data[i+header+8:i+header+12].decode('latin1','replace')}"
        out.append(rec)
        if typ in MP4_CONTAINERS:
            out += walk_mp4(data, i + header, i + size, depth + 1, limit)
        i += size
    return out


def walk_h264(data: bytes, limit=40) -> list[dict]:
    """List H.264 NAL units in an Annex B stream (start-code delimited)."""
    out, i, n = [], 0, len(data)
    while i < n - 4 and len(out) < limit:
        if data[i:i + 3] == b"\x00\x00\x01" or data[i:i + 4] == b"\x00\x00\x00\x01":
            sc = 3 if data[i:i + 3] == b"\x00\x00\x01" else 4
            t = data[i + sc] & 0x1F
            j = i + sc
            while j < n - 3 and data[j:j + 3] != b"\x00\x00\x01":
                j += 1
            out.append({"offset": i, "type": f"NAL {t}", "length": j - i,
                        "detail": NAL_TYPES.get(t, "slice data")})
            i = j
        else:
            i += 1
    return out


# ---- the front door ---------------------------------------------------------
def explain(path, max_rows=60) -> dict:
    """Parse a media file's structure. Returns a format name and a block list."""
    path = os.path.abspath(path)
    with open(path, "rb") as f:
        data = f.read()
    head = data[:16]
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        fmt, blocks = ("APNG" if b"acTL" in data[:4096] else "PNG"), walk_png(data)
    elif head[:3] == b"GIF":
        fmt, blocks = "GIF89a", walk_gif(data)
    elif head[:4] == b"RIFF":
        fmt, blocks = "RIFF/WAVE", walk_riff(data)
    elif data[4:8] in (b"ftyp", b"moov", b"mdat", b"free"):
        fmt, blocks = "ISO base media (MP4/MOV)", walk_mp4(data)
    elif data[:4] == b"\x00\x00\x00\x01" or data[:3] == b"\x00\x00\x01":
        fmt, blocks = "H.264 Annex B", walk_h264(data)
    else:
        fmt, blocks = "unknown", []
    return {"path": path, "format": fmt, "size": len(data),
            "blocks": blocks[:max_rows], "block_count": len(blocks),
            "truncated": len(blocks) > max_rows,
            "head_hex": hexdump(data, 0, 64)}


def format_explain(r: dict) -> str:
    out = [f"{os.path.basename(r['path'])}   {r['format']}   {r['size']:,} bytes",
           f"{r['block_count']} structural blocks"
           + ("  (showing first %d)" % len(r["blocks"]) if r["truncated"] else ""), ""]
    out.append(f"{'offset':>10}  {'size':>10}  block")
    for b in r["blocks"]:
        indent = "  " * b.get("depth", 0)
        name = f"{indent}{b['type']}"
        line = f"{b['offset']:10}  {b['length']:10}  {name}"
        if b.get("crc_ok") is not None:
            line += "  [crc ok]" if b["crc_ok"] else "  [CRC MISMATCH]"
        if b.get("detail"):
            line += f"  -- {b['detail']}"
        out.append(line)
    out += ["", "first 64 bytes:", r["head_hex"]]
    return "\n".join(out)


def verify(path) -> dict:
    """Integrity check for the formats that carry their own checksums."""
    r = explain(path, max_rows=100000)
    issues = []
    if r["format"] in ("PNG", "APNG"):
        bad = [b for b in r["blocks"] if b.get("crc_ok") is False]
        if bad:
            issues.append(f"{len(bad)} chunk(s) with a bad CRC")
        tags = [b["type"] for b in r["blocks"]]
        if not tags or tags[0] != "IHDR":
            issues.append("IHDR is not the first chunk")
        if "IEND" not in tags:
            issues.append("missing IEND")
        if r["format"] == "APNG":
            actl = tags.count("acTL")
            if actl != 1:
                issues.append(f"expected exactly one acTL, found {actl}")
            if tags.count("fcTL") != tags.count("fdAT") + 1:
                issues.append("fcTL/fdAT counts are inconsistent")
    elif r["format"] == "GIF89a":
        if not any(b["type"] == "trailer" for b in r["blocks"]):
            issues.append("missing trailer byte 0x3B")
    elif r["format"] == "RIFF/WAVE":
        tags = [b["type"] for b in r["blocks"]]
        for need in ("fmt ", "data"):
            if need not in tags:
                issues.append(f"missing {need!r} chunk")
    return {"format": r["format"], "ok": not issues, "issues": issues,
            "blocks": r["block_count"]}
