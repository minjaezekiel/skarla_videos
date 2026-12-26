# SPDX-License-Identifier: AGPL-3.0-or-later
"""Watching a sampler converge without looking at it.

Tuning a sampler by eye means one vision call per iteration per setting,
which is exactly the cost MEASURE.md says not to pay. Everything here is
arithmetic over the frame the sampler already produced, so a forty-step
run reports forty rows for about the price of one step.

The sheet at the end exists for the one look you do take: every iteration
side by side, each labelled with its own numbers, so a whole sweep is a
single image instead of forty.
"""
from __future__ import annotations

import math
import numpy as np

__all__ = ["measure", "Watch", "sheet", "plot"]

_LAP = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)


def _conv3(a, k):
    """Valid 3x3 convolution over an (H, W, C) image, per channel."""
    h, w, c = a.shape
    out = np.zeros((h - 2, w - 2, c), np.float32)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * a[dy:dy + h - 2, dx:dx + w - 2, :]
    return out


def _blur(a, r=2, passes=2):
    """Separable box blur, repeated. Shape preserving -- a low-pass that
    quietly cropped two pixels made every residual comparison wrong."""
    x = np.asarray(a, np.float32)
    k = 2 * r + 1
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0)] * 3
            pad[axis] = (r, r)
            p = np.pad(x, pad, mode="edge")
            c = np.cumsum(p, axis=axis)
            lo = np.take(c, range(k, c.shape[axis]), axis=axis)
            hi = np.take(c, range(0, c.shape[axis] - k), axis=axis)
            first = np.take(c, [k - 1], axis=axis)
            x = np.concatenate([first, lo - hi], axis=axis) / k
    return x.astype(np.float32)


def measure(x, anchor=None, ref=None) -> dict:
    """Numbers that say whether this frame got better. No model, no vision.

    `detail`   high-frequency energy. The thing retrieval is supposed to
               add, and the thing a posterior *mean* destroys.
    `sharp`    variance of the Laplacian -- no reference needed. Rises
               with real structure and also with noise, so read it next
               to `noise`.
    `noise`    high-frequency energy that is *not* correlated between
               colour channels. Real detail is mostly shared across RGB;
               sampler speckle is not. This is what separates "added
               detail" from "added mess", and without it `detail` can be
               gamed by anything that jitters pixels.
    `drift`    RMSE from the anchor: how far the geometry moved.
    `colour`   RMSE of the blurred frame against the blurred anchor --
               drift that a viewer reads as the wrong colour rather than
               as detail.
    """
    a = np.asarray(x, np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    a = np.clip(a, 0, 1)
    d = dict()
    gy = np.abs(np.diff(a, axis=0)).mean()
    gx = np.abs(np.diff(a, axis=1)).mean()
    d["detail"] = float((gy + gx) / 2)
    lap = _conv3(a, _LAP)
    d["sharp"] = float(lap.var())
    if a.shape[2] >= 3:
        hp = a - _blur(a, 2)
        m = hp.mean(2, keepdims=True)
        # the part of the high-pass that disagrees between channels
        d["noise"] = float(np.sqrt(((hp - m) ** 2).mean()))
    else:
        d["noise"] = 0.0
    if anchor is not None:
        b = np.clip(np.asarray(anchor, np.float32), 0, 1)
        if b.ndim == 2:
            b = b[:, :, None]
        d["drift"] = float(np.sqrt(((a - b) ** 2).mean()))
        d["colour"] = float(np.sqrt(((_blur(a, 3) - _blur(b, 3)) ** 2).mean()))
        bd = float((np.abs(np.diff(b, axis=0)).mean()
                    + np.abs(np.diff(b, axis=1)).mean()) / 2)
        d["detail_x"] = float(d["detail"] / max(bd, 1e-9))
    if ref is not None:
        r = np.clip(np.asarray(ref, np.float32), 0, 1)
        if r.ndim == 2:
            r = r[:, :, None]
        e = float(((a - r) ** 2).mean())
        d["psnr"] = float(10 * math.log10(1.0 / max(e, 1e-12)))
    return d


class Watch:
    """Collects a row per iteration, and keeps the frames for the sheet."""

    def __init__(self, anchor=None, ref=None, keep=12, label=""):
        self.anchor, self.ref, self.keep, self.label = anchor, ref, keep, label
        self.rows, self.frames = [], []

    def __call__(self, x, extra=None):
        row = measure(x, self.anchor, self.ref)
        if extra:
            row.update({k: v for k, v in extra.items()
                        if isinstance(v, (int, float, str))})
        row["i"] = len(self.rows)
        self.rows.append(row)
        self.frames.append(np.clip(np.asarray(x, np.float32), 0, 1).copy())
        return row

    # -- reading it -------------------------------------------------------
    def table(self, cols=("i", "sigma", "detail_x", "sharp", "noise",
                          "drift", "colour", "eff_neighbours", "psnr")) -> str:
        cols = [c for c in cols if any(c in r for r in self.rows)]
        w = {c: max(len(c), 7) for c in cols}
        out = ["  ".join(c.rjust(w[c]) for c in cols)]
        for r in self.rows:
            out.append("  ".join(
                (f"{r[c]:.4f}" if isinstance(r.get(c), float) else str(r.get(c, "")))
                .rjust(w[c]) for c in cols))
        return "\n".join(out)

    def best(self, key="detail_x", want="max"):
        if not self.rows:
            return None
        f = max if want == "max" else min
        return f(self.rows, key=lambda r: r.get(key, -math.inf))

    def sheet(self, path, width=1400, cols=None):
        return sheet(self.frames, self.rows, path, width=width, cols=cols,
                     title=self.label)


def sheet(frames, rows, path, width=1400, cols=None, title=""):
    """Every iteration in one image, each tile labelled with its numbers.

    One look instead of one per step. The tiles are the frames; the strip
    under each is what `measure` said about it at the time.
    """
    from PIL import Image, ImageDraw
    from skarla.canvas import load_font
    if not frames:
        raise ValueError("nothing to draw")
    n = len(frames)
    cols = cols or min(n, max(1, width // 240))
    rowsn = (n + cols - 1) // cols
    tw = max(96, width // cols - 10)
    h0, w0 = frames[0].shape[:2]
    th = max(1, int(round(tw * h0 / w0)))
    cap = 46
    f_s, f_t = load_font("mono", 11), load_font("sans", 15)
    top = 26 if title else 6
    out = Image.new("RGB", (cols * (tw + 10) + 10,
                            rowsn * (th + cap + 10) + 10 + top), "#0d1117")
    d = ImageDraw.Draw(out)
    if title:
        d.text((12, 6), title, fill="#e6edf3", font=f_t)
    for i, (fr, rec) in enumerate(zip(frames, rows)):
        a = (np.clip(fr, 0, 1) * 255).astype(np.uint8)
        if a.shape[2] == 1:
            a = np.repeat(a, 3, 2)
        im = Image.fromarray(a).resize((tw, th), Image.NEAREST)
        x0 = 10 + (i % cols) * (tw + 10)
        y0 = 10 + top + (i // cols) * (th + cap + 10)
        out.paste(im, (x0, y0))
        bits = []
        if "sigma" in rec:
            bits.append(f"s{rec['sigma']:.3f}")
        if "detail_x" in rec:
            bits.append(f"det{rec['detail_x']:.2f}x")
        if "noise" in rec:
            bits.append(f"noi{rec['noise']:.3f}")
        d.text((x0 + 2, y0 + th + 3), " ".join(bits), fill="#9fb4c8", font=f_s)
        bits = []
        if "drift" in rec:
            bits.append(f"drift{rec['drift']:.3f}")
        if "eff_neighbours" in rec:
            bits.append(f"nbr{rec['eff_neighbours']:.1f}")
        if "psnr" in rec:
            bits.append(f"{rec['psnr']:.1f}dB")
        d.text((x0 + 2, y0 + th + 18), " ".join(bits), fill="#6e8296", font=f_s)
    out.save(path)
    return path


def plot(runs, path, key="detail_x", width=760, height=260, title=""):
    """One metric across several runs, as a line chart. For sweeps."""
    from PIL import Image, ImageDraw
    from skarla.canvas import load_font
    im = Image.new("RGB", (width, height), "#0d1117")
    d = ImageDraw.Draw(im)
    f = load_font("mono", 11)
    series = [(name, [r.get(key) for r in rows if r.get(key) is not None])
              for name, rows in runs]
    series = [(n, v) for n, v in series if v]
    if not series:
        return path
    lo = min(min(v) for _, v in series)
    hi = max(max(v) for _, v in series)
    rng = max(hi - lo, 1e-9)
    pal = ["#5ec8f2", "#f2a65e", "#8ef25e", "#f25e9c", "#c08ef2", "#f2e45e"]
    L, R, T, B = 52, 10, 24 if title else 10, 28
    d.text((8, 4), title or key, fill="#e6edf3", font=f)
    for gi in range(5):
        y = T + (height - T - B) * gi / 4
        d.line([(L, y), (width - R, y)], fill="#1d242e")
        d.text((6, y - 6), f"{hi - rng*gi/4:.3f}", fill="#6e8296", font=f)
    for si, (name, vals) in enumerate(series):
        c = pal[si % len(pal)]
        pts = [(L + (width - L - R) * (i / max(1, len(vals) - 1)),
                T + (height - T - B) * (1 - (v - lo) / rng))
               for i, v in enumerate(vals)]
        if len(pts) > 1:
            d.line(pts, fill=c, width=2)
        for p in pts:
            d.ellipse([p[0]-2, p[1]-2, p[0]+2, p[1]+2], fill=c)
        d.text((L + 6 + si * 118, height - 16), name[:16], fill=c, font=f)
    im.save(path)
    return path
