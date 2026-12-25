# SPDX-License-Identifier: AGPL-3.0-or-later
"""Canvas: an antialiased 2D drawing surface in logical pixel coordinates.

Everything is drawn into a supersampled Pillow image and downscaled on export,
which is how we get antialiasing out of ImageDraw (which has none).
"""
from __future__ import annotations
import math, os
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from . import color as _c

_FONT_DIRS = [
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"), "/usr/share/fonts", "/usr/local/share/fonts",
]
_FONT_CANDIDATES = {
    "sans": ["Helvetica.ttc", "HelveticaNeue.ttc", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
    "sans-bold": ["Helvetica-Bold.ttf", "Arial Bold.ttf", "Arial-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "serif": ["Times New Roman.ttf", "Georgia.ttf", "DejaVuSerif.ttf"],
    "mono": ["Menlo.ttc", "Monaco.ttf", "SFMono-Regular.otf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
    "mono-bold": ["Menlo-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
}
_font_cache: dict = {}

def load_font(family="sans", size=16):
    """Resolve a font by rough family name, cached. Falls back to PIL's bitmap font."""
    key = (family, int(size))
    if key in _font_cache:
        return _font_cache[key]
    names = _FONT_CANDIDATES.get(family, [family])
    if os.path.sep in str(family):
        names = [family]
    font = None
    for n in names:
        paths = [n] if os.path.isabs(n) else [os.path.join(d, n) for d in _FONT_DIRS]
        for p in paths:
            if os.path.exists(p):
                try:
                    font = ImageFont.truetype(p, int(size)); break
                except Exception:
                    continue
        if font: break
    if font is None:
        try: font = ImageFont.load_default(size=int(size))
        except TypeError: font = ImageFont.load_default()
    _font_cache[key] = font
    return font


class Canvas:
    """A drawing surface. Coordinates are logical pixels; (0,0) is top-left."""

    def __init__(self, width: int, height: int, ss: int = 2, bg="#000000"):
        self.width, self.height = int(width), int(height)
        self.ss = max(1, int(ss))
        self._bg = _c.parse(bg)
        self._img = Image.new("RGB", (self.width * self.ss, self.height * self.ss), self._bg[:3])
        self._d = ImageDraw.Draw(self._img, "RGBA")
        self._stack: list[tuple[float, float]] = []
        self._ox = 0.0
        self._oy = 0.0

    # ---- coordinate helpers -------------------------------------------------
    @property
    def center(self): return (self.width / 2, self.height / 2)
    @property
    def size(self): return (self.width, self.height)

    def _p(self, x, y):
        return ((x + self._ox) * self.ss, (y + self._oy) * self.ss)

    def _box(self, x, y, w, h):
        x0, y0 = self._p(x, y)
        return [x0, y0, x0 + w * self.ss, y0 + h * self.ss]

    def _seq(self, pts):
        out = []
        for p in pts:
            out.extend(self._p(p[0], p[1]))
        return out

    def _w(self, v): return max(1, int(round(v * self.ss)))

    def translate(self, dx, dy):
        self._ox += dx; self._oy += dy; return self

    def push(self):
        self._stack.append((self._ox, self._oy)); return self

    def pop(self):
        if self._stack: self._ox, self._oy = self._stack.pop()
        return self

    def reset(self):
        self._ox = self._oy = 0.0; self._stack.clear(); return self

    # ---- fills --------------------------------------------------------------
    def clear(self, fill="#000000"):
        self._d.rectangle([0, 0, self._img.width, self._img.height], fill=_c.parse(fill)); return self

    def rect(self, x, y, w, h, fill=None, stroke=None, width=1, radius=0):
        box = self._box(x, y, w, h)
        kw = dict(fill=_c.parse(fill) if fill is not None else None,
                  outline=_c.parse(stroke) if stroke is not None else None,
                  width=self._w(width) if stroke is not None else 0)
        if radius and radius > 0:
            self._d.rounded_rectangle(box, radius=radius * self.ss, **kw)
        else:
            self._d.rectangle(box, **kw)
        return self

    def circle(self, cx, cy, r, fill=None, stroke=None, width=1):
        return self.ellipse(cx, cy, r, r, fill=fill, stroke=stroke, width=width)

    def ellipse(self, cx, cy, rx, ry, fill=None, stroke=None, width=1):
        x0, y0 = self._p(cx - rx, cy - ry); x1, y1 = self._p(cx + rx, cy + ry)
        self._d.ellipse([x0, y0, x1, y1],
                        fill=_c.parse(fill) if fill is not None else None,
                        outline=_c.parse(stroke) if stroke is not None else None,
                        width=self._w(width) if stroke is not None else 0)
        return self

    def line(self, pts, stroke="#ffffff", width=1, cap_round=True):
        if len(pts) < 2: return self
        self._d.line(self._seq(pts), fill=_c.parse(stroke), width=self._w(width),
                     joint="curve" if cap_round else None)
        if cap_round and width > 1:
            r = self._w(width) / 2
            for p in (pts[0], pts[-1]):
                x, y = self._p(p[0], p[1])
                self._d.ellipse([x - r, y - r, x + r, y + r], fill=_c.parse(stroke))
        return self

    def polygon(self, pts, fill=None, stroke=None, width=1):
        if len(pts) < 3: return self
        self._d.polygon(self._seq(pts),
                        fill=_c.parse(fill) if fill is not None else None,
                        outline=_c.parse(stroke) if stroke is not None else None,
                        width=self._w(width) if stroke is not None else 0)
        return self

    def arc(self, cx, cy, r, start, end, stroke="#ffffff", width=1):
        """Angles in degrees, 0 = 3 o'clock, clockwise."""
        x0, y0 = self._p(cx - r, cy - r); x1, y1 = self._p(cx + r, cy + r)
        self._d.arc([x0, y0, x1, y1], start, end, fill=_c.parse(stroke), width=self._w(width))
        return self

    def pie(self, cx, cy, r, start, end, fill="#ffffff", stroke=None, width=1):
        x0, y0 = self._p(cx - r, cy - r); x1, y1 = self._p(cx + r, cy + r)
        self._d.pieslice([x0, y0, x1, y1], start, end,
                         fill=_c.parse(fill) if fill is not None else None,
                         outline=_c.parse(stroke) if stroke is not None else None,
                         width=self._w(width) if stroke is not None else 0)
        return self

    def ring(self, cx, cy, r, width=2, stroke="#ffffff"):
        return self.circle(cx, cy, r, fill=None, stroke=stroke, width=width)

    def star(self, cx, cy, r, points=5, inner=0.4, rot=0.0, fill="#ffffff", stroke=None, width=1):
        pts = []
        for i in range(points * 2):
            a = math.radians(rot - 90) + i * math.pi / points
            rr = r if i % 2 == 0 else r * inner
            pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
        return self.polygon(pts, fill=fill, stroke=stroke, width=width)

    def ngon(self, cx, cy, r, n=6, rot=0.0, fill=None, stroke=None, width=1):
        pts = [(cx + math.cos(math.radians(rot - 90) + i * 2 * math.pi / n) * r,
                cy + math.sin(math.radians(rot - 90) + i * 2 * math.pi / n) * r) for i in range(n)]
        return self.polygon(pts, fill=fill, stroke=stroke, width=width)

    # ---- text ---------------------------------------------------------------
    def text(self, x, y, s, size=16, fill="#ffffff", family="sans", anchor="la",
             align="left", spacing=4, stroke=None, stroke_width=0, max_width=None):
        font = load_font(family, size * self.ss)
        px, py = self._p(x, y)
        s = str(s)
        if max_width:
            s = self._wrap(s, font, max_width * self.ss)
        kw = {}
        try:
            self._d.text((px, py), s, font=font, fill=_c.parse(fill), anchor=anchor,
                         align=align, spacing=spacing * self.ss,
                         stroke_fill=_c.parse(stroke) if stroke else None,
                         stroke_width=self._w(stroke_width) if stroke_width else 0, **kw)
        except ValueError:
            # bitmap fallback font does not support anchors
            self._d.text((px, py), s, font=font, fill=_c.parse(fill), align=align)
        return self

    def _wrap(self, s, font, limit):
        words, lines, cur = s.split(), [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if self._d.textlength(trial, font=font) <= limit or not cur:
                cur = trial
            else:
                lines.append(cur); cur = w
        if cur: lines.append(cur)
        return "\n".join(lines)

    def measure(self, s, size=16, family="sans"):
        """Return (w, h) of a text run in logical pixels."""
        font = load_font(family, size * self.ss)
        box = self._d.multiline_textbbox((0, 0), str(s), font=font)
        return ((box[2] - box[0]) / self.ss, (box[3] - box[1]) / self.ss)

    # ---- gradients & images ---------------------------------------------------
    def gradient(self, c0, c1, angle=90, x=0, y=0, w=None, h=None, steps=256):
        """Linear gradient fill. angle 90 = top->bottom, 0 = left->right."""
        w = self.width if w is None else w
        h = self.height if h is None else h
        vertical = abs(math.sin(math.radians(angle))) >= abs(math.cos(math.radians(angle)))
        n = max(2, int(steps))
        flip = math.sin(math.radians(angle)) < 0 or math.cos(math.radians(angle)) < 0
        for i in range(n):
            u = i / (n - 1)
            col = _c.mix(c0, c1, (1 - u) if flip else u)
            if vertical:
                yy = y + h * i / n
                self.rect(x, yy, w, h / n + 1 / self.ss, fill=col)
            else:
                xx = x + w * i / n
                self.rect(xx, y, w / n + 1 / self.ss, h, fill=col)
        return self

    def radial(self, cx, cy, r, c0, c1, steps=96):
        """Radial gradient from c0 at the centre to c1 at radius r."""
        for i in range(steps, 0, -1):
            u = i / steps
            self.circle(cx, cy, r * u, fill=_c.mix(c0, c1, u))
        return self

    def image(self, img, x=0, y=0, w=None, h=None, opacity=1.0):
        """Blit a PIL image (or path) in logical coordinates."""
        if isinstance(img, str): img = Image.open(img)
        img = img.convert("RGBA")
        tw = int((w if w else img.width) * self.ss)
        th = int((h if h else img.height) * self.ss)
        if (tw, th) != img.size:
            img = img.resize((max(1, tw), max(1, th)), Image.LANCZOS)
        if opacity < 1.0:
            a = img.getchannel("A").point(lambda v: int(v * max(0.0, min(1.0, opacity))))
            img.putalpha(a)
        px, py = self._p(x, y)
        self._img.paste(img, (int(px), int(py)), img)
        return self

    def layer(self):
        """A transparent sibling canvas you can draw on and composite back."""
        c = Canvas(self.width, self.height, ss=self.ss, bg="#00000000")
        c._img = Image.new("RGBA", self._img.size, (0, 0, 0, 0))
        c._d = ImageDraw.Draw(c._img, "RGBA")
        return c

    def compose(self, other: "Canvas", opacity=1.0, blur=0.0):
        """Composite another canvas (usually from .layer()) onto this one."""
        im = other._img.convert("RGBA")
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur * self.ss))
        if opacity < 1.0:
            im.putalpha(im.getchannel("A").point(lambda v: int(v * opacity)))
        self._img.paste(im, (0, 0), im)
        return self

    def blur(self, radius):
        self._img = self._img.filter(ImageFilter.GaussianBlur(radius * self.ss))
        self._d = ImageDraw.Draw(self._img, "RGBA"); return self

    def glow(self, radius=8, strength=0.7):
        """Cheap bloom: blur a copy of the frame and screen it back on."""
        import numpy as np
        base = self._img.convert("RGB")
        soft = base.filter(ImageFilter.GaussianBlur(radius * self.ss))
        a = np.asarray(base, dtype=np.float32); b = np.asarray(soft, dtype=np.float32) * strength
        out = 255.0 - (255.0 - a) * (255.0 - np.clip(b, 0, 255)) / 255.0
        self._img = Image.fromarray(np.clip(out, 0, 255).astype("uint8"), "RGB")
        self._d = ImageDraw.Draw(self._img, "RGBA"); return self

    # ---- export ---------------------------------------------------------------
    def to_image(self) -> Image.Image:
        im = self._img
        if im.mode != "RGB":
            flat = Image.new("RGB", im.size, self._bg[:3]); flat.paste(im, (0, 0), im); im = flat
        if self.ss > 1:
            im = im.resize((self.width, self.height), Image.LANCZOS)
        return im

    def save(self, path):
        self.to_image().save(path); return path
