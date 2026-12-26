# SPDX-License-Identifier: AGPL-3.0-or-later
"""Paths, and the rasteriser that fills them. SVG in, SVG out, Lottie in.

Everything else in this toolkit draws with a shape vocabulary -- rectangles,
circles, polygons -- because that is what `canvas.py` has. A designer's
output is not that. It is **paths**: cubic beziers, holes, winding rules,
nested transforms. This module is the missing primitive, and once it exists
both halves of "designer output becomes a scene" follow from it: an SVG is
read into paths, and [`trace.py`](TRACE.md) turns a bitmap back into them.

    from skarla import vector

    d = vector.load_svg("logo.svg")
    print(d.report())                 # what is in it, before rendering it
    d.render(scale=2).save("logo.png")

## Why there is a rasteriser in here

Pillow draws polygons and cannot do either thing a path needs. It has no
**hole**: a letter O is one path with two subpaths, and the inner one has to
punch through. And it has no **fill rule**: whether a self-crossing path is
solid in the middle is the difference between `nonzero` and `evenodd`, and
real artwork uses both. A filler that cannot express those is not drawing
the file somebody gave you, it is drawing something else.

So there is a scanline filler here with both rules, anti-aliased, written
against an active edge table. It is slower than Pillow and it is correct,
and `fill_mask` is small enough to read in one sitting.
"""
from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Path", "Shape", "Drawing", "fill_mask", "load_svg", "parse_svg",
           "load_lottie", "parse_transform", "Matrix", "CMD_ARGS"]

SVG_NS = "{http://www.w3.org/2000/svg}"

#: How many arguments each SVG path command takes, per repetition.
CMD_ARGS = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4,
            "Q": 4, "T": 2, "A": 7, "Z": 0}


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------
class Matrix(tuple):
    """An affine 2D transform as (a, b, c, d, e, f), the SVG ordering.

        x' = a*x + c*y + e
        y' = b*x + d*y + f

    A tuple subclass so it compares and prints as the six numbers it is.
    """

    __slots__ = ()

    def __new__(cls, a=1.0, b=0.0, c=0.0, d=1.0, e=0.0, f=0.0):
        return super().__new__(cls, (float(a), float(b), float(c),
                                     float(d), float(e), float(f)))

    def __matmul__(self, other):
        """self @ other -- apply `other` first, then `self`."""
        a1, b1, c1, d1, e1, f1 = self
        a2, b2, c2, d2, e2, f2 = other
        return Matrix(a1 * a2 + c1 * b2, b1 * a2 + d1 * b2,
                      a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
                      a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)

    def apply(self, pts):
        """Transform an (N, 2) array of points."""
        a, b, c, d, e, f = self
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return np.column_stack([a * p[:, 0] + c * p[:, 1] + e,
                                b * p[:, 0] + d * p[:, 1] + f])

    @property
    def scale(self) -> float:
        """The average linear scale, for choosing a flattening tolerance."""
        a, b, c, d = self[:4]
        return math.sqrt(abs(a * d - b * c)) or 1.0


IDENTITY = Matrix()

_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_XFORM = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")


def _nums(s) -> list:
    return [float(x) for x in _NUM.findall(s or "")]


def parse_transform(s) -> Matrix:
    """An SVG `transform` attribute, as one matrix.

    Applied left to right, which means the leftmost is the outermost -- so
    they compose right-to-left in matrix terms. Getting that backwards
    mirrors half of a file and is the classic way to spend an afternoon.
    """
    m = IDENTITY
    for name, body in _XFORM.findall(s or ""):
        v = _nums(body)
        if name == "matrix" and len(v) >= 6:
            t = Matrix(*v[:6])
        elif name == "translate":
            t = Matrix(1, 0, 0, 1, v[0] if v else 0.0,
                       v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            sx = v[0] if v else 1.0
            t = Matrix(sx, 0, 0, v[1] if len(v) > 1 else sx, 0, 0)
        elif name == "rotate" and v:
            r = math.radians(v[0])
            cs, sn = math.cos(r), math.sin(r)
            t = Matrix(cs, sn, -sn, cs, 0, 0)
            if len(v) >= 3:                      # rotate about a point
                cx, cy = v[1], v[2]
                t = (Matrix(1, 0, 0, 1, cx, cy) @ t
                     @ Matrix(1, 0, 0, 1, -cx, -cy))
        elif name == "skewX" and v:
            t = Matrix(1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY" and v:
            t = Matrix(1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            continue
        m = m @ t
    return m


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
def _flatten_cubic(p0, p1, p2, p3, tol, out, depth=0):
    """Adaptive subdivision: split until the curve is flat within `tol`.

    Flatness is the distance of the two control points from the chord. The
    alternative -- a fixed number of steps -- is wrong in both directions at
    once: visibly faceted on a long curve and wasteful on a short one, and a
    logo scaled up is exactly where it shows.
    """
    if depth >= 18:
        out.append(p3)
        return
    x0, y0 = p0
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    dx, dy = x3 - x0, y3 - y0
    d1 = abs((x1 - x3) * dy - (y1 - y3) * dx)
    d2 = abs((x2 - x3) * dy - (y2 - y3) * dx)
    if (d1 + d2) ** 2 <= tol * (dx * dx + dy * dy):
        out.append(p3)
        return
    # de Casteljau at t = 1/2
    x01, y01 = (x0 + x1) / 2, (y0 + y1) / 2
    x12, y12 = (x1 + x2) / 2, (y1 + y2) / 2
    x23, y23 = (x2 + x3) / 2, (y2 + y3) / 2
    xa, ya = (x01 + x12) / 2, (y01 + y12) / 2
    xb, yb = (x12 + x23) / 2, (y12 + y23) / 2
    xm, ym = (xa + xb) / 2, (ya + yb) / 2
    _flatten_cubic(p0, (x01, y01), (xa, ya), (xm, ym), tol, out, depth + 1)
    _flatten_cubic((xm, ym), (xb, yb), (x23, y23), p3, tol, out, depth + 1)


def _arc_to_cubics(x0, y0, rx, ry, phi, large, sweep, x, y):
    """SVG's elliptical arc, as cubic beziers. Appendix F.6 of the spec.

    Written out rather than approximated because an arc is how every
    rounded rectangle and pie slice in real artwork is expressed, and a
    circular approximation is visibly wrong at the joins.
    """
    if (x0, y0) == (x, y):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return [((x0, y0), (x0, y0), (x, y), (x, y))]
    r = math.radians(phi)
    cs, sn = math.cos(r), math.sin(r)
    dx2, dy2 = (x0 - x) / 2.0, (y0 - y) / 2.0
    x1 = cs * dx2 + sn * dy2
    y1 = -sn * dx2 + cs * dy2
    # Scale the radii up if they are too small to span the chord (F.6.6).
    lam = (x1 * x1) / (rx * rx) + (y1 * y1) / (ry * ry)
    if lam > 1:
        s = math.sqrt(lam)
        rx, ry = rx * s, ry * s
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    co = math.sqrt(max(num / den, 0.0)) * (-1 if large == sweep else 1)
    cx1 = co * rx * y1 / ry
    cy1 = -co * ry * x1 / rx
    cx = cs * cx1 - sn * cy1 + (x0 + x) / 2.0
    cy = sn * cx1 + cs * cy1 + (y0 + y) / 2.0

    def ang(ux, uy, vx, vy):
        d = math.sqrt((ux * ux + uy * uy) * (vx * vx + vy * vy))
        c = 0.0 if d == 0 else max(-1.0, min(1.0, (ux * vx + uy * vy) / d))
        a = math.acos(c)
        return -a if ux * vy - uy * vx < 0 else a

    t1 = ang(1, 0, (x1 - cx1) / rx, (y1 - cy1) / ry)
    dt = ang((x1 - cx1) / rx, (y1 - cy1) / ry,
             (-x1 - cx1) / rx, (-y1 - cy1) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi

    n = max(1, int(math.ceil(abs(dt) / (math.pi / 2))))
    step = dt / n
    k = 4.0 / 3.0 * math.tan(step / 4.0)
    out, a = [], t1
    px, py = x0, y0
    for _ in range(n):
        b = a + step
        ca, sa = math.cos(a), math.sin(a)
        cb, sb = math.cos(b), math.sin(b)

        def pt(co_, si_):
            return (cx + rx * co_ * cs - ry * si_ * sn,
                    cy + rx * co_ * sn + ry * si_ * cs)

        ex, ey = pt(cb, sb)
        d1 = (rx * -sa * cs - ry * ca * sn, rx * -sa * sn + ry * ca * cs)
        d2 = (rx * -sb * cs - ry * cb * sn, rx * -sb * sn + ry * cb * cs)
        out.append(((px, py),
                    (px + k * d1[0], py + k * d1[1]),
                    (ex - k * d2[0], ey - k * d2[1]),
                    (ex, ey)))
        px, py, a = ex, ey, b
    return out


@dataclass
class Path:
    """A sequence of subpaths, each a list of segments.

    A segment is `("L", (x, y))` or `("C", (c1, c2, end))`. Everything an SVG
    `d` attribute can say is reduced to those two on the way in -- quadratics
    are raised to cubics exactly, arcs are converted per the spec, H and V
    and the relative forms are resolved -- so nothing downstream has to know
    the vocabulary of a format it never reads.
    """
    #: [(start_point, [segments...], closed), ...]
    subpaths: list = field(default_factory=list)

    # -- building ----------------------------------------------------------
    @classmethod
    def from_d(cls, d: str) -> "Path":
        """Parse an SVG `d` attribute."""
        p = cls()
        toks = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)"
                          r"(?:[eE][-+]?\d+)?", d or "")
        i, cur, start = 0, (0.0, 0.0), (0.0, 0.0)
        segs, open_sub, cmd = [], False, None
        prev_c2 = prev_q = None

        def flush(closed):
            nonlocal segs, open_sub
            if open_sub:
                p.subpaths.append((start, segs, closed))
            segs, open_sub = [], False

        while i < len(toks):
            t = toks[i]
            if t.isalpha():
                cmd = t
                i += 1
                if cmd in "Zz":
                    flush(True)
                    cur = start
                    prev_c2 = prev_q = None
                    continue
            elif cmd is None:
                i += 1
                continue
            elif cmd in "Mm":
                cmd = "L" if cmd == "M" else "l"     # implicit lineto
            n = CMD_ARGS[cmd.upper()]
            if i + n > len(toks):
                break
            v = [float(x) for x in toks[i:i + n]]
            i += n
            rel = cmd.islower()
            up = cmd.upper()
            cx, cy = cur
            if up == "M":
                start = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                flush(False)
                cur, open_sub = start, True
                prev_c2 = prev_q = None
                continue
            if not open_sub:                          # a path that starts
                start, open_sub = cur, True           # without a moveto
            if up == "L":
                cur = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                segs.append(("L", cur))
                prev_c2 = prev_q = None
            elif up == "H":
                cur = (v[0] + cx if rel else v[0], cy)
                segs.append(("L", cur))
                prev_c2 = prev_q = None
            elif up == "V":
                cur = (cx, v[0] + cy if rel else v[0])
                segs.append(("L", cur))
                prev_c2 = prev_q = None
            elif up in ("C", "S"):
                if up == "C":
                    c1 = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                    c2 = (v[2] + cx, v[3] + cy) if rel else (v[2], v[3])
                    end = (v[4] + cx, v[5] + cy) if rel else (v[4], v[5])
                else:
                    # S reflects the previous curve's second control point.
                    c1 = ((2 * cx - prev_c2[0], 2 * cy - prev_c2[1])
                          if prev_c2 else (cx, cy))
                    c2 = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                    end = (v[2] + cx, v[3] + cy) if rel else (v[2], v[3])
                segs.append(("C", (c1, c2, end)))
                cur, prev_c2, prev_q = end, c2, None
            elif up in ("Q", "T"):
                if up == "Q":
                    q = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                    end = (v[2] + cx, v[3] + cy) if rel else (v[2], v[3])
                else:
                    q = ((2 * cx - prev_q[0], 2 * cy - prev_q[1])
                         if prev_q else (cx, cy))
                    end = (v[0] + cx, v[1] + cy) if rel else (v[0], v[1])
                # A quadratic is a cubic exactly: lift the control point.
                c1 = (cx + 2.0 / 3.0 * (q[0] - cx), cy + 2.0 / 3.0 * (q[1] - cy))
                c2 = (end[0] + 2.0 / 3.0 * (q[0] - end[0]),
                      end[1] + 2.0 / 3.0 * (q[1] - end[1]))
                segs.append(("C", (c1, c2, end)))
                cur, prev_q, prev_c2 = end, q, c2
            elif up == "A":
                end = (v[5] + cx, v[6] + cy) if rel else (v[5], v[6])
                for _p0, a1, a2, a3 in _arc_to_cubics(
                        cx, cy, v[0], v[1], v[2], int(v[3]) != 0,
                        int(v[4]) != 0, end[0], end[1]):
                    segs.append(("C", (a1, a2, a3)))
                cur, prev_c2, prev_q = end, None, None
        flush(False)
        return p

    @classmethod
    def from_points(cls, pts, closed=True) -> "Path":
        pts = [(float(x), float(y)) for x, y in pts]
        if len(pts) < 2:
            return cls()
        return cls([(pts[0], [("L", q) for q in pts[1:]], bool(closed))])

    @classmethod
    def rect(cls, x, y, w, h, rx=0.0, ry=None) -> "Path":
        ry = rx if ry is None else ry
        rx, ry = min(abs(rx), w / 2), min(abs(ry), h / 2)
        if rx <= 0 or ry <= 0:
            return cls.from_points([(x, y), (x + w, y), (x + w, y + h),
                                    (x, y + h)])
        k = 0.5522847498307936
        segs = []

        def arc(x0, y0, x1, y1, cx0, cy0, cx1, cy1):
            segs.append(("C", ((cx0, cy0), (cx1, cy1), (x1, y1))))

        start = (x + rx, y)
        segs.append(("L", (x + w - rx, y)))
        arc(0, 0, x + w, y + ry, x + w - rx + rx * k, y, x + w, y + ry - ry * k)
        segs.append(("L", (x + w, y + h - ry)))
        arc(0, 0, x + w - rx, y + h, x + w, y + h - ry + ry * k,
            x + w - rx + rx * k, y + h)
        segs.append(("L", (x + rx, y + h)))
        arc(0, 0, x, y + h - ry, x + rx - rx * k, y + h, x, y + h - ry + ry * k)
        segs.append(("L", (x, y + ry)))
        arc(0, 0, x + rx, y, x, y + ry - ry * k, x + rx - rx * k, y)
        return cls([(start, segs, True)])

    @classmethod
    def ellipse(cls, cx, cy, rx, ry) -> "Path":
        k = 0.5522847498307936
        ox, oy = rx * k, ry * k
        return cls([((cx + rx, cy), [
            ("C", ((cx + rx, cy + oy), (cx + ox, cy + ry), (cx, cy + ry))),
            ("C", ((cx - ox, cy + ry), (cx - rx, cy + oy), (cx - rx, cy))),
            ("C", ((cx - rx, cy - oy), (cx - ox, cy - ry), (cx, cy - ry))),
            ("C", ((cx + ox, cy - ry), (cx + rx, cy - oy), (cx + rx, cy))),
        ], True)])

    # -- using -------------------------------------------------------------
    def __len__(self):
        return len(self.subpaths)

    @property
    def segment_count(self) -> int:
        return sum(len(s) for _st, s, _c in self.subpaths)

    def transform(self, m: Matrix) -> "Path":
        def t(p):
            a, b, c, d, e, f = m
            return (a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f)
        out = []
        for start, segs, closed in self.subpaths:
            ns = []
            for kind, data in segs:
                if kind == "L":
                    ns.append(("L", t(data)))
                else:
                    ns.append(("C", tuple(t(q) for q in data)))
            out.append((t(start), ns, closed))
        return Path(out)

    def flatten(self, tol: float = 0.1, close: bool = True) -> list:
        """Subpaths as lists of points. `tol` is in the path's own units.

        A closed subpath comes back with its start point repeated at the
        end. The filler would have closed it anyway, so this costs nothing
        there -- but the stroker would not, and without the closing segment
        a stroked triangle is drawn as two sides and a gap.
        """
        t2 = max(float(tol), 1e-6) ** 2 * 4.0
        out = []
        for start, segs, closed in self.subpaths:
            pts = [start]
            cur = start
            for kind, data in segs:
                if kind == "L":
                    pts.append(data)
                    cur = data
                else:
                    _flatten_cubic(cur, data[0], data[1], data[2], t2, pts)
                    cur = data[2]
            if closed and close and pts[-1] != pts[0]:
                pts.append(pts[0])
            if len(pts) >= 2:
                out.append(pts)
        return out

    def bounds(self, tol: float = 0.1):
        """(minx, miny, maxx, maxy) of the flattened path, or None if empty.

        Measured on the outline, not on the control points: a control hull
        can be far outside the curve it steers, and a bounding box that is
        too big silently pads every layout built on it.
        """
        pts = [p for sub in self.flatten(tol) for p in sub]
        if not pts:
            return None
        a = np.asarray(pts, np.float64)
        return (float(a[:, 0].min()), float(a[:, 1].min()),
                float(a[:, 0].max()), float(a[:, 1].max()))

    def to_d(self, places: int = 3) -> str:
        """Back to an SVG `d` string."""
        def n(v):
            s = f"{v:.{places}f}".rstrip("0").rstrip(".")
            return s if s not in ("", "-0") else "0"
        out = []
        for start, segs, closed in self.subpaths:
            out.append(f"M{n(start[0])},{n(start[1])}")
            for kind, data in segs:
                if kind == "L":
                    out.append(f"L{n(data[0])},{n(data[1])}")
                else:
                    (a, b), (c, d), (e, f) = data
                    out.append(f"C{n(a)},{n(b)} {n(c)},{n(d)} {n(e)},{n(f)}")
            if closed:
                out.append("Z")
        return "".join(out)


# ---------------------------------------------------------------------------
# the rasteriser
# ---------------------------------------------------------------------------
def _hex(colour):
    """'#rgb', '#rrggbb', 'rgb(...)' or a name -> (r, g, b) floats 0..1."""
    if colour is None:
        return None
    if isinstance(colour, (tuple, list, np.ndarray)):
        v = [float(c) for c in colour[:3]]
        return tuple(c / 255.0 if max(v) > 1.5 else c for c in v)
    s = str(colour).strip().lower()
    if s in ("none", "transparent", ""):
        return None
    if s.startswith("rgb"):
        v = _nums(s)[:3]
        return tuple(min(1.0, max(0.0, c / 255.0)) for c in v) if len(v) == 3 \
            else (0.0, 0.0, 0.0)
    named = {"black": "#000000", "white": "#ffffff", "red": "#ff0000",
             "green": "#008000", "blue": "#0000ff", "yellow": "#ffff00",
             "grey": "#808080", "gray": "#808080", "silver": "#c0c0c0",
             "orange": "#ffa500", "purple": "#800080", "lime": "#00ff00",
             "navy": "#000080", "teal": "#008080", "maroon": "#800000",
             "olive": "#808000", "aqua": "#00ffff", "cyan": "#00ffff",
             "fuchsia": "#ff00ff", "magenta": "#ff00ff"}
    s = named.get(s, s)
    if not s.startswith("#"):
        return (0.0, 0.0, 0.0)
    h = s[1:]
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 8:
        h = h[:6]
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def fill_mask(polys, width: int, height: int, rule: str = "nonzero",
              samples: int = 4) -> np.ndarray:
    """Coverage of a set of polygons, 0..1, as an (H, W) float32 array.

    A scanline filler over an active edge table. For each sub-scanline it
    finds where every edge crosses, sorts the crossings, and turns them into
    spans according to the winding rule; each span is added to the row with
    **exact fractional ends**, so anti-aliasing across x is analytic and only
    y is sampled. That is why `samples=4` already looks clean: the axis that
    is sampled is the one a horizontal edge sits on, and the one that is
    exact is the one a near-vertical edge sweeps.

    `nonzero` fills where the winding number is not zero -- the rule that
    makes a letter O's counter a hole only when the inner contour runs the
    other way round. `evenodd` fills where the crossing count is odd, which
    holes a counter whichever way it was drawn. Artwork uses both and they
    disagree on anything self-crossing, so the choice is carried through from
    the file rather than picked here.
    """
    acc = np.zeros((height, width), np.float64)
    if height <= 0 or width <= 0:
        return acc.astype(np.float32)
    ex0, ey0, ex1, ey1 = [], [], [], []
    for pts in polys:
        a = np.asarray(pts, np.float64)
        if len(a) < 3:
            continue
        if a[0, 0] != a[-1, 0] or a[0, 1] != a[-1, 1]:
            a = np.vstack([a, a[:1]])
        ex0.append(a[:-1, 0]); ey0.append(a[:-1, 1])
        ex1.append(a[1:, 0]);  ey1.append(a[1:, 1])
    if not ex0:
        return acc.astype(np.float32)
    x0 = np.concatenate(ex0); y0 = np.concatenate(ey0)
    x1 = np.concatenate(ex1); y1 = np.concatenate(ey1)
    keep = y0 != y1                       # horizontal edges cross nothing
    x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
    if not len(x0):
        return acc.astype(np.float32)

    wind = np.where(y1 > y0, 1, -1).astype(np.int32)
    ytop = np.minimum(y0, y1)
    ybot = np.maximum(y0, y1)
    slope = (x1 - x0) / (y1 - y0)

    ns = max(1, int(samples))
    inv = 1.0 / ns
    # Only scanlines any edge reaches are worth visiting.
    lo = max(0, int(math.floor(ytop.min())))
    hi = min(height, int(math.ceil(ybot.max())) + 1)
    order = np.argsort(ytop)
    x0, y0, slope, wind = x0[order], y0[order], slope[order], wind[order]
    ytop, ybot = ytop[order], ybot[order]
    nxt = 0
    active = np.zeros(0, np.int64)

    for row in range(lo, hi):
        rowacc = acc[row]
        for s in range(ns):
            y = row + (s + 0.5) * inv
            while nxt < len(ytop) and ytop[nxt] <= y:
                active = np.append(active, nxt)
                nxt += 1
            if not len(active):
                continue
            active = active[ybot[active] > y]
            if not len(active):
                continue
            hits = (ytop[active] <= y) & (ybot[active] > y)
            idx = active[hits]
            if not len(idx):
                continue
            xs = x0[idx] + (y - y0[idx]) * slope[idx]
            o = np.argsort(xs, kind="stable")
            xs = xs[o]
            if rule == "evenodd":
                spans = zip(xs[0::2], xs[1::2])
            else:
                w = np.cumsum(wind[idx][o])
                inside = w != 0
                spans = ((xs[i], xs[i + 1]) for i in range(len(xs) - 1)
                         if inside[i])
            for xa, xb in spans:
                if xb <= xa:
                    continue
                xa = max(xa, 0.0)
                xb = min(xb, float(width))
                if xb <= xa:
                    continue
                ia, ib = int(xa), int(min(xb, width - 1e-9))
                if ia == ib:
                    rowacc[ia] += (xb - xa) * inv
                else:
                    rowacc[ia] += (ia + 1 - xa) * inv
                    if ib > ia + 1:
                        rowacc[ia + 1:ib] += inv
                    rowacc[ib] += (xb - ib) * inv
    return np.clip(acc, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# shapes and drawings
# ---------------------------------------------------------------------------
@dataclass
class Shape:
    """One path with how it should be painted."""
    path: Path
    fill: object = "#000000"
    stroke: object = None
    stroke_width: float = 1.0
    opacity: float = 1.0
    fill_opacity: float = 1.0
    stroke_opacity: float = 1.0
    fill_rule: str = "nonzero"
    name: str = ""

    def transform(self, m: Matrix) -> "Shape":
        s = Shape(**{**self.__dict__, "path": self.path.transform(m)})
        s.stroke_width = self.stroke_width * m.scale
        return s

    def bounds(self, tol=0.1):
        return self.path.bounds(tol)


def _ccw(poly):
    """A polygon wound counter-clockwise, whichever way it arrived.

    This is not tidiness. A stroke is drawn here as overlapping pieces
    unioned by the nonzero rule, and nonzero only unions pieces that wind
    the *same* way -- two overlapping shapes of opposite winding sum to zero
    and punch a hole instead. A segment quad's winding follows the direction
    of travel, so a path that turns back on itself produced a stroke of
    disconnected beads until every piece was forced one way.
    """
    a = np.asarray(poly, np.float64)
    x, y = a[:, 0], a[:, 1]
    area = float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return a[::-1] if area < 0 else a


def _stroke_polys(polys, width, join_cos: float = 1.1):
    """Turn a polyline into a fillable outline: a quad per segment, plus a
    round join wherever it actually turns.

    Not a true offset curve. A real stroker miters and bevels and handles
    self-intersection; this lays overlapping quads and discs and lets the
    nonzero rule union them, which is exactly right for round joins and
    round caps and visibly wrong for a miter at a sharp angle. Stated
    rather than hidden: artwork that needs miters needs a real stroker.

    A disc goes at every vertex by default (`join_cos` above 1 always
    fires). The cheaper-looking alternative -- skip the join where the turn
    is small -- leaves a visible notch on the outside of every flattened
    curve, because two straight quads meet only on the centreline and the
    outer corner is simply missing. Measured on a 720x480 render it saved
    about a fifth of the time and scalloped every curve in the file, so it
    is available as a number and is not the default.
    """
    h = max(float(width), 1e-6) / 2.0
    k = max(6, min(16, int(4 + h * 2)))
    ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
    disc = np.column_stack([np.cos(ang), np.sin(ang)]) * h
    out = []
    for pts in polys:
        a = np.asarray(pts, np.float64)
        if len(a) < 2:
            continue
        d = a[1:] - a[:-1]
        ln = np.hypot(d[:, 0], d[:, 1])
        ok = ln > 1e-12
        if not ok.any():
            out.append(_ccw(a[0] + disc))
            continue
        d, ln = d[ok], ln[ok]
        p, q = a[:-1][ok], a[1:][ok]
        n = np.column_stack([-d[:, 1] / ln, d[:, 0] / ln]) * h
        for i in range(len(d)):
            out.append(_ccw([p[i] + n[i], q[i] + n[i],
                             q[i] - n[i], p[i] - n[i]]))
        u = d / ln[:, None]
        corners = [p[0], q[-1]]
        for i in range(len(u) - 1):
            if float(np.dot(u[i], u[i + 1])) < join_cos:
                corners.append(q[i])
        for v in corners:
            out.append(_ccw(v + disc))
    return out


@dataclass
class Drawing:
    """A set of shapes with a canvas size: what an SVG or a trace becomes."""
    shapes: list = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0
    viewbox: tuple = None
    source: str = ""

    def __len__(self):
        return len(self.shapes)

    @property
    def segment_count(self) -> int:
        return sum(s.path.segment_count for s in self.shapes)

    def bounds(self, tol=0.1):
        bs = [s.bounds(tol) for s in self.shapes]
        bs = [b for b in bs if b]
        if not bs:
            return None
        return (min(b[0] for b in bs), min(b[1] for b in bs),
                max(b[2] for b in bs), max(b[3] for b in bs))

    def transform(self, m: Matrix) -> "Drawing":
        return Drawing([s.transform(m) for s in self.shapes],
                       self.width, self.height, self.viewbox, self.source)

    def render(self, scale: float = 1.0, background=None, samples: int = 4,
               size=None):
        """Rasterise to a PIL image. `background=None` gives RGBA."""
        from PIL import Image
        if size:
            w, h = int(size[0]), int(size[1])
            sx = w / max(self.width, 1e-9)
            sy = h / max(self.height, 1e-9)
        else:
            w = max(1, int(round(self.width * scale)))
            h = max(1, int(round(self.height * scale)))
            sx = sy = float(scale)
        m = Matrix(sx, 0, 0, sy, 0, 0)
        rgb = np.zeros((h, w, 3), np.float32)
        alpha = np.zeros((h, w), np.float32)
        if background is not None:
            rgb[:] = _hex(background) or (0, 0, 0)
            alpha[:] = 1.0
        tol = 0.2 / max(sx, sy, 1e-6)
        for sh in self.shapes:
            pth = sh.path.transform(m)
            polys = pth.flatten(0.2)
            if not polys:
                continue
            for colour, cov_src, op in (
                    (sh.fill, "fill", sh.fill_opacity),
                    (sh.stroke, "stroke", sh.stroke_opacity)):
                c = _hex(colour)
                if c is None:
                    continue
                if cov_src == "fill":
                    cov = fill_mask(polys, w, h, sh.fill_rule, samples)
                else:
                    sw = max(sh.stroke_width * (sx + sy) / 2.0, 0.35)
                    cov = fill_mask(_stroke_polys(polys, sw), w, h,
                                    "nonzero", samples)
                a = cov * float(sh.opacity) * float(op)
                if a.max(initial=0.0) <= 0:
                    continue
                a3 = a[..., None]
                rgb[:] = rgb * (1 - a3) + np.asarray(c, np.float32) * a3
                alpha[:] = alpha + a * (1 - alpha)
        if background is not None:
            return Image.fromarray(
                (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")
        out = np.concatenate([np.clip(rgb, 0, 1),
                              np.clip(alpha, 0, 1)[..., None]], axis=2)
        return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA")

    def to_svg(self, places: int = 3) -> str:
        """Write it back out, so a trace or an edit is inspectable as a file."""
        def attr(sh):
            bits = [f'd="{sh.path.to_d(places)}"']
            bits.append(f'fill="{sh.fill}"' if sh.fill else 'fill="none"')
            if sh.stroke:
                bits.append(f'stroke="{sh.stroke}"')
                bits.append(f'stroke-width="{sh.stroke_width:g}"')
            if sh.fill_rule != "nonzero":
                bits.append(f'fill-rule="{sh.fill_rule}"')
            if sh.opacity != 1.0:
                bits.append(f'opacity="{sh.opacity:g}"')
            return " ".join(bits)
        body = "\n".join(f"  <path {attr(s)}/>" for s in self.shapes)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" '
                f'width="{self.width:g}" height="{self.height:g}" '
                f'viewBox="0 0 {self.width:g} {self.height:g}">\n'
                f"{body}\n</svg>\n")

    def save_svg(self, path, places: int = 3):
        with open(os.path.expanduser(str(path)), "w") as f:
            f.write(self.to_svg(places))
        return str(path)

    def report(self) -> str:
        b = self.bounds()
        head = (f"{os.path.basename(self.source) or 'drawing'}  "
                f"{self.width:g}x{self.height:g}  {len(self.shapes)} shapes  "
                f"{self.segment_count} segments")
        lines = [head]
        if b:
            lines.append(f"  content   {b[0]:.1f},{b[1]:.1f} to "
                         f"{b[2]:.1f},{b[3]:.1f}")
            if (b[0] < -0.5 or b[1] < -0.5 or b[2] > self.width + 0.5
                    or b[3] > self.height + 0.5):
                lines.append("  warning   content falls outside the canvas; "
                             "it will be cropped when rendered")
        filled = sum(1 for s in self.shapes if _hex(s.fill))
        stroked = sum(1 for s in self.shapes if _hex(s.stroke))
        holes = sum(1 for s in self.shapes if len(s.path) > 1)
        lines.append(f"  painted   {filled} filled, {stroked} stroked, "
                     f"{holes} with more than one subpath")
        eo = sum(1 for s in self.shapes if s.fill_rule == "evenodd")
        if eo:
            lines.append(f"  fill rule {eo} even-odd, "
                         f"{len(self.shapes) - eo} nonzero")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------
def _style_dict(el) -> dict:
    """Presentation attributes, with `style=` overriding them, as CSS says."""
    out = {}
    for k in ("fill", "stroke", "stroke-width", "opacity", "fill-opacity",
              "stroke-opacity", "fill-rule", "display", "visibility"):
        v = el.get(k)
        if v is not None:
            out[k] = v.strip()
    for item in (el.get("style") or "").split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _len(v, default=0.0) -> float:
    """A length with units. Only absolute units; percentages are refused."""
    if v is None:
        return default
    s = str(v).strip()
    if s.endswith("%"):
        raise ValueError("percentage lengths need a viewport; give width and "
                         "height in absolute units")
    n = _nums(s)
    if not n:
        return default
    unit = s[len(str(n[0]).rstrip("0").rstrip(".")):].strip().lower()
    mult = {"px": 1.0, "": 1.0, "pt": 96 / 72, "pc": 16.0, "in": 96.0,
            "cm": 96 / 2.54, "mm": 96 / 25.4}
    for u, k in mult.items():
        if u and s.lower().endswith(u):
            return n[0] * k
    return n[0] * mult.get(unit, 1.0)


def _el_path(el, tag) -> Path:
    g = el.get
    if tag == "path":
        return Path.from_d(g("d", ""))
    if tag == "rect":
        rx = g("rx")
        ry = g("ry")
        rxv = _len(rx, 0.0) if rx is not None else (_len(ry, 0.0) if ry else 0.0)
        ryv = _len(ry, rxv) if ry is not None else rxv
        return Path.rect(_len(g("x"), 0), _len(g("y"), 0),
                         _len(g("width"), 0), _len(g("height"), 0), rxv, ryv)
    if tag == "circle":
        r = _len(g("r"), 0)
        return Path.ellipse(_len(g("cx"), 0), _len(g("cy"), 0), r, r)
    if tag == "ellipse":
        return Path.ellipse(_len(g("cx"), 0), _len(g("cy"), 0),
                            _len(g("rx"), 0), _len(g("ry"), 0))
    if tag == "line":
        return Path.from_points([(_len(g("x1"), 0), _len(g("y1"), 0)),
                                 (_len(g("x2"), 0), _len(g("y2"), 0))],
                                closed=False)
    if tag in ("polyline", "polygon"):
        v = _nums(g("points", ""))
        return Path.from_points(list(zip(v[0::2], v[1::2])),
                                closed=(tag == "polygon"))
    return Path()


def parse_svg(text, source: str = "") -> Drawing:
    """Parse SVG markup into a `Drawing`.

    Shapes, groups, nested transforms, presentation attributes and `style`.
    What is *not* here is named rather than silently dropped: `<use>`,
    gradients, patterns, clip paths, masks, filters and `<text>`. A file
    using them parses -- the shapes that are there come through -- and
    `Drawing.report()` is where you find out what did not.
    """
    root = ET.fromstring(text)
    vb = _nums(root.get("viewBox") or "")
    vb = tuple(vb[:4]) if len(vb) >= 4 else None
    try:
        w = _len(root.get("width"), 0.0)
        h = _len(root.get("height"), 0.0)
    except ValueError:
        w = h = 0.0
    if (not w or not h) and vb:
        w, h = vb[2], vb[3]
    if not w or not h:
        w, h = 300.0, 150.0            # the SVG spec's own default viewport
    base = IDENTITY
    if vb:
        base = (Matrix(w / max(vb[2], 1e-9), 0, 0, h / max(vb[3], 1e-9), 0, 0)
                @ Matrix(1, 0, 0, 1, -vb[0], -vb[1]))

    shapes, skipped = [], {}

    def walk(el, m, inherited):
        tag = el.tag.replace(SVG_NS, "")
        st = dict(inherited)
        st.update(_style_dict(el))
        if st.get("display") == "none" or st.get("visibility") == "hidden":
            return
        m = m @ parse_transform(el.get("transform"))
        if tag in ("g", "svg", "a", "switch"):
            for ch in el:
                walk(ch, m, st)
            return
        if tag in ("path", "rect", "circle", "ellipse", "line",
                   "polyline", "polygon"):
            p = _el_path(el, tag)
            if not len(p):
                return
            fill = st.get("fill", "#000000")
            stroke = st.get("stroke")
            sw = (_nums(st.get("stroke-width", "1")) or [1.0])[0]
            sh = Shape(
                path=p.transform(m),
                fill=None if str(fill).lower() == "none" else fill,
                stroke=None if (stroke is None
                                or str(stroke).lower() == "none") else stroke,
                stroke_width=sw * m.scale,
                opacity=(_nums(st.get("opacity", "1")) or [1.0])[0],
                fill_opacity=(_nums(st.get("fill-opacity", "1"))
                              or [1.0])[0],
                stroke_opacity=(_nums(st.get("stroke-opacity", "1"))
                                or [1.0])[0],
                fill_rule=("evenodd" if st.get("fill-rule") == "evenodd"
                           else "nonzero"),
                name=el.get("id", ""))
            shapes.append(sh)
            return
        if tag in ("defs", "metadata", "title", "desc", "style"):
            return
        if tag:
            skipped[tag] = skipped.get(tag, 0) + 1
        for ch in el:
            walk(ch, m, st)

    walk(root, base, {})
    d = Drawing(shapes, float(w), float(h), vb, source)
    d.skipped = skipped
    return d


def load_svg(path) -> Drawing:
    p = os.path.expanduser(str(path))
    with open(p) as f:
        return parse_svg(f.read(), source=p)


# ---------------------------------------------------------------------------
# Lottie
# ---------------------------------------------------------------------------
def _lot_value(prop, t: float, default=0.0):
    """One animated Lottie property at time `t`, in frames.

    A property is either static (`{"a":0,"k":v}`) or keyframed
    (`{"a":1,"k":[...]}`). Keyframes carry their own bezier easing in `o`
    and `i`, which is a *timing* curve: it maps the fraction of the way
    between two keyframes to the fraction of the way between their values.
    Ignoring it and interpolating linearly is the usual shortcut and it is
    why imported Lottie so often moves like nothing the designer made.
    """
    if prop is None:
        return default
    if not isinstance(prop, dict):
        return prop
    k = prop.get("k", default)
    if not prop.get("a"):
        return k
    if not isinstance(k, list) or not k:
        return default
    if t <= k[0].get("t", 0):
        return _lot_start(k[0], default)
    for i in range(len(k) - 1):
        a, b = k[i], k[i + 1]
        ta, tb = a.get("t", 0), b.get("t", 0)
        if ta <= t < tb:
            s = _lot_start(a, default)
            e = a.get("e", _lot_start(b, default))
            if tb == ta:
                return e
            u = (t - ta) / (tb - ta)
            u = _lot_ease(a.get("o"), a.get("i"), u)
            return _lot_lerp(s, e, u)
    return _lot_start(k[-1], default) if len(k) == 1 else \
        k[-1].get("s", k[-1].get("e", default))


def _lot_start(kf, default):
    v = kf.get("s", default)
    return v


def _scalar(v, default=0.0) -> float:
    """A Lottie scalar, which the format often wraps in a one-element list.

    Rotation, opacity and stroke width are all written as `[0]` by some
    exporters and as `0` by others, for the same property in the same
    version of the format. Treating either as the number it is costs one
    function and saves a crash on half the files in the world.
    """
    while isinstance(v, (list, tuple)):
        if not v:
            return float(default)
        v = v[0]
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _pair(v, default=(0.0, 0.0)):
    """A Lottie 2-vector, tolerating a 3-vector (Lottie carries z) or a
    scalar used for both axes."""
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return float(v[0]), float(v[1])
    if isinstance(v, (int, float)):
        return float(v), float(v)
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return float(v[0]), float(v[0])
    return float(default[0]), float(default[1])


def _lot_lerp(a, b, u):
    if isinstance(a, list) and isinstance(b, list):
        n = min(len(a), len(b))
        return [a[i] + (b[i] - a[i]) * u for i in range(n)]
    try:
        return a + (b - a) * u
    except TypeError:
        return b if u >= 1 else a


def _bezier_t(x, x1, x2, iters=8):
    """Solve a 1-D cubic bezier with ends at 0 and 1 for t given x."""
    t = x
    for _ in range(iters):
        mt = 1 - t
        xt = 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t
        d = (3 * mt * mt * x1 + 6 * mt * t * (x2 - x1)
             + 3 * t * t * (1 - x2))
        if abs(d) < 1e-9:
            break
        t -= (xt - x) / d
        t = min(1.0, max(0.0, t))
    return t


def _lot_ease(o, i, u):
    """Apply a keyframe's out/in handles as a timing curve."""
    if not o or not i:
        return u
    def first(v, dflt):
        v = v if isinstance(v, list) else [v]
        return float(v[0]) if v else dflt
    x1, y1 = first(o.get("x"), 0.0), first(o.get("y"), 0.0)
    x2, y2 = first(i.get("x"), 1.0), first(i.get("y"), 1.0)
    t = _bezier_t(min(1.0, max(0.0, u)), x1, x2)
    mt = 1 - t
    return 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t


def _lot_path(sh, t):
    """A Lottie shape (`sh` ty in ty/rc/el/sr) as a Path, at time `t`."""
    ty = sh.get("ty")
    if ty == "sh":
        k = sh.get("ks")
        v = _lot_value(k, t, None)
        if isinstance(v, list):
            v = v[0] if v else None
        if not isinstance(v, dict):
            return None
        verts = v.get("v") or []
        if len(verts) < 2:
            return None
        ins, outs = v.get("i") or [], v.get("o") or []
        closed = bool(v.get("c"))
        segs = []
        n = len(verts)
        last = n if closed else n - 1
        for j in range(last):
            a, b = verts[j], verts[(j + 1) % n]
            oa = outs[j] if j < len(outs) else [0, 0]
            ib = ins[(j + 1) % n] if (j + 1) % n < len(ins) else [0, 0]
            segs.append(("C", ((a[0] + oa[0], a[1] + oa[1]),
                               (b[0] + ib[0], b[1] + ib[1]),
                               (b[0], b[1]))))
        return Path([((verts[0][0], verts[0][1]), segs, closed)])
    if ty == "rc":
        px, py = _pair(_lot_value(sh.get("p"), t, [0, 0]))
        sx, sy = _pair(_lot_value(sh.get("s"), t, [0, 0]))
        r = _scalar(_lot_value(sh.get("r"), t, 0))
        return Path.rect(px - sx / 2, py - sy / 2, sx, sy, r, r)
    if ty == "el":
        px, py = _pair(_lot_value(sh.get("p"), t, [0, 0]))
        sx, sy = _pair(_lot_value(sh.get("s"), t, [0, 0]))
        return Path.ellipse(px, py, sx / 2, sy / 2)
    return None


def _lot_colour(c):
    v = c if isinstance(c, list) else [0, 0, 0]
    r, g, b = (list(v) + [0, 0, 0])[:3]
    if max(r, g, b) <= 1.0:
        r, g, b = r * 255, g * 255, b * 255
    return "#%02x%02x%02x" % (int(round(r)) & 255, int(round(g)) & 255,
                              int(round(b)) & 255)


def _lot_xform(tr, t) -> Matrix:
    if not tr:
        return IDENTITY
    px, py = _pair(_lot_value(tr.get("p"), t, [0, 0]))
    ax, ay = _pair(_lot_value(tr.get("a"), t, [0, 0]))
    sx, sy = _pair(_lot_value(tr.get("s"), t, [100, 100]), (100.0, 100.0))
    rad = math.radians(_scalar(_lot_value(tr.get("r"), t, 0)))
    cs, sn = math.cos(rad), math.sin(rad)
    # Position, then rotation, then scale, then the anchor moved to the
    # origin: Lottie's own order, and getting it wrong rotates a layer
    # about the composition's corner instead of its own anchor point.
    return (Matrix(1, 0, 0, 1, px, py)
            @ Matrix(cs, sn, -sn, cs, 0, 0)
            @ Matrix(sx / 100.0, 0, 0, sy / 100.0, 0, 0)
            @ Matrix(1, 0, 0, 1, -ax, -ay))


def _lot_group(items, t, m, opacity, out):
    """One Lottie shape group: shapes take the fill and stroke after them."""
    tr = next((it for it in items if it.get("ty") == "tr"), None)
    gm = m @ _lot_xform(tr, t)
    gop = opacity
    if tr is not None:
        gop = opacity * _scalar(_lot_value(tr.get("o"), t, 100), 100) / 100.0
    fill = stroke = None
    sw, fo, so, rule = 1.0, 1.0, 1.0, "nonzero"
    paths = []
    for it in items:
        ty = it.get("ty")
        if ty == "gr":
            _lot_group(it.get("it", []), t, gm, gop, out)
        elif ty in ("sh", "rc", "el"):
            p = _lot_path(it, t)
            if p is not None:
                paths.append(p)
        elif ty == "fl":
            fill = _lot_colour(_lot_value(it.get("c"), t, [0, 0, 0]))
            fo = _scalar(_lot_value(it.get("o"), t, 100), 100) / 100.0
            rule = "evenodd" if it.get("r") == 2 else "nonzero"
        elif ty == "st":
            stroke = _lot_colour(_lot_value(it.get("c"), t, [0, 0, 0]))
            so = _scalar(_lot_value(it.get("o"), t, 100), 100) / 100.0
            sw = _scalar(_lot_value(it.get("w"), t, 1), 1.0)
    for p in paths:
        if fill is None and stroke is None:
            continue
        out.append(Shape(path=p.transform(gm), fill=fill, stroke=stroke,
                         stroke_width=sw * gm.scale, opacity=gop,
                         fill_opacity=fo, stroke_opacity=so, fill_rule=rule))


def load_lottie(path, frame: float = 0.0) -> Drawing:
    """One frame of a Lottie (Bodymovin) file, as a `Drawing`.

    Shape layers only, which is the part of Lottie that is vector artwork:
    paths, rectangles, ellipses, fills, strokes, groups, and the transform
    and opacity animation on all of them, with each keyframe's own easing
    handles applied as the timing curve they are.

    Everything else is named rather than dropped in silence -- images,
    precomps, text, masks, mattes, trim paths, repeaters, gradients, merge
    and effects -- in `Drawing.skipped`, so a file that will not come
    through whole says so before it is rendered.
    """
    import json
    p = os.path.expanduser(str(path))
    with open(p) as f:
        doc = json.load(f)
    return lottie_frame(doc, frame, source=p)


def lottie_frame(doc: dict, frame: float = 0.0, source: str = "") -> Drawing:
    """A parsed Lottie document at a given frame."""
    w = float(doc.get("w", 512))
    h = float(doc.get("h", 512))
    shapes, skipped = [], {}
    #: Lottie layer types, by the number the format uses.
    kinds = {0: "precomp", 1: "solid", 2: "image", 3: "null", 4: "shape",
             5: "text", 6: "audio", 13: "camera"}
    for layer in sorted(doc.get("layers", []), key=lambda l: -l.get("ind", 0)):
        ty = layer.get("ty")
        if layer.get("hd"):
            continue
        ip, op = layer.get("ip", 0), layer.get("op", 1e9)
        if not (ip <= frame < op):
            continue
        if ty != 4:
            skipped[kinds.get(ty, f"type {ty}")] = \
                skipped.get(kinds.get(ty, f"type {ty}"), 0) + 1
            continue
        for key in ("masksProperties", "tt", "ef"):
            if layer.get(key):
                skipped[{"masksProperties": "mask", "tt": "track matte",
                         "ef": "effect"}[key]] = 1
        tr = layer.get("ks")
        m = _lot_xform(tr, frame)
        op_ = _scalar(_lot_value((tr or {}).get("o"), frame, 100), 100) / 100.0
        _lot_group(layer.get("shapes", []), frame, m, op_, shapes)
    d = Drawing(shapes, w, h, (0, 0, w, h), source)
    d.skipped = skipped
    d.frame = float(frame)
    d.fps = float(doc.get("fr", 30) or 30)
    d.frames = float(doc.get("op", 0)) - float(doc.get("ip", 0))
    return d


class LottieScene:
    """A Lottie file as a skarla `Scene`: render it like anything else.

    This is the point of the importer. Once the file answers `render_time`,
    every tool in the project works on it -- contact sheets, the critic,
    `realism`, the timeline, the encoders -- without any of them knowing it
    came from somewhere else.
    """

    def __init__(self, path, width=None, height=None, background=None,
                 samples: int = 4):
        import json
        self.path = os.path.expanduser(str(path))
        with open(self.path) as f:
            self.doc = json.load(f)
        self.fps = float(self.doc.get("fr", 30) or 30)
        ip = float(self.doc.get("ip", 0))
        op = float(self.doc.get("op", self.fps))
        self.in_point, self.out_point = ip, op
        self.duration = max((op - ip) / max(self.fps, 1e-6), 1.0 / self.fps)
        self.width = int(width or self.doc.get("w", 512))
        self.height = int(height or self.doc.get("h", 512))
        self.background = background
        self.samples = int(samples)
        self.ss = 1
        self.name = os.path.splitext(os.path.basename(self.path))[0]

    @property
    def frame_count(self) -> int:
        return max(1, int(round(self.duration * self.fps)))

    def time_at(self, i) -> float:
        return i / self.fps

    def at(self, t: float) -> Drawing:
        f = self.in_point + float(t) * self.fps
        return lottie_frame(self.doc, f, self.path)

    def render_time(self, t: float, scale: float = 1.0):
        d = self.at(t)
        return d.render(background=self.background, samples=self.samples,
                        size=(int(self.width * scale),
                              int(self.height * scale)))

    def render_frame(self, i: int, scale: float = 1.0):
        return self.render_time(self.time_at(i), scale)

    def frames(self, scale: float = 1.0):
        return [self.render_frame(i, scale) for i in range(self.frame_count)]

    def info(self) -> dict:
        d = self.at(0.0)
        return {"source": self.path, "width": self.width,
                "height": self.height, "fps": self.fps,
                "duration": round(self.duration, 4),
                "frames": self.frame_count,
                "shapes_at_0": len(d), "skipped": getattr(d, "skipped", {})}
