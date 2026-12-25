# SPDX-License-Identifier: AGPL-3.0-or-later
"""Color parsing -> (r,g,b,a) tuples in 0..255."""
from PIL import ImageColor

Color = tuple

def parse(c, default_alpha=255):
    """Accept '#rgb', '#rrggbb', '#rrggbbaa', 'red', (r,g,b), (r,g,b,a), int gray."""
    if c is None:
        return (0, 0, 0, 0)
    if isinstance(c, (int, float)):
        v = int(c)
        return (v, v, v, default_alpha)
    if isinstance(c, (tuple, list)):
        if len(c) == 3:
            return (int(c[0]), int(c[1]), int(c[2]), default_alpha)
        if len(c) == 4:
            return (int(c[0]), int(c[1]), int(c[2]), int(c[3]))
        raise ValueError(f"bad color tuple {c!r}")
    s = str(c).strip()
    if s.startswith("#") and len(s) == 9:
        return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16), int(s[7:9], 16))
    rgb = ImageColor.getrgb(s)
    if len(rgb) == 4:
        return rgb
    return (rgb[0], rgb[1], rgb[2], default_alpha)

def with_alpha(c, a):
    r, g, b, _ = parse(c)
    return (r, g, b, max(0, min(255, int(a))))

def mix(a, b, u):
    """Linear blend between two colors, u in 0..1."""
    ar, ag, ab, aa = parse(a); br, bg, bb, ba = parse(b)
    u = max(0.0, min(1.0, float(u)))
    return (int(ar + (br - ar) * u), int(ag + (bg - ag) * u),
            int(ab + (bb - ab) * u), int(aa + (ba - aa) * u))

def hsl(h, s=1.0, l=0.5, a=255):
    """h in turns (0..1), s/l in 0..1 -> rgba."""
    h = h % 1.0
    c = (1 - abs(2 * l - 1)) * s
    x = c * (1 - abs((h * 6) % 2 - 1))
    m = l - c / 2
    seg = int(h * 6) % 6
    r, g, b = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][seg]
    return (int((r + m) * 255), int((g + m) * 255), int((b + m) * 255), int(a))
