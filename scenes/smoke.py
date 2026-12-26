# SPDX-License-Identifier: AGPL-3.0-or-later
"""A smoke test with everything on: motion, depth, type, and a soundtrack.

Written to be a fair end-to-end exercise rather than a pretty picture --
parallax layers at different speeds, an eased camera push, a particle
field, and text whose timing has to line up with the audio built beside
it in `smoke_audio.py`.
"""
import math

from skarla import Scene, ease

scene = Scene(854, 480, fps=24, duration=6.0, bg="#070a12", name="smoke")

W, H = 854, 480
STARS = [((i * 97) % W, (i * 149) % 300, 0.4 + ((i * 37) % 100) / 120.0,
          1 + (i % 3)) for i in range(140)]
HILLS = [(260, "#101828", 0.25), (320, "#16213a", 0.5), (386, "#1d2b4d", 1.0)]


def push(t):
    """An eased camera push that settles, rather than easing forever."""
    return 1.0 + 0.10 * ease.out_cubic(min(t / 4.0, 1.0))


@scene.draw
def draw(c, t, f):
    k = push(t)
    c.gradient("#0b1022", "#04060d", angle=90)

    # Stars, parallaxing slowly and twinkling on their own phase.
    for i, (x, y, depth, r) in enumerate(STARS):
        tw = 0.55 + 0.45 * math.sin(t * 1.7 + i * 0.9)
        sx = (x - t * 6.0 * depth) % W
        c.circle(sx, y * k - (k - 1) * 90, r * depth * tw,
                 fill=f"#cdd9ff{int(120 + 110 * tw * depth):02x}")

    # Ridges: the far one barely moves, the near one slides.
    for base, col, depth in HILLS:
        shift = -t * 14.0 * depth
        pts = []
        for px in range(-40, W + 60, 20):
            wob = (math.sin((px - shift) * 0.011) * 22 * depth
                   + math.sin((px - shift) * 0.027 + 1.3) * 9 * depth)
            pts.append((px, base + wob))
        pts += [(W + 60, H), (-40, H)]
        c.polygon(pts, fill=col)

    # The subject: a disc that crosses, grows, and casts onto the ridge.
    prog = ease.in_out_cubic(min(t / 5.2, 1.0))
    x = 90 + prog * (W - 190)
    y = 210 - 44 * math.sin(prog * math.pi)
    r = 20 + 12 * prog
    c.ellipse(x, 384, r * 1.5, r * 0.28, fill="#00000066")
    for g in range(5, 0, -1):
        c.circle(x, y, r + g * 5, fill=f"#ff8a3d{18 - g * 3:02x}")
    c.circle(x, y, r, fill="#ff8a3d")
    c.circle(x - r * 0.3, y - r * 0.33, r * 0.3, fill="#ffe0c2aa")

    # Type, timed to the two audio accents at 0.4 s and 3.0 s.
    if t > 0.4:
        a = int(min(1.0, (t - 0.4) / 0.6) * 235)
        c.text(40, 40, "SKARLA", size=42, family="sans", fill=f"#eef3ff{a:02x}")
    if t > 3.0:
        a = int(min(1.0, (t - 3.0) / 0.7) * 170)
        c.text(42, 92, "frames and sound, written as code",
               size=15, family="sans", fill=f"#8fa3c8{a:02x}")
    c.text(12, H - 22, f"t={t:5.2f}s   f={f:3d}   camera x{k:.3f}",
           size=11, family="mono", fill="#43506b")
