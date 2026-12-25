# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stylised landscape with depth -- the 'anime shot' case, done procedurally.

Not a diffusion model: no texture synthesis, no hallucinated detail. What it is
instead is exact -- the camera speed, the layer offsets and the light are
numbers you set, so the shot is identical on every render and editable by hand.
"""
import math
from skarla import Scene, osc, tween
from skarla.color import mix

scene = Scene(854, 480, fps=24, duration=6.0, bg="#1a1326", name="parallax")

HORIZON = 300


def ridge(c, y, amp, freq, offset, fill, seed=0.0):
    """One mountain layer as a filled polygon sampled from layered sines."""
    pts = [(-20, 520)]
    for x in range(-20, 880, 10):
        h = (math.sin((x + offset) * freq + seed) * amp
             + math.sin((x + offset) * freq * 2.3 + seed * 1.7) * amp * 0.35)
        pts.append((x, y + h))
    pts.append((880, 520))
    c.polygon(pts, fill=fill)


@scene.draw
def draw(c, t, f):
    # Sky: a dusk ramp that cools slightly over the shot.
    k = tween(t, 0, 6, 0.0, 0.35, ease="in_out_sine")
    c.gradient(mix("#f0896a", "#6b5a8f", k), mix("#2b1f3d", "#141026", k),
               angle=90, h=HORIZON + 60)

    # Sun sinking toward the ridge line.
    sy = tween(t, 0, 6, 196, 268, ease="linear")
    c.radial(300, sy, 110, (255, 190, 140, 70), (255, 190, 140, 0))
    c.circle(300, sy, 34, fill=mix("#ffd9a0", "#ff9d6b", k))

    # Drifting cloud bands.
    for i, (y, sp, al) in enumerate([(150, 7, 46), (186, 12, 36), (120, 4, 30)]):
        x = (-200 + t * sp * 6) % 1200 - 200
        for j in range(3):
            c.ellipse(x + j * 140, y + math.sin(t * 0.5 + j) * 3,
                      90 - j * 12, 13 - j * 2, fill=(255, 225, 205, al))

    # Three ridge layers at different parallax rates -- the depth cue.
    ridge(c, HORIZON - 36, 30, 0.012, t * 10,  mix("#4b3a63", "#2e2340", k), seed=0.0)
    ridge(c, HORIZON + 6,  40, 0.009, t * 26,  mix("#352a4c", "#1f1830", k), seed=2.1)
    ridge(c, HORIZON + 58, 52, 0.007, t * 58,  mix("#231b33", "#15101f", k), seed=4.4)

    # Foreground: a dark bank with grass blades, scrolling fastest of all.
    c.polygon([(-20, 520), (-20, 452), *[
        (x, 452 + math.sin(x * 0.03 - t * 2.0) * 7) for x in range(-20, 880, 16)
    ], (880, 520)], fill="#0e0a16")
    for i in range(130):
        x = (i * 7.3 - t * 170) % 920 - 30
        hgt = 16 + (i * 37 % 46)            # wide height spread, not a comb
        lean = ((i * 53) % 11 - 5) * 0.9    # each blade has its own lean
        sway = math.sin(t * 2.4 + i * 0.7) * (2 + hgt * 0.06)
        tipx = x + lean + sway
        base = 470 + math.sin(x * 0.03 - t * 2.0) * 7
        c.line([(x, base + 14), (x + lean * 0.4, base - hgt * 0.5),
                (tipx, base - hgt)],
               stroke="#120d1c" if i % 3 else "#1b1428", width=2 if hgt > 40 else 1)

    # A lantern that bobs -- a moving light to read the parallax against.
    lx = 640 + osc(t, period=3.2, lo=-12, hi=12)
    ly = 360 + osc(t, period=1.6, lo=-5, hi=5)
    c.radial(lx, ly, 52, (255, 196, 110, 90), (255, 196, 110, 0))
    c.circle(lx, ly, 6, fill="#ffdfa8")
    c.line([(lx, ly - 6), (lx - 2, ly - 38)], stroke="#1a1326", width=2)

    c.glow(radius=14, strength=0.5)
