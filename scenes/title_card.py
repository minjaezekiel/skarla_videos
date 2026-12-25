# SPDX-License-Identifier: AGPL-3.0-or-later
"""A real motion-graphics shot: staggered text, wipe, underline, bloom.

This is the kind of thing a diffusion model is bad at and code is exact at --
typography that lands on the right frame, every time.
"""
from skarla import Scene, keys, tween, stagger
from skarla.color import hsl

scene = Scene(854, 480, fps=30, duration=4.0, bg="#07090f", name="title-card")

WORDS = ["WRITE", "THE", "BYTES"]


@scene.draw
def draw(c, t, f):
    c.gradient("#121a2b", "#07090f", angle=90)

    # Slow drifting rule lines for depth.
    for i in range(14):
        y = (i * 42 + t * 14) % 520 - 20
        c.rect(0, y, 854, 1, fill=(30, 38, 54, 110))

    # Headline: each word rises and fades in on its own offset.
    base_y = 196
    for i, w in enumerate(WORDS):
        u = stagger(i, len(WORDS), t - 0.25, dur=0.85, overlap=0.55, ease="out_cubic")
        if u <= 0:
            continue
        dy = (1 - u) * 34
        alpha = int(255 * u)
        c.text(100, base_y + i * 62 - dy, w, size=58, family="sans-bold",
               fill=(235, 242, 252, alpha), anchor="ls")

    # Accent underline wipes out after the words land.
    w_len = tween(t, 1.35, 2.1, 0, 300, ease="out_quart")
    if w_len > 0:
        c.rect(100, base_y + 2 * 62 + 30, w_len, 4, fill="#ff6b4a")

    # Subtitle fades up last, then holds.
    sa = tween(t, 1.9, 2.5, 0.0, 1.0, ease="out_sine")
    if sa > 0:
        c.text(100, base_y + 2 * 62 + 66, "procedural video · deterministic · verifiable",
               size=16, family="mono", fill=(140, 154, 176, int(255 * sa)), anchor="ls")

    # Rotating hue ring on the right as a motion anchor.
    cx, cy, r = 690, 240, 96
    for k in range(48):
        a = k / 48
        hue = (a + t * 0.12) % 1.0
        seg = tween(t, 0.4, 2.6, 0.0, 1.0, ease="out_cubic")
        if a > seg:
            break
        import math
        ang = a * 2 * math.pi - math.pi / 2
        x0 = cx + math.cos(ang) * r
        y0 = cy + math.sin(ang) * r
        c.circle(x0, y0, 4.5, fill=hsl(hue, 0.7, 0.62))

    c.glow(radius=10, strength=0.45)
