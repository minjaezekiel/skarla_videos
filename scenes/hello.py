# SPDX-License-Identifier: AGPL-3.0-or-later
"""Smallest useful scene. Run:  python -m skarla preview scenes/hello.py"""
from skarla import Scene, keys, osc

scene = Scene(640, 360, fps=24, duration=3.0, bg="#0b0e14", name="hello")


@scene.draw
def draw(c, t, f):
    c.gradient("#18243a", "#0a0d14", angle=90)

    # A ball that travels, eases, and squashes on contact.
    x = keys(t, [(0.0, 90), (1.2, 550), (2.4, 90)], ease="in_out_cubic")
    y = 230 - abs(osc(t, period=0.6, lo=-60, hi=60))
    squash = 1.0 + 0.25 * max(0.0, (y - 215) / 60)
    c.ellipse(x, y, 26 / squash, 26 * squash, fill="#ff6b4a")

    # Ground and its shadow, which tightens as the ball lands.
    c.rect(0, 258, 640, 2, fill="#2a3346")
    sw = 30 - (230 - y) * 0.25
    c.ellipse(x, 262, max(6, sw), max(2, sw * 0.18), fill="#000000a0")

    c.text(320, 310, "frame = f(t)", size=22, family="mono", fill="#5ec8f2", anchor="mm")
    c.text(320, 335, f"t = {t:5.3f}s   frame {f}", size=12, family="mono",
           fill="#5a6678", anchor="mm")
