# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integrated physics instead of keyframes -- still a pure function of t.

State is recomputed from t=0 each frame, so frames stay independent and any
frame can be rendered alone. That is the property that makes everything else
(scrubbing, contact sheets, partial re-renders) cheap.
"""
from skarla import Scene

scene = Scene(640, 360, fps=60, duration=5.0, bg="#0e1118", name="bounce")

G, REST, FLOOR, N = 1400.0, 0.72, 330.0, 5
BALLS = [(80 + i * 120, 40 + i * 18, 150 + i * 40, 14 + i * 3,
          ["#ff6b4a", "#ffd166", "#5ec8f2", "#8ce99a", "#c792ea"][i]) for i in range(N)]


def simulate(x0, y0, vx, r, t, dt=1 / 240):
    """Fixed-step integration from 0 to t. Deterministic for a given t."""
    x, y, vy = x0, y0, 0.0
    steps = int(t / dt)
    for _ in range(steps):
        vy += G * dt
        x += vx * dt
        y += vy * dt
        if y + r > FLOOR:
            y = FLOOR - r
            vy = -vy * REST
        if x - r < 0:
            x = r; vx = -vx
        if x + r > 640:
            x = 640 - r; vx = -vx
    return x, y


@scene.draw
def draw(c, t, f):
    c.gradient("#161b26", "#0a0d14", angle=90)
    c.rect(0, FLOOR, 640, 2, fill="#2a3346")
    c.rect(0, FLOOR + 2, 640, 30, fill="#11151e")

    for (x0, y0, vx, r, col) in BALLS:
        x, y = simulate(x0, y0, vx, r, t)
        sq = min(1.0, (FLOOR - r - y) / 40)
        c.ellipse(x, FLOOR + 4, r * (1.1 - sq * 0.5), r * 0.2, fill="#00000070")
        c.circle(x, y, r, fill=col)
        c.circle(x - r * 0.3, y - r * 0.35, r * 0.28, fill="#ffffff55")

    c.text(12, 12, f"5 balls · 240Hz integration · t={t:.3f}s", size=12,
           family="mono", fill="#5a6678")
