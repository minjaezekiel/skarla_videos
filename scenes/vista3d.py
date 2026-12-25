# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shaded 3D with procedural texture and a cinematic post chain.

Built to answer a measurement, not a mood: against studio CGI a flat vector
frame was ~10x short on colour depth and ~5x short on edge detail. Per-pixel
shading supplies the gradation, fBm texture supplies the detail, and the post
chain supplies the lens and sensor behaviour that makes it read as photographed
rather than plotted.
"""
import numpy as np
from skarla import Scene, three as T, post, noise, osc, tween

W, H = 640, 360
scene = Scene(W, H, fps=24, duration=6.0, bg="#0a0d14", name="vista3d")


# ---- procedural materials ---------------------------------------------------
def rock_texture(p, n):
    """Strata plus grit. Steeper faces get darker and rougher."""
    base = noise.fbm(p[:, 0] * 0.35, p[:, 1] * 0.9, p[:, 2] * 0.35, octaves=5, seed=3)
    strata = 0.5 + 0.5 * np.sin(p[:, 1] * 3.1 + base * 4.0)
    grit = noise.fbm(p[:, 0] * 7.0, p[:, 1] * 7.0, p[:, 2] * 7.0, octaves=3, seed=9)
    slope = np.clip(1.0 - n[:, 1], 0, 1)
    v = (0.55 + 0.5 * base) * (0.8 + 0.3 * strata) * (0.85 + 0.3 * grit)
    v = v * (1.0 - 0.35 * slope)
    warm = np.stack([v * 1.08, v * 0.92, v * 0.78], 1)
    return warm


def moss_texture(p, n):
    m = noise.fbm(p[:, 0] * 1.6, p[:, 1] * 1.6, p[:, 2] * 1.6, octaves=4, seed=21)
    up = np.clip(n[:, 1], 0, 1) ** 2
    green = np.stack([0.45 + 0.3 * m, 0.75 + 0.3 * m, 0.38 + 0.25 * m], 1)
    rock = rock_texture(p, n)
    w = (up * (0.35 + 0.65 * m))[:, None]
    return rock * (1 - w) + green * w


def metal_texture(p, n):
    brush = 0.5 + 0.5 * np.sin(p[:, 0] * 90.0 + noise.fbm(p[:, 0]*4, p[:, 1]*4, p[:, 2]*4, 3, seed=5) * 6)
    v = 0.72 + 0.28 * brush
    return np.stack([v, v * 1.01, v * 1.05], 1)


def height(x, z):
    h = noise.fbm(x * 0.14, z * 0.14, octaves=6, seed=1) * 5.2
    ridge = noise.ridged(x * 0.07, z * 0.07, octaves=4, seed=4) * 3.4
    bowl = -np.exp(-((x ** 2 + z ** 2) / 95.0)) * 3.0
    return h + ridge + bowl - 4.0


TERRAIN = T.terrain(90, 90, 150, 150, height_fn=height)
ROCKS = [(T.uv_sphere(1.0, 20, 12),
          T.translation(float(x), float(height(np.array([x]), np.array([z]))[0] + 0.45), float(z))
          @ T.euler(rx=i * 31, ry=i * 57) @ T.scaling(0.5 + (i % 4) * 0.26,
                                                      0.38 + (i % 3) * 0.2,
                                                      0.5 + (i % 5) * 0.2))
         for i, (x, z) in enumerate([(-7.5, 2.0), (6.2, -3.5), (2.5, 5.5), (-3.0, -6.0),
                                     (9.0, 4.0), (-10.5, -2.5), (0.5, -9.0)])]


@scene.draw
def draw(c, t, f):
    # Slow orbit -- the camera move is what sells the depth.
    ang = -0.55 + t * 0.075
    rad = 23.5 - t * 0.5
    eye = (np.sin(ang) * rad, 7.4 + osc(t, 9.0, -0.5, 0.9), np.cos(ang) * rad)

    st = T.Stage(
        camera=T.Camera(position=eye, target=(0, 0.6, 0), fov=40, near=0.12, far=260),
        ambient="#5b74a8", ground="#22160f", ambient_strength=0.52,
        background=None, fog=("#b08a7a", 30.0, 95.0))

    # Key (low sun), fill (sky), and a cool back-rim to separate the ridges.
    sun = tween(t, 0, 6, -0.22, -0.34)
    st.light(direction=(-0.62, sun, -0.45), color="#ffd0a0", intensity=2.5)
    st.light(direction=(0.35, -0.75, 0.5), color="#7fa0d8", intensity=0.55)
    st.light(direction=(0.5, -0.1, 0.75), color="#ffc9b0", intensity=0.5)

    st.add(TERRAIN, T.Material(color="#8d7a66", specular=0.06, shininess=10,
                               texture=moss_texture, rim=0.05))
    for i, (mesh, mat) in enumerate(ROCKS):
        st.add(mesh, T.Material(color="#9a8e82", specular=0.14, shininess=22,
                                texture=rock_texture, rim=0.12,
                                rim_color="#ffd7b0"), matrix=mat)

    # A metal marker to give the eye a specular anchor.
    st.add(T.cylinder(0.14, 3.2, 20),
           T.Material(color="#cfd6de", specular=0.85, shininess=90,
                      texture=metal_texture, rim=0.3),
           matrix=T.translation(1.4, float(height(np.array([1.4]), np.array([1.0]))[0] + 1.6), 1.0))
    st.add(T.uv_sphere(0.34, 24, 14),
           T.Material(color="#ffb066", emissive=2.4, specular=0.2),
           matrix=T.translation(1.4, float(height(np.array([1.4]), np.array([1.0]))[0] + 3.3), 1.0))

    rgb, depth = T.render(st, W, H, ss=2)

    img = post.finish(
        rgb, depth,
        exposure_stops=-0.45,
        focus=float(np.median(depth[np.isfinite(depth)])) if np.isfinite(depth).any() else 25.0,
        f_stop=3.4, max_blur=9.0,
        bloom_threshold=1.05, bloom_strength=0.5,
        tone="aces", vignette_amount=0.34, grain_amount=0.016, ca=1.3,
        saturation=1.1, contrast=1.05, temperature=0.08, sharpen_amount=0.35,
        seed=f)
    c.image(img, 0, 0, W, H)
