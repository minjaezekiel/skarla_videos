# SPDX-License-Identifier: AGPL-3.0-or-later
"""See the catalogue. One asset, or all of them on a labelled sheet.

`catalog()` tells an agent what exists in words; this shows it. The camera is
framed from each asset's own bounds, so a 20-metre building and a 0.3-metre
lamp both fill the frame without anyone choosing a distance -- which matters,
because the whole point is that nobody had to look at the asset first.
"""
from __future__ import annotations

import math

import numpy as np

from .. import post, three
from . import REGISTRY, make, names


def frame(asset, fov=36.0, yaw=28.0, pitch=16.0, fill=0.82):
    """A camera that frames this asset, whatever size it is."""
    lo, hi = asset.bounds
    centre = (lo + hi) / 2.0
    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-3)
    dist = radius / max(math.sin(math.radians(fov / 2.0)) * fill, 1e-6)
    a, b = math.radians(yaw), math.radians(pitch)
    eye = centre + np.array([math.sin(a) * math.cos(b), math.sin(b),
                             math.cos(a) * math.cos(b)]) * dist
    return three.Camera(position=tuple(float(x) for x in eye),
                        target=tuple(float(x) for x in centre),
                        fov=float(fov), far=max(dist * 4.0, 100.0))


def stage_for(asset, ground=True, **kw):
    """A neutral three-point-ish stage holding one asset, framed."""
    st = three.Stage()
    st.background = "#20242b"
    st.ambient = "#3b4454"
    st.ground = "#15181d"
    st.ambient_strength = 0.55
    st.light(direction=(-0.45, -0.82, -0.45), intensity=1.15, shadows=ground,
             shadow_size=512)
    st.light(direction=(0.7, -0.25, 0.4), intensity=0.3)
    if ground:
        lo, hi = asset.bounds
        span = max(float(np.linalg.norm(hi - lo)) * 2.2, 2.0)
        st.add(three.plane(span, span, 1, 1),
               three.Material(color="#2c3038", specular=0.05, shininess=6),
               three.translation(0, min(float(lo[1]), 0.0) - 0.001, 0))
    asset.place(st)
    st.camera = frame(asset, **kw)
    return st


def preview(name, width=320, height=320, ss=2, ground=True, **params):
    """Render one asset on a neutral stage. Returns a PIL image."""
    from PIL import Image
    a = make(name, **params)
    st = stage_for(a, ground=ground)
    rgb, depth = three.render(st, width, height, ss=ss)
    img = post.finish(rgb, depth, exposure_stops=-0.1, tone="aces",
                      vignette_amount=0.22, grain_amount=0.006,
                      saturation=1.04, contrast=1.03, sharpen_amount=0.25,
                      seed=0)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def sheet(only=None, tag=None, cell=220, cols=5, ss=1, label=True):
    """Every asset on one labelled sheet -- the catalogue, as a picture."""
    from PIL import Image, ImageDraw

    from ..canvas import load_font
    picks = list(only) if only else names(tag)
    picks = [p for p in picks if p in REGISTRY]
    if not picks:
        raise ValueError("no assets to draw")
    cols = max(int(cols), 1)
    rows = math.ceil(len(picks) / cols)
    bar = 20 if label else 0
    out = Image.new("RGB", (cols * cell, rows * (cell + bar)), (14, 16, 20))
    d = ImageDraw.Draw(out)
    font = load_font("sans", 13)
    for i, n in enumerate(picks):
        x, y = (i % cols) * cell, (i // cols) * (cell + bar)
        out.paste(preview(n, cell, cell, ss=ss), (x, y))
        if label:
            d.text((x + 5, y + cell + 3), n, fill=(196, 204, 216), font=font)
    return out
