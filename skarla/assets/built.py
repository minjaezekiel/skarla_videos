# SPDX-License-Identifier: AGPL-3.0-or-later
"""Things people build: blocks, walls, fences, posts, roads.

A town is the case where authoring polygons by hand is most obviously the
wrong job for a language model -- a six-storey facade is a few hundred
rectangles that all follow one rule. Here the rule is the parameter, and the
rectangles are generated.
"""
from __future__ import annotations

import numpy as np

from .. import three
from . import P, Part, asset, ground_it, mat, rng_for, tapered


@asset("building", "A rectangular block with windows laid out by storey. "
       "Windows are recessed geometry, not a texture, so they still read at "
       "a grazing angle and under a low sun.",
       anchors=("base", "roof", "door"), tags=("built", "urban"),
       width=P(8.0, 2.0, 60.0, "metres"),
       depth=P(8.0, 2.0, 60.0, "metres"),
       storeys=P(3, 1.0, 40.0, "floors"),
       storey_height=P(3.0, 2.0, 6.0, "metres per floor"),
       windows=P(3, 0.0, 12.0, "windows per floor on the front"),
       wall=P("#9a9188", doc="wall colour"),
       glass=P("#243040", doc="window colour"),
       roof=P("#55504a", doc="roof colour"),
       seed=P(0, 0.0, 99999.0))
def building(width, depth, storeys, storey_height, windows, wall, glass,
             roof, seed):
    rng = rng_for(seed)
    w, d = float(width), float(depth)
    n = max(int(round(storeys)), 1)
    sh = float(storey_height)
    h = n * sh
    wall_m = mat(wall, specular=0.08, shininess=8)
    glass_m = mat(glass, specular=0.55, shininess=70, rim=0.12)
    parts = [Part(three.box(w, h, d), wall_m, three.translation(0, h / 2, 0)),
             Part(three.box(w * 1.04, sh * 0.08, d * 1.04),
                  mat(roof, specular=0.05, shininess=5),
                  three.translation(0, h + sh * 0.04, 0))]

    per = int(round(windows))
    if per > 0:
        ww, wh = min(w / (per * 2.0), sh * 0.5), sh * 0.42
        for s in range(n):
            y = s * sh + sh * 0.55
            for i in range(per):
                x = -w / 2 + w * (i + 0.5) / per
                for z, sign in ((d / 2, 1.0), (-d / 2, -1.0)):
                    parts.append(Part(
                        three.box(ww, wh, 0.12), glass_m,
                        three.translation(x, y, z + sign * -0.02)))
            # the sides get windows spaced by depth, not width
            side = max(int(per * d / max(w, 1e-6)), 1)
            for i in range(side):
                z = -d / 2 + d * (i + 0.5) / side
                for x, sign in ((w / 2, 1.0), (-w / 2, -1.0)):
                    parts.append(Part(
                        three.box(0.12, wh, ww), glass_m,
                        three.translation(x + sign * -0.02, y, z)))

    door_w = min(w * 0.18, 1.6)
    parts.append(Part(three.box(door_w, sh * 0.62, 0.14),
                      mat("#3a2d22", specular=0.2, shininess=20),
                      three.translation(0, sh * 0.31, d / 2 - 0.02)))
    _ = rng
    return _finish("building", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "roof": (0.0, h, 0.0),
                    "door": (0.0, 0.0, d / 2)})


@asset("wall", "A straight run of wall, optionally with a coping course "
       "along the top. Runs along +X, centred on the origin.",
       anchors=("start", "end", "top"), tags=("built", "outdoor"),
       length=P(6.0, 0.5, 80.0, "metres along X"),
       height=P(1.6, 0.3, 8.0, "metres"),
       thickness=P(0.35, 0.08, 1.5, "metres"),
       coping=P(True, doc="a wider course along the top"),
       color=P("#8d8578", doc="wall colour"))
def wall(length, height, thickness, coping, color):
    L, h, t = float(length), float(height), float(thickness)
    m = mat(color, specular=0.07, shininess=7)
    parts = [Part(three.box(L, h, t), m, three.translation(0, h / 2, 0))]
    if coping:
        parts.append(Part(three.box(L, h * 0.06, t * 1.5),
                          mat(color, specular=0.14, shininess=18),
                          three.translation(0, h + h * 0.03, 0)))
    parts = ground_it(parts)
    top = float(np.concatenate([p.world_verts() for p in parts])[:, 1].max())
    return _finish("wall", parts,
                   {"start": (-L / 2, 0.0, 0.0), "end": (L / 2, 0.0, 0.0),
                    "top": (0.0, top, 0.0)})


@asset("fence", "Posts and rails along +X. The posts are what sell a "
       "distance, so they are real geometry rather than a repeated texture.",
       anchors=("start", "end"), tags=("built", "outdoor"),
       length=P(10.0, 1.0, 120.0, "metres along X"),
       height=P(1.1, 0.3, 3.0, "metres"),
       spacing=P(2.0, 0.5, 6.0, "metres between posts"),
       rails=P(2, 0.0, 5.0, "horizontal rails"),
       color=P("#6b5844", doc="timber colour"))
def fence(length, height, spacing, rails, color):
    L, h = float(length), float(height)
    step = max(float(spacing), 0.2)
    m = mat(color, specular=0.06, shininess=6)
    n = max(int(L / step) + 1, 2)
    parts = []
    for i in range(n):
        x = -L / 2 + L * i / (n - 1)
        parts.append(Part(tapered(0.055, 0.045, h, 6), m,
                          three.translation(x, 0, 0)))
    for r in range(max(int(round(rails)), 0)):
        y = h * (0.35 + 0.45 * r / max(int(round(rails)) - 1, 1)) \
            if int(round(rails)) > 1 else h * 0.6
        parts.append(Part(three.box(L, h * 0.07, 0.05), m,
                          three.translation(0, y, 0)))
    return _finish("fence", ground_it(parts),
                   {"start": (-L / 2, 0.0, 0.0), "end": (L / 2, 0.0, 0.0)})


@asset("streetlight", "A post with an arm and a lamp head. The lamp anchor "
       "is where to put a point light.",
       anchors=("base", "lamp"), tags=("built", "urban"),
       height=P(5.0, 1.5, 14.0, "metres"),
       arm=P(1.2, 0.0, 3.5, "metres the head reaches out along +X"),
       color=P("#3c4043", doc="post colour"),
       lamp_color=P("#ffe9b0", doc="lamp housing colour"))
def streetlight(height, arm, color, lamp_color):
    h, a = float(height), float(arm)
    post_m = mat(color, specular=0.3, shininess=40)
    parts = [Part(tapered(0.11, 0.07, h, 10), post_m)]
    if a > 0.05:
        parts.append(Part(three.box(a, 0.09, 0.09), post_m,
                          three.translation(a / 2, h, 0)))
    parts.append(Part(three.box(0.42, 0.16, 0.26),
                      mat(lamp_color, emissive=0.75, specular=0.4,
                          shininess=50),
                      three.translation(a, h - 0.10, 0)))
    return _finish("streetlight", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "lamp": (a, h - 0.18, 0.0)})


@asset("road", "A flat strip running along Z, with optional centre markings. "
       "Sits a hair above y=0 so it does not fight the ground plane.",
       anchors=("start", "end"), tags=("built", "environment"),
       length=P(60.0, 2.0, 400.0, "metres along Z"),
       width=P(7.0, 1.0, 30.0, "metres across"),
       markings=P(True, doc="dashed centre line"),
       color=P("#2e2e30", doc="surface colour"),
       line=P("#d8d2b8", doc="marking colour"))
def road(length, width, markings, color, line):
    L, w = float(length), float(width)
    parts = [Part(three.plane(w, L, 1, 1), mat(color, specular=0.14,
                                               shininess=24),
                  three.translation(0, 0.01, 0))]
    if markings:
        dash, gap = 2.0, 2.4
        m = mat(line, specular=0.1, shininess=10)
        z = -L / 2 + gap
        while z < L / 2 - dash:
            parts.append(Part(three.plane(w * 0.025, dash, 1, 1), m,
                              three.translation(0, 0.02, z + dash / 2)))
            z += dash + gap
    return _finish("road", parts,
                   {"start": (0.0, 0.0, -L / 2), "end": (0.0, 0.0, L / 2)})


def _finish(name, parts, anchors):
    from . import Asset
    return Asset(name, list(parts), {}, anchors)
