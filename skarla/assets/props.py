# SPDX-License-Identifier: AGPL-3.0-or-later
"""Set dressing: the small objects that make a space look used."""
from __future__ import annotations

from .. import three
from . import P, Part, asset, ground_it, mat, tapered


@asset("crate", "A wooden crate with corner battens. Stacks, and its `top` "
       "anchor is where the next one goes.",
       anchors=("base", "top"), tags=("prop", "indoor", "outdoor"),
       size=P(1.0, 0.15, 4.0, "metres on a side"),
       battens=P(True, doc="raised corner strips"),
       color=P("#8a6a43", doc="timber colour"))
def crate(size, battens, color):
    s = float(size)
    body = mat(color, specular=0.1, shininess=10)
    trim = mat(color, specular=0.2, shininess=22)
    parts = [Part(three.box(s, s, s), body, three.translation(0, s / 2, 0))]
    if battens:
        t = s * 0.08
        for x in (-s / 2, s / 2):
            for z in (-s / 2, s / 2):
                parts.append(Part(three.box(t, s * 1.01, t), trim,
                                  three.translation(x, s / 2, z)))
    return _finish("crate", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "top": (0.0, s, 0.0)})


@asset("barrel", "A barrel: bulged staves with two hoops.",
       anchors=("base", "top"), tags=("prop", "indoor", "outdoor"),
       height=P(0.9, 0.2, 3.0, "metres"),
       radius=P(0.32, 0.08, 1.2, "metres at the waist"),
       color=P("#6d4f30", doc="stave colour"),
       hoop=P("#4a4a4e", doc="hoop colour"))
def barrel(height, radius, color, hoop):
    h, r = float(height), float(radius)
    body = mat(color, specular=0.12, shininess=14)
    band = mat(hoop, specular=0.5, shininess=60)
    parts = [
        Part(tapered(r * 0.84, r, h * 0.5, 16, cap=True), body),
        Part(tapered(r, r * 0.84, h * 0.5, 16, cap=True), body,
             three.translation(0, h * 0.5, 0)),
        Part(tapered(r * 1.03, r * 1.03, h * 0.05, 16, cap=False), band,
             three.translation(0, h * 0.22, 0)),
        Part(tapered(r * 1.03, r * 1.03, h * 0.05, 16, cap=False), band,
             three.translation(0, h * 0.72, 0)),
    ]
    return _finish("barrel", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "top": (0.0, h, 0.0)})


@asset("bench", "A slatted bench with legs, facing +Z.",
       anchors=("base", "seat"), tags=("prop", "outdoor", "urban"),
       length=P(1.8, 0.6, 6.0, "metres along X"),
       height=P(0.45, 0.2, 1.0, "seat height"),
       back=P(True, doc="include a backrest"),
       color=P("#6b5336", doc="timber colour"),
       frame=P("#3a3c3e", doc="metal colour"))
def bench(length, height, back, color, frame):
    L, h = float(length), float(height)
    wood = mat(color, specular=0.12, shininess=14)
    steel = mat(frame, specular=0.45, shininess=55)
    d = 0.42
    parts = []
    for i in range(3):
        z = -d / 2 + d * i / 2
        parts.append(Part(three.box(L, 0.045, d * 0.26), wood,
                          three.translation(0, h, z)))
    for x in (-L / 2 + 0.12, L / 2 - 0.12):
        parts.append(Part(three.box(0.06, h, 0.06), steel,
                          three.translation(x, h / 2, -d / 2 + 0.05)))
        parts.append(Part(three.box(0.06, h, 0.06), steel,
                          three.translation(x, h / 2, d / 2 - 0.05)))
    if back:
        for i in range(2):
            parts.append(Part(three.box(L, 0.05, 0.03), wood,
                              three.translation(0, h + 0.22 + i * 0.16,
                                                -d / 2 + 0.03)))
        for x in (-L / 2 + 0.12, L / 2 - 0.12):
            parts.append(Part(three.box(0.05, 0.46, 0.05), steel,
                              three.translation(x, h + 0.21,
                                                -d / 2 + 0.04)))
    return _finish("bench", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "seat": (0.0, h, 0.0)})


@asset("lamp", "A table lamp: base, stem and a shade that glows.",
       anchors=("base", "bulb"), tags=("prop", "indoor"),
       height=P(0.5, 0.15, 2.0, "metres"),
       shade=P("#e8d6a8", doc="shade colour"),
       color=P("#3b3b40", doc="base colour"),
       glow=P(0.6, 0.0, 1.0, "how strongly the shade is lit"))
def lamp(height, shade, color, glow):
    h = float(height)
    metal = mat(color, specular=0.4, shininess=48)
    parts = [
        Part(tapered(h * 0.22, h * 0.19, h * 0.06, 14), metal),
        Part(tapered(h * 0.035, h * 0.03, h * 0.66, 10), metal,
             three.translation(0, h * 0.06, 0)),
        Part(tapered(h * 0.20, h * 0.30, h * 0.28, 16, cap=False),
             mat(shade, emissive=float(glow), specular=0.1, shininess=8,
                 double_sided=True),
             three.translation(0, h * 0.70, 0)),
    ]
    return _finish("lamp", ground_it(parts),
                   {"base": (0.0, 0.0, 0.0), "bulb": (0.0, h * 0.80, 0.0)})


def _finish(name, parts, anchors):
    from . import Asset
    return Asset(name, list(parts), {}, anchors)
