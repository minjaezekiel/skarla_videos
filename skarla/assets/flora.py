# SPDX-License-Identifier: AGPL-3.0-or-later
"""Growing things, and the ground they grow out of.

Each species is a different *construction*, not a different texture on the
same blob: a pine is stacked cones on a tapered trunk, an oak is a forked
trunk under overlapping spheres, a palm is a bare curved trunk with radiating
fronds. That is what makes the parameters mean something -- `branches` on an
oak changes where the limbs fork, and the solver can therefore recover it from
a photograph.
"""
from __future__ import annotations

import numpy as np

from .. import noise, three
from . import (P, Part, asset, capsule, fit_height, ground_it, mat,
               rng_for, tapered)

SPECIES = ("pine", "oak", "palm", "dead")


@asset("tree", "A tree. Species changes how it is built, not just its colour: "
       "pine is stacked cones, oak a forked trunk under overlapping canopies, "
       "palm a curved bare trunk with radiating fronds, dead is bare "
       "branches.",
       anchors=("base", "top", "canopy"), tags=("flora", "outdoor"),
       height=P(5.0, 0.6, 30.0, "metres, ground to tip"),
       species=P("pine", choices=SPECIES),
       lean=P(0.0, -20.0, 20.0, "degrees from vertical"),
       trunk=P(1.0, 0.3, 3.0, "trunk thickness multiplier"),
       branches=P(5, 2.0, 9.0, "layers of foliage, or limbs on an oak"),
       spread=P(1.0, 0.4, 2.2, "canopy width relative to height"),
       bark=P("#4a3728", doc="trunk colour"),
       leaf=P("#2f5d3a", doc="foliage colour"),
       seed=P(0, 0.0, 99999.0, "changes the random variation only"))
def tree(height, species, lean, trunk, branches, spread, bark, leaf, seed):
    rng = rng_for(seed)
    h = float(height)
    nb = max(int(round(branches)), 2)
    bark_m = mat(bark, specular=0.06, shininess=6)
    leaf_m = mat(leaf, specular=0.10, shininess=10)
    parts = []

    if species == "palm":
        # A curved trunk: short stacked segments, each leaning a little more.
        segs, th = 7, h * 0.86
        m = three.identity()
        curve = float(lean) / max(segs, 1) + 1.6
        for i in range(segs):
            r0 = 0.09 * trunk * h / 6.0 * (1.0 - 0.45 * i / segs)
            r1 = 0.09 * trunk * h / 6.0 * (1.0 - 0.45 * (i + 1) / segs)
            parts.append(Part(tapered(r0, r1, th / segs, 10), bark_m, m))
            m = m @ three.translation(0, th / segs, 0) @ three.euler(0, 0, curve)
        crown = m
        for i in range(max(nb + 2, 5)):
            a = 360.0 * i / max(nb + 2, 5) + rng.uniform(-8, 8)
            droop = rng.uniform(32, 58)
            frond = three.plane(h * 0.055, h * 0.46 * spread, 1, 4)
            parts.append(Part(frond, leaf_m,
                              crown @ three.rotation((0, 1, 0), a)
                              @ three.euler(droop, 0, 0)
                              @ three.translation(0, 0, h * 0.23 * spread)))
        canopy = (0.0, h * 0.9, 0.0)

    elif species == "dead":
        th = h * 0.92
        parts.append(Part(tapered(0.12 * trunk * h / 6.0,
                                  0.03 * trunk * h / 6.0, th, 10), bark_m,
                          three.euler(0, 0, float(lean))))
        for i in range(nb):
            frac = 0.45 + 0.5 * i / max(nb - 1, 1)
            a = 360.0 * i / nb + rng.uniform(-25, 25)
            ln = h * rng.uniform(0.14, 0.30) * spread
            parts.append(Part(
                tapered(0.035 * trunk * h / 6.0, 0.012, ln, 7), bark_m,
                three.euler(0, 0, float(lean))
                @ three.translation(0, th * frac, 0)
                @ three.rotation((0, 1, 0), a)
                @ three.euler(rng.uniform(48, 74), 0, 0)))
        canopy = (0.0, h * 0.7, 0.0)

    elif species == "oak":
        th = h * 0.42
        parts.append(Part(tapered(0.17 * trunk * h / 6.0,
                                  0.10 * trunk * h / 6.0, th, 12), bark_m,
                          three.euler(0, 0, float(lean))))
        base = three.euler(0, 0, float(lean)) @ three.translation(0, th, 0)
        for i in range(nb):
            a = 360.0 * i / nb + rng.uniform(-18, 18)
            ln = h * rng.uniform(0.20, 0.32)
            limb = (base @ three.rotation((0, 1, 0), a)
                    @ three.euler(rng.uniform(30, 52), 0, 0))
            parts.append(Part(tapered(0.075 * trunk * h / 6.0, 0.03, ln, 8),
                              bark_m, limb))
            r = h * rng.uniform(0.16, 0.23) * spread
            parts.append(Part(three.uv_sphere(r, 14, 8), leaf_m,
                              limb @ three.translation(0, ln * 0.95, 0)
                              @ three.scaling(1.0, 0.82, 1.0)))
        parts.append(Part(three.uv_sphere(h * 0.21 * spread, 16, 10), leaf_m,
                          base @ three.translation(0, h * 0.20, 0)
                          @ three.scaling(1.0, 0.85, 1.0)))
        canopy = (0.0, th + h * 0.20, 0.0)

    else:                                   # pine
        th = h
        parts.append(Part(tapered(0.11 * trunk * h / 6.0,
                                  0.035 * trunk * h / 6.0, th * 0.98, 10),
                          bark_m, three.euler(0, 0, float(lean))))
        lean_m = three.euler(0, 0, float(lean))
        start, span = 0.22, 0.74
        for i in range(nb):
            frac = start + span * i / max(nb - 1, 1)
            k = 1.0 - (frac - start) / max(span, EPS_SPAN)
            r = h * 0.20 * spread * (0.35 + 0.65 * k)
            ch = h * 0.30 * (0.45 + 0.55 * k)
            parts.append(Part(tapered(r, r * 0.06, ch, 14, cap=True), leaf_m,
                              lean_m @ three.translation(0, th * frac, 0)
                              @ three.rotation((0, 1, 0),
                                               float(rng.uniform(0, 60)))))
        canopy = (0.0, h * 0.6, 0.0)

    parts = fit_height(parts, h)
    return _finish("tree", parts,
                   {"base": (0.0, 0.0, 0.0), "top": (0.0, h, 0.0),
                    "canopy": canopy})


EPS_SPAN = 1e-9


@asset("bush", "A low shrub: overlapping spheres on short stems. Cheap "
       "ground cover for the middle distance.",
       anchors=("base", "top"), tags=("flora", "outdoor"),
       size=P(0.8, 0.15, 4.0, "metres across"),
       density=P(5, 2.0, 12.0, "how many lobes"),
       leaf=P("#35623c", doc="foliage colour"),
       seed=P(0, 0.0, 99999.0))
def bush(size, density, leaf, seed):
    rng = rng_for(seed)
    s = float(size)
    m = mat(leaf, specular=0.08, shininess=8)
    parts = []
    for _ in range(max(int(round(density)), 2)):
        r = s * rng.uniform(0.22, 0.42)
        px, pz = rng.uniform(-s * 0.3, s * 0.3, 2)
        py = s * rng.uniform(0.18, 0.46)
        parts.append(Part(three.uv_sphere(r, 12, 7), m,
                          three.translation(px, py, pz)
                          @ three.scaling(1.0, rng.uniform(0.7, 1.0), 1.0)))
    parts = ground_it(parts)
    top = float(np.concatenate([p.world_verts() for p in parts])[:, 1].max())
    return _finish("bush", parts,
                   {"base": (0.0, 0.0, 0.0), "top": (0.0, top, 0.0)})


@asset("rock", "A boulder: an icosphere pushed around by value noise, so it "
       "is irregular but closed and never self-intersecting.",
       anchors=("base", "top"), tags=("flora", "outdoor", "prop"),
       size=P(1.0, 0.1, 12.0, "metres across"),
       roughness=P(0.30, 0.0, 0.75, "how far the surface deviates"),
       flatness=P(0.65, 0.2, 1.0, "vertical squash; 1 is a ball"),
       color=P("#6b6660", doc="stone colour"),
       seed=P(0, 0.0, 99999.0))
def rock(size, roughness, flatness, color, seed):
    s = float(size) * 0.5
    m = three.uv_sphere(s, 20, 12)
    v = m.verts.astype(np.float64)
    d = np.linalg.norm(v, axis=1, keepdims=True)
    u = v / np.maximum(d, 1e-9)
    f = 2.4 / max(s, 1e-6)
    n = noise.fbm(v[:, 0] * f, v[:, 1] * f, v[:, 2] * f,
                  octaves=4, seed=int(seed))
    push = 1.0 + float(roughness) * (np.asarray(n).reshape(-1) - 0.5) * 2.0
    v = u * d * push[:, None]
    v[:, 1] *= float(flatness)
    out = three.Mesh(v.astype(np.float32), m.faces).flat()
    parts = ground_it([Part(out, mat(color, specular=0.12, shininess=14))])
    hi = float(np.concatenate([p.world_verts() for p in parts])[:, 1].max())
    return _finish("rock", parts,
                   {"base": (0.0, 0.0, 0.0), "top": (0.0, hi, 0.0)})


@asset("ground", "A ground plane, optionally rolling. The thing every other "
       "asset stands on; its surface is y=0 at the centre.",
       anchors=("centre",), tags=("environment", "outdoor"),
       size=P(40.0, 2.0, 500.0, "metres square"),
       relief=P(0.0, 0.0, 12.0, "height of the undulation; 0 is dead flat"),
       feature=P(18.0, 2.0, 120.0, "metres between hills"),
       detail=P(48, 8.0, 200.0, "grid resolution"),
       color=P("#4d5340", doc="ground colour"),
       seed=P(0, 0.0, 99999.0))
def ground(size, relief, feature, detail, color, seed):
    s, n = float(size), max(int(round(detail)), 8)
    if float(relief) <= 0.0:
        m = three.plane(s, s, 1, 1)
    else:
        f = 1.0 / max(float(feature), 1e-6)
        sd = int(seed)

        def h(x, z):
            return (np.asarray(noise.fbm(np.asarray(x) * f, np.asarray(z) * f,
                                         octaves=4, seed=sd)) - 0.5) \
                * 2.0 * float(relief)
        m = three.terrain(s, s, n, n, height_fn=h)
    return _finish("ground", [Part(m, mat(color, specular=0.04, shininess=4))],
                   {"centre": (0.0, 0.0, 0.0)})


def _finish(name, parts, anchors):
    from . import Asset
    return Asset(name, list(parts), {}, anchors)
