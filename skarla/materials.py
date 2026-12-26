# SPDX-License-Identifier: AGPL-3.0-or-later
"""Procedural materials: what a surface is made of, as arithmetic.

This is the layer that replaces a diffusion model's *material* knowledge, as
distinct from its compositional knowledge. A model that can place a chair
still has to answer what the chair is made of, and "oak" is not a colour. It
is a ring structure, a grain direction, a gloss that differs between early
and late wood, and a bump you can see at a grazing angle.

Every material here is a function of world position and surface normal, so
there are no UVs to unwrap and no seams to hide: a plank cut from the field
and a plank twice the size are cut from the same wood.

    from skarla import materials, three

    mat = materials.make("wood", species="oak", scale=0.4, seed=3)
    three.Mesh(verts, faces, material=mat)

Each material returns a `Surface` -- albedo, roughness, metalness and a
perturbed normal -- not just a colour, because gloss is most of what tells
wood from a photograph of wood.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import color as _c
from . import noise, three
from .assets import P

__all__ = ["Surface", "Spec", "REGISTRY", "material", "make", "names",
           "catalog", "describe", "space", "sample", "sheet",
           "triplanar", "bump", "cells", "apply", "preview"]


# -- the surface response -----------------------------------------------------
@dataclass
class Surface:
    """What a material does to light at K points.

    `albedo` multiplies the mesh's own colour, so a white material shows the
    pattern as authored and a tinted one stains it -- painted wood is still
    wood. `roughness` is 0 (mirror) to 1 (chalk) and becomes a per-pixel
    highlight, which is the whole reason this type exists rather than a
    function returning RGB. `metal` at 1 means the specular takes the
    albedo's colour and the diffuse goes away, which is what separates brass
    from a brass-coloured plastic.
    """
    albedo: np.ndarray                      # (K,3) 0..1
    roughness: np.ndarray                   # (K,1) 0..1
    metal: np.ndarray | None = None         # (K,1) 0..1
    normal: np.ndarray | None = None        # (K,3) unit, world space

    def __post_init__(self):
        self.albedo = np.clip(np.asarray(self.albedo, np.float32), 0.0, 1.0)
        k = len(self.albedo)
        # Every channel is per-point, even when a material has nothing
        # varying to say: a caller that has to ask whether roughness came
        # back as a scalar this time will one day forget to.
        self.roughness = self._fit(self.roughness, k)
        if self.metal is not None:
            self.metal = self._fit(self.metal, k)

    @staticmethod
    def _fit(v, k) -> np.ndarray:
        a = np.clip(np.asarray(v, np.float32), 0.0, 1.0).reshape(-1, 1)
        return np.broadcast_to(a, (k, 1)).copy() if len(a) == 1 else a


# -- helpers ------------------------------------------------------------------
def _rgb(c) -> np.ndarray:
    return np.asarray(_c.parse(c)[:3], np.float32) / 255.0


def _mix(a, b, t):
    """Blend two colours by a per-point weight in 0..1."""
    t = np.asarray(t, np.float32).reshape(-1, 1)
    return np.asarray(a, np.float32) * (1.0 - t) + np.asarray(b, np.float32) * t


def _frame(n):
    """A tangent and bitangent for each normal, without UVs.

    Any pair perpendicular to the normal will do: the materials here are
    isotropic in the tangent plane except where they build their own
    direction from world axes, which do not depend on this frame.
    """
    n = np.asarray(n, np.float32)
    # Pick the world axis least aligned with the normal, so the cross product
    # never degenerates on a surface that happens to face up.
    a = np.where(np.abs(n[:, 1:2]) < 0.9,
                 np.array([0.0, 1.0, 0.0], np.float32),
                 np.array([1.0, 0.0, 0.0], np.float32))
    t = three.normalize(np.cross(a, n))
    return t, np.cross(n, t)


def bump(p, n, height, strength=1.0, eps=0.01):
    """Perturb a normal by the slope of a height field, with no tangent data.

    `height` is called three times -- at the point and a step along each of
    two tangents -- and the difference gives the surface gradient directly.
    Tilting the normal away from it is bump mapping without a tangent frame
    baked into the mesh, which is what makes these materials work on
    imported geometry that has no UVs at all.
    """
    s = float(strength)
    if s == 0.0:
        return np.asarray(n, np.float32)
    n = np.asarray(n, np.float32)
    t, b = _frame(n)
    e = float(eps)
    h0 = np.asarray(height(p), np.float32).reshape(-1)
    dt = (np.asarray(height(p + t * e), np.float32).reshape(-1) - h0) / e
    db = (np.asarray(height(p + b * e), np.float32).reshape(-1) - h0) / e
    return three.normalize(n - s * (dt[:, None] * t + db[:, None] * b))


def triplanar(p, n, fn, sharpness=4.0):
    """Evaluate a 2D pattern on a 3D surface by blending three projections.

    Brick courses and a woven cloth are flat patterns; geometry is not. The
    three axis-aligned projections are blended by how far the normal faces
    each axis, which costs three evaluations and in exchange has no seam, no
    unwrap and no pole.
    """
    p = np.asarray(p, np.float32)
    w = np.abs(np.asarray(n, np.float32)) ** float(sharpness)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    # Each projection drops the axis it faces, and flips one coordinate so
    # neighbouring faces run the same way round rather than mirroring.
    x = fn(p[:, 2], p[:, 1])
    y = fn(p[:, 0], p[:, 2])
    z = fn(p[:, 0], p[:, 1])
    x, y, z = [np.asarray(v, np.float32) for v in (x, y, z)]
    if x.ndim == 2:
        return (x * w[:, 0:1]) + (y * w[:, 1:2]) + (z * w[:, 2:3])
    return x * w[:, 0] + y * w[:, 1] + z * w[:, 2]


def cells(u, v, seed=0, ids=False):
    """Distance to the nearest of one scattered point per cell (Worley F1).

    Leather, stone and cobbles are cellular, and no amount of layered value
    noise produces a cell: fBm has no notion of a boundary between two
    neighbours, which is exactly what these surfaces are made of.

    With `ids`, also returns a value in 0..1 constant across each cell. That
    is what lets a mosaic be built -- one mineral per crystal, held to its
    boundary -- rather than a blend, which reads as marble instead of stone.
    """
    u = np.asarray(u, np.float32)
    v = np.asarray(v, np.float32)
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    ii, jj = iu.astype(np.int64), iv.astype(np.int64)
    best = np.full(u.shape, 9.0, np.float32)
    who = np.zeros(u.shape, np.float32)
    zero = np.zeros_like(ii)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            hx = noise._hash(ii + dx, jj + dy, zero, seed)
            hy = noise._hash(ii + dx, jj + dy, zero + 1, seed + 7919)
            d = (dx + hx - fu) ** 2 + (dy + hy - fv) ** 2
            if ids:
                who = np.where(d < best,
                               noise._hash(ii + dx, jj + dy, zero + 2,
                                           seed + 104729), who)
            best = np.minimum(best, d)
    return (np.sqrt(best), who) if ids else np.sqrt(best)


def _stripe(t, duty=0.5, soft=0.08):
    """A soft-edged band: 1 inside the duty cycle, 0 outside."""
    f = np.abs((t - np.floor(t)) - 0.5) * 2.0          # 1 at the edges
    return np.clip((1.0 - duty - f) / max(soft, 1e-4) + 1.0, 0.0, 1.0)


# -- the registry -------------------------------------------------------------
@dataclass
class Spec:
    """One material: how to build it and what it will accept."""
    name: str
    fn: object
    params: dict
    tags: tuple = ()
    doc: str = ""


REGISTRY: dict = {}


def material(name, params, tags=(), doc=""):
    """Register a material function under a name with a parameter manifest."""
    def wrap(fn):
        REGISTRY[name] = Spec(name, fn, params, tuple(tags),
                              doc or (fn.__doc__ or "").strip().split("\n")[0])
        return fn
    return wrap


def names() -> list:
    return sorted(REGISTRY)


def catalog() -> dict:
    """Every material, every parameter, machine-readable.

    An agent asks what exists before inventing it, and the ranges here are
    the ones over which the material still looks like itself -- which is
    also the space `solve.fit` searches.
    """
    return {n: {"doc": s.doc, "tags": list(s.tags),
                "params": {k: v.as_json() for k, v in s.params.items()}}
            for n, s in sorted(REGISTRY.items())}


def describe(name) -> str:
    s = REGISTRY[name]
    out = [f"{name}  --  {s.doc}", f"  tags: {', '.join(s.tags) or '-'}"]
    for k, v in s.params.items():
        rng = (f"  [{v.lo} .. {v.hi}]" if v.lo is not None else "")
        ch = f"  one of {list(v.choices)}" if v.choices else ""
        out.append(f"  {k:<12} = {v.default!r}{rng}{ch}   {v.doc}")
    return "\n".join(out)


def space(name) -> dict:
    """The numeric search space, in `solve.fit`'s format."""
    return {k: (v.lo, v.hi) for k, v in REGISTRY[name].params.items()
            if v.numeric}


def make(name, color="#ffffff", specular=None, **params) -> three.Material:
    """Build a `three.Material` that carries this procedural surface.

    The mesh's own `color` multiplies the material's albedo, so the default
    white shows the pattern as authored and anything else stains it.
    """
    if name not in REGISTRY:
        raise KeyError(f"no material {name!r}; have {', '.join(names())}")
    spec = REGISTRY[name]
    bad = set(params) - set(spec.params)
    if bad:
        raise TypeError(f"{name} has no parameter {', '.join(sorted(bad))}; "
                        f"try {', '.join(sorted(spec.params))}")
    kw = {k: v.clamp(params.get(k, v.default)) for k, v in spec.params.items()}
    # P.clamp returns a float for every numeric parameter, deliberately: the
    # solver searches a continuous space. A noise seed is the exception --
    # it indexes a hash table, so it has to be whole.
    if isinstance(kw.get("seed"), float):
        kw["seed"] = int(kw["seed"])
    fn = spec.fn

    def surface(p, n):
        return fn(np.asarray(p, np.float32), np.asarray(n, np.float32), **kw)

    m = three.Material(color=color)
    m.surface = surface
    m.material_name = name
    m.material_params = kw
    if specular is not None:
        m.specular = float(specular)
    return m


def sample(name, k=1, **params) -> Surface:
    """Evaluate a material at k points on a flat, upward-facing patch.

    For testing and for measuring a material without rendering one.
    """
    g = int(max(1, round(float(k) ** 0.5)))
    u, v = np.meshgrid(np.linspace(0, 1, g), np.linspace(0, 1, g))
    p = np.stack([u.ravel(), np.zeros(g * g), v.ravel()], 1).astype(np.float32)
    n = np.zeros_like(p)
    n[:, 1] = 1.0
    return make(name, **params).surface(p, n)


# -- wood ---------------------------------------------------------------------
WOODS = {
    "oak":      ("#b88a52", "#6b4524", 0.55),
    "pine":     ("#d9b483", "#9c7340", 0.70),
    "walnut":   ("#6b4630", "#331f14", 0.45),
    "mahogany": ("#8c3b22", "#4a1b0e", 0.40),
    "ash":      ("#d6c3a1", "#a08a63", 0.65),
    "ebony":    ("#3a3330", "#141110", 0.35),
}


@material("wood", {
    "species": P("oak", doc="which timber", choices=tuple(WOODS)),
    "scale":   P(0.30, 0.02, 2.0, "metres across one growth ring band"),
    "rings":   P(9.0, 1.0, 40.0, "rings per unit of scale"),
    "wobble":  P(0.35, 0.0, 1.5, "how far the rings wander from circular"),
    "grain":   P(0.45, 0.0, 1.5, "strength of the long fibres"),
    "axis":    P("y", doc="which way the trunk ran", choices=("x", "y", "z")),
    "relief":  P(0.25, 0.0, 2.0, "raised grain, visible at grazing angles"),
    "seed":    P(0, 0, 9999, "pick a different plank"),
}, tags=("natural", "organic", "indoor"),
    doc="growth rings around a trunk axis, with the grain running along it")
def wood(p, n, species="oak", scale=0.30, rings=9.0, wobble=0.35,
         grain=0.45, axis="y", relief=0.25, seed=0):
    early, late, rough = WOODS.get(species, WOODS["oak"])
    s = max(float(scale), 1e-3)
    q = p / s
    # Split into "along the trunk" and "across it": rings are circles in the
    # cross-section, and the fibres run the length.
    i = {"x": 0, "y": 1, "z": 2}[axis]
    a, b = [c for c in (0, 1, 2) if c != i]
    along, u, v = q[:, i], q[:, a], q[:, b]

    def ring_field(ax, u_, v_):
        # Radius from the pith, warped so the rings are not perfect circles
        # and drift as they travel up the trunk -- a plank sawn from a real
        # log never shows a bullseye.
        w = noise.fbm(u_ * 0.5, v_ * 0.5, ax * 0.15, octaves=4,
                      seed=seed) - 0.5
        r = np.sqrt(u_ ** 2 + v_ ** 2) + w * float(wobble) * 2.0
        t = r * float(rings)
        # Latewood is the thin dark band at the end of each year's growth.
        band = _stripe(t, duty=0.26, soft=0.22)
        fibre = noise.fbm(ax * 7.0, u_ * 60.0, v_ * 60.0, octaves=3,
                          seed=seed + 31)
        return np.clip(band + (fibre - 0.5) * float(grain), 0.0, 1.0)

    g = ring_field(along, u, v)
    albedo = _mix(_rgb(early), _rgb(late), g)
    # Latewood is denser, so it takes a better polish than the soft early
    # wood beside it. That difference is most of what reads as "wood".
    roughness = float(rough) - g * 0.18

    def height(pt):
        qq = pt / s
        return ring_field(qq[:, i], qq[:, a], qq[:, b]) * 0.012

    return Surface(albedo, roughness,
                   normal=bump(p, n, height, float(relief), eps=s * 0.05))


# -- stone --------------------------------------------------------------------
@material("marble", {
    "scale":  P(0.8, 0.05, 6.0, "metres across the vein pattern"),
    "veins":  P(3.0, 0.5, 14.0, "vein frequency"),
    "warp":   P(1.6, 0.0, 5.0, "how violently the veins are folded"),
    "base":   P("#ece9e2", doc="the stone between the veins"),
    "vein":   P("#5c5f68", doc="the vein colour"),
    "polish": P(0.12, 0.0, 1.0, "0 is a mirror finish, 1 is raw cut"),
    "seed":   P(0, 0, 9999, "pick a different block"),
}, tags=("stone", "polished", "indoor"),
    doc="folded veins through a pale stone, polished")
def marble(p, n, scale=0.8, veins=3.0, warp=1.6, base="#ece9e2",
           vein="#5c5f68", polish=0.12, seed=0):
    q = p / max(float(scale), 1e-3)
    # Veining is a sine sheet that has been folded by turbulence. The folding
    # is the whole effect: an unwarped sine is a barber's pole.
    t = noise.turbulence(q[:, 0], q[:, 1], q[:, 2], octaves=6, seed=seed)
    f = np.sin((q[:, 0] + q[:, 2] * 0.4 + t * float(warp)) * float(veins)
               * np.pi)
    v = np.clip(np.abs(f) ** 0.35, 0.0, 1.0)
    v = 1.0 - v                                     # 1 on the vein itself
    grit = (noise.fbm(q[:, 0] * 18.0, q[:, 1] * 18.0, q[:, 2] * 18.0,
                      octaves=2, seed=seed + 5) - 0.5) * 0.06
    albedo = np.clip(_mix(_rgb(base), _rgb(vein), v) + grit[:, None], 0, 1)
    # Veins are a softer mineral and polish slightly less well.
    return Surface(albedo, float(polish) + v * 0.10)


@material("granite", {
    "scale":   P(0.045, 0.004, 0.6, "metres across the crystal field"),
    "grain":   P(1.0, 0.2, 4.0, "crystal size, smaller is finer"),
    "quartz":  P("#e8e4dc", doc="the pale mineral"),
    "feldspar": P("#b08878", doc="the mid mineral"),
    "mica":    P("#232026", doc="the dark flecks"),
    "dark":    P(0.22, 0.0, 0.8, "share of dark flecks"),
    "polish":  P(0.35, 0.0, 1.0, "0 is honed to a mirror, 1 is split face"),
    "seed":    P(0, 0, 9999, "pick a different slab"),
}, tags=("stone", "outdoor", "indoor"),
    doc="three minerals in a crystal mosaic, speckled not swirled")
def granite(p, n, scale=0.045, grain=1.0, quartz="#e8e4dc",
            feldspar="#b08878", mica="#232026", dark=0.26, polish=0.35,
            seed=0):
    q = p / max(float(scale), 1e-3) * float(grain)
    # Granite is a mosaic of crystals, so the field is cellular and each
    # cell takes one mineral and holds it to its own boundary. Quantising a
    # grid instead gives a checkerboard; blending gives marble. The cell is
    # the unit of the rock, so the cell has to be the unit of the colour.
    c, pick = triplanar(q * 3.0, n,
                        lambda u, v: np.stack(cells(u, v, seed=seed,
                                                    ids=True), 1)).T
    mottle = noise.fbm(q[:, 0] * 2.0, q[:, 1] * 2.0, q[:, 2] * 2.0,
                       octaves=3, seed=seed + 3)
    d = float(dark)
    light = _mix(_rgb(quartz), _rgb(feldspar),
                 np.clip((pick - d) / max(1.0 - d, 1e-3), 0, 1))
    # Mica flecks are dark but they are flecks, not half the rock: blending
    # them part-way keeps the speckle without turning the slab into cow hide.
    albedo = _mix(light, _rgb(mica), np.clip((d - pick) * 3.0, 0, 1) * 0.85)
    albedo = np.clip(albedo * (0.88 + 0.24 * mottle)[:, None], 0, 1)
    # Crystal boundaries catch the light differently from crystal faces.
    edge = np.clip(1.0 - c * 2.2, 0.0, 1.0)
    return Surface(albedo, float(polish) + edge * 0.25 + (1 - mottle) * 0.05)


@material("concrete", {
    "scale":     P(1.2, 0.1, 8.0, "metres across the mottling"),
    "tone":      P("#9c9a95", doc="the cement colour"),
    "aggregate": P(0.25, 0.0, 1.0, "exposed stone in the mix"),
    "stain":     P(0.30, 0.0, 1.0, "weathering and water marks"),
    "pits":      P(0.35, 0.0, 1.0, "air bubbles against the formwork"),
    "relief":    P(0.5, 0.0, 3.0, "surface roughness you can see"),
    "seed":      P(0, 0, 9999, "pick a different pour"),
}, tags=("built", "outdoor", "rough"),
    doc="cement mottling, exposed aggregate, blowholes and water staining")
def concrete(p, n, scale=1.2, tone="#9c9a95", aggregate=0.25, stain=0.30,
             pits=0.35, relief=0.5, seed=0):
    s = max(float(scale), 1e-3)
    q = p / s
    broad = noise.fbm(q[:, 0], q[:, 1], q[:, 2], octaves=5, seed=seed)
    fine = noise.fbm(q[:, 0] * 14.0, q[:, 1] * 14.0, q[:, 2] * 14.0,
                     octaves=3, seed=seed + 2)
    base = _rgb(tone)[None, :] * (0.74 + 0.52 * broad)[:, None]
    # Aggregate is stone that the surface has worn through to: it is both
    # lighter and smoother than the cement around it.
    agg = np.clip((fine - (1.0 - float(aggregate) * 0.6)) * 6.0, 0.0, 1.0)
    base = _mix(base, np.array([0.74, 0.72, 0.68], np.float32), agg * 0.7)
    # Water runs downward, so staining is stretched along the vertical.
    run = noise.fbm(q[:, 0] * 2.0, q[:, 1] * 0.25, q[:, 2] * 2.0,
                    octaves=4, seed=seed + 9)
    base = base * (1.0 - np.clip((run - 0.5) * 2.0, 0, 1)
                   * float(stain) * 0.45)[:, None]
    # Blowholes: air trapped against the formwork, small, round and dark.
    hole = np.clip((cells(q[:, 0] * 9.0, q[:, 2] * 9.0, seed=seed + 4)
                    * -3.4 + 0.5), 0.0, 1.0) * float(pits)
    base = np.clip(base * (1.0 - hole * 0.55)[:, None], 0, 1)

    def height(pt):
        qq = pt / s
        # Two scales again: the sandpaper tooth of the cement, and the
        # blowholes, which are an order of magnitude deeper and are what
        # you actually recognise concrete by at arm's length.
        return (noise.fbm(qq[:, 0] * 14.0, qq[:, 1] * 14.0, qq[:, 2] * 14.0,
                          octaves=3, seed=seed + 2) * 0.030
                - np.clip(cells(qq[:, 0] * 9.0, qq[:, 2] * 9.0, seed=seed + 4)
                          * -3.4 + 0.5, 0, 1) * float(pits) * 0.075)

    return Surface(base, 0.86 - agg * 0.18 + (1.0 - broad) * 0.08,
                   normal=bump(p, n, height, float(relief), eps=s * 0.03))


# -- masonry ------------------------------------------------------------------
@material("brick", {
    "length": P(0.215, 0.05, 1.0, "brick length in metres"),
    "height": P(0.065, 0.02, 0.4, "brick height in metres"),
    "joint":  P(0.012, 0.001, 0.06, "mortar joint width in metres"),
    "tone":   P("#9c4a32", doc="the average brick"),
    "spread": P(0.22, 0.0, 1.0, "how much bricks differ from each other"),
    "mortar": P("#b9b3a6", doc="the joint colour"),
    "relief": P(1.0, 0.0, 4.0, "how deeply the joints are raked"),
    "wear":   P(0.3, 0.0, 1.0, "chipping and weathering"),
    "seed":   P(0, 0, 9999, "pick a different wall"),
}, tags=("built", "masonry", "outdoor"),
    doc="stretcher-bond courses with raked mortar joints")
def brick(p, n, length=0.215, height=0.065, joint=0.012, tone="#9c4a32",
          spread=0.22, mortar="#b9b3a6", relief=1.0, wear=0.3, seed=0):
    bl, bh, j = (max(float(x), 1e-4) for x in (length, height, joint))
    base, mor = _rgb(tone), _rgb(mortar)

    def pattern(u, v):
        row = np.floor(v / bh)
        # Stretcher bond: every other course is offset by half a brick, which
        # is the whole reason a wall reads as a wall and not as a grid.
        uu = u / bl + (np.abs(row) % 2.0) * 0.5
        col = np.floor(uu)
        du = np.minimum(uu - col, 1.0 - (uu - col)) * bl
        dv = np.minimum(v / bh - row, 1.0 - (v / bh - row)) * bh
        is_mortar = np.clip(1.0 - (np.minimum(du, dv) - j * 0.5)
                            / (j * 0.5), 0.0, 1.0)
        # Each brick is fired separately and no two match.
        shade = noise.value3(col, row, np.zeros_like(col), seed=seed) - 0.5
        chip = noise.fbm(u * 90.0, v * 90.0, octaves=3, seed=seed + 13)
        face = np.clip(base[None, :] * (1.0 + shade[:, None]
                                        * float(spread) * 1.6)
                       * (0.88 + 0.24 * chip)[:, None], 0, 1)
        rgb = _mix(face, mor * (0.9 + 0.2 * chip)[:, None], is_mortar)
        return np.concatenate([rgb, is_mortar[:, None]], 1)

    out = triplanar(p, n, pattern)
    albedo, m = out[:, :3], out[:, 3]
    w = float(wear)
    albedo = np.clip(albedo * (1.0 - w * 0.12), 0, 1)

    def height_fn(pt):
        # Only the joint depth matters for relief: a raked joint is the
        # shadow line that makes a flat wall look like courses of brick.
        return -triplanar(pt, n, lambda u, v: pattern(u, v)[:, 3]) * j * 0.55

    return Surface(albedo, 0.82 + m * 0.10 + w * 0.06,
                   normal=bump(p, n, height_fn, float(relief), eps=j * 0.6))


@material("tile", {
    "size":   P(0.15, 0.02, 1.2, "tile size in metres"),
    "grout":  P(0.004, 0.0005, 0.03, "grout line width in metres"),
    "tone":   P("#e6eaec", doc="the glaze colour"),
    "spread": P(0.06, 0.0, 0.6, "variation between tiles"),
    "line":   P("#8f8c86", doc="the grout colour"),
    "gloss":  P(0.06, 0.0, 1.0, "0 is a mirror glaze, 1 is unglazed"),
    "relief": P(0.8, 0.0, 4.0, "how far the grout sits below the glaze"),
    "seed":   P(0, 0, 9999, "pick a different batch"),
}, tags=("built", "indoor", "polished"),
    doc="a glazed grid with recessed grout; the glaze is glossy, grout is not")
def tile(p, n, size=0.15, grout=0.004, tone="#e6eaec", spread=0.06,
         line="#8f8c86", gloss=0.06, relief=0.8, seed=0):
    sz, g = max(float(size), 1e-4), max(float(grout), 1e-5)
    base, grt = _rgb(tone), _rgb(line)

    def pattern(u, v):
        cu, cv = np.floor(u / sz), np.floor(v / sz)
        du = np.minimum(u / sz - cu, 1.0 - (u / sz - cu)) * sz
        dv = np.minimum(v / sz - cv, 1.0 - (v / sz - cv)) * sz
        is_grout = np.clip(1.0 - (np.minimum(du, dv) - g * 0.5)
                           / (g * 0.5), 0.0, 1.0)
        shade = noise.value3(cu, cv, np.zeros_like(cu), seed=seed) - 0.5
        face = np.clip(base[None, :] * (1.0 + shade[:, None]
                                        * float(spread)), 0, 1)
        rgb = _mix(face, grt, is_grout)
        return np.concatenate([rgb, is_grout[:, None]], 1)

    out = triplanar(p, n, pattern)
    albedo, m = out[:, :3], out[:, 3]

    def height_fn(pt):
        return -triplanar(pt, n, lambda u, v: pattern(u, v)[:, 3]) * g * 0.8

    # The glaze is the gloss; grout is porous cement and has none of it.
    return Surface(albedo, float(gloss) + m * (0.9 - float(gloss)),
                   normal=bump(p, n, height_fn, float(relief), eps=g * 0.8))


# -- metal --------------------------------------------------------------------
ALLOYS = {
    "steel":     ("#b8bcc0", 0.22),
    "iron":      ("#8e8e8e", 0.38),
    "aluminium": ("#d2d6d8", 0.26),
    "brass":     ("#caa84a", 0.24),
    "copper":    ("#c07a4e", 0.22),
    "gold":      ("#e8bc52", 0.14),
    "chrome":    ("#e2e6ea", 0.05),
}


@material("metal", {
    "alloy":  P("steel", doc="which metal", choices=tuple(ALLOYS)),
    "finish": P("brushed", doc="how it was worked",
                choices=("brushed", "polished", "hammered", "cast")),
    "scale":  P(0.4, 0.02, 4.0, "metres across the finish pattern"),
    "rough":  P(None, 0.0, 1.0, "override the finish's own roughness"),
    "axis":   P("x", doc="brush direction", choices=("x", "y", "z")),
    "relief": P(0.4, 0.0, 3.0, "visible tooling"),
    "seed":   P(0, 0, 9999, "pick a different piece"),
}, tags=("metal", "manmade", "reflective"),
    doc="a metal with a worked finish; specular takes the alloy's colour")
def metal(p, n, alloy="steel", finish="brushed", scale=0.4, rough=None,
          axis="x", relief=0.4, seed=0):
    tint, r0 = ALLOYS.get(alloy, ALLOYS["steel"])
    s = max(float(scale), 1e-3)
    q = p / s
    i = {"x": 0, "y": 1, "z": 2}[axis]
    a, b = [c for c in (0, 1, 2) if c != i]

    def detail(qq):
        if finish == "brushed":
            # Brushing is a directional scratch: high frequency across the
            # stroke, almost none along it.
            return noise.fbm(qq[:, i] * 2.0, qq[:, a] * 240.0,
                             qq[:, b] * 240.0, octaves=3, seed=seed)
        if finish == "hammered":
            return 1.0 - np.clip(cells(qq[:, a] * 5.0, qq[:, b] * 5.0,
                                       seed=seed) * 1.6, 0, 1)
        if finish == "cast":
            return noise.fbm(qq[:, 0] * 10.0, qq[:, 1] * 10.0,
                             qq[:, 2] * 10.0, octaves=4, seed=seed)
        return noise.fbm(qq[:, 0] * 1.5, qq[:, 1] * 1.5, qq[:, 2] * 1.5,
                         octaves=2, seed=seed)          # polished

    d = detail(q)
    albedo = np.clip(_rgb(tint)[None, :] * (0.90 + 0.20 * d)[:, None], 0, 1)
    r = float(r0 if rough is None else rough)
    spread = {"brushed": 0.22, "hammered": 0.14,
              "cast": 0.30, "polished": 0.05}.get(finish, 0.2)
    amp = {"brushed": 0.0008, "hammered": 0.010,
           "cast": 0.004, "polished": 0.0002}.get(finish, 0.002)
    return Surface(albedo, np.clip(r + (d - 0.5) * spread, 0.01, 1.0),
                   metal=np.ones(len(p), np.float32),
                   normal=bump(p, n, lambda pt: detail(pt / s) * amp,
                               float(relief), eps=s * 0.02))


@material("rust", {
    "alloy":   P("iron", doc="the metal underneath", choices=tuple(ALLOYS)),
    "scale":   P(0.22, 0.02, 3.0, "metres across the rust patches"),
    "coverage": P(0.55, 0.0, 1.0, "how much of the metal has gone"),
    "bleed":   P(0.35, 0.0, 1.0, "soft staining around each patch"),
    "fresh":   P("#8a4a22", doc="newly oxidised"),
    "old":     P("#4a2a18", doc="deep, flaking oxide"),
    "relief":  P(1.0, 0.0, 4.0, "flaking you can see"),
    "seed":    P(0, 0, 9999, "pick a different piece"),
}, tags=("metal", "weathered", "outdoor"),
    doc="oxide eating a metal: rusted areas are not metal any more")
def rust(p, n, alloy="iron", scale=0.22, coverage=0.55, bleed=0.35,
         fresh="#8a4a22", old="#4a2a18", relief=1.0, seed=0):
    tint = ALLOYS.get(alloy, ALLOYS["iron"])[0]
    s = max(float(scale), 1e-3)
    q = p / s

    def patch(qq):
        return noise.fbm(qq[:, 0], qq[:, 1], qq[:, 2], octaves=5, seed=seed)

    f = patch(q)
    # Rust advances as a front, not a fade: a sharp edge with a soft stain
    # around it. Blending linearly gives a dirty metal, not a rusted one.
    cut = 1.0 - float(coverage)
    hard = np.clip((f - cut) * 12.0, 0.0, 1.0)
    soft = np.clip((f - cut + 0.12) * 3.0, 0.0, 1.0) * float(bleed)
    m = np.clip(hard + soft * 0.5, 0.0, 1.0)
    grit = noise.fbm(q[:, 0] * 22.0, q[:, 1] * 22.0, q[:, 2] * 22.0,
                     octaves=3, seed=seed + 4)
    oxide = _mix(_rgb(fresh), _rgb(old), np.clip(grit * 1.3 - 0.15, 0, 1))
    albedo = _mix(_rgb(tint)[None, :] * (0.9 + 0.2 * grit)[:, None], oxide, m)

    def height_fn(pt):
        # A function of the point alone. An earlier version averaged the
        # rust mask over the batch, which made the relief depend on how the
        # frame happened to be split into spans of pixels.
        qq = pt / s
        f2 = patch(qq)
        hard2 = np.clip((f2 - cut) * 12.0, 0.0, 1.0)
        g2 = noise.fbm(qq[:, 0] * 22.0, qq[:, 1] * 22.0, qq[:, 2] * 22.0,
                       octaves=3, seed=seed + 4)
        # Oxide occupies more volume than the metal it replaced, so rust
        # stands proud of the surface and flakes; clean metal stays flat.
        return hard2 * (0.004 + g2 * 0.006)

    # The point of the metalness channel: where the oxide is, the metal has
    # stopped being metal, so the specular stops being tinted and the
    # diffuse comes back. A single roughness map cannot say that.
    return Surface(albedo, 0.28 + m * 0.60 + grit * 0.08,
                   metal=1.0 - hard,
                   normal=bump(p, n, height_fn, float(relief), eps=s * 0.02))


@material("fabric", {
    "weave":  P("plain", doc="the weave", choices=("plain", "twill", "satin")),
    "thread": P(0.006, 0.0002, 0.03, "thread pitch in metres"),
    "warp":   P("#3f5a78", doc="the lengthwise thread"),
    "weft":   P(None, doc="the crosswise thread; unset matches the warp"),
    "fuzz":   P(0.35, 0.0, 1.0, "loose fibres lifting off the surface"),
    "sheen":  P(0.30, 0.0, 1.0, "how much the threads catch the light"),
    "relief": P(0.9, 0.0, 4.0, "visible thread structure"),
    "seed":   P(0, 0, 9999, "pick a different bolt"),
}, tags=("soft", "indoor", "organic"),
    doc="interlaced warp and weft; the thread on top catches the light")
def fabric(p, n, weave="plain", thread=0.0022, warp="#3f5a78", weft=None,
           fuzz=0.35, sheen=0.30, relief=0.9, seed=0):
    t = max(float(thread), 1e-5)
    c_warp = _rgb(warp)
    c_weft = c_warp if weft is None else _rgb(weft)

    def pattern(u, v):
        iu, iv = np.floor(u / t), np.floor(v / t)
        # Which thread is on top is the weave. Plain alternates every
        # crossing; twill steps the float along by one each row, which is
        # what gives denim its diagonal; satin floats further still.
        step = {"plain": 1.0, "twill": 1.0, "satin": 3.0}.get(weave, 1.0)
        period = {"plain": 2.0, "twill": 3.0, "satin": 5.0}.get(weave, 2.0)
        over = ((iu + iv * step) % period) < 1.0
        # Each thread is round, so it is brightest along its spine.
        fu = np.abs((u / t - iu) - 0.5) * 2.0
        fv = np.abs((v / t - iv) - 0.5) * 2.0
        round_u = np.sqrt(np.clip(1.0 - fu ** 2, 0, 1))
        round_v = np.sqrt(np.clip(1.0 - fv ** 2, 0, 1))
        lift = np.where(over, round_v, round_u)
        rgb = np.where(over[:, None], c_weft[None, :], c_warp[None, :])
        rgb = rgb * (0.70 + 0.45 * lift)[:, None]
        return np.concatenate([rgb, lift[:, None]], 1)

    out = triplanar(p, n, pattern)
    albedo, lift = out[:, :3], out[:, 3]
    hair = noise.fbm(p[:, 0] / t * 0.9, p[:, 1] / t * 0.9, p[:, 2] / t * 0.9,
                     octaves=3, seed=seed)
    albedo = np.clip(albedo * (1.0 + (hair - 0.5) * float(fuzz) * 0.5)[:, None],
                     0, 1)

    def height_fn(pt):
        return triplanar(pt, n, lambda u, v: pattern(u, v)[:, 3]) * t * 0.45

    # Cloth is rough, but the crown of each thread is not: that difference
    # is the sheen, and a single roughness number cannot produce it.
    r = 0.95 - lift * float(sheen) * 0.45 - hair * float(fuzz) * 0.05
    return Surface(albedo, r,
                   normal=bump(p, n, height_fn, float(relief), eps=t * 0.4))


@material("leather", {
    "scale":  P(0.03, 0.002, 0.3, "metres across the grain cells"),
    "tone":   P("#6b4228", doc="the dye"),
    "pores":  P(0.6, 0.0, 1.0, "depth of the natural grain"),
    "creases": P(0.4, 0.0, 1.0, "folding and wear lines"),
    "polish": P(0.45, 0.0, 1.0, "0 is patent, 1 is raw suede"),
    "relief": P(1.0, 0.0, 4.0, "visible grain"),
    "seed":   P(0, 0, 9999, "pick a different hide"),
}, tags=("soft", "organic", "indoor"),
    doc="a cellular grain with creases; the cells are the point")
def leather(p, n, scale=0.03, tone="#6b4228", pores=0.6, creases=0.4,
            polish=0.45, relief=1.0, seed=0):
    s = max(float(scale), 1e-4)

    def grain(pt):
        q = pt / s
        # Leather grain is cellular -- a mosaic of pebbles with valleys
        # between them. Layered noise gives hills, which reads as plastic.
        c = triplanar(q, n, lambda u, v: cells(u, v, seed=seed))
        crease = noise.turbulence(q[:, 0] * 0.3, q[:, 1] * 0.3,
                                  q[:, 2] * 0.3, octaves=4, seed=seed + 2)
        return (c * float(pores)
                - np.clip(1.0 - crease * 2.4, 0, 1) * float(creases) * 0.8)

    g = grain(p)
    gn = np.clip(g * 1.2 + 0.25, 0.0, 1.0)
    albedo = np.clip(_rgb(tone)[None, :] * (0.72 + 0.50 * gn)[:, None], 0, 1)
    # The high points of the grain take the polish; the valleys stay matte.
    return Surface(albedo, float(polish) + (1.0 - gn) * 0.35,
                   normal=bump(p, n, lambda pt: grain(pt) * s * 0.30,
                               float(relief), eps=s * 0.18))


# -- living and loose ---------------------------------------------------------
@material("foliage", {
    "scale":  P(0.07, 0.005, 0.6, "metres across one leaf"),
    "young":  P("#6fa32f", doc="new growth"),
    "mature": P("#2f5d1e", doc="older leaves"),
    "autumn": P(0.0, 0.0, 1.0, "how far the season has turned"),
    "spread": P(0.5, 0.0, 1.0, "how much leaves differ from each other"),
    "depth":  P(0.55, 0.0, 1.0, "shadow in the gaps between leaves"),
    "wax":    P(0.45, 0.0, 1.0, "cuticle gloss"),
    "relief": P(0.8, 0.0, 3.0, "visible leaf edges"),
    "seed":   P(0, 0, 9999, "pick a different canopy"),
}, tags=("natural", "organic", "outdoor"),
    doc="a canopy of individual leaves, each its own green, dark in the gaps")
def foliage(p, n, scale=0.07, young="#6fa32f", mature="#2f5d1e", autumn=0.0,
            spread=0.5, depth=0.55, wax=0.45, relief=0.8, seed=0):
    s = max(float(scale), 1e-4)

    def leaves(pt):
        # Each cell is one leaf and holds its own colour to its own edge.
        # A canopy is not a green surface with noise on it: it is many
        # discrete leaves at slightly different angles, and the darkness
        # between them is most of what the eye uses to read depth.
        return triplanar(pt / s, n,
                         lambda u, v: np.stack(
                             cells(u, v, seed=seed, ids=True), 1))

    out = leaves(p)
    d, leaf = out[:, 0], out[:, 1]
    # Older leaves sit deeper in the canopy and get less light.
    age = np.clip(leaf * 1.2 - 0.1, 0.0, 1.0)
    albedo = _mix(_rgb(young), _rgb(mature), age)
    albedo = albedo * (1.0 + (leaf - 0.5) * float(spread) * 0.5)[:, None]
    if float(autumn) > 0:
        turn = np.clip((leaf * 1.4 - 0.2) * float(autumn), 0, 1)
        albedo = _mix(albedo, np.array([0.78, 0.44, 0.10], np.float32), turn)
    # The gap between leaves is where the canopy's own shadow lives.
    gap = np.clip(d * 1.9, 0.0, 1.0)
    albedo = np.clip(albedo * (1.0 - (1.0 - gap) * 0.0
                               - np.clip(d * 2.6 - 1.0, 0, 1)
                               * float(depth) * 0.75)[:, None], 0, 1)
    return Surface(albedo,
                   0.80 - float(wax) * 0.50 * (1.0 - age * 0.55) + gap * 0.10,
                   normal=bump(p, n, lambda pt: -leaves(pt)[:, 0] * s * 0.35,
                               float(relief), eps=s * 0.12))


@material("sand", {
    "scale":  P(0.0012, 0.0002, 0.02, "grain size in metres"),
    "tone":   P("#cdb183", doc="the dry sand colour"),
    "damp":   P(0.0, 0.0, 1.0, "wet sand is darker and glossier"),
    "ripple": P(0.4, 0.0, 1.0, "wind ripples"),
    "period": P(0.09, 0.01, 1.0, "metres between ripple crests"),
    "relief": P(1.0, 0.0, 4.0, "visible grain and ripple"),
    "seed":   P(0, 0, 9999, "pick a different dune"),
}, tags=("natural", "outdoor", "rough", "granular"),
    doc="individual grains over wind ripples; the ripple does the work")
def sand(p, n, scale=0.0012, tone="#cdb183", damp=0.0, ripple=0.4,
         period=0.09, relief=1.0, seed=0):
    s = max(float(scale), 1e-5)
    per = max(float(period), 1e-3)

    def surf(pt):
        # Two scales: the grain you see up close and the ripple you see
        # from standing height. Only having one is why CG sand looks wrong
        # at exactly one distance.
        grain = noise.fbm(pt[:, 0] / s, pt[:, 1] / s, pt[:, 2] / s,
                          octaves=2, seed=seed) * s * 1.2
        wander = noise.fbm(pt[:, 0] / per * 0.3, pt[:, 2] / per * 0.3,
                           octaves=3, seed=seed + 5)
        wave = np.sin((pt[:, 0] / per + wander * 1.5) * 2.0 * np.pi)
        return grain + wave * per * 0.04 * float(ripple)

    g = noise.fbm(p[:, 0] / s, p[:, 1] / s, p[:, 2] / s, octaves=2, seed=seed)
    d = float(damp)
    base = _rgb(tone) * (1.0 - d * 0.42)
    albedo = np.clip(base[None, :] * (0.88 + 0.26 * g)[:, None], 0, 1)
    # Water fills the gaps between grains, so wet sand is both darker and
    # much glossier -- one parameter moving two channels in opposite ways.
    return Surface(albedo, (0.94 - d * 0.55) - g * 0.06,
                   normal=bump(p, n, surf, float(relief), eps=s * 1.5))


@material("water", {
    "tint":   P("#2d5f6e", doc="the body colour"),
    "scale":  P(0.9, 0.05, 20.0, "metres between the main crests"),
    "chop":   P(0.5, 0.0, 1.0, "how broken the surface is"),
    "relief": P(1.0, 0.0, 6.0, "wave steepness"),
    "foam":   P(0.0, 0.0, 1.0, "white water on the crests"),
    "phase":  P(0.0, 0.0, 1000.0, "advance this with time to animate"),
    "seed":   P(0, 0, 9999, "pick a different sea"),
}, tags=("natural", "outdoor", "reflective", "animated"),
    doc="summed travelling waves; animate by advancing phase with time")
def water(p, n, tint="#2d5f6e", scale=0.9, chop=0.5, relief=1.0, foam=0.0,
          phase=0.0, seed=0):
    s = max(float(scale), 1e-3)
    ph = float(phase)

    def waves(pt):
        q = pt / s
        # Three travelling trains at different angles and speeds. One sine
        # is a corrugated roof; the interference between several is what
        # makes water stop looking like a pattern.
        h = 0.0
        for k, (ang, f, a) in enumerate(((0.0, 1.0, 1.0),
                                         (2.1, 1.7, 0.55),
                                         (4.0, 2.9, 0.3))):
            dx, dz = np.cos(ang), np.sin(ang)
            h = h + np.sin((q[:, 0] * dx + q[:, 2] * dz) * f
                           * 2.0 * np.pi + ph * f) * a
        churn = noise.fbm(q[:, 0] * 3.0 + ph * 0.1, q[:, 2] * 3.0,
                          octaves=4, seed=seed) - 0.5
        return (h / 1.85 + churn * float(chop) * 1.2) * s * 0.05

    h = waves(p)
    albedo = np.tile(_rgb(tint), (len(p), 1))
    if float(foam) > 0:
        crest = np.clip((h / (s * 0.05) - 0.45) * 2.4, 0, 1) * float(foam)
        albedo = _mix(albedo, np.array([0.93, 0.95, 0.96], np.float32), crest)
    # Water is a dielectric, not a metal, and it is very nearly smooth: all
    # of its appearance comes from the normal, which is why `relief` is the
    # parameter that matters here and `roughness` barely moves.
    return Surface(albedo, 0.04 + float(chop) * 0.05,
                   normal=bump(p, n, waves, float(relief), eps=s * 0.02))


@material("plastic", {
    "tone":   P("#cf3b2f", doc="the pigment"),
    "gloss":  P(0.25, 0.0, 1.0, "0 is piano lacquer, 1 is matte ABS"),
    "peel":   P(0.3, 0.0, 1.0, "orange-peel texture from the mould"),
    "scale":  P(0.02, 0.002, 0.3, "metres across the peel"),
    "relief": P(0.5, 0.0, 3.0, "how visible the peel is"),
    "seed":   P(0, 0, 9999, "pick a different moulding"),
}, tags=("manmade", "indoor", "smooth"),
    doc="pigmented polymer with mould texture; the honest control case")
def plastic(p, n, tone="#cf3b2f", gloss=0.25, peel=0.3, scale=0.02,
            relief=0.5, seed=0):
    s = max(float(scale), 1e-4)

    def skin(pt):
        q = pt / s
        return noise.fbm(q[:, 0], q[:, 1], q[:, 2], octaves=3,
                         seed=seed) * s * 0.06

    k = noise.fbm(p[:, 0] / s, p[:, 1] / s, p[:, 2] / s, octaves=3, seed=seed)
    # A uniform surface, on purpose. This is the material to reach for when
    # something should look moulded, and the one to compare against when
    # asking whether another material is doing any work.
    albedo = np.clip(_rgb(tone)[None, :] * (0.97 + 0.06 * k)[:, None], 0, 1)
    return Surface(albedo, float(gloss) + k * float(peel) * 0.10,
                   normal=bump(p, n, skin, float(relief) * float(peel),
                               eps=s * 0.1))


def apply(asset, name, parts=None, tint=False, **params):
    """Give every part of an asset a procedural material, in place.

    `parts` selects by index if you only want some of them -- a trunk is
    bark and a crown is foliage, and giving both the same surface is how a
    composed scene gives itself away. With `tint`, each part keeps its own
    colour as a stain over the material; without it, the material's own
    colours win, which is almost always what you want.
    """
    mat = make(name, **params)
    chosen = range(len(asset.parts)) if parts is None else parts
    for i in chosen:
        part = asset.parts[i]
        m = make(name, color=part.material.color if tint else "#ffffff",
                 **params)
        m.specular = part.material.specular
        part.material = m
    return asset if chosen else mat


# -- seeing them --------------------------------------------------------------
def preview(name, width=256, height=256, ss=2, radius=0.5, **params):
    """One material on a sphere standing on a floor of the same material.

    Both halves earn their place. The sphere shows the light response --
    where the highlight sits and how wide it is, which is the half a flat
    swatch cannot show. The floor shows the pattern running flat and
    unforeshortened, which is the half a sphere ruins.
    """
    from . import post

    mat = make(name, **params)
    st = three.Stage(camera=three.Camera(position=(0.0, 0.95, 2.05),
                                         target=(0.0, 0.42, 0.0), fov=38.0),
                     ambient="#5b6a86", ground="#2a2520",
                     ambient_strength=0.42)
    # A metal is mostly a picture of its surroundings, so a material sheet
    # with no sky defined tells you very little about half the library.
    st.set_sky(top="#2b4a78", horizon="#b9c9de", sun=(-0.55, 0.85, 0.45),
               sun_size=5.0, ground="#2b2620")
    st.add(three.uv_sphere(float(radius), 64, 48), mat,
           three.translation(0.0, float(radius), 0.0))
    st.add(three.plane(3.2, 3.2), mat)
    st.lights = [
        three.Light(direction=(-0.55, -0.85, -0.45), color="#fff4e2",
                    intensity=1.25, shadows=True, shadow_radius=1.8),
        three.Light(direction=(0.7, -0.25, 0.4), color="#8fb4e8",
                    intensity=0.40),
    ]
    rgb, depth = three.render(st, int(width), int(height), ss=int(ss))
    return post.finish(rgb, depth)


def sheet(only=None, tag=None, cell=240, cols=5, ss=1, label=True):
    """Every material on one labelled sheet: the catalogue, as a picture.

    One vision call to see fourteen materials, which is the whole economics
    of this toolkit applied to its own library.
    """
    import math as _m

    from PIL import Image, ImageDraw

    from .canvas import load_font
    picks = list(only) if only else [
        n for n, s in sorted(REGISTRY.items())
        if tag is None or tag in s.tags]
    picks = [n for n in picks if n in REGISTRY]
    if not picks:
        raise ValueError(f"no materials match tag={tag!r}")
    cols = max(int(cols), 1)
    rows = _m.ceil(len(picks) / cols)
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
