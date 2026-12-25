# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parametric assets: compose a scene instead of authoring every polygon.

This is the layer that makes "an agent writes a video" a sentence rather than a
thousand lines. Everything below it renders geometry; nothing below it *knows
what a tree is*. A model asked to put a pine on a hillside either invents a
few hundred vertices -- slowly, and wrongly -- or it asks this module for a
pine and spends its tokens on the shot instead.

Three properties make that work, and each is tested:

  * **Enumerable.** `catalog()` is a complete machine-readable manifest: every
    asset, every parameter, its default, its range and its units. A model asks
    what exists before inventing it. An asset that is not in the catalogue
    cannot be built, and one that is in the catalogue can always be built from
    its defaults alone.
  * **Fittable.** `space(name)` returns exactly the `{param: (lo, hi)}` dict
    that `solve.fit` consumes. Asset parameters are therefore *searchable*:
    point the solver at a photograph of a real tree and it will find the
    height, lean and branch density that match it. This is the provenance
    answer to diffusion -- the shape comes from measurement, not from a
    sampled prior.
  * **Placeable.** Every asset reports its own `bounds` and named `anchors`,
    and stands with its base on y=0. Putting a bird on a branch or a hat on a
    head is looking up a point, not guessing a coordinate.

```python
from skarla import assets, three

stage = three.Stage()
assets.make("ground", size=40.0).place(stage)
pine = assets.make("tree", height=6.0, species="pine", seed=3)
pine.place(stage, at=(2.0, 0.0, -8.0), facing=30.0)
assets.make("rock", size=1.2, seed=7).place(stage, at=(-1.5, 0.0, -5.0))
```

Assets are **deterministic**: the same parameters and seed give byte-identical
geometry, every time, on any machine. Without that the solver cannot search
them and the critic cannot compare two renders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .. import three

__all__ = ["P", "Part", "Asset", "asset", "catalog", "make", "space",
           "names", "tags", "describe", "REGISTRY", "Spec", "fit_height",
           "ground_it", "tapered", "capsule", "rng_for", "mat"]

EPS = 1e-9


@dataclass(frozen=True)
class P:
    """One parameter of an asset: what it means and what values are sensible.

    `lo`/`hi` are not validation for its own sake -- they are the search space
    the solver explores, so they must describe the range over which the asset
    stays a believable example of itself, not the range that merely avoids a
    crash.
    """
    default: object
    lo: float | None = None
    hi: float | None = None
    doc: str = ""
    choices: tuple = ()

    @property
    def numeric(self) -> bool:
        """Searchable by the solver.

        A default of None means "take it from the named pose/preset instead",
        and such a parameter is still numeric: giving the solver a range to
        explore is the whole reason it has one.
        """
        if self.lo is None or self.hi is None:
            return False
        return self.default is None or (
            isinstance(self.default, (int, float))
            and not isinstance(self.default, bool))

    def clamp(self, v):
        """Coerce a value into range. Agents send nonsense; forgive it."""
        if v is None and self.default is None:
            return None                     # left unset on purpose
        if self.choices:
            return v if v in self.choices else self.default
        if isinstance(self.default, bool):
            return bool(v)
        if self.numeric:
            try:
                v = float(v)
            except (TypeError, ValueError):
                return self.default
            if not math.isfinite(v):
                return self.default
            return min(max(v, float(self.lo)), float(self.hi))
        return v

    def as_json(self) -> dict:
        d = {"default": self.default}
        if self.default is None:
            d["unset_means"] = "taken from the preset"
        if self.numeric:
            d["range"] = [self.lo, self.hi]
        if self.choices:
            d["choices"] = list(self.choices)
        if self.doc:
            d["doc"] = self.doc
        return d


@dataclass
class Part:
    """One piece of an asset: a mesh, its material, and where it sits."""
    mesh: three.Mesh
    material: three.Material
    matrix: np.ndarray = field(default_factory=three.identity)

    def world_verts(self, outer=None) -> np.ndarray:
        m = self.matrix if outer is None else outer @ self.matrix
        return three.apply(m, self.mesh.verts)


@dataclass
class Asset:
    """A built asset: its parts, where it reaches, and its named points."""
    name: str
    parts: list
    params: dict
    anchors: dict = field(default_factory=dict)

    @property
    def bounds(self) -> tuple:
        """(lo, hi) corners of the real bounding box, parts' matrices applied."""
        if not self.parts:
            z = np.zeros(3)
            return z, z.copy()
        v = np.concatenate([p.world_verts() for p in self.parts])
        return v.min(axis=0), v.max(axis=0)

    @property
    def size(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo

    @property
    def n_tris(self) -> int:
        return sum(p.mesh.n_tris for p in self.parts)

    def anchor(self, key, at=(0.0, 0.0, 0.0), facing=0.0, scale=1.0):
        """Where a named point ends up once the asset is placed.

        Lets you stand a figure on a rock or hang a lamp from a post without
        re-deriving the arithmetic at every call site.
        """
        if key not in self.anchors:
            raise KeyError(f"{self.name!r} has no anchor {key!r}; "
                           f"have {sorted(self.anchors)}")
        m = _placement(at, facing, scale)
        return three.apply(m, np.asarray([self.anchors[key]], np.float32))[0]

    def surface_y(self, x, z, default=None):
        """Height of this asset's surface directly above or below (x, z).

        A downward ray against every triangle, taking the highest hit. On
        undulating ground, placing anything at y=0 either buries it or floats
        it, and an agent cannot see which; this turns "on the ground" into a
        number. Returns `default` if nothing is above or below that point.
        """
        best = -np.inf
        px, pz = float(x), float(z)
        for part in self.parts:
            v = part.world_verts()
            f = part.mesh.faces
            a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
            # Barycentric test in the XZ plane, vectorised over triangles.
            d = ((b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0])
                 + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2]))
            ok = np.abs(d) > 1e-12
            if not ok.any():
                continue
            d = np.where(ok, d, 1.0)
            w0 = (((b[:, 2] - c[:, 2]) * (px - c[:, 0])
                   + (c[:, 0] - b[:, 0]) * (pz - c[:, 2])) / d)
            w1 = (((c[:, 2] - a[:, 2]) * (px - c[:, 0])
                   + (a[:, 0] - c[:, 0]) * (pz - c[:, 2])) / d)
            w2 = 1.0 - w0 - w1
            inside = ok & (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
            if not inside.any():
                continue
            y = (w0 * a[:, 1] + w1 * b[:, 1] + w2 * c[:, 1])[inside]
            best = max(best, float(y.max()))
        return default if best == -np.inf else best

    def on(self, x, z, default=0.0) -> tuple:
        """`(x, y, z)` on this asset's surface -- pass it straight to place()."""
        return (float(x), self.surface_y(x, z, default), float(z))

    def place(self, stage: three.Stage, at=(0.0, 0.0, 0.0), facing=0.0,
              scale=1.0) -> list:
        """Add every part to a stage. `facing` is degrees about Y."""
        m = _placement(at, facing, scale)
        return [stage.add(p.mesh, p.material, m @ p.matrix) for p in self.parts]

    def __repr__(self):
        s = self.size
        return (f"<Asset {self.name} {len(self.parts)} parts "
                f"{self.n_tris} tris {s[0]:.2f}x{s[1]:.2f}x{s[2]:.2f}>")


def _placement(at, facing, scale) -> np.ndarray:
    return (three.translation(*[float(x) for x in at])
            @ three.rotation((0, 1, 0), float(facing))
            @ three.scaling(float(scale)))


@dataclass
class Spec:
    """A registered asset: how to build it and what it takes."""
    name: str
    doc: str
    params: dict
    build: object
    anchors: tuple = ()
    tags: tuple = ()

    def defaults(self) -> dict:
        return {k: p.default for k, p in self.params.items()}

    def resolve(self, given: dict) -> dict:
        """Defaults, overridden by whatever was given, clamped into range.

        Unknown keys are dropped rather than raising: a model that invents
        `colour=` should still get a tree.
        """
        out = self.defaults()
        for k, v in (given or {}).items():
            if k in self.params:
                out[k] = self.params[k].clamp(v)
        return out

    def space(self) -> dict:
        return {k: (float(p.lo), float(p.hi))
                for k, p in self.params.items() if p.numeric}

    def as_json(self) -> dict:
        return {"doc": self.doc,
                "params": {k: p.as_json() for k, p in self.params.items()},
                "anchors": list(self.anchors),
                "tags": list(self.tags),
                "fittable": sorted(self.space())}


REGISTRY: dict[str, Spec] = {}


def asset(name, doc, anchors=(), tags=(), **params):
    """Register an asset builder.

    The builder is called with every parameter as a keyword, already
    defaulted and clamped, and returns a list of `Part` or an `Asset`.
    """
    def deco(fn):
        bad = [k for k, v in params.items() if not isinstance(v, P)]
        if bad:
            raise TypeError(f"asset {name!r}: parameters {bad} must be P(...)")
        REGISTRY[name] = Spec(name, doc, dict(params), fn,
                              tuple(anchors), tuple(tags))
        return fn
    return deco


def names(tag=None) -> list:
    return sorted(k for k, s in REGISTRY.items()
                  if tag is None or tag in s.tags)


def tags() -> list:
    return sorted({t for s in REGISTRY.values() for t in s.tags})


def catalog(tag=None) -> dict:
    """The manifest: every asset an agent may build, and how.

    This is the whole point of the module. A model reads this once and then
    composes, instead of inventing geometry it cannot verify.
    """
    return {k: REGISTRY[k].as_json() for k in names(tag)}


def describe(name) -> str:
    """One asset as readable text, for a model with no room for JSON."""
    s = _spec(name)
    out = [f"{s.name}: {s.doc}"]
    if s.tags:
        out.append(f"  tags: {', '.join(s.tags)}")
    for k, p in sorted(s.params.items()):
        bits = [f"default {p.default!r}"]
        if p.numeric:
            bits.append(f"range {p.lo:g}..{p.hi:g}")
        if p.choices:
            bits.append("one of " + "/".join(map(str, p.choices)))
        line = f"  {k}: {', '.join(bits)}"
        if p.doc:
            line += f" -- {p.doc}"
        out.append(line)
    if s.anchors:
        out.append(f"  anchors: {', '.join(s.anchors)}")
    return "\n".join(out)


def space(name) -> dict:
    """The numeric parameters as a `solve.fit` search space."""
    return _spec(name).space()


def _spec(name) -> Spec:
    if name not in REGISTRY:
        raise KeyError(f"no asset {name!r}; have {', '.join(names())}")
    return REGISTRY[name]


def make(name, **params) -> Asset:
    """Build an asset. Unknown parameters are ignored, bad ones clamped."""
    s = _spec(name)
    p = s.resolve(params)
    built = s.build(**p)
    a = built if isinstance(built, Asset) else Asset(name, list(built), p)
    a.name, a.params = name, p
    _declared = set(s.anchors)
    missing = _declared - set(a.anchors)
    if missing:
        raise AssertionError(f"asset {name!r} declares anchors "
                             f"{sorted(missing)} but did not provide them")
    return a


# -- helpers for building assets ---------------------------------------------
def rng_for(seed) -> np.random.Generator:
    """Every asset draws from here, so the same seed is the same asset."""
    return np.random.default_rng(int(seed) & 0x7FFFFFFF)


def ground_it(parts) -> list:
    """Drop parts so the lowest point sits exactly on y=0.

    Assets stand on the ground by convention, which is what makes `place(at=
    (x, 0, z))` do the obvious thing rather than burying or floating a thing.
    """
    if not parts:
        return parts
    v = np.concatenate([p.world_verts() for p in parts])
    dy = float(v[:, 1].min())
    if abs(dy) < EPS:
        return parts
    lift = three.translation(0.0, -dy, 0.0)
    for p in parts:
        p.matrix = lift @ p.matrix
    return parts


def fit_height(parts, h) -> list:
    """Scale parts uniformly so the asset is exactly `h` tall, then ground it.

    A parameter called `height` has to *be* the height, or the catalogue is
    lying and every number the solver recovers maps to something else. Built
    geometry overshoots by whatever sits on top -- a pine's final cone, a
    figure's crown -- so it is measured and corrected rather than hand-tuned.
    """
    if not parts:
        return parts
    v = np.concatenate([p.world_verts() for p in parts])
    cur = float(v[:, 1].max() - v[:, 1].min())
    if cur > EPS and abs(cur - float(h)) > EPS:
        k = three.scaling(float(h) / cur)
        for p in parts:
            p.matrix = k @ p.matrix
    return ground_it(parts)


def tapered(r0=0.5, r1=0.2, h=1.0, segs=12, cap=True) -> three.Mesh:
    """A cone frustum: the workhorse for trunks, limbs, posts and pots.

    `three.cylinder` is a constant radius, and almost nothing in nature is.
    Base at y=0, top at y=h.

    Caps carry their own vertices so they stay flat while the side stays
    smooth, and every normal is analytic. Relying on `orient_to_normals` here
    does not work: it repairs faces by comparing them with vertex normals
    averaged from those same faces, so when a whole cap is wound backwards the
    reference is wrong too and the error survives -- which is exactly how the
    first version of this shipped a barrel you could see the inside of.
    """
    segs = max(int(segs), 3)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False, dtype=np.float32)
    c, s = np.cos(th), np.sin(th)
    bot = np.stack([c * r0, np.zeros(segs, np.float32), s * r0], 1)
    top = np.stack([c * r1, np.full(segs, h, np.float32), s * r1], 1)
    # Outward normal of the frustum wall: (h cos, r0 - r1, h sin), normalised.
    side_n = three.normalize(
        np.stack([c * h, np.full(segs, float(r0 - r1), np.float32), s * h], 1))

    v = [bot, top]
    n = [side_n, side_n]
    f = []
    for i in range(segs):
        j = (i + 1) % segs
        f += [[i, segs + i, j], [j, segs + i, segs + j]]

    if cap:
        base = 2 * segs
        v += [bot, np.array([[0, 0, 0]], np.float32),
              top, np.array([[0, h, 0]], np.float32)]
        down = np.tile(np.array([0, -1, 0], np.float32), (segs + 1, 1))
        up = np.tile(np.array([0, 1, 0], np.float32), (segs + 1, 1))
        n += [down, up]
        bc, tc = base + segs, base + 2 * segs + 1
        for i in range(segs):
            j = (i + 1) % segs
            f.append([bc, base + i, base + j])                  # faces -Y
            f.append([tc, base + segs + 1 + j,
                      base + segs + 1 + i])                     # faces +Y

    m = three.Mesh(np.concatenate(v), np.array(f, np.int32),
                   normals=np.concatenate(n))
    return m


def capsule(r=0.2, h=1.0, segs=10, rings=6) -> three.Mesh:
    """A limb: a cylinder with hemispherical ends, spanning exactly y=0..h.

    The caps are *inside* the length, not added to it, so `capsule(r, L)` is L
    long just as `tapered(r0, r1, L)` is -- a limb chain can be built by
    stacking lengths without each joint drifting by a radius. A capsule
    shorter than its own diameter degenerates to a sphere rather than
    inverting.
    """
    segs, rings = max(int(segs), 3), max(int(rings), 2)
    r = min(float(r), float(h) / 2.0)
    th = np.linspace(0, 2 * np.pi, segs, endpoint=False, dtype=np.float32)
    c, s = np.cos(th), np.sin(th)
    rows = []                                   # (radius, y, normal centre y)
    for k in range(rings + 1):                  # bottom hemisphere: 0 -> r
        a = (np.pi / 2) * k / rings
        rows.append((math.sin(a) * r, r - math.cos(a) * r))
    for k in range(rings + 1):                  # top hemisphere: h-r -> h
        a = (np.pi / 2) * k / rings
        rows.append((math.cos(a) * r, h - r + math.sin(a) * r))
    v = np.concatenate([np.stack([c * rr, np.full(segs, yy, np.float32),
                                  s * rr], 1) for rr, yy in rows])
    f = []
    for row in range(len(rows) - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a, b = row * segs + i, row * segs + j
            d, e = (row + 1) * segs + i, (row + 1) * segs + j
            f += [[a, d, b], [b, d, e]]
    # Analytic normals: from the axis segment, so the caps are spherical and
    # the barrel is cylindrical, with no seam between them.
    axis_y = np.clip(v[:, 1], r, max(h - r, r))
    m = three.Mesh(v, np.array(f, np.int32))
    m.normals = three.normalize(
        v - np.stack([np.zeros(len(v), np.float32), axis_y,
                      np.zeros(len(v), np.float32)], 1))
    return m


def mat(color, **kw) -> three.Material:
    return three.Material(color=color, **kw)


# Importing the categories registers them. Kept at the bottom so the helpers
# above are defined by the time each module is executed.
from . import flora, built, props, figures, moves   # noqa: E402,F401
