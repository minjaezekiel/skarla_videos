# SPDX-License-Identifier: AGPL-3.0-or-later
"""Signed distance fields: procedural *structure*, not just procedural texture.

Noise and trigonometry are a vocabulary of fields -- clouds, terrain, marble,
water, plasma. They give a surface a look. What they cannot give you is a
subject, because noise has no notion of a part, a joint or a silhouette. No
stack of sine waves produces an astronaut.

A signed distance field does. It is a function from a point to how far that
point is from the nearest surface: negative inside, zero on the skin, positive
outside. From that one float you get, with no mesh, no triangles and no UV map:

  * **structure**, by combining primitives with exact booleans;
  * **surface normals**, by taking the gradient;
  * **rendering**, by sphere tracing -- step along a ray by the distance, which
    is guaranteed safe, so rays leap through empty space;
  * **collision**, from the identical quantity, which is why this module and
    `constrain.py` need no adapter between them.

That last point is worth stating plainly, because it is the same algorithm
twice. Sphere tracing advances a ray by the largest step that provably cannot
pass through a surface. Conservative advancement advances a *body* by the
largest step that provably cannot pass through an obstacle. They are one idea,
and an SDF is the oracle both of them want.

An SDF here is just a callable: `f(p) -> d`, where `p` is an array of points
shaped `(..., N)` and `d` comes back shaped `(...)`. Everything composes:

    from skarla import sdf

    body = sdf.smooth_union(
        sdf.translate(sdf.sphere(0.45), (0, 1.55, 0)),       # helmet
        sdf.translate(sdf.rounded_box((0.8, 1.1, 0.5), 0.18), (0, 0.85, 0)),
        k=0.12)

    img = sdf.render(body, width=480, height=270)

Primitives work in **any dimension** -- `sphere` is a circle in 2D and a ball
in 3D -- so the same code serves the 2D constraint world and the 3D renderer.

## The one thing to be careful about

Most of these functions return a *true* distance, and sphere tracing depends on
it: if a field ever reports a larger distance than the real one, a ray can step
straight through a surface and the image grows holes. Three operations break
that guarantee, and each is marked below:

  * `displace` adds noise to the distance;
  * `twist` and `bend` distort the domain non-rigidly;
  * non-uniform `scale`.

For any of those, march with `step_scale` below 1 (0.5 is usually enough). The
functions do not silently correct it, because the right factor depends on how
hard you distorted the field, and a wrong guess shows up as holes rather than
as an error.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .three import Camera, Light, Material, Mesh, look_at, normalize

__all__ = [
    # primitives
    "sphere", "box", "rounded_box", "capsule", "cylinder", "torus", "plane",
    "hexagon",
    # combination
    "union", "intersect", "subtract", "smooth_union", "smooth_subtract",
    "smooth_intersect",
    # placement and distortion
    "translate", "rotate", "scale", "repeat", "mirror", "shell", "round_off",
    "twist", "bend", "displace", "elongate",
    # use
    "bound", "near_surface",
    "normal", "raymarch", "render", "clearance", "contact", "occupancy",
    "Hit",
]

EPS = 1e-9


def _p(x) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a if a.ndim else a.reshape(1)


# ---- primitives -------------------------------------------------------------
# Each works in any number of dimensions unless its shape is inherently 3D.
def sphere(radius=1.0):
    """A ball in 3D, a circle in 2D. The exact distance, in any dimension."""
    r = float(radius)
    def f(p):
        return np.sqrt(np.sum(np.asarray(p, np.float64) ** 2, axis=-1)) - r
    return f


def box(size=(1.0, 1.0, 1.0)):
    """An axis-aligned box given by its full extent, not its half-extent."""
    h = np.asarray(size, np.float64) / 2.0
    def f(p):
        q = np.abs(np.asarray(p, np.float64)) - h
        outside = np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1))
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside
    return f


def rounded_box(size=(1.0, 1.0, 1.0), radius=0.1):
    """A box with rounded corners -- the workhorse for limbs and torsos."""
    r = float(radius)
    h = np.asarray(size, np.float64) / 2.0 - r
    def f(p):
        q = np.abs(np.asarray(p, np.float64)) - h
        outside = np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1))
        inside = np.minimum(np.max(q, axis=-1), 0.0)
        return outside + inside - r
    return f


def capsule(a=(0.0, 0.0, 0.0), b=(0.0, 1.0, 0.0), radius=0.25):
    """A rounded cylinder between two points: the natural limb segment.

    Because it is defined by its endpoints, a skeleton drives it directly --
    move the joint, move the capsule, and the field stays an exact distance.
    """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ab = b - a
    denom = float(ab @ ab)
    r = float(radius)
    def f(p):
        p = np.asarray(p, np.float64)
        if denom <= EPS:
            return np.sqrt(np.sum((p - a) ** 2, axis=-1)) - r
        t = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)[..., None]
        return np.sqrt(np.sum((p - (a + t * ab)) ** 2, axis=-1)) - r
    return f


def cylinder(height=1.0, radius=0.5):
    """A capped cylinder along y. 3D only."""
    hh, r = float(height) / 2.0, float(radius)
    def f(p):
        p = np.asarray(p, np.float64)
        d_r = np.hypot(p[..., 0], p[..., 2]) - r
        d_y = np.abs(p[..., 1]) - hh
        return (np.minimum(np.maximum(d_r, d_y), 0.0)
                + np.hypot(np.maximum(d_r, 0.0), np.maximum(d_y, 0.0)))
    return f


def torus(major=1.0, minor=0.3):
    """A ring in the xz plane. 3D only."""
    R, r = float(major), float(minor)
    def f(p):
        p = np.asarray(p, np.float64)
        return np.hypot(np.hypot(p[..., 0], p[..., 2]) - R, p[..., 1]) - r
    return f


def plane(normal_=(0.0, 1.0, 0.0), offset=0.0):
    """A half-space. The ground, a wall, or a slicing surface for booleans."""
    n = np.asarray(normal_, np.float64)
    n = n / max(float(np.linalg.norm(n)), EPS)
    o = float(offset)
    def f(p):
        return np.asarray(p, np.float64) @ n + o
    return f


def hexagon(radius=0.5, height=1.0):
    """A hexagonal prism along y -- panels, bolts, tiling structure. 3D only."""
    r, hh = float(radius), float(height) / 2.0
    k = np.array([-0.8660254, 0.5, 0.57735])
    def f(p):
        p = np.asarray(p, np.float64)
        xz = np.abs(np.stack([p[..., 0], p[..., 2]], axis=-1))
        dot = 2.0 * np.minimum(xz[..., 0] * k[0] + xz[..., 1] * k[1], 0.0)
        x = xz[..., 0] - dot * k[0]
        y = xz[..., 1] - dot * k[1]
        x = x - np.clip(x, -k[2] * r, k[2] * r)
        d_r = np.hypot(x, y - r) * np.sign(y - r)
        d_y = np.abs(p[..., 1]) - hh
        return (np.minimum(np.maximum(d_r, d_y), 0.0)
                + np.hypot(np.maximum(d_r, 0.0), np.maximum(d_y, 0.0)))
    return f


# ---- combination ------------------------------------------------------------
def union(*fs):
    """Everything, at once. Exact: the distance to the nearest of them."""
    if not fs:
        raise ValueError("union needs at least one field")
    def f(p):
        d = fs[0](p)
        for g in fs[1:]:
            d = np.minimum(d, g(p))
        return d
    return f


def intersect(*fs):
    """Only where they overlap."""
    if not fs:
        raise ValueError("intersect needs at least one field")
    def f(p):
        d = fs[0](p)
        for g in fs[1:]:
            d = np.maximum(d, g(p))
        return d
    return f


def subtract(a, b):
    """`a` with `b` carved out of it -- a visor recess, a socket, a window."""
    def f(p):
        return np.maximum(a(p), -b(p))
    return f


def smooth_union(a, b, k=0.1):
    """Blend two parts into one, so a shoulder is a shoulder and not a joint.

    The polynomial smooth minimum. This is what separates a figure from a pile
    of clipped tubes: where `union` leaves a hard crease at every intersection,
    this grows a fillet of width `k` across it, which is how flesh, fabric and
    cast metal actually meet.
    """
    k = float(k)
    def f(p):
        da, db = a(p), b(p)
        if k <= EPS:
            return np.minimum(da, db)
        h = np.clip(0.5 + 0.5 * (db - da) / k, 0.0, 1.0)
        return db + (da - db) * h - k * h * (1.0 - h)
    return f


def smooth_subtract(a, b, k=0.1):
    """Carve `b` out of `a` with a filleted edge rather than a sharp one."""
    k = float(k)
    def f(p):
        da, db = a(p), b(p)
        if k <= EPS:
            return np.maximum(da, -db)
        # The blend factor is driven by (da + db), not (da - db). Getting that
        # wrong returns a large *negative* distance far from the shape, which
        # reads as "deep inside a surface", so every ray terminates on its
        # first step and the whole frame fills with the nearest material.
        h = np.clip(0.5 - 0.5 * (da + db) / k, 0.0, 1.0)
        return da + (-db - da) * h + k * h * (1.0 - h)
    return f


def smooth_intersect(a, b, k=0.1):
    """Intersection with a filleted seam."""
    k = float(k)
    def f(p):
        da, db = a(p), b(p)
        if k <= EPS:
            return np.maximum(da, db)
        h = np.clip(0.5 - 0.5 * (db - da) / k, 0.0, 1.0)
        return db + (da - db) * h + k * h * (1.0 - h)
    return f


# ---- placement and distortion -------------------------------------------------
# Everything here works by transforming the *query point*, never the shape --
# which is why animation is free. Moving a limb is a subtraction on p, not a
# rebuild of any geometry.
def translate(f, offset):
    o = np.asarray(offset, np.float64)
    def g(p):
        return f(np.asarray(p, np.float64) - o)
    return g


def rotate(f, axis=(0.0, 1.0, 0.0), degrees=0.0):
    """Rotate the shape by rotating the query point the other way. 3D only."""
    a = np.asarray(axis, np.float64)
    a = a / max(float(np.linalg.norm(a)), EPS)
    th = math.radians(float(degrees))
    c, s = math.cos(-th), math.sin(-th)
    x, y, z = a
    R = np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])
    def g(p):
        return f(np.asarray(p, np.float64) @ R.T)
    return g


def scale(f, factor=1.0):
    """Uniform scale, which preserves the distance property.

    Non-uniform scaling does not and is deliberately not offered here: it makes
    the field report distances larger than the truth along the squashed axis,
    and sphere tracing then steps through the surface. Use `elongate` instead,
    which stretches a shape while keeping the distance exact.
    """
    s = float(factor)
    if s <= 0:
        raise ValueError("scale factor must be positive")
    def g(p):
        return f(np.asarray(p, np.float64) / s) * s
    return g


def elongate(f, amount=(0.0, 0.0, 0.0)):
    """Stretch a shape along the axes while keeping the distance exact.

    The honest alternative to non-uniform scaling: instead of squashing space,
    it holds a slab of the shape's own cross-section open in the middle, so the
    result is still a true distance field and still safe to march.
    """
    h = np.abs(np.asarray(amount, np.float64))
    def g(p):
        p = np.asarray(p, np.float64)
        q = np.abs(p) - h
        inner = np.minimum(np.max(q, axis=-1), 0.0)
        return f(np.maximum(q, 0.0) * np.sign(p)) + inner
    return g


def repeat(f, period, limit=None):
    """Infinitely many copies on a lattice, for the price of one.

    Costs nothing extra: the point is folded into a single cell before
    evaluation, so a thousand bolts evaluate exactly as fast as one. With
    `limit`, the repetition is clamped to that many cells each way instead of
    being endless.
    """
    c = np.asarray(period, np.float64)
    lim = None if limit is None else np.asarray(limit, np.float64)
    def g(p):
        p = np.asarray(p, np.float64)
        n = np.round(p / np.maximum(c, EPS))
        if lim is not None:
            n = np.clip(n, -lim, lim)
        return f(p - c * n)
    return g


def mirror(f, axis=0):
    """Mirror across an axis plane: build one arm, get both."""
    i = int(axis)
    def g(p):
        p = np.array(p, np.float64, copy=True)
        p[..., i] = np.abs(p[..., i])
        return f(p)
    return g


def shell(f, thickness=0.05):
    """Hollow a solid into a shell of the given thickness."""
    t = float(thickness)
    def g(p):
        return np.abs(f(p)) - t
    return g


def round_off(f, radius=0.05):
    """Inflate a shape, rounding every edge and corner by `radius`."""
    r = float(radius)
    def g(p):
        return f(p) - r
    return g


def displace(f, field, amount=0.05):
    """Add surface detail: wrinkles, grit, fabric, rock.

    **Breaks the distance guarantee.** The returned value is no longer a true
    distance, so march with `step_scale` below 1 or rays will punch through the
    surface. This is the micro-detail layer and belongs in rendering only --
    keep it out of the field you hand to the collision solver, or the physics
    inherits the wrinkles.
    """
    amt = float(amount)
    def g(p):
        return f(p) + amt * np.asarray(field(p), np.float64)
    return g


def twist(f, turns_per_unit=0.5, axis=1):
    """Twist space around an axis. **Breaks the distance guarantee** (see above)."""
    k = float(turns_per_unit) * 2.0 * math.pi
    i = int(axis)
    u, v = [j for j in range(3) if j != i]
    def g(p):
        p = np.asarray(p, np.float64)
        a = k * p[..., i]
        c, s = np.cos(a), np.sin(a)
        q = np.array(p, copy=True)
        q[..., u] = c * p[..., u] - s * p[..., v]
        q[..., v] = s * p[..., u] + c * p[..., v]
        return f(q)
    return g


def bend(f, amount=0.5, axis=0):
    """Bend space. **Breaks the distance guarantee** (see above)."""
    k = float(amount)
    i = int(axis)
    j = 1 if i != 1 else 0
    def g(p):
        p = np.asarray(p, np.float64)
        a = k * p[..., i]
        c, s = np.cos(a), np.sin(a)
        q = np.array(p, copy=True)
        q[..., i] = c * p[..., i] - s * p[..., j]
        q[..., j] = s * p[..., i] + c * p[..., j]
        return f(q)
    return g


def bound(f, centre=(0.0, 0.0, 0.0), radius=1.0, margin=0.0):
    """Skip an expensive field for points far outside a sphere containing it.

    A ray crossing empty sky still pays for every primitive and every octave of
    noise in the scene, at every step, for nothing. If the shape is known to
    lie inside a sphere, then for any point outside that sphere the distance to
    the sphere is a valid *lower bound* on the distance to the shape -- so it
    can be returned directly, and the real field evaluated only once a ray is
    close enough to matter.

    This is exact, not an approximation: sphere tracing needs a safe step, a
    lower bound is a safe step, and the bound is only used where it applies.
    The caller is responsible for the sphere actually containing the shape; a
    radius too small silently clips geometry, which `render` cannot detect.
    """
    c = np.asarray(centre, np.float64)
    r = float(radius)
    m = float(margin)
    def g(p):
        p = np.asarray(p, np.float64)
        db = np.sqrt(np.sum((p - c) ** 2, axis=-1)) - r
        out = np.asarray(db, np.float64).copy()
        near = db <= m
        if near.any():
            out[near] = f(p[near])
        return out
    return g


def near_surface(f, detail, amount=0.05, band=None):
    """Apply a detail field only close to the surface, where it is visible.

    Micro-detail costs the same at every march step, but only changes the
    picture within its own amplitude of the surface. Evaluating it out in open
    space is pure waste, and skipping it there is safe as long as the band is
    wider than the displacement.
    """
    amt = float(amount)
    b = float(band if band is not None else max(abs(amt) * 4.0, 1e-3))
    def g(p):
        p = np.asarray(p, np.float64)
        d = np.asarray(f(p), np.float64).copy()
        close = np.abs(d) < b
        if close.any():
            d[close] = d[close] + amt * np.asarray(detail(p[close]), np.float64)
        return d
    return g


# ---- gradient, marching, collision --------------------------------------------
def normal(f, p, eps=1e-4):
    """Surface normal from the gradient, by the tetrahedron trick.

    Four evaluations at the corners of a tiny tetrahedron, rather than six for
    central differences on three axes. No mesh and no UV map is involved: the
    normal is a property of the function, available at any point in space and
    at any resolution.
    """
    p = np.asarray(p, np.float64)
    k = np.array([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0],
                  [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
    g = np.zeros(p.shape, np.float64)
    for ki in k:
        g += ki * np.asarray(f(p + ki * eps), np.float64)[..., None]
    n = np.sqrt(np.sum(g ** 2, axis=-1, keepdims=True))
    return g / np.maximum(n, EPS)


@dataclass
class Hit:
    """Where a march ended. Arrays, one entry per ray."""
    t: np.ndarray
    hit: np.ndarray
    steps: np.ndarray
    point: np.ndarray

    def __str__(self):
        n = int(self.hit.sum())
        return (f"{n}/{self.hit.size} rays hit, "
                f"{float(self.steps.mean()):.1f} steps mean, "
                f"{int(self.steps.max())} worst")


def raymarch(f, origin, direction, max_steps=96, max_dist=64.0, eps=1e-3,
             step_scale=1.0):
    """Sphere tracing, with every ray marched at once.

    The distance is a guaranteed-safe step, so a ray crosses empty space in a
    few jumps and only creeps where it is close to a surface. That is the whole
    reason an SDF is cheap to render: cost follows how near the geometry a ray
    passes, not how far it travels.

    Rays are marched as arrays and **compacted** each step, so rays that have
    already hit or escaped stop costing anything. Without compaction a wide
    empty sky would be paid for at every step by every pixel.

    `step_scale` below 1 is required for fields built with `displace`, `twist`,
    `bend` or non-uniform scaling, whose reported distance may exceed the true
    one; left at 1 those fields grow holes where rays step through a surface.
    """
    rd = np.asarray(direction, np.float64)
    flat = rd.reshape(-1, rd.shape[-1])
    n = flat.shape[0]
    ro = np.asarray(origin, np.float64)
    ro = np.broadcast_to(ro.reshape(-1, ro.shape[-1]), flat.shape) \
        if ro.ndim > 1 else np.broadcast_to(ro, flat.shape)

    t = np.zeros(n)
    hit = np.zeros(n, bool)
    steps = np.zeros(n, np.int32)
    live = np.arange(n)
    for _ in range(int(max_steps)):
        if live.size == 0:
            break
        p = ro[live] + flat[live] * t[live, None]
        d = np.asarray(f(p), np.float64)
        steps[live] += 1
        close = d < eps
        hit[live[close]] = True
        t[live] = t[live] + np.maximum(d, eps) * step_scale
        live = live[~(close | (t[live] > max_dist))]
    shape = rd.shape[:-1]
    point = ro + flat * t[:, None]
    return Hit(t.reshape(shape), hit.reshape(shape), steps.reshape(shape),
               point.reshape(rd.shape))


def clearance(f, point):
    """How far `point` is from the nearest surface. Negative means inside."""
    return np.asarray(f(np.asarray(point, np.float64)), np.float64)


def occupancy(f, point, radius=0.0):
    """Whether a ball of `radius` at `point` touches the surface at all."""
    return clearance(f, point) <= float(radius)


def contact(f, p0, p1, radius=0.0, max_steps=64, tol=1e-4):
    """First point along p0->p1 at which a ball of `radius` touches the field.

    This is `constrain.swept_hit` with an SDF as the oracle instead of a convex
    pair, and it is deliberately the same algorithm: advance by the clearance,
    which cannot step over a contact, and repeat. A body therefore cannot
    tunnel through SDF geometry any more than it can through a polygon -- the
    guarantee does not weaken when the geometry gets interesting.

    Returns the fraction of the move at which contact happens, or None.
    """
    a = np.asarray(p0, np.float64)
    b = np.asarray(p1, np.float64)
    travel = b - a
    speed = float(np.linalg.norm(travel))
    r = float(radius)
    if speed <= EPS:
        return 0.0 if float(clearance(f, a)) - r <= tol else None
    t = 0.0
    for _ in range(int(max_steps)):
        d = float(clearance(f, a + travel * t)) - r
        if d <= tol:
            return float(t)
        t += d / speed
        if t >= 1.0:
            return None
    return float(min(t, 1.0))


# ---- rendering ----------------------------------------------------------------
def _rays(camera: Camera, width: int, height: int):
    """Camera rays, one per pixel, in world space."""
    eye = np.asarray(camera.position, np.float64)
    view = look_at(camera.position, camera.target, camera.up)
    # look_at gives world->view; its upper 3x3 rows are the camera basis.
    basis = view[:3, :3]
    right, up_, fwd = basis[0], basis[1], -basis[2]
    aspect = width / max(height, 1)
    th = math.tan(math.radians(camera.fov) / 2.0)
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    sx = ((xs + 0.5) / width * 2.0 - 1.0) * th * aspect
    sy = (1.0 - (ys + 0.5) / height * 2.0) * th
    d = (fwd[None, None, :]
         + sx[..., None] * right[None, None, :]
         + sy[..., None] * up_[None, None, :])
    d /= np.maximum(np.sqrt(np.sum(d ** 2, axis=-1, keepdims=True)), EPS)
    return eye, d


def _soft_shadow(f, p, ldir, k=16.0, max_dist=12.0, eps=1e-3, step_scale=1.0,
                 bias=0.02):
    """Soft shadows for the price of one extra march, with no shadow map.

    Marching toward the light and tracking the smallest ratio of clearance to
    distance travelled gives a penumbra directly: a ray that squeaked past an
    occluder reports a small ratio and darkens proportionally. A rasteriser
    needs a depth map and a blur to approximate this.
    """
    n = p.shape[0]
    # Start the ray clear of the surface it is leaving. Too small a bias and
    # every point shadows itself on its own micro-detail: with a displacement
    # amplitude of 0.012 and a start of 0.008, the whole figure renders black
    # except the rim light, which is a startling way to find the bug.
    t = np.full(n, float(bias))
    res = np.ones(n)
    live = np.arange(n)
    for _ in range(48):
        if live.size == 0:
            break
        d = np.asarray(f(p[live] + ldir[live] * t[live, None]), np.float64)
        res[live] = np.minimum(res[live], k * d / np.maximum(t[live], EPS))
        t[live] += np.clip(d, eps, 0.5) * step_scale
        live = live[~((d < eps) | (t[live] > max_dist))]
    return np.clip(res, 0.0, 1.0)


def _ao(f, p, n, samples=5, radius=0.35, step_scale=1.0, bias=0.02):
    """Ambient occlusion by sampling the field along the normal."""
    occ = np.zeros(p.shape[0])
    weight = 1.0
    for i in range(1, samples + 1):
        h = bias + radius * i / samples
        d = np.asarray(f(p + n * h), np.float64)
        occ += weight * np.maximum(h - d, 0.0)
        weight *= 0.65
    return np.clip(1.0 - occ * 2.0, 0.0, 1.0)


def render(field, camera: Camera | None = None, width: int = 480,
           height: int = 270, material: Material | None = None,
           lights=None, background=("#0b1020", "#1b2a4a"),
           max_steps: int = 96, max_dist: float = 64.0, eps: float = 1e-3,
           step_scale: float = 1.0, shadows: bool = True, ao: bool = True,
           ss: int = 1, shadow_bias: float = 0.03, detail: float = 0.0):
    """Render an SDF to a PIL image by sphere tracing.

    `material` and `lights` are the same `three.Material` and `three.Light` the
    triangle renderer uses, so a look carries across between the two.

    `shadows` is a master switch that turns shadow rays off entirely; with it
    on, each light still decides for itself through `Light.shadows`, so a fill
    light does not pay for a shadow march it was never meant to cast. Note that
    `Light.shadows` defaults to False: a light you construct yourself casts no
    shadow until you ask it to.

    `shadow_bias` is how far a shadow ray starts from the surface it leaves.
    It must exceed the amplitude of any `displace` detail on the field, or
    every point shadows itself on its own bumps and the figure renders black.

    `ss` supersamples, rendering at `ss` times the resolution and averaging
    down. For procedural work this is the right direction to move between
    resolutions: evaluating the field denser costs real detail, where upscaling
    a small render can only reconstruct what was already sampled.
    """
    from PIL import Image
    from . import color as _c

    cam = camera or Camera(position=(0.0, 1.2, 3.2), target=(0.0, 0.7, 0.0))
    mat = material or Material(color="#cfd6e4", specular=0.35, shininess=48.0)
    if lights is None:
        lights = [Light(direction=(-0.45, -0.8, -0.4), intensity=1.0,
                        shadows=True)]
    elif isinstance(lights, Light):
        lights = [lights]

    W, H = int(width) * int(ss), int(height) * int(ss)
    eye, rd = _rays(cam, W, H)
    res = raymarch(field, eye, rd, max_steps=max_steps, max_dist=max_dist,
                   eps=eps, step_scale=step_scale)

    top = np.asarray(_c.parse(background[0])[:3], np.float64) / 255.0
    bot = np.asarray(_c.parse(background[1])[:3], np.float64) / 255.0
    grad = np.linspace(0.0, 1.0, H)[:, None, None]
    img = top[None, None, :] * (1.0 - grad) + bot[None, None, :] * grad
    img = np.broadcast_to(img, (H, W, 3)).copy()

    mask = res.hit
    if mask.any():
        p = res.point[mask]
        n = normal(field, p)
        v = eye - p if np.ndim(eye) == 1 else -rd[mask]
        v /= np.maximum(np.sqrt(np.sum(v ** 2, axis=-1, keepdims=True)), EPS)
        base = mat.base().astype(np.float64)
        if mat.texture is not None:
            base = np.asarray(mat.texture(p, n, None), np.float64)
        shade = np.zeros_like(p)
        amb = 0.12 * mat.ambient
        occ = (_ao(field, p, n, step_scale=step_scale, bias=shadow_bias)
               if ao else 1.0)
        for lt in lights:
            if lt.kind == "point":
                to = np.asarray(lt.position, np.float64) - p
                dist = np.sqrt(np.sum(to ** 2, axis=-1, keepdims=True))
                ldir = to / np.maximum(dist, EPS)
                falloff = 1.0 / np.maximum(1.0 + 0.08 * dist[..., 0] ** 2, EPS)
            else:
                ldir = np.broadcast_to(
                    -normalize(np.asarray(lt.direction, np.float64)), p.shape
                ).copy()
                falloff = 1.0
            lam = np.maximum(np.sum(n * ldir, axis=-1), 0.0)
            if mat.toon:
                lam = np.ceil(lam * mat.toon) / mat.toon
            sh = (_soft_shadow(field, p + n * shadow_bias, ldir,
                               step_scale=step_scale, bias=shadow_bias)
                  if (shadows and lt.shadows) else 1.0)
            lam = lam * sh * falloff
            h = ldir + v
            h /= np.maximum(np.sqrt(np.sum(h ** 2, axis=-1, keepdims=True)), EPS)
            spec = mat.specular * np.power(
                np.maximum(np.sum(n * h, axis=-1), 0.0), mat.shininess) * lam
            shade += (base * lam[..., None] + spec[..., None]) * lt.rgb()
        shade += base * (amb * (occ if ao else 1.0))[..., None] \
            if ao else base * amb
        if mat.rim:
            fres = np.power(1.0 - np.maximum(np.sum(n * v, axis=-1), 0.0), 3.0)
            shade += mat.rim * fres[..., None] * mat.rim_rgb()
        if mat.emissive:
            shade += mat.emissive * base
        img[mask] = shade

    img = np.clip(img, 0.0, 1.0)
    if ss > 1:
        img = img.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
    out = Image.fromarray((img * 255.0 + 0.5).astype(np.uint8), "RGB")
    out.info["march_steps_mean"] = float(res.steps.mean())
    out.info["hit_fraction"] = float(res.hit.mean())
    return out


# ---- polygonisation ----------------------------------------------------------
# Corner offsets of a cell, and the 12 edges as pairs of corner indices.
_CORNER = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                   np.int64)
_EDGE = np.array([(0, 1), (2, 3), (4, 5), (6, 7),
                  (0, 2), (1, 3), (4, 6), (5, 7),
                  (0, 4), (1, 5), (2, 6), (3, 7)], np.int64)


def mesh(field, bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
         resolution=48, pad=0.0):
    """Polygonise a signed distance field into a `three.Mesh`.

    This is the bridge between the two halves of the toolkit. Raymarching an
    SDF is how you *look* at one; this is how you hand it to the rasteriser,
    the shadow pass, the collision code and everything else that speaks
    triangles.

    It matters most for organic form. Assembling a face out of separate
    overlapping ellipsoids cannot work -- two independent meshes have no way
    to blend, so every intersection is a visible seam, and a head built that
    way reads as a pile of eggs. `smooth_union` blends in the field, before
    there is any geometry to seam, and this turns the result into a mesh.

    The method is **surface nets**: one vertex per cell that straddles the
    surface, placed at the mean of the zero crossings on that cell's edges,
    then a quad across every grid edge that changes sign. Marching cubes
    would need a 256-case table to say the same thing; this needs none, is
    watertight and manifold by construction, and vectorises -- the whole grid
    is one call to `field`.

    `resolution` is cells along the longest axis. Cost is O(n^3) samples, so
    96 is already 912,673 evaluations: raise it only where you can see it.
    """
    lo = np.asarray(bounds[0], np.float64) - float(pad)
    hi = np.asarray(bounds[1], np.float64) + float(pad)
    span = hi - lo
    if np.any(span <= 0):
        raise ValueError("bounds must have positive extent on every axis")
    n = max(int(resolution), 2)
    step = float(span.max()) / n
    dims = np.maximum(np.ceil(span / step).astype(int), 2)      # cells
    gx, gy, gz = (dims + 1)                                     # samples

    ax = [lo[i] + np.arange(d) * step for i, d in enumerate((gx, gy, gz))]
    P = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    V = np.asarray(field(P.reshape(-1, 3)), np.float64).reshape(gx, gy, gz)

    # Corner values for every cell: (nx, ny, nz, 8)
    c = np.stack([V[i:i + dims[0], j:j + dims[1], k:k + dims[2]]
                  for i, j, k in _CORNER], axis=-1)
    sign = c < 0.0
    active = sign.any(axis=-1) & ~sign.all(axis=-1)
    if not active.any():
        return Mesh(np.zeros((0, 3), np.float32),
                          np.zeros((0, 3), np.int32),
                          normals=np.zeros((0, 3), np.float32))

    a, b = _EDGE[:, 0], _EDGE[:, 1]
    va, vb = c[..., a], c[..., b]                               # (...,12)
    cross = (va < 0.0) != (vb < 0.0)
    denom = np.where(np.abs(vb - va) < 1e-12, 1e-12, vb - va)
    t = np.clip(-va / denom, 0.0, 1.0)[..., None]               # (...,12,1)
    pa = _CORNER[a].astype(np.float64)
    pb = _CORNER[b].astype(np.float64)
    pts = pa + (pb - pa) * t                                    # cell-local
    w = cross[..., None].astype(np.float64)
    offs = (pts * w).sum(axis=-2) / np.maximum(w.sum(axis=-2), 1e-12)

    idx = np.full(tuple(dims), -1, np.int64)
    cells = np.argwhere(active)
    idx[active] = np.arange(len(cells))
    verts = lo + (cells + offs[active]) * step

    # A quad per sign-changing grid edge, from the four cells around it.
    # Winding follows the right-hand rule about the edge's own axis: the
    # cell order below turns +Y into +Z about X, +Z into +X about Y, and +X
    # into +Y about Z, so the normal points along +axis when the solid is on
    # the low side, and is reversed when it is not.
    nx, ny, nz = (int(d) for d in dims)
    faces = []
    rings = (
        (0, (1, 2), ((0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0))),
        (1, (0, 2), ((-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1))),
        (2, (0, 1), ((-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0))),
    )
    for axis, (u, v), ring in rings:
        rng = [None, None, None]
        rng[axis] = np.arange(dims[axis])
        rng[u] = np.arange(1, dims[u])
        rng[v] = np.arange(1, dims[v])
        I, J, K = np.meshgrid(*rng, indexing="ij")
        shift = [0, 0, 0]
        shift[axis] = 1
        v0 = V[I, J, K]
        v1 = V[I + shift[0], J + shift[1], K + shift[2]]
        sel = (v0 < 0.0) != (v1 < 0.0)
        if not sel.any():
            continue
        i, j, k = I[sel], J[sel], K[sel]
        q = np.stack([idx[i + di, j + dj, k + dk] for di, dj, dk in ring], 1)
        keep = (q >= 0).all(axis=1)
        q = q[keep]
        if not len(q):
            continue
        # Solid on the low side -> normal along +axis -> keep the order.
        low_solid = (v0[sel][keep] < 0.0)
        q = np.where(low_solid[:, None], q, q[:, ::-1])
        faces.append(np.stack([q[:, 0], q[:, 1], q[:, 2]], 1))
        faces.append(np.stack([q[:, 0], q[:, 2], q[:, 3]], 1))

    if not faces:
        return Mesh(np.zeros((0, 3), np.float32),
                          np.zeros((0, 3), np.int32),
                          normals=np.zeros((0, 3), np.float32))
    f = np.concatenate(faces).astype(np.int32)
    m = Mesh(verts.astype(np.float32), f)
    # Analytic normals from the field itself, which is better than anything
    # recoverable from the triangles at this resolution.
    m.normals = normalize(normal(field, verts, eps=step * 0.35)
                          ).astype(np.float32)
    return m


def bounds_of(field, centre=(0.0, 0.0, 0.0), radius=2.0, samples=24):
    """A conservative box around the surface, for when you did not track it."""
    c = np.asarray(centre, np.float64)
    g = np.linspace(-radius, radius, int(samples))
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + c
    d = np.asarray(field(P), np.float64)
    inside = P[d < 0.0]
    if not len(inside):
        return (c - radius, c + radius)
    step = 2.0 * radius / max(int(samples) - 1, 1)
    return (inside.min(axis=0) - step, inside.max(axis=0) + step)
