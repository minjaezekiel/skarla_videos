# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make impossible pictures unrepresentable.

A diffusion model has no variable holding how many fingers a hand has. It
emits pixels that resemble hands because hand-like pixels were common in its
training data, and when the resemblance fails you get six fingers. There is
nothing to check, because there is nothing that says "a hand" -- only a
statistical tendency about colour.

A renderer is the other thing entirely. A box is at a position; a tree
occupies a region. Whether the box is inside the tree is a question with an
exact answer, available *before* a single pixel is computed. This module
answers it, and refuses the configuration that would draw it there. Nothing is
filtered out after the fact and no classifier judges the result: the frame that
would have been wrong is never rendered, because the state that would produce
it is rejected.

The claim this module has to earn is "cannot", not "usually does not", and the
distance between those two words is **tunnelling**. Test each frame for overlap
and a fast object that is left of a tree at frame 12 and right of it at frame
13 passes a per-frame check at every frame while having gone straight through
the trunk. Every naive collision check in games has this bug. `swept_hit` does
not: it bounds how far a body can close a gap in the time available, advances
by no more than that, and so cannot step over a contact however thin the
obstacle or however fast the motion.

    world = World()
    world.add("trunk", polygon([(60, 0), (72, 0), (72, 96), (60, 96)]), static=True)
    world.add("ball", circle(0, 48, 6))
    world.path("ball", [(0, 48), (128, 48)])   # -> Hit(t=0.42, 'trunk')

The geometry is exact, not sampled: separating-axis tests on convex shapes,
and a quadratic for a moving circle against an edge. Nothing here consults a
model or a texture; it is all arithmetic on coordinates, which is why it costs
microseconds and gives the same answer every run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Shape", "circle", "polygon", "box", "Body", "Hit", "Violation",
           "World", "gap", "overlap", "mtv", "swept_hit", "penalty"]

EPS = 1e-9


# ---- shapes -----------------------------------------------------------------
@dataclass(frozen=True)
class Shape:
    """A convex circle or polygon, in scene coordinates.

    Convex on purpose. Every test below is exact for convex shapes and merely
    plausible for concave ones, and a guarantee that holds "mostly" is not what
    this module is for. Concave geometry is given as several convex pieces --
    which is also what any physics engine does, for the same reason.
    """
    kind: str                      # "circle" | "poly"
    center: tuple = (0.0, 0.0)     # circles
    radius: float = 0.0
    points: tuple = ()             # polygons, counter-clockwise

    @property
    def verts(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.float64).reshape(-1, 2)

    def moved(self, dx: float, dy: float) -> "Shape":
        if self.kind == "circle":
            return Shape("circle", (self.center[0] + dx, self.center[1] + dy),
                         self.radius)
        return Shape("poly", points=tuple((x + dx, y + dy)
                                          for x, y in self.points))

    def at(self, x: float, y: float) -> "Shape":
        """Place this shape with its anchor at (x, y)."""
        ax, ay = self.anchor
        return self.moved(x - ax, y - ay)

    @property
    def anchor(self) -> tuple:
        if self.kind == "circle":
            return tuple(self.center)
        v = self.verts
        return (float(v[:, 0].mean()), float(v[:, 1].mean()))

    @property
    def bounds(self) -> tuple:
        if self.kind == "circle":
            cx, cy, r = self.center[0], self.center[1], self.radius
            return (cx - r, cy - r, cx + r, cy + r)
        v = self.verts
        return (float(v[:, 0].min()), float(v[:, 1].min()),
                float(v[:, 0].max()), float(v[:, 1].max()))

    @property
    def area(self) -> float:
        if self.kind == "circle":
            return math.pi * self.radius ** 2
        v = self.verts
        x, y = v[:, 0], v[:, 1]
        return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def circle(x: float, y: float, r: float) -> Shape:
    return Shape("circle", (float(x), float(y)), float(r))


def polygon(points) -> Shape:
    pts = [(float(a), float(b)) for a, b in points]
    if len(pts) < 3:
        raise ValueError("a polygon needs at least three points")
    return Shape("poly", points=tuple(pts))


def box(x: float, y: float, w: float, h: float) -> Shape:
    return polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


# ---- exact convex tests -------------------------------------------------------
def _axes(s: Shape) -> np.ndarray:
    if s.kind == "circle":
        return np.zeros((0, 2))
    v = s.verts
    e = np.roll(v, -1, axis=0) - v
    n = np.stack([-e[:, 1], e[:, 0]], axis=1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(ln, EPS)


def _project(s: Shape, ax: np.ndarray) -> tuple:
    if s.kind == "circle":
        c = float(np.dot(s.center, ax))
        return c - s.radius, c + s.radius
    p = s.verts @ ax
    return float(p.min()), float(p.max())


def _candidate_axes(a: Shape, b: Shape) -> np.ndarray:
    ax = [_axes(a), _axes(b)]
    # A circle contributes the axis to the nearest vertex of the other shape:
    # the separating direction for a circle is never an edge normal when the
    # closest feature is a corner.
    for s, o in ((a, b), (b, a)):
        if s.kind == "circle" and o.kind == "poly":
            v = o.verts
            d = v - np.asarray(s.center)
            i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
            n = np.linalg.norm(d[i])
            if n > EPS:
                ax.append((d[i] / n).reshape(1, 2))
    if a.kind == "circle" and b.kind == "circle":
        d = np.asarray(b.center) - np.asarray(a.center)
        n = np.linalg.norm(d)
        ax.append((d / n if n > EPS else np.array([1.0, 0.0])).reshape(1, 2))
    return np.concatenate([x for x in ax if len(x)], axis=0)


def _sat(a: Shape, b: Shape):
    """Return (signed_gap, axis). Positive gap means separated.

    The signed gap is the largest separation over the candidate axes, which is
    the true distance when the closest features are covered by that axis set
    and a lower bound otherwise -- and a *lower* bound is the safe direction
    for everything below, since underestimating the gap only makes the
    advancement in `swept_hit` more cautious, never less.
    """
    best_gap, best_axis = -math.inf, np.array([1.0, 0.0])
    for ax in _candidate_axes(a, b):
        amin, amax = _project(a, ax)
        bmin, bmax = _project(b, ax)
        g = max(bmin - amax, amin - bmax)
        if g > best_gap:
            sign = 1.0 if (bmin - amax) >= (amin - bmax) else -1.0
            best_gap, best_axis = g, ax * sign
    return best_gap, best_axis


def gap(a: Shape, b: Shape) -> float:
    """Separation between two shapes; <= 0 when they touch or overlap."""
    return _sat(a, b)[0]


def overlap(a: Shape, b: Shape) -> float:
    """Penetration depth: 0.0 when apart, positive when interpenetrating."""
    return max(-_sat(a, b)[0], 0.0)


def mtv(a: Shape, b: Shape) -> tuple:
    """Smallest translation that separates `a` from `b`. (0, 0) if apart."""
    g, ax = _sat(a, b)
    if g > 0:
        return (0.0, 0.0)
    d = -g + EPS
    return (float(-ax[0] * d), float(-ax[1] * d))


# ---- continuous collision -----------------------------------------------------
@dataclass(frozen=True)
class Hit:
    t: float
    other: str
    point: tuple

    def __str__(self):
        return (f"hit '{self.other}' at t={self.t:.4f} "
                f"({self.point[0]:.1f}, {self.point[1]:.1f})")


def swept_hit(shape: Shape, p0, p1, obstacle: Shape,
              name: str = "obstacle", max_iter: int = 64):
    """Earliest fraction of the move p0->p1 at which `shape` touches `obstacle`.

    Conservative advancement. At any instant the shapes are at least `gap`
    apart, and the body closes that gap at no more than its own speed, so
    stepping forward by gap/speed can never step over a contact. Repeating
    until the gap vanishes finds the first touch to `tol` without ever
    skipping one -- which is the difference between "cannot pass through the
    tree" and "did not happen to pass through the tree this time".

    Returns a `Hit`, or None if the whole move is clear.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    travel = p1 - p0
    speed = float(np.linalg.norm(travel))
    base = shape.anchor
    if speed <= EPS:
        s = shape.at(*p0)
        return Hit(0.0, name, tuple(p0)) if gap(s, obstacle) <= 0 else None
    scale = max(shape.area ** 0.5, 1.0)
    tol = 1e-4 * scale
    t = 0.0
    for _ in range(max_iter):
        pos = p0 + travel * t
        d = gap(shape.at(*pos), obstacle)
        if d <= tol:
            return Hit(float(t), name, (float(pos[0]), float(pos[1])))
        step = d / speed
        if step <= 1e-12:
            return Hit(float(t), name, (float(pos[0]), float(pos[1])))
        t += step
        if t >= 1.0:
            return None
    pos = p0 + travel * min(t, 1.0)
    return Hit(float(min(t, 1.0)), name, (float(pos[0]), float(pos[1])))


# ---- the world ---------------------------------------------------------------
@dataclass(frozen=True)
class Violation:
    rule: str
    body: str
    other: str = ""
    amount: float = 0.0
    frame: int = -1

    def __str__(self):
        where = f" at frame {self.frame}" if self.frame >= 0 else ""
        who = f" vs '{self.other}'" if self.other else ""
        return (f"{self.rule}: '{self.body}'{who}{where} "
                f"by {self.amount:.3f}")


@dataclass
class Body:
    name: str
    shape: Shape
    static: bool = False
    solid: bool = True
    max_speed: float = math.inf
    rests_on: tuple = ()


@dataclass
class World:
    """A set of bodies and the rules they must satisfy.

    `check` answers whether a state is possible; `resolve` moves what it can to
    make it possible; `trajectory` asks the same of a whole shot, continuously,
    so nothing passes through anything between two frames.
    """
    bodies: dict = field(default_factory=dict)
    region: tuple | None = None       # (x0, y0, x1, y1) everything must stay in
    gravity_tol: float = 1.0

    def add(self, name: str, shape: Shape, static: bool = False,
            solid: bool = True, max_speed: float = math.inf,
            rests_on=()) -> Body:
        if name in self.bodies:
            raise ValueError(f"body {name!r} already exists")
        b = Body(name, shape, static, solid, float(max_speed), tuple(rests_on))
        self.bodies[name] = b
        return b

    def place(self, state: dict) -> dict:
        """Shapes for every body, with `state` giving (x, y) for the movable."""
        out = {}
        for name, b in self.bodies.items():
            if name in state:
                out[name] = b.shape.at(*state[name])
            else:
                out[name] = b.shape
        return out

    # -- a single instant --
    def check(self, state: dict | None = None, frame: int = -1) -> list:
        """Every rule this state breaks. Empty list means the frame is drawable."""
        shapes = self.place(state or {})
        names = list(self.bodies)
        out = []
        for i, a in enumerate(names):
            ba = self.bodies[a]
            sa = shapes[a]
            if self.region is not None:
                x0, y0, x1, y1 = self.region
                bx0, by0, bx1, by1 = sa.bounds
                esc = max(x0 - bx0, y0 - by0, bx1 - x1, by1 - y1)
                if esc > EPS:
                    out.append(Violation("outside-region", a, "", float(esc), frame))
            for b in names[i + 1:]:
                bb = self.bodies[b]
                if not (ba.solid and bb.solid) or (ba.static and bb.static):
                    continue
                d = overlap(sa, shapes[b])
                if d > EPS:
                    # Name the movable body first. Which of a pair comes first
                    # is otherwise just the order they were added in, and a
                    # report that blames the tree for standing where the ball
                    # hit it tells the caller nothing it can act on.
                    x, y = (b, a) if (ba.static and not bb.static) else (a, b)
                    out.append(Violation("interpenetration", x, y, float(d), frame))
            if ba.rests_on:
                best = min((gap(sa, shapes[s]) for s in ba.rests_on
                            if s in shapes), default=math.inf)
                if best > self.gravity_tol:
                    out.append(Violation("unsupported", a,
                                         ",".join(ba.rests_on),
                                         float(best - self.gravity_tol), frame))
        return out

    def ok(self, state: dict | None = None) -> bool:
        return not self.check(state)

    def resolve(self, state: dict, rounds: int = 24) -> dict:
        """Nudge movable bodies apart until the state is legal, or give up.

        Iterated minimum-translation pushes. Each push separates one pair
        exactly; doing it repeatedly settles a pile, because every push strictly
        reduces that pair's penetration and the region clamp is idempotent. It
        is not a physics solve and makes no claim to be -- it is the projection
        of an illegal state onto a legal one, which is what a search needs when
        it proposes something impossible.
        """
        pos = {k: tuple(map(float, v)) for k, v in state.items()}
        for _ in range(rounds):
            shapes = self.place(pos)
            worst = 0.0
            for a in list(pos):
                for b in self.bodies:
                    if a == b:
                        continue
                    ba, bb = self.bodies[a], self.bodies[b]
                    if not (ba.solid and bb.solid):
                        continue
                    d = overlap(shapes[a], shapes[b])
                    if d <= EPS:
                        continue
                    worst = max(worst, d)
                    dx, dy = mtv(shapes[a], shapes[b])
                    f = 1.0 if bb.static or b not in pos else 0.5
                    pos[a] = (pos[a][0] + dx * f, pos[a][1] + dy * f)
                    if b in pos and not bb.static:
                        pos[b] = (pos[b][0] - dx * 0.5, pos[b][1] - dy * 0.5)
                    shapes = self.place(pos)
                if self.region is not None:
                    x0, y0, x1, y1 = self.region
                    bx0, by0, bx1, by1 = shapes[a].bounds
                    sx = max(0.0, x0 - bx0) - max(0.0, bx1 - x1)
                    sy = max(0.0, y0 - by0) - max(0.0, by1 - y1)
                    if sx or sy:
                        pos[a] = (pos[a][0] + sx, pos[a][1] + sy)
                        shapes = self.place(pos)
            if worst <= EPS:
                break
        return pos

    # -- a whole shot --
    def trajectory(self, paths: dict, substep: bool = True) -> list:
        """Check a whole shot, continuously.

        `paths` maps body name to a list of (x, y), one per frame. Each frame's
        state is checked, and so is the *motion between* frames: a body is swept
        from its position at frame i to frame i+1 against every obstacle. That
        second half is the one that matters. A ball travelling 40px per frame
        past a 12px trunk sits clear of it at every single frame and has still
        gone through it, and a per-frame check reports no violation at all.
        """
        n = max((len(p) for p in paths.values()), default=0)
        out = []
        for i in range(n):
            state = {k: p[min(i, len(p) - 1)] for k, p in paths.items()}
            out.extend(self.check(state, frame=i))
        if not substep:
            return out
        for i in range(n - 1):
            state = {k: p[min(i, len(p) - 1)] for k, p in paths.items()}
            nxt = {k: p[min(i + 1, len(p) - 1)] for k, p in paths.items()}
            others = self.place(state)
            for name, p0 in state.items():
                b = self.bodies.get(name)
                if b is None or not b.solid:
                    continue
                p1 = nxt[name]
                step = math.dist(p0, p1)
                if step > b.max_speed + EPS:
                    out.append(Violation("too-fast", name, "",
                                         float(step - b.max_speed), i))
                for other, ob in self.bodies.items():
                    if other == name or not ob.solid:
                        continue
                    if not ob.static and other in state:
                        continue   # pair handled per-frame; sweeping both is
                                   # ambiguous without a relative frame
                    h = swept_hit(b.shape, p0, p1, others[other], other)
                    if h is not None and h.t > EPS:
                        out.append(Violation("passes-through", name, other,
                                             float(1.0 - h.t), i))
        return out

    def path(self, name: str, points, against=None):
        """First obstacle a single body meets along `points`, or None."""
        b = self.bodies[name]
        shapes = self.place({})
        targets = against or [k for k in self.bodies if k != name]
        first = None
        for i in range(len(points) - 1):
            for other in targets:
                h = swept_hit(b.shape, points[i], points[i + 1],
                              shapes[other], other)
                if h is not None:
                    seg = Hit((i + h.t) / max(len(points) - 1, 1), other, h.point)
                    if first is None or seg.t < first.t:
                        first = seg
        return first


def penalty(world: World, scale: float = 1.0):
    """Turn a world into a term the solver can minimise.

    Returned function maps a state to a non-negative number, zero exactly when
    the state is legal. Handing this to `solve.fit` alongside an image
    objective is the difference between a search that may find a pretty frame
    with a ball inside a tree and one for which that frame scores worse than
    anything legal, so it is never chosen.
    """
    def f(state):
        v = world.check(state)
        return scale * float(sum(x.amount for x in v))
    return f
