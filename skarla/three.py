# SPDX-License-Identifier: AGPL-3.0-or-later
"""A software 3D renderer: z-buffered triangle rasteriser with per-pixel shading.

This is what closes the measured gap against rendered CGI. A flat vector fill
gives one colour per shape; a shaded surface gives a different colour at every
pixel, which is where both the colour depth and the edge detail come from.

No GPU, no dependencies beyond numpy. Perspective-correct interpolation, near-
plane clipping, backface culling, Lambert + Blinn-Phong + rim, optional toon
banding, procedural textures, and a depth buffer that the post chain reuses for
depth of field and fog.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np

from . import color as _c
from . import fast


# ---- small linear algebra ---------------------------------------------------
def vec(*a) -> np.ndarray:
    return np.array(a, dtype=np.float32)


def normalize(v):
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def translation(x, y, z):
    m = identity(); m[:3, 3] = (x, y, z); return m


def scaling(x, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    m = identity(); m[0, 0], m[1, 1], m[2, 2] = x, y, z; return m


def rotation(axis, deg):
    a = math.radians(deg)
    x, y, z = normalize(np.asarray(axis, np.float32))
    c, s, t = math.cos(a), math.sin(a), 1 - math.cos(a)
    m = identity()
    m[:3, :3] = np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c]], np.float32)
    return m


def euler(rx=0, ry=0, rz=0):
    return rotation((0, 0, 1), rz) @ rotation((0, 1, 0), ry) @ rotation((1, 0, 0), rx)


def look_at(eye, target, up=(0, 1, 0)) -> np.ndarray:
    eye = np.asarray(eye, np.float32); target = np.asarray(target, np.float32)
    f = normalize(target - eye)                 # forward
    s = normalize(np.cross(f, np.asarray(up, np.float32)))
    u = np.cross(s, f)
    m = identity()
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f     # camera looks down -Z
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def apply(m, pts):
    """Transform an (N,3) array of points by a 4x4 matrix."""
    p = np.asarray(pts, np.float32)
    return p @ m[:3, :3].T + m[:3, 3]


def apply_dir(m, dirs):
    """Transform directions (no translation). Assumes uniform scale."""
    return np.asarray(dirs, np.float32) @ m[:3, :3].T


# ---- geometry ---------------------------------------------------------------
@dataclass
class Mesh:
    verts: np.ndarray                      # (N,3)
    faces: np.ndarray                      # (M,3) int
    normals: np.ndarray | None = None      # (N,3) vertex normals
    uvs: np.ndarray | None = None          # (N,2)

    def __post_init__(self):
        self.verts = np.asarray(self.verts, np.float32)
        self.faces = np.asarray(self.faces, np.int32)
        if self.normals is None:
            self.normals = self.vertex_normals()
        else:
            self.normals = np.asarray(self.normals, np.float32)

    def vertex_normals(self) -> np.ndarray:
        v, f = self.verts, self.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        out = np.zeros_like(v)
        for k in range(3):
            np.add.at(out, f[:, k], fn)
        return normalize(out)

    def orient_to_normals(self) -> "Mesh":
        """Flip any face whose geometric winding disagrees with its vertex normals.

        Hand-deriving winding for every generator is error-prone and the errors
        are near-invisible (a back-facing sphere has the same silhouette as a
        front-facing one). Trusting analytic normals and repairing the faces to
        match removes the whole class of bug, and makes agent-authored geometry
        forgiving.
        """
        v, f = self.verts, self.faces
        geo = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        ref = self.normals[f].mean(axis=1)
        bad = (geo * ref).sum(axis=1) < 0
        if bad.any():
            self.faces[bad] = self.faces[bad][:, ::-1]
        return self

    def flat(self) -> "Mesh":
        """Split vertices so every face gets its own normal -- faceted look."""
        v = self.verts[self.faces].reshape(-1, 3)
        f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
        m = Mesh(v, f, normals=None)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        m.normals = np.repeat(normalize(fn), 3, axis=0)
        return m

    @property
    def n_tris(self): return len(self.faces)


def plane(w=1.0, d=1.0, nx=1, nz=1) -> Mesh:
    xs = np.linspace(-w / 2, w / 2, nx + 1, dtype=np.float32)
    zs = np.linspace(-d / 2, d / 2, nz + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    v = np.stack([gx.ravel(), np.zeros(gx.size, np.float32), gz.ravel()], 1)
    f = []
    for i in range(nx):
        for j in range(nz):
            a = i * (nz + 1) + j; b = a + 1; c = a + (nz + 1); d2 = c + 1
            f += [[a, c, b], [b, c, d2]]
    m = Mesh(v, np.array(f, np.int32))
    m.normals = np.tile(np.array([0, 1, 0], np.float32), (len(v), 1))   # a plane faces +Y
    return m.orient_to_normals()


def box(w=1.0, h=1.0, d=1.0) -> Mesh:
    x, y, z = w / 2, h / 2, d / 2
    v = np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],
                  [-x,-y, z],[x,-y, z],[x,y, z],[-x,y, z]], np.float32)
    f = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]], np.int32)
    return Mesh(v, f).flat()


def uv_sphere(r=1.0, segs=32, rings=16) -> Mesh:
    v, f = [], []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        for j in range(segs + 1):
            th = 2 * math.pi * j / segs
            v.append([r*math.sin(phi)*math.cos(th), r*math.cos(phi), r*math.sin(phi)*math.sin(th)])
    for i in range(rings):
        for j in range(segs):
            a = i*(segs+1)+j; b = a+segs+1
            f += [[a, b, a+1], [a+1, b, b+1]]
    m = Mesh(np.array(v, np.float32), np.array(f, np.int32))
    m.normals = normalize(m.verts)                                      # sphere: radial
    return m.orient_to_normals()


def cylinder(r=0.5, h=1.0, segs=24, caps=True) -> Mesh:
    v, f = [], []
    for j in range(segs):
        th = 2 * math.pi * j / segs
        x, z = r*math.cos(th), r*math.sin(th)
        v += [[x, -h/2, z], [x, h/2, z]]
    for j in range(segs):
        a, b = 2*j, 2*j+1
        c, d = (2*((j+1) % segs)), (2*((j+1) % segs)+1)
        f += [[a, c, b], [b, c, d]]
    if caps:
        top = len(v); v.append([0, h/2, 0])
        bot = len(v); v.append([0, -h/2, 0])
        for j in range(segs):
            f.append([top, 2*j+1, 2*((j+1) % segs)+1])
            f.append([bot, 2*((j+1) % segs), 2*j])
    m = Mesh(np.array(v, np.float32), np.array(f, np.int32))
    # Side vertices sit exactly on y = +/-h/2, so they cannot be told from cap
    # centres by height. They are identified by index instead: the two cap
    # centres, when present, are the last two vertices appended above.
    nv = m.verts.copy()
    nv[:, 1] = 0.0
    n = normalize(nv)
    if caps:
        n[-2] = np.array([0, 1, 0], np.float32)      # top centre
        n[-1] = np.array([0, -1, 0], np.float32)     # bottom centre
    m.normals = normalize(n)
    return m.orient_to_normals()


def torus(R=1.0, r=0.35, segs=32, rings=16) -> Mesh:
    v, f = [], []
    for i in range(rings):
        u = 2*math.pi*i/rings
        for j in range(segs):
            t = 2*math.pi*j/segs
            v.append([(R + r*math.cos(t))*math.cos(u), r*math.sin(t),
                      (R + r*math.cos(t))*math.sin(u)])
    for i in range(rings):
        for j in range(segs):
            a = i*segs + j; b = i*segs + (j+1) % segs
            c = ((i+1) % rings)*segs + j; d = ((i+1) % rings)*segs + (j+1) % segs
            f += [[a, c, b], [b, c, d]]
    m = Mesh(np.array(v, np.float32), np.array(f, np.int32))
    ring = m.verts.copy(); ring[:, 1] = 0.0
    ring = normalize(ring) * R                                          # nearest point on the tube axis
    m.normals = normalize(m.verts - ring)
    return m.orient_to_normals()


def terrain(w=10.0, d=10.0, nx=60, nz=60, height_fn=None) -> Mesh:
    """A displaced grid. height_fn(x, z) is vectorised over arrays."""
    m = plane(w, d, nx, nz)
    if height_fn is not None:
        y = height_fn(m.verts[:, 0], m.verts[:, 2])
        m.verts[:, 1] = np.asarray(y, np.float32)
        m.normals = m.vertex_normals()
        up = m.normals[:, 1] < 0
        m.normals[up] *= -1                                             # keep terrain facing up
        m.orient_to_normals()
    return m


# ---- materials, lights, camera ----------------------------------------------
@dataclass
class Material:
    color: tuple | str = "#cccccc"
    specular: float = 0.25
    shininess: float = 32.0
    rim: float = 0.0                      # rim-light strength
    rim_color: tuple | str = "#ffffff"
    emissive: float = 0.0
    toon: int = 0                         # >0 quantises diffuse into N bands
    texture: object = None                # fn(p_world (K,3), n (K,3)) -> (K,3) albedo multiplier
    surface: object = None                # fn(p_world (K,3), n (K,3)) -> materials.Surface
    ambient: float = 1.0
    double_sided: bool = False
    reflective: bool = False              # sample the planar reflection buffer

    def base(self) -> np.ndarray:
        return np.asarray(_c.parse(self.color)[:3], np.float32) / 255.0

    def rim_rgb(self) -> np.ndarray:
        return np.asarray(_c.parse(self.rim_color)[:3], np.float32) / 255.0


@dataclass
class Light:
    direction: tuple = (-0.4, -1.0, -0.5)   # directional: points *from* light
    color: tuple | str = "#ffffff"
    intensity: float = 1.0
    kind: str = "directional"               # or "point"
    position: tuple = (0, 5, 0)
    shadows: bool = False                   # cast shadows (directional only)
    shadow_size: int = 512
    shadow_bias: float = 0.02
    shadow_radius: float | None = None      # fit the map to this radius; None = auto
    shadow_strength: float = 0.82

    def rgb(self) -> np.ndarray:
        return np.asarray(_c.parse(self.color)[:3], np.float32) / 255.0 * self.intensity


@dataclass
class Camera:
    position: tuple = (0, 1.5, 5)
    target: tuple = (0, 0, 0)
    up: tuple = (0, 1, 0)
    fov: float = 45.0
    near: float = 0.1
    far: float = 200.0

    def view(self) -> np.ndarray:
        return look_at(self.position, self.target, self.up)


@dataclass
class Object3D:
    mesh: Mesh
    material: Material = field(default_factory=Material)
    matrix: np.ndarray = field(default_factory=identity)

    def at(self, x, y, z):
        self.matrix = translation(x, y, z) @ self.matrix; return self

    def rot(self, rx=0, ry=0, rz=0):
        self.matrix = self.matrix @ euler(rx, ry, rz); return self

    def scale(self, s, sy=None, sz=None):
        self.matrix = self.matrix @ scaling(s, sy, sz); return self


@dataclass
class Reflector:
    """A mirror plane: `dot(normal, p) + offset == 0`.

    A wet pitch, a polished floor, still water. The renderer's existing
    environment term reflects the *sky* along the mirror direction, which
    is most of what a car roof shows and almost none of what a wet ground
    shows. This reflects the scene.
    """
    normal: tuple = (0, 1, 0)
    offset: float = 0.0
    scale: float = 0.5           # render the reflection at this fraction of res
    blur: float = 1.0            # multiplies the roughness-driven blur radius
    f0: float = 0.03             # Fresnel at normal incidence; ~0.02-0.04 water
    strength: float = 1.0        # final multiplier, for taste

    def plane(self):
        n = normalize(np.asarray(self.normal, np.float32))
        return n, float(self.offset)


@dataclass
class Volume:
    """Participating medium: rain, mist, dust in a floodlight beam."""
    density: float = 0.02        # scattering coefficient, per world unit
    g: float = 0.76              # Henyey-Greenstein anisotropy, 0 = isotropic
    steps: int = 32
    scale: float = 0.5           # march at this fraction of resolution
    max_distance: float = 80.0
    color: tuple | str = "#ffffff"
    jitter: bool = True          # dither step offsets; off = visible banding


@dataclass
class Instances:
    """One mesh drawn N times, transformed in a single batched operation.

    `stage.add` costs a Python dispatch and a separate transform per
    object, which is fine for sixty and ruinous for six thousand. This
    transforms all N at once and hands the rasteriser one draw unit.

    Per-instance tint is quantised into `tint_buckets` groups rather than
    carried per vertex, because the rasteriser interpolates positions and
    normals but has no vertex-colour channel. Eight buckets is enough that
    a field of grass stops looking like wallpaper, and it costs eight draw
    units instead of six thousand.
    """
    mesh: "Mesh"
    matrices: np.ndarray                      # (N, 4, 4)
    material: "Material" = field(default_factory=lambda: Material())
    tint: np.ndarray = None                   # (N, 3) in 0..1, optional
    tint_buckets: int = 8
    cull: bool = True
    _built: list = field(default=None, repr=False)

    def __post_init__(self):
        self.matrices = np.asarray(self.matrices, np.float32).reshape(-1, 4, 4)
        if self.tint is not None:
            self.tint = np.asarray(self.tint, np.float32).reshape(-1, 3)

    @property
    def n(self) -> int:
        return len(self.matrices)


@dataclass
class Stage:
    camera: Camera = field(default_factory=Camera)
    objects: list = field(default_factory=list)
    lights: list = field(default_factory=list)
    ambient: tuple | str = "#2a3348"       # sky colour of the hemisphere term
    ground: tuple | str = "#140f0c"        # ground colour of the hemisphere term
    ambient_strength: float = 0.35
    background: tuple | str | None = None
    fog: tuple | None = None               # (color, start, end)
    sky: dict | None = None                # {"top","horizon","sun","sun_size","ground"}
    reflector: "Reflector | None" = None   # planar mirror; None = no extra pass
    volume: "Volume | None" = None         # participating medium; None = none
    instances: list = field(default_factory=list)
    _shadow_maps: list = field(default_factory=list, repr=False)
    _refl: object = field(default=None, repr=False)     # (buf, W, H) or None
    _in_reflection: bool = field(default=False, repr=False)

    def set_sky(self, top="#2a4a7a", horizon="#cfd8e8", sun=None, sun_size=3.0,
                ground="#1a1510", sun_color="#fff2d0"):
        """A gradient sky with an optional sun disc, shaded per background pixel."""
        self.sky = {"top": top, "horizon": horizon, "sun": sun, "sun_size": sun_size,
                    "ground": ground, "sun_color": sun_color}
        return self

    def add(self, mesh, material=None, matrix=None, **kw):
        o = Object3D(mesh, material or Material(**kw), identity() if matrix is None else matrix)
        self.objects.append(o)
        return o

    def light(self, **kw):
        l = Light(**kw); self.lights.append(l); return l

    def add_instances(self, mesh, matrices, material=None, **kw) -> "Instances":
        """Draw one mesh many times in a single batched transform."""
        g = Instances(mesh, matrices, material or Material(**kw)
                      if (material is not None or kw) else Material())
        self.instances.append(g)
        return g

    def set_reflector(self, normal=(0, 1, 0), offset=0.0, **kw) -> "Reflector":
        """Make a plane reflect the scene. Materials opt in with `reflective`."""
        self.reflector = Reflector(normal=normal, offset=offset, **kw)
        return self.reflector

    def set_volume(self, **kw) -> "Volume":
        """Fill the scene with a scattering medium the lights shine through."""
        self.volume = Volume(**kw)
        return self.volume

    def draw_units(self) -> list:
        """Every object the rasteriser must draw, instance groups expanded.

        An instance group becomes a handful of ordinary `Object3D`s -- one
        per tint bucket -- each holding a mesh that is already the whole
        batch welded together. The rasteriser therefore needs to know
        nothing about instancing: it sees a short list of big meshes
        instead of a long list of small ones, which is the entire point.
        """
        units = list(self.objects)
        for g in self.instances:
            units.extend(_bake_instances(g))
        return units


# ---- instancing -------------------------------------------------------------
def _bake_one(mesh, mats, material):
    """Weld N transformed copies of `mesh` into a single Object3D."""
    V = np.asarray(mesh.verts, np.float32)
    N = np.asarray(mesh.normals, np.float32)
    F = np.asarray(mesh.faces, np.int64)
    n, v = len(mats), len(V)
    # One einsum for every vertex of every instance, instead of N calls.
    vh = np.concatenate([V, np.ones((v, 1), np.float32)], 1)
    vw = np.einsum("nij,vj->nvi", mats, vh)[:, :, :3]
    nw = np.einsum("nij,vj->nvi", mats[:, :3, :3], N)
    nw = nw / np.maximum(np.linalg.norm(nw, axis=2, keepdims=True), 1e-9)
    faces = (F[None, :, :] + (np.arange(n) * v)[:, None, None]).reshape(-1, 3)
    m = Mesh(vw.reshape(-1, 3).astype(np.float32),
             faces.astype(np.int64),
             nw.reshape(-1, 3).astype(np.float32))
    return Object3D(m, material, identity())


def _bake_instances(g: "Instances") -> list:
    if g._built is not None:
        return g._built
    if g.n == 0:
        g._built = []
        return g._built
    if g.tint is None:
        g._built = [_bake_one(g.mesh, g.matrices, g.material)]
        return g._built
    # Quantise the tints, then one welded mesh per bucket. The rasteriser
    # has no vertex-colour channel, so variation has to arrive as a small
    # number of materials rather than as per-instance data.
    k = max(1, int(g.tint_buckets))
    q = np.clip((g.tint * k).astype(np.int32), 0, k - 1)
    key = (q[:, 0] * k + q[:, 1]) * k + q[:, 2]
    out = []
    for u in np.unique(key):
        sel = key == u
        mat = _replace_color(g.material, g.tint[sel].mean(0))
        out.append(_bake_one(g.mesh, g.matrices[sel], mat))
    g._built = out
    return out


def _replace_color(mat, rgb):
    from dataclasses import replace as _r
    return _r(mat, color=tuple(float(np.clip(c, 0, 1)) * 255 for c in rgb))


def scatter(n, width, depth, seed=0, y=0.0, jitter=0.85,
            scale=(1.0, 1.0), yaw="random", centre=(0.0, 0.0)):
    """Instance matrices on a rectangle: a jittered grid, not uniform random.

    Uniform random points clump, and clumping in a grass field reads as
    bald patches. A jittered grid costs one more line and does not.
    """
    rng = np.random.default_rng(seed)
    cols = max(1, int(round(math.sqrt(max(1, n) * width / max(depth, 1e-6)))))
    rows = max(1, int(math.ceil(max(1, n) / cols)))
    gx, gz = np.meshgrid((np.arange(cols) + 0.5) / cols,
                         (np.arange(rows) + 0.5) / rows, indexing="xy")
    p = np.stack([gx.ravel(), gz.ravel()], 1)[:n]
    p += (rng.random(p.shape) - 0.5) * jitter * np.array(
        [1.0 / cols, 1.0 / rows], np.float32)
    x = (p[:, 0] - 0.5) * width + centre[0]
    z = (p[:, 1] - 0.5) * depth + centre[1]
    s = rng.uniform(scale[0], scale[1], len(x)).astype(np.float32)
    a = (rng.random(len(x)) * 360.0 if yaw == "random"
         else np.full(len(x), float(yaw or 0.0)))
    M = np.zeros((len(x), 4, 4), np.float32)
    ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
    M[:, 0, 0] = ca * s; M[:, 0, 2] = sa * s
    M[:, 1, 1] = s
    M[:, 2, 0] = -sa * s; M[:, 2, 2] = ca * s
    M[:, 0, 3] = x; M[:, 1, 3] = y; M[:, 2, 3] = z; M[:, 3, 3] = 1.0
    return M


def scatter_on(mesh, n, seed=0, scale=(1.0, 1.0), yaw="random",
               slope_max=None, lift=0.0):
    """Instance matrices on an arbitrary mesh, area-weighted.

    Sampling triangles uniformly would crowd the small ones. Weighting by
    area is five lines and is the difference between grass that follows
    terrain and grass that pools wherever the mesh happens to be dense.
    """
    rng = np.random.default_rng(seed)
    V = np.asarray(mesh.verts, np.float32)
    F = np.asarray(mesh.faces, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-9)
    ok = np.ones(len(F), bool)
    if slope_max is not None:
        ok = nrm[:, 1] >= math.cos(math.radians(float(slope_max)))
    w = area * ok
    tot = w.sum()
    if tot <= 0:
        return np.zeros((0, 4, 4), np.float32)
    tri = rng.choice(len(F), int(n), p=w / tot)
    u = rng.random((int(n), 1)).astype(np.float32)
    v = rng.random((int(n), 1)).astype(np.float32)
    flip = (u + v) > 1.0
    u = np.where(flip, 1.0 - u, u)
    v = np.where(flip, 1.0 - v, v)
    P = a[tri] + u * (b[tri] - a[tri]) + v * (c[tri] - a[tri])
    P[:, 1] += float(lift)
    s = rng.uniform(scale[0], scale[1], int(n)).astype(np.float32)
    ang = (rng.random(int(n)) * 360.0 if yaw == "random"
           else np.full(int(n), float(yaw or 0.0)))
    M = np.zeros((int(n), 4, 4), np.float32)
    ca_, sa_ = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    M[:, 0, 0] = ca_ * s; M[:, 0, 2] = sa_ * s
    M[:, 1, 1] = s
    M[:, 2, 0] = -sa_ * s; M[:, 2, 2] = ca_ * s
    M[:, 0, 3] = P[:, 0]; M[:, 1, 3] = P[:, 1]; M[:, 2, 3] = P[:, 2]
    M[:, 3, 3] = 1.0
    return M


# ---- planar reflection ------------------------------------------------------
def mirror_matrix(normal, offset):
    """Reflect world space through the plane dot(n, p) + offset == 0."""
    n = normalize(np.asarray(normal, np.float32))
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] -= 2.0 * np.outer(n, n)
    M[:3, 3] = -2.0 * float(offset) * n
    return M


def _clip_above(tri, nrm, plane_n, plane_d, eps=1e-6):
    """Clip one world-space triangle to the half-space dot(n,p)+d >= 0.

    Without this, geometry *behind* the mirror is reflected into view and
    a goalpost appears to float under the grass. Returns a list of
    (verts, normals) pairs: none, one, or two triangles.
    """
    s = tri @ plane_n + plane_d
    keep = s >= -eps
    if keep.all():
        return [(tri, nrm)]
    if not keep.any():
        return []
    inside = [i for i in range(3) if keep[i]]
    outside = [i for i in range(3) if not keep[i]]

    def cut(i, j):
        t = s[i] / (s[i] - s[j])
        return (tri[i] + t * (tri[j] - tri[i]),
                normalize(nrm[i] + t * (nrm[j] - nrm[i])))

    if len(inside) == 1:
        i = inside[0]
        p1, n1 = cut(i, outside[0])
        p2, n2 = cut(i, outside[1])
        return [(np.array([tri[i], p1, p2], np.float32),
                 np.array([nrm[i], n1, n2], np.float32))]
    i, j = inside
    k = outside[0]
    p1, n1 = cut(i, k)
    p2, n2 = cut(j, k)
    return [(np.array([tri[i], tri[j], p1], np.float32),
             np.array([nrm[i], nrm[j], n1], np.float32)),
            (np.array([tri[j], p2, p1], np.float32),
             np.array([nrm[j], n2, n1], np.float32))]


# ---- the rasteriser ---------------------------------------------------------
def _clip_near(pv, pn, near):
    """Clip one triangle against the near plane, in view space (z <= -near).

    Sutherland-Hodgman walked in cyclic edge order, then fan-triangulated. Doing
    it by cases instead is where this went wrong before: with two vertices
    inside, the quad has to be emitted in polygon order, and picking the wrong
    pair produced a flipped degenerate triangle. That silently deleted most of
    any large surface crossing the near plane -- a ground plane would lose
    everything near the camera.
    """
    inside = pv[:, 2] <= -near
    k = int(inside.sum())
    if k == 3:
        return [(pv, pn)]
    if k == 0:
        return []

    poly_v, poly_n = [], []
    for i in range(3):
        j = (i + 1) % 3
        ci, cj = bool(inside[i]), bool(inside[j])
        if ci:
            poly_v.append(pv[i]); poly_n.append(pn[i])
        if ci != cj:
            za, zb = pv[i, 2], pv[j, 2]
            t = (-near - za) / ((zb - za) or 1e-9)
            poly_v.append(pv[i] + (pv[j] - pv[i]) * t)
            poly_n.append(pn[i] + (pn[j] - pn[i]) * t)

    if len(poly_v) < 3:
        return []
    out = []
    for i in range(1, len(poly_v) - 1):
        out.append((np.array([poly_v[0], poly_v[i], poly_v[i + 1]], np.float32),
                    np.array([poly_n[0], poly_n[i], poly_n[i + 1]], np.float32)))
    return out


def _mat_key(mat):
    """Two materials with this key shade identically, so shade them together.

    A scene composed from assets has one Material object per part -- a
    building is sixty-four objects and seven actual materials -- and shading
    each group separately costs a full pass over the frame's pixels for
    every one of them. The callables are compared by identity, never by
    value: two closures with the same code are still two different
    materials, and merging them would be a correctness bug rather than a
    slow render.
    """
    return (str(mat.color), float(mat.specular), float(mat.shininess),
            float(mat.rim), str(mat.rim_color), float(mat.emissive),
            int(mat.toon), float(mat.ambient), bool(mat.double_sided),
            bool(mat.reflective), id(mat.texture), id(mat.surface))


def _blur_for(stage, rbuf, mat, rough):
    """Blur the reflection buffer by how rough the reflector is.

    A rough surface scatters, so its reflection is soft; a wet sheet of
    water is nearly sharp. One separable box blur per distinct radius,
    cached on the stage for the frame, because every pixel of one
    material shares a radius and blurring per pixel would be absurd.
    """
    r = float(np.median(rough)) * float(stage.reflector.blur)
    rad = int(round(r * 10.0))
    if rad < 1:
        return rbuf
    cache = getattr(stage, "_refl_blur", None)
    if cache is None:
        cache = stage._refl_blur = {}
    hit = cache.get(rad)
    if hit is not None:
        return hit
    a = np.asarray(rbuf, np.float32)
    k = 2 * rad + 1
    for ax in (0, 1):
        pad = np.pad(a, [(rad, rad) if i == ax else (0, 0)
                         for i in range(a.ndim)], mode="edge")
        z = np.zeros_like(np.take(pad, [0], axis=ax))
        c = np.concatenate([z, np.cumsum(pad, axis=ax)], axis=ax)
        lo = np.take(c, np.arange(0, a.shape[ax]), axis=ax)
        hi = np.take(c, np.arange(k, a.shape[ax] + k), axis=ax)
        a = (hi - lo) / float(k)
    cache[rad] = a
    return a


def _shade(stage, mat, p_world, n, view_dir, screen=None):
    """Per-pixel shading for a batch of K surface points. Returns (K,3) linear RGB."""
    base = mat.base()[None, :]
    if mat.texture is not None:
        tex = np.asarray(mat.texture(p_world, n), np.float32)
        base = base * np.clip(tex, 0, 4)

    # A procedural material answers for more than colour. Roughness and
    # metalness vary per pixel and the normal may be perturbed, so all three
    # are resolved here, before any lighting, and the scalars on Material
    # become their defaults rather than the whole story. A material without
    # a surface takes the path below exactly as it always did.
    shin, spec_amt, spec_tint, diffuse = mat.shininess, mat.specular, 1.0, 1.0
    # A material without a `surface` still needs a roughness if it is
    # reflective: invert the roughness-to-exponent mapping used below so
    # the two paths agree about what 'polished' means.
    rough = np.full((len(p_world), 1), float(np.clip(
        1.0 - (math.log2(max(float(mat.shininess), 2.0)) - 1.0) / 10.0,
        0.02, 1.0)), np.float32)
    if mat.surface is not None:
        surf = mat.surface(p_world, n)
        base = base * np.clip(np.asarray(surf.albedo, np.float32), 0, 1)
        if surf.normal is not None:
            n = np.asarray(surf.normal, np.float32)
        rough = np.clip(np.asarray(surf.roughness, np.float32), 0.02, 1.0)
        # Roughness to a Blinn-Phong exponent. Bounded at both ends on
        # purpose: an unbounded exponent gives a highlight narrower than a
        # pixel, which aliases into sparkle instead of reading as polish.
        shin = np.exp2(1.0 + 10.0 * (1.0 - rough))
        metal = (np.zeros_like(rough) if surf.metal is None
                 else np.clip(np.asarray(surf.metal, np.float32), 0, 1))
        # Metals have no diffuse and tint their reflection; dielectrics
        # reflect about 4% of incident light, untinted. That one difference
        # is what separates brass from a brass-coloured plastic.
        diffuse = 1.0 - metal
        spec_tint = (1.0 - metal) + metal * base
        f0 = 0.04 * (1.0 - metal) + metal
        spec_amt = mat.specular * 4.0 * f0

    # Hemisphere ambient: sky above, bounce below. A cheap stand-in for GI.
    sky = np.asarray(_c.parse(stage.ambient)[:3], np.float32) / 255.0
    gnd = np.asarray(_c.parse(stage.ground)[:3], np.float32) / 255.0
    hemi = 0.5 + 0.5 * n[:, 1:2]
    amb = (gnd[None, :] + (sky - gnd)[None, :] * hemi) * stage.ambient_strength * mat.ambient
    out = base * amb * diffuse

    if mat.surface is not None:
        # A metal has no diffuse, and if nothing takes its place a metal
        # renders black: what you see in brass is the room, tinted by the
        # brass. So the same hemisphere is sampled again along the mirror
        # direction rather than the normal, tinted by the reflectance and
        # dulled by roughness. It is not a cubemap, but it is the term
        # whose absence makes metal look like charcoal.
        refl = normalize(2.0 * (n * view_dir).sum(1, keepdims=True) * n
                         - view_dir)
        if stage.sky is not None:
            env = sky_color(stage, refl)
        else:
            hemi_r = 0.5 + 0.5 * refl[:, 1:2]
            env = gnd[None, :] + (sky - gnd)[None, :] * hemi_r
        # Not scaled by ambient_strength: that constant stands in for
        # cosine-weighted irradiance, which is the right quantity for a
        # diffuse surface and the wrong one for a mirror. A mirror reflects
        # radiance, so it reflects whatever the sky actually is.
        out = out + env * spec_tint * f0 * (1.0 - rough * 0.65) * mat.ambient

    if (mat.reflective and screen is not None and stage._refl is not None
            and not stage._in_reflection):
        # A planar mirror shows what the mirrored camera saw at the *same*
        # screen position -- that identity is why this is a second render
        # rather than a ray trace. Sample it, blur it by roughness, and
        # weight it by Fresnel.
        rbuf, rw, rh = stage._refl
        pix, Wf, Hf = screen
        py_, px_ = np.divmod(np.asarray(pix), Wf)
        sx_ = np.clip((px_ * rw) // max(Wf, 1), 0, rw - 1)
        sy_ = np.clip((py_ * rh) // max(Hf, 1), 0, rh - 1)
        refl_rgb = _blur_for(stage, rbuf, mat, rough).reshape(-1, 3)[
            sy_ * rw + sx_]
        # Schlick. Without the angular term a reflection reads as a decal:
        # face-on water is barely reflective and grazing water is a mirror,
        # and a flat blend throws that away.
        c_ = np.clip((n * view_dir).sum(1, keepdims=True), 0.0, 1.0)
        rf0 = float(stage.reflector.f0)
        F = rf0 + (1.0 - rf0) * (1.0 - c_) ** 5
        F = F * float(stage.reflector.strength) * (1.0 - rough * 0.5)
        out = out * (1.0 - F) + refl_rgb * F

    maps = getattr(stage, "_shadow_maps", None) or [None] * len(stage.lights)
    for li, L in enumerate(stage.lights):
        lc = L.rgb()[None, :]
        shadow = 1.0
        if L.kind == "point":
            d = np.asarray(L.position, np.float32)[None, :] - p_world
            dist = np.linalg.norm(d, axis=1, keepdims=True)
            ldir = d / np.maximum(dist, 1e-6)
            atten = 1.0 / np.maximum(1.0 + 0.09 * dist + 0.032 * dist ** 2, 1e-6)
        else:
            ldir = -normalize(np.asarray(L.direction, np.float32))[None, :]
            ldir = np.broadcast_to(ldir, n.shape)
            atten = 1.0

        if li < len(maps) and maps[li] is not None:
            sf = _shadow_factor(maps[li], p_world, n, ldir)
            shadow = sf[:, None] if isinstance(sf, np.ndarray) else sf

        ndl = np.clip((n * ldir).sum(1, keepdims=True), 0, 1)
        if mat.toon > 0:
            ndl = np.ceil(ndl * mat.toon) / mat.toon      # cel banding
        out = out + base * lc * ndl * atten * shadow * diffuse

        if mat.specular > 0:
            h = normalize(ldir + view_dir)
            ndh = np.clip((n * h).sum(1, keepdims=True), 0, 1)
            if mat.surface is None:
                spec = np.power(ndh, shin) * spec_amt
            else:
                # Narrowing the lobe without brightening it would make a
                # polished surface darker than a rough one, which is
                # backwards: the energy goes into a smaller spot, it does
                # not go away.
                spec = (np.power(ndh, shin) * spec_amt
                        * (shin + 8.0) / 8.0 * spec_tint)
            if mat.toon > 0:
                spec = (spec > 0.35).astype(np.float32) * mat.specular
            out = out + lc * spec * atten * shadow

    if mat.rim > 0:
        f = np.power(1.0 - np.clip((n * view_dir).sum(1, keepdims=True), 0, 1), 3.0)
        out = out + mat.rim_rgb()[None, :] * f * mat.rim

    if mat.emissive > 0:
        out = out + base * mat.emissive
    return out


def render_reference(stage: Stage, width: int, height: int, ss: int = 2):
    """Straightforward per-triangle renderer. Kept as the correctness oracle
    that the fast vectorised path is tested against -- not used in production.
    """
    W, H = int(width * ss), int(height * ss)
    aspect = W / H
    f = 1.0 / math.tan(math.radians(stage.camera.fov) / 2)
    view = stage.camera.view()
    near = stage.camera.near

    color = np.zeros((H, W, 3), np.float32)
    depth = np.full((H, W), np.inf, np.float32)

    if stage.background is not None:
        bgc = np.asarray(_c.parse(stage.background)[:3], np.float32) / 255.0
        color[:] = bgc

    eye = np.asarray(stage.camera.position, np.float32)
    inv_view = np.linalg.inv(view)

    for obj in stage.draw_units():
        mesh, mat, M = obj.mesh, obj.material, obj.matrix
        vw = apply(M, mesh.verts)                       # world
        nw = normalize(apply_dir(M, mesh.normals))
        vv = apply(view, vw)                            # view space
        nv = nw                                         # shade in world space

        tris_v = vv[mesh.faces]                         # (T,3,3)
        tris_n = nv[mesh.faces]
        tris_w = vw[mesh.faces]

        # Cheap reject: whole triangle behind the near plane.
        keep = (tris_v[:, :, 2] <= -near).any(axis=1)
        tris_v, tris_n, tris_w = tris_v[keep], tris_n[keep], tris_w[keep]

        for ti in range(len(tris_v)):
            pieces = _clip_near(tris_v[ti], tris_n[ti], near)
            if not pieces:
                continue
            for (pv, pn) in pieces:
                wz = -pv[:, 2]                                  # positive depth
                if (wz <= 1e-6).any():
                    continue
                sx = (f / aspect) * pv[:, 0] / wz
                sy = f * pv[:, 1] / wz
                px = (sx + 1) * 0.5 * W
                py = (1 - sy) * 0.5 * H

                # Screen-space signed area. Y points down after projection, so a
                # front-facing (CCW in 3D) triangle comes out positive here.
                area = (px[1]-px[0])*(py[2]-py[0]) - (px[2]-px[0])*(py[1]-py[0])
                if abs(area) <= 1e-9:
                    continue             # degenerate
                if area > 0 and not mat.double_sided:
                    continue             # backface (sign fixed by the depth test in tests/)

                x0 = max(0, int(np.floor(px.min()))); x1 = min(W - 1, int(np.ceil(px.max())))
                y0 = max(0, int(np.floor(py.min()))); y1 = min(H - 1, int(np.ceil(py.max())))
                if x1 < x0 or y1 < y0:
                    continue

                gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32) + 0.5,
                                     np.arange(y0, y1 + 1, dtype=np.float32) + 0.5)
                l0 = ((px[1]-px[0])*(gy-py[0]) - (gx-px[0])*(py[1]-py[0])) / area
                l1 = ((px[2]-px[1])*(gy-py[1]) - (gx-px[1])*(py[2]-py[1])) / area
                l2 = 1.0 - l0 - l1
                # NOTE: l0 weights vertex 2, l1 weights vertex 0, l2 weights vertex 1
                m = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
                if not m.any():
                    continue

                iw = np.stack([l1[m] / wz[0], l2[m] / wz[1], l0[m] / wz[2]], 1)
                denom = iw.sum(1)
                zz = 1.0 / np.maximum(denom, 1e-12)

                sub = depth[y0:y1+1, x0:x1+1]
                closer = zz < sub[m]
                if not closer.any():
                    continue

                bw = iw[closer] * zz[closer][:, None]            # perspective-correct
                nrm = normalize(bw @ pn)
                # Always reconstruct world position from the (possibly clipped)
                # view-space vertices -- reusing the unclipped triangle's world
                # verts misplaces shading wherever the near plane cut it.
                pwl = apply(inv_view, bw @ pv)

                vdir = normalize(eye[None, :] - pwl)
                if mat.double_sided:
                    flip = (nrm * vdir).sum(1, keepdims=True) < 0
                    nrm = np.where(flip, -nrm, nrm)
                rgb = _shade(stage, mat, pwl, nrm, vdir)

                if stage.fog:
                    fc, fs, fe = stage.fog
                    fcol = np.asarray(_c.parse(fc)[:3], np.float32) / 255.0
                    ff = np.clip((zz[closer] - fs) / max(1e-6, fe - fs), 0, 1)[:, None]
                    rgb = rgb * (1 - ff) + fcol[None, :] * ff

                yi, xi = np.nonzero(m)
                yi = yi[closer] + y0; xi = xi[closer] + x0
                depth[yi, xi] = zz[closer]
                color[yi, xi] = rgb

    if ss > 1:
        color = color.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
        depth = depth.reshape(height, ss, width, ss).min(axis=(1, 3))
    return color, depth


# ---- shadows ----------------------------------------------------------------
def _scene_bounds(stage, focus_on_casters=True):
    """Centre and radius to fit a shadow map to.

    Fitting the whole scene is wrong when a large ground plane is present: the
    floor inflates the radius, texels become coarse and every shadow washes out.
    By default the map is fitted to the *casters* -- objects near the median
    size -- so a 60x60 floor no longer dictates resolution.
    """
    spans, cents = [], []
    for o in stage.draw_units():
        v = apply(o.matrix, o.mesh.verts)
        lo, hi = v.min(0), v.max(0)
        spans.append(float(np.linalg.norm(hi - lo)) / 2)
        cents.append((lo + hi) / 2)
    if not spans:
        return np.zeros(3, np.float32), 1.0
    spans = np.array(spans, np.float32)
    cents = np.array(cents, np.float32)

    keep = np.ones(len(spans), bool)
    if focus_on_casters and len(spans) > 1:
        # Drop outsized objects one at a time: a ground plane is typically an
        # order of magnitude larger than anything standing on it, and letting it
        # set the map extent makes every shadow coarse. Comparing against the
        # median of the *remaining* objects is scale-invariant and works even
        # when there are only two (where a plain median sits uselessly between).
        for _ in range(len(spans)):
            idx = np.nonzero(keep)[0]
            if len(idx) <= 1:
                break
            big = idx[int(np.argmax(spans[idx]))]
            others = spans[[i for i in idx if i != big]]
            if float(spans[big]) > 3.0 * float(np.median(others)):
                keep[big] = False
            else:
                break

    pts = []
    for o, k in zip(stage.draw_units(), keep):
        if k:
            pts.append(apply(o.matrix, o.mesh.verts))
    allp = np.concatenate(pts) if pts else cents
    lo, hi = allp.min(0), allp.max(0)
    centre = ((lo + hi) / 2).astype(np.float32)
    radius = float(np.linalg.norm(hi - lo)) / 2 + 1e-3
    return centre, radius


def shadow_pass(stage, light, size=512):
    """Orthographic depth map rendered from a directional light.

    Same scatter-min trick as the main rasteriser, but depth only: no shading,
    no colour, so it is cheap. Returns everything needed to project a world
    point into the map and compare depths.
    """
    centre, radius = _scene_bounds(stage)
    if light.shadow_radius:
        radius = float(light.shadow_radius)
    d = normalize(np.asarray(light.direction, np.float32))
    eye = centre - d * (radius * 2.2)
    up = np.array([0, 1, 0], np.float32)
    if abs(float(np.dot(d, up))) > 0.98:
        up = np.array([0, 0, 1], np.float32)
    view = look_at(eye, centre, up)

    verts, faces_off, tris = [], 0, []
    for o in stage.draw_units():
        vw = apply(o.matrix, o.mesh.verts)
        vv = apply(view, vw)
        tris.append(vv[o.mesh.faces])
    if not tris:
        return None
    tv = np.concatenate(tris)

    # Orthographic: x/y map straight to the map, -z is depth.
    half = radius * 1.05
    sx = (tv[:, :, 0] / half * 0.5 + 0.5) * size
    sy = (1 - (tv[:, :, 1] / half * 0.5 + 0.5)) * size
    wz = -tv[:, :, 2]

    depth = np.full(size * size, np.inf, np.float32)
    x0 = np.clip(np.floor(sx.min(1)), 0, size - 1).astype(np.int64)
    x1 = np.clip(np.ceil(sx.max(1)), 0, size - 1).astype(np.int64)
    y0 = np.clip(np.floor(sy.min(1)), 0, size - 1).astype(np.int64)
    y1 = np.clip(np.ceil(sy.max(1)), 0, size - 1).astype(np.int64)
    area = (sx[:, 1]-sx[:, 0])*(sy[:, 2]-sy[:, 0]) - (sx[:, 2]-sx[:, 0])*(sy[:, 1]-sy[:, 0])
    keep = (np.abs(area) > 1e-9) & (sx.max(1) >= 0) & (sx.min(1) < size) & \
           (sy.max(1) >= 0) & (sy.min(1) < size)
    sx, sy, wz, area, x0, x1, y0, y1 = (a[keep] for a in (sx, sy, wz, area, x0, x1, y0, y1))
    if len(sx) == 0:
        return None
    if fast.available():
        depth = fast.raster_depth(sx, sy, wz, area, size)
        return {"view": view, "half": half, "size": size,
                "depth": depth.reshape(size, size),
                "bias": light.shadow_bias * max(1.0, radius * 0.25),
                "strength": light.shadow_strength}

    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    npix = bw * bh

    # Chunk to bound memory, same as the colour pass.
    budget, start, acc, spans = 4_000_000, 0, 0, []
    for i, n in enumerate(npix):
        if acc + n > budget and i > start:
            spans.append((start, i)); start, acc = i, 0
        acc += n
    spans.append((start, len(npix)))

    for a0, a1 in spans:
        sl = slice(a0, a1)
        n = npix[sl]
        total = int(n.sum())
        if total == 0:
            continue
        tri = np.repeat(np.arange(a0, a1, dtype=np.int64), n)
        starts = np.cumsum(n) - n
        local = np.arange(total, dtype=np.int64) - np.repeat(starts, n)
        w_r = np.repeat(bw[sl], n)
        gx = (np.repeat(x0[sl], n) + local % w_r).astype(np.float32)
        gy = (np.repeat(y0[sl], n) + local // w_r).astype(np.float32)
        X, Y, A = sx[tri], sy[tri], area[tri]
        fx, fy = gx + 0.5, gy + 0.5
        l0 = ((X[:, 1]-X[:, 0])*(fy-Y[:, 0]) - (fx-X[:, 0])*(Y[:, 1]-Y[:, 0])) / A
        l1 = ((X[:, 2]-X[:, 1])*(fy-Y[:, 1]) - (fx-X[:, 1])*(Y[:, 2]-Y[:, 1])) / A
        l2 = 1.0 - l0 - l1
        ins = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not ins.any():
            continue
        tri2 = tri[ins]
        z = l1[ins]*wz[tri2][:, 0] + l2[ins]*wz[tri2][:, 1] + l0[ins]*wz[tri2][:, 2]
        pix = gy[ins].astype(np.int64) * size + gx[ins].astype(np.int64)
        np.minimum.at(depth, pix, z)

    return {"view": view, "half": half, "size": size, "depth": depth.reshape(size, size),
            "bias": light.shadow_bias * max(1.0, radius * 0.25),
            "strength": light.shadow_strength}


def _shadow_factor(sm, p_world, normal=None, ldir=None):
    """1 = lit, 0 = fully shadowed, for a batch of world points.

    Uses normal-offset bias: the sample point is pushed along the surface normal
    by roughly one shadow-map texel before projection, scaled up as the surface
    turns away from the light. A constant depth bias cannot cope with a large
    map footprint and the whole ground self-shadows ("shadow acne").
    """
    if sm is None:
        return 1.0
    pw = p_world
    if normal is not None:
        texel = 2.0 * sm["half"] / sm["size"]
        if ldir is not None:
            ndl = np.clip((normal * ldir).sum(1, keepdims=True), 0.0, 1.0)
            slope = np.clip(1.0 - ndl, 0.0, 1.0)
        else:
            slope = 0.5
        pw = p_world + normal * (texel * (1.6 + 3.2 * slope))
    pv = apply(sm["view"], pw)
    half, size = sm["half"], sm["size"]
    u = (pv[:, 0] / half * 0.5 + 0.5) * size
    v = (1 - (pv[:, 1] / half * 0.5 + 0.5)) * size
    z = -pv[:, 2]
    xi = np.clip(u.astype(np.int64), 0, size - 1)
    yi = np.clip(v.astype(np.int64), 0, size - 1)
    inside = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    # 2x2 percentage-closer filtering softens the stair-stepping for free.
    lit = np.zeros(len(p_world), np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        d = sm["depth"][np.clip(yi + dy, 0, size - 1), np.clip(xi + dx, 0, size - 1)]
        lit += np.where(np.isfinite(d) & (z > d + sm["bias"]), 0.0, 1.0)
    lit /= 4.0
    lit = np.where(inside, lit, 1.0)
    return 1.0 - (1.0 - lit) * sm["strength"]


def sky_color(stage, dirs):
    """Evaluate the sky for a batch of unit view directions."""
    sk = stage.sky
    top = np.asarray(_c.parse(sk["top"])[:3], np.float32) / 255.0
    hor = np.asarray(_c.parse(sk["horizon"])[:3], np.float32) / 255.0
    gnd = np.asarray(_c.parse(sk.get("ground", "#1a1510"))[:3], np.float32) / 255.0
    y = dirs[:, 1:2]
    up = np.clip(y, 0, 1) ** 0.42
    out = hor[None, :] + (top - hor)[None, :] * up
    below = (y < 0).ravel()
    if below.any():
        t = np.clip(-y[below] * 3.0, 0, 1)
        out[below] = hor[None, :] + (gnd - hor)[None, :] * t
    if sk.get("sun") is not None:
        sd = -normalize(np.asarray(sk["sun"], np.float32))
        cosang = np.clip(dirs @ sd, -1, 1)[:, None]
        sz = math.cos(math.radians(max(0.2, sk.get("sun_size", 3.0))))
        sc = np.asarray(_c.parse(sk.get("sun_color", "#fff2d0"))[:3], np.float32) / 255.0
        disc = (cosang > sz).astype(np.float32)
        glow = np.power(np.clip(cosang, 0, 1), 220.0) * 0.8 + \
               np.power(np.clip(cosang, 0, 1), 12.0) * 0.12
        out = out + sc[None, :] * (disc * 6.0 + glow)
    return out


# ---- vectorised rasteriser --------------------------------------------------
def _gather(stage, view, near, units=None, clip_plane=None):
    """Flatten every object into view-space triangles, near-clipped, with a
    material id per triangle. The clip loop only touches triangles that
    actually straddle the plane, which is a handful in a typical frame.

    `clip_plane` is an optional `(normal, offset)` in world space; only
    the half-space `dot(n,p)+offset >= 0` survives. The reflection pass
    uses it to drop everything behind the mirror.
    """
    V, N, MID = [], [], []
    for mi, obj in enumerate(stage.objects if units is None else units):
        vw = apply(obj.matrix, obj.mesh.verts)
        nw = normalize(apply_dir(obj.matrix, obj.mesh.normals))
        if clip_plane is not None:
            pn, pd = clip_plane
            tw, tnw = vw[obj.mesh.faces], nw[obj.mesh.faces]
            side = (tw @ pn + pd) >= -1e-6
            cnt = side.sum(axis=1)
            whole = cnt == 3
            cut = (cnt > 0) & (cnt < 3)
            kv = [tw[whole]] if whole.any() else []
            kn = [tnw[whole]] if whole.any() else []
            for t in np.nonzero(cut)[0]:
                for (p, q) in _clip_above(tw[t], tnw[t], pn, pd):
                    kv.append(p[None]); kn.append(q[None])
            if not kv:
                continue
            tw = np.concatenate(kv).reshape(-1, 3)
            tnw = np.concatenate(kn).reshape(-1, 3)
            vv = apply(view, tw).reshape(-1, 3, 3)
            tvn = tnw.reshape(-1, 3, 3)
            behind = (vv[:, :, 2] > -near).sum(axis=1)
            full = behind == 0
            if full.any():
                V.append(vv[full]); N.append(tvn[full])
                MID.append(np.full(int(full.sum()), mi, np.int32))
            straddle = (behind > 0) & (behind < 3)
            if straddle.any():
                cv, cn = [], []
                for k in np.nonzero(straddle)[0]:
                    for (pv, pn_) in _clip_near(vv[k], tvn[k], near):
                        cv.append(pv); cn.append(pn_)
                if cv:
                    V.append(np.array(cv, np.float32))
                    N.append(np.array(cn, np.float32))
                    MID.append(np.full(len(cv), mi, np.int32))
            continue
        vv = apply(view, vw)
        tv, tn = vv[obj.mesh.faces], nw[obj.mesh.faces]
        behind = (tv[:, :, 2] > -near).sum(axis=1)
        full = behind == 0
        if full.any():
            V.append(tv[full]); N.append(tn[full])
            MID.append(np.full(int(full.sum()), mi, np.int32))
        straddle = (behind > 0) & (behind < 3)
        if straddle.any():
            cv, cn = [], []
            for k in np.nonzero(straddle)[0]:
                for (pv, pn) in _clip_near(tv[k], tn[k], near):
                    cv.append(pv); cn.append(pn)
            if cv:
                V.append(np.array(cv, np.float32)); N.append(np.array(cn, np.float32))
                MID.append(np.full(len(cv), mi, np.int32))
    if not V:
        return (np.zeros((0, 3, 3), np.float32), np.zeros((0, 3, 3), np.float32),
                np.zeros(0, np.int32))
    return np.concatenate(V), np.concatenate(N), np.concatenate(MID)


def hg_phase(cos_theta, g=0.76):
    """Henyey-Greenstein. `g` 0 is isotropic; 0.6-0.8 is rain and mist.

    This is what makes a beam a beam. Isotropic scattering spreads light
    evenly and reads as flat fog no matter how the density is tuned; HG
    concentrates it forward, so looking into a light is bright and looking
    across it is not.
    """
    g = float(np.clip(g, -0.95, 0.95))
    d = 1.0 + g * g - 2.0 * g * cos_theta
    return (1.0 - g * g) / (4.0 * np.pi * np.maximum(d, 1e-6) ** 1.5)


def volumetric_pass(stage, depth, width, height, camera=None):
    """Ray-marched single scattering. Returns linear radiance to *add*.

    The occlusion oracle is the shadow map that shadow_pass already built.
    Nothing in `_shadow_factor` requires its query point to lie on a
    surface, so handing it a point in mid-air answers the question that
    makes a beam look solid: is this piece of air lit? That is where the
    dark wedge behind a body in a floodlight comes from, and it costs no
    new data structure.
    """
    V = stage.volume
    if V is None or not stage.lights:
        return np.zeros((height, width, 3), np.float32)
    cam = camera or stage.camera
    sc = max(0.05, min(1.0, float(V.scale)))
    w, h = max(4, int(width * sc)), max(4, int(height * sc))

    d = np.asarray(depth, np.float32)
    if d.shape != (h, w):
        yi = np.clip((np.arange(h) * d.shape[0]) // h, 0, d.shape[0] - 1)
        xi = np.clip((np.arange(w) * d.shape[1]) // w, 0, d.shape[1] - 1)
        d = d[yi][:, xi]
    d = np.where(np.isfinite(d), d, V.max_distance)
    far = np.minimum(d.ravel(), float(V.max_distance))

    aspect = w / h
    fl = 1.0 / math.tan(math.radians(cam.fov) / 2)
    inv_view = np.linalg.inv(cam.view())
    eye = np.asarray(cam.position, np.float32)
    py_, px_ = np.divmod(np.arange(h * w), w)
    ndx = ((px_ + 0.5) / w * 2 - 1) * aspect / fl
    ndy = (1 - (py_ + 0.5) / h * 2) / fl
    rays = np.stack([ndx, ndy, -np.ones_like(ndx)], 1).astype(np.float32)
    rays = normalize(apply_dir(inv_view, rays))

    steps = max(1, int(V.steps))
    # Jittered offsets. Uniform step positions band into visible rings;
    # a per-pixel dither turns that banding into noise, which the
    # half-res upsample then smooths away. This single line is the
    # difference between 32 steps looking clean and looking ringed.
    if V.jitter:
        rng = np.random.default_rng(12345)
        off = rng.random(h * w).astype(np.float32)
    else:
        off = np.full(h * w, 0.5, np.float32)

    vcol = np.asarray(_c.parse(V.color)[:3], np.float32) / 255.0
    acc = np.zeros((h * w, 3), np.float32)
    maps = getattr(stage, "_shadow_maps", None) or [None] * len(stage.lights)
    dt = far / steps

    for i in range(steps):
        t = (i + off) * dt
        pts = eye[None, :] + rays * t[:, None]
        for li, L in enumerate(stage.lights):
            lc = L.rgb()
            if L.kind == "point":
                dv = np.asarray(L.position, np.float32)[None, :] - pts
                dist = np.linalg.norm(dv, axis=1, keepdims=True)
                ldir = dv / np.maximum(dist, 1e-6)
                atten = 1.0 / np.maximum(
                    1.0 + 0.09 * dist + 0.032 * dist ** 2, 1e-6)
            else:
                ldir = -normalize(np.asarray(L.direction, np.float32))[None, :]
                ldir = np.broadcast_to(ldir, pts.shape)
                atten = 1.0
            vis = 1.0
            if li < len(maps) and maps[li] is not None:
                sf = _shadow_factor(maps[li], pts)
                vis = sf[:, None] if isinstance(sf, np.ndarray) else sf
            cosa = (ldir * (-rays)).sum(1, keepdims=True)
            ph = hg_phase(cosa, V.g)
            acc += (vis * atten * ph * float(V.density)
                    * dt[:, None] * lc[None, :] * vcol[None, :])

    out = acc.reshape(h, w, 3)
    if (h, w) != (height, width):
        yi = np.clip((np.arange(height) * h) // height, 0, h - 1)
        xi = np.clip((np.arange(width) * w) // width, 0, w - 1)
        out = out[yi][:, xi]
    return np.ascontiguousarray(out, np.float32)


def render(stage: Stage, width: int, height: int, ss: int = 2,
           chunk_pixels: int = 6_000_000, backend: str = "auto",
           _camera=None, _clip_plane=None, _flip_winding=False):
    """Render the stage. Returns (rgb float32 HxWx3 linear, depth float32 HxW).

    Vectorised: every triangle is projected at once, candidate pixels for all
    triangles are expanded into one flat array, the depth buffer is resolved
    with a single scatter-min, and shading runs once per material over only the
    pixels that survived. That removes the per-triangle Python overhead, which
    is what made the straightforward version unusable on dense meshes.

    `backend` picks who does the visibility pass. "auto" uses the Rust core
    when it is loaded and this code when it is not; "python" and "rust" ask
    for one by name, and "rust" raises if it is unavailable rather than
    quietly doing something else. Shading is the same code either way: the
    backend decides which triangle is seen where, and nothing else.
    """
    use_fast = (fast.available() if backend == "auto"
                else backend == "rust")
    if backend == "rust" and not fast.available():
        raise RuntimeError(f"the Rust core is not available: {fast.why()}")
    if backend not in ("auto", "python", "rust"):
        raise ValueError(f"backend must be auto, python or rust, not {backend!r}")
    W, H = int(width * ss), int(height * ss)
    aspect = W / H
    cam = _camera or stage.camera
    fl = 1.0 / math.tan(math.radians(cam.fov) / 2)
    view = cam.view()
    inv_view = np.linalg.inv(view)
    near = cam.near
    eye = np.asarray(cam.position, np.float32)
    units = stage.draw_units()
    if stage._in_reflection:
        # A mirror must not appear in its own reflection. The mirrored
        # camera sits on the far side of the plane looking back through
        # it, so leaving the reflector in means the reflector occludes
        # everything and the buffer comes back as a flat sheet of floor.
        units = [u for u in units
                 if not getattr(u.material, 'reflective', False)]

    color = np.zeros((H * W, 3), np.float32)
    depth = np.full(H * W, np.inf, np.float32)
    if stage.background is not None:
        color[:] = np.asarray(_c.parse(stage.background)[:3], np.float32) / 255.0

    # Shadow maps are rendered once per frame, before any shading needs them.
    if not stage._in_reflection:
        stage._shadow_maps = [shadow_pass(stage, L, L.shadow_size)
                              if (L.shadows and L.kind == "directional") else None
                              for L in stage.lights]

    # The reflection pass. Render the scene from the mirrored camera, clipped
    # to the half-space in front of the mirror, with the winding reversed
    # because mirroring flips handedness. Guarded against recursion: a mirror
    # may not see itself reflecting.
    if (stage.reflector is not None and not stage._in_reflection
            and any(getattr(o.material, "reflective", False) for o in units)):
        pn, pd = stage.reflector.plane()
        M = mirror_matrix(pn, pd)
        rc = Camera(position=tuple(apply(M, np.asarray(cam.position,
                                                       np.float32)[None])[0]),
                    target=tuple(apply(M, np.asarray(cam.target,
                                                     np.float32)[None])[0]),
                    up=tuple(apply_dir(M, np.asarray(cam.up,
                                                     np.float32)[None])[0]),
                    fov=cam.fov, near=cam.near, far=cam.far)
        s = max(0.05, min(1.0, float(stage.reflector.scale)))
        rw, rh = max(8, int(width * s)), max(8, int(height * s))
        stage._in_reflection = True
        try:
            rbuf, _ = render(stage, rw, rh, ss=1, chunk_pixels=chunk_pixels,
                             backend=backend, _camera=rc,
                             _clip_plane=(pn, pd), _flip_winding=True)
        finally:
            stage._in_reflection = False
        stage._refl = (rbuf, rw, rh)
    elif not stage._in_reflection:
        stage._refl = None

    def _finalise():
        # Sky fills whatever the geometry did not cover. This has to run on
        # every exit path, including the empty-scene ones -- otherwise a frame
        # that is nothing but sky comes out black.
        if stage.sky is not None:
            miss = ~np.isfinite(depth)
            if miss.any():
                idx = np.nonzero(miss)[0]
                py_, px_ = np.divmod(idx, W)
                ndx = ((px_ + 0.5) / W * 2 - 1) * aspect / fl
                ndy = (1 - (py_ + 0.5) / H * 2) / fl
                rays = np.stack([ndx, ndy, -np.ones_like(ndx)], 1).astype(np.float32)
                rays = normalize(apply_dir(inv_view, rays))
                color[idx] = sky_color(stage, rays)
        c = color.reshape(H, W, 3)
        dp = depth.reshape(H, W)
        if ss > 1:
            c = c.reshape(height, ss, width, ss, 3).mean(axis=(1, 3))
            dp = dp.reshape(height, ss, width, ss).min(axis=(1, 3))
        # Scattering is added in linear light, before any tonemap, so
        # bloom picks the beam up and ACES rolls it off. Added after the
        # sRGB encode it would read as a pasted-on overlay.
        if stage.volume is not None and not stage._in_reflection:
            c = c + volumetric_pass(stage, dp, width, height, camera=cam)
        return c, dp

    tv, tn, mid = _gather(stage, view, near, units=units,
                          clip_plane=_clip_plane)
    if len(tv) == 0:
        return _finalise()

    wz = -tv[:, :, 2]
    bad = (wz <= 1e-6).any(axis=1)
    tv, tn, mid, wz = tv[~bad], tn[~bad], mid[~bad], wz[~bad]

    px = (fl / aspect) * tv[:, :, 0] / wz
    py = tv[:, :, 1] / wz * fl
    sx = (px + 1) * 0.5 * W
    sy = (1 - py) * 0.5 * H

    area = (sx[:, 1]-sx[:, 0])*(sy[:, 2]-sy[:, 0]) - (sx[:, 2]-sx[:, 0])*(sy[:, 1]-sy[:, 0])
    # Mirroring flips handedness, so the reflection pass keeps the
    # triangles the main pass would have culled.
    front = (area > 1e-9) if _flip_winding else (area < -1e-9)
    ds = np.array([u.material.double_sided for u in units])
    keep = front | (ds[mid] & (np.abs(area) > 1e-9))
    tv, tn, mid, wz, sx, sy, area = (a[keep] for a in (tv, tn, mid, wz, sx, sy, area))
    if len(tv) == 0:
        return _finalise()

    x0 = np.clip(np.floor(sx.min(1)), 0, W - 1).astype(np.int64)
    x1 = np.clip(np.ceil(sx.max(1)), 0, W - 1).astype(np.int64)
    y0 = np.clip(np.floor(sy.min(1)), 0, H - 1).astype(np.int64)
    y1 = np.clip(np.ceil(sy.max(1)), 0, H - 1).astype(np.int64)
    onscreen = (sx.max(1) >= 0) & (sx.min(1) < W) & (sy.max(1) >= 0) & (sy.min(1) < H)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    npix = bw * bh
    ok = onscreen & (npix > 0)
    tv, tn, mid, wz, sx, sy, area, x0, y0, bw, bh, npix = \
        (a[ok] for a in (tv, tn, mid, wz, sx, sy, area, x0, y0, bw, bh, npix))
    if len(tv) == 0:
        return _finalise()

    # Chunk so the candidate-pixel array never blows up memory on big triangles.
    bounds, acc, start = [], 0, 0
    for i, n in enumerate(npix):
        if acc + n > chunk_pixels and i > start:
            bounds.append((start, i)); start, acc = i, 0
        acc += n
    bounds.append((start, len(npix)))

    def _paint(tri, bwt, z, pix, nrm=None, pvv=None):
        """Shade the pixels that won, whichever backend decided they won.

        Both paths end here on purpose. The backends disagree about how to
        find the visible triangle; they must not be able to disagree about
        what it then looks like. The Rust core interpolates the normal and
        the view position itself and passes them in; the Python path has to
        gather and interpolate them here.
        """
        if nrm is None:
            nrm = normalize(np.einsum("ij,ijk->ik", bwt, tn[tri]))
            pvv = np.einsum("ij,ijk->ik", bwt, tv[tri])
        pwl = apply(inv_view, pvv)
        vdir = normalize(eye[None, :] - pwl)

        mids = mid[tri]
        out = np.zeros((len(pix), 3), np.float32)
        # Group the visible objects by what they actually shade like, not by
        # which object they are. Each group costs one pass over its pixels,
        # so the count of groups is the count of passes.
        groups = {}
        for m in np.unique(mids):
            groups.setdefault(_mat_key(units[m].material),
                              []).append(int(m))
        for ms in groups.values():
            sel = (mids == ms[0]) if len(ms) == 1 else np.isin(mids, ms)
            mat = units[ms[0]].material
            nn = nrm[sel]
            if mat.double_sided:
                flip = (nn * vdir[sel]).sum(1, keepdims=True) < 0
                nn = np.where(flip, -nn, nn)
            out[sel] = _shade(stage, mat, pwl[sel], nn, vdir[sel],
                              screen=(pix[sel], W, H))

        if stage.fog:
            fc, fs, fe = stage.fog
            fcol = np.asarray(_c.parse(fc)[:3], np.float32) / 255.0
            ff = np.clip((z - fs) / max(1e-6, fe - fs), 0, 1)[:, None]
            out = out * (1 - ff) + fcol[None, :] * ff
        color[pix] = out

    if use_fast:
        # The Rust core walks the scanlines a triangle actually covers, so
        # the candidate pixels the loop below has to build never exist.
        tri_id, zb, _bw, nrm_b, pos_b = fast.raster(
            sx, sy, wz, area, W, H, normals=tn, positions=tv)
        seen = tri_id >= 0
        if not seen.any():
            return _finalise()
        pix = np.nonzero(seen)[0]
        tri = tri_id[pix].astype(np.int64)
        z = zb[pix]
        depth[pix] = z
        _paint(tri, None, z, pix, nrm=nrm_b[pix], pvv=pos_b[pix])
        return _finalise()

    for (a0, a1) in bounds:
        sl = slice(a0, a1)
        n = npix[sl]
        total = int(n.sum())
        if total == 0:
            continue
        tri = np.repeat(np.arange(a0, a1, dtype=np.int64), n)
        starts = np.cumsum(n) - n
        local = np.arange(total, dtype=np.int64) - np.repeat(starts, n)
        w_r = np.repeat(bw[sl], n)
        gx = (np.repeat(x0[sl], n) + local % w_r).astype(np.float32)
        gy = (np.repeat(y0[sl], n) + local // w_r).astype(np.float32)

        X, Y, A = sx[tri], sy[tri], area[tri]
        fx, fy = gx + 0.5, gy + 0.5
        l0 = ((X[:, 1]-X[:, 0])*(fy-Y[:, 0]) - (fx-X[:, 0])*(Y[:, 1]-Y[:, 0])) / A
        l1 = ((X[:, 2]-X[:, 1])*(fy-Y[:, 1]) - (fx-X[:, 1])*(Y[:, 2]-Y[:, 1])) / A
        l2 = 1.0 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        tri, l0, l1, l2 = tri[inside], l0[inside], l1[inside], l2[inside]
        pix = (gy[inside].astype(np.int64) * W + gx[inside].astype(np.int64))

        Wz = wz[tri]
        iw = np.stack([l1 / Wz[:, 0], l2 / Wz[:, 1], l0 / Wz[:, 2]], 1)
        z = 1.0 / np.maximum(iw.sum(1), 1e-12)

        np.minimum.at(depth, pix, z)
        win = depth[pix] == z
        if not win.any():
            continue
        tri, iw, z, pix = tri[win], iw[win], z[win], pix[win]
        # Deduplicate exact ties so one pixel is shaded once.
        order = np.argsort(pix, kind="stable")
        tri, iw, z, pix = tri[order], iw[order], z[order], pix[order]
        uniq = np.ones(len(pix), bool)
        uniq[1:] = pix[1:] != pix[:-1]
        tri, iw, z, pix = tri[uniq], iw[uniq], z[uniq], pix[uniq]

        _paint(tri, iw * z[:, None], z, pix)

    return _finalise()
