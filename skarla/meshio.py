# SPDX-License-Identifier: AGPL-3.0-or-later
"""Import real geometry: OBJ/MTL and glTF/GLB, into this toolkit's meshes.

Everything else here builds geometry from equations, which is the right way
to make a tree, a wall or a camera move -- forms with few parameters and no
particular identity. It is the wrong way to make a person. A believable human
head is days of sculpting or a scan; ears, eyelids, lips and hair strands are
not blend radii you tune, they are modelled or measured. Procedural humans
converge on stylised, however long you push them.

So this module is the other door. Load a scan, a sculpt, a MakeHuman or SMPL
export, a photogrammetry capture, a CC0 asset -- and the rest of the toolkit
does what it is genuinely good at with it: pose it, light it, shadow it,
collide it, cut it, grade it to a reference, and measure every frame.

```python
from skarla import meshio

model = meshio.load("refs/person.obj", height=1.78)   # scaled, grounded
model.place(stage, at=(0, 0, -4), facing=25)
print(model.summary())
```

The importer is deliberately forgiving: quads and n-gons are triangulated,
missing normals are computed, negative and relative indices are resolved,
unknown material keys are ignored, and a file with no materials still loads.
Geometry you did not author is the common case here, and refusing it on a
technicality helps nobody.

Nothing is uploaded and nothing phones home: these are local files read with
the standard library.
"""
from __future__ import annotations

import base64
import json
import os
import struct

import numpy as np

from . import three
from .assets import Asset, Part

__all__ = ["load", "load_obj", "load_gltf", "save_obj", "Model",
           "SUPPORTED", "probe"]

SUPPORTED = (".obj", ".gltf", ".glb")

# glTF accessor component types -> numpy dtypes, and element widths.
_CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
          5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
          "MAT2": 4, "MAT3": 9, "MAT4": 16}


class Model(Asset):
    """An imported asset. An `Asset`, so it places and measures like any other."""

    def __init__(self, name, parts, source="", params=None, anchors=None):
        super().__init__(name, list(parts), dict(params or {}),
                         dict(anchors or {}))
        self.source = source

    def summary(self) -> dict:
        lo, hi = self.bounds
        return {"source": os.path.basename(self.source),
                "parts": len(self.parts), "triangles": self.n_tris,
                "vertices": int(sum(len(p.mesh.verts) for p in self.parts)),
                "size": [round(float(v), 4) for v in (hi - lo)],
                "min_y": round(float(lo[1]), 6),
                "materials": sorted({str(p.material.color)
                                     for p in self.parts})[:12]}


# -- shared post-processing ---------------------------------------------------
def _orient(parts, up, flip_z):
    """Bring a file's axis convention round to this toolkit's Y-up, +Z front."""
    m = three.identity()
    if str(up).upper() == "Z":                      # Z-up (Blender, many CADs)
        m = three.rotation((1, 0, 0), -90.0) @ m
    if flip_z:
        m = three.scaling(1.0, 1.0, -1.0) @ m
    if np.allclose(m, three.identity()):
        return parts
    for p in parts:
        p.matrix = m @ p.matrix
    return parts


def _resize(parts, height=None, scale=None, ground=True, centre=True):
    """Scale to a real-world height, centre on X/Z, and stand it on y=0."""
    if not parts:
        return parts
    v = np.concatenate([p.world_verts() for p in parts])
    lo, hi = v.min(axis=0), v.max(axis=0)
    k = float(scale) if scale else 1.0
    if height:
        span = float(hi[1] - lo[1])
        k = float(height) / span if span > 1e-12 else 1.0
    if abs(k - 1.0) > 1e-12:
        s = three.scaling(k)
        for p in parts:
            p.matrix = s @ p.matrix
        lo, hi = lo * k, hi * k
    dx = -(lo[0] + hi[0]) / 2.0 if centre else 0.0
    dz = -(lo[2] + hi[2]) / 2.0 if centre else 0.0
    dy = -lo[1] if ground else 0.0
    if abs(dx) > 1e-12 or abs(dy) > 1e-12 or abs(dz) > 1e-12:
        t = three.translation(dx, dy, dz)
        for p in parts:
            p.matrix = t @ p.matrix
    return parts


def _anchors(parts):
    """Useful points on an arbitrary mesh, so it composes like a built asset."""
    v = np.concatenate([p.world_verts() for p in parts])
    lo, hi = v.min(axis=0), v.max(axis=0)
    mid = (lo + hi) / 2.0
    return {"base": (float(mid[0]), float(lo[1]), float(mid[2])),
            "top": (float(mid[0]), float(hi[1]), float(mid[2])),
            "centre": tuple(float(x) for x in mid),
            "front": (float(mid[0]), float(mid[1]), float(hi[2]))}


def load(path, height=None, scale=None, up="Y", flip_z=False, ground=True,
         centre=True, smooth=None, name=None) -> Model:
    """Load any supported mesh file.

    `height` rescales to real-world metres, which is almost always what you
    want: exported assets arrive in centimetres, inches or arbitrary units,
    and a person 175 units tall will not light or collide correctly against a
    5-metre tree. `up="Z"` handles Blender-convention files.
    """
    ext = os.path.splitext(str(path))[1].lower()
    if ext == ".obj":
        parts = load_obj(path, smooth=smooth)
    elif ext in (".gltf", ".glb"):
        parts = load_gltf(path, smooth=smooth)
    else:
        raise ValueError(f"unsupported mesh format {ext!r}; "
                         f"have {', '.join(SUPPORTED)}")
    if not parts:
        raise ValueError(f"{path}: no geometry found")
    parts = _resize(_orient(parts, up, flip_z), height, scale, ground, centre)
    return Model(name or os.path.splitext(os.path.basename(str(path)))[0],
                 parts, source=str(path), anchors=_anchors(parts))


def probe(path) -> dict:
    """What is in this file, without committing to the full load."""
    m = load(path)
    return m.summary()


# -- Wavefront OBJ ------------------------------------------------------------
def _mtl(path):
    """Parse an MTL into `three.Material`s. Unknown keys are ignored."""
    out, cur = {}, None
    if not os.path.exists(path):
        return out
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            bits = line.split()
            if not bits or bits[0].startswith("#"):
                continue
            key, val = bits[0].lower(), bits[1:]
            if key == "newmtl":
                cur = " ".join(val)
                out[cur] = {"color": "#cccccc", "specular": 0.25,
                            "shininess": 32.0, "emissive": 0.0}
            elif cur is None:
                continue
            elif key == "kd" and len(val) >= 3:
                out[cur]["color"] = tuple(
                    int(round(min(max(float(x), 0.0), 1.0) * 255))
                    for x in val[:3])
            elif key == "ks" and len(val) >= 3:
                out[cur]["specular"] = float(np.mean(
                    [float(x) for x in val[:3]]))
            elif key == "ns" and val:
                out[cur]["shininess"] = max(float(val[0]), 1.0)
            elif key == "ke" and len(val) >= 3:
                out[cur]["emissive"] = float(np.mean(
                    [float(x) for x in val[:3]]))
            elif key == "d" and val:
                pass                     # opacity: the rasteriser is opaque
    return {k: three.Material(**v) for k, v in out.items()}


def _fix(i, n):
    """OBJ indices are 1-based, and negative means relative to the end."""
    i = int(i)
    return i - 1 if i > 0 else n + i


def load_obj(path, smooth=None) -> list:
    """Wavefront OBJ, with its MTL if one is referenced beside it."""
    V, N, T = [], [], []
    groups, cur = {}, "default"
    mats = {}
    base = os.path.dirname(os.path.abspath(str(path)))
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            bits = line.split()
            if not bits:
                continue
            tag = bits[0]
            if tag == "v":
                V.append((float(bits[1]), float(bits[2]), float(bits[3])))
            elif tag == "vn":
                N.append((float(bits[1]), float(bits[2]), float(bits[3])))
            elif tag == "vt":
                T.append((float(bits[1]),
                          float(bits[2]) if len(bits) > 2 else 0.0))
            elif tag == "f":
                face = []
                for tok in bits[1:]:
                    sl = tok.split("/")
                    vi = _fix(sl[0], len(V))
                    ti = _fix(sl[1], len(T)) if len(sl) > 1 and sl[1] else -1
                    ni = _fix(sl[2], len(N)) if len(sl) > 2 and sl[2] else -1
                    face.append((vi, ti, ni))
                # Fan-triangulate: correct for convex polygons, which is what
                # exporters emit, and never worse than dropping the face.
                for i in range(1, len(face) - 1):
                    groups.setdefault(cur, []).append(
                        (face[0], face[i], face[i + 1]))
            elif tag == "usemtl":
                cur = " ".join(bits[1:]) or "default"
            elif tag == "mtllib":
                mats.update(_mtl(os.path.join(base, " ".join(bits[1:]))))

    if not V:
        return []
    V = np.asarray(V, np.float64)
    N = np.asarray(N, np.float64) if N else None
    T = np.asarray(T, np.float64) if T else None

    parts = []
    for gname, tris in groups.items():
        if not tris:
            continue
        idx = np.asarray(tris, np.int64).reshape(-1, 3)       # (3*ntri, 3)
        vi, ti, ni = idx[:, 0], idx[:, 1], idx[:, 2]
        keep = (vi >= 0) & (vi < len(V))
        if not keep.all():
            whole = keep.reshape(-1, 3).all(axis=1)
            vi = vi.reshape(-1, 3)[whole].reshape(-1)
            ti = ti.reshape(-1, 3)[whole].reshape(-1)
            ni = ni.reshape(-1, 3)[whole].reshape(-1)
        if not len(vi):
            continue
        verts = V[vi]
        faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
        m = three.Mesh(verts.astype(np.float32), faces)
        if N is not None and (ni >= 0).all() and smooth is not True:
            m.normals = three.normalize(N[np.clip(ni, 0, len(N) - 1)]
                                        ).astype(np.float32)
        if T is not None and (ti >= 0).all():
            m.uvs = T[np.clip(ti, 0, len(T) - 1)].astype(np.float32)
        parts.append(Part(m, mats.get(gname, three.Material())))
    return parts


def save_obj(asset_or_parts, path, name="skarla") -> str:
    """Write geometry back out, so a composed scene can leave this toolkit."""
    parts = getattr(asset_or_parts, "parts", asset_or_parts)
    off = 1
    with open(path, "w") as fh:
        fh.write(f"# {name}, written by skarla\n")
        for i, p in enumerate(parts):
            v = p.world_verts()
            fh.write(f"g part{i}\n")
            for x, y, z in v:
                fh.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for a, b, c in p.mesh.faces:
                fh.write(f"f {a + off} {b + off} {c + off}\n")
            off += len(v)
    return str(path)


# -- glTF 2.0 / GLB -----------------------------------------------------------
def _glb_chunks(raw):
    """Split a GLB container into its JSON and binary chunks."""
    magic, version, _ = struct.unpack_from("<III", raw, 0)
    if magic != 0x46546C67:
        raise ValueError("not a GLB file (bad magic)")
    if version != 2:
        raise ValueError(f"GLB version {version} is not supported (need 2)")
    off, js, bin_ = 12, None, None
    while off + 8 <= len(raw):
        ln, kind = struct.unpack_from("<II", raw, off)
        data = raw[off + 8:off + 8 + ln]
        if kind == 0x4E4F534A:
            js = json.loads(data.decode("utf-8"))
        elif kind == 0x004E4942:
            bin_ = data
        off += 8 + ln + (-ln % 4)
    if js is None:
        raise ValueError("GLB has no JSON chunk")
    return js, bin_


def _buffers(doc, base, glb_bin):
    out = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            out.append(glb_bin or b"")
        elif uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            from urllib.parse import unquote
            with open(os.path.join(base, unquote(uri)), "rb") as fh:
                out.append(fh.read())
    return out


def _accessor(doc, bufs, i):
    """Read one accessor, honouring byteStride and sparse-free layouts."""
    acc = doc["accessors"][i]
    w = _WIDTH[acc["type"]]
    dt = np.dtype(_CTYPE[acc["componentType"]])
    n = int(acc["count"])
    if "bufferView" not in acc:
        return np.zeros((n, w), dt)
    bv = doc["bufferViews"][acc["bufferView"]]
    raw = bufs[bv.get("buffer", 0)]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride") or (w * dt.itemsize)
    if stride == w * dt.itemsize:
        a = np.frombuffer(raw, dt, count=n * w, offset=start)
        return a.reshape(n, w)
    rows = np.frombuffer(raw, np.uint8, count=stride * n, offset=start)
    rows = rows.reshape(n, stride)[:, :w * dt.itemsize]
    return np.ascontiguousarray(rows).view(dt).reshape(n, w)


def _gltf_material(doc, i):
    if i is None or i >= len(doc.get("materials", [])):
        return three.Material()
    m = doc["materials"][i]
    pbr = m.get("pbrMetallicRoughness", {})
    c = pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0])
    rough = float(pbr.get("roughnessFactor", 0.8))
    em = m.get("emissiveFactor", [0.0, 0.0, 0.0])
    return three.Material(
        color=tuple(int(round(min(max(float(x), 0.0), 1.0) * 255))
                    for x in c[:3]),
        specular=float(np.clip(1.0 - rough, 0.02, 0.95)),
        shininess=float(np.clip(2.0 + 120.0 * (1.0 - rough), 2.0, 160.0)),
        emissive=float(np.mean(em)),
        double_sided=bool(m.get("doubleSided", False)))


def _node_matrix(node):
    if "matrix" in node:                       # glTF matrices are column-major
        return np.asarray(node["matrix"], np.float64).reshape(4, 4).T
    m = three.identity()
    if "translation" in node:
        m = m @ three.translation(*node["translation"])
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        r = np.eye(4)
        r[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        m = m @ r
    if "scale" in node:
        m = m @ three.scaling(*node["scale"])
    return m


def load_gltf(path, smooth=None) -> list:
    """glTF 2.0, embedded or with a .bin beside it, and GLB."""
    path = str(path)
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "rb") as fh:
        raw = fh.read()
    if path.lower().endswith(".glb") or raw[:4] == b"glTF":
        doc, glb_bin = _glb_chunks(raw)
    else:
        doc, glb_bin = json.loads(raw.decode("utf-8")), None
    bufs = _buffers(doc, base, glb_bin)
    parts = []

    def emit(mesh_i, world):
        for prim in doc["meshes"][mesh_i].get("primitives", []):
            if prim.get("mode", 4) != 4:            # triangles only
                continue
            at = prim.get("attributes", {})
            if "POSITION" not in at:
                continue
            pos = _accessor(doc, bufs, at["POSITION"]).astype(np.float64)
            if "indices" in prim:
                idx = _accessor(doc, bufs, prim["indices"]).reshape(-1)
            else:
                idx = np.arange(len(pos))
            idx = idx[:len(idx) - len(idx) % 3].astype(np.int64)
            if not len(idx):
                continue
            verts = three.apply(world, pos[idx])
            faces = np.arange(len(verts), dtype=np.int32).reshape(-1, 3)
            m = three.Mesh(verts.astype(np.float32), faces)
            if "NORMAL" in at and smooth is not True:
                nrm = _accessor(doc, bufs, at["NORMAL"]).astype(np.float64)
                m.normals = three.normalize(
                    three.apply_dir(world, nrm[idx])).astype(np.float32)
            if "TEXCOORD_0" in at:
                uv = _accessor(doc, bufs, at["TEXCOORD_0"]).astype(np.float32)
                m.uvs = uv[idx]
            parts.append(Part(m, _gltf_material(doc, prim.get("material"))))

    nodes = doc.get("nodes", [])
    seen = set()

    def walk(i, parent):
        if i in seen or i >= len(nodes):        # cycles in a hostile file
            return
        seen.add(i)
        node = nodes[i]
        world = parent @ _node_matrix(node)
        if "mesh" in node:
            emit(node["mesh"], world)
        for c in node.get("children", []):
            walk(c, world)
        seen.discard(i)

    scenes = doc.get("scenes", [])
    roots = (scenes[doc.get("scene", 0)].get("nodes", [])
             if scenes else list(range(len(nodes))))
    for r in roots:
        walk(r, three.identity())
    if not parts:                               # no scene graph: take meshes
        for i in range(len(doc.get("meshes", []))):
            emit(i, three.identity())
    return parts
