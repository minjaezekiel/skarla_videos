# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the asset library, the polygoniser and the mesh importer.

The library's claim is that an agent can *compose* a scene instead of
authoring every polygon, and three properties have to hold or the claim is
empty:

  * **enumerable** -- the catalogue is complete and machine-readable, every
    asset builds from its defaults alone, and nothing is in the manifest that
    cannot be made;
  * **honest** -- a parameter called `height` produces that height, assets
    stand on y=0, and the same seed gives byte-identical geometry, because a
    solver that cannot reproduce a render cannot search it;
  * **fittable** -- `space()` feeds `solve.fit` directly, so asset parameters
    are recoverable from a reference rather than guessed.

The polygoniser is checked against closed-form volumes, which is the only
test that catches inside-out winding: a mesh with reversed faces looks
plausible and has a negative volume.

The importer is checked by building OBJ, glTF and GLB files byte by byte in
the test and reading them back, so nothing depends on a file outside the
repository.

Run: python3 tests/test_assets.py
"""
import base64, json, math, os, shutil, struct, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import assets, meshio, sdf, three
from skarla.assets import moves

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

TMP = tempfile.mkdtemp(prefix="skarla-assets-")


def volume(parts):
    """Signed volume of a closed mesh. Negative means inside-out."""
    tot = 0.0
    for p in parts:
        v = p.world_verts().astype(np.float64)
        f = p.mesh.faces
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        tot += float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    return tot


def outward(m):
    """Fraction of non-degenerate faces whose normal points away from centre."""
    v = m.verts.astype(np.float64)
    f = m.faces
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    live = np.linalg.norm(n, axis=1) > 1e-14
    cen = v.mean(axis=0)
    return float((np.einsum("ij,ij->i", n[live],
                            ((a + b + c) / 3.0)[live] - cen) > 0).mean())


print("the catalogue is a complete, usable manifest")
cat = assets.catalog()
check("every registered asset appears", set(cat) == set(assets.names()))
check("the catalogue is not empty", len(cat) >= 10, f"{len(cat)}")
check("every entry documents itself", all(c["doc"] for c in cat.values()))
check("every entry lists its parameters",
      all(isinstance(c["params"], dict) and c["params"] for c in cat.values()))
check("every parameter states a default",
      all("default" in p for c in cat.values() for p in c["params"].values()))
check("the manifest is JSON-serialisable", isinstance(json.dumps(cat), str))
check("tags are listed", "flora" in assets.tags() and "prop" in assets.tags())
check("filtering by tag narrows the list",
      0 < len(assets.names("flora")) < len(assets.names()))
check("describe() renders readable text",
      "tree:" in assets.describe("tree")
      and "height" in assets.describe("tree"))
try:
    assets.make("unicorn")
    check("an unknown asset is refused", False, "no error")
except KeyError as e:
    check("an unknown asset is refused", "unicorn" in str(e))
try:
    assets.space("unicorn")
    check("space() refuses an unknown asset", False, "no error")
except KeyError:
    check("space() refuses an unknown asset", True)

print("\nevery asset builds from its defaults alone")
built = {}
for n in assets.names():
    try:
        built[n] = assets.make(n)
        check(f"{n} builds", built[n].n_tris > 0, "no triangles")
    except Exception as e:                                  # noqa: BLE001
        check(f"{n} builds", False, repr(e))

print("\nassets are honest about where they are")
for n, a in built.items():
    lo, _ = a.bounds
    if n in ("road",):                 # sits a hair above, on purpose
        check(f"{n} sits just above the ground", 0 < float(lo[1]) < 0.05)
    else:
        check(f"{n} stands on y=0", abs(float(lo[1])) < 1e-4, f"{lo[1]}")
check("bounds enclose every vertex",
      all(((p.world_verts() >= a.bounds[0] - 1e-5).all()
           and (p.world_verts() <= a.bounds[1] + 1e-5).all())
          for a in built.values() for p in a.parts))
check("size agrees with bounds",
      all(np.allclose(a.size, a.bounds[1] - a.bounds[0])
          for a in built.values()))
check("declared anchors are all provided",
      all(set(assets.REGISTRY[n].anchors) <= set(a.anchors)
          for n, a in built.items()))
check("repr names the asset and its size", "tree" in repr(built["tree"]))

print("\na parameter called height produces that height")
for h in (0.8, 3.0, 11.0):
    for sp in ("pine", "oak", "palm", "dead"):
        got = assets.make("tree", height=h, species=sp).size[1]
        check(f"tree {sp} at {h}m is {h}m tall", abs(got - h) < 1e-4, f"{got}")
for h in (1.2, 1.75, 2.1):
    got = assets.make("figure", height=h, pose="stand").size[1]
    check(f"a standing figure at {h}m is {h}m tall", abs(got - h) < 1e-4,
          f"{got}")
check("height means STANDING height, so a seated figure is shorter",
      assets.make("figure", height=1.75, pose="sit").size[1] < 1.5)
check("and a crouched run is lower than standing",
      assets.make("figure", height=1.75, pose="run").size[1] < 1.75)
check("thickness does not change height",
      abs(assets.make("figure", height=1.75, build=1.8).size[1] - 1.75) < 1e-4)

print("\nthe figure faces one way, all of it")
for pose in ("stand", "walk", "run", "sit"):
    a = assets.make("figure", pose=pose)
    foot = np.concatenate([p.world_verts() for p in a.parts[-5:]])
    toe, heel = float(foot[:, 2].max()), float(foot[:, 2].min())
    check(f"{pose}: the toes lead the heel", toe > heel, f"{heel}..{toe}")
check("the eye looks the way the toes point",
      assets.make("figure").anchors["eye"][2] > 0)
check("the head turns without moving the body",
      abs(assets.make("figure", head_turn=60).anchors["chest"][0]
          - assets.make("figure").anchors["chest"][0]) < 1e-6)
check("detail='block' is much cheaper than 'standard'",
      assets.make("figure", detail="block").n_tris
      < assets.make("figure", detail="standard").n_tris / 3)
check("every detail level is the same height",
      len({round(assets.make("figure", detail=d).size[1], 6)
           for d in ("block", "standard", "fine")}) == 1)

print("\nthe same seed is the same asset")
for n in assets.names():
    a, b = assets.make(n, seed=7), assets.make(n, seed=7)
    same = (len(a.parts) == len(b.parts)
            and all(np.array_equal(p.mesh.verts, q.mesh.verts)
                    and np.array_equal(p.matrix, q.matrix)
                    for p, q in zip(a.parts, b.parts)))
    check(f"{n} is deterministic", same)
check("a different seed is a different asset",
      not np.array_equal(assets.make("rock", seed=1).parts[0].mesh.verts,
                         assets.make("rock", seed=2).parts[0].mesh.verts))

print("\nbad parameters are forgiven, not fatal")
check("a value over the range is clamped",
      assets.make("tree", height=1e9).size[1]
      <= assets.REGISTRY["tree"].params["height"].hi + 1e-6)
check("a value under the range is clamped",
      assets.make("tree", height=-5).size[1] > 0)
check("a nonsense choice falls back to the default",
      assets.make("tree", species="banana").n_tris > 0)
check("an unparseable number falls back",
      assets.make("tree", height="tall").n_tris > 0)
check("NaN falls back", assets.make("tree", height=float("nan")).n_tris > 0)
check("an unknown parameter is ignored",
      assets.make("tree", colour="purple", nonsense=1).n_tris > 0)
check("P.clamp keeps an unset optional unset",
      assets.REGISTRY["figure"].params["lean"].clamp(None) is None)

print("\nplacement, anchors and standing on things")
st = three.Stage()
t = assets.make("tree", height=6.0)
objs = t.place(st, at=(3.0, 0.0, -4.0), facing=90.0)
check("place() adds every part to the stage", len(objs) == len(t.parts))
check("and the stage holds them", len(st.objects) == len(t.parts))
v = np.concatenate([three.apply(o.matrix, o.mesh.verts) for o in objs])
check("placed geometry moves to where it was put",
      abs(float(v[:, 0].mean()) - 3.0) < 1.5
      and abs(float(v[:, 2].mean()) + 4.0) < 1.5)
check("anchor() follows the placement",
      abs(t.anchor("top", at=(3.0, 0.0, -4.0))[1] - 6.0) < 1e-4)
try:
    t.anchor("top_hat")
    check("anchor() refuses an unknown name", False, "no error")
except KeyError as e:
    check("anchor() refuses an unknown name", "top_hat" in str(e))
g = assets.make("ground", size=40.0, relief=2.0, feature=14.0, seed=3)
ys = [g.surface_y(x, -5.0) for x in (-12, -4, 0, 6, 13)]
check("a rolling ground reports a height at each point",
      all(y is not None for y in ys))
check("and those heights actually vary", max(ys) - min(ys) > 0.2,
      f"{max(ys) - min(ys)}")
check("off the edge of the ground there is no surface",
      g.surface_y(500.0, 500.0) is None)
check("on() returns a point you can place with",
      len(g.on(2.0, -3.0)) == 3)
check("flat ground is flat", abs(assets.make("ground").surface_y(4, 4)) < 1e-6)
r = assets.make("rock", size=2.0, seed=9)
check("surface_y agrees with the asset's own top anchor",
      abs(r.surface_y(0, 0) - r.anchors["top"][1]) < 1e-6)

print("\nthe building blocks are solid, not inside-out")
from skarla.assets import capsule, tapered
for r0, r1, h in ((0.5, 0.2, 1.0), (0.4, 0.4, 1.0), (0.1, 0.5, 2.0)):
    m = tapered(r0, r1, h, 64)
    exact = math.pi * h / 3 * (r0 * r0 + r0 * r1 + r1 * r1)
    got = volume([assets.Part(m, three.Material())])
    check(f"tapered({r0},{r1},{h}) has the volume of a frustum",
          abs(got - exact) / exact < 0.01, f"{got:.4f} vs {exact:.4f}")
    check(f"tapered({r0},{r1},{h}) faces outward", outward(m) > 0.999,
          f"{outward(m):.0%}")
for r, h in ((0.2, 1.0), (0.1, 2.0), (0.5, 1.0)):
    m = capsule(r, h, 32, 16)
    span = float(m.verts[:, 1].max() - m.verts[:, 1].min())
    check(f"capsule({r},{h}) spans exactly {h}", abs(span - h) < 1e-5,
          f"{span}")
    check(f"capsule({r},{h}) faces outward", outward(m) > 0.999)
over = capsule(0.9, 1.0, 24, 12)
check("a capsule thicker than it is long degenerates, not inverts",
      outward(over) > 0.999
      and abs(float(over.verts[:, 1].max() - over.verts[:, 1].min()) - 1.0)
      < 1e-5)

print("\npolygonising a field gives a closed, correctly-wound mesh")
for name, field, bnds, res, exact in (
        ("sphere r=1", sdf.sphere(1.0), ((-1.3,) * 3, (1.3,) * 3), 64,
         4 / 3 * math.pi),
        ("box 2x2x2", sdf.box((2.0, 2.0, 2.0)), ((-1.6,) * 3, (1.6,) * 3), 64,
         8.0),
        ("torus", sdf.torus(1.0, 0.3), ((-1.5, -.6, -1.5), (1.5, .6, 1.5)), 80,
         2 * math.pi ** 2 * 1.0 * 0.3 ** 2)):
    m = sdf.mesh(field, bnds, res)
    got = volume([assets.Part(m, three.Material())])
    check(f"{name}: volume matches the closed form",
          abs(got - exact) / exact < 0.02, f"{got:.4f} vs {exact:.4f}")
    check(f"{name}: volume is positive, so winding is not inverted", got > 0)
fine = volume([assets.Part(sdf.mesh(sdf.sphere(1.0), ((-1.3,) * 3, (1.3,) * 3),
                                    128), three.Material())])
coarse = volume([assets.Part(sdf.mesh(sdf.sphere(1.0), ((-1.3,) * 3,
                                                        (1.3,) * 3), 32),
                             three.Material())])
ex = 4 / 3 * math.pi
check("and converges as resolution rises",
      abs(fine - ex) < abs(coarse - ex), f"{coarse:.4f} -> {fine:.4f}")
check("a field with no surface in range gives an empty mesh",
      sdf.mesh(sdf.sphere(0.1), ((5.0,) * 3, (6.0,) * 3), 16).n_tris == 0)
check("smooth_union polygonises to one connected blob",
      sdf.mesh(sdf.smooth_union(sdf.translate(sdf.sphere(0.6), (-0.4, 0, 0)),
                                sdf.translate(sdf.sphere(0.6), (0.4, 0, 0)),
                                k=0.3), ((-1.3, -.9, -.9), (1.3, .9, .9)),
               56).n_tris > 0)
try:
    sdf.mesh(sdf.sphere(1.0), ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)), 16)
    check("inverted bounds are refused", False, "no error")
except ValueError:
    check("inverted bounds are refused", True)

print("\ncamera moves")
check("every move is enumerable", len(moves.names()) >= 5)
check("the move catalogue is JSON-serialisable",
      isinstance(json.dumps(moves.catalog()), str))
for n in moves.names():
    fn = moves.move(n)
    cams = [fn(t) for t in (0.0, 0.5, 1.0)]
    check(f"{n} returns a Camera at every t",
          all(isinstance(c, three.Camera) for c in cams))
    check(f"{n} is deterministic",
          np.allclose(moves.move(n)(0.37).position,
                      fn(0.37).position))
    check(f"{n} never puts the camera on its own target",
          all(np.linalg.norm(np.asarray(c.position) - np.asarray(c.target))
              > 1e-3 for c in cams))
orb = moves.move("orbit", radius=5.0, sweep=90.0, target=(0, 0, 0))
check("orbit holds its radius",
      abs(np.linalg.norm(orb(0.0).position) - np.linalg.norm(orb(1.0).position))
      < 1e-6)
check("orbit actually travels", np.linalg.norm(
    np.asarray(orb(0.0).position) - np.asarray(orb(1.0).position)) > 1.0)
check("a static move does not move",
      np.allclose(moves.move("static")(0.0).position,
                  moves.move("static")(1.0).position))
cr = moves.move("crane", low=1.0, high=6.0)
check("crane rises", cr(1.0).position[1] > cr(0.0).position[1])
pi = moves.move("push_in", fov_from=50.0, fov_to=30.0)
check("push_in narrows the lens", pi(1.0).fov < pi(0.0).fov)
dl = moves.move("dolly", start=(0, 1, 10), distance=100.0, target=(0, 1, 0))
check("a dolly cannot drive through its own subject",
      float(np.asarray(dl(1.0).position)[2]) > 0.2,
      f"{dl(1.0).position}")
check("handheld is deterministic per seed",
      np.allclose(moves.move("handheld", seed=4)(0.3).position,
                  moves.move("handheld", seed=4)(0.3).position))
check("a different seed wobbles differently",
      not np.allclose(moves.move("handheld", seed=4)(0.3).position,
                      moves.move("handheld", seed=5)(0.3).position))
try:
    moves.move("barrel_roll")
    check("an unknown move is refused", False, "no error")
except KeyError:
    check("an unknown move is refused", True)

print("\nasset parameters feed the solver directly")
sp = assets.space("tree")
check("space() gives (lo, hi) pairs",
      all(isinstance(v, tuple) and len(v) == 2 and v[0] < v[1]
          for v in sp.values()), f"{sp}")
check("only numeric parameters are searchable",
      "species" not in sp and "height" in sp)
check("a parameter left unset by default is still searchable",
      "lean" in assets.space("figure"))
check("every searchable name is a real parameter",
      all(k in assets.REGISTRY["tree"].params for k in sp))
check("the defaults sit inside the search space",
      all(sp[k][0] <= assets.REGISTRY["tree"].params[k].default <= sp[k][1]
          for k in sp))

print("\nimporting geometry other people made")
obj = os.path.join(TMP, "cube.obj")
with open(os.path.join(TMP, "cube.mtl"), "w") as fh:
    fh.write("newmtl red\nKd 0.9 0.1 0.1\nNs 64\nKs 0.5 0.5 0.5\n"
             "newmtl blue\nKd 0.1 0.2 0.8\n")
with open(obj, "w") as fh:
    fh.write("mtllib cube.mtl\n"
             "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\n"
             "v -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n"
             "usemtl red\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\n"
             "usemtl blue\nf 3 4 8 7\nf 1 5 8 4\nf 2 3 7 6\n")
m = meshio.load(obj, ground=False, centre=False)
check("an OBJ loads", m.n_tris == 12, f"{m.n_tris}")
check("quads are triangulated to the right solid",
      abs(volume(m.parts) - 8.0) < 1e-6, f"{volume(m.parts)}")
check("usemtl splits the mesh into parts", len(m.parts) == 2)
check("MTL colours are read",
      str(m.parts[0].material.color) == "(230, 26, 26)",
      str(m.parts[0].material.color))
check("MTL shininess is read", m.parts[0].material.shininess == 64.0)
neg = os.path.join(TMP, "neg.obj")
with open(neg, "w") as fh:
    fh.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n")
check("relative (negative) indices resolve",
      meshio.load(neg, ground=False).n_tris == 1)
check("an imported model is an Asset and places like one",
      len(meshio.load(obj).place(three.Stage(), at=(1, 0, 1))) == 2)
check("summary() describes what arrived",
      meshio.probe(obj)["triangles"] == 12)

tall = os.path.join(TMP, "tall.obj")
with open(tall, "w") as fh:
    fh.write("v 10 0 10\nv 110 0 10\nv 10 175 10\nv 110 175 10\nf 1 2 4 3\n")
t2 = meshio.load(tall, height=1.78)
check("height= rescales a model in arbitrary units",
      abs(float(t2.size[1]) - 1.78) < 1e-5, f"{t2.size[1]}")
check("and grounds it", abs(float(t2.bounds[0][1])) < 1e-6)
check("and centres it on X/Z",
      abs(float(t2.bounds[0][0] + t2.bounds[1][0])) < 1e-5)
zup = meshio.load(tall, up="Z", ground=False, centre=False)
check("up='Z' rotates a Blender-convention file upright",
      float(zup.size[2]) > 100.0 and float(zup.size[1]) < 1.0)
check("scale= works when you know the factor",
      abs(float(meshio.load(tall, scale=0.01).size[1]) - 1.75) < 1e-5)

V = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
              [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], np.float32)
F = np.array([0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
              3, 7, 6, 3, 6, 2, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5], np.uint16)
vb, ib = V.tobytes(), F.tobytes()
pad = (-len(vb)) % 4
blob = vb + b"\0" * pad + ib
doc = {"asset": {"version": "2.0"}, "scene": 0,
       "scenes": [{"nodes": [0]}],
       "nodes": [{"mesh": 0, "translation": [0, 2, 0], "scale": [2, 2, 2]}],
       "meshes": [{"primitives": [{"attributes": {"POSITION": 0},
                                   "indices": 1, "material": 0}]}],
       "materials": [{"pbrMetallicRoughness": {
           "baseColorFactor": [0.2, 0.7, 0.3, 1], "roughnessFactor": 0.25},
           "doubleSided": True}],
       "accessors": [
           {"bufferView": 0, "componentType": 5126, "count": 8,
            "type": "VEC3"},
           {"bufferView": 1, "componentType": 5123, "count": 36,
            "type": "SCALAR"}],
       "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(vb)},
                       {"buffer": 0, "byteOffset": len(vb) + pad,
                        "byteLength": len(ib)}],
       "buffers": [{"byteLength": len(blob)}]}
d2 = json.loads(json.dumps(doc))
d2["buffers"] = [{"byteLength": len(blob),
                  "uri": "data:application/octet-stream;base64,"
                         + base64.b64encode(blob).decode()}]
gp = os.path.join(TMP, "cube.gltf")
with open(gp, "w") as fh:
    json.dump(d2, fh)
gm = meshio.load(gp, ground=False, centre=False)
check("a glTF with an embedded buffer loads", gm.n_tris == 12)
check("its node transform is applied",
      abs(volume(gm.parts) - 64.0) < 1e-4, f"{volume(gm.parts)}")
check("translation too",
      abs(float(gm.bounds[0][1])) < 1e-5
      and abs(float(gm.bounds[1][1]) - 4.0) < 1e-5)
check("PBR base colour becomes a material colour",
      str(gm.parts[0].material.color) == "(51, 178, 76)",
      str(gm.parts[0].material.color))
check("doubleSided carries over", gm.parts[0].material.double_sided)

js = json.dumps(doc).encode()
js += b" " * ((-len(js)) % 4)
bl = blob + b"\0" * ((-len(blob)) % 4)
glb = (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bl))
       + struct.pack("<II", len(js), 0x4E4F534A) + js
       + struct.pack("<II", len(bl), 0x004E4942) + bl)
gb = os.path.join(TMP, "cube.glb")
with open(gb, "wb") as fh:
    fh.write(glb)
bm = meshio.load(gb, ground=False, centre=False)
check("a GLB loads", bm.n_tris == 12)
check("and matches the glTF it was built from",
      abs(volume(bm.parts) - volume(gm.parts)) < 1e-4)
bad = os.path.join(TMP, "bad.glb")
with open(bad, "wb") as fh:
    fh.write(b"NOPE" + b"\0" * 32)
try:
    meshio.load(bad)
    check("a corrupt GLB is refused", False, "no error")
except ValueError as e:
    check("a corrupt GLB is refused", "GLB" in str(e) or "magic" in str(e))
try:
    meshio.load(os.path.join(TMP, "nope.fbx"))
    check("an unsupported format is refused", False, "no error")
except ValueError as e:
    check("an unsupported format is refused", "fbx" in str(e))
empty = os.path.join(TMP, "empty.obj")
with open(empty, "w") as fh:
    fh.write("# nothing here\n")
try:
    meshio.load(empty)
    check("a file with no geometry is refused", False, "no error")
except ValueError as e:
    check("a file with no geometry is refused", "no geometry" in str(e))

rt = os.path.join(TMP, "rt.obj")
meshio.save_obj(m, rt)
back = meshio.load(rt, ground=False, centre=False)
check("save_obj round-trips the triangle count", back.n_tris == m.n_tris)
check("and the solid itself",
      abs(volume(back.parts) - volume(m.parts)) < 1e-5)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
