# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the diffusion bridge.

The claims worth testing here are not "it imports a file". They are:

  * each measurement separates the case it exists to separate, and is
    calibrated against both a positive and a negative control -- a measure
    that fires on everything is not a measure;
  * judgement is a function of the *role*, so the same pixels are a fine
    backdrop and a useless material sample;
  * nothing in the module infers where an image came from;
  * provenance survives being written to disk, and a stamped PNG is still a
    valid PNG by the project's own bitstream reader.

Run: python3 tests/test_bridge.py
"""
import io, json, os, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import bridge as B

PASS = FAIL = 0
TMP = tempfile.mkdtemp(prefix="skarla-bridge-")


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def _raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def tmp(name):
    return os.path.join(TMP, name)


# ---------------------------------------------------------------------------
# fixtures: every control is synthesised, so the numbers below are reproducible
# ---------------------------------------------------------------------------
def grain(h=256, w=256, seed=0, amp=0.16, base=(0.52, 0.47, 0.42)):
    """A flat-lit, high-frequency surface: what a material sample should be."""
    rng = np.random.default_rng(seed)
    n = rng.normal(0, amp, (h, w)).astype(np.float32)
    # a little structure, so it is not pure noise
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    n += 0.06 * np.sin(xx * 0.7) * np.cos(yy * 0.5)
    return np.clip(np.dstack([n + base[0], n + base[1], n + base[2]]), 0, 1)


def scene(h=256, w=256, seed=5):
    """Band-limited structure, the way a photograph is: energy spread across
    octaves and nothing right at Nyquist. honest_size needs this rather than
    white noise -- see the blind spot it is tested for below."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.zeros((h, w), np.float32)
    for f, amp in ((3, 0.30), (7, 0.18), (17, 0.10), (41, 0.06), (97, 0.035)):
        ph = rng.random(2) * 6.283
        a += amp * np.sin(xx * f * 6.283 / w + ph[0]) \
                 * np.cos(yy * f * 6.283 / h + ph[1])
    a = (a - a.min()) / (a.max() - a.min())
    return np.clip(np.dstack([a * .9 + .05, a * .85 + .07, a * .8 + .09]), 0, 1)


def lit(h=256, w=256, seed=0):
    """The same surface with a window behind it: albedo times a gradient."""
    g = grain(h, w, seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = (0.45 + 0.9 * (xx / w) * (1.0 - 0.4 * yy / h))[..., None]
    return np.clip(g * ramp, 0, 1)


def pil(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def jpeg(a, quality=22):
    buf = io.BytesIO()
    pil(a).save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0


def upscaled(a, k):
    """The same picture carried in k times as many pixels as it has detail."""
    h, w = a.shape[:2]
    im = pil(a)
    return np.asarray(im.resize((w // k, h // k), Image.LANCZOS)
                      .resize((w, h), Image.BICUBIC), np.float32) / 255.0


FLAT = grain()
LIT = lit()
SCENE = scene()

print("roles")
check("every role has a description", set(B.ROLES) == {
    "layer", "background", "texture", "material", "reference"})
check("an unknown role is refused by name",
      _raises(lambda: B.import_still(pil(FLAT), role="wallpaper"), KeyError))

print("\nhonest size")
hs = B.honest_size(pil(SCENE))
check("a native render reports its own size",
      hs["scale"] == 1 and hs["honest_width"] == 256,
      f"scale {hs['scale']} curve {hs['detail_curve']}")
check("and wastes none of its pixels", hs["wasted_pixels"] == 0.0)
for k in (2, 4, 8):
    r = B.honest_size(pil(upscaled(SCENE, k)))
    check(f"content upscaled from 1/{k} is caught (reported 1/{r['scale']})",
          2 <= r["scale"] <= k,
          f"scale {r['scale']}, curve {r['detail_curve']}")
r8 = B.honest_size(pil(upscaled(SCENE, 8)))
check("and most of its pixels are named as wasted",
      r8["wasted_pixels"] > 0.7, f"{r8['wasted_pixels']}")
curve4 = list(B.honest_size(pil(upscaled(SCENE, 4)))["detail_curve"].values())
check("the detail curve rises with the factor",
      all(a <= b + 1e-9 for a, b in zip(curve4, curve4[1:])), str(curve4))
check("it never claims more detail is missing than is",
      B.honest_size(pil(upscaled(SCENE, 4)))["scale"] <= 4)
check("a tiny image does not divide by zero",
      B.honest_size(pil(grain(12, 12)))["scale"] >= 1)

# The blind spot, asserted rather than left to be discovered. White noise has
# energy right at Nyquist, and a bicubic upsample puts some back, so an
# upscaled noise field still looks full of detail. This is the honest limit of
# a round-trip test and is documented as one.
check("white noise upscaled 8x is NOT caught, and that is the known limit",
      B.honest_size(pil(upscaled(FLAT, 8)))["scale"] == 1,
      "if this starts passing the measure got better, update the docs")

print("\nblockiness: has this been through a codec")
bl_png = B.blockiness(pil(FLAT))
bl_jpg = B.blockiness(pil(jpeg(FLAT)))
check(f"a clean render shows no 8-pixel grid ({bl_png:.3f})",
      bl_png < B.BLOCK_LIMIT)
check(f"a JPEG does ({bl_jpg:.3f})", bl_jpg > B.BLOCK_LIMIT)
check("the grid survives being re-saved as PNG",
      B.blockiness(pil(jpeg(FLAT))) > B.BLOCK_LIMIT,
      "a decoded JPEG written to PNG is still a decoded JPEG")
check("a smooth gradient is not mistaken for a codec",
      B.blockiness(pil(np.repeat(
          np.linspace(0.1, 0.9, 256, dtype=np.float32)[None, :, None],
          3, 2).repeat(256, 0))) < B.BLOCK_LIMIT)

print("\nbaked light: albedo or a photograph of a lit surface")
f_light = B.baked_light(pil(FLAT))
l_light = B.baked_light(pil(LIT))
check(f"a flat-lit swatch reads low ({f_light:.3f})", f_light < B.LIGHT_LIMIT)
check(f"the same swatch under a window reads high ({l_light:.3f})",
      l_light > B.LIGHT_LIMIT)
check("the lit one measures several times the flat one",
      l_light > f_light * 3, f"{l_light:.3f} vs {f_light:.3f}")

print("\nseam energy: would this tile")
ramp = np.repeat(np.linspace(0.05, 0.95, 128, dtype=np.float32)[None, :, None],
                 3, 2).repeat(128, 0)
noise = np.random.default_rng(1).random((128, 128, 3)).astype(np.float32)
check(f"pure noise is seamless ({B.seam_energy(pil(noise)):.2f})",
      B.seam_energy(pil(noise)) < B.SEAM_LIMIT)
check(f"a left-to-right ramp is not ({B.seam_energy(pil(ramp)):.1f})",
      B.seam_energy(pil(ramp)) > 20)
from skarla import texture as _tex
tl = _tex.tileable(pil(FLAT), size=128, patch=32, seed=1)
check(f"a tile from texture.tileable() is ({B.seam_energy(tl):.2f})",
      B.seam_energy(tl) < B.SEAM_LIMIT)
check("an untreated swatch is not",
      B.seam_energy(pil(LIT)) > B.SEAM_LIMIT,
      f"{B.seam_energy(pil(LIT)):.2f}")

# The regression that made this read all three channels rather than one
# luminance. The field below wraps exactly in luminance and not at all in
# colour: red rises left to right and blue falls by the ratio that holds
# luminance constant, so a luminance-only seam test calls it seamless.
_yy, _xx = np.mgrid[0:256, 0:256].astype(np.float32)
_b = 0.5 + 0.16 * np.sin(_xx * 4 * np.pi / 256) * np.cos(_yy * 4 * np.pi / 256)
chroma = np.dstack([_b, _b, _b]).astype(np.float32)
_d = (0.09 * ((_xx / 256) - 0.5)).astype(np.float32)
chroma[..., 0] += _d
chroma[..., 2] -= _d * (0.2126 / 0.0722)
chroma = np.clip(chroma, 0, 1)
_y = (chroma * B.W_LUM).sum(-1)
lum_only = max(np.abs(_y[:, 0] - _y[:, -1]).mean()
               / np.abs(np.diff(_y, axis=1)).mean(),
               np.abs(_y[0, :] - _y[-1, :]).mean()
               / np.abs(np.diff(_y, axis=0)).mean())
check("a purely chromatic seam is caught...",
      B.seam_energy(pil(chroma)) > B.SEAM_LIMIT,
      f"{B.seam_energy(pil(chroma)):.2f}")
check(f"...which luminance alone calls seamless ({lum_only:.2f} vs "
      f"{B.seam_energy(pil(chroma)):.1f} on all three channels)",
      lum_only < B.SEAM_LIMIT)
check("the two axes are combined with max, not averaged",
      B.seam_energy(pil(np.concatenate(
          [ramp, ramp[::-1]], axis=0))) > 20,
      "one bad axis is enough to fail")

print("\ninspect")
m = B.inspect(pil(LIT))
for k in ("width", "height", "honest_scale", "blockiness", "baked_light",
          "seam_energy", "noise_luma", "clipped", "has_alpha"):
    check(f"inspect reports {k}", k in m)
check("it merges in realism.measure's statistics",
      {"noise_luma", "noise_chroma_ratio", "black_point", "white_point"}
      <= set(m))
check("no alpha is reported as no alpha",
      m["has_alpha"] is False and m["alpha_coverage"] is None)
rgba = np.dstack([FLAT, np.zeros((256, 256), np.float32)])
rgba[64:192, 64:192, 3] = 1.0
ma = B.inspect(rgba)
check("alpha is reported when there is one",
      ma["has_alpha"] and abs(ma["alpha_coverage"] - 0.25) < 0.01,
      str(ma["alpha_coverage"]))
check("and its soft fraction with it", ma["alpha_soft_fraction"] == 0.0)
check("every value is JSON-serialisable", isinstance(json.dumps(m), str))

# Mechanical: faults() reads keys off the dict inspect() produces. If the two
# drift apart a whole check silently stops firing, which is how the binary
# matte warning was dead until this test was written.
import re as _re
src = open(B.__file__).read()
body = src[src.index("def faults("):src.index("def verdict(")]
keys = set(_re.findall(r'm\.get\("([a-z_]+)"|m\["([a-z_]+)"\]', body))
want = {a or b for a, b in keys}
have = set(B.inspect(rgba))
check("every key faults() reads is one inspect() produces",
      want <= have, f"missing: {sorted(want - have)}")

print("\nfaults are judged against the role")
m_lit = B.inspect(pil(LIT))
by_role = {r: {f.key: f.severity for f in B.faults(m_lit, r)} for r in B.ROLES}
check("baked lighting is an error for a material",
      by_role["material"].get("lighting") == "error", str(by_role["material"]))
check("a warning for a texture, which can be de-lit",
      by_role["texture"].get("lighting") == "warning")
check("and not mentioned at all for a background",
      "lighting" not in by_role["background"], str(by_role["background"]))
check("a plate with no alpha cannot be a layer",
      by_role["layer"].get("matte") == "error")
check("the same pixels with an alpha can",
      "matte" not in {f.key for f in B.faults(B.inspect(rgba), "layer")
                      if f.severity == "error"})
check("a binary matte is a warning, not an error",
      {f.key: f.severity for f in B.faults(B.inspect(rgba), "layer")}
      .get("matte") == "warning")
check("a 32-pixel sample is too small to quilt",
      "size" in {f.key for f in B.faults(B.inspect(pil(grain(32, 32))),
                                         "texture")})
check("verdict names the first error, else the first warning, else ready",
      B.verdict(B.faults(m_lit, "material")) == "lighting"
      and B.verdict([]) == "ready")
check("a clean flat swatch is ready as a material",
      B.verdict([f for f in B.faults(B.inspect(pil(FLAT)), "material")
                 if f.severity == "error"]) == "ready",
      str([str(f) for f in B.faults(B.inspect(pil(FLAT)), "material")]))
check("a fault prints its fix with it",
      "fix:" in str(B.faults(m_lit, "material")[0]))

print("\nnothing here infers where an image came from")
p = B.Provenance(source="x.png")
check("an import with no declaration says so", p.declared is False)
check("and one with a generator says that", B.Provenance(
    source="x.png", generator={"model": "m"}).declared is True)
# Everything inspect() returns is a number or a size: there is no field in
# which an opinion about origin could be returned, which is the point.
synth = B.inspect(pil(FLAT))
check("inspect returns measurements only, never a judgement about origin",
      all(isinstance(v, (int, float, bool, dict, type(None)))
          for v in synth.values()),
      str({k: type(v).__name__ for k, v in synth.items()
           if not isinstance(v, (int, float, bool, dict, type(None)))}))
check("and the same image declares nothing on its own",
      B.import_still(pil(FLAT), role="background",
                     prepare_it=False).provenance.declared is False)
check("the module says outright that it does not detect generated images",
      "does not detect AI-generated images" in B.__doc__)

print("\ndelight")
dl, _ = B.delight(pil(LIT))
check(f"it removes the gradient ({B.baked_light(pil(LIT)):.3f} -> "
      f"{B.baked_light(dl):.3f})",
      B.baked_light(dl) < B.LIGHT_LIMIT)
check("it keeps the overall level",
      abs(float(dl.mean()) - float(LIT.mean())) < 0.06,
      f"{dl.mean():.3f} vs {LIT.mean():.3f}")
check("strength 0 changes nothing",
      float(np.abs(B.delight(pil(LIT), 0.0)[0]
                   - np.asarray(pil(LIT), np.float32) / 255).max()) < 2 / 255)
half = B.baked_light(B.delight(pil(LIT), 0.5)[0])
check("half strength removes about half of it",
      B.baked_light(dl) < half < B.baked_light(pil(LIT)),
      f"{B.baked_light(dl):.3f} < {half:.3f} < {B.baked_light(pil(LIT)):.3f}")
check("it keeps the alpha it was given",
      B.delight(rgba)[1] is not None)

print("\nprepare lists everything it did")
_rgb, _a, ops = B.prepare(pil(FLAT), role="layer")
check("nothing is done to a layer unless asked", ops == [], str(ops))
_rgb, _a, ops = B.prepare(pil(LIT), role="material")
check("a material is de-lit by default", [o["op"] for o in ops] == ["delight"])
check("and the operation records what it changed",
      ops[0]["baked_light"][1] < ops[0]["baked_light"][0], str(ops[0]))
_rgb, _a, ops = B.prepare(pil(upscaled(SCENE, 8)), resize=True)
check("resize=True drops it to its honest size",
      ops and ops[0]["op"] == "resize" and max(ops[0]["to"]) < 256, str(ops))
check("and says why", "no detail" in ops[0]["reason"])
_rgb, _a, ops = B.prepare(pil(SCENE), resize=True)
check("and does nothing when the pixels are all real", ops == [])

ref = pil(jpeg(lit(128, 128, seed=3), quality=70))
rgb_m, _a, ops = B.prepare(pil(FLAT), role="background", reference=ref,
                           budget=40, seed=1)
check("matching against a reference is recorded with its score",
      ops[-1]["op"] == "realism.match" and len(ops[-1]["score"]) == 2,
      str(ops[-1])[:120])
# realism.score is exp(-mean distance): HIGHER is better, 1.0 is a frame
# indistinguishable from the reference. The record says so in the open,
# because getting this backwards is easy and silent.
check("the record says which way the score runs",
      ops[-1]["higher_is_better"] is True)
check("and the match never makes it worse",
      ops[-1]["score"][1] >= ops[-1]["score"][0] - 1e-6,
      str(ops[-1]["score"]))

# A still matched against itself is already perfect. realism.match carries
# IDENTITY as a candidate, so the answer is to leave it alone -- it used to
# be whatever least-bad grade the search reached from the middle of its
# parameter space, measured 1.0000 -> 0.6007.
_same = pil(grain(128, 128, seed=11, amp=0.05))
rgb_n, _a, ops_n = B.prepare(_same, role="background", reference=_same,
                             budget=60, seed=0)
last = ops_n[-1]
check("an import that already matches its reference is left alone",
      last["left_alone"] is True, str(last["params"]))
check("and comes back a perfect score, not a degraded one",
      last["score"][1] > 0.999, str(last["score"]))
check("the pixels really are untouched",
      float(np.abs(rgb_n - np.asarray(_same, np.float32) / 255).max())
      < 2 / 255)
check("the result stays in 0..1", 0.0 <= rgb_m.min() and rgb_m.max() <= 1.0)

print("\nprovenance written into the PNG itself")
png = tmp("stamped.png")
pil(FLAT).save(png)
before = os.path.getsize(png)
prov = B.Provenance(source=png, sha256=B.sha256(png), role="texture",
                    imported=1.0, width=256, height=256,
                    generator={"model": "some-model", "prompt": "a wall"},
                    operations=[{"op": "delight"}], licence="CC0")
n = B.stamp(png, prov)
got = B.read_stamp(png)
check("the stamp reads back", got is not None)
check("with the generator exactly as it was declared",
      got["generator"] == {"model": "some-model", "prompt": "a wall"})
check("and the operations that were applied", got["ops"] == ["delight"])
check("the file grew by the chunk, not by a rewrite",
      0 < n - before < 400, f"{before} -> {n}")
check("the picture still decodes, pixel for pixel",
      np.array_equal(np.asarray(Image.open(png).convert("RGB")),
                     np.asarray(pil(FLAT))))
B.stamp(png, prov)
from skarla import bitstream as _bs
chunks = _bs.walk_png(open(png, "rb").read())
texts = [c for c in chunks if c.get("type") == "tEXt"]
check("stamping twice replaces rather than accumulates",
      len(texts) == 1, f"{len(texts)} tEXt chunks")
check("the stamped file is still a valid PNG by our own reader",
      _bs.verify(png).get("ok", True) is not False, str(_bs.verify(png))[:160])
check("every chunk CRC still checks out",
      all(c.get("crc_ok", True) for c in chunks),
      str([c["type"] for c in chunks if not c.get("crc_ok", True)]))
check("an unstamped PNG reads back as None",
      B.read_stamp(tmp("plain.png")) is None
      if pil(FLAT).save(tmp("plain.png")) is None else False)
jp = tmp("x.jpg")
pil(FLAT).save(jp)
check("stamping something that is not a PNG is refused, by name",
      _raises(lambda: B.stamp(jp, prov), ValueError))
check("reading a stamp off a JPEG is None, not an error",
      B.read_stamp(jp) is None)
check("the payload is ASCII, because PNG tEXt is Latin-1",
      json.dumps(prov.compact(), ensure_ascii=True).isascii())

print("\nthe ledger")
root = tmp("project")
led = B.Ledger(root)
check("an empty ledger says the obvious thing",
      "no imported pixels" in led.report())
led.add(prov, "wall")
led.add(B.Provenance(source=tmp("other.png"), sha256="deadbeef",
                     role="background", imported=2.0), "sky")
check("it counts what is in it", len(led) == 2)
rep = led.report()
check("the report groups by role", "1 background" in rep and "1 texture" in rep)
check("it names the imports with no declared origin",
      "no origin was declared for: sky" in rep, rep)
check("and does not accuse the declared one", "wall" not in rep.split(
    "no origin was declared for:")[1])
check("it is written to disk", os.path.exists(
    os.path.join(root, "provenance.json")))
again = B.Ledger(root)
check("and reloads with everything in it",
      len(again) == 2 and again.items["wall"].generator["model"] == "some-model")
led.add(B.Provenance(source=tmp("wall.png"), sha256="ffff", role="texture"),
        "wall")
check("a second import under a taken name does not overwrite the first",
      "wall" in led.items and "wall-2" in led.items, str(sorted(led.items)))
check("re-adding the same bytes under the same name does not duplicate",
      (led.add(prov, "wall"), len(led))[1] == 3, str(sorted(led.items)))
led.remove("sky")
check("removing one saves immediately",
      "sky" not in B.Ledger(root).items)

print("\nwhat an import can become")
imp = B.import_still(png, role="texture",
                     generator={"model": "some-model"}, licence="CC0")
check("import_still measures, judges and records in one call",
      imp.measured and isinstance(imp.faults, list) and imp.provenance.declared)
check("it hashes the file it read",
      imp.provenance.sha256 == B.sha256(png))
check("ok is about errors, not warnings",
      imp.ok == (not any(f.severity == "error" for f in imp.faults)))
check("the report is one readable block",
      "as texture" in imp.report() and "origin" in imp.report())
check("a file that is not there is refused before anything is measured",
      _raises(lambda: B.import_still(tmp("nope.png")), FileNotFoundError))

q = imp.as_texture(size=(192, 128), patch=32, seed=0)
check("as_texture synthesises any amount of it", q.size == (192, 128))
t2 = imp.as_texture(size=128, patch=32, seed=0, tileable=True)
check("as_texture(tileable=True) returns one that tiles",
      B.seam_energy(t2) < B.SEAM_LIMIT, f"{B.seam_energy(t2):.2f}")

mat = imp.as_material(scale=0.5, roughness=0.3)
check("as_material returns something the renderer accepts",
      hasattr(mat, "surface") and mat.material_name == "imported")
pts = np.array([[0.0, 0.0, 0.3], [0.2, 0.1, 0.3], [0.0, 0.3, 0.0]], np.float32)
nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], np.float32)
surf = mat.surface(pts, nrm)
check("it shades a batch of points at once",
      surf.albedo.shape == (3, 3) and surf.roughness.shape == (3, 1))
check("roughness is what was asked for, not guessed from the picture",
      abs(float(surf.roughness[0, 0]) - 0.3) < 1e-6,
      str(surf.roughness[0, 0]))

# scale=0.5 means the sample repeats every half metre, so two points half a
# metre apart must shade identically however far out they are. A projection
# that clamped instead of wrapping would not.
def _shade(x):
    return mat.surface(np.array([[x, 0.17, 0.31]], np.float32),
                       np.array([[0.0, 0.0, 1.0]], np.float32)).albedo
check("the projection wraps, so there is no edge to fall off",
      np.allclose(_shade(10.0), _shade(10.5), atol=1e-5),
      f"{_shade(10.0)} vs {_shade(10.5)}")
check("and a quarter period away it is a different patch of the sample",
      not np.allclose(_shade(10.0), _shade(10.125), atol=1e-3))
check("an albedo that is not an image is refused",
      _raises(lambda: B.image_material(np.zeros((4, 4), np.float32)),
              ValueError))

lay = B.import_still(rgba, role="layer", prepare_it=False)
fg, al = lay.as_layer()
check("as_layer hands back the matte it already has",
      al.shape == (256, 256) and abs(float(al.mean()) - 0.25) < 0.01)
src_node = lay.as_source()
check("as_source is a dict an fx source node takes",
      set(src_node) == {"src", "fit", "straight"})
from skarla import fx as _fx
g = _fx.Graph()
g.output(g.add("source", **src_node))
check("and the graph renders it", g.rgba(0.0).shape[2] == 4)

out = tmp("out/prepared.png")
imp.save(out)
check("save writes the prepared picture", os.path.exists(out))
check("and stamps it on the way out",
      (B.read_stamp(out) or {}).get("role") == "texture")
check("save(stamped=False) leaves it unstamped",
      B.read_stamp(imp.save(tmp("out/bare.png"), stamped=False)) is None)

led2 = B.Ledger(tmp("p2"))
B.import_still(png, role="background", ledger=led2, name="sky")
check("an import can go straight into a ledger",
      "sky" in led2.items and len(B.Ledger(tmp("p2"))) == 1)
B.import_still(png, role="background", ledger=tmp("p3"))
check("the ledger can be given as a path",
      os.path.exists(os.path.join(tmp("p3"), "provenance.json")))

print("\nend to end: a generated plate made to sit in a rendered shot")
# The shot is the clean original; the plate is the same content flattened and
# stripped of grain, the way a generated still arrives. That is a difference
# the post chain can actually close, which is the point of matching.
_shot_a = jpeg(scene(192, 192, seed=8), quality=92)
_shot_a = np.clip(_shot_a + np.random.default_rng(1)
                  .normal(0, 0.012, _shot_a.shape), 0, 1).astype(np.float32)
shot = pil(_shot_a)
_flat = np.clip(_shot_a * 0.72 + 0.16, 0, 1)
plate = pil(np.clip(_flat * 0.5 + _flat.mean(axis=2, keepdims=True) * 0.5,
                    0, 1))
plate_path = tmp("gen/plate.png")
os.makedirs(os.path.dirname(plate_path), exist_ok=True)
pil(jpeg(np.asarray(plate, np.float32) / 255, quality=30)).save(plate_path)
e2e = B.import_still(plate_path, role="background", reference=shot,
                     generator={"model": "demo", "prompt": "an alley"},
                     ledger=tmp("p4"), budget=240, seed=2)
keys = {f.key for f in e2e.faults}
check("the import names the codec it came through", "codec" in keys, str(keys))
check("the statistics were matched to the shot",
      any(o["op"] == "realism.match" for o in e2e.provenance.operations))
sc = [o for o in e2e.provenance.operations if o["op"] == "realism.match"][0]
check(f"and the plate moved toward the shot ({sc['score'][0]:.3f} -> "
      f"{sc['score'][1]:.3f})", sc["score"][1] > sc["score"][0])
check("so the grade was worth applying", sc["left_alone"] is False)
final = e2e.save(tmp("p4/alley.png"))
stamped = B.read_stamp(final)
check("the finished file carries its own origin",
      stamped["generator"]["prompt"] == "an alley")
check("and the list of what was done to it",
      "realism.match" in stamped["ops"])
check("the project ledger can answer what in it is not ours",
      "1 background" in B.Ledger(tmp("p4")).report())

print("\nwired into the CLI and the tool surface")
from skarla import cli as _cli, tools as _tools
check("the parser's role list has not drifted from ROLES",
      set(_cli.bridge_roles()) == set(B.ROLES),
      f"{sorted(_cli.bridge_roles())} vs {sorted(B.ROLES)}")
for t in ("bridge_inspect", "bridge_import", "bridge_ledger",
          "bridge_provenance"):
    check(f"{t} is registered", t in _tools.REGISTRY)
check("the tools say outright that nothing detects generated images",
      "cannot tell you whether an image was" in
      _tools.REGISTRY["bridge_inspect"].description)
res = _tools.call("bridge_inspect", {"image": png, "role": "material"})
got = json.loads(res[0]["text"])
check("bridge_inspect returns measurements, faults and a verdict",
      {"measured", "faults", "verdict", "ok"} <= set(got))
check("an unknown role comes back as a list of the real ones, not a crash",
      "roles" in json.loads(_tools.call(
          "bridge_inspect", {"image": png, "role": "x"})[0]["text"]))
check("bridge_provenance reads the stamp back",
      json.loads(_tools.call("bridge_provenance", {"image": png})[0]["text"])
      ["provenance"]["generator"]["model"] == "some-model")
check("and says plainly that no stamp means nothing",
      "nothing can be inferred" in json.loads(_tools.call(
          "bridge_provenance", {"image": tmp("plain.png")})[0]["text"])["note"])

shutil.rmtree(TMP, ignore_errors=True)
print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
