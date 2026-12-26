# SPDX-License-Identifier: AGPL-3.0-or-later
"""The diffusion bridge: pay for one inference, animate it for free.

[DIFFUSION.md](DIFFUSION.md) argues that a learned prior over natural images
is the one thing here that cannot be engineered, and that the right response
is not to reimplement it but to *buy one still* and animate it
deterministically. This module is that path made first-class: bring a
generated image in, measure it, say what is wrong with it, make it sit in the
shot, and record where it came from.

    from skarla import bridge

    got = bridge.import_still("gen/alley.png", role="background",
                              reference="shots/plate_02.png",
                              generator={"model": "...", "prompt": "..."})
    print(got.report())          # what it is, and what is wrong with it
    got.save("assets/alley.png") # prepared, and stamped with its provenance

## Four things it does

**Measures it.** A foreign still arrives with no guarantees. `inspect()`
returns the photographic statistics `realism.py` already knows how to read,
plus four things that matter specifically for imported pixels: how much real
detail the image carries, whether it has been through a JPEG, how much
lighting is baked into it, and whether it will tile.

**Says what is wrong with it, for the job you want it for.** The same image
is fine as a background and useless as a material sample. `faults()` takes a
role, so a baked-in highlight is a fault for a material and not for a
backdrop, and a non-tiling sample is a fault for a texture and not for a
layer.

**Makes it belong.** A generated plate dropped into a rendered shot gives
itself away on statistics before anyone looks at the content: no sensor
noise, highlights that clip flat, a different black point. `prepare()` points
`realism.match` at your own footage and brings the import's statistics to it.

**Records where it came from.** This is the part the rest of the toolkit
earns the right to. Everything else here computes its pixels from a
specification; imported pixels are the exception, and an exception that is
not written down is a lie by omission. Every import goes into a ledger, and
`stamp()` writes the provenance into the PNG itself as a `tEXt` chunk, so it
travels with the file and `skarla bits` can read it back out.

## What it does not do

**It does not detect AI-generated images, and does not try.** Provenance here
is *declared*, never inferred: `generator=` is recorded because you passed
it. The measurements are reported as measurements -- an image with no sensor
noise and no JPEG history is unusual, and that is all anyone can honestly say
about it. Treating a statistic as proof of origin would be exactly the kind
of claim this project exists to avoid making.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np

__all__ = ["inspect", "faults", "Fault", "honest_size", "blockiness",
           "baked_light", "seam_energy", "delight", "prepare", "import_still",
           "Import", "Provenance", "Ledger", "stamp", "read_stamp", "ROLES"]

#: What an imported still can be brought in as. Each one is judged
#: differently, because "good enough" depends entirely on the job.
ROLES = {
    "layer":       "a plate to composite into a shot",
    "background":  "a backdrop behind rendered content",
    "texture":     "a sample to synthesise more of, with texture.py",
    "material":    "a surface sample: albedo and roughness, not a picture",
    "reference":   "a style target, measured but never shown",
}

W_LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _open(src):
    """A path, a PIL image or an array -> (RGB float array, alpha or None)."""
    from PIL import Image
    if isinstance(src, (str, bytes, os.PathLike)):
        src = Image.open(os.path.expanduser(str(src)))
    if hasattr(src, "convert"):
        has_a = src.mode in ("RGBA", "LA", "PA")
        a = np.asarray(src.convert("RGBA"), np.float32) / 255.0
        return np.ascontiguousarray(a[..., :3]), (a[..., 3] if has_a else None)
    a = np.asarray(src, np.float32)
    if a.max(initial=0.0) > 1.5:
        a = a / 255.0
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, axis=2), None
    if a.shape[2] == 4:
        return np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(a[..., 3])
    return np.ascontiguousarray(a[..., :3]), None


def _pil(rgb, alpha=None):
    from PIL import Image
    a = np.clip(np.asarray(rgb, np.float32), 0.0, 1.0)
    if alpha is None:
        return Image.fromarray((a * 255 + 0.5).astype(np.uint8), "RGB")
    al = np.clip(np.asarray(alpha, np.float32), 0.0, 1.0)[..., None]
    return Image.fromarray(
        (np.concatenate([a, al], axis=2) * 255 + 0.5).astype(np.uint8), "RGBA")


def _lum(rgb):
    return (np.asarray(rgb, np.float32) * W_LUM).sum(-1)


def _contrast(y):
    return max(float(np.percentile(y, 95) - np.percentile(y, 5)), 1e-3)


def _blur(y, sigma):
    """A wide gaussian, borrowed from the compositor so there is one of them."""
    from . import fx
    a = np.asarray(y, np.float32)
    flat = a.ndim == 2
    if flat:
        a = a[..., None]
    out = fx.gaussian(a, float(sigma), "edge")
    return out[..., 0] if flat else out


# ---------------------------------------------------------------------------
# the measurements that are specific to imported pixels
# ---------------------------------------------------------------------------
#: Downsample factors tried by `honest_size`.
LADDER = (2, 3, 4, 6, 8, 12, 16)
#: Round-trip error, as a fraction of the image's own contrast, below which a
#: scale is judged to have lost nothing. Calibrated against native renders and
#: against the same content upsampled from 1/2, 1/4 and 1/8: the native cases
#: all report 1/1 and the upsampled ones report 1/2, 1/3 and 1/6 -- that is,
#: it under-reports rather than over-reports, which is the safe direction.
DETAIL_FLOOR = 0.01


def honest_size(src) -> dict:
    """The smallest size this image could be stored at without losing anything.

    Downsample by k and put it back; if nothing changes, there was nothing
    there above that frequency. An image presented at 2048 that round-trips
    through 512 unchanged is a 512 image in a 2048 file, and rendering it at
    full size costs sixteen times the memory for no detail.

    This measures *the image*, not its history. A band-limited image may have
    been upscaled, or rendered soft, or shot out of focus. It says what is
    there, and makes no claim about how it got that way -- and note that a
    learned upscaler invents plausible high frequencies, so it will not be
    caught by this and nothing here pretends otherwise.

    Two limits worth knowing before trusting the number. Content with energy
    right at Nyquist -- white noise, heavy film grain -- defeats it: a
    bicubic upsample puts some of that energy back, so a noise field blown up
    8x still reports 1/1. And the ladder stops at the first factor that
    loses something, so a soft image with one sharp caption reports 1/1,
    correctly: the caption really is there. The error it makes is to
    under-report, which costs memory rather than detail.
    """
    from PIL import Image
    rgb, _ = _open(src)
    h, w = rgb.shape[:2]
    y = _lum(rgb)
    c = _contrast(y)
    img = _pil(rgb)
    curve, scale = {}, 1
    for k in LADDER:
        if min(w, h) // k < 8:
            break
        back = np.asarray(img.resize((max(1, w // k), max(1, h // k)),
                                     Image.LANCZOS)
                          .resize((w, h), Image.BICUBIC).convert("RGB"),
                          np.float32) / 255.0
        rel = float(np.abs(y - _lum(back)).mean()) / c
        curve[k] = round(rel, 5)
        if rel < DETAIL_FLOOR:
            scale = k
        else:
            break
    return {"width": w, "height": h, "scale": scale,
            "honest_width": w // scale, "honest_height": h // scale,
            "wasted_pixels": round(1.0 - 1.0 / (scale * scale), 4),
            "detail_curve": curve}


def blockiness(src, block: int = 8) -> float:
    """Discontinuity on an 8-pixel grid, relative to discontinuity elsewhere.

    JPEG quantises in 8x8 blocks, so a decoded JPEG steps at the boundaries.
    1.0 means the grid is invisible; above about 1.15 the image has been
    through a lossy codec, whatever its current extension says.
    """
    y = _lum(_open(src)[0])
    h, w = y.shape
    if w < block * 3 or h < block * 3:
        return 1.0
    dx = np.abs(np.diff(y, axis=1))
    dy = np.abs(np.diff(y, axis=0))
    cx = np.zeros(dx.shape[1], bool)
    cx[block - 1::block] = True
    cy = np.zeros(dy.shape[0], bool)
    cy[block - 1::block] = True
    on = float(np.concatenate([dx[:, cx].ravel(), dy[cy, :].ravel()]).mean())
    off = float(np.concatenate([dx[:, ~cx].ravel(), dy[~cy, :].ravel()]).mean())
    return round(on / max(off, 1e-6), 4)


def baked_light(src, sigma_frac: float = 0.12) -> float:
    """How much of the image is illumination rather than surface.

    A material sample has to be *albedo*: the colour the surface is, not the
    colour it happened to be lit. This is the spread of the low-frequency
    luminance, so a flat-lit swatch reads near zero and a photograph with a
    window behind it reads high.
    """
    y = _lum(_open(src)[0])
    low = _blur(y, max(2.0, min(y.shape) * float(sigma_frac)))
    return round(float(np.percentile(low, 95) - np.percentile(low, 5)), 4)


def seam_energy(src) -> float:
    """How visible the join would be if this were tiled, 1 is seamless.

    Each pair of opposite edges is compared with the steps just inside them,
    so a sample whose left edge continues naturally into its right edge scores
    about 1 however busy the picture is: the join is no bigger a step than the
    ones the eye already accepts everywhere else. Below 1 means the edges are
    *smoother* than the interior, which a cross-faded tile often is.

    Two choices worth stating. It reads all three channels, not luminance: a
    seam can be purely chromatic, and on a real photographic swatch here the
    luminance-only version scored 1.47 -- seamless -- for edges that differ by
    0.25 in colour and are obvious when tiled. All three channels score it
    9.7. And the two axes are combined with max, not mean: a texture that
    wraps perfectly across but not down does not tile, and averaging would
    let the good axis pay for the bad one.
    """
    rgb, _ = _open(src)
    h, w = rgb.shape[:2]
    if w < 8 or h < 8:
        return 0.0
    wrap_x = np.abs(rgb[:, 0] - rgb[:, -1]).mean()
    wrap_y = np.abs(rgb[0, :] - rgb[-1, :]).mean()
    inner_x = np.abs(np.diff(rgb, axis=1)).mean()
    inner_y = np.abs(np.diff(rgb, axis=0)).mean()
    return round(float(max(wrap_x / max(inner_x, 1e-6),
                           wrap_y / max(inner_y, 1e-6))), 4)


def _flat_fraction(y) -> float:
    """Share of the frame with no gradient worth the name."""
    g = np.abs(np.diff(y, axis=1))
    return round(float((g < 1.0 / 255.0).mean()), 4)


def inspect(src) -> dict:
    """Everything measurable about a still that is about to be brought in."""
    from . import realism
    rgb, alpha = _open(src)
    y = _lum(rgb)
    h, w = rgb.shape[:2]
    stats = realism.measure(_pil(rgb))
    hs = honest_size(rgb)
    out = {
        "width": w, "height": h, "megapixels": round(w * h / 1e6, 3),
        "aspect": round(w / max(h, 1), 4),
        "has_alpha": alpha is not None,
        "alpha_coverage": (round(float(np.clip(alpha, 0, 1).mean()), 4)
                           if alpha is not None else None),
        # Measured here and not in import_still, so that faults(inspect(x))
        # sees everything the full import path sees.
        "alpha_soft_fraction": (
            round(float(((np.clip(alpha, 0, 1) > 0.02) &
                         (np.clip(alpha, 0, 1) < 0.98)).mean()), 5)
            if alpha is not None else None),
        "honest_scale": hs["scale"],
        "honest_width": hs["honest_width"],
        "honest_height": hs["honest_height"],
        "wasted_pixels": hs["wasted_pixels"],
        "detail_curve": hs["detail_curve"],
        "blockiness": blockiness(rgb),
        "baked_light": baked_light(rgb),
        "seam_energy": seam_energy(rgb),
        "flat_fraction": _flat_fraction(y),
        "unique_colours": int(len(np.unique(
            (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            .reshape(-1, 3) @ np.array([65536, 256, 1])))),
    }
    out.update({k: round(float(v), 5) for k, v in stats.items()})
    return out


# ---------------------------------------------------------------------------
# what is wrong with it, for the job you want it for
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fault:
    """One reason this still is not ready for the role it is being given."""
    key: str
    severity: str                   # error | warning | note
    message: str
    fix: str = ""

    def __str__(self):
        return (f"{self.severity:<7} {self.key}: {self.message}"
                + (f"\n          fix: {self.fix}" if self.fix else ""))


#: A JPEG's 8x8 grid is invisible below this.
BLOCK_LIMIT = 1.15
#: Below this there is effectively no sensor noise in the image.
NOISE_FLOOR = 0.002
#: Above this, tiling the sample shows a join. Calibrated: pure noise 1.06,
#: a tile from texture.tileable() 1.48, an untreated photographic swatch 9.76,
#: a left-to-right ramp 127.
SEAM_LIMIT = 2.0
#: Above this, a material sample is a photograph of a lit surface.
LIGHT_LIMIT = 0.12


def faults(measured: dict, role: str = "layer") -> list:
    """Judge the measurements against what the role actually needs.

    The same image is a fine backdrop and a useless material sample, so there
    is no single verdict to give. Everything here is a measurement with a
    threshold beside it, and the thresholds are named constants in this file
    rather than numbers buried in a condition.
    """
    if role not in ROLES:
        raise KeyError(f"unknown role {role!r}; have: {', '.join(sorted(ROLES))}")
    m, out = measured, []

    def add(k, sev, msg, fix=""):
        out.append(Fault(k, sev, msg, fix))

    scale = int(m.get("honest_scale", 1))
    if scale > 1:
        sev = "warning" if role in ("layer", "background", "reference") else "error"
        add("detail", sev,
            f"{m['width']}x{m['height']} carrying only "
            f"{m['honest_width']}x{m['honest_height']} of detail "
            f"({m['wasted_pixels']:.0%} of the pixels add nothing)",
            f"work at {m['honest_width']}x{m['honest_height']}, or find a "
            "source with the detail actually in it")
    if m.get("blockiness", 1.0) > BLOCK_LIMIT:
        add("codec", "warning",
            f"an 8-pixel grid is {m['blockiness']:.2f}x the surrounding "
            "detail: this has been through a lossy codec",
            "re-export from the original as PNG; the blocks will survive "
            "every grade and show up in flat areas")
    if m.get("clipped", 0.0) > 0.02:
        add("clipped", "warning",
            f"{m['clipped']:.1%} of pixels are flat against black or white",
            "nothing can be graded back out of a clipped pixel; fix it at "
            "the source if the shot needs that range")
    if m.get("noise_luma", 1.0) < NOISE_FLOOR and role != "reference":
        add("noise", "note",
            f"almost no sensor noise ({m['noise_luma']:.4f})",
            "prepare(reference=...) will add grain to match your footage; "
            "without it this will read as cleaner than everything around it")

    if role in ("layer",):
        if not m.get("has_alpha"):
            add("matte", "error",
                "no alpha channel: there is nothing to composite",
                "key it first (`skarla key`), or import it as a background")
        else:
            soft = m.get("alpha_soft_fraction")
            if soft is not None and soft < 0.002:
                add("matte", "warning",
                    f"the matte is effectively binary ({soft:.2%} of it is "
                    "a soft edge)",
                    "a hard matte composites like a sticker; feather it, or "
                    "re-pull the key with a softer tolerance")
    if role == "texture":
        if m.get("seam_energy", 0.0) > SEAM_LIMIT:
            add("seam", "warning",
                f"the edges do not meet ({m['seam_energy']:.2f}x the "
                "surrounding detail): tiling this shows a join",
                "texture.tileable() cuts a seamless tile out of it, or "
                "quilt from it instead of repeating it")
        if min(m.get("width", 0), m.get("height", 0)) < 64:
            add("size", "error", "too small to quilt patches out of",
                "a sample wants to be at least 128 pixels on its short side")
        if m.get("baked_light", 0.0) > LIGHT_LIMIT:
            add("lighting", "warning",
                f"lighting varies across the sample by {m['baked_light']:.3f}",
                "synthesised tiles will inherit the gradient; delight() it "
                "first")
    if role == "material":
        if m.get("baked_light", 0.0) > LIGHT_LIMIT:
            add("lighting", "error",
                f"lighting is baked in (low-frequency luma spans "
                f"{m['baked_light']:.3f})",
                "a material is albedo, not a photograph of a lit surface; "
                "delight() it, or prepare(role='material') which does")
        if m.get("white_point", 0.0) > 0.98 and m.get("clipped", 0) > 0.001:
            add("highlight", "warning",
                "there is a blown highlight in the sample",
                "a specular hotspot becomes a permanent white patch on every "
                "surface this material is used on")
    if role == "background" and m.get("honest_scale", 1) > 2:
        add("scale", "warning",
            "this will be soft when it fills a frame",
            f"its real size is {m['honest_width']}x{m['honest_height']}")
    return out


def verdict(fs) -> str:
    bad = [f for f in fs if f.severity == "error"]
    if bad:
        return bad[0].key
    warn = [f for f in fs if f.severity == "warning"]
    return warn[0].key if warn else "ready"


# ---------------------------------------------------------------------------
# making it belong
# ---------------------------------------------------------------------------
def delight(src, strength: float = 1.0, sigma_frac: float = 0.12):
    """Divide out the low-frequency illumination, keeping the mean.

    This is the cheap de-lighting every texture pipeline has: whatever varies
    slowly across the sample is called light, whatever varies quickly is
    called surface. It is wrong wherever the surface itself has
    low-frequency colour -- a two-tone wall comes back one tone -- so it
    reports what it removed and leaves the judgement to you.
    """
    rgb, alpha = _open(src)
    y = _lum(rgb)
    sigma = max(2.0, min(y.shape) * float(sigma_frac))
    low = _blur(y, sigma)
    ref = float(np.median(low))
    gain = ref / np.maximum(low, 1e-4)
    k = float(np.clip(strength, 0.0, 1.0))
    gain = 1.0 + (gain - 1.0) * k
    out = np.clip(rgb * gain[..., None], 0.0, 1.0)
    return out, alpha


def prepare(src, role: str = "layer", reference=None, *, budget: int = 160,
            seed: int = 0, fidelity: float = 1.4, resize: bool = False,
            delight_strength=None) -> tuple:
    """Bring an import's statistics to the shot it is going into.

    Returns `(rgb, alpha, operations)`. Nothing happens that is not listed in
    `operations`, and that list goes into the provenance, so what was done to
    an imported picture is recoverable later.
    """
    from . import realism
    rgb, alpha = _open(src)
    ops = []

    if role == "material":
        strength = 1.0 if delight_strength is None else float(delight_strength)
    else:
        strength = 0.0 if delight_strength is None else float(delight_strength)
    if strength > 0:
        before = baked_light(rgb)
        rgb, alpha = delight((rgb if alpha is None else
                              np.concatenate([rgb, alpha[..., None]], 2)),
                             strength)
        ops.append({"op": "delight", "strength": round(strength, 3),
                    "baked_light": [before, baked_light(rgb)]})

    if resize:
        hs = honest_size(rgb)
        if hs["scale"] > 1:
            from PIL import Image
            tgt = (hs["honest_width"], hs["honest_height"])
            rgb = np.asarray(_pil(rgb).resize(tgt, Image.LANCZOS),
                             np.float32) / 255.0
            if alpha is not None:
                alpha = np.asarray(_pil(alpha[..., None].repeat(3, 2))
                                   .resize(tgt, Image.LANCZOS),
                                   np.float32)[..., 0] / 255.0
            ops.append({"op": "resize", "to": list(tgt),
                        "reason": "no detail above this size"})

    if reference is not None:
        from PIL import Image
        ref = reference
        if isinstance(ref, (str, bytes, os.PathLike)):
            ref = Image.open(os.path.expanduser(str(ref))).convert("RGB")
        res = realism.match(_pil(rgb), reference=ref, budget=int(budget),
                            seed=int(seed), fidelity=float(fidelity))
        # The grade is only applied if it helps. realism.match searches a
        # fidelity-weighted objective from the middle of its parameter
        # space, never from identity, so on an import that already matches
        # the shot it can come back with a grade that scores worse than
        # doing nothing -- measured 0.0028 -> 0.0446 on a de-lit swatch
        # against flat footage. Leaving the picture alone is always
        # available and is recorded as the decision it is.
        if res.score_after < res.score_before:
            rgb = np.clip(np.asarray(realism.apply(_pil(rgb), res.params,
                                                   seed=int(seed)),
                                     np.float32), 0.0, 1.0)
            if rgb.max(initial=0.0) > 1.5:
                rgb = rgb / 255.0
            ops.append({"op": "realism.match",
                        "score": [round(res.score_before, 4),
                                  round(res.score_after, 4)],
                        "params": {k: round(float(v), 4)
                                   for k, v in res.params.items()},
                        "evaluations": res.evaluations})
        else:
            ops.append({"op": "realism.match",
                        "applied": False,
                        "score": [round(res.score_before, 4),
                                  round(res.score_after, 4)],
                        "reason": "the best grade found scored worse than "
                                  "leaving it alone; the import already "
                                  "matches the reference this closely",
                        "evaluations": res.evaluations})
    return rgb, alpha, ops


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------
def sha256(path, limit: int = 1 << 24) -> str:
    """The file's hash, so a record can be matched to the bytes it describes."""
    h = hashlib.sha256()
    with open(os.path.expanduser(str(path)), "rb") as f:
        read = 0
        while read < limit:
            block = f.read(1 << 18)
            if not block:
                break
            h.update(block)
            read += len(block)
    return h.hexdigest()


@dataclass
class Provenance:
    """Where an imported picture came from, and what was done to it.

    `generator` is whatever the caller supplies -- model, prompt, seed, the
    service it came from. None of it is inferred. An empty `generator` means
    nobody said, not that nothing generated it.
    """
    source: str
    sha256: str = ""
    role: str = "layer"
    imported: float = 0.0
    width: int = 0
    height: int = 0
    generator: dict = field(default_factory=dict)
    operations: list = field(default_factory=list)
    measured: dict = field(default_factory=dict)
    licence: str = ""
    note: str = ""

    @property
    def declared(self) -> bool:
        """True when someone said where this came from."""
        return bool(self.generator)

    def line(self) -> str:
        who = (self.generator.get("model") or self.generator.get("tool")
               or ("undeclared" if not self.generator else "generated"))
        when = time.strftime("%Y-%m-%d", time.localtime(self.imported or 0))
        return (f"{os.path.basename(self.source)}  {self.width}x{self.height}"
                f"  {self.role}  {who}  {when}")

    def compact(self) -> dict:
        """What gets written into the file itself: small, and the facts only."""
        out = {"source": os.path.basename(self.source), "sha256": self.sha256[:16],
               "role": self.role, "imported": round(self.imported, 1),
               "size": [self.width, self.height],
               "ops": [o.get("op") for o in self.operations]}
        if self.generator:
            out["generator"] = self.generator
        if self.licence:
            out["licence"] = self.licence
        return out


class Ledger:
    """Every imported picture in a project, and where each came from.

    The point of writing this down is that everything else in this toolkit
    computes its pixels from a specification. Imported pixels are the
    exception, and a project that cannot say which of its frames contain
    somebody else's prior cannot answer the only question that matters when
    someone asks what in it was generated.

    Files are recorded, never copied -- the same choice `library.py` makes.
    """

    def __init__(self, root="imports"):
        self.root = os.path.expanduser(str(root))
        self.path = os.path.join(self.root, "provenance.json")
        self.items: dict = {}
        self.load()

    def load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                raw = json.load(f)
            self.items = {k: Provenance(**v) for k, v in raw.items()}
        return self

    def save(self):
        os.makedirs(self.root, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({k: asdict(v) for k, v in self.items.items()}, f,
                      indent=2, sort_keys=True)
        return self

    def add(self, prov: Provenance, name=None) -> str:
        nm = name or os.path.splitext(os.path.basename(prov.source))[0]
        base, i = nm, 2
        while nm in self.items and self.items[nm].sha256 != prov.sha256:
            nm, i = f"{base}-{i}", i + 1
        self.items[nm] = prov
        self.save()
        return nm

    def remove(self, name):
        self.items.pop(name, None)
        self.save()
        return self

    def report(self) -> str:
        """What in this project is not ours, in one page."""
        if not self.items:
            return "no imported pixels: every frame was computed from a " \
                   "specification"
        rows = sorted(self.items.items(), key=lambda kv: kv[1].imported)
        undeclared = [k for k, v in rows if not v.declared]
        by_role: dict = {}
        for _k, v in rows:
            by_role[v.role] = by_role.get(v.role, 0) + 1
        head = (f"{len(rows)} imported still"
                f"{'s' if len(rows) != 1 else ''}: "
                + ", ".join(f"{n} {r}" for r, n in sorted(by_role.items())))
        body = "\n".join(f"  {k:<22} {v.line()}" for k, v in rows)
        tail = ""
        if undeclared:
            tail = ("\n\nno origin was declared for: "
                    + ", ".join(undeclared)
                    + "\n  pass generator={'model': ..., 'prompt': ...} at "
                      "import time; nothing here infers it")
        return f"{head}\n{body}{tail}"

    def __len__(self):
        return len(self.items)


# ---------------------------------------------------------------------------
# provenance that travels with the file
# ---------------------------------------------------------------------------
PNG_SIG = b"\x89PNG\r\n\x1a\n"
#: The PNG text keyword the provenance is written under.
STAMP_KEY = b"skarla-provenance"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    import struct
    import zlib
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def stamp(path, prov: Provenance) -> int:
    """Write the provenance into the PNG as a `tEXt` chunk.

    A sidecar file gets separated from its picture the first time anyone
    moves anything. A chunk inside the PNG does not, every decoder ignores
    chunks it does not know, and `skarla bits` already walks PNG chunks and
    verifies their CRCs -- so the record is both carried and inspectable
    with what is already here.

    The payload is ASCII JSON, because PNG `tEXt` is Latin-1 and a prompt is
    not.
    """
    import struct
    p = os.path.expanduser(str(path))
    with open(p, "rb") as f:
        data = f.read()
    if data[:8] != PNG_SIG:
        raise ValueError(f"{path} is not a PNG; stamping needs a chunked format")
    payload = (STAMP_KEY + b"\x00"
               + json.dumps(prov.compact(), ensure_ascii=True,
                            sort_keys=True).encode("ascii"))
    out, i, wrote = [PNG_SIG], 8, False
    while i + 8 <= len(data):
        ln = struct.unpack(">I", data[i:i + 4])[0]
        tag = data[i + 4:i + 8]
        whole = data[i:i + 12 + ln]
        if tag == b"tEXt" and data[i + 8:i + 8 + len(STAMP_KEY)] == STAMP_KEY:
            i += 12 + ln                      # replace any earlier stamp
            continue
        if tag == b"IEND":
            out.append(_png_chunk(b"tEXt", payload))
            wrote = True
        out.append(whole)
        i += 12 + ln
        if tag == b"IEND":
            break
    if not wrote:
        raise ValueError(f"{path} has no IEND chunk")
    blob = b"".join(out)
    with open(p, "wb") as f:
        f.write(blob)
    return len(blob)


def read_stamp(path) -> dict | None:
    """Read a provenance stamp back out of a PNG, or None if there is none."""
    import struct
    p = os.path.expanduser(str(path))
    with open(p, "rb") as f:
        data = f.read()
    if data[:8] != PNG_SIG:
        return None
    i = 8
    while i + 8 <= len(data):
        ln = struct.unpack(">I", data[i:i + 4])[0]
        tag = data[i + 4:i + 8]
        body = data[i + 8:i + 8 + ln]
        if tag == b"tEXt" and body.startswith(STAMP_KEY + b"\x00"):
            try:
                return json.loads(body[len(STAMP_KEY) + 1:].decode("ascii"))
            except Exception:                              # noqa: BLE001
                return None
        if tag == b"IEND":
            break
        i += 12 + ln
    return None


# ---------------------------------------------------------------------------
# what an import can become
# ---------------------------------------------------------------------------
def _sample_uv(tex, u, v, scale=1.0):
    """Bilinear fetch from a tiled image at world coordinates, in metres."""
    h, w = tex.shape[:2]
    s = max(float(scale), 1e-6)
    x = np.mod(np.asarray(u, np.float32) / s, 1.0) * w
    y = np.mod(np.asarray(v, np.float32) / s, 1.0) * h
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx_ = (x - x0)[..., None]
    fy_ = (y - y0)[..., None]
    x0m, x1m = x0 % w, (x0 + 1) % w
    y0m, y1m = y0 % h, (y0 + 1) % h
    top = tex[y0m, x0m] + (tex[y0m, x1m] - tex[y0m, x0m]) * fx_
    bot = tex[y1m, x0m] + (tex[y1m, x1m] - tex[y1m, x0m]) * fx_
    return top + (bot - top) * fy_


def image_material(albedo, scale: float = 1.0, roughness: float = 0.6,
                   metal: float = 0.0, colour="#ffffff", sharpness: float = 4.0):
    """Turn an image into a renderable material, projected triplanarly.

    No UVs are unwrapped and no seam is introduced: the same three-projection
    blend `materials.py` uses for its procedural surfaces is pointed at a
    bitmap instead of a function, so an imported sample behaves like every
    other material in the renderer.

    `roughness` is a parameter rather than a measurement on purpose. It is
    not recoverable from one photograph of an unknown light -- a matte
    surface under a soft box and a gloss one under an overcast sky make the
    same picture. Fit it with `solve.fit` against a reference, or set it.
    """
    from . import materials, three
    tex = np.ascontiguousarray(np.clip(np.asarray(albedo, np.float32), 0, 1))
    if tex.ndim != 3 or tex.shape[2] < 3:
        raise ValueError("an image material needs an HxWx3 albedo")
    tex = tex[..., :3]
    r, mt, sc = float(roughness), float(metal), float(scale)

    def fn(u, v):
        return _sample_uv(tex, u, v, sc)

    def surface(p, n):
        alb = materials.triplanar(p, n, fn, sharpness)
        k = len(alb)
        return materials.Surface(alb, np.full((k, 1), r, np.float32),
                                 np.full((k, 1), mt, np.float32))

    m = three.Material(color=colour)
    m.surface = surface
    m.material_name = "imported"
    m.material_params = {"scale": sc, "roughness": r, "metal": mt}
    return m


@dataclass
class Import:
    """A foreign still, measured, prepared, and recorded."""
    rgb: np.ndarray
    alpha: object
    measured: dict
    faults: list
    provenance: Provenance
    name: str = ""

    @property
    def ok(self) -> bool:
        return not any(f.severity == "error" for f in self.faults)

    @property
    def verdict(self) -> str:
        return verdict(self.faults)

    @property
    def image(self):
        return _pil(self.rgb, self.alpha)

    def report(self) -> str:
        m = self.measured
        head = (f"{os.path.basename(self.provenance.source)}  "
                f"{m['width']}x{m['height']}  as {self.provenance.role}  "
                f"-> {self.verdict}")
        facts = [
            f"  detail      {m['honest_width']}x{m['honest_height']}"
            + ("" if m["honest_scale"] == 1 else
               f"  (1/{m['honest_scale']} of the pixels carry it)"),
            f"  noise       {m['noise_luma']:.4f} luma, "
            f"{m['noise_chroma_ratio']:.2f} chroma ratio",
            f"  clipped     {m['clipped']:.2%}",
            f"  blockiness  {m['blockiness']:.2f}",
            f"  baked light {m['baked_light']:.3f}",
            f"  seam        {m['seam_energy']:.2f}",
            f"  origin      " + (", ".join(
                f"{k}={v}" for k, v in self.provenance.generator.items())
                if self.provenance.declared else "not declared"),
        ]
        ops = [f"  applied     {o['op']}" for o in self.provenance.operations]
        bad = [f"  {f}" for f in self.faults]
        return "\n".join([head] + facts + ops + ([""] + bad if bad else []))

    def save(self, path, stamped: bool = True):
        """Write the prepared picture, with its provenance inside the file."""
        p = os.path.expanduser(str(path))
        os.makedirs(os.path.dirname(os.path.abspath(p)) or ".", exist_ok=True)
        self.image.save(p)
        if stamped and p.lower().endswith(".png"):
            stamp(p, self.provenance)
        return p

    # -- the roles ---------------------------------------------------------
    def as_layer(self, backing=None):
        """(rgb, alpha) ready to composite. Keys it if it has no matte."""
        if self.alpha is not None:
            return self.rgb, self.alpha
        from . import key as _key
        col = backing or _key.suggest(self.rgb.astype(np.float64))["colour"]
        a = _key.clean_matte(_key.chroma(self.rgb.astype(np.float64), colour=col),
                             fill_holes=128, drop_specks=64)
        fg = _key.unmix(self.rgb.astype(np.float64), a, col)
        return np.asarray(fg, np.float32), np.asarray(a, np.float32)

    def as_texture(self, size=(512, 512), patch: int = 48, seed: int = 0,
                   tileable: bool = False):
        """Synthesise any amount of this surface, with `texture.py`."""
        from . import texture
        src = self.image.convert("RGB")
        if tileable:
            n = int(size if isinstance(size, int) else min(size))
            return texture.tileable(src, size=n, patch=patch, seed=seed)
        w, h = (size, size) if isinstance(size, int) else size
        return texture.quilt(src, width=int(w), height=int(h), patch=patch,
                             seed=seed)

    def as_material(self, scale: float = 1.0, roughness: float = 0.6,
                    metal: float = 0.0, colour="#ffffff"):
        """A `three.Material` that paints this sample onto any geometry."""
        return image_material(self.rgb, scale=scale, roughness=roughness,
                              metal=metal, colour=colour)

    def as_reference(self, library=None, tags=()):
        """Hand it to `library.py` as a style target rather than as content."""
        from . import library as _lib
        lib = library if library is not None else _lib.Library()
        return lib.add(self.provenance.source, tags=tuple(tags) + ("imported",))

    def as_source(self) -> dict:
        """Parameters for an `fx` graph `source` node."""
        return {"src": self.image, "fit": "cover", "straight": True}


def import_still(src, role: str = "layer", reference=None, *,
                 generator=None, licence="", note="", ledger=None,
                 prepare_it: bool = True, budget: int = 160, seed: int = 0,
                 resize: bool = False, delight_strength=None,
                 name=None) -> Import:
    """Bring a still in: measure it, judge it, prepare it, record it.

    `reference` is a frame from the shot it is going into. Give it one and
    the import's statistics are matched to your own footage, which is what
    stops a generated plate reading as foreign before anyone looks at the
    content.

    `generator` is recorded verbatim and never guessed -- see the module
    docstring. Leaving it out is allowed and shows up in the ledger as an
    import whose origin nobody declared.
    """
    if role not in ROLES:
        raise KeyError(f"unknown role {role!r}; have: {', '.join(sorted(ROLES))}")
    path = (os.path.abspath(os.path.expanduser(str(src)))
            if isinstance(src, (str, bytes, os.PathLike)) else "<in memory>")
    if path != "<in memory>" and not os.path.exists(path):
        raise FileNotFoundError(path)

    rgb, alpha = _open(src)

    def _with_alpha(c, a):
        return c if a is None else np.concatenate([c, a[..., None]], axis=2)

    arrived = inspect(_with_alpha(rgb, alpha))
    ops = []
    if prepare_it:
        rgb, alpha, ops = prepare(
            _with_alpha(rgb, alpha),
            role=role, reference=reference, budget=budget, seed=seed,
            resize=resize, delight_strength=delight_strength)

    measured = inspect(_with_alpha(rgb, alpha))
    # Judged on the prepared pixels, because those are the ones going into
    # the shot -- except for the two things preparation can hide but not
    # undo. Matching grain to your footage raises the noise floor over a
    # JPEG's 8x8 grid, so blockiness stops measuring it, but the blocks are
    # still in the data and will surface in the first flat area that gets
    # graded. A clipped pixel has no value to recover whatever is laid over
    # it. Both are facts about what arrived, so both are read from what
    # arrived.
    for k in ("blockiness", "clipped"):
        measured[k] = max(measured.get(k, 0.0), arrived.get(k, 0.0))
    fs = faults(measured, role)

    prov = Provenance(
        source=path, sha256=(sha256(path) if path != "<in memory>" else ""),
        role=role, imported=time.time(),
        width=measured["width"], height=measured["height"],
        generator=dict(generator or {}), operations=ops,
        measured={k: v for k, v in measured.items() if k != "detail_curve"},
        licence=str(licence), note=str(note))
    prov.measured["arrived"] = {k: v for k, v in arrived.items()
                                if k != "detail_curve"}

    imp = Import(rgb, alpha, measured, fs, prov, name or "")
    if ledger is not None:
        led = Ledger(ledger) if isinstance(ledger, (str, os.PathLike)) else ledger
        imp.name = led.add(prov, name)
    return imp
