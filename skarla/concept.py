# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn a concept the toolkit has never seen, from licensed references.

`library.prior` teaches *appearance* -- grain, roll-off, a vocabulary of
real patches. Its own docstring is honest about the hole: "a bank of
photographs of a person carries no notion that a leg attaches at a hip,
because a patch is a square of pixels and knows nothing outside itself."

This module is that missing half. Given a word from a prompt -- "boy",
"football", "goalpost" -- it goes and finds reference images under a
licence that permits use, measures them, and returns a *brief*: a set of
numbers that say what the thing looks like and, when the thing is a
person, how it is proportioned.

The brief is designed to be read by whatever is building the shot,
whether that is a human or a model driving the MCP server. It is not
prose about footballs. Every line of it is a measurement that a renderer
can act on -- a palette to tint with, a roll-off to match, a height
fraction to place the subject at, a set of bone-length ratios to build a
rig from.

**What it genuinely learns.**

- *Palette*: the dominant colours and their weights, so a render starts
  in the right family instead of being graded there afterwards.
- *Spectrum*: the radial roll-off these references share, which
  `spectrum.match` applies to a render so it has the same optical
  softness rather than a renderer's infinite sharpness.
- *Layout*: where in frame the subject actually sits and how much of it
  it occupies, measured by spectral-residual saliency over the set.
- *Proportion*: for anything with a body, real bone-length ratios
  recovered by pose detection and normalised by stature, averaged over
  every reference where the detector was confident. This is the part
  that is structure rather than texture.

**What it does not learn.** It does not learn semantics. It cannot tell
you a football is kicked rather than thrown, and nothing here produces a
mesh. It narrows the search space from "anything" to "this palette, this
roll-off, this layout, these proportions", which is the difference
between a renderer guessing and a renderer being told.

**Licensing.** Searches default to `licence="commercial"`, which asks the
source for results that permit commercial use. Every reference keeps its
licence, creator and landing page, and `Concept.credits()` prints the
attribution block. The toolkit is AGPL; the references are not the
toolkit, and their terms are their own. Check them before you ship.
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict

import numpy as np

from . import library as _lib

__all__ = ["search", "acquire", "study", "brief", "known", "load",
           "Concept", "SOURCES"]

UA = "skarla-concept/1.0"
TIMEOUT = 25
MIN_PX = 200            # ignore thumbnails: they carry no texture statistics


# ---- searching --------------------------------------------------------------
def _openverse(term, n, licence, timeout):
    """Openverse: CC-licensed images, no API key, licence in the response."""
    q = {"q": term, "page_size": max(1, min(int(n) * 2, 60)),
         "mature": "false"}
    if licence == "commercial":
        q["license_type"] = "commercial"
    elif licence == "cc0":
        q["license"] = "cc0"
    url = "https://api.openverse.org/v1/images/?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        doc = json.load(r)
    out = []
    for it in doc.get("results", []):
        u = it.get("url")
        if not u:
            continue
        out.append({
            "url": u,
            "title": (it.get("title") or "")[:120],
            "creator": (it.get("creator") or "")[:80],
            "licence": "-".join(x for x in (it.get("license"),
                                            it.get("license_version")) if x),
            "licence_url": it.get("license_url") or "",
            "landing": it.get("foreign_landing_url") or "",
            "provider": it.get("provider") or "",
            "source": "openverse",
        })
    return out


def _wikimedia(term, n, licence, timeout):
    """Wikimedia Commons, as a second opinion when Openverse is thin."""
    q = {"action": "query", "format": "json", "generator": "search",
         "gsrnamespace": "6", "gsrsearch": f"filetype:bitmap {term}",
         "gsrlimit": str(max(1, min(int(n) * 2, 50))),
         "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": "1024"}
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        doc = json.load(r)
    out = []
    for p in (doc.get("query", {}).get("pages") or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        u = ii.get("thumburl") or ii.get("url")
        if not u:
            continue
        out.append({
            "url": u,
            "title": (p.get("title") or "")[:120],
            "creator": (meta.get("Artist", {}).get("value") or "")[:80],
            "licence": (meta.get("LicenseShortName", {}).get("value") or "")[:40],
            "licence_url": meta.get("LicenseUrl", {}).get("value") or "",
            "landing": ii.get("descriptionurl") or "",
            "provider": "wikimedia",
            "source": "wikimedia",
        })
    return out


SOURCES = {"openverse": _openverse, "wikimedia": _wikimedia}


def search(term, n=12, licence="commercial", source="openverse",
           timeout=TIMEOUT) -> list[dict]:
    """Find candidate reference images for a word. Downloads nothing.

    `source` is a key of `SOURCES`, or "any" to try each in turn and
    concatenate. Results carry licence and attribution so the decision to
    use one can be made before any bytes move.
    """
    names = list(SOURCES) if source == "any" else [source]
    out, seen = [], set()
    for nm in names:
        fn = SOURCES.get(nm)
        if fn is None:
            raise ValueError(f"unknown source {nm!r}; have {sorted(SOURCES)}")
        try:
            got = fn(term, n, licence, timeout)
        except Exception as e:                       # one source being down
            out.append({"error": f"{nm}: {type(e).__name__}: {e}"})
            continue
        for r in got:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            out.append(r)
    return [r for r in out if "error" not in r][:int(n) * 2] \
        or [r for r in out if "error" in r]


# ---- measuring --------------------------------------------------------------
def _luma(a):
    return (a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722
            if a.ndim == 3 else a)


def palette(images, k=6, seed=0, samples=20000):
    """Dominant colours and their weights: Lloyd's algorithm, seeded."""
    rng = np.random.default_rng(seed)
    px = []
    for a in images:
        f = np.asarray(a, np.float32).reshape(-1, 3)
        if len(f) > samples // max(1, len(images)):
            f = f[rng.choice(len(f), samples // max(1, len(images)), False)]
        px.append(f)
    X = np.concatenate(px, 0) if px else np.zeros((1, 3), np.float32)
    C = X[rng.choice(len(X), min(k, len(X)), replace=False)].copy()
    for _ in range(12):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = d.argmin(1)
        for i in range(len(C)):
            m = lab == i
            if m.any():
                C[i] = X[m].mean(0)
    # Re-assign against the *final* centroids: the labels left over from
    # the loop belong to the previous iteration's centres, so weighting by
    # them reports the sizes of clusters that no longer exist.
    lab = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2).argmin(1)
    w = np.bincount(lab, minlength=len(C)).astype(np.float64)
    w /= max(w.sum(), 1.0)
    order = np.argsort(-w)
    return [{"rgb": [round(float(v), 4) for v in C[i]],
             "hex": "#%02x%02x%02x" % tuple(
                 int(round(np.clip(v, 0, 1) * 255)) for v in C[i]),
             "weight": round(float(w[i]), 4)} for i in order]


def _saliency(a, size=64):
    """Spectral residual saliency (Hou & Zhang 2007). Cheap, no training."""
    from PIL import Image
    g = _luma(np.asarray(a, np.float32))
    im = Image.fromarray((np.clip(g, 0, 1) * 255).astype(np.uint8))
    s = np.asarray(im.resize((size, size), Image.BILINEAR), np.float32) / 255.0
    F = np.fft.fft2(s)
    amp, pha = np.abs(F), np.angle(F)
    la = np.log(np.maximum(amp, 1e-8))
    # mean filter the log spectrum; the residual is what is unusual here
    ker = np.ones((3, 3), np.float32) / 9.0
    pad = np.pad(la, 1, mode="edge")
    sm = sum(pad[i:i + size, j:j + size] * ker[i, j]
             for i in range(3) for j in range(3))
    sal = np.abs(np.fft.ifft2(np.exp((la - sm) + 1j * pha))) ** 2
    # a light blur so the box is driven by regions, not single bins
    pad = np.pad(sal, 2, mode="edge")
    sal = sum(pad[i:i + size, j:j + size]
              for i in range(5) for j in range(5)) / 25.0
    m = sal.max()
    return sal / m if m > 0 else sal


def subject_box(a, keep=0.88, trim=0.04):
    """Where the salient subject sits, as (x0, y0, x1, y1) in 0..1.

    Thresholded by *percentile*, not by mean-plus-sigma. A saliency map
    is heavily skewed -- a bright subject on a plain ground puts most of
    the mass in a long thin tail -- so mean + k*sigma sits below almost
    every pixel and the box degenerates to the whole frame. A percentile
    asks the question that was actually meant: where is the brightest
    eighth of the map.

    `trim` then discards that fraction of the surviving mass from each
    edge, so one stray hot pixel in a corner cannot stretch the box.
    """
    s = _saliency(a)
    t = float(np.quantile(s, keep))
    m = s >= t
    if not m.any():
        return (0.0, 0.0, 1.0, 1.0)
    n = s.shape[0]
    w = np.where(m, s, 0.0)
    cx, cy = w.sum(0), w.sum(1)

    def span(v):
        c = np.cumsum(v)
        tot = max(float(c[-1]), 1e-12)
        lo = int(np.searchsorted(c, tot * trim))
        hi = int(np.searchsorted(c, tot * (1.0 - trim)))
        return min(lo, n - 1) / n, min(hi + 1, n) / n

    x0, x1 = span(cx)
    y0, y1 = span(cy)
    return (float(x0), float(y0), float(x1), float(y1))


def _proportions(paths, min_conf=0.5):
    """Bone lengths as a fraction of stature, averaged over references.

    This is the structural half. Pose detection gives joint pixels; the
    ratios between bones are what survive differences of camera, crop and
    subject size, so those are what get kept. Stature is hip-to-head,
    which is measurable in far more photographs than a full standing
    height.
    """
    from . import puppet
    rows, used, ages = [], [], 0
    for p in paths:
        try:
            det = puppet.detect_pose(p)
        except Exception:
            continue
        for row in det:
            sk = puppet.Skeleton.from_row(row)
            if not sk.joints:
                continue
            hip = sk.xy("root")
            head = sk.xy("head") or sk.xy("neck_1")
            if hip is None or head is None:
                continue
            stature = float(np.hypot(head[0] - hip[0], head[1] - hip[1]))
            if stature < 20.0:                       # too small to measure
                continue
            rec = {}
            for bone, (a, b) in puppet.BONES.items():
                if sk.bone_conf(bone) < min_conf:
                    continue
                pa, pb = sk.xy(a), sk.xy(b)
                if pa is None or pb is None:
                    continue
                rec[bone] = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1])) / stature
            if rec:
                rows.append(rec)
                used.append(p)
    if not rows:
        return {}

    # Pool left with right, and take a high quantile rather than the
    # median. Both corrections follow from the same fact: these are
    # *projected* lengths. A limb swung toward the camera foreshortens,
    # and projection is a contraction -- it can shorten a bone but can
    # never lengthen one. So the short samples are the corrupted ones and
    # the long samples are the honest ones, which makes the median a
    # biased estimator and an upper quantile an almost unbiased one.
    # Measured on the first set this fixed a forearm that read 0.184 on
    # the right and 0.365 on the left; a real pair of forearms is the
    # same length, and the long reading was the true one.
    pooled: dict = {}
    for r in rows:
        for b, v in r.items():
            pooled.setdefault(b[2:] if b[:2] in ("l_", "r_") else b,
                              []).append(v)
    out = {}
    for b, vals in sorted(pooled.items()):
        v = np.asarray(vals, np.float64)
        if len(v) < 2:
            continue
        out[b] = {"ratio": round(float(np.quantile(v, 0.80)), 4),
                  "spread": round(float(v.std()), 4),
                  "median": round(float(np.median(v)), 4),
                  "n": int(len(v))}
    return {"unit": "bone length / hip-to-head stature",
            "estimator": "80th percentile of pooled left+right samples; "
                         "projection shortens, so long readings are the "
                         "honest ones",
            "poses": len(rows), "images": len(set(used)), "bones": out}


# ---- the concept ------------------------------------------------------------
@dataclass
class Concept:
    """What the toolkit now knows about one word."""
    name: str
    refs: list = field(default_factory=list)       # provenance per reference
    appearance: dict = field(default_factory=dict)
    layout: dict = field(default_factory=dict)
    proportions: dict = field(default_factory=dict)
    acquired: float = 0.0

    @property
    def tag(self) -> str:
        return f"concept:{self.name}"

    def credits(self) -> str:
        """The attribution block. Print it wherever the work is shown."""
        out = [f"References for {self.name!r}:"]
        for r in self.refs:
            bits = [r.get("title") or r.get("url", "")]
            if r.get("creator"):
                bits.append("by " + r["creator"])
            if r.get("licence"):
                bits.append("(" + r["licence"] + ")")
            if r.get("landing"):
                bits.append(r["landing"])
            out.append("  - " + " ".join(bits))
        return "\n".join(out)

    def brief(self) -> str:
        """Everything measured, as text for whoever is building the shot."""
        L = [f"CONCEPT: {self.name}",
             f"  learned from {len(self.refs)} reference image(s)"]
        a = self.appearance
        if a:
            L.append("  APPEARANCE")
            L.append("    palette: " + ", ".join(
                "%s %d%%" % (c["hex"], round(c["weight"] * 100))
                for c in a.get("palette", [])))
            for k in ("mean_luma", "contrast", "hf_ratio", "octave"):
                if k in a:
                    L.append(f"    {k}: {a[k]}")
            L.append("    -> tint toward the palette; apply spectrum.match to "
                     "the render so its roll-off matches these references.")
        if self.layout:
            b = self.layout
            L.append("  LAYOUT (where the subject sits, 0..1 of frame)")
            L.append("    box: x %s..%s   y %s..%s" % (
                b.get("x0"), b.get("x1"), b.get("y0"), b.get("y1")))
            L.append("    height fraction: %s   width fraction: %s" % (
                b.get("height_frac"), b.get("width_frac")))
            L.append("    -> place and scale the subject to match, then the "
                     "framing is right before anything is shaded.")
        p = self.proportions
        if p and p.get("bones"):
            L.append("  PROPORTION (%s, from %d pose(s) in %d image(s))" % (
                p.get("unit", ""), p.get("poses", 0), p.get("images", 0)))
            for b, v in sorted(p["bones"].items()):
                L.append("    %-11s %.3f  +/- %.3f  (n=%d)" % (
                    b, v["ratio"], v["spread"], v["n"]))
            L.append("    -> build the rig to these ratios; they are measured "
                     "from real bodies, not guessed.")
        elif self.refs:
            L.append("  PROPORTION: no body pose detected -- this concept has "
                     "no skeleton, or the references are not clear enough.")
        L.append("  LIMITS: this is appearance, layout and proportion. It "
                 "carries no semantics and no mesh.")
        return "\n".join(L)

    def __str__(self):
        return self.brief()


def _cache_path(lib, name):
    return os.path.join(lib.root, "concepts", f"{name}.json")


def load(term, lib=None) -> Concept | None:
    """The concept as previously learned, or None."""
    lib = _lib.Library() if lib is None else lib
    p = _cache_path(lib, _slug(term))
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return Concept(**json.load(f))


def known(lib=None) -> list[str]:
    """Every concept this library has already learned."""
    lib = _lib.Library() if lib is None else lib
    d = os.path.join(lib.root, "concepts")
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def _slug(term):
    return "".join(c if (c.isalnum() or c in "-_") else "-"
                   for c in str(term).strip().lower())[:60] or "concept"


def acquire(term, n=10, lib=None, licence="commercial", source="openverse",
            timeout=TIMEOUT, pose=True, refresh=False, min_px=MIN_PX) -> Concept:
    """Learn a word: search, download, measure, cache, return the brief.

    Already-learned concepts are returned from cache unless `refresh`.
    Downloads go through `library.fetch`, so every one of its protections
    applies -- the bytes are sniffed, the size is capped, the file lands
    in its own directory and is deleted if it does not index.
    """
    lib = _lib.Library() if lib is None else lib
    slug = _slug(term)
    if not refresh:
        got = load(slug, lib)
        if got is not None:
            return got

    found = search(term, n=n, licence=licence, source=source, timeout=timeout)
    if found and "error" in found[0]:
        raise RuntimeError(found[0]["error"])

    tag = f"concept:{slug}"
    refs, paths = [], []
    for cand in found:
        if len(paths) >= int(n):
            break
        try:
            r = lib.fetch(cand["url"], tags=(tag,), timeout=timeout,
                          licence=cand.get("licence", "unknown"),
                          credit=cand.get("creator", ""))
        except Exception:
            continue
        # Ask the file, not the index: `profile` records photographic
        # statistics and says nothing about pixel dimensions.
        try:
            from PIL import Image
            with Image.open(r.path) as im:
                w, h = im.size
        except Exception:
            continue
        if min(w, h) < min_px:
            continue
        refs.append({**cand, "path": r.path, "name": r.name,
                     "width": w, "height": h})
        paths.append(r.path)
    lib.save()
    if not paths:
        raise RuntimeError(f"found nothing usable for {term!r}")

    c = Concept(name=slug, refs=refs, acquired=time.time())
    _measure(c, paths, pose=pose)
    os.makedirs(os.path.join(lib.root, "concepts"), exist_ok=True)
    with open(_cache_path(lib, slug), "w") as f:
        json.dump(asdict(c), f, indent=2)
    return c


def _measure(c: Concept, paths, pose=True):
    from PIL import Image
    from . import nss, spectrum
    imgs = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
            if max(im.size) > 1024:
                im = im.resize((im.width * 1024 // max(im.size),
                                im.height * 1024 // max(im.size)),
                               Image.LANCZOS)
            imgs.append(np.asarray(im, np.float32) / 255.0)
        except Exception:
            continue
    if not imgs:
        return c

    c.appearance = {
        "palette": palette(imgs),
        "mean_luma": round(float(np.mean([_luma(a).mean() for a in imgs])), 4),
        "contrast": round(float(np.mean([_luma(a).std() for a in imgs])), 4),
        "hf_ratio": round(float(np.mean([nss.hf_ratio(a) for a in imgs])), 4),
        "octave": round(float(np.mean([spectrum.octave(a) for a in imgs])), 5),
    }
    boxes = np.array([subject_box(a) for a in imgs], np.float64)
    med = np.median(boxes, 0)
    c.layout = {
        "x0": round(float(med[0]), 3), "y0": round(float(med[1]), 3),
        "x1": round(float(med[2]), 3), "y1": round(float(med[3]), 3),
        "width_frac": round(float(med[2] - med[0]), 3),
        "height_frac": round(float(med[3] - med[1]), 3),
        "aspect": round(float(np.median([a.shape[1] / a.shape[0]
                                         for a in imgs])), 3),
    }
    if pose:
        try:
            c.proportions = _proportions(paths)
        except Exception:
            c.proportions = {}
    return c


def study(term, lib=None, pose=True) -> Concept:
    """Re-measure an already-downloaded concept without fetching again."""
    lib = _lib.Library() if lib is None else lib
    slug = _slug(term)
    c = load(slug, lib) or Concept(name=slug, acquired=time.time())
    paths = [r["path"] for r in c.refs if os.path.exists(r.get("path", ""))]
    if not paths:
        tag = f"concept:{slug}"
        paths = [r.path for r in lib.refs.values() if tag in r.tags]
    if not paths:
        raise RuntimeError(f"no downloaded references for {term!r}; "
                           f"call acquire() first")
    _measure(c, paths, pose=pose)
    os.makedirs(os.path.join(lib.root, "concepts"), exist_ok=True)
    with open(_cache_path(lib, slug), "w") as f:
        json.dump(asdict(c), f, indent=2)
    return c


def brief(term, lib=None, n=10, acquire_if_missing=True) -> str:
    """The one call worth remembering: what does this word look like?"""
    lib = _lib.Library() if lib is None else lib
    c = load(_slug(term), lib)
    if c is None:
        if not acquire_if_missing:
            return f"CONCEPT {term!r}: not learned yet. Call acquire()."
        c = acquire(term, n=n, lib=lib)
    return c.brief()
