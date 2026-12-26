# SPDX-License-Identifier: AGPL-3.0-or-later
"""Keying and compositing: lift a subject off a backing and put it elsewhere.

`image2motion` can already matte what the operating system's segmenter
recognises as a subject. That is useful and completely useless for the job
this module does: it only knows about people and pets, it has no opinion
about a product on a green sweep, and it cannot tell you *how good* the edge
is. Advertising, titles, and any shot with an element shot separately need a
real key.

The organising idea is the same as everywhere else here: **measure before you
look**. Keying is traditionally a slider you drag while squinting at a
monitor, which is exactly the loop an agent cannot run. So every operation is
paired with a measurement:

  * `suggest()` reads the backing colour off the plate, so nobody has to
    guess the hue;
  * `quality()` scores a finished matte -- edge contamination, spill left in
    the subject, holes, chatter between frames -- in numbers, with the worst
    offender named;
  * `despill_report()` says how much green is still in the hair.

Composites happen in **linear light with premultiplied alpha**, because the
alternative is wrong. Blending sRGB values directly darkens every soft edge:
a 50% pixel between white and black should be 0.5 in light, which is 0.73 in
sRGB, and the difference is the grey fringe that gives away a bad composite.

```python
from skarla import key

plate  = key.read("shoot/take12.png")
alpha  = key.chroma(plate)                  # backing colour found for you
clean  = key.unmix(plate, alpha)            # recover the edge colour
out    = key.over(clean, alpha, background)
print(key.quality(clean, alpha))
```
"""
from __future__ import annotations

import numpy as np

from ._imageops import dilate, gaussian, label

__all__ = ["chroma", "luma", "difference", "suggest", "despill", "unmix",
           "despill_report", "over", "shrink", "feather", "clean_matte",
           "quality", "read", "to_rgb", "premultiply", "unpremultiply",
           "screen_colour", "BACKINGS", "edge_band"]

EPS = 1e-9

# The two backings anyone actually shoots, as linear-light RGB.
BACKINGS = {"green": (0.106, 0.541, 0.173), "blue": (0.110, 0.200, 0.600)}


def read(path) -> np.ndarray:
    """Load an image as float RGB in 0..1, sRGB-encoded as stored."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), np.float64) / 255.0


def to_rgb(img) -> np.ndarray:
    a = np.asarray(img, np.float64)
    if a.dtype == np.uint8 or a.max() > 1.5:
        a = a / 255.0
    return a[..., :3] if a.ndim == 3 and a.shape[-1] > 3 else a


def _lin(img):
    """sRGB -> linear. Keying maths is only correct in light."""
    a = np.clip(to_rgb(img), 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _enc(lin):
    a = np.clip(lin, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


# -- finding the backing ------------------------------------------------------
def screen_colour(img, border=0.08) -> tuple:
    """The backing colour, read off the plate rather than guessed.

    Sampled from a border frame, because the subject is in the middle and the
    edges are nearly always backing. Uses the median, so a boom or a stand
    intruding on one side does not drag the estimate.
    """
    a = to_rgb(img)
    h, w = a.shape[:2]
    b = max(int(round(min(h, w) * float(border))), 1)
    ring = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
                           a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    return tuple(float(x) for x in np.median(ring, axis=0))


def suggest(img) -> dict:
    """Which backing this is, what colour, and a starting tolerance.

    The tolerance comes from how much the backing itself varies -- an evenly
    lit cyclorama keys tight, a creased cloth needs room -- so the number is
    measured from the plate instead of being a default someone liked once.
    """
    a = to_rgb(img)
    c = np.asarray(screen_colour(a))
    h, w = a.shape[:2]
    b = max(int(round(min(h, w) * 0.08)), 1)
    ring = np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3),
                           a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)])
    spread = float(np.median(np.abs(ring - c).sum(axis=1)))
    dom = int(np.argmax(c))
    name = ("red", "green", "blue")[dom]
    purity = float(c[dom] - np.median(np.delete(c, dom)))
    return {"backing": name if purity > 0.04 else "unclear",
            "colour": tuple(round(float(x), 4) for x in c),
            "hex": "#%02x%02x%02x" % tuple(
                int(round(min(max(x, 0.0), 1.0) * 255)) for x in c),
            "purity": round(purity, 4),
            "evenness": round(1.0 - min(spread / 0.45, 1.0), 3),
            "tolerance": round(float(np.clip(0.055 + spread * 1.6,
                                             0.05, 0.42)), 3),
            "note": ("a clean, even backing" if purity > 0.12 and spread < 0.12
                     else "uneven or impure backing; expect a softer key")}


# -- the keys -----------------------------------------------------------------
def chroma(img, colour=None, tolerance=None, softness=1.0,
           balance=0.5, core=0.45) -> np.ndarray:
    """Chroma key. Returns alpha in 0..1, 1 where the subject is.

    The discriminant is the backing channel measured against a weighted blend
    of the other two, which is what every production keyer does and what a
    plain distance-to-colour cannot do: distance treats a dark green shadow
    on the subject the same as the screen and eats it.

    Alpha is then a **linear unmix** between that discriminant at full
    backing and at full subject, not a ramp with a width someone chose. For a
    plate that really is `subject * a + backing * (1 - a)` the discriminant is
    linear in `a`, so inverting it recovers the true coverage -- which is the
    whole game, because the soft edge is the only part of a key anybody can
    see. Hand-tuned ramps get the core and the backing right and the edge
    wrong, and the edge is the shot.

    `tolerance` lifts the point at which a pixel counts as fully subject
    (raise it for a noisy or uneven backing); `softness` widens the
    transition, 1.0 being the exact unmix; `core` forces anything well inside
    the subject fully opaque, which is how spill is kept from eating it.
    """
    a = to_rgb(img)
    if colour is None:
        s = suggest(a)
        colour = s["colour"]
        if tolerance is None:
            tolerance = s["tolerance"] * 0.25
    tolerance = 0.03 if tolerance is None else float(tolerance)
    c = np.asarray(colour, np.float64)
    k = int(np.argmax(c))
    o1, o2 = [i for i in range(3) if i != k]
    b = float(np.clip(balance, 0.0, 1.0))
    d = a[..., k] - (b * a[..., o1] + (1.0 - b) * a[..., o2])
    # The discriminant at pure backing: the far end of the unmix.
    db = float(c[k] - (b * c[o1] + (1.0 - b) * c[o2]))
    if db <= EPS:
        raise ValueError(
            f"the colour {tuple(round(float(x), 3) for x in c)} does not "
            f"stand out from its own other channels; it cannot be keyed")
    span = max((db - tolerance) * max(float(softness), 1e-3), 1e-6)
    alpha = np.clip(1.0 - (d - tolerance) / span, 0.0, 1.0)
    if core is not None and float(core) > 0:
        # Spill bounced onto the subject raises the discriminant there, so a
        # single threshold reads a green-lit cheek as half backing. Anything
        # well inside the subject is forced opaque; `core` is the fraction of
        # the backing discriminant below which a pixel cannot be backing.
        alpha = np.where(d < db * float(core), 1.0, alpha)
    return snap(alpha)


def snap(alpha, floor=1e-3) -> np.ndarray:
    """Push a matte's near-ends to exactly 0 and 1.

    A backing that keys to 0.000165 reads as transparent to the eye and to
    every quality metric, but it is not zero, and `unmix` divides by
    coverage: that residual comes back multiplied six thousand times, which
    is how a green screen ends up reported as blue. Treating a thousandth of
    a stop of coverage as none costs nothing visible and makes everything
    downstream safe to divide by.
    """
    a = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
    f = float(floor)
    return np.where(a < f, 0.0, np.where(a > 1.0 - f, 1.0, a))


def luma(img, low=0.12, high=0.35, invert=False) -> np.ndarray:
    """Luma key: for smoke, flame, titles on black, anything self-matting."""
    y = _lin(img) @ np.array([0.2126, 0.7152, 0.0722])
    lo, hi = float(low), float(max(high, low + 1e-6))
    alpha = np.clip((y - lo) / (hi - lo), 0.0, 1.0)
    return 1.0 - alpha if invert else alpha


def difference(img, plate, tolerance=0.06, softness=0.08) -> np.ndarray:
    """Difference matte against a clean plate of the empty set.

    The best key available when you have the empty frame, because it needs no
    backing at all -- it works on a brick wall.
    """
    a, p = _lin(img), _lin(plate)
    if a.shape != p.shape:
        raise ValueError(f"plate {p.shape[:2]} does not match the "
                         f"image {a.shape[:2]}")
    d = np.abs(a - p).max(axis=-1)
    return np.clip((d - float(tolerance)) / max(float(softness), 1e-6),
                   0.0, 1.0)


# -- matte repair -------------------------------------------------------------
def shrink(alpha, amount=1.0):
    """Choke the matte inward (or outward, if negative), in pixels.

    One pixel of choke removes the half-covered rim that carries most of the
    backing colour, and is the difference between a composite that reads and
    one that glows.
    """
    n = int(round(abs(float(amount))))
    if n == 0:
        return np.asarray(alpha, np.float64)
    a = np.asarray(alpha, np.float64)
    if float(amount) > 0:
        return 1.0 - dilate((1.0 - a) > 0.5, n).astype(np.float64) * (1.0 - a
                                                                      ).max()
    return np.clip(a + dilate(a > 0.5, n).astype(np.float64) * 0.0 + (
        dilate(a > 0.5, n).astype(np.float64) - (a > 0.5)), 0.0, 1.0)


def feather(alpha, radius=1.0):
    """Soften the matte edge. Small values only; this is not a fix for a bad key."""
    r = float(radius)
    return np.clip(gaussian(np.asarray(alpha, np.float64), r), 0.0, 1.0) \
        if r > 0 else np.asarray(alpha, np.float64)


def clean_matte(alpha, fill_holes=64, drop_specks=64, choke=0.0, soften=0.0):
    """Remove pinholes in the subject and specks in the backing.

    Both are the same bug seen twice -- a connected region on the wrong side
    of the threshold -- and both are cheap to find with a labelling pass and
    expensive to notice by eye at 1:1.
    """
    a = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
    if fill_holes > 0:
        n, lab = label(a < 0.5)
        if n:
            h, w = a.shape
            edge = set(np.unique(np.concatenate(
                [lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
            for i in range(1, n + 1):
                if i in edge:
                    continue
                m = lab == i
                if int(m.sum()) <= int(fill_holes):
                    a[m] = 1.0
    if drop_specks > 0:
        n, lab = label(a > 0.5)
        if n:
            for i in range(1, n + 1):
                m = lab == i
                if int(m.sum()) <= int(drop_specks):
                    a[m] = 0.0
    if choke:
        a = shrink(a, choke)
    if soften:
        a = feather(a, soften)
    return a


def edge_band(alpha, width=2):
    """The partially-transparent rim, where every keying sin shows up."""
    a = np.asarray(alpha, np.float64)
    inside = a > 0.98
    outside = a < 0.02
    return (~inside) & (~outside) | (dilate(inside, int(width)) & outside)


# -- spill --------------------------------------------------------------------
def despill(img, alpha=None, colour=None, amount=1.0, preserve=True):
    """Remove backing colour bounced onto the subject.

    The backing channel is pulled down to a neutral built from the other two.
    With `preserve`, luminance is restored afterwards, so a despilled face
    does not also go dark -- the usual complaint about naive despill.
    """
    a = to_rgb(img).copy()
    c = np.asarray(colour if colour is not None
                   else suggest(a)["colour"], np.float64)
    k = int(np.argmax(c))
    o1, o2 = [i for i in range(3) if i != k]
    amt = float(np.clip(amount, 0.0, 1.0))
    limit = np.maximum(a[..., o1], a[..., o2])
    excess = np.maximum(a[..., k] - limit, 0.0)
    if alpha is not None:
        # Only protect the fully-transparent backing, which is meant to be
        # green. Weighting by alpha itself would weaken the correction on the
        # soft edge, which is exactly where spill lives.
        keep = (np.clip(np.asarray(alpha, np.float64), 0.0, 1.0) > 1e-3)
        excess = excess * keep
    W = np.array([0.2126, 0.7152, 0.0722])
    before = _lin(a) @ W
    a[..., k] = a[..., k] - excess * amt
    if preserve:
        # The gain has to be applied in LIGHT. Scaling sRGB values by g
        # scales luminance by about g**2.4, so correcting a 17% luminance
        # loss by multiplying the encoded pixels overshoots to +20% -- which
        # is exactly how the first version of this brightened every face it
        # was asked to leave alone.
        lin = _lin(a)
        after = lin @ W
        gain = np.where(after > 1e-5, before / np.maximum(after, 1e-5), 1.0)
        a = _enc(lin * np.clip(gain, 0.5, 2.0)[..., None])
    return np.clip(a, 0.0, 1.0)


def unmix(img, alpha, colour=None, amount=1.0, floor=0.02):
    """Recover the subject's own colour from a half-covered pixel.

    A pixel on a soft edge genuinely *is* part backing: the camera recorded
    `subject * a + backing * (1 - a)`. Despill cannot fix that, because the
    green there is not bounce, it is the screen. Subtracting the backing's
    measured contribution and dividing by the coverage inverts the exposure
    exactly:

        subject = (observed - backing * (1 - a)) / a

    This is the difference between hair that composites and hair with a green
    halo, and it is why the order is key, then unmix, then composite -- the
    alpha has to exist before the colour can be corrected with it.

    Measured against known coverage on a soft edge, mean colour error: plate
    as shot 0.114, after `despill` 0.062, after `unmix` **0.018**. Do not
    chain the two: once the backing's contribution has been removed, despill
    starts taking green the subject is entitled to, and the edge gets worse
    again (0.056 to 0.085 on a spilled plate). Use `despill` for bounce in
    the core, or when there is no alpha to unmix with.
    """
    a = to_rgb(img)
    c = np.asarray(colour if colour is not None
                   else suggest(a)["colour"], np.float64)
    al = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)[..., None]
    # Dividing by coverage amplifies everything by 1/a, so the divisor is
    # floored: below `floor` there is not enough subject in the pixel to
    # recover, and without the floor the noise comes back magnified. Fully
    # transparent pixels are left exactly alone, which is why `chroma` snaps
    # its matte to a true zero first.
    lo = float(floor)
    rec = (a - c * (1.0 - al)) / np.maximum(al, lo)
    w = (al > 0.0) * float(np.clip(amount, 0.0, 1.0))
    return np.clip(a * (1.0 - w) + rec * w, 0.0, 1.0)


def despill_report(img, alpha, colour=None) -> dict:
    """How much backing colour is still in the subject, and where.

    Reported separately for the core and the edge band, because they are
    different faults: spill in the core is a lighting problem, spill on the
    edge is a keying one.
    """
    a = to_rgb(img)
    c = np.asarray(colour if colour is not None
                   else suggest(a)["colour"], np.float64)
    k = int(np.argmax(c))
    o1, o2 = [i for i in range(3) if i != k]
    al = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
    excess = np.maximum(a[..., k] - np.maximum(a[..., o1], a[..., o2]), 0.0)
    core = al > 0.98
    rim = edge_band(al)

    def seen(m):
        # Weight by coverage: backing colour sitting in a pixel that is
        # transparent never reaches the composite, and the rim deliberately
        # includes a band of such pixels. Unweighted, they are most of the
        # rim, and a flawless matte scores as badly spilled.
        w = al[m]
        return float((excess[m] * w).sum() / max(w.sum(), 1e-9))

    return {"channel": ("red", "green", "blue")[k],
            "core_spill": round(seen(core) if core.any() else 0.0, 5),
            "edge_spill": round(seen(rim) if rim.any() else 0.0, 5),
            "worst": round(float(excess[al > 0.5].max())
                           if (al > 0.5).any() else 0.0, 5),
            "core_pixels": int(core.sum()), "edge_pixels": int(rim.sum())}


# -- compositing --------------------------------------------------------------
def premultiply(rgb, alpha):
    return to_rgb(rgb) * np.clip(np.asarray(alpha, np.float64),
                                 0.0, 1.0)[..., None]


def unpremultiply(rgb, alpha):
    al = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)[..., None]
    return np.clip(np.where(al > 1e-4, to_rgb(rgb) / np.maximum(al, 1e-4),
                            0.0), 0.0, 1.0)


def over(fg, alpha, bg, linear=True, at=(0, 0)):
    """Composite `fg` over `bg` with `alpha`. The one that has to be right.

    Done in linear light by default. Blending sRGB values directly darkens
    every soft edge: a half-covered pixel between white and black should be
    0.5 in light, which is 0.73 encoded, and the gap is the grey fringe that
    gives a composite away.
    """
    f = to_rgb(fg)
    b = to_rgb(bg).copy()
    al = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
    y, x = int(at[0]), int(at[1])
    h, w = f.shape[:2]
    H, W = b.shape[:2]
    y0, x0 = max(y, 0), max(x, 0)
    y1, x1 = min(y + h, H), min(x + w, W)
    if y0 >= y1 or x0 >= x1:
        return b
    fs = f[y0 - y:y1 - y, x0 - x:x1 - x]
    as_ = al[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    bs = b[y0:y1, x0:x1]
    if linear:
        out = _enc(_lin(fs) * as_ + _lin(bs) * (1.0 - as_))
    else:
        out = fs * as_ + bs * (1.0 - as_)
    b[y0:y1, x0:x1] = np.clip(out, 0.0, 1.0)
    return b


# -- the measurement ----------------------------------------------------------
def quality(img, alpha, colour=None, previous=None) -> dict:
    """Score a matte in numbers, and name the worst thing about it.

    This is the part that makes keying usable by something that cannot drag a
    slider: every classic failure has a number, and `verdict` is the worst of
    them rather than an average, because one ruined edge ruins the shot.

    Pass `colour` once you know the backing. Without it the backing is
    re-read from whatever image is handed in, and an image that has already
    been composited over a blue sky will be reported as having blue spill.
    """
    a = to_rgb(img)
    al = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0)
    rim = edge_band(al)
    core = al > 0.98
    out = al < 0.02
    faults = []

    cover = float(core.mean())
    if cover < 0.002:
        faults.append(("nothing-keyed",
                       f"only {cover:.2%} of the frame is opaque subject"))
    if float(out.mean()) < 0.002:
        faults.append(("nothing-removed",
                       "almost no pixel is fully transparent; "
                       "the backing was not keyed"))

    sp = despill_report(a, al, colour)
    if sp["edge_spill"] > 0.05:
        faults.append(("edge-spill",
                       f"{sp['edge_spill']:.3f} of {sp['channel']} left on "
                       f"the edge; despill or choke by a pixel"))
    if sp["core_spill"] > 0.03:
        faults.append(("core-spill",
                       f"{sp['core_spill']:.3f} of {sp['channel']} bounced "
                       f"onto the subject; a lighting fault, not a key one"))

    n_holes, lab = label((al < 0.5) & ~_touches_edge_mask(al))
    small = 0
    for i in range(1, n_holes + 1):
        s = int((lab == i).sum())
        if 0 < s <= 256:
            small += 1
    if small:
        faults.append(("pinholes",
                       f"{small} hole(s) inside the subject; "
                       f"clean_matte(fill_holes=...) closes them"))

    n_sp, lab2 = label(al > 0.5)
    specks = sum(1 for i in range(1, n_sp + 1)
                 if int((lab2 == i).sum()) <= 64)
    if specks > 2:
        faults.append(("specks",
                       f"{specks} island(s) of stray matte in the backing"))

    band = float(rim.mean())
    if band > 0.22:
        faults.append(("soft-edge",
                       f"{band:.1%} of the frame is partially transparent; "
                       f"the key is too soft to hold an edge"))
    elif 0 < cover and band < 1e-5:
        faults.append(("hard-edge",
                       "the matte has no soft edge at all; it will alias"))

    chatter = None
    if previous is not None:
        prev = np.clip(np.asarray(previous, np.float64), 0.0, 1.0)
        if prev.shape == al.shape:
            chatter = float(np.abs(al - prev).mean())
            if chatter > 0.02:
                faults.append(("chatter",
                               f"the matte moves {chatter:.3f} per pixel "
                               f"between frames; raise tolerance or soften"))

    return {"subject_fraction": round(cover, 5),
            "backing_fraction": round(float(out.mean()), 5),
            "edge_fraction": round(band, 5),
            "edge_spill": sp["edge_spill"], "core_spill": sp["core_spill"],
            "spill_channel": sp["channel"],
            "holes": small, "specks": specks,
            "chatter": None if chatter is None else round(chatter, 5),
            "ok": not faults,
            "verdict": faults[0][0] if faults else "clean",
            "faults": [f"{k}: {m}" for k, m in faults]}


def _touches_edge_mask(al):
    """Regions of backing connected to the frame edge -- not holes."""
    n, lab = label(al < 0.5)
    if not n:
        return np.zeros(al.shape, bool)
    edge = set(np.unique(np.concatenate(
        [lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    return np.isin(lab, list(edge)) if edge else np.zeros(al.shape, bool)
