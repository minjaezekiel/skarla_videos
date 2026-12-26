# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make a render look photographed, by measuring what photographs do.

A render looks synthetic for reasons that are entirely measurable. Real
footage is never perfectly sharp, never perfectly clean, never reaches pure
black or pure white, rolls its highlights off instead of clipping them, has
more noise in colour than in brightness, and darkens slightly toward the
corners. A renderer does none of that unless told to, and the result reads as
"CG" long before anyone can say which part is wrong.

So the gap between a render and a photograph is a set of statistics, and
statistics can be matched. This module measures them, scores how
camera-like a frame is, and -- the useful part -- **fits the post-processing
chain** so a render's statistics land on a real reference's. The fitting is
the solver from `solve.py` pointed at grade, tone, grain, vignette and
aberration parameters instead of at scene geometry.

    from skarla import realism

    print(realism.measure(frame))              # the signature, as numbers
    print(realism.score(frame))                # 0..1, how photographed it looks
    fit = realism.match(frames, "plate.png")   # find the grade that gets there
    better = [realism.apply(f, fit.params) for f in frames]

Nothing here invents detail. Every operation is arithmetic on pixels that are
already there, which is the whole point: it is cheap, repeatable, and you can
read the parameters it chose and edit them by hand.

## What this is not

It cannot make a wrong image right. If the geometry is wrong, the lighting is
implausible, or the material is flat, no grade fixes that -- and `score` will
still go up, because it is measuring photographic *statistics* and not
whether the picture makes sense. Use it to close the last gap on an image
that is already correct, and use `critic.py` to find out whether it is.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import post

__all__ = ["measure", "score", "distance", "apply", "match", "Match",
           "SPACE", "CAMERA", "filmstrip"]


def _arr(x) -> np.ndarray:
    if isinstance(x, str):
        from PIL import Image
        x = Image.open(x)
    a = np.asarray(x.convert("RGB") if hasattr(x, "convert") else x, np.float64)
    return a / 255.0 if a.max() > 1.5 else a


def _lum(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def _hp(ch: np.ndarray) -> np.ndarray:
    """High-frequency residual: what is left after a 3x3 box blur."""
    p = np.pad(ch, 1, mode="edge")
    box = sum(p[i:i + ch.shape[0], j:j + ch.shape[1]]
              for i in range(3) for j in range(3)) / 9.0
    return ch - box


# ---- the signature -------------------------------------------------------------
def measure(frame) -> dict:
    """The statistics that separate a photograph from a render.

    Each one is a thing cameras do and renderers do not, expressed so that a
    bigger number always means "more like a photograph" except where noted.
    """
    a = _arr(frame)
    y = _lum(a)
    h, w = y.shape

    # Cameras rarely reach the rails. A render clips to them constantly.
    black = float(np.percentile(y, 0.5))
    white = float(np.percentile(y, 99.5))
    clipped = float(((a <= 0.002).all(-1) | (a >= 0.998).all(-1)).mean())

    # Highlight rolloff: how much of the top stop is compressed rather than
    # flat. A hard clip piles pixels up against 1.0; film and sensors do not.
    top = y[y > 0.75]
    rolloff = float(1.0 - (top >= 0.995).mean()) if top.size > 32 else 1.0

    # Noise. Real sensors have it, and they have more of it in chroma than in
    # luma, which is one of the most reliable tells of all.
    hp_y = _hp(y)
    noise_y = float(np.median(np.abs(hp_y)) * 1.4826)
    cb = a[..., 2] - y
    cr = a[..., 0] - y
    noise_c = float((np.median(np.abs(_hp(cb))) + np.median(np.abs(_hp(cr))))
                    * 0.5 * 1.4826)
    chroma_ratio = float(noise_c / max(noise_y, 1e-6))

    # Lenses are never perfectly sharp. The share of energy in the top
    # frequencies is far higher in a synthetic edge than an optical one.
    gx = np.diff(y, axis=1)
    gy = np.diff(y, axis=0)
    grad = float(np.sqrt((gx ** 2).mean() + (gy ** 2).mean()))
    acutance = float(np.abs(hp_y).mean() / max(grad, 1e-9))

    # Corners are darker than the centre in every real lens.
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    inner, outer = r < 0.4, r > 0.9
    vign = float(1.0 - (y[outer].mean() / max(y[inner].mean(), 1e-6))) \
        if outer.any() and inner.any() else 0.0

    # Colour fringing at high-contrast edges.
    ca = float(np.abs(_hp(a[..., 0]) - _hp(a[..., 2])).mean() / max(grad, 1e-9))

    return {
        "black_point": black, "white_point": white, "clipped": clipped,
        "highlight_rolloff": rolloff, "noise_luma": noise_y,
        "noise_chroma_ratio": chroma_ratio, "acutance": acutance,
        "vignette": vign, "chroma_fringe": ca,
        "contrast": float(np.percentile(y, 95) - np.percentile(y, 5)),
        "saturation": float(np.abs(a - y[..., None]).mean()),
        "mid_grey": float(np.median(y)),
    }


# Typical values measured off photographed footage. These are the target a
# frame is scored against when no reference is supplied -- a rough centre of
# the range, not a law.
CAMERA = {
    "clipped": 0.002, "highlight_rolloff": 0.96, "noise_luma": 0.006,
    "noise_chroma_ratio": 1.45, "acutance": 0.42, "vignette": 0.12,
    "chroma_fringe": 0.02, "black_point": 0.02, "white_point": 0.95,
}
# How much each one matters, and the spread over which it is judged.
_TOL = {
    "clipped": 0.01, "highlight_rolloff": 0.06, "noise_luma": 0.006,
    "noise_chroma_ratio": 0.9, "acutance": 0.25, "vignette": 0.10,
    "chroma_fringe": 0.02, "black_point": 0.03, "white_point": 0.05,
}


def distance(frame, reference=None, target=None, tolerance=None) -> dict:
    """Per-statistic distance from a reference frame, a target, or camera norms.

    `target` is a dict of statistic means -- what `library.Library.target`
    returns -- so a grade can be aimed at the central tendency of references
    you chose rather than at the constants in this file. Pass `tolerance`
    alongside it (`library.tolerance`) to judge each statistic against the
    spread real examples of that style actually show, which is a far better
    yardstick than a number somebody typed here.
    """
    got = measure(frame)
    if target is not None:
        want = dict(target)
    elif reference is not None:
        want = measure(reference)
    else:
        want = dict(CAMERA)
    tol = dict(_TOL)
    if tolerance:
        tol.update({k: max(float(v), 1e-4) for k, v in tolerance.items()})
    keys = [k for k in want if k in got and k in tol]
    return {k: abs(got[k] - want[k]) / tol[k] for k in keys}


def score(frame, reference=None, target=None, tolerance=None) -> float:
    """How photographed a frame looks, 0 to 1.

    This measures photographic *statistics*, not whether the picture is any
    good. A nonsensical image with film grain and a rolled-off highlight
    scores well. Pair it with `critic.review` for the other half.
    """
    d = distance(frame, reference, target, tolerance)
    if not d:
        return float("nan")
    return float(np.exp(-np.mean(list(d.values()))))


# ---- the fix ----------------------------------------------------------------
#: The parameters that leave a frame alone. `apply(frame, IDENTITY)` is a
#: no-op to within 1e-6 -- only the sRGB decode/encode round trip -- and it
#: is the candidate `match` measures everything else against.
IDENTITY = {
    "exposure": 0.0, "lift": 0.0, "gamma": 1.0, "gain": 1.0,
    "saturation": 1.0, "warmth": 0.0, "grain": 0.0, "vignette": 0.0,
    "aberration": 0.0, "softness": 0.0, "tone": 0.0,
}

#: Parameters `match` is allowed to move, and the range of each.
SPACE = {
    "exposure": (-1.2, 1.2),
    "lift": (-0.06, 0.10),
    "gamma": (0.72, 1.40),
    "gain": (0.70, 1.30),
    "saturation": (0.55, 1.45),
    "warmth": (-0.10, 0.10),
    "grain": (0.0, 0.035),
    "vignette": (0.0, 0.34),
    "aberration": (0.0, 2.4),
    "softness": (0.0, 1.3),
    "tone": (0.0, 1.0),
}


def apply(frame, p: dict, seed: int = 0) -> np.ndarray:
    """Run the post chain with the given parameters. Pure arithmetic.

    The order is the order a camera imposes it: optics first (softness,
    aberration, vignette), then the sensor's response (exposure, tone), then
    the grade, then grain last because it is added after everything else in
    any real pipeline.
    """
    a = _arr(frame).copy()
    g = dict(SPACE.keys() and {k: float(p.get(k, 0.0)) for k in SPACE})
    for k, d in (("gamma", 1.0), ("gain", 1.0), ("saturation", 1.0)):
        if k not in p:
            g[k] = d

    if g["softness"] > 1e-3:
        from ._imageops import gaussian
        a = np.dstack([gaussian(a[..., c], g["softness"]) for c in range(3)])
    if g["aberration"] > 1e-3:
        a = post.chromatic_aberration(a, amount=g["aberration"])
    if g["vignette"] > 1e-3:
        a = post.vignette(a, amount=g["vignette"])

    lin = post.srgb_decode(np.clip(a, 0.0, 1.0))
    lin = post.exposure(lin, g["exposure"])
    if g["tone"] > 1e-3:
        mapped = post.tonemap(lin, "aces")
        enc = post.srgb_encode(lin) * (1.0 - g["tone"]) + mapped * g["tone"]
    else:
        enc = post.srgb_encode(lin)

    warm = np.array([1.0 + g["warmth"], 1.0, 1.0 - g["warmth"]])
    enc = post.grade(np.clip(enc, 0.0, 1.0),
                     lift=(g["lift"],) * 3,
                     gamma=tuple(np.full(3, g["gamma"])),
                     gain=tuple(np.clip(g["gain"] * warm, 0.05, 4.0)),
                     saturation=g["saturation"])
    if g["grain"] > 1e-4:
        enc = post.grain(enc, amount=g["grain"], seed=seed, mono=False)
    return np.clip(enc, 0.0, 1.0)


@dataclass
class Match:
    params: dict
    score_before: float
    score_after: float
    evaluations: int
    seconds: float

    def __str__(self):
        return (f"realism {self.score_before:.3f} -> {self.score_after:.3f} "
                f"in {self.evaluations} evaluations, {self.seconds:.1f}s")


def match(frame, reference=None, budget: int = 240, seed: int = 0,
          method: str = "pattern", fidelity: float = 1.4,
          target=None, tolerance=None) -> Match:
    """Find the post-chain parameters that make a frame's statistics match.

    This is `solve.fit` pointed at a grade rather than at geometry. The
    objective is the statistical distance from the reference, so the search is
    optimising the same number `score` reports -- which means the improvement
    it claims is the improvement you get, and there is no separate metric to
    be gamed.

    Each evaluation is one pass of the post chain over one frame, not a
    re-render of the scene, so this costs seconds rather than minutes.

    `fidelity` is what stops the cure being worse than the disease. Matching
    camera statistics alone, the search is free to repaint the scene to reach
    them -- the first version of this function took a blue-grey render and
    returned a washed-out cream one that scored twice as well and looked far
    worse, because nothing in the objective said the picture had to survive.
    The fidelity term charges for departing from the original's colour and
    contrast, so the grade fixes clipped highlights and missing grain without
    deciding the scene is a different colour. Raise it to stay closer to the
    original, lower it to let the grade move further.

    **`IDENTITY` is always one of the candidates, so the search cannot
    return a grade worse than doing nothing.** It did before. The search
    begins from the middle of `SPACE`, which is itself a heavy grade --
    vignette 0.17, softness 0.65, aberration 1.2 -- and identity was never
    evaluated, so on a frame that *already* matched its reference the result
    was whatever least-bad point the walk reached from there: measured 1.0000
    -> 0.6007 at budget 60 and 1.0000 -> 0.8500 at budget 240, a perfect
    frame made substantially worse by being matched to itself.

    Identity is compared at the end rather than used as the starting point,
    and that is deliberate. Starting there freezes the search: both penalty
    terms are measured against the original and are zero at identity, so the
    first step in any direction is charged the full fidelity cost before it
    has bought any improvement, and the walk never leaves. Measured on a
    frame that genuinely needed a grade, starting from identity scored 0.1930
    -- unchanged, the search found nothing -- where starting from the middle
    reached 0.4093 on the same budget. So the midpoint start stays, and
    identity is added as the candidate it should always have been.
    """
    import time

    from . import solve

    base = _arr(frame)
    ref = _arr(reference) if reference is not None else None
    t0 = time.time()
    before = score(base, ref, target, tolerance)

    calls = {"n": 0}

    def render(p):
        calls["n"] += 1
        return apply(base, p, seed=seed)

    base_y = _lum(base)
    base_mean = base.mean(axis=(0, 1))
    base_contrast = float(np.percentile(base_y, 95) - np.percentile(base_y, 5))

    def loss(img):
        stat = float(np.mean(list(distance(img, ref, target, tolerance).values())))
        if fidelity <= 0:
            return stat
        y = _lum(img)
        drift = float(np.abs(img.mean(axis=(0, 1)) - base_mean).mean()) / 0.05
        lost = abs(float(np.percentile(y, 95) - np.percentile(y, 5))
                   - base_contrast) / 0.12
        return stat + fidelity * (drift + lost)

    # A plain objective, so no blur ladder: the statistics are already global
    # summaries and nothing is gained by computing them on a blurred copy.
    r = solve.fit(render, SPACE, objective=loss, budget=int(budget),
                  method=method, seed=seed,
                  start={k: (lo + hi) / 2 for k, (lo, hi) in SPACE.items()})

    # Doing nothing is a candidate, and it is the one everything else has to
    # beat. Compared on `loss`, not on `score`, so the fidelity term still
    # applies: a grade that reached better statistics by repainting the
    # picture should not win here either, and comparing on the objective the
    # search was given is the only consistent way to say so.
    params = r.params
    out = apply(base, params, seed=seed)
    flat = apply(base, IDENTITY, seed=seed)
    if loss(flat) < loss(out):
        params, out = dict(IDENTITY), flat
    return Match(params=params, score_before=before,
                 score_after=score(out, ref, target, tolerance),
                 evaluations=calls["n"] + 2,
                 seconds=time.time() - t0)


# ---- seeing the whole shot at once -----------------------------------------------
#: Short names so a caption fits under its own frame.
_SHORT = {"clipped": "clip", "highlight_rolloff": "rolloff",
          "noise_luma": "noise", "noise_chroma_ratio": "chroma",
          "acutance": "sharp", "vignette": "vign",
          "chroma_fringe": "fringe", "black_point": "black",
          "white_point": "white"}


def filmstrip(frames, cols: int = 4, scale: float = 1.0, reference=None,
              annotate: bool = True, bg="#15181f", fg="#9aa4b2",
              target=None, tolerance=None):
    """Every frame as one image, each labelled with its own measurements.

    An agent that wants to judge a shot can look at one picture instead of
    forty, and the numbers it needs are printed beside each frame rather than
    having to be guessed from the pixels. One vision call, the whole shot, and
    the measurements already done.

    The per-frame label carries the realism score and whichever statistic is
    furthest from the target, which is the one worth acting on.
    """
    from PIL import Image, ImageDraw

    from .canvas import load_font

    imgs = [Image.fromarray((_arr(f) * 255 + 0.5).astype(np.uint8), "RGB")
            for f in frames]
    if scale != 1.0:
        imgs = [im.resize((max(int(im.width * scale), 1),
                           max(int(im.height * scale), 1)), Image.LANCZOS)
                for im in imgs]
    tw, th = imgs[0].size
    bar = 26 if annotate else 0
    cols = max(1, min(int(cols), len(imgs)))
    rows = (len(imgs) + cols - 1) // cols
    pad = 6
    W = cols * tw + (cols + 1) * pad
    H = rows * (th + bar) + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(sheet)
    try:
        font = load_font(12)
    except Exception:
        font = None

    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = pad + r * (th + bar + pad)
        sheet.paste(im, (x, y))
        if not annotate:
            continue
        dist = distance(frames[i], reference, target, tolerance)
        if not dist:
            continue
        worst = max(dist, key=dist.get)
        s = score(frames[i], reference, target, tolerance)
        label = f"{i:02d} r{s:.2f} {_SHORT.get(worst, worst)} {dist[worst]:.0f}x"
        # Trim to the cell. An untrimmed label runs straight into the next
        # frame's, and a contact sheet whose captions overlap is worse than
        # one with no captions at all.
        try:
            while label and d.textlength(label, font=font) > tw - 4:
                label = label[:-1]
        except Exception:
            label = label[:max(int(tw / 6.5), 4)]
        d.text((x + 2, y + th + 5), label, fill=fg, font=font)
    return sheet
