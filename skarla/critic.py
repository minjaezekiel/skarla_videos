# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find what is wrong with a shot, in numbers, before anyone looks at it.

An agent making a video has the same problem a director has: the thing is
almost right, and the remaining faults are small, specific and easy to miss.
The moon is the wrong colour. A stone is lit from the left while everything
else is lit from the right. The planted foot slides. The mouth moves half a
beat behind the voice. There is hiss under the narration. The music is bright
and busy over a slow, dark scene.

A person spots these by looking, slowly. A vision model spots some of them,
expensively, and is vague about which frame. This module measures them --
cheaply, exactly, and with a frame number and a suggested fix attached.

That is the same economics the rest of this toolkit runs on. Measuring is
free, looking is not, so an agent should measure after every change and look
only when a number says where to look. The output is a list of `Finding`s
sorted worst first, each one naming what was measured, what was expected, and
what to do about it:

    from skarla import critic

    report = critic.review(frames=frames, audio=narration, fps=24,
                           expect={"moon": ("#e8e4d8", 14.0)})
    print(critic.format_review(report))

    error   colour/moon-wrong-colour  frame 0
      measured #c0a060, off by 143.6, expected #e8e4d8 within 14.0
      fix: the moon's fill is too warm and too dark -- check the material
           colour, then whether a grade or a tint layer is shifting it

Every check here is also importable on its own, so a specific worry costs one
function call rather than a full review.

## What it cannot do

These are measurements, not taste. The module can tell you the music's tempo
disagrees with the cutting rate and that its brightness disagrees with the
palette; it cannot tell you the music is wrong for the scene. It can tell you
a voice is unnaturally monotone by measuring pitch variance against the range
human speech occupies; it cannot tell you the performance is bad. Where a
check is a proxy for a judgement, it says so in the finding, and the
thresholds are module constants you can see and change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Finding", "review", "format_review", "SEVERITY",
           "check_exposure", "check_banding", "check_holes", "check_flicker",
           "check_colour", "check_palette_drift", "check_light_direction",
           "check_foot_skate", "check_walk_cycle", "check_smoothness",
           "check_physics", "check_noise_floor", "check_levels",
           "check_voice_naturalness", "check_music_match", "check_lip_sync"]

SEVERITY = {"error": 0, "warning": 1, "note": 2}

# ---- thresholds, all in one place so they can be seen and argued with -------
CLIP_FRACTION = 0.02        # share of pixels at 0 or 255 before it is clipping
FLAT_CONTRAST = 0.10        # luma range below this reads as washed out
BANDING_RAMP = 0.06         # share of the frame in undithered ramps
HOLE_MIN_AREA = 12          # px; below this an enclosed gap is just noise
HOLE_MAX_AREA = 0.01        # an enclosed gap bigger than this is a design choice
FLICKER_EXPLAINED = 0.55    # share of frame-to-frame change motion must explain
COLOUR_TOL = 12.0           # RGB distance (0-255) before a colour has drifted
PALETTE_DRIFT = 18.0        # mean RGB distance between first and last frame
LIGHT_SPREAD_DEG = 25.0     # disagreement between objects' apparent light dir
SKATE_FRACTION = 0.12       # planted-foot slide, as a share of stride length
WALK_CORR_MAX = -0.20       # foot-height correlation; a walk is near -1
JERK_SIGMA = 4.0            # spikes this far above normal read as a pop
SNR_DB = 26.0               # below this, hiss is audible under speech
QUIET_PASSAGE_DB = 12.0     # envelope range needed before the gap means anything
NOISE_FLATNESS = 0.35       # spectral flatness of the top octaves; 1.0 is white
NOISE_BAND_SHARE = 0.02     # ignore a noisy top end carrying no real energy
MONOTONE_SEMITONES = 1.6    # pitch standard deviation below this reads as flat
SYNC_LAG_S = 0.055          # lip-sync offset a viewer starts to notice
SYNC_CORR = 0.35            # correlation below this is not lip sync at all
MUSIC_TEMPO_RATIO = 2.2     # cuts-per-second vs beats-per-second disagreement
MUSIC_BRIGHT_TOL = 0.38     # normalised brightness disagreement


@dataclass(frozen=True)
class Finding:
    """One thing that is wrong, with the number that says so."""
    area: str
    key: str
    severity: str
    measured: str
    expected: str
    fix: str
    frame: int = -1
    detail: dict = field(default_factory=dict)

    @property
    def rank(self):
        return (SEVERITY.get(self.severity, 3), self.area, self.key)

    def __str__(self):
        where = f"  frame {self.frame}" if self.frame >= 0 else ""
        return (f"{self.severity:<7} {self.area}/{self.key}{where}\n"
                f"  measured {self.measured}, expected {self.expected}\n"
                f"  fix: {self.fix}")


def _arr(img) -> np.ndarray:
    a = np.asarray(img.convert("RGB") if hasattr(img, "convert") else img)
    a = a.astype(np.float64)
    return a / 255.0 if a.max() > 1.5 else a


def _lum(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def _hex(rgb) -> str:
    r, g, b = (int(round(float(c) * 255)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _largest_blob(mask) -> np.ndarray:
    """The biggest connected run of a mask, with the strays dropped."""
    from ._imageops import label
    m = np.asarray(mask).astype(np.uint8)
    n, lab = label(m)
    if n <= 1:
        return m.astype(bool)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    return (lab == int(np.argmax(sizes)))


def _parse(c):
    from . import color as _c
    if isinstance(c, str):
        return np.asarray(_c.parse(c)[:3], np.float64) / 255.0
    a = np.asarray(c, np.float64)
    return a / 255.0 if a.max() > 1.5 else a


# ---- picture ----------------------------------------------------------------
def check_exposure(frames) -> list:
    """Clipped highlights, crushed blacks, and washed-out contrast."""
    out = []
    for i, f in enumerate(frames):
        a = _arr(f)
        y = _lum(a)
        hi = float((a >= 0.999).all(axis=-1).mean())
        lo = float((a <= 0.001).all(axis=-1).mean())
        rng = float(y.max() - y.min())
        if hi > CLIP_FRACTION:
            out.append(Finding(
                "exposure", "blown-highlights", "warning",
                f"{hi * 100:.1f}% of pixels pure white",
                f"under {CLIP_FRACTION * 100:.0f}%",
                "pull the key light down or add a tonemap; detail at the top "
                "end is gone and no grade will bring it back", i,
                {"fraction": hi}))
        if lo > CLIP_FRACTION:
            out.append(Finding(
                "exposure", "crushed-blacks", "warning",
                f"{lo * 100:.1f}% of pixels pure black",
                f"under {CLIP_FRACTION * 100:.0f}%",
                "raise ambient or lift the shadows in the grade; shadow "
                "detail is being discarded before it is encoded", i,
                {"fraction": lo}))
        if rng < FLAT_CONTRAST:
            out.append(Finding(
                "exposure", "flat-contrast", "warning",
                f"luma range {rng:.3f}",
                f"at least {FLAT_CONTRAST}",
                "the frame has almost no tonal range -- check the light is "
                "actually reaching the subject and the material is not "
                "fully ambient", i, {"range": rng}))
    return out


def check_banding(frames) -> list:
    """Visible steps in a gradient, which an encoder will make worse."""
    from . import encode_qc
    out = []
    for i, f in enumerate(frames):
        r = encode_qc.banding_risk(f)
        # `risk` is a label; the number behind it is the undithered-ramp share.
        ramp = float(r["undithered_ramp_fraction"])
        if ramp > BANDING_RAMP:
            out.append(Finding(
                "render", "banding", "warning",
                f"{ramp * 100:.1f}% of the frame is undithered ramp "
                f"(risk: {r['risk']})",
                f"under {BANDING_RAMP * 100:.0f}%",
                "add a little dither or grain to the gradient before "
                "encoding; the steps will be amplified by chroma subsampling",
                i, dict(r)))
    return out


def check_holes(frames, background=None, tol=0.06) -> list:
    """Enclosed background gaps inside a subject: rays that missed.

    A raymarched surface tears when the field over-reports distance -- too
    large a `step_scale` on a displaced field is the usual cause -- and the
    tear shows up as background-coloured islands fully surrounded by subject.
    Those are trivial to find and almost impossible to notice by eye at speed,
    which is exactly the sort of fault this module is for.
    """
    from ._imageops import label
    out = []
    for i, f in enumerate(frames):
        a = _arr(f)
        bg = _parse(background) if background is not None else a[0, 0]
        mask = (np.abs(a - bg).max(axis=-1) < tol)
        n, lab = label(mask.astype(np.uint8))
        if n == 0:
            continue
        edge = set(np.unique(np.concatenate(
            [lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
        total = mask.size
        sizes = np.bincount(lab.ravel(), minlength=n + 1)
        holes = [(int(sizes[c]), c) for c in range(1, n + 1)
                 if c not in edge
                 and HOLE_MIN_AREA <= sizes[c] <= HOLE_MAX_AREA * total]
        if not holes:
            continue
        # One finding per frame, not per speck. A noisy frame contains
        # thousands of tiny enclosed islands, and reporting each one buries
        # every other finding in the review under its own output.
        holes.sort(reverse=True)
        big, cid = holes[0]
        ys, xs = np.nonzero(lab == cid)
        out.append(Finding(
            "render", "hole-in-surface", "error",
            f"{len(holes)} enclosed gap(s), largest {big}px at "
            f"({int(xs.mean())},{int(ys.mean())})",
            "no enclosed background regions",
            "the surface tore: lower step_scale (0.5 is safe for a "
            "displaced field), or raise max_steps if the ray simply ran "
            "out. Many small gaps instead of a few large ones usually "
            "means per-pixel noise, not a torn surface", i,
            {"count": len(holes), "largest_px": big}))
    return out


def check_flicker(frames) -> list:
    """Frame-to-frame change that motion does not explain: noise or popping."""
    from . import flow
    if len(frames) < 3:
        return []
    s = flow.stability(frames)
    if s["explained"] < FLICKER_EXPLAINED:
        return [Finding(
            "motion", "flicker", "warning",
            f"motion explains {s['explained'] * 100:.0f}% of frame-to-frame change",
            f"at least {FLICKER_EXPLAINED * 100:.0f}%",
            "something is changing that is not movement -- a per-frame random "
            "seed, resampled noise, or a light recomputed every frame. Make "
            "the noise a function of position and time, not of the frame "
            "index", -1, dict(s))]
    return []


# ---- colour -------------------------------------------------------------------
def check_colour(frames, expect: dict, tol=None) -> list:
    """Is each named thing the colour it should be, and does it stay that way?

    `expect` maps a name to a swatch, or to `(swatch, tolerance)`. The swatch
    is both the thing to look for and the colour it ought to be, which is the
    common case: "the moon is #e8e4d8". Two faults are reported separately,
    because they have different causes -- being the wrong colour in every
    frame is a material or grade problem, while drifting between frames is an
    animation or lighting problem.
    """
    from . import vision
    out = []
    for name, spec in (expect or {}).items():
        swatch, t = spec if isinstance(spec, (tuple, list)) else (spec, tol)
        t = COLOUR_TOL if t is None else float(t)
        want = _parse(swatch)
        means, seen = [], []
        for i, f in enumerate(frames):
            a = _arr(f)
            # Widen the search until the object is found. Searching only at
            # the expected colour means an object that is wrong *enough*
            # cannot be located at all, and the check reports it as missing --
            # which is the one answer that is never useful, because being the
            # wrong colour is the fault it exists to catch.
            m = None
            for wide in (max(t * 2.2, 55), 110, 170):
                m = vision.mask_color(f, swatch, tol=wide)
                if m.sum() >= 8:
                    break
            if m is None or m.sum() < 8:
                continue
            # Keep only the biggest connected region. Widening the search to
            # find a badly-wrong object also sweeps up anything else of a
            # vaguely similar colour, and averaging the moon together with a
            # brown stone reports a colour that belongs to neither.
            m = _largest_blob(m)
            if m.sum() < 8:
                continue
            # Re-mask around what was actually found. The wide search that
            # located a badly-wrong object also drags in its surroundings, so
            # measuring straight off it reports a colour that is a blend of
            # the object and its background -- accurate enough to flag, too
            # inaccurate to act on.
            got = a[m].mean(axis=0)
            tight = np.asarray(vision.mask_color(f, _hex(got),
                                                 tol=max(t * 2.2, 45))).astype(bool) & m
            if tight.sum() >= 8:
                got = a[tight].mean(axis=0)
            means.append(got)
            seen.append(i)
        if not means:
            out.append(Finding(
                "colour", f"{name}-missing", "error",
                "not found in any frame",
                f"a region near {_hex(want)}",
                f"'{name}' never appears. Either it is not being drawn, it is "
                f"hidden behind something, or its colour is so far off that "
                f"the search missed it entirely", -1, {}))
            continue
        means = np.asarray(means)
        off = np.linalg.norm((means - want) * 255.0, axis=-1)
        worst = int(np.argmax(off))
        if off.mean() > t:
            out.append(Finding(
                "colour", f"{name}-wrong-colour", "error",
                f"{_hex(means.mean(axis=0))}, off by {off.mean():.1f}",
                f"{_hex(want)} within {t:.1f}",
                f"'{name}' is the wrong colour in every frame -- check its "
                f"material first, then whether a grade, tint or light colour "
                f"is shifting it", seen[worst],
                {"measured": _hex(means.mean(axis=0)), "distance": float(off.mean())}))
        elif len(means) > 1:
            drift = float(np.linalg.norm(
                (means.max(axis=0) - means.min(axis=0)) * 255.0))
            if drift > t:
                out.append(Finding(
                    "colour", f"{name}-drifts", "warning",
                    f"varies by {drift:.1f} across {len(means)} frames",
                    f"within {t:.1f}",
                    f"'{name}' changes colour during the shot. If that is not "
                    f"intended, look for a light or grade that is animated "
                    f"when it should be static", seen[worst], {"drift": drift}))
    return out


def check_palette_drift(frames) -> list:
    """The whole frame sliding in colour across a shot that should not."""
    if len(frames) < 2:
        return []
    a, b = _arr(frames[0]), _arr(frames[-1])
    d = float(np.linalg.norm((a.mean(axis=(0, 1)) - b.mean(axis=(0, 1))) * 255.0))
    if d > PALETTE_DRIFT:
        return [Finding(
            "colour", "palette-drift", "note",
            f"first and last frame differ by {d:.1f} in mean colour",
            f"within {PALETTE_DRIFT}",
            "the overall grade moves across the shot. Deliberate for a "
            "sunset, a bug if the lighting was meant to be fixed", -1,
            {"distance": d})]
    return []


def check_light_direction(frames, objects: dict, tol=None) -> list:
    """Do all the objects agree about where the light is coming from?

    For a convex, evenly-coloured object, the brightest part faces the light,
    so the offset between its brightness-weighted centroid and its geometric
    centroid points roughly toward the light in screen space. That is a proxy,
    not a solve -- it is unreliable for flat or strongly textured objects --
    but it catches the fault it is meant to catch: one object lit from the
    wrong side, which reads as instantly fake and is easy to overlook.
    """
    from . import vision
    tol = LIGHT_SPREAD_DEG if tol is None else float(tol)
    out, dirs = [], {}
    for name, swatch in (objects or {}).items():
        angles = []
        for f in frames:
            a = _arr(f)
            m = vision.mask_color(f, swatch, tol=60).astype(bool)
            if m.sum() < 24:
                continue
            ys, xs = np.nonzero(m)
            w = _lum(a)[m]
            if float(w.sum()) <= 1e-9 or float(np.ptp(w)) < 0.02:
                continue
            w = w - w.min()
            gx, gy = xs.mean(), ys.mean()
            bx = float((xs * w).sum() / w.sum())
            by = float((ys * w).sum() / w.sum())
            if math.hypot(bx - gx, by - gy) < 0.4:
                continue
            angles.append(math.degrees(math.atan2(-(by - gy), bx - gx)))
        if angles:
            s = np.sin(np.radians(angles)).mean()
            c = np.cos(np.radians(angles)).mean()
            dirs[name] = math.degrees(math.atan2(s, c))
    if len(dirs) >= 2:
        names = list(dirs)
        base = dirs[names[0]]
        spread = max(abs((dirs[n] - base + 180) % 360 - 180) for n in names)
        if spread > tol:
            odd = max(names, key=lambda n: abs((dirs[n] - base + 180) % 360 - 180))
            out.append(Finding(
                "lighting", "inconsistent-light-direction", "error",
                f"objects disagree by {spread:.0f} degrees "
                f"({', '.join(f'{n} {dirs[n]:.0f}' for n in names)})",
                f"within {tol:.0f} degrees",
                f"'{odd}' appears lit from a different direction than the "
                f"rest. Check it is using the same light, and that nothing "
                f"has its own local light or a baked-in highlight", -1,
                {"angles": dirs}))
    return out


# ---- movement ------------------------------------------------------------------
def _xy(seq) -> np.ndarray:
    a = np.asarray(seq, np.float64)
    return a.reshape(len(a), -1)


def check_foot_skate(feet: dict, ground_axis=1, tol=None) -> list:
    """The planted foot must not slide. This is the classic walk-cycle tell.

    A foot is planted while it is near its lowest point. If it moves
    horizontally during that time, the character is skating -- the single
    most recognisable fault in bad animation, and one most people notice
    without being able to name.

    `feet` maps a name to a list of positions, one per frame. The slide is
    reported as a fraction of the stride, because an absolute number means
    nothing without knowing how big the character is.
    """
    tol = SKATE_FRACTION if tol is None else float(tol)
    out = []
    for name, seq in (feet or {}).items():
        p = _xy(seq)
        if len(p) < 4 or p.shape[1] < 2:
            continue
        h = p[:, ground_axis]
        horiz = np.delete(p, ground_axis, axis=1)
        lift = float(np.ptp(h))
        stride = float(np.ptp(horiz, axis=0).max())
        if stride < 1e-9:
            continue
        planted = h <= h.min() + max(lift * 0.15, 1e-9)
        slide, runs = 0.0, 0
        i = 0
        while i < len(p):
            if not planted[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(p) and planted[j + 1]:
                j += 1
            if j > i:
                slide = max(slide, float(
                    np.linalg.norm(horiz[j] - horiz[i])))
                runs += 1
            i = j + 1
        frac = slide / stride
        if runs and frac > tol:
            out.append(Finding(
                "animation", f"{name}-foot-skate", "error",
                f"planted foot slides {frac * 100:.0f}% of a stride",
                f"under {tol * 100:.0f}%",
                f"'{name}' is skating. The root is moving at a speed the step "
                f"length does not support: either drive the root from the "
                f"foot contacts, or match the stride to the travel distance",
                -1, {"slide_fraction": frac, "stride": stride}))
    return out


def check_walk_cycle(left, right, ground_axis=1, max_corr=None) -> list:
    """The two feet should be opposite each other, not together.

    Correlating the two feet's height signals separates a walk from a hop
    without needing to find the period: a walk is antiphase and correlates
    near -1, while feet that rise and fall together correlate near +1 and the
    character is bouncing on both legs.
    """
    max_corr = WALK_CORR_MAX if max_corr is None else float(max_corr)
    a, b = _xy(left), _xy(right)
    n = min(len(a), len(b))
    if n < 6:
        return []
    ha, hb = a[:n, ground_axis], b[:n, ground_axis]
    if np.ptp(ha) < 1e-9 or np.ptp(hb) < 1e-9:
        return [Finding(
            "animation", "feet-do-not-move", "error",
            "one or both feet never leave the ground",
            "a rise and fall on each foot",
            "there is no step in this walk cycle -- the legs are being "
            "translated rather than articulated", -1, {})]
    ha = (ha - ha.mean()) / (ha.std() + 1e-12)
    hb = (hb - hb.mean()) / (hb.std() + 1e-12)
    corr = float((ha * hb).mean())
    if corr > max_corr:
        kind = ("both feet move together, which is a hop, not a walk"
                if corr > 0.4 else "the feet are not opposite each other")
        return [Finding(
            "animation", "walk-not-antiphase", "error",
            f"foot-height correlation {corr:+.2f}",
            f"at most {max_corr:+.2f} (one foot up while the other is down)",
            f"{kind}. Offset the second leg by half the cycle", -1,
            {"correlation": corr})]
    return []


def check_smoothness(tracks: dict, sigma=None) -> list:
    """Sudden changes in acceleration: a pop, a teleport, a missed keyframe."""
    sigma = JERK_SIGMA if sigma is None else float(sigma)
    out = []
    for name, seq in (tracks or {}).items():
        p = _xy(seq)
        if len(p) < 5:
            continue
        jerk = np.linalg.norm(np.diff(p, n=3, axis=0), axis=-1)
        med = float(np.median(jerk))
        mad = float(np.median(np.abs(jerk - med)))
        # A perfectly smooth track has MAD exactly zero, and a floor of 1e-12
        # turned one real pop into "4556454499565454 sigma" -- true in
        # arithmetic, useless in a report. Fall back to the track's own scale
        # of movement, which keeps the number meaningful.
        step = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=-1)))
        scale = 1.4826 * mad if mad > 1e-9 else max(step * 0.05, 1e-9)
        z = (jerk - med) / scale
        bad = np.flatnonzero(z > sigma)
        if bad.size:
            i = int(bad[int(np.argmax(z[bad]))])
            worst = min(float(z.max()), 999.0)
            out.append(Finding(
                "animation", f"{name}-pops", "warning",
                f"{bad.size} sudden change(s), worst "
                f"{worst:.0f}{'+' if z.max() > 999 else ''} sigma "
                f"({jerk.max():.3f} against a typical step of {step:.3f})",
                f"under {sigma:.0f} sigma",
                f"'{name}' jumps at frame {i + 2}. Usually a keyframe with the "
                f"wrong easing, or two clips joined without a blend",
                i + 2, {"frames": (bad + 2).tolist()}))
    return out


def check_physics(world, paths, per_frame_only=False) -> list:
    """Delegate to the constraint solver, and translate what it says."""
    if world is None or not paths:
        return []
    vs = world.trajectory({k: [tuple(x) for x in v] for k, v in paths.items()},
                          substep=not per_frame_only)
    advice = {
        "interpenetration": "two solid things are in the same place -- move "
                            "one, or mark it non-solid if it is meant to pass",
        "passes-through": "a body crossed an obstacle between two frames. No "
                          "single frame shows it, which is why this needs the "
                          "swept check. Slow the motion or add in-between "
                          "frames",
        "outside-region": "a body left the frame or the allowed area",
        "unsupported": "a body that should rest on something is floating",
        "too-fast": "a body moved further in one frame than its speed allows",
    }
    return [Finding("physics", v.rule,
                    "error" if v.rule in ("passes-through", "interpenetration")
                    else "warning",
                    f"'{v.body}'" + (f" vs '{v.other}'" if v.other else "")
                    + f" by {v.amount:.3f}",
                    "no violation",
                    advice.get(v.rule, "check the scene's geometry"),
                    v.frame, {"rule": v.rule, "amount": v.amount})
            for v in vs]


# ---- sound ----------------------------------------------------------------------
def _mono(clip) -> tuple:
    if hasattr(clip, "s"):
        return np.asarray(clip.s, np.float64).mean(axis=-1), int(clip.sample_rate)
    a = np.asarray(clip, np.float64)
    return (a.mean(axis=-1) if a.ndim > 1 else a), 44100


def _rms_env(x, sr, hop=0.01, win=0.03):
    h, w = max(int(sr * hop), 1), max(int(sr * win), 2)
    n = max((len(x) - w) // h + 1, 1)
    idx = np.arange(n) * h
    frames = np.lib.stride_tricks.sliding_window_view(x, w)[idx] \
        if len(x) >= w else x[None, :]
    return np.sqrt((frames ** 2).mean(axis=-1) + 1e-20), h / sr


def check_noise_floor(clip, min_db=None, max_flatness=None) -> list:
    """Hiss under the signal, measured two different ways on purpose.

    The obvious measure -- the gap between the quiet and loud parts of the
    envelope -- only works on material that *has* quiet parts. Run it on a
    sustained tone or a dense music bed and it reports about 0 dB whether the
    audio is pristine or full of hiss, because there is no silence in which
    to hear the floor. That is a measurement that looks like it works, which
    is worse than one that plainly does not.

    So the check picks its method from the signal. With real quiet passages
    it measures the envelope gap. Without them it measures **spectral
    flatness** in the top octaves instead: hiss is broadband and flat, while
    speech, tone and music are peaky, so a high-frequency band that looks
    like white noise is hiss regardless of whether anything ever goes quiet.
    """
    min_db = SNR_DB if min_db is None else float(min_db)
    max_flatness = NOISE_FLATNESS if max_flatness is None else float(max_flatness)
    x, sr = _mono(clip)
    if len(x) < sr // 10:
        return []
    env, _ = _rms_env(x, sr)
    floor = float(np.percentile(env, 10))
    signal = float(np.percentile(env, 90))
    if signal <= 1e-9:
        return [Finding("audio", "silent", "error", "no signal",
                        "audible content",
                        "the clip is silent -- check it was rendered at all",
                        -1, {})]
    snr = 20.0 * math.log10(max(signal, 1e-12) / max(floor, 1e-12))
    if snr >= QUIET_PASSAGE_DB:
        # There are genuine gaps: the envelope gap is the honest measure.
        if snr < min_db:
            return [Finding(
                "audio", "noise-floor", "warning",
                f"{snr:.1f} dB between the quiet and loud parts",
                f"at least {min_db:.0f} dB",
                "there is a steady hiss under the signal. If this is "
                "synthesised audio, something is adding broadband noise every "
                "sample; if it was recorded, gate or high-pass the quiet "
                "passages", -1, {"snr_db": snr, "method": "envelope"})]
        return []
    # No quiet passages: judge the top octaves by how noise-like they are.
    n_fft = 2048
    if len(x) < n_fft:
        return []
    hop = n_fft // 2
    idx = np.arange(0, len(x) - n_fft, hop)
    if idx.size == 0:
        return []
    win = np.hanning(n_fft)
    S = np.abs(np.fft.rfft(np.stack([x[i:i + n_fft] for i in idx]) * win, axis=1))
    mag = S.mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = mag[freqs >= min(8000.0, sr * 0.35)]
    if band.size < 8 or band.sum() <= 1e-12:
        return []
    flat = float(np.exp(np.log(band + 1e-20).mean()) / (band.mean() + 1e-20))
    share = float(band.sum() / (mag.sum() + 1e-20))
    if flat > max_flatness and share > NOISE_BAND_SHARE:
        return [Finding(
            "audio", "noise-floor", "warning",
            f"the top octaves are {flat:.2f} flat and carry "
            f"{share * 100:.1f}% of the energy",
            f"flatness under {max_flatness}",
            "broadband hiss: the high end looks like white noise rather than "
            "like content. Low-pass it, or find what is adding noise per "
            "sample. (Measured by spectral flatness because this clip has no "
            "quiet passages to measure a floor in.)", -1,
            {"flatness": flat, "hf_share": share, "method": "flatness"})]
    return []


def check_levels(clip, target_lufs=-16.0) -> list:
    """Loudness, peaks and clipping, from the existing audio probe."""
    from . import inspect as _ins
    r = _ins.probe_audio(clip, target_lufs=target_lufs)
    out = []
    for issue in r.get("issues", []):
        out.append(Finding(
            "audio", "levels", "warning", str(issue),
            f"{target_lufs} LUFS, no clipping",
            "adjust the gain or add a limiter before writing the file", -1,
            {"loudness": r.get("loudness")}))
    return out


def check_voice_naturalness(clip) -> list:
    """Is this voice doing what a human voice does?

    Three measurable ways synthesised speech gives itself away: the pitch
    barely moves, there are no pauses, or it never stops to breathe. None of
    them is a judgement about the performance -- they are the mechanical
    signatures of a voice that was generated rather than spoken.
    """
    from . import voiceprint
    out = []
    try:
        f0 = voiceprint.f0_track(clip)
        cad = voiceprint.cadence(clip)
    except Exception as exc:
        return [Finding("voice", "unmeasurable", "note", str(exc),
                        "a readable voice track",
                        "the pitch tracker could not read this clip", -1, {})]
    voiced = f0[f0 > 0]
    if voiced.size > 8:
        semis = 12.0 * np.log2(voiced / max(float(np.median(voiced)), 1e-9))
        sd = float(np.std(semis))
        if sd < MONOTONE_SEMITONES:
            out.append(Finding(
                "voice", "monotone", "warning",
                f"pitch varies by {sd:.2f} semitones",
                f"at least {MONOTONE_SEMITONES} semitones",
                "the delivery is flat, which is the clearest sign of machine "
                "speech. Raise pitch modulation, or vary it per phrase rather "
                "than per word", -1, {"semitone_sd": sd}))
    if cad.get("pauses", 0) == 0 and cad.get("voiced_fraction", 0) > 0.9:
        out.append(Finding(
            "voice", "no-breaths", "warning",
            f"voiced {cad['voiced_fraction'] * 100:.0f}% of the time, "
            f"no pauses",
            "pauses at phrase boundaries",
            "nobody speaks without stopping. Insert short gaps at the "
            "punctuation, and a longer one between sentences", -1, dict(cad)))
    return out


def check_music_match(frames, music, fps=24.0) -> list:
    """Does the music agree with the picture about pace and mood?

    Two correlations, and they are correlations, not taste. Pace: the beat
    rate against how fast the picture is actually changing. Mood: the music's
    spectral brightness against the picture's lightness. A bright, fast track
    over a dark, still scene scores badly on both, which is worth flagging --
    but a deliberate contrast will score badly too, so these are notes, not
    errors.
    """
    from . import voiceprint
    out = []
    x, sr = _mono(music)
    if len(x) < sr // 2 or len(frames) < 4:
        return []
    env, hop = _rms_env(x, sr)
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    lo, hi = int(0.3 / hop), min(int(1.5 / hop), len(ac) - 1)
    beat_s = (lo + int(np.argmax(ac[lo:hi]))) * hop if hi > lo else 0.0
    bps = 1.0 / beat_s if beat_s > 1e-6 else 0.0

    lum = np.array([_lum(_arr(f)).mean() for f in frames])
    change = np.abs(np.diff(lum))
    thr = change.mean() + 2.0 * change.std()
    cuts = int((change > max(thr, 1e-6)).sum())
    cps = cuts / (len(frames) / float(fps))
    if bps > 0 and cps > 0:
        ratio = max(bps, cps) / min(bps, cps)
        if ratio > MUSIC_TEMPO_RATIO:
            out.append(Finding(
                "audio", "music-pace-mismatch", "note",
                f"{bps * 60:.0f} beats/min against {cps * 60:.0f} picture "
                f"changes/min (ratio {ratio:.1f})",
                f"within a factor of {MUSIC_TEMPO_RATIO}",
                "the music and the cutting disagree about pace. Either "
                "retime the cuts to the beat or choose a track nearer the "
                "scene's speed", -1, {"bpm": bps * 60, "cuts_per_min": cps * 60}))

    centroid = float(voiceprint.spectral(music)["centroid"])
    bright_audio = float(np.clip(centroid / 5000.0, 0.0, 1.0))
    bright_pic = float(np.clip(lum.mean(), 0.0, 1.0))
    if abs(bright_audio - bright_pic) > MUSIC_BRIGHT_TOL:
        hot = "brighter" if bright_audio > bright_pic else "darker"
        out.append(Finding(
            "audio", "music-mood-mismatch", "note",
            f"music brightness {bright_audio:.2f} against picture "
            f"{bright_pic:.2f}",
            f"within {MUSIC_BRIGHT_TOL}",
            f"the music sounds {hot} than the scene looks. This is a "
            f"correlation, not a verdict -- deliberate contrast will trip it "
            f"too", -1, {"audio": bright_audio, "picture": bright_pic}))
    return out


def check_lip_sync(mouth, clip, fps=24.0) -> list:
    """Does the mouth move when the voice does, and at the same moment?

    `mouth` is one number per frame for how open the mouth is. Correlating it
    against the voice's loudness envelope gives both faults at once: a low
    correlation means the mouth is not following the speech at all, and a
    correlation that peaks at a non-zero lag means it is following but late or
    early, which is the one an audience notices without knowing why.
    """
    m = np.asarray(mouth, np.float64).ravel()
    if m.size < 6:
        return []
    x, sr = _mono(clip)
    env, hop = _rms_env(x, sr)
    t_a = np.arange(len(env)) * hop
    t_m = np.arange(len(m)) / float(fps)
    a = np.interp(t_m, t_a, env)
    if np.ptp(a) < 1e-9 or np.ptp(m) < 1e-9:
        return [Finding(
            "sync", "lip-sync-flat", "error",
            "the mouth or the audio never changes",
            "both varying together",
            "either the mouth is not animated or the audio is silent", -1, {})]
    a = (a - a.mean()) / (a.std() + 1e-12)
    mm = (m - m.mean()) / (m.std() + 1e-12)
    max_lag = max(int(0.3 * fps), 1)
    lags = range(-max_lag, max_lag + 1)
    best_lag, best = 0, -2.0
    for L in lags:
        if L < 0:
            u, v = mm[-L:], a[:len(a) + L]
        elif L > 0:
            u, v = mm[:len(mm) - L], a[L:]
        else:
            u, v = mm, a
        if len(u) < 4:
            continue
        c = float((u * v).mean())
        if c > best:
            best, best_lag = c, L
    out = []
    lag_s = best_lag / float(fps)
    if best < SYNC_CORR:
        out.append(Finding(
            "sync", "lip-sync-absent", "error",
            f"best correlation {best:+.2f}",
            f"at least {SYNC_CORR:+.2f}",
            "the mouth is not following the voice. Drive the mouth from the "
            "narration's word timings rather than animating it by hand", -1,
            {"correlation": best}))
    elif abs(lag_s) > SYNC_LAG_S:
        early = "ahead of" if lag_s > 0 else "behind"
        out.append(Finding(
            "sync", "lip-sync-offset", "error",
            f"mouth is {abs(lag_s) * 1000:.0f} ms {early} the voice",
            f"within {SYNC_LAG_S * 1000:.0f} ms",
            f"shift the mouth animation by {-lag_s * 1000:.0f} ms. An offset "
            f"this size reads as a dub even when nobody can say why", -1,
            {"lag_s": lag_s, "correlation": best}))
    return out


# ---- the review ------------------------------------------------------------------
def review(frames=None, audio=None, music=None, fps=24.0, expect=None,
           objects=None, feet=None, tracks=None, mouth=None, world=None,
           paths=None, background=None) -> list:
    """Run every check that the given material supports. Worst first.

    Nothing is required. Pass frames and you get the picture checks; add
    `expect` and colours are verified; add audio and the sound is examined.
    Each argument switches on the checks it enables and no others, so a
    partial shot can be reviewed as it is built rather than only at the end.
    """
    f = []
    if frames is not None and len(frames):
        f += check_exposure(frames)
        f += check_banding(frames)
        f += check_holes(frames, background=background)
        f += check_flicker(frames)
        f += check_palette_drift(frames)
        if expect:
            f += check_colour(frames, expect)
        if objects:
            f += check_light_direction(frames, objects)
    if feet:
        f += check_foot_skate(feet)
        names = list(feet)
        if len(names) >= 2:
            f += check_walk_cycle(feet[names[0]], feet[names[1]])
    if tracks:
        f += check_smoothness(tracks)
    if world is not None and paths:
        f += check_physics(world, paths)
    if audio is not None:
        f += check_noise_floor(audio)
        f += check_levels(audio)
        f += check_voice_naturalness(audio)
        if mouth is not None and frames is not None:
            f += check_lip_sync(mouth, audio, fps=fps)
    if music is not None and frames is not None and len(frames):
        f += check_music_match(frames, music, fps=fps)
    return sorted(f, key=lambda x: x.rank)


def format_review(findings) -> str:
    """The findings as text, worst first, with a one-line verdict on top."""
    if not findings:
        return "clean: every check passed"
    n = {k: sum(1 for x in findings if x.severity == k)
         for k in ("error", "warning", "note")}
    head = (f"{len(findings)} finding(s): {n['error']} error, "
            f"{n['warning']} warning, {n['note']} note")
    worst = findings[0]
    head += f"\nworst: {worst.area}/{worst.key}"
    return head + "\n\n" + "\n\n".join(str(x) for x in findings)
