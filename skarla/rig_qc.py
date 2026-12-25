# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rig preflight: will this photograph rig, before you commit to the shoot.

Rigging a figure fails in a small number of predictable ways, and every one of
them is measurable from the candidate frame. Measuring beforehand costs
milliseconds; discovering it after a shoot costs the shoot.

What actually decides whether a still rigs well:

  detection      all ten bones need joints the detector is sure of
  in frame       a foot cropped at the bottom edge is a shin you do not have
  foreshortening a limb turned toward the camera projects short. 2D warping
                 cannot rotate it back out of the plane, so a left/right
                 length mismatch is the clearest sign a pose will not work
  separation     an arm resting against the torso cannot be matted apart from
                 it, so moving the arm drags the body with it
  resolution     a limb needs pixels. Below roughly 25 across its length there
                 is nothing to warp and the result is mush
  pose           a neutral standing pose has the widest retarget range; the
                 further from it, the more extreme the warp to reach anything
  matte          the segmenter has to find one clean subject, not three pieces
  sharpness      a motion-blurred subject warps into smear
  background     whatever the limb uncovers has to be invented; a busy plate
                 behind a limb is where that invention shows

Each check returns a score and, when it is a problem, the specific fix. The
point is the fix, not the score: "stand square to the camera, both arms clear
of the body" is actionable in a way that "0.62" is not.
"""
from __future__ import annotations
import math
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .puppet import BONES, Skeleton, detect_pose, _seg_distance
from .image2motion import _box, _luma

try:
    import cv2 as _cv2
except Exception:                                    # pragma: no cover
    _cv2 = None

# Symmetric pairs, for the foreshortening test.
PAIRS = [("l_upperarm", "r_upperarm"), ("l_forearm", "r_forearm"),
         ("l_thigh", "r_thigh"), ("l_shin", "r_shin")]

# Bone directions in a neutral standing pose, image coordinates with +y down.
CANONICAL = {"spine": -math.pi / 2, "neck": -math.pi / 2,
             "l_upperarm": 1.82, "l_forearm": 1.82,
             "r_upperarm": 1.32, "r_forearm": 1.32,
             "l_thigh": math.pi / 2, "l_shin": math.pi / 2,
             "r_thigh": math.pi / 2, "r_shin": math.pi / 2}

# Pairs that must not touch. Upper arm against spine is deliberately absent:
# the shoulder sits on the torso in every human, so that pair always reads as
# touching and would condemn a perfect A-pose. An arm held against the side
# shows up on forearm-to-spine instead, which is free to be clear and is not
# when the arm is down.
SEPARATE = [("l_forearm", "spine"), ("r_forearm", "spine"),
            ("l_thigh", "r_thigh"), ("l_shin", "r_shin"),
            ("l_forearm", "r_forearm"), ("l_upperarm", "r_upperarm")]

# Calibrated against measured photographs rather than guessed: see
# tests/test_rig_qc.py, which pins both ends against a sharp frame and the
# same frame through a known Gaussian blur.
EDGE_BAD, EDGE_GOOD = 0.11, 0.27        # edge crispness, content independent
ENERGY_BAD, ENERGY_GOOD = 0.0007, 0.0025  # absolute floor, catches destroyed frames

SHOT_GUIDE = [
    "Stand square to the camera, weight on both feet.",
    "Arms away from the body, elbows slightly bent -- an A-pose. Arms touching "
    "the torso cannot be matted apart from it.",
    "Feet apart and both fully in frame, with headroom above and floor below.",
    "Fill most of the frame height with the figure, and shoot at the highest "
    "resolution you have.",
    "Plain, evenly lit background, and stand well clear of it.",
    "Hold still: any motion blur on a limb becomes smear when it is warped.",
    "Avoid loose or flowing clothing; it does not follow a skeleton.",
]


@dataclass
class Finding:
    name: str
    score: float                 # 0..1, 1 is perfect
    weight: float
    detail: dict = field(default_factory=dict)
    note: str | None = None      # the fix, when there is a problem

    @property
    def ok(self) -> bool:
        return self.score >= 0.75


def _ramp(v, bad, good) -> float:
    """0 at `bad`, 1 at `good`, linear between, in either direction."""
    if good == bad:
        return 1.0
    return float(np.clip((v - bad) / (good - bad), 0.0, 1.0))


def _bone_px(skel: Skeleton, bone: str) -> float | None:
    return skel.limb_lengths().get(bone)


def _sample_points(skel: Skeleton, bone: str, n=12):
    h, t = BONES[bone]
    a, b = skel.xy(h), skel.xy(t)
    if a is None or b is None:
        return None
    s = np.linspace(0.0, 1.0, n)[:, None]
    return np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s


def segment_gap(skel: Skeleton, b1: str, b2: str) -> float | None:
    """Closest approach between two bones, in pixels. Exact, not sampled.

    Sampling points along one bone and measuring each to the other under-reports
    a crossing by up to half the sample spacing, which at a 26px limb width is
    the difference between "touching" and "clear". In 2D the minimum distance
    between two segments is zero if they cross, and otherwise attained at one
    of the four endpoints, so there is no reason to approximate it.
    """
    e1, e2 = BONES[b1], BONES[b2]
    a, b = skel.xy(e1[0]), skel.xy(e1[1])
    c, d = skel.xy(e2[0]), skel.xy(e2[1])
    if None in (a, b, c, d):
        return None
    a, b, c, d = (np.asarray(p, float) for p in (a, b, c, d))

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    d1, d2, d3, d4 = cross(a, b, c), cross(a, b, d), cross(c, d, a), cross(c, d, b)
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return 0.0                                   # they properly cross
    return float(min(
        _seg_distance(np.array([c[0]]), np.array([c[1]]), a[0], a[1], b[0], b[1])[0],
        _seg_distance(np.array([d[0]]), np.array([d[1]]), a[0], a[1], b[0], b[1])[0],
        _seg_distance(np.array([a[0]]), np.array([a[1]]), c[0], c[1], d[0], d[1])[0],
        _seg_distance(np.array([b[0]]), np.array([b[1]]), c[0], c[1], d[0], d[1])[0]))


def limb_thickness(matte: np.ndarray, skel: Skeleton, bone: str,
                   samples=7, reach=90) -> float | None:
    """How wide the subject is across a bone, measured off the matte.

    Separation has to be judged against limb width: two bones 20px apart are
    touching if the limbs are 40px thick and clear if they are 8px thick.
    """
    pts = _sample_points(skel, bone, samples + 2)
    if pts is None:
        return None
    h, t = BONES[bone]
    a, b = np.asarray(skel.xy(h)), np.asarray(skel.xy(t))
    v = b - a
    L = float(np.hypot(*v))
    if L < 1e-6:
        return None
    nx, ny = -v[1] / L, v[0] / L
    H, W = matte.shape
    widths = []
    for p in pts[1:-1]:
        run = 0
        for sgn in (1, -1):
            for k in range(1, reach):
                x = int(round(p[0] + nx * k * sgn))
                y = int(round(p[1] + ny * k * sgn))
                if not (0 <= x < W and 0 <= y < H) or matte[y, x] < 0.5:
                    break
                run += 1
        widths.append(run)
    return float(np.median(widths)) if widths else None


# ---- the checks -------------------------------------------------------------
def check_detection(skel: Skeleton, min_conf=0.5) -> Finding:
    rel = skel.reliability(min_conf)
    ok = set(rel["bones_ok"])
    score = len(ok) / len(BONES)
    missing = [b for b in BONES if b not in ok]
    note = None
    if missing:
        note = ("the detector is unsure of " + ", ".join(missing) +
                ". Those limbs cannot be rigged. Get the whole body in frame, "
                "unoccluded, and square to the camera")
    return Finding("detection", score, 3.0,
                   {"bones_ok": sorted(ok), "weak": rel["bones_weak"]}, note)


def check_in_frame(skel: Skeleton, size, margin=0.015) -> Finding:
    W, H = size
    m = margin * max(W, H)
    outside = []
    for name, (x, y, c) in skel.joints.items():
        if c < 0.3:
            continue
        if x < m or y < m or x > W - m or y > H - m:
            outside.append(name)
    score = 1.0 if not outside else max(0.0, 1.0 - 0.25 * len(outside))
    note = None
    if outside:
        note = ("joints at or past the frame edge: " + ", ".join(sorted(outside)) +
                ". Anything cropped is a limb you cannot animate -- reframe with "
                "headroom above and floor below the feet")
    return Finding("in_frame", score, 2.0, {"outside": sorted(outside)}, note)


def check_foreshortening(skel: Skeleton) -> Finding:
    L = skel.limb_lengths()
    ratios, worst, worst_pair = {}, 1.0, None
    for a, b in PAIRS:
        if a in L and b in L and max(L[a], L[b]) > 1e-6:
            r = min(L[a], L[b]) / max(L[a], L[b])
            ratios[f"{a}/{b}"] = round(r, 3)
            if r < worst:
                worst, worst_pair = r, (a, b)
    if not ratios:
        return Finding("foreshortening", 0.0, 2.0, {}, "no symmetric limbs measured")
    score = _ramp(worst, 0.55, 0.90)
    note = None
    if score < 0.75:
        note = (f"{worst_pair[0]} and {worst_pair[1]} differ in length by "
                f"{(1-worst)*100:.0f}% -- the subject is turned, so that limb is "
                f"foreshortened. A 2D rig cannot rotate a limb back out of the "
                f"image plane. Stand square to the camera")
    return Finding("foreshortening", score, 2.0,
                   {"ratios": ratios, "worst": round(worst, 3)}, note)


def check_separation(skel: Skeleton, matte: np.ndarray) -> Finding:
    worst, worst_pair, detail = 1e9, None, {}
    for b1, b2 in SEPARATE:
        gap = segment_gap(skel, b1, b2)
        if gap is None:
            continue
        t1 = limb_thickness(matte, skel, b1) or 10.0
        t2 = limb_thickness(matte, skel, b2) or 10.0
        need = (t1 + t2) / 2.0
        rel = gap / max(need, 1e-6)
        detail[f"{b1}~{b2}"] = round(rel, 2)
        if rel < worst:
            worst, worst_pair = rel, (b1, b2)
    if worst_pair is None:
        return Finding("separation", 0.5, 2.0, {}, "could not measure limb spacing")
    score = _ramp(worst, 0.35, 1.1)
    note = None
    if score < 0.75:
        note = (f"{worst_pair[0]} is touching {worst_pair[1]} "
                f"(gap is {worst:.2f} of a limb width). Overlapping parts cannot "
                f"be matted apart, so moving one drags the other. Arms away from "
                f"the body, feet apart -- an A-pose")
    return Finding("separation", score, 2.0,
                   {"gaps_in_limb_widths": detail, "worst": round(worst, 2)}, note)


def check_resolution(skel: Skeleton) -> Finding:
    L = {k: v for k, v in skel.limb_lengths().items() if skel.bone_conf(k) >= 0.5}
    if not L:
        return Finding("resolution", 0.0, 1.5, {}, "no bones to measure")
    shortest = min(L.values())
    score = _ramp(shortest, 18.0, 60.0)
    note = None
    if score < 0.75:
        note = (f"the shortest rigged bone is only {shortest:.0f}px long. A limb "
                f"needs pixels to warp cleanly -- shoot closer, or at a higher "
                f"resolution")
    return Finding("resolution", score, 1.5,
                   {"shortest_bone_px": round(shortest, 1),
                    "bone_px": {k: round(v) for k, v in L.items()}}, note)


def check_framing(skel: Skeleton, size) -> Finding:
    W, H = size
    ys = [y for (_x, y, c) in skel.joints.values() if c >= 0.3]
    if not ys:
        return Finding("framing", 0.0, 1.0, {}, "nobody found")
    frac = (max(ys) - min(ys)) / max(H, 1)
    score = _ramp(frac, 0.25, 0.65) if frac < 0.65 else 1.0
    note = None
    if score < 0.75:
        note = (f"the figure fills only {frac:.0%} of the frame height. Fill most "
                f"of it, so each limb gets the pixels it needs")
    return Finding("framing", score, 1.0, {"height_fraction": round(frac, 3)}, note)


def check_pose(skel: Skeleton) -> Finding:
    from .motion import bone_angle, wrap
    dev = {}
    for b, want in CANONICAL.items():
        a = bone_angle(skel, b)
        if a is None or skel.bone_conf(b) < 0.4:
            continue
        dev[b] = round(abs(float(wrap(a - want))), 3)
    if not dev:
        return Finding("pose", 0.0, 1.0, {"deviation_radians": {}, "worst": None},
                       "no bone is confident enough to judge the pose")
    worst = max(dev.values())
    score = _ramp(worst, 1.4, 0.35)
    note = None
    if score < 0.75:
        off = max(dev, key=dev.get)
        note = (f"the pose is far from neutral ({off} is {math.degrees(dev[off]):.0f} "
                f"degrees off standing). A neutral A-pose has the widest retarget "
                f"range; the further from it, the more extreme the warp needed to "
                f"reach any other pose")
    return Finding("pose", score, 1.0,
                   {"deviation_radians": dev, "worst": round(worst, 3)}, note)


def check_matte(matte: np.ndarray | None) -> Finding:
    if matte is None:
        return Finding("matte", 0.0, 1.5, {},
                       "the segmenter found no subject; the figure cannot be "
                       "separated from the background. Use a plainer background "
                       "with more contrast against the subject")
    cov = float((matte > 0.5).mean())
    # This had no fallback and reported "one piece" for every matte when cv2
    # was absent, which is worse than refusing to answer: a fragmented subject
    # would have passed silently.
    if _cv2 is not None:
        n, lab = _cv2.connectedComponents((matte > 0.5).astype(np.uint8))
    else:
        from ._imageops import label
        n, lab = label(matte > 0.5)
    sizes = [int((lab == i).sum()) for i in range(1, n)]
    big = [s for s in sizes if s > 0.05 * max(sum(sizes), 1)]
    parts = max(len(big), 1)
    cov_score = 1.0 if 0.06 <= cov <= 0.72 else _ramp(
        min(cov, 1 - cov), 0.01, 0.06)
    frag = 1.0 if parts == 1 else max(0.2, 1.0 - 0.3 * (parts - 1))
    score = min(cov_score, frag)
    note = None
    if parts > 1:
        note = (f"the subject matte comes back in {parts} pieces, so part of the "
                f"figure will not move with the rest. Stand clear of objects that "
                f"cut across the body")
    elif cov_score < 0.75:
        note = (f"the subject covers {cov:.1%} of the frame, which is "
                + ("too little -- shoot closer" if cov < 0.5 else "almost all of "
                   "it -- leave room around the figure"))
    return Finding("matte", score, 1.5,
                   {"coverage": round(cov, 4), "pieces": parts}, note)


def subject_sharpness(img: Image.Image, matte: np.ndarray | None = None) -> dict:
    """How crisp the subject's edges are, measured two ways.

    `image2motion.focus_cue` deliberately normalises to the sharpest thing in
    the frame, because it is asking which parts are nearer than which. That
    normalisation makes it blind to the question here, which is whether the
    whole picture is soft -- a uniformly blurred photo still has a sharpest
    region.

    What matters for warping is edge *width*: a crisp edge spans a pixel or
    two, a blurred one spans ten. `ratio` measures that by comparing detail
    finer than r against detail finer than 4r, which cancels out how much edge
    content the subject happens to have -- so flat illustration and a busy
    photograph are judged on the same scale. Past a blur wider than the outer
    band the ratio stops being meaningful and drifts back up, so `energy`, the
    un-normalised high-frequency level, floors it: that term is strictly
    monotone in blur for any content, and sits permissive enough to bite only
    when a frame is destroyed.
    """
    g = _luma(np.asarray(img.convert("RGB"), np.float32) / 255.0)
    r = max(2, int(round(min(img.size) / 320.0)))
    hf = np.abs(g - _box(g, r))
    mid = np.abs(g - _box(g, r * 4))
    sel = ((matte > 0.5) if (matte is not None and (matte > 0.5).any())
           else np.ones_like(g, bool))
    e = float(hf[sel].mean())
    m = float(mid[sel].mean())
    return {"ratio": 0.0 if m < 1e-5 else e / m, "energy": e, "radius_px": r}


def check_sharpness(img: Image.Image, matte: np.ndarray | None) -> Finding:
    s = subject_sharpness(img, matte)
    score = min(_ramp(s["ratio"], EDGE_BAD, EDGE_GOOD),
                _ramp(s["energy"], ENERGY_BAD, ENERGY_GOOD))
    note = None
    if score < 0.75:
        note = (f"the subject is soft (edge crispness {s['ratio']:.2f}). Motion "
                f"blur or missed focus becomes smear once a limb is warped -- "
                f"faster shutter, and hold still")
    return Finding("sharpness", score, 1.0,
                   {"edge_ratio": round(s["ratio"], 4),
                    "hf_energy": round(s["energy"], 5)}, note)


def check_background(img: Image.Image, matte: np.ndarray | None) -> Finding:
    if matte is None:
        return Finding("background", 1.0, 0.5, {}, None)
    a = np.asarray(img.convert("RGB"), np.float32)
    g = a.mean(axis=2)
    sub = (matte > 0.5).astype(np.uint8)
    # Without cv2 this check used to return a free pass. It now measures.
    if _cv2 is not None:
        ring = _cv2.dilate(sub, np.ones((3, 3), np.uint8), iterations=12) - sub
    else:
        from ._imageops import dilate
        ring = dilate(sub > 0, 12).astype(np.uint8) - sub
    if ring.sum() < 50:
        return Finding("background", 1.0, 0.5, {}, None)
    vals = g[ring > 0]
    sd = float(vals.std())
    score = _ramp(sd, 55.0, 12.0)
    note = None
    if score < 0.75:
        note = (f"the background right behind the figure is busy (variation "
                f"{sd:.0f}/255). Whatever a limb uncovers has to be invented, and "
                f"it shows most against detail. Use a plainer backdrop")
    return Finding("background", score, 0.5, {"edge_variation": round(sd, 1)}, note)


# ---- the report -------------------------------------------------------------
def preflight(path, min_conf=0.5, max_width=1400, skeleton: Skeleton | None = None,
              matte: np.ndarray | None = None) -> dict:
    """Measure a candidate photograph against everything that makes a rig work.

    Pass `skeleton` to skip detection, for a subject the detector will not
    find -- drawn or painted figures, most of all. The geometry checks are
    not specific to photographs; only the detector is.
    """
    from .image2motion import subject_matte
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, max(1, round(img.height * max_width / img.width))),
                         Image.LANCZOS)
    rows = detect_pose(os.path.abspath(path)) if skeleton is None else []
    people = (rows[0].get("people") if rows else None) or []
    if skeleton is None and not people:
        return {"file": os.path.basename(str(path)), "size": list(img.size),
                "score": 0.0, "verdict": "unusable", "people": 0,
                "can_walk": False, "upper_body_bones": 0, "lower_body_bones": 0,
                "findings": [], "shot_guide": SHOT_GUIDE,
                "problems": [
                    "no body found. The detector is trained on photographs of "
                    "people, so drawings, flat illustration, figures in heavy "
                    "costume and very small or heavily occluded subjects come "
                    "back empty. For a photograph, reshoot with the whole body "
                    "visible and square to the camera; for artwork, skip "
                    "detection and author the skeleton by hand with "
                    "Skeleton.from_points({...})"]}

    skel = skeleton if skeleton is not None else Skeleton.from_row(rows[0])
    sx = img.width / max(skel.size[0] or img.width, 1)
    sy = img.height / max(skel.size[1] or img.height, 1)
    skel = Skeleton({k: (x * sx, y * sy, c) for k, (x, y, c) in skel.joints.items()},
                    (img.width, img.height))
    people = people or [1]

    if matte is None:
        m = subject_matte(img)
        matte = (np.clip(np.max(np.stack(m["masks"]), axis=0), 0, 1)
                 if m["masks"] else None)
    if matte is not None and matte.shape != (img.height, img.width):
        matte = np.asarray(Image.fromarray((matte * 255).astype(np.uint8))
                           .resize(img.size, Image.BILINEAR), np.float32) / 255.0

    fs = [check_detection(skel, min_conf),
          check_in_frame(skel, img.size),
          check_foreshortening(skel),
          check_resolution(skel),
          check_framing(skel, img.size),
          check_pose(skel),
          check_matte(matte),
          check_sharpness(img, matte),
          check_background(img, matte)]
    if matte is not None:
        fs.insert(3, check_separation(skel, matte))

    return {"file": os.path.basename(str(path)), "size": list(img.size),
            "people": len(people), **score_findings(fs, skel.reliability(min_conf))}


def score_findings(fs: list[Finding], rel: dict) -> dict:
    """Turn measurements into a verdict. Pure, so it can be tested directly.

    The checks are not peers: detection is a precondition, not a contributor.
    Without it a frame can still score well on sharpness, matte and framing and
    average its way to "marginal" when nothing can be rigged from it at all.
    So the weighted mean is reported as-is, and then capped on the structural
    facts, with the cap that bit named rather than silently applied.
    """
    total = sum(f.weight for f in fs)
    mean = sum(f.score * f.weight for f in fs) / max(total, 1e-6)
    problems = [f.note for f in sorted(fs, key=lambda f: f.score) if f.note]

    upper, lower = rel["upper_body"], rel["lower_body"]
    ceiling, limit = 1.0, None
    if upper < 2:
        ceiling, limit = 0.45, ("fewer than two upper-body bones are confident, "
                                "so there is no torso to rig")
    elif lower < 4:
        ceiling, limit = 0.68, (f"only {lower}/4 leg bones are confident: "
                                f"upper-body motion is available, standing and "
                                f"walking are not")
    elif len(rel["bones_ok"]) < len(BONES):
        ceiling, limit = 0.84, (f"{len(BONES) - len(rel['bones_ok'])} bone(s) "
                                f"still unconfident, so not every limb will move")
    # "Ready" has to mean nothing is wrong. A single badly failing check is
    # not something a good average should be able to hide: the drawn figure
    # that scored 0.89 with its arms against its torso is precisely the case
    # that needed a depth-sorted warp before it stopped shattering.
    bad = [f.name for f in fs if f.score < 0.5]
    if bad and ceiling > 0.84:
        ceiling, limit = 0.84, (f"{', '.join(bad)} failed outright; the rig will "
                                f"work but that part of it needs watching")
    score = min(mean, ceiling)
    if limit and score < mean:
        problems.insert(0, limit)
    verdict = ("ready" if score >= 0.85 else "usable" if score >= 0.7 else
               "marginal" if score >= 0.5 else "unusable")
    return {
        "score": round(score, 3), "verdict": verdict,
        "weighted_mean": round(mean, 3), "capped_by": limit,
        "can_walk": lower >= 4,
        "upper_body_bones": upper, "lower_body_bones": lower,
        "findings": [{"check": f.name, "score": round(f.score, 3),
                      "ok": f.ok, **f.detail} for f in fs],
        "problems": problems,
        "shot_guide": SHOT_GUIDE if score < 0.85 else [],
    }


def format_preflight(d: dict) -> str:
    head = (f"rig preflight  {d['file']}  "
            f"{d.get('size', ['?', '?'])[0]}x{d.get('size', ['?', '?'])[1]}")
    lines = [head, f"  score {d['score']:.2f}  ->  {d['verdict'].upper()}"
                   f"   walkable: {'yes' if d.get('can_walk') else 'no'}"]
    for f in d["findings"]:
        mark = "ok  " if f["ok"] else "FAIL"
        lines.append(f"    {mark} {f['check']:<15} {f['score']:.2f}")
    if d["problems"]:
        lines.append("  fix, worst first:")
        lines += [f"    - {p}" for p in d["problems"]]
    if d.get("shot_guide"):
        lines.append("  how to shoot one that rigs:")
        lines += [f"    * {g}" for g in d["shot_guide"]]
    return "\n".join(lines)


def rank(paths, **kw) -> dict:
    """Preflight several candidates and say which to use.

    This is the point of doing it beforehand: shoot a handful of tests, rank
    them, and commit the session to the framing that actually rigs.
    """
    out = []
    for p in paths:
        try:
            out.append(preflight(p, **kw))
        except Exception as e:
            out.append({"file": os.path.basename(str(p)), "score": 0.0,
                        "verdict": "unusable", "problems": [f"{type(e).__name__}: {e}"],
                        "findings": []})
    out.sort(key=lambda d: -d["score"])
    best = out[0] if out else None
    return {"ranked": out,
            "best": best["file"] if best else None,
            "best_score": best["score"] if best else 0.0,
            "usable": [d["file"] for d in out if d["score"] >= 0.7]}
