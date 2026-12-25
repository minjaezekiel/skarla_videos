# SPDX-License-Identifier: AGPL-3.0-or-later
"""A human figure, built from proportion and pose rather than from vertices.

Two things are being claimed here, and both are testable.

**It is a person, not a mannequin.** A head with eyes, nose, mouth and ears; a
hand with four fingers of three phalanges each and an opposed thumb; a foot
with toes; a visible ball at every joint so the limb reads as articulated
rather than bent. The first version of this file had none of that and was
right to be rejected: a figure with no face is a shop dummy, and no amount of
good lighting makes it a character.

**The pose is parameters.** Every angle is a named number with a declared
range, so `solve.fit` can search them: given a photograph it recovers the
stance. A diffusion model that draws a person standing has sampled a prior
over pixels and cannot tell you the hip angle; this one is fourteen degrees
because that is what matched the reference.

Proportions follow the eight-head canon scaled by `height`, so the figure is
believable at any size. `detail` buys the face and digits back out again when
the figure is forty metres away and six pixels tall.
"""
from __future__ import annotations

import numpy as np

from .. import three
from . import P, Part, asset, capsule, ground_it, mat, tapered

# Fractions of total build height. The canon as a table, rather than as magic
# numbers scattered through the builder.
NECK, SHOULDER, CHEST, HIP = 0.86, 0.82, 0.72, 0.52
UPPER_ARM, FOREARM = 0.175, 0.150
THIGH, SHIN = 0.235, 0.235
HAND, FOOT = 0.108, 0.150
HEAD_R = 0.064

POSES = ("stand", "walk", "run", "sit", "reach")
DETAIL = ("block", "standard", "fine")

# pitch degrees: (l_arm, r_arm, l_leg, r_leg, elbow, knee, lean)
_POSE = {
    "stand": (4.0, -4.0, 2.0, -2.0, 8.0, 4.0, 0.0),
    "walk": (-26.0, 26.0, 24.0, -24.0, 20.0, 18.0, 3.0),
    "run": (-52.0, 52.0, 42.0, -40.0, 68.0, 62.0, 14.0),
    "sit": (16.0, 16.0, 84.0, 84.0, 46.0, 86.0, 6.0),
    "reach": (-115.0, -108.0, 2.0, -2.0, 12.0, 4.0, -4.0),
}

_SEGS = {"block": (8, 5, 10, 6), "standard": (12, 7, 18, 12),
         "fine": (18, 10, 28, 18)}


def _down(at, pitch=0.0, roll=0.0):
    """Hang a limb from `at`, swung `pitch` degrees forward.

    Limb meshes grow along +Y from the origin, so hanging one downward is a
    180-degree flip; the swing rides on top of it. Positive pitch moves the
    far end toward +Z, which is the way the figure faces.
    """
    return (three.translation(*at)
            @ three.rotation((0, 0, 1), roll)
            @ three.rotation((1, 0, 0), 180.0 - pitch))


def _ell(r, sx, sy, sz, segs, rings):
    """An ellipsoid as a mesh, so it can carry its own local transform."""
    m = three.uv_sphere(r, segs, rings)
    v = m.verts.copy()
    v[:, 0] *= sx
    v[:, 1] *= sy
    v[:, 2] *= sz
    out = three.Mesh(v, m.faces.copy())
    n = m.normals.copy()
    n[:, 0] /= max(sx, 1e-6)
    n[:, 1] /= max(sy, 1e-6)
    n[:, 2] /= max(sz, 1e-6)
    out.normals = three.normalize(n)
    return out


# -- the parts that make it a person, not a dummy ----------------------------
def _head(r, turn, skin, detail, hair_c, eye_c):
    """Cranium, jaw, brows, eyes, nose, mouth and ears. Faces +Z."""
    segs, rings, fs, fr = _SEGS[detail]
    sk = mat(skin, specular=0.16, shininess=20)
    parts = [Part(_ell(r, 0.92, 1.0, 0.96, fs, fr), sk)]
    if detail == "block":
        return [Part(p.mesh, p.material, three.rotation((0, 1, 0), turn)
                     @ p.matrix) for p in parts]

    dark = mat("#1d1a18", specular=0.2, shininess=25)
    white = mat("#f2efe9", specular=0.5, shininess=60)
    iris = mat(eye_c, specular=0.6, shininess=80)
    lip = mat("#9c5f58", specular=0.25, shininess=30)
    hair = mat(hair_c, specular=0.12, shininess=14)

    # Jaw and chin: a smaller ellipsoid pushed forward and down, which is what
    # turns a sphere into a face in profile.
    parts.append(Part(_ell(r * 0.74, 0.92, 0.80, 1.02, fs, fr), sk,
                      three.translation(0, -r * 0.42, r * 0.14)))
    # Skull cap, so the silhouette is not a bare ball from behind.
    parts.append(Part(_ell(r * 1.02, 0.94, 0.92, 0.98, fs, fr), hair,
                      three.translation(0, r * 0.18, -r * 0.06)))

    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * r * 0.36, r * 0.10, r * 0.74
        parts.append(Part(_ell(r * 0.17, 1.0, 0.92, 0.85, fs, fr), white,
                          three.translation(ex, ey, ez)))
        parts.append(Part(_ell(r * 0.085, 1.0, 1.0, 0.7, fs, fr), iris,
                          three.translation(ex, ey, ez + r * 0.11)))
        parts.append(Part(_ell(r * 0.038, 1.0, 1.0, 0.7, 8, 5), dark,
                          three.translation(ex, ey, ez + r * 0.145)))
        # Brow: a flattened bar above the socket.
        parts.append(Part(_ell(r * 0.20, 1.05, 0.22, 0.42, fs, 6), hair,
                          three.translation(ex, ey + r * 0.26, ez + r * 0.06)))
        # Ear
        parts.append(Part(_ell(r * 0.20, 0.34, 1.05, 0.72, fs, fr), sk,
                          three.translation(sx * r * 0.90, r * 0.02,
                                            -r * 0.04)))

    # Nose: a small tapered wedge, widening to the nostrils.
    parts.append(Part(tapered(r * 0.055, r * 0.12, r * 0.30, 8), sk,
                      three.translation(0, r * 0.12, r * 0.80)
                      @ three.rotation((1, 0, 0), 104.0)))
    parts.append(Part(_ell(r * 0.115, 1.0, 0.72, 0.95, fs, 6), sk,
                      three.translation(0, -r * 0.14, r * 0.85)))
    # Mouth
    parts.append(Part(_ell(r * 0.21, 1.0, 0.26, 0.34, fs, 6), lip,
                      three.translation(0, -r * 0.46, r * 0.74)))
    return [Part(p.mesh, p.material,
                 three.rotation((0, 1, 0), turn) @ p.matrix) for p in parts]


def _hand(length, skin, detail, flip=1.0):
    """Palm, four fingers of three phalanges, and an opposed thumb.

    Built growing along +Y from the wrist, like every other limb segment, so
    it attaches with the same `translation(0, len, 0)` as a forearm does.
    """
    L = float(length)
    sk = mat(skin, specular=0.16, shininess=20)
    if detail == "block":
        return [Part(_ell(L * 0.34, 0.82, 1.15, 0.52, 10, 7), sk,
                     three.translation(0, L * 0.34, 0))]
    segs, rings, _, _ = _SEGS[detail]
    palm_l = L * 0.46
    parts = [Part(_ell(palm_l * 0.78, 0.98, 1.18, 0.46, segs, rings), sk,
                  three.translation(0, palm_l * 0.62, 0))]
    fl = L - palm_l                       # total finger length
    span = L * 0.30
    for i in range(4):
        fx = (-span / 2 + span * i / 3) * flip
        # Index to little finger shorten across the hand.
        k = (1.0, 1.06, 1.0, 0.84)[i]
        r = L * 0.055 * (1.0, 1.0, 0.96, 0.86)[i]
        m = three.translation(fx, palm_l * 1.05, 0) \
            @ three.rotation((1, 0, 0), -4.0 - 3.0 * i)
        for j, frac in enumerate((0.42, 0.33, 0.25)):
            seg = fl * k * frac
            parts.append(Part(capsule(r * (1.0 - 0.13 * j), seg, segs, 4), sk,
                              m))
            m = m @ three.translation(0, seg, 0) \
                @ three.rotation((1, 0, 0), 6.0)
    # Thumb: out to the side and forward, two segments.
    tm = (three.translation(-span * 0.62 * flip, palm_l * 0.46, L * 0.03)
          @ three.rotation((0, 0, 1), 52.0 * flip)
          @ three.rotation((1, 0, 0), -26.0))
    for j, frac in enumerate((0.34, 0.27)):
        seg = fl * frac
        parts.append(Part(capsule(L * 0.062 * (1.0 - 0.14 * j), seg,
                                  segs, 4), sk, tm))
        tm = tm @ three.translation(0, seg, 0) @ three.rotation((1, 0, 0), 12.0)
    return parts


def _foot(length, skin, shoe, detail):
    """A foot pointing +Z, with toes. Grows from the ankle at the origin."""
    L = float(length)
    sh = mat(shoe, specular=0.28, shininess=34)
    if detail == "block":
        return [Part(three.box(L * 0.40, L * 0.20, L), sh,
                     three.translation(0, L * 0.10, L * 0.22))]
    segs, rings, _, _ = _SEGS[detail]
    sk = mat(skin, specular=0.16, shininess=20)
    parts = [
        Part(_ell(L * 0.30, 0.74, 0.52, 1.00, segs, rings), sh,
             three.translation(0, L * 0.15, L * 0.10)),
        Part(_ell(L * 0.24, 0.82, 0.62, 0.70, segs, rings), sh,
             three.translation(0, L * 0.20, -L * 0.10)),
    ]
    for i in range(5):
        k = (1.0, 0.92, 0.82, 0.72, 0.60)[i]
        x = (-0.13 + 0.065 * i) * L
        parts.append(Part(_ell(L * 0.052 * (0.6 + 0.4 * k), 1.0, 1.0, 1.9,
                               8, 5), sk if detail == "fine" else sh,
                          three.translation(x, L * 0.075,
                                            L * 0.36 + L * 0.03 * k)))
    return parts


@asset("figure", "A human figure: head with eyes, nose, mouth and ears, "
       "hands with fingers and a thumb, feet with toes, and a ball at every "
       "joint. Proportions follow the eight-head canon and every joint angle "
       "is a parameter, so a pose can be fitted to a reference rather than "
       "guessed. Faces +Z. Use detail='block' for crowds and distance.",
       anchors=("base", "head", "chest", "hand_l", "hand_r",
                "foot_l", "foot_r", "crown", "eye"),
       tags=("figure", "character"),
       height=P(1.75, 0.5, 2.5, "metres, heel to crown, standing"),
       build=P(1.0, 0.6, 1.8, "limb and torso thickness multiplier"),
       pose=P("stand", choices=POSES, doc="a named stance, used as the "
              "starting point for the angles below"),
       detail=P("standard", choices=DETAIL,
                doc="block omits the face and digits for crowds"),
       arm_swing=P(None, -120.0, 120.0, "degrees; overrides the pose's arms, "
                   "one forward and one back"),
       leg_stride=P(None, -90.0, 90.0, "degrees; overrides the pose's legs"),
       elbow=P(None, 0.0, 150.0, "degrees of elbow bend"),
       knee=P(None, 0.0, 150.0, "degrees of knee bend"),
       lean=P(None, -30.0, 30.0, "degrees the torso tips forward"),
       head_turn=P(0.0, -80.0, 80.0, "degrees the head turns about Y"),
       skin=P("#c89a74", doc="skin colour"),
       hair=P("#3a2a1e", doc="hair and brow colour"),
       eyes=P("#5b4632", doc="iris colour"),
       clothes=P("#3c5068", doc="torso and leg colour"),
       shoes=P("#2a2a2d", doc="footwear colour"))
def figure(height, build, pose, detail, arm_swing, leg_stride, elbow, knee,
           lean, head_turn, skin, hair, eyes, clothes, shoes):
    asked, b = float(height), float(build)
    la, ra, ll, rl, el, kn, tilt = _POSE[pose]
    if arm_swing is not None:
        la, ra = float(arm_swing), -float(arm_swing)
    if leg_stride is not None:
        ll, rl = float(leg_stride), -float(leg_stride)
    if elbow is not None:
        el = float(elbow)
    if knee is not None:
        kn = float(knee)
    if lean is not None:
        tilt = float(lean)

    # `height` means *standing* height, in every pose. Measuring the bounding
    # box of the pose as built would make a seated figure 1.75m tall -- a
    # giant who happens to be sitting. So a standing reference of the same
    # proportions is measured and its scale reused, which leaves a seated
    # figure correctly shorter and a crouched run correctly lower.
    ref = _body(1.0, b, *_POSE["stand"], 0.0, detail,
                "#000", "#000", "#000", "#000", "#000")
    rv = np.concatenate([p.world_verts() for p in ref])
    h = asked / float(rv[:, 1].max() - rv[:, 1].min())

    parts = ground_it(_body(h, b, la, ra, ll, rl, el, kn, tilt,
                            float(head_turn), detail, skin, hair, eyes,
                            clothes, shoes))

    mark = _ANCHOR_OF
    pts = {}
    for key, idx in mark.items():
        v = parts[idx].world_verts()
        pts[key] = tuple(float(x) for x in v.mean(axis=0))
    allv = np.concatenate([p.world_verts() for p in parts])
    pts["base"] = (0.0, 0.0, 0.0)
    pts["crown"] = (0.0, float(allv[:, 1].max()), 0.0)
    # Eye line: where a camera should look to meet the figure's gaze.
    hx, hy, hz = pts["head"]
    pts["eye"] = (hx, hy + h * HEAD_R * 0.10, hz + h * HEAD_R * 0.80)
    from . import Asset
    return Asset("figure", parts, {}, pts)


# Index of the part each anchor is taken from. Set by _body, which is the only
# thing that knows the build order; asserted in the tests.
_ANCHOR_OF = {"chest": 0, "head": 2}


def _body(h, b, la, ra, ll, rl, elbow, knee, tilt, head_turn, detail,
          skin, hair, eyes, clothes, shoes):
    """Every part of the figure at build height `h`. Linear in `h`.

    Written against joint *positions*, not segment lengths with fudge
    factors: the hip is at HIP*h, the neck at NECK*h, and the torso is the
    capsule between them. `capsule(r, L)` spans exactly L, so a chain of
    segments lands where the arithmetic says and nothing drifts by a radius.
    """
    global _ANCHOR_OF
    segs, rings, _, _ = _SEGS[detail]
    sk = mat(skin, specular=0.16, shininess=20)
    cl = mat(clothes, specular=0.10, shininess=12)

    torso_len = h * (NECK - HIP)
    torso_r = min(h * 0.088 * b, torso_len * 0.42)
    limb_r = h * 0.036 * b
    arm_r = h * 0.030 * b
    head_r = h * HEAD_R
    neck_len = h * 0.030
    # Shoulders have to be wider than the torso is thick, or the arms hang
    # inside the chest and the figure reads as armless from the front.
    shoulder_w = max(h * 0.215 * b, (torso_r + arm_r) * 2.05)
    hip_w = h * 0.086 * b

    spine = (three.translation(0, h * HIP, 0)
             @ three.rotation((1, 0, 0), -tilt)
             @ three.translation(0, -h * HIP, 0))

    idx = {}
    parts = []

    def add(p):
        parts.append(p)
        return len(parts) - 1

    idx["chest"] = add(Part(_ell(torso_r, 1.0, torso_len / (2 * torso_r),
                                 0.72, segs + 4, rings + 2), cl,
                            spine @ three.translation(
                                0, h * HIP + torso_len / 2, 0)))
    add(Part(capsule(arm_r * 0.95, neck_len + head_r * 0.45, segs, 4), sk,
             spine @ three.translation(0, h * NECK - neck_len * 0.3, 0)))
    head_at = spine @ three.translation(
        0, h * NECK + neck_len + head_r * 0.76, 0)
    head_parts = _head(head_r, head_turn, skin, detail, hair, eyes)
    idx["head"] = len(parts)
    for p in head_parts:
        add(Part(p.mesh, p.material, head_at @ p.matrix))

    for ax, aps in (("l", la), ("r", ra)):
        sx = (-1.0 if ax == "l" else 1.0) * shoulder_w / 2
        roll = (10.0 if ax == "l" else -10.0)
        add(Part(three.uv_sphere(arm_r * 1.3, segs, rings), cl,
                 spine @ three.translation(sx, h * SHOULDER, 0)))
        upper = spine @ _down((sx, h * SHOULDER, 0.0), aps, roll)
        add(Part(capsule(arm_r, h * UPPER_ARM, segs, rings - 1), cl, upper))
        joint = upper @ three.translation(0, h * UPPER_ARM, 0)
        add(Part(three.uv_sphere(arm_r * 1.08, segs, rings), cl, joint))
        fore = joint @ three.rotation((1, 0, 0), -float(elbow))
        add(Part(capsule(arm_r * 0.86, h * FOREARM, segs, rings - 1), sk,
                 fore))
        wrist = (fore @ three.translation(0, h * FOREARM, 0)
                 @ three.rotation((0, 1, 0), 180.0))
        idx[f"hand_{ax}"] = len(parts)
        for p in _hand(h * HAND, skin, detail,
                       flip=(-1.0 if ax == "l" else 1.0)):
            add(Part(p.mesh, p.material, wrist @ p.matrix))

    for ax, lps in (("l", ll), ("r", rl)):
        hx = (-1.0 if ax == "l" else 1.0) * hip_w / 2
        add(Part(three.uv_sphere(limb_r * 1.25, segs, rings), cl,
                 spine @ three.translation(hx, h * HIP, 0)))
        thigh = spine @ _down((hx, h * HIP, 0.0), lps, 0.0)
        add(Part(capsule(limb_r, h * THIGH, segs, rings - 1), cl, thigh))
        kj = thigh @ three.translation(0, h * THIGH, 0)
        add(Part(three.uv_sphere(limb_r * 1.05, segs, rings), cl, kj))
        shin = kj @ three.rotation((1, 0, 0), float(knee))
        add(Part(capsule(limb_r * 0.84, h * SHIN, segs, rings - 1), cl, shin))
        ankle = shin @ three.translation(0, h * SHIN, 0)
        foot_at = three.translation(*(float(v) for v in ankle[:3, 3]))
        idx[f"foot_{ax}"] = len(parts)
        for p in _foot(h * FOOT, skin, shoes, detail):
            add(Part(p.mesh, p.material, foot_at @ p.matrix))

    _ANCHOR_OF = idx
    return parts
