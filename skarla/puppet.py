# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rig a flat image as an articulated puppet and give it motion.

A still of a figure is not a picture of a person, it is a picture of a person
*in one pose*. If you know where the joints are, you can treat the pixels as a
skin stretched over a skeleton, move the skeleton, and carry the pixels with
it. That is how Character Animator, Live2D and Spine work, and it needs no
generative model at all -- it is a mesh deformation, which is cheap, exact and
repeatable.

The pipeline:

  skeleton   joints from Vision's body-pose detector, or authored by hand
  skin       a grid mesh over the subject, each vertex weighted to the bones
             near it (linear blend skinning)
  pose       forward kinematics: rotating a bone rotates its descendants
  warp       the deformed mesh is rasterised with the source image as texture,
             which gives an exact inverse mapping and no scatter holes
  fill       whatever the limb uncovers is filled from the background

## What this can and cannot do

It moves pixels that exist. It cannot invent pixels that do not.

  works     waving, gesturing, leaning, weight shifts, head turns, breathing,
            a step in place, anything roughly in the image plane
  marginal  large limb rotation that exposes much of the body's far side
  fails     standing up from seated, walking across frame, turning around --
            these need the subject's hidden geometry and the background behind
            them, neither of which is in a single photograph

`Skeleton.reliability()` exists because this failure is predictable before you
render: if the detector reports a hip joint at confidence 0.22, that joint is
a guess, and a limb rigged to it will flail. Better to say so than to animate
garbage convincingly.

## Likeness

Point this at a character, an illustration, or your own likeness with your
consent. There is deliberately no helper here for making an identifiable
person you do not have permission from appear to do something they did not
do; see the likeness sections of VOICE.md and AVATAR.md.
"""
from __future__ import annotations
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .image2motion import fill_holes, _resize

try:
    import cv2 as _cv2
except Exception:                                    # pragma: no cover
    _cv2 = None

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_SRC = os.path.join(HERE, "_pose.swift")
CACHE = os.path.expanduser("~/.cache/skarla")

# A humanoid in the joint names Vision uses. (parent_joint, child_joint).
BONES: dict[str, tuple[str, str]] = {
    "spine":      ("root", "neck_1"),
    "neck":       ("neck_1", "head"),
    "l_upperarm": ("left_shoulder_1", "left_forearm"),
    "l_forearm":  ("left_forearm", "left_hand"),
    "r_upperarm": ("right_shoulder_1", "right_forearm"),
    "r_forearm":  ("right_forearm", "right_hand"),
    "l_thigh":    ("left_upLeg", "left_leg"),
    "l_shin":     ("left_leg", "left_foot"),
    "r_thigh":    ("right_upLeg", "right_leg"),
    "r_shin":     ("right_leg", "right_foot"),
}

# Which bone hangs off which. A rotation propagates down this tree.
PARENT: dict[str, str | None] = {
    "spine": None, "neck": "spine",
    "l_upperarm": "spine", "l_forearm": "l_upperarm",
    "r_upperarm": "spine", "r_forearm": "r_upperarm",
    "l_thigh": "spine", "l_shin": "l_thigh",
    "r_thigh": "spine", "r_shin": "r_thigh",
}

# Painter's depth per bone, larger is nearer the camera. Where two limbs land
# on the same pixel something has to win; without this the triangles overwrite
# each other in mesh order and the overlap shatters into a mosaic.
BONE_DEPTH: dict[str, float] = {
    "l_thigh": 0.30, "l_shin": 0.32, "r_thigh": 0.34, "r_shin": 0.36,
    "spine": 0.50, "neck": 0.55,
    "l_upperarm": 0.70, "l_forearm": 0.74,
    "r_upperarm": 0.72, "r_forearm": 0.76,
}

UPPER_BODY = ("spine", "neck", "l_upperarm", "l_forearm", "r_upperarm", "r_forearm")
LOWER_BODY = ("l_thigh", "l_shin", "r_thigh", "r_shin")


# ---- detection --------------------------------------------------------------
def _pose_binary() -> str | None:
    if not os.path.exists(POSE_SRC) or not shutil.which("swiftc"):
        return None
    out = os.path.join(CACHE, "pose")
    try:
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(POSE_SRC):
            return out
        os.makedirs(CACHE, exist_ok=True)
        r = subprocess.run(["swiftc", "-O", "-o", out, POSE_SRC],
                           capture_output=True, timeout=300)
        return out if r.returncode == 0 and os.path.exists(out) else None
    except Exception:
        return None


def detect_pose(source, stride=1) -> list[dict]:
    """Per-frame body-pose rows for an image, a video or a frame directory."""
    b = _pose_binary()
    if b is None:
        raise RuntimeError("body pose needs macOS with swiftc (Vision). Build a "
                           "Skeleton by hand instead: Skeleton.from_points({...}).")
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "pose.jsonl")
        r = subprocess.run([b, os.path.abspath(source), out, str(int(stride))],
                           capture_output=True, timeout=1800)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"pose detection failed: {r.stderr.decode()[:300]}")
        with open(out) as fh:
            return [json.loads(l) for l in fh if l.strip()]


# ---- the skeleton -----------------------------------------------------------
@dataclass
class Skeleton:
    """Joints in pixel coordinates, origin top-left, with a confidence each."""
    joints: dict[str, tuple[float, float, float]]
    size: tuple[int, int] = (0, 0)

    @classmethod
    def from_row(cls, row: dict, person=0) -> "Skeleton":
        """Convert one detector row. Vision's origin is bottom-left; ours is not."""
        people = row.get("people") or []
        if not people:
            return cls({}, (int(row.get("width", 0)), int(row.get("height", 0))))
        w, h = int(row["width"]), int(row["height"])
        js = {}
        for name, (x, y, c) in people[person]["joints"].items():
            js[name] = (float(x) * w, (1.0 - float(y)) * h, float(c))
        return cls(js, (w, h))

    @classmethod
    def from_points(cls, points: dict, size=(0, 0)) -> "Skeleton":
        """Author a skeleton by hand: {"head": (x, y), ...} in pixels."""
        js = {k: (float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else 1.0)
              for k, v in points.items()}
        return cls(js, size)

    # -- queries -------------------------------------------------------------
    def xy(self, name) -> tuple[float, float] | None:
        j = self.joints.get(name)
        return None if j is None else (j[0], j[1])

    def conf(self, name) -> float:
        j = self.joints.get(name)
        return 0.0 if j is None else j[2]

    def bone_conf(self, bone) -> float:
        a, b = BONES[bone]
        return min(self.conf(a), self.conf(b))

    def present_bones(self, min_conf=0.5) -> list[str]:
        return [b for b in BONES if self.bone_conf(b) >= min_conf]

    def limb_lengths(self) -> dict[str, float]:
        """Bone lengths in pixels -- the 'body size' a rig is built from."""
        out = {}
        for b, (a, c) in BONES.items():
            pa, pc = self.xy(a), self.xy(c)
            if pa and pc:
                out[b] = float(math.hypot(pc[0] - pa[0], pc[1] - pa[1]))
        return out

    def proportions(self) -> dict[str, float]:
        """Limb lengths relative to the spine, which is scale invariant."""
        L = self.limb_lengths()
        ref = L.get("spine") or (max(L.values()) if L else 1.0) or 1.0
        return {k: round(v / ref, 3) for k, v in L.items()}

    def reliability(self, min_conf=0.5) -> dict:
        """What can honestly be rigged from this detection, and what cannot.

        A joint the detector is unsure of is a guess, and a limb rigged to a
        guess flails. Reporting it beats animating something plausible-looking
        on top of invented geometry.
        """
        weak = {b: round(self.bone_conf(b), 3)
                for b in BONES if self.bone_conf(b) < min_conf}
        have_upper = [b for b in UPPER_BODY if self.bone_conf(b) >= min_conf]
        have_lower = [b for b in LOWER_BODY if self.bone_conf(b) >= min_conf]
        notes = []
        if not have_lower:
            notes.append(
                "no reliable lower body: the legs are occluded, cropped or folded. "
                "Standing, walking or any weight transfer is not recoverable from "
                "this image -- those pixels do not exist in it. Upper-body motion "
                "(gesture, lean, head turn) is still available.")
        elif len(have_lower) < 4:
            notes.append(f"partial lower body ({len(have_lower)}/4 bones); keep leg "
                         f"motion small or the weak joints will swing wrongly")
        if not have_upper:
            notes.append("no reliable upper body; this image cannot be rigged")
        if not notes:
            notes.append("full skeleton: upper and lower body are both riggable")
        return {"bones_ok": self.present_bones(min_conf),
                "bones_weak": weak,
                "upper_body": len(have_upper), "lower_body": len(have_lower),
                "notes": notes}


# ---- skinning ---------------------------------------------------------------
def _seg_distance(px, py, ax, ay, bx, by):
    """Distance from each point to a segment, vectorised."""
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-9:
        return np.hypot(px - ax, py - ay)
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


def skin_weights(verts: np.ndarray, skel: Skeleton, bones: list[str],
                 falloff=3.2, keep=2) -> np.ndarray:
    """Weight every mesh vertex to the bones nearest it.

    Inverse-distance weighting over the few closest bones. Keeping only a few
    stops a hand being faintly dragged by the opposite thigh, which is what
    makes naive global weighting wobble.
    """
    n, m = len(verts), len(bones)
    if m == 0:
        return np.zeros((n, 0), np.float32)
    d = np.empty((n, m), np.float32)
    for k, b in enumerate(bones):
        a, c = BONES[b]
        (ax, ay), (cx, cy) = skel.xy(a), skel.xy(c)
        d[:, k] = _seg_distance(verts[:, 0], verts[:, 1], ax, ay, cx, cy)
    w = 1.0 / np.power(d + 1.0, falloff)
    if keep and m > keep:
        cut = np.partition(w, m - keep, axis=1)[:, m - keep][:, None]
        w = np.where(w >= cut, w, 0.0)
    s = w.sum(axis=1, keepdims=True)
    return (w / np.maximum(s, 1e-9)).astype(np.float32)


def _rot_about(cx, cy, theta) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, cx - c * cx + s * cy],
                     [s,  c, cy - s * cx - c * cy],
                     [0,  0, 1]], np.float32)


def bone_transforms(skel: Skeleton, angles: dict, bones: list[str]) -> dict:
    """Forward kinematics: a bone's transform is its parent's, then its own turn."""
    out: dict[str, np.ndarray] = {}
    ident = np.eye(3, dtype=np.float32)

    def resolve(b: str) -> np.ndarray:
        if b in out:
            return out[b]
        p = PARENT.get(b)
        parent_T = resolve(p) if (p in bones and p is not None) else ident
        head = skel.xy(BONES[b][0])
        if head is None:
            out[b] = parent_T
            return parent_T
        out[b] = parent_T @ _rot_about(head[0], head[1], float(angles.get(b, 0.0)))
        return out[b]

    for b in bones:
        resolve(b)
    return out


def posed_joints(skel: Skeleton, angles: dict, bones: list[str]) -> dict:
    """Where every joint ends up under a pose.

    A joint is carried by the bone it is the tail of, so it inherits that
    bone's full transform; a joint that heads a root bone does not move.
    """
    T = bone_transforms(skel, angles, bones)
    out = {}
    for name, (x, y, c) in skel.joints.items():
        M = None
        for b in bones:
            if BONES[b][1] == name:
                M = T[b]
                break
        if M is None:
            p = PARENT.get(_bone_heading(name) or "", None)
            M = T.get(p) if p in T else None
        if M is None:
            out[name] = (x, y)
        else:
            v = M @ np.array([x, y, 1.0], np.float32)
            out[name] = (float(v[0]), float(v[1]))
    return out


def _bone_heading(joint: str) -> str | None:
    for b, (h, _t) in BONES.items():
        if h == joint:
            return b
    return None


# ---- mesh warp --------------------------------------------------------------
def _raster_warp(src: np.ndarray, vs: np.ndarray, vd: np.ndarray,
                 tris: np.ndarray, shape, depth=None) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise the deformed mesh, texturing from the source image.

    Going the other way -- pushing source pixels to where they land -- leaves
    scatter holes wherever the mesh stretches. Rasterising the *destination*
    triangles and interpolating source coordinates gives an exact inverse
    mapping with no holes by construction.

    `depth` gives each triangle a painter's depth and a z-buffer decides
    overlaps. Without it the last triangle in mesh order wins, so a hand
    passing a hip breaks into a mosaic of whichever fragments happened to be
    drawn later.
    """
    H, W = shape
    mx = np.full((H, W), -1.0, np.float32)
    my = np.full((H, W), -1.0, np.float32)
    zb = np.full((H, W), -1e9, np.float32)
    order = np.arange(len(tris)) if depth is None else np.argsort(depth)
    for ti in order:
        t = tris[ti]
        dz = 0.0 if depth is None else float(depth[ti])
        d = vd[t]
        s = vs[t]
        x0 = max(int(np.floor(d[:, 0].min())), 0)
        x1 = min(int(np.ceil(d[:, 0].max())) + 1, W)
        y0 = max(int(np.floor(d[:, 1].min())), 0)
        y1 = min(int(np.ceil(d[:, 1].max())) + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ax, ay = d[0]; bx, by = d[1]; cx, cy = d[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        l1 = ((by - cy) * (xx - cx) + (cx - bx) * (yy - cy)) / den
        l2 = ((cy - ay) * (xx - cx) + (ax - cx) * (yy - cy)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        if depth is not None:
            inside &= dz >= zb[y0:y1, x0:x1]
        if not inside.any():
            continue
        sx = l1 * s[0, 0] + l2 * s[1, 0] + l3 * s[2, 0]
        sy = l1 * s[0, 1] + l2 * s[1, 1] + l3 * s[2, 1]
        mx[y0:y1, x0:x1][inside] = sx[inside]
        my[y0:y1, x0:x1][inside] = sy[inside]
        if depth is not None:
            zb[y0:y1, x0:x1][inside] = dz
    valid = mx >= 0
    if _cv2 is not None:
        warped = _cv2.remap(src, np.where(valid, mx, 0), np.where(valid, my, 0),
                            _cv2.INTER_LINEAR, borderMode=_cv2.BORDER_REPLICATE)
    else:
        # Nearest-neighbour is what makes a warped limb look chewed; interpolate.
        from ._imageops import remap as _remap
        warped = _remap(src, np.where(valid, mx, 0), np.where(valid, my, 0))
    warped = warped * valid[..., None]
    return warped.astype(np.float32), valid


class Puppet:
    """An image, a matte and a skeleton, rigged so the pixels follow the bones."""

    def __init__(self, image, matte, skeleton: Skeleton, grid=(26, 38),
                 min_conf=0.5, bones=None, pad=0.12):
        self.image = (image if isinstance(image, Image.Image)
                      else Image.open(image)).convert("RGB")
        W, H = self.image.size
        self.rgb = np.asarray(self.image, np.float32)
        self.matte = np.clip(_resize(np.asarray(matte, np.float32), W, H), 0, 1)
        self.skel = skeleton
        self.bones = list(bones) if bones else skeleton.present_bones(min_conf)
        if not self.bones:
            raise ValueError("no bones are confident enough to rig; "
                             f"{skeleton.reliability(min_conf)['notes']}")

        ys, xs = np.nonzero(self.matte > 0.08)
        if len(xs) == 0:
            raise ValueError("the matte is empty")
        px, py = (xs.max() - xs.min()) * pad, (ys.max() - ys.min()) * pad
        self.box = (max(xs.min() - px, 0), max(ys.min() - py, 0),
                    min(xs.max() + px, W - 1), min(ys.max() + py, H - 1))

        gx, gy = grid
        x = np.linspace(self.box[0], self.box[2], gx + 1)
        y = np.linspace(self.box[1], self.box[3], gy + 1)
        X, Y = np.meshgrid(x, y)
        self.verts = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)
        idx = np.arange((gx + 1) * (gy + 1)).reshape(gy + 1, gx + 1)
        a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
        c, d = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
        self.tris = np.concatenate([np.stack([a, b, c], 1),
                                    np.stack([a, c, d], 1)]).astype(np.int32)
        self.weights = skin_weights(self.verts, skeleton, self.bones)
        bd = np.array([BONE_DEPTH.get(b, 0.5) for b in self.bones], np.float32)
        vdepth = self.weights @ bd
        self.tri_depth = vdepth[self.tris].mean(axis=1).astype(np.float32)
        self._bg = None

    # -- the background the limbs move over ---------------------------------
    def background(self) -> np.ndarray:
        """The plate behind the subject, filled where the subject was.

        A limb that swings away uncovers whatever was behind it. Without a
        filled plate the move punches a hole straight through the figure.
        """
        if self._bg is None:
            # Erode generously. Taking "known" as matte < 0.5 leaves the matte's
            # antialiased fringe -- a one or two pixel ring of limb colour --
            # baked into the plate, which then shows as a ghost outline of the
            # limb's original position once it swings away.
            unknown = (self.matte > 0.02).astype(np.uint8)
            if _cv2 is not None:
                unknown = _cv2.dilate(unknown, np.ones((3, 3), np.uint8), iterations=3)
            else:
                # Skipping this without cv2 put the ghost outline straight back.
                from ._imageops import dilate
                unknown = dilate(unknown > 0, 3).astype(np.uint8)
            known = (unknown == 0).astype(np.float32)
            self._bg = fill_holes(self.rgb, known)
        return self._bg

    # -- posing --------------------------------------------------------------
    def deform(self, angles: dict, offset=(0.0, 0.0), scale=1.0) -> np.ndarray:
        """Where each mesh vertex goes, under linear blend skinning."""
        T = bone_transforms(self.skel, angles, self.bones)
        v = np.concatenate([self.verts, np.ones((len(self.verts), 1), np.float32)], 1)
        out = np.zeros((len(self.verts), 2), np.float32)
        for k, b in enumerate(self.bones):
            w = self.weights[:, k]
            if not w.any():
                continue
            p = v @ T[b].T
            out += w[:, None] * p[:, :2]
        if scale != 1.0:
            cx = (self.box[0] + self.box[2]) / 2
            cy = self.box[3]                      # scale about the feet
            out = np.stack([cx + (out[:, 0] - cx) * scale,
                            cy + (out[:, 1] - cy) * scale], axis=1)
        return out + np.asarray(offset, np.float32)

    def render(self, angles: dict, offset=(0.0, 0.0), scale=1.0,
               background=True) -> Image.Image:
        """One posed frame, composited over the filled plate."""
        H, W = self.rgb.shape[:2]
        src = np.dstack([self.rgb, self.matte * 255.0]).astype(np.float32)
        vd = self.deform(angles, offset=offset, scale=scale)
        warped, valid = _raster_warp(src, self.verts, vd, self.tris, (H, W),
                                     depth=self.tri_depth)
        a = np.clip(warped[..., 3:4] / 255.0, 0, 1) * valid[..., None]
        base = self.background() if background else self.rgb
        out = base * (1 - a) + warped[..., :3] * a
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")

    def report(self, min_conf=0.5) -> dict:
        r = self.skel.reliability(min_conf)
        return {"bones_rigged": self.bones, "vertices": len(self.verts),
                "triangles": len(self.tris),
                "proportions": self.skel.proportions(), **r}


def rig_from_image(path, min_conf=0.5, grid=(26, 38), max_width=900):
    """Detect the subject and the pose in one photo and return a ready Puppet.

    Raises if the detection cannot support a rig, with the reason, rather than
    returning something that will animate into nonsense.
    """
    from .image2motion import subject_matte
    img = Image.open(path).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, max(1, round(img.height * max_width / img.width))),
                         Image.LANCZOS)
    rows = detect_pose(path)
    if not rows or not (rows[0].get("people")):
        raise ValueError("no person detected in that image")
    skel = Skeleton.from_row(rows[0])
    # The detector works on the original; the rig works on the resized copy.
    sx, sy = img.width / skel.size[0], img.height / skel.size[1]
    skel = Skeleton({k: (x * sx, y * sy, c) for k, (x, y, c) in skel.joints.items()},
                    (img.width, img.height))
    m = subject_matte(img)
    if not m["masks"]:
        raise ValueError("no subject matte available; cannot separate the figure "
                         "from its background")
    matte = np.clip(np.max(np.stack(m["masks"]), axis=0), 0, 1)
    return Puppet(img, matte, skel, grid=grid, min_conf=min_conf), skel


# ---- motion ----------------------------------------------------------------
def _sw(t, period, phase=0.0, amp=1.0):
    return amp * math.sin(2 * math.pi * (t / max(period, 1e-6) + phase))


def idle(t, period=4.0, amp=1.0) -> dict:
    """Breathing and micro-sway: what a living person does standing still."""
    return {"spine": _sw(t, period, 0.0, 0.012 * amp),
            "neck": _sw(t, period, 0.25, 0.018 * amp),
            "l_upperarm": _sw(t, period, 0.1, 0.02 * amp),
            "r_upperarm": _sw(t, period, 0.6, 0.02 * amp)}


def wave(t, period=0.9, arm="r", amp=1.0) -> dict:
    """A raised forearm waving. Upper body only, so it works on a seated shot."""
    up = -1.15 if arm == "r" else 1.15
    return {f"{arm}_upperarm": up * amp,
            f"{arm}_forearm": _sw(t, period, 0.0, 0.55 * amp) - 0.25 * amp,
            "neck": _sw(t, period * 2, 0.0, 0.05 * amp)}


def gesture(t, period=2.4, amp=1.0) -> dict:
    """Loose conversational hand movement, for a talking shot."""
    return {"l_upperarm": _sw(t, period, 0.0, 0.18 * amp) - 0.1 * amp,
            "l_forearm": _sw(t, period, 0.18, 0.30 * amp) - 0.35 * amp,
            "r_upperarm": _sw(t, period, 0.45, 0.18 * amp) + 0.1 * amp,
            "r_forearm": _sw(t, period, 0.63, 0.30 * amp) + 0.35 * amp,
            "neck": _sw(t, period * 1.7, 0.2, 0.04 * amp),
            "spine": _sw(t, period * 2.3, 0.0, 0.015 * amp)}


def walk_cycle(t, period=1.0, amp=1.0, bob=True) -> dict:
    """A walk, in the standard two-beat form.

    Legs are a half cycle apart, arms oppose the legs, the knee flexes only on
    the swing, and the body bobs twice per cycle. This is the textbook cycle;
    it is driven here by explicit curves rather than learned from footage,
    which means it is exact and free -- but it needs a rig with legs, and a
    single seated photograph does not have one.
    """
    th = 0.42 * amp
    out = {
        "l_thigh": _sw(t, period, 0.0, th),
        "r_thigh": _sw(t, period, 0.5, th),
        "l_upperarm": _sw(t, period, 0.5, 0.30 * amp),
        "r_upperarm": _sw(t, period, 0.0, 0.30 * amp),
        "l_forearm": -0.15 * amp + _sw(t, period, 0.55, 0.12 * amp),
        "r_forearm": -0.15 * amp + _sw(t, period, 0.05, 0.12 * amp),
        "spine": _sw(t, period, 0.25, 0.03 * amp),
    }
    # Knees bend on the swing-through only, never backwards on the stance leg.
    out["l_shin"] = -max(0.0, _sw(t, period, 0.25, 0.75 * amp))
    out["r_shin"] = -max(0.0, _sw(t, period, 0.75, 0.75 * amp))
    if bob:
        out["_bob"] = abs(math.sin(2 * math.pi * t / max(period, 1e-6))) * -0.012 * amp
    return out


DRIVERS = {"idle": idle, "wave": wave, "gesture": gesture, "walk": walk_cycle}


def animate(puppet: Puppet, driver="idle", duration=3.0, fps=24, name="puppet",
            amp=1.0, period=None, travel=0.0, **kw):
    """Drive a puppet with a motion generator and return it as a Scene."""
    from .anim import Scene
    fn = DRIVERS[driver] if isinstance(driver, str) else driver
    W, H = puppet.image.size
    sc = Scene(W, H, fps=fps, duration=duration, bg="#000", name=name, ss=1)

    @sc.draw
    def draw(c, t, i):
        kwargs = dict(kw)
        if period:
            kwargs["period"] = period
        ang = dict(fn(t, amp=amp, **kwargs))
        bob = ang.pop("_bob", 0.0)          # fraction of frame height
        dx = ang.pop("_dx", 0.0)            # pixels, e.g. retargeted root motion
        dy = ang.pop("_dy", 0.0)
        dx += travel * W * (t / max(duration, 1e-6))
        c.image(puppet.render(ang, offset=(dx, dy + bob * H)), 0, 0, W, H)
    return sc
