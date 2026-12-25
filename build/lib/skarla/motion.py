# SPDX-License-Identifier: AGPL-3.0-or-later
"""Motion transfer: read a performance out of footage, drive a rig with it.

A reference clip of someone walking contains a walk. The walk is not in their
pixels, it is in the *angles* their bones hold over time -- and angles are
portable in a way positions are not. A tall person's hip swings through the
same arc as a short person's; only the radius differs. So this module reads
joint positions from reference footage, converts them to bone angles, and
replays those angles on whatever rig you point it at.

That is the whole trick, and it is why retargeting works across bodies:

  positions   belong to the performer. Copying them makes a short character
              stretch to a tall one's stride and tear off its own hips
  angles      belong to the motion. Copying them gives the same walk at the
              target's own proportions

The borrowed thing is the movement. The body stays whoever's rig it is, which
is also what keeps this on the right side of the likeness line: you are not
wearing someone's face, you are using their timing.

Three things have to be handled or the result jitters:

  confidence  a detector that loses a knee for four frames reports it with a
              low score rather than omitting it. Those frames are dropped and
              interpolated across, not averaged in
  wrapping    an angle crossing +/-pi jumps by 2pi. Smoothing the raw numbers
              puts a spike there, so smoothing happens on sin and cos
  accumulation forward kinematics composes down the chain, so a bone's own
              angle is its desired world angle minus everything its ancestors
              already contributed
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field

import numpy as np

from .puppet import BONES, PARENT, Skeleton, detect_pose

TWO_PI = 2.0 * math.pi


def wrap(a):
    """Fold an angle into (-pi, pi]."""
    return (np.asarray(a) + math.pi) % TWO_PI - math.pi


def ancestors(bone: str) -> list[str]:
    out, p = [], PARENT.get(bone)
    while p is not None:
        out.append(p)
        p = PARENT.get(p)
    return out


def chain_order() -> list[str]:
    """Bones parents-first, so a child can read its ancestors' solved angles."""
    return sorted(BONES, key=lambda b: len(ancestors(b)))


# ---- angles out of a skeleton -----------------------------------------------
def bone_angle(skel: Skeleton, bone: str) -> float | None:
    """Direction a bone points, in image coordinates where +y is down.

    Straight down is +pi/2, straight right is 0.
    """
    h, t = BONES[bone]
    a, b = skel.xy(h), skel.xy(t)
    if a is None or b is None:
        return None
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return float(math.atan2(dy, dx))


def rest_angles(skel: Skeleton) -> dict[str, float]:
    """Every bone's direction in the rig's own rest pose."""
    out = {}
    for b in BONES:
        a = bone_angle(skel, b)
        if a is not None:
            out[b] = a
    return out


# ---- a clip of motion -------------------------------------------------------
@dataclass
class MotionClip:
    """Bone angles over time, plus root travel, read from reference footage."""
    fps: float
    times: np.ndarray
    angles: dict[str, np.ndarray] = field(default_factory=dict)   # unwrapped
    quality: dict[str, float] = field(default_factory=dict)       # 0..1 usable
    root: np.ndarray | None = None          # (N, 2), in spine-lengths
    rest: dict[str, float] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0

    @property
    def bones(self) -> list[str]:
        return [b for b in self.angles if self.quality.get(b, 0) > 0]

    def at(self, t: float, bone: str) -> float:
        """The bone's angle at an arbitrary time, linearly interpolated.

        Angles are stored unwrapped precisely so this interpolation is safe;
        interpolating wrapped angles across the +/-pi seam swings the limb the
        long way round.
        """
        a = self.angles.get(bone)
        if a is None or len(a) == 0:
            return 0.0
        return float(np.interp(t, self.times, a))

    def root_at(self, t: float) -> tuple[float, float]:
        if self.root is None or len(self.root) == 0:
            return (0.0, 0.0)
        return (float(np.interp(t, self.times, self.root[:, 0])),
                float(np.interp(t, self.times, self.root[:, 1])))

    def describe(self) -> dict:
        usable = self.bones
        lower = [b for b in usable if b in ("l_thigh", "l_shin", "r_thigh", "r_shin")]
        notes = []
        if not usable:
            notes.append("no bone was tracked reliably; this footage cannot drive a rig")
        if len(lower) < 4:
            notes.append(f"only {len(lower)}/4 leg bones tracked -- a walk taken from "
                         f"this clip will be incomplete. Use footage with the whole "
                         f"body in frame and unoccluded")
        swing = {b: round(float(np.ptp(self.angles[b])), 3) for b in usable}
        still = [b for b, v in swing.items() if v < 0.05]
        if still and len(still) == len(usable):
            notes.append("nothing moves in this clip")
        if not notes:
            notes.append("clip is usable: all four leg bones and the upper body tracked")
        return {"frames": len(self.times), "fps": round(self.fps, 2),
                "duration": round(self.duration, 3),
                "bones_tracked": usable,
                "quality": {b: round(self.quality[b], 3) for b in usable},
                "swing_radians": swing, "notes": notes}


def _clean(series: np.ndarray, valid: np.ndarray, win: int) -> tuple[np.ndarray, float]:
    """Interpolate the dropouts, smooth on sin/cos, return an unwrapped angle.

    Smoothing the raw angle puts a spike wherever the signal crosses +/-pi.
    Smoothing its sine and cosine instead is continuous everywhere, and the
    angle comes back out of atan2.
    """
    n = len(series)
    q = float(valid.mean()) if n else 0.0
    if q <= 0:
        return np.zeros(n, np.float32), 0.0
    idx = np.arange(n)
    s, c = np.sin(series), np.cos(series)
    if not valid.all():
        s = np.interp(idx, idx[valid], s[valid])
        c = np.interp(idx, idx[valid], c[valid])
    if win > 1 and n > win:
        k = np.ones(win, np.float64) / win
        norm = np.convolve(np.ones(n), k, mode="same")
        s = np.convolve(s, k, mode="same") / norm
        c = np.convolve(c, k, mode="same") / norm
    return np.unwrap(np.arctan2(s, c)).astype(np.float32), q


MIRROR = {"l_upperarm": "r_upperarm", "l_forearm": "r_forearm",
          "l_thigh": "r_thigh", "l_shin": "r_shin"}
MIRROR.update({v: k for k, v in MIRROR.items()})


def read_motion(source, stride=1, smooth=0.12, min_conf=0.3, mirror=False,
                fps=None, rows=None) -> MotionClip:
    """Read a motion clip from reference footage (or from detector rows).

    `smooth` is in seconds. `min_conf` is the detector confidence below which
    a joint is treated as missing rather than believed.
    """
    rows = rows if rows is not None else detect_pose(source, stride=stride)
    if not rows:
        raise ValueError("no frames decoded from that reference")
    skels = [Skeleton.from_row(r) for r in rows]
    times = np.array([float(r.get("time", i)) for i, r in enumerate(rows)], np.float64)
    # A directory of frames has no timestamps, so the analyser reports the frame
    # index as the time. Taken literally that reads 40 frames as 39 seconds at
    # 1fps. Indices are exactly arange, which a real timeline never is -- except
    # for genuine 1fps footage, where you should pass fps= yourself.
    looks_like_indices = (len(times) > 1
                          and np.allclose(times, np.arange(len(times)), atol=1e-6))
    if looks_like_indices or (len(times) > 1 and times[-1] <= times[0]):
        times = np.arange(len(rows), dtype=np.float64) / float(fps or 30.0)
        fps = fps or 30.0
    # n samples span n-1 intervals; dividing by n puts the rate out by a frame.
    got_fps = fps or ((len(times) - 1) / max(times[-1] - times[0], 1e-6)
                      if len(times) > 1 else 30.0)
    win = max(1, int(round(smooth * got_fps)))

    raw: dict[str, np.ndarray] = {}
    valid: dict[str, np.ndarray] = {}
    for b in BONES:
        h, t = BONES[b]
        a = np.zeros(len(skels), np.float64)
        v = np.zeros(len(skels), bool)
        for i, sk in enumerate(skels):
            ang = bone_angle(sk, b)
            ok = (ang is not None and sk.conf(h) >= min_conf and sk.conf(t) >= min_conf)
            a[i] = ang if ang is not None else 0.0
            v[i] = ok
        raw[b], valid[b] = a, v

    angles, quality = {}, {}
    for b in BONES:
        src = MIRROR.get(b, b) if mirror else b
        cleaned, q = _clean(raw[src], valid[src], win)
        angles[b] = cleaned
        quality[b] = q

    # Root travel, measured in spine lengths so it transfers across body sizes.
    root = np.zeros((len(skels), 2), np.float32)
    for i, sk in enumerate(skels):
        r = sk.xy("root") or sk.xy("neck_1")
        L = sk.limb_lengths().get("spine") or 1.0
        if r:
            root[i] = (r[0] / L, r[1] / L)
    if len(root) and np.any(root):
        root -= root[0]

    rest = {b: float(angles[b][0]) for b in BONES if quality[b] > 0}
    return MotionClip(fps=float(got_fps), times=times, angles=angles,
                      quality=quality, root=root, rest=rest)


# ---- driving a rig with it --------------------------------------------------
def retarget(clip: MotionClip, target: Skeleton, mode="absolute", loop=True,
             speed=1.0, amp=1.0, root_motion="none", min_quality=0.25,
             bones=None):
    """Turn a motion clip into a driver function for `puppet.animate`.

    mode="absolute" puts the target's bones where the reference's bones were:
      the actual pose is transferred, which is what you want for a walk.
    mode="delta" applies only the reference's *change* from its own rest pose,
      so the target keeps its own stance and merely moves like the reference.

    Forward kinematics composes down the chain, so each bone's own angle is
    its desired world angle minus the rest direction minus everything its
    ancestors have already contributed. Solving parents first makes that one
    pass.
    """
    rest = rest_angles(target)
    order = chain_order()
    use = [b for b in (bones or order)
           if clip.quality.get(b, 0.0) >= min_quality and b in rest]
    t0 = float(clip.times[0]) if len(clip.times) else 0.0
    dur = clip.duration
    spine_px = target.limb_lengths().get("spine") or 1.0

    def driver(t, amp=amp, **_):
        u = t0 + (t * speed)
        if loop and dur > 0:
            u = t0 + ((t * speed) % dur)
        solved: dict[str, float] = {}
        for b in order:
            if b not in use:
                solved[b] = 0.0
                continue
            desired = clip.at(u, b)
            if mode == "delta":
                desired = rest[b] + (desired - clip.rest.get(b, desired))
            acc = sum(solved.get(a, 0.0) for a in ancestors(b))
            solved[b] = float(wrap(desired - rest[b] - acc))
        out = {b: v * amp for b, v in solved.items() if v}
        if root_motion != "none":
            rx, ry = clip.root_at(u)
            if root_motion in ("full", "horizontal"):
                out["_dx"] = rx * spine_px * amp
            if root_motion in ("full", "vertical"):
                out["_dy"] = ry * spine_px * amp
        return out

    driver.clip = clip
    driver.bones = use
    return driver


def transfer(reference, target: Skeleton, **kw):
    """Read reference footage and return a driver for a target rig, in one call."""
    read_kw = {k: kw.pop(k) for k in ("stride", "smooth", "min_conf", "mirror",
                                      "fps", "rows") if k in kw}
    clip = read_motion(reference, **read_kw)
    return retarget(clip, target, **kw), clip
