# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for motion transfer.

The central claim -- that angles transfer across bodies and positions do not --
is tested by round trip: known angles are applied to a rig, the posed joints
are written out in the detector's own format, read back, retargeted, and
compared against the angles we started with. That has an exact answer, so the
test asserts an exact answer.

Run: python3 tests/test_motion.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import puppet as P
from skarla import motion as M

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


BONES = list(P.BONES)
FIG = {"root": (100, 180), "neck_1": (100, 100), "head": (100, 60),
       "left_shoulder_1": (80, 110), "left_forearm": (70, 150), "left_hand": (66, 190),
       "right_shoulder_1": (120, 110), "right_forearm": (130, 150), "right_hand": (134, 190),
       "left_upLeg": (88, 182), "left_leg": (85, 240), "left_foot": (83, 298),
       "right_upLeg": (112, 182), "right_leg": (115, 240), "right_foot": (117, 298)}
TALL = {"root": (300, 300), "neck_1": (300, 140), "head": (300, 70),
        "left_shoulder_1": (268, 150), "left_forearm": (258, 185), "left_hand": (254, 218),
        "right_shoulder_1": (332, 150), "right_forearm": (342, 185), "right_hand": (346, 218),
        "left_upLeg": (272, 304), "left_leg": (266, 450), "left_foot": (262, 600),
        "right_upLeg": (328, 304), "right_leg": (334, 450), "right_foot": (338, 600)}
A = P.Skeleton.from_points(FIG, (200, 320))
B = P.Skeleton.from_points(TALL, (600, 700))


def rows_from(skel, size, poses, fps=30.0, conf=1.0, jitter=0.0, drop=None, seed=0):
    """Write a performance out in the detector's own JSON shape."""
    w, h = size
    rng = np.random.default_rng(seed)
    out = []
    for i, ang in enumerate(poses):
        j = P.posed_joints(skel, ang, BONES)
        jj = {}
        for k, (x, y) in j.items():
            if jitter:
                x += rng.normal(0, jitter); y += rng.normal(0, jitter)
            c = conf
            if drop and k in drop[0] and drop[1] <= i < drop[2]:
                c = 0.02
            jj[k] = [x / w, 1.0 - y / h, c]
        out.append({"index": i, "time": i / fps, "width": w, "height": h,
                    "people": [{"confidence": 1.0, "joints": jj}]})
    return out


def walk_poses(n=30, fps=30.0, period=1.0):
    out = []
    for i in range(n):
        a = P.walk_cycle(i / fps, period=period)
        a.pop("_bob", None)
        out.append(a)
    return out


print("\nangle arithmetic")
check("wrap folds into (-pi, pi]", abs(float(M.wrap(3 * math.pi)) - math.pi) < 1e-9
      or abs(float(M.wrap(3 * math.pi)) + math.pi) < 1e-9, str(float(M.wrap(3 * math.pi))))
check("wrap leaves a small angle alone", abs(float(M.wrap(0.3)) - 0.3) < 1e-12)
check("wrap takes the short way across the seam",
      abs(float(M.wrap(math.pi + 0.1)) - (-math.pi + 0.1)) < 1e-9,
      str(float(M.wrap(math.pi + 0.1))))
check("wrap is vectorised", M.wrap(np.array([0.0, 7.0])).shape == (2,))

print("\nthe bone chain")
check("the spine has no ancestors", M.ancestors("spine") == [])
check("a forearm hangs off the upper arm and the spine",
      M.ancestors("l_forearm") == ["l_upperarm", "spine"], str(M.ancestors("l_forearm")))
check("a shin hangs off the thigh and the spine",
      M.ancestors("r_shin") == ["r_thigh", "spine"])
order = M.chain_order()
check("chain_order lists every bone", set(order) == set(P.BONES))
check("chain_order puts parents before children",
      all(order.index(p) < order.index(b) for b in order
          for p in M.ancestors(b)), str(order))

print("\nbone direction")
down = P.Skeleton.from_points({"root": (0, 0), "neck_1": (0, 10)})
right = P.Skeleton.from_points({"root": (0, 0), "neck_1": (10, 0)})
up = P.Skeleton.from_points({"root": (0, 10), "neck_1": (0, 0)})
check("straight down is +pi/2 with y pointing down",
      abs(M.bone_angle(down, "spine") - math.pi / 2) < 1e-9)
check("straight right is 0", abs(M.bone_angle(right, "spine")) < 1e-9)
check("straight up is -pi/2", abs(M.bone_angle(up, "spine") + math.pi / 2) < 1e-9)
check("a zero-length bone has no direction",
      M.bone_angle(P.Skeleton.from_points({"root": (5, 5), "neck_1": (5, 5)}), "spine") is None)
check("a missing joint has no direction", M.bone_angle(down, "l_forearm") is None)
check("rest_angles covers every bone of a full figure", len(M.rest_angles(A)) == len(P.BONES))

print("\ncleaning a noisy signal")
const = np.full(40, 0.7)
c, q = M._clean(const, np.ones(40, bool), 5)
check("a constant signal survives smoothing", np.allclose(c, 0.7, atol=1e-6), str(c[:3]))
check("quality is the fraction of believable frames", abs(q - 1.0) < 1e-12)
check("ends are not darkened by the window",
      abs(float(c[0]) - 0.7) < 1e-6 and abs(float(c[-1]) - 0.7) < 1e-6,
      "a 'same' convolution must be normalised at the edges")

noisy = np.sin(np.linspace(0, 4, 80)) + np.random.default_rng(0).normal(0, 0.25, 80)
sm, _ = M._clean(noisy, np.ones(80, bool), 9)
check("smoothing reduces jitter",
      float(np.diff(sm).std()) < float(np.diff(noisy).std()) * 0.5,
      f"{np.diff(sm).std():.4f} vs {np.diff(noisy).std():.4f}")

# The seam: a signal walking across +pi must not be smoothed through zero.
seam = M.wrap(np.linspace(3.0, 3.4, 40))
check("the raw seam signal really does jump", float(np.abs(np.diff(seam)).max()) > 5.0)
sm2, _ = M._clean(seam, np.ones(40, bool), 7)
check("smoothing across the +/-pi seam does not spike",
      float(np.abs(np.diff(sm2)).max()) < 0.05,
      f"max step {np.abs(np.diff(sm2)).max():.3f}")
check("...and the result is continuous and rising",
      bool(np.all(np.diff(sm2) > -1e-6)) and sm2[-1] > sm2[0])

valid = np.ones(40, bool); valid[15:22] = False
gapped = np.linspace(0.0, 1.0, 40)
cg, qg = M._clean(gapped, valid, 1)
check("dropouts are interpolated across, not zeroed",
      abs(float(cg[18]) - gapped[18]) < 0.02, f"{cg[18]:.4f} vs {gapped[18]:.4f}")
check("quality reports the dropout", abs(qg - 33 / 40) < 1e-9, str(qg))
_, q0 = M._clean(gapped, np.zeros(40, bool), 3)
check("a wholly untracked bone has zero quality", q0 == 0.0)

print("\nreading a clip")
rows = rows_from(A, (200, 320), walk_poses(30))
clip = M.read_motion(None, rows=rows, smooth=0.0)
check("every bone is tracked in clean footage", len(clip.bones) == 10, str(clip.bones))
check("the clip knows its length", abs(clip.duration - 29 / 30) < 1e-6, str(clip.duration))
check("the clip knows its rate", abs(clip.fps - 30.0) < 0.5, str(clip.fps))
check("describe calls clean footage usable",
      "usable" in clip.describe()["notes"][0], str(clip.describe()["notes"]))
check("describe measures how far each bone swings",
      clip.describe()["swing_radians"]["l_thigh"] > 0.5)

dropped = M.read_motion(None, rows=rows_from(A, (200, 320), walk_poses(30),
                                             drop=(("left_leg", "left_foot"), 10, 20)),
                        smooth=0.0, min_conf=0.3)
check("a dropout lowers that bone's quality",
      dropped.quality["l_shin"] < 0.75, str(dropped.quality["l_shin"]))
check("...without touching an unaffected bone",
      dropped.quality["r_upperarm"] == 1.0, str(dropped.quality["r_upperarm"]))

legless = M.read_motion(None, rows=rows_from(
    A, (200, 320), walk_poses(10),
    drop=(("left_upLeg", "left_leg", "left_foot", "right_upLeg", "right_leg",
           "right_foot"), 0, 10)), smooth=0.0)
check("footage with no legs is called out",
      any("leg bones" in n for n in legless.describe()["notes"]),
      str(legless.describe()["notes"]))
still = M.read_motion(None, rows=rows_from(A, (200, 320), [{}] * 10), smooth=0.0)
check("footage where nothing moves is called out",
      any("nothing moves" in n for n in still.describe()["notes"]),
      str(still.describe()["notes"]))

mir = M.read_motion(None, rows=rows, smooth=0.0, mirror=True)
check("mirroring swaps the left and right limbs",
      np.allclose(mir.angles["l_thigh"], clip.angles["r_thigh"], atol=1e-6))
check("mirroring leaves the spine alone",
      np.allclose(mir.angles["spine"], clip.angles["spine"], atol=1e-6))

print("\ninterpolation")
seam_clip = M.MotionClip(fps=10.0, times=np.array([0.0, 1.0]),
                         angles={"spine": np.array([3.0, 3.4])},
                         quality={"spine": 1.0})
mid = seam_clip.at(0.5, "spine")
check("interpolating across the seam takes the short way",
      abs(mid - 3.2) < 1e-6, f"got {mid:.4f}, not the long way round through 0")
check("an unknown bone interpolates to zero, not an error",
      seam_clip.at(0.5, "nonexistent") == 0.0)

print("\nround trip: the angles must come back exactly")
truth = walk_poses(30)
clip = M.read_motion(None, rows=rows_from(A, (200, 320), truth), smooth=0.0)
drv = M.retarget(clip, A, mode="absolute", loop=False)
worst = 0.0
for i in range(30):
    got = drv(i / 30.0)
    for b in BONES:
        worst = max(worst, abs(float(M.wrap(got.get(b, 0.0) - truth[i].get(b, 0.0)))))
check("a pose survives the round trip to floating-point noise",
      worst < 1e-4, f"worst error {worst:.2e} rad")

print("\nthe same motion on a different body")
drvB = M.retarget(clip, B, mode="absolute", loop=False)
worstB = 0.0
for i in range(0, 30, 3):
    posed = P.Skeleton.from_points(P.posed_joints(B, drvB(i / 30.0), BONES))
    ref = P.Skeleton.from_points(P.posed_joints(A, truth[i], BONES))
    for b in BONES:
        worstB = max(worstB, abs(float(M.wrap(M.bone_angle(posed, b) -
                                              M.bone_angle(ref, b)))))
check("a body twice the size holds the same bone directions",
      worstB < 1e-4, f"worst error {worstB:.2e} rad")
check("the two rigs really are built differently",
      abs(A.proportions()["l_upperarm"] - B.proportions()["l_upperarm"]) > 0.2,
      f"{A.proportions()['l_upperarm']} vs {B.proportions()['l_upperarm']}")
check("the target keeps its own limb lengths",
      abs(B.limb_lengths()["spine"] / A.limb_lengths()["spine"] - 2.0) < 0.01)

print("\nretarget options")
rest_clip = M.read_motion(None, rows=rows_from(A, (200, 320), [{}] * 6), smooth=0.0)
d_abs = M.retarget(rest_clip, B, mode="absolute", loop=False)(0.0)
d_del = M.retarget(rest_clip, B, mode="delta", loop=False)(0.0)
check("delta mode leaves a target at rest untouched",
      all(abs(v) < 1e-5 for v in d_del.values()), str(d_del))
check("absolute mode pulls a different body into the reference's stance",
      any(abs(v) > 0.02 for v in d_abs.values()),
      "B's arms hang at a different angle from A's, so absolute must move them")

drv = M.retarget(clip, A, loop=True)
check("looping wraps past the end of the clip",
      abs(drv(0.1)["l_thigh"] - drv(0.1 + clip.duration)["l_thigh"]) < 1e-6)
nl = M.retarget(clip, A, loop=False)
check("without looping the clip holds its last pose",
      abs(nl(99.0)["l_thigh"] - nl(clip.duration)["l_thigh"]) < 1e-6)
fast = M.retarget(clip, A, speed=2.0, loop=False)
check("speed scales the playback",
      abs(fast(0.25)["l_thigh"] - drv(0.5)["l_thigh"]) < 1e-5)
half = M.retarget(clip, A, amp=0.5, loop=False)
check("amp scales the pose toward rest",
      abs(half(0.3)["l_thigh"] - 0.5 * nl(0.3)["l_thigh"]) < 1e-6)
check("amp of zero is the rest pose",
      all(abs(v) < 1e-9 for v in M.retarget(clip, A, amp=0.0, loop=False)(0.3).values()))

gated = M.retarget(dropped, A, min_quality=0.9, loop=False)
check("a bone below the quality bar is not driven",
      "l_shin" not in gated.bones, str(gated.bones))
check("...while the reliable ones still are", "r_upperarm" in gated.bones)

print("\nroot motion")
moving = []
for i in range(10):
    moving.append({"index": i, "time": i / 30.0, "width": 200, "height": 320,
                   "people": [{"confidence": 1.0, "joints": {
                       k: [(x + i * 4) / 200.0, 1.0 - (y + i * 2) / 320.0, 1.0]
                       for k, (x, y) in FIG.items()}}]})
mc = M.read_motion(None, rows=moving, smooth=0.0)
check("root travel is measured in spine lengths",
      abs(mc.root[-1][0] - 36.0 / A.limb_lengths()["spine"]) < 0.02,
      str(mc.root[-1]))
check("root travel starts at zero", abs(float(mc.root[0][0])) < 1e-9)
none = M.retarget(mc, A, root_motion="none", loop=False)(0.2)
check("root motion is off by default", "_dx" not in none and "_dy" not in none)
vert = M.retarget(mc, A, root_motion="vertical", loop=False)(0.2)
check("vertical root motion gives only _dy", "_dy" in vert and "_dx" not in vert)
full = M.retarget(mc, A, root_motion="full", loop=False)(0.2)
check("full root motion gives both", "_dx" in full and "_dy" in full)
fullB = M.retarget(mc, B, root_motion="full", loop=False)(0.2)
check("root travel scales to the target's size",
      abs(fullB["_dx"] / max(full["_dx"], 1e-9) - 2.0) < 0.02,
      f"{fullB['_dx']:.2f} vs {full['_dx']:.2f}")

print("\ndriving a puppet")
matte = np.zeros((320, 200), np.float32)
for a, b in P.BONES.values():
    (ax, ay), (bx, by) = FIG[a], FIG[b]
    for s in np.linspace(0, 1, 200):
        x, y = int(ax + (bx - ax) * s), int(ay + (by - ay) * s)
        matte[max(y - 9, 0):y + 9, max(x - 9, 0):x + 9] = 1.0
from PIL import Image
img = Image.fromarray((np.dstack([matte * 180, matte * 120, matte * 90])).astype(np.uint8))
pup = P.Puppet(img, matte, A, grid=(12, 18))
sc = P.animate(pup, M.retarget(clip, A), duration=0.4, fps=10)
check("a retargeted driver works with animate", sc.frame_count == 4)
check("the animation moves",
      not np.array_equal(np.asarray(sc.render_frame(0)), np.asarray(sc.render_frame(3))))
check("pixel offsets from root motion are consumed, not passed as bones",
      P.animate(pup, M.retarget(mc, A, root_motion="full"), duration=0.2,
                fps=10).render_frame(1).size == img.size)

print("\none-call transfer")
drv2, clip2 = M.transfer(None, A, rows=rows_from(A, (200, 320), walk_poses(20)),
                         smooth=0.0, loop=False)
check("transfer reads and retargets in one call",
      callable(drv2) and len(clip2.bones) == 10, str(clip2.bones))
check("the one-call driver produces the same angles as the two-step one",
      abs(drv2(0.2)["l_thigh"]
          - M.retarget(M.read_motion(None,
                       rows=rows_from(A, (200, 320), walk_poses(20)), smooth=0.0),
                       A, loop=False)(0.2)["l_thigh"]) < 1e-9)
try:
    M.read_motion(None, rows=[]); ok = False
except ValueError:
    ok = True
check("empty reference footage is refused", ok)

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
