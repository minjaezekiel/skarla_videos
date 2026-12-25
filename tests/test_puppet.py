# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the 2D skeletal puppet.

Geometry is checked against hand-computed answers (a 3-4-5 triangle has a
hypotenuse of 5; rotating a bone about its own head leaves that head fixed),
and the motion drivers are checked against what a walk cycle must satisfy:
legs a half cycle apart, knees that never bend backwards, and a loop that
closes.

Run: python3 tests/test_puppet.py
"""
import os, sys, math, json, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image

from skarla import puppet as P

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


FIG = {
    "root": (100, 180), "neck_1": (100, 100), "head": (100, 60),
    "left_shoulder_1": (80, 110), "left_forearm": (70, 150), "left_hand": (66, 190),
    "right_shoulder_1": (120, 110), "right_forearm": (130, 150), "right_hand": (134, 190),
    "left_upLeg": (88, 182), "left_leg": (85, 240), "left_foot": (83, 298),
    "right_upLeg": (112, 182), "right_leg": (115, 240), "right_foot": (117, 298),
}


def fig_matte(w=200, h=320):
    m = np.zeros((h, w), np.float32)
    for a, b in P.BONES.values():
        (ax, ay), (bx, by) = FIG[a], FIG[b]
        for s in np.linspace(0, 1, 200):
            x, y = int(ax + (bx - ax) * s), int(ay + (by - ay) * s)
            m[max(y - 9, 0):y + 9, max(x - 9, 0):x + 9] = 1.0
    return m


print("\nskeleton")
sk = P.Skeleton.from_points(FIG, (200, 320))
check("joints are kept in pixels", sk.xy("head") == (100.0, 60.0))
check("a missing joint returns None", sk.xy("nose") is None)
check("confidence defaults to certain", sk.conf("head") == 1.0)
check("a missing joint has zero confidence", sk.conf("nose") == 0.0)

row = {"index": 0, "time": 0, "width": 200, "height": 320,
       "people": [{"confidence": 1.0, "joints": {"head": [0.5, 0.75, 0.9]}}]}
flipped = P.Skeleton.from_row(row)
check("Vision's bottom-left origin is flipped to top-left",
      flipped.xy("head") == (100.0, 80.0), str(flipped.xy("head")))
check("detector confidence is carried through", flipped.conf("head") == 0.9)
check("a row with nobody in it yields an empty skeleton",
      P.Skeleton.from_row({"width": 9, "height": 9, "people": []}).joints == {})

pyth = P.Skeleton.from_points({"root": (0, 0), "neck_1": (30, 40)})
check("a 3-4-5 limb measures 5", abs(pyth.limb_lengths()["spine"] - 50.0) < 1e-6,
      str(pyth.limb_lengths()))
L = sk.limb_lengths()
check("every bone gets a length", len(L) == len(P.BONES))
check("the thigh is longer than the forearm", L["l_thigh"] > L["l_forearm"])
big = P.Skeleton.from_points({k: (v[0] * 3, v[1] * 3) for k, v in FIG.items()})
check("proportions are scale invariant", 
      all(abs(sk.proportions()[k] - big.proportions()[k]) < 1e-6 for k in L),
      "a figure three times the size has the same build")
check("the spine is the unit of proportion", sk.proportions()["spine"] == 1.0)

print("\nreliability: what can honestly be rigged")
check("a full skeleton reports as riggable",
      "full skeleton" in sk.reliability()["notes"][0], str(sk.reliability()["notes"]))
seated = P.Skeleton.from_points(
    {**{k: (v[0], v[1], 0.9) for k, v in FIG.items() if "Leg" not in k and "leg" not in k
        and "foot" not in k and k != "root"},
     "root": (100, 180, 0.23),
     "left_upLeg": (88, 182, 0.24), "left_leg": (85, 240, 0.30),
     "right_upLeg": (112, 182, 0.22), "right_leg": (115, 240, 0.49)})
rel = seated.reliability()
check("occluded legs are reported as unriggable",
      any("no reliable lower body" in n for n in rel["notes"]), str(rel["notes"]))
check("...and the reason is named as missing pixels, not a tuning problem",
      any("do not exist" in n for n in rel["notes"]))
check("the upper body is still offered", rel["upper_body"] >= 4, str(rel))
check("weak bones are listed with their confidence",
      "l_thigh" in rel["bones_weak"], str(rel["bones_weak"]))
check("confident bones are listed separately",
      "l_upperarm" in rel["bones_ok"] and "l_thigh" not in rel["bones_ok"])

print("\ngeometry helpers")
d = P._seg_distance(np.array([5.0]), np.array([3.0]), 0, 0, 10, 0)
check("perpendicular distance to a segment", abs(float(d[0]) - 3.0) < 1e-6)
d = P._seg_distance(np.array([-4.0]), np.array([0.0]), 0, 0, 10, 0)
check("past the end, distance is to the endpoint", abs(float(d[0]) - 4.0) < 1e-6)
d = P._seg_distance(np.array([0.0]), np.array([0.0]), 0, 0, 0, 0)
check("a degenerate segment does not divide by zero", float(d[0]) == 0.0)

R = P._rot_about(7.0, 11.0, 1.3)
pt = R @ np.array([7.0, 11.0, 1.0], np.float32)
check("rotation about a point leaves that point fixed",
      abs(pt[0] - 7.0) < 1e-4 and abs(pt[1] - 11.0) < 1e-4, str(pt[:2]))
q = P._rot_about(0, 0, math.pi / 2) @ np.array([1.0, 0.0, 1.0], np.float32)
check("a quarter turn sends +x to +y", abs(q[0]) < 1e-6 and abs(q[1] - 1) < 1e-6, str(q[:2]))

print("\nskinning")
bones = list(P.BONES)
verts = np.array([FIG["left_forearm"], FIG["right_leg"], FIG["head"]], np.float32)
W = P.skin_weights(verts, sk, bones, keep=2)
check("weights sum to one per vertex", np.allclose(W.sum(axis=1), 1.0, atol=1e-5))
check("keep=2 leaves at most two bones per vertex",
      int((W > 0).sum(axis=1).max()) <= 2, str((W > 0).sum(axis=1)))
check("a point on the forearm is dominated by the forearm bones",
      bones[int(np.argmax(W[0]))] in ("l_upperarm", "l_forearm"),
      bones[int(np.argmax(W[0]))])
check("a point on the shin is dominated by a leg bone",
      bones[int(np.argmax(W[1]))] in ("r_thigh", "r_shin"), bones[int(np.argmax(W[1]))])
check("no bones means no weights", P.skin_weights(verts, sk, []).shape == (3, 0))

print("\nforward kinematics")
T = P.bone_transforms(sk, {}, bones)
check("no rotation is the identity",
      all(np.allclose(T[b], np.eye(3), atol=1e-6) for b in bones))
T = P.bone_transforms(sk, {"l_upperarm": 0.5}, bones)
check("rotating a bone leaves its own head fixed",
      np.allclose((T["l_upperarm"] @ np.array([*FIG["left_shoulder_1"], 1.0]))[:2],
                  FIG["left_shoulder_1"], atol=1e-3))
check("a rotation propagates to the child bone",
      not np.allclose(T["l_forearm"], np.eye(3), atol=1e-6),
      "the forearm must follow the upper arm")
check("...but not to an unrelated limb",
      np.allclose(T["r_upperarm"], np.eye(3), atol=1e-6))
T2 = P.bone_transforms(sk, {"l_forearm": 0.5}, bones)
check("rotating a child leaves the parent alone",
      np.allclose(T2["l_upperarm"], np.eye(3), atol=1e-6))
check("the spine moves everything below it",
      all(not np.allclose(P.bone_transforms(sk, {"spine": 0.2}, bones)[b],
                          np.eye(3), atol=1e-6)
          for b in ("l_forearm", "r_forearm", "l_shin", "neck")))

print("\nmesh warp")
src = np.zeros((40, 40, 4), np.float32)
src[10:30, 10:30] = [200, 100, 50, 255]
vs = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], np.float32)
tris = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
out, valid = P._raster_warp(src, vs, vs.copy(), tris, (40, 40))
check("an undeformed mesh reproduces the source",
      np.abs(out[..., :3] - src[..., :3]).max() < 2.0,
      f"max dev {np.abs(out[...,:3]-src[...,:3]).max():.2f}")
check("an undeformed mesh covers the whole frame", float(valid.mean()) > 0.98)
shifted = vs + np.array([8.0, 0.0], np.float32)
out2, _ = P._raster_warp(src, vs, shifted, tris, (40, 40))
check("translating the mesh translates the picture",
      float(out2[20, 26, 0]) > 150 and float(out2[20, 12, 0]) < 60,
      f"{out2[20,26,0]:.0f} / {out2[20,12,0]:.0f}")

# Two triangles that land on exactly the same place but read different source
# colours: the nearer one must win, whichever order the mesh lists them in.
two = np.zeros((40, 40, 4), np.float32)
two[:, :20] = [255, 0, 0, 255]          # red on the left
two[:, 20:] = [0, 0, 255, 255]          # blue on the right
vs2 = np.array([[1, 1], [19, 1], [19, 39],          # samples red
                [21, 1], [39, 1], [39, 39]], np.float32)
dest = np.array([[1, 1], [39, 1], [39, 39]], np.float32)
vd2 = np.concatenate([dest, dest]).astype(np.float32)
t2 = np.array([[0, 1, 2], [3, 4, 5]], np.int32)


def won(depth):
    o, _ = P._raster_warp(two, vs2, vd2, t2, (40, 40), depth=np.array(depth, np.float32))
    px = o[20, 30]
    return "red" if px[0] > px[2] else "blue"


check("the z-buffer keeps the nearer triangle, not the last one drawn",
      won([0.9, 0.1]) == "red", f"got {won([0.9, 0.1])}")
check("...and still does when the order is reversed",
      won([0.1, 0.9]) == "blue", f"got {won([0.1, 0.9])}")
check("without depth the last triangle wins, which is the bug depth fixes",
      (lambda: (lambda o: "blue" if o[20, 30][2] > o[20, 30][0] else "red")(
          P._raster_warp(two, vs2, vd2, t2, (40, 40))[0]))() == "blue")

print("\nthe puppet")
matte = fig_matte()
img = Image.fromarray((np.dstack([matte * 180, matte * 120, matte * 90])
                       ).astype(np.uint8), "RGB")
pup = P.Puppet(img, matte, sk, grid=(14, 20))
rep = pup.report()
check("all ten bones are rigged", len(rep["bones_rigged"]) == 10, str(rep["bones_rigged"]))
check("the mesh has vertices and triangles", rep["vertices"] > 100 and rep["triangles"] > 100)
check("every triangle gets a depth", len(pup.tri_depth) == len(pup.tris))
check("arm bones sit in front of leg bones in depth",
      P.BONE_DEPTH["r_forearm"] > P.BONE_DEPTH["r_thigh"])

rest = pup.deform({})
check("a zero pose does not move the mesh",
      np.abs(rest - pup.verts).max() < 1e-4, f"{np.abs(rest-pup.verts).max():.5f}")
moved = pup.deform({"l_upperarm": 0.6})
check("posing a bone moves the mesh", np.abs(moved - pup.verts).max() > 2.0)
check("posing one arm leaves the far side of the body alone",
      float(np.abs(moved - pup.verts)[pup.verts[:, 0] > 150].max()) < 2.0,
      "the right side should not follow the left arm")
off = pup.deform({}, offset=(5.0, -3.0))
check("an offset translates the whole mesh",
      np.allclose(off - pup.verts, np.array([5.0, -3.0]), atol=1e-4))
sc_v = pup.deform({}, scale=0.5)
check("scale pivots on the feet, so the figure shrinks downward",
      abs(float(sc_v[:, 1].max() - pup.verts[:, 1].max())) < 1.0)

f0 = pup.render({})
check("render returns an image the size of the source", f0.size == img.size)
f1 = pup.render({"r_upperarm": 0.8})
check("a posed render differs from the rest pose",
      not np.array_equal(np.asarray(f0), np.asarray(f1)))
check("render is deterministic",
      np.array_equal(np.asarray(pup.render({"r_upperarm": 0.8})), np.asarray(f1)))

bg = pup.background()
limb = matte > 0.5
check("the background plate removes the figure",
      float(np.abs(bg[limb] - pup.rgb[limb]).mean()) > 20,
      "the plate must not still contain the limb it has to reveal")
check("the plate keeps the real background untouched",
      float(np.abs(bg[~limb] - pup.rgb[~limb]).max()) < 1.0)

try:
    P.Puppet(img, np.zeros_like(matte), sk); ok = False
except ValueError:
    ok = True
check("an empty matte is refused", ok)
try:
    P.Puppet(img, matte, seated, min_conf=0.95); ok = False
except ValueError:
    ok = True
check("a skeleton with no confident bones is refused, not rigged anyway", ok)
part = P.Puppet(img, matte, seated, min_conf=0.5)
check("a seated figure still rigs its upper body",
      all(b in P.UPPER_BODY for b in part.bones), str(part.bones))

print("\nmotion drivers")
w0, wh = P.walk_cycle(0.0), P.walk_cycle(0.5)
check("the legs are a half cycle apart",
      abs(w0["l_thigh"] - wh["r_thigh"]) < 1e-6, f"{w0['l_thigh']:.4f} {wh['r_thigh']:.4f}")
check("the arms oppose the legs",
      abs(w0["l_thigh"] - w0["r_upperarm"] / (0.30 / 0.42)) < 1e-5)
knees = [P.walk_cycle(t / 64.0)["l_shin"] for t in range(64)]
check("the knee never bends backwards", max(knees) <= 1e-9, f"max {max(knees):.4f}")
check("the knee does bend", min(knees) < -0.3, f"min {min(knees):.4f}")
a, b = P.walk_cycle(0.0, period=1.0), P.walk_cycle(1.0, period=1.0)
check("the walk loops exactly",
      all(abs(a[k] - b[k]) < 1e-6 for k in a if k != "_bob"), "t=0 must equal t=period")
check("the walk bobs", "_bob" in P.walk_cycle(0.3))
check("bob can be switched off", "_bob" not in P.walk_cycle(0.3, bob=False))
check("amplitude scales the whole cycle",
      abs(P.walk_cycle(0.1, amp=2.0)["l_thigh"] - 2 * P.walk_cycle(0.1)["l_thigh"]) < 1e-6)

idle = P.idle(0.7)
check("idle motion is small", max(abs(v) for v in idle.values()) < 0.05, str(idle))
check("idle touches the spine and neck", "spine" in idle and "neck" in idle)
wv = P.wave(0.3)
check("waving uses only the upper body",
      all(k in P.UPPER_BODY for k in wv), str(list(wv)))
check("waving raises the arm", wv["r_upperarm"] < -0.5, str(wv["r_upperarm"]))
check("the waving arm can be switched sides", "l_upperarm" in P.wave(0.3, arm="l"))
g = P.gesture(0.5)
check("gesturing uses only the upper body", all(k in P.UPPER_BODY for k in g))
check("every driver is registered", set(P.DRIVERS) == {"idle", "wave", "gesture", "walk"})

print("\nanimation")
scn = P.animate(pup, "idle", duration=0.5, fps=8)
check("animate builds a scene of the right length", scn.frame_count == 4)
check("animate keeps the source size", scn.render_frame(0).size == img.size)
check("animated frames change over time",
      not np.array_equal(np.asarray(scn.render_frame(0)),
                         np.asarray(scn.render_frame(3))))
walk_sc = P.animate(pup, "walk", duration=0.5, fps=8, travel=0.1)
check("travel moves the figure across frame",
      not np.array_equal(np.asarray(walk_sc.render_frame(0)),
                         np.asarray(walk_sc.render_frame(3))))
check("a driver can be passed as a function",
      P.animate(pup, lambda t, amp=1.0: {"spine": 0.1 * t}, duration=0.3,
                fps=8).frame_count == 2)

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
