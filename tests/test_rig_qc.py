# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the rig preflight.

Every check here answers a question with a known answer: a figure built to a
specification is measured, then the specification is broken in one named way
and the check that should notice is the one that does. Thresholds that were
calibrated from measurement rather than derived -- the two sharpness ramps --
are pinned against a real frame and the same frame through a known blur, so a
later tweak to them cannot quietly pass a soft photograph.

Nothing here needs macOS or the Vision detector: skeletons are authored by
hand and mattes are drawn, which is the same path `preflight(skeleton=...)`
offers for subjects the detector will not find.

Run: python3 tests/test_rig_qc.py
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from skarla import puppet as P
from skarla import rig_qc as Q

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


W, H = 400, 700
# A standing A-pose, square to camera, filling the frame: the thing the guide
# tells you to shoot. Every other figure in this file is this one, broken.
STAND = {"root": (200, 400), "neck_1": (200, 210), "head": (200, 130),
         "left_shoulder_1": (158, 225), "left_forearm": (118, 310),
         "left_hand": (96, 400),
         "right_shoulder_1": (242, 225), "right_forearm": (282, 310),
         "right_hand": (304, 400),
         "left_upLeg": (170, 405), "left_leg": (158, 540), "left_foot": (150, 670),
         "right_upLeg": (230, 405), "right_leg": (242, 540), "right_foot": (250, 670)}


def skel(points=None, conf=1.0, size=(W, H), **over):
    p = dict(points or STAND)
    p.update(over)
    return P.Skeleton.from_points({k: (v[0], v[1], conf) for k, v in p.items()}, size)


def figure_matte(s: P.Skeleton, size=(W, H), thickness=26):
    """A matte drawn around the bones, so limb widths are known by construction."""
    im = Image.new("L", size, 0)
    d = ImageDraw.Draw(im)
    for b, (a, c) in P.BONES.items():
        pa, pc = s.xy(a), s.xy(c)
        if pa and pc:
            d.line([pa, pc], fill=255, width=thickness)
    # A real body is one connected blob. BONES has no bone joining the two
    # shoulders or the two hips, so bones alone draw a figure in five pieces;
    # the torso polygon is what a photographed person actually has there.
    torso = [s.xy(j) for j in ("left_shoulder_1", "right_shoulder_1",
                               "right_upLeg", "left_upLeg")]
    if all(p is not None for p in torso):
        d.polygon(torso, fill=255)
    h = s.xy("head")
    d.ellipse([h[0] - 40, h[1] - 44, h[0] + 40, h[1] + 44], fill=255)
    return np.asarray(im, np.float32) / 255.0


def figure_image(s, size=(W, H), bg=70, noise=0.0, seed=0):
    """A picture of that figure: flat body on a flat plate, plus detail to blur."""
    m = figure_matte(s, size)
    rng = np.random.default_rng(seed)
    a = np.full((size[1], size[0], 3), float(bg))
    if noise:
        a += rng.normal(0, noise, a.shape)
    body = np.stack([m] * 3, -1)
    tex = 150 + 60 * np.sin(np.arange(size[0]) * 0.9)[None, :, None]
    a = a * (1 - body) + tex * body
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


S_OK = skel()
M_OK = figure_matte(S_OK)

print("ramps")
check("a ramp is 0 at the bad end", Q._ramp(2.0, 2.0, 8.0) == 0.0)
check("a ramp is 1 at the good end", Q._ramp(8.0, 2.0, 8.0) == 1.0)
check("a ramp is linear in between", abs(Q._ramp(5.0, 2.0, 8.0) - 0.5) < 1e-9)
check("a ramp clamps past either end",
      Q._ramp(-9, 2, 8) == 0.0 and Q._ramp(99, 2, 8) == 1.0)
check("a ramp runs downward too (good below bad)",
      Q._ramp(0.2, 1.4, 0.35) > 0.9 and Q._ramp(1.4, 1.4, 0.35) == 0.0)
check("a degenerate ramp does not divide by zero", Q._ramp(5, 3, 3) == 1.0)

print("\ngeometry helpers")
# Two vertical bones 60px apart, hand-placed: the gap has an exact answer.
par = skel(left_shoulder_1=(100, 200), left_forearm=(100, 300),
           right_shoulder_1=(160, 200), right_forearm=(160, 300))
check("closest approach between two parallel bones is their separation",
      abs(Q.segment_gap(par, "l_upperarm", "r_upperarm") - 60.0) < 0.5,
      str(Q.segment_gap(par, "l_upperarm", "r_upperarm")))
check("a bone's gap to itself is zero",
      abs(Q.segment_gap(par, "l_upperarm", "l_upperarm")) < 1e-6)
cross = skel(left_shoulder_1=(100, 200), left_forearm=(200, 300),
             right_shoulder_1=(200, 200), right_forearm=(100, 300))
check("crossing bones report a gap of zero",
      Q.segment_gap(cross, "l_upperarm", "r_upperarm") < 1.0)

for t in (14, 26, 40):
    s2 = skel()
    got = Q.limb_thickness(figure_matte(s2, thickness=t), s2, "l_thigh")
    check(f"a {t}px-wide limb measures {t}px across (got {got:.0f})",
          abs(got - t) <= 3.0)
check("thickness of a bone with no matte under it is zero",
      Q.limb_thickness(np.zeros((H, W), np.float32), S_OK, "spine") == 0.0)

print("\ndetection")
f = Q.check_detection(S_OK)
check("a fully confident skeleton scores 1.0", f.score == 1.0)
check("...and reports no fix", f.note is None)
half = P.Skeleton.from_points(
    {k: (v[0], v[1], 0.1 if k.startswith(("left_up", "left_leg", "left_foot",
                                          "right_up", "right_leg", "right_foot"))
         else 1.0) for k, v in STAND.items()}, (W, H))
f = Q.check_detection(half)
check("losing the legs costs exactly the four leg bones",
      abs(f.score - 0.6) < 1e-9, f"{f.score}")
check("...and the fix names them",
      all(b in f.note for b in ("l_thigh", "r_shin")), f.note)

print("\nin frame")
check("a figure inside the frame passes", Q.check_in_frame(S_OK, (W, H)).score == 1.0)
f = Q.check_in_frame(skel(left_foot=(150, H - 1), right_foot=(250, H + 20)), (W, H))
check("feet at and past the bottom edge are both caught", f.score < 1.0)
check("...and named", "left_foot" in f.note and "right_foot" in f.note, f.note)

print("\nforeshortening")
check("a symmetric figure scores 1.0", Q.check_foreshortening(S_OK).score == 1.0)
turned = skel(right_upLeg=(230, 405), right_leg=(236, 460), right_foot=(240, 515))
f = Q.check_foreshortening(turned)
check("a leg projected to half length fails", f.score < 0.5, f"{f.score}")
check("...and the fix names the mismatched pair and says to stand square",
      "thigh" in f.note and "square" in f.note, f.note)
L = S_OK.limb_lengths()
check("the reported ratio is the real length ratio",
      abs(Q.check_foreshortening(turned).detail["worst"]
          - min(L["l_thigh"], 55.3) / max(L["l_thigh"], 55.3)) < 0.05)

print("\nseparation")
check("an A-pose keeps its arms clear of the body",
      Q.check_separation(S_OK, M_OK).score > 0.75,
      str(Q.check_separation(S_OK, M_OK).detail["worst"]))
folded = skel(left_forearm=(178, 300), left_hand=(196, 360),
              right_forearm=(222, 300), right_hand=(204, 360))
f = Q.check_separation(folded, figure_matte(folded))
check("arms folded onto the torso fail", f.score < 0.5, f"{f.score}")
check("...and the fix says to get the arms away from the body",
      "touching" in f.note and "away from the body" in f.note, f.note)
# Judged in limb widths, not pixels. Shown on the legs, which hang in open
# space below the hips: a forearm folded onto the chest measures the torso's
# width whatever the limbs are, so that pose cannot demonstrate the property.
narrow = skel(left_upLeg=(185, 405), left_leg=(185, 540), left_foot=(185, 670),
              right_upLeg=(215, 405), right_leg=(215, 540), right_foot=(215, 670))
thin = Q.check_separation(narrow, figure_matte(narrow, thickness=8))
thick = Q.check_separation(narrow, figure_matte(narrow, thickness=40))
check("separation is judged in limb widths, not pixels: legs a fixed 30px "
      "apart are clear when thin and touching when thick",
      thin.score > 0.9 and thick.score < 0.2,
      f"thin {thin.score:.2f} thick {thick.score:.2f}")
check("...and the pixel gap really was identical in both",
      abs(Q.segment_gap(narrow, "l_thigh", "r_thigh") - 30.0) < 0.5)

print("\nresolution")
check("a 700px-tall figure has pixels to spare", Q.check_resolution(S_OK).score == 1.0)
tiny = P.Skeleton.from_points({k: (v[0] * 0.08 + 180, v[1] * 0.08 + 300, 1.0)
                               for k, v in STAND.items()}, (W, H))
f = Q.check_resolution(tiny)
check("a figure shrunk to 8% fails on resolution", f.score < 0.3, f"{f.score}")
check("...and the fix quotes the shortest bone in pixels",
      "px" in f.note and f.detail["shortest_bone_px"] < 18, f.note)
check("the shortest bone reported is really the shortest",
      abs(Q.check_resolution(S_OK).detail["shortest_bone_px"]
          - min(v for k, v in S_OK.limb_lengths().items())) < 0.1)

print("\nframing")
check("a figure filling the frame passes",
      Q.check_framing(S_OK, (W, H)).score == 1.0,
      str(Q.check_framing(S_OK, (W, H)).detail))
f = Q.check_framing(S_OK, (W, H * 5))
check("the same figure in a frame five times taller fails", f.score < 0.3)
check("...and the fix quotes the fraction it fills",
      "%" in f.note, f.note)

print("\npose")
check("the A-pose this file is built on reads as neutral",
      Q.check_pose(S_OK).score > 0.9, str(Q.check_pose(S_OK).detail["worst"]))
seated = skel(left_upLeg=(170, 405), left_leg=(100, 420), left_foot=(90, 540),
              right_upLeg=(230, 405), right_leg=(300, 420), right_foot=(310, 540))
f = Q.check_pose(seated)
check("thighs rotated to horizontal read as far from neutral", f.score < 0.6, f"{f.score}")
check("...and the fix reports the offending bone in degrees",
      "degrees" in f.note and "thigh" in f.note, f.note)
check("pose ignores bones the detector is unsure of",
      Q.check_pose(skel(conf=0.1)).score == 0.0
      and Q.check_pose(skel(conf=0.1)).detail["deviation_radians"] == {})

print("\nmatte")
check("no matte at all is a hard zero and says so",
      Q.check_matte(None).score == 0.0 and "segmenter" in Q.check_matte(None).note)
f = Q.check_matte(M_OK)
check("one clean figure is a single piece", f.detail["pieces"] == 1 and f.score == 1.0)
two = M_OK.copy()
two[20:60, 20:120] = 1.0                       # a detached blob
f = Q.check_matte(two)
check("a detached blob is counted as a second piece", f.detail["pieces"] == 2,
      str(f.detail))
check("...and the fix warns part of the figure will not move with the rest",
      "pieces" in f.note, f.note)
check("a matte covering almost nothing fails",
      Q.check_matte((np.arange(H * W).reshape(H, W) < 50).astype(np.float32)).score < 0.5)

print("\nsharpness")
real = figure_image(S_OK)
crisp = Q.check_sharpness(real, None)
check("a crisp frame passes", crisp.ok, f"{crisp.score}")
soft = Q.check_sharpness(real.filter(ImageFilter.GaussianBlur(3)), None)
check("the same frame under a 3px blur fails", not soft.ok, f"{soft.score}")
check("...and the fix mentions motion blur and a faster shutter",
      "shutter" in soft.note, soft.note)
check("sharpness falls monotonically across the decision boundary",
      all(Q.check_sharpness(real.filter(ImageFilter.GaussianBlur(a)), None).score
          >= Q.check_sharpness(real.filter(ImageFilter.GaussianBlur(b)), None).score
          for a, b in ((0.5, 1), (1, 2), (2, 3), (3, 4))))
check("the calibrated ramps are the ones measured, not re-guessed",
      (Q.EDGE_BAD, Q.EDGE_GOOD) == (0.11, 0.27)
      and (Q.ENERGY_BAD, Q.ENERGY_GOOD) == (0.0007, 0.0025))
check("edge crispness is normalised by edge content, so a flat drawing and a "
      "busy photograph are judged on the same scale",
      Q.subject_sharpness(figure_image(S_OK, noise=0.0))["ratio"] > Q.EDGE_GOOD
      and Q.subject_sharpness(figure_image(S_OK, noise=18.0, seed=3))["ratio"]
          > Q.EDGE_GOOD)
check("a featureless frame scores zero rather than dividing by zero",
      Q.subject_sharpness(Image.new("RGB", (120, 120), (40, 40, 40)))["ratio"] == 0.0)

print("\nbackground")
check("a plain backdrop passes",
      Q.check_background(figure_image(S_OK, noise=0.0), M_OK).score > 0.75)
f = Q.check_background(figure_image(S_OK, noise=70.0, seed=1), M_OK)
check("a noisy backdrop behind the figure fails", f.score < 0.5, f"{f.score}")
check("...and the fix says a plainer backdrop",
      "plainer backdrop" in f.note, f.note)

print("\nverdict, and the caps on it")
def rel(bones_ok, upper, lower):
    return {"bones_ok": bones_ok, "bones_weak": {}, "upper_body": upper,
            "lower_body": lower, "notes": []}
ALL = list(P.BONES)
perfect = [Q.Finding(n, 1.0, w) for n, w in
           (("detection", 3), ("in_frame", 2), ("foreshortening", 2),
            ("separation", 2), ("resolution", 1.5), ("framing", 1),
            ("pose", 1), ("matte", 1.5), ("sharpness", 1), ("background", 0.5))]
d = Q.score_findings(perfect, rel(ALL, 6, 4))
check("a clean sheet on a full skeleton is READY",
      d["verdict"] == "ready" and d["score"] == 1.0 and d["capped_by"] is None)
check("...and a ready frame is offered no shot guide", d["shot_guide"] == [])

d = Q.score_findings(perfect, rel(ALL[:6], 6, 0))
check("a perfect frame with no legs cannot score above the leg ceiling",
      d["score"] <= 0.68 and d["verdict"] == "marginal", str(d["score"]))
check("...and is reported as not walkable", d["can_walk"] is False)
check("...and the cap says why, before any other advice",
      "leg bones" in d["capped_by"] and d["problems"][0] == d["capped_by"])
check("the uncapped mean is still reported, so the cap is visible as a cap",
      d["weighted_mean"] == 1.0)

d = Q.score_findings(perfect, rel(ALL[:1], 1, 0))
check("without a torso the frame is UNUSABLE",
      d["verdict"] == "unusable" and d["score"] <= 0.45, str(d))

d = Q.score_findings(perfect, rel(ALL[:9], 6, 4))
check("one unconfident bone drops a clean sheet out of READY",
      d["verdict"] == "usable" and "1 bone(s)" in d["capped_by"], str(d))

one_bad = [Q.Finding(f.name, 0.1 if f.name == "separation" else 1.0, f.weight)
           for f in perfect]
d = Q.score_findings(one_bad, rel(ALL, 6, 4))
check("a single badly failing check cannot average its way to READY",
      d["verdict"] == "usable" and d["score"] <= 0.84, str(d["score"]))
check("...and the cap names the check that failed", "separation" in d["capped_by"])
check("a check failing mildly (0.6) does not trigger that cap",
      Q.score_findings([Q.Finding(f.name, 0.6 if f.name == "separation" else 1.0,
                                  f.weight) for f in perfect],
                       rel(ALL, 6, 4))["capped_by"] is None)
check("problems are ordered worst first",
      [p for p in Q.score_findings(
          [Q.Finding("a", 0.9, 1, {}, "mild"), Q.Finding("b", 0.1, 1, {}, "severe")],
          rel(ALL, 6, 4))["problems"] if p in ("mild", "severe")]
      == ["severe", "mild"])

print("\nend to end, without the detector")
img = figure_image(S_OK)
img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rigqc_tmp.png")
img.save(img_path)
try:
    d = Q.preflight(img_path, skeleton=S_OK, matte=M_OK)
    check("a hand-authored skeleton skips detection entirely",
          d["score"] > 0.8 and d["people"] == 1, str(d["score"]))
    check("every check ran", len(d["findings"]) == 10,
          str([f["check"] for f in d["findings"]]))
    check("the frame size is reported", d["size"] == [W, H])
    check("the report is deterministic",
          Q.preflight(img_path, skeleton=S_OK, matte=M_OK)["score"] == d["score"])
    txt = Q.format_preflight(d)
    check("the text report leads with the verdict and the walk answer",
          "rig preflight" in txt and d["verdict"].upper() in txt and "walkable" in txt)
    check("the text report lists every check with its score",
          all(f["check"] in txt for f in d["findings"]))

    bad_img = figure_image(tiny)
    bad_path = img_path.replace(".png", "_bad.png")
    bad_img.save(bad_path)
    db = Q.preflight(bad_path, skeleton=tiny, matte=figure_matte(tiny))
    check("a tiny, badly framed figure scores far below a good one",
          db["score"] < d["score"] - 0.2, f"{db['score']} vs {d['score']}")

    print("\nranking candidates")
    ranked = []
    for p, s, m in ((bad_path, tiny, figure_matte(tiny)), (img_path, S_OK, M_OK)):
        ranked.append(Q.preflight(p, skeleton=s, matte=m))
    ranked.sort(key=lambda x: -x["score"])
    check("the better frame ranks first", ranked[0]["file"] == os.path.basename(img_path))

    r = Q.rank([bad_path, img_path, "/nonexistent/nope.png"])
    check("rank survives a file that cannot be opened at all",
          len(r["ranked"]) == 3 and r["ranked"][-1]["score"] == 0.0)
    check("rank sorts by score, best first",
          all(r["ranked"][i]["score"] >= r["ranked"][i + 1]["score"]
              for i in range(len(r["ranked"]) - 1)))
    check("rank names the best candidate and filters the usable ones",
          r["best"] == r["ranked"][0]["file"]
          and all(any(x["file"] == u and x["score"] >= 0.7 for x in r["ranked"])
                  for u in r["usable"]))
finally:
    for p in (img_path, img_path.replace(".png", "_bad.png")):
        if os.path.exists(p):
            os.remove(p)

print(f"\n{'='*52}\n{PASS} passed, {FAIL} failed\n{'='*52}")
sys.exit(1 if FAIL else 0)
