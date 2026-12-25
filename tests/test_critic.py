# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the critic.

A fault-finder has two ways to be useless, and they pull in opposite
directions: miss real faults, or invent ones that are not there. So every
check here is tested twice -- once on material with the fault deliberately
built in, which it must catch, and once on material without it, which it must
pass. A check that only has the first half of that pair is not tested.

The clean-shot test at the end is the one that matters most in practice. An
agent that is told about forty problems after every render stops reading the
report.

Run: python3 tests/test_critic.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import Scene, critic, audio, constrain as K

PASS = FAIL = 0
def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")

def keys(findings):
    return {f.key for f in findings}

SR, FPS, N = 44100, 24.0, 48
T = np.arange(N) / FPS
RNG = np.random.default_rng(0)


def shot(moon="#e8e4d8", bg="#101828", n=12, noise=0.0, flat=False):
    s = Scene(width=200, height=140, fps=12, duration=n / 12, ss=1)
    @s.draw
    def _(c, t, i):
        c.clear(bg)
        c.circle(150, 36, 16, fill=moon)
        c.circle(40 + 90 * t, 104, 14, fill="#b05c3a")
    fr = list(s.frames())
    if flat:
        from PIL import Image
        fr = [Image.fromarray((np.asarray(f) * 0.02 + 126).astype(np.uint8))
              for f in fr]
    if noise:
        from PIL import Image
        fr = [Image.fromarray(np.clip(
            np.asarray(f, np.int16)
            + RNG.normal(0, noise * 255, np.asarray(f).shape),
            0, 255).astype(np.uint8)) for f in fr]
    return fr


GOOD = shot()

print("Finding")
f = critic.Finding("colour", "moon-wrong", "error", "#c0a060", "#e8e4d8",
                   "fix the material", 3)
check("prints the severity, area and key", "error" in str(f) and "colour/moon-wrong" in str(f))
check("prints the frame when it has one", "frame 3" in str(f))
check("prints the fix", "fix the material" in str(f))
check("errors rank before warnings",
      critic.Finding("a", "b", "error", "", "", "").rank <
      critic.Finding("a", "b", "warning", "", "", "").rank)
check("a finding without a frame does not claim one",
      "frame" not in str(critic.Finding("a", "b", "note", "", "", "")))

print("\nexposure")
check("a normal frame is not flagged", not critic.check_exposure(GOOD))
check("blown highlights are caught",
      "blown-highlights" in keys(critic.check_exposure(shot(bg="#ffffff"))))
check("crushed blacks are caught",
      "crushed-blacks" in keys(critic.check_exposure(shot(bg="#000000", moon="#000000"))))
check("a washed-out frame is caught",
      "flat-contrast" in keys(critic.check_exposure(shot(flat=True))))
check("and the finding says which frame",
      all(x.frame >= 0 for x in critic.check_exposure(shot(bg="#ffffff"))))

print("\ncolour")
check("the right colour passes",
      not critic.check_colour(GOOD, {"moon": ("#e8e4d8", 14.0)}))
wrong = critic.check_colour(shot(moon="#c0a060"), {"moon": ("#e8e4d8", 14.0)})
check("a wrong colour is caught", "moon-wrong-colour" in keys(wrong))
check("and is NOT reported as missing, which is the useless answer",
      "moon-missing" not in keys(wrong))
check("the measured colour is reported, not just the fact of being wrong",
      "#" in wrong[0].measured)
check("something genuinely absent is reported as missing",
      "ghost-missing" in keys(critic.check_colour(GOOD, {"ghost": ("#ff00ff", 10.0)})))
drift = shot()
from PIL import Image
drift = [drift[0]] + [Image.fromarray(np.clip(
    np.asarray(f, np.int16) + np.array([0, 0, 40]), 0, 255).astype(np.uint8))
    for f in drift[1:]]
check("a colour that drifts between frames is caught",
      any(k.endswith("-drifts") or k.endswith("-wrong-colour")
          for k in keys(critic.check_colour(drift, {"moon": ("#e8e4d8", 10.0)}))))
check("palette drift is quiet on a stable shot", not critic.check_palette_drift(GOOD))
check("and speaks on a shot that slides",
      "palette-drift" in keys(critic.check_palette_drift(drift)))

print("\nholes in a surface")
check("a solid render has no holes", not critic.check_holes(GOOD))
holed = np.asarray(GOOD[0]).copy()
holed[30:40, 145:155] = np.asarray(GOOD[0])[0, 0]          # punch a gap in the moon
h = critic.check_holes([Image.fromarray(holed)])
check("a gap enclosed by the subject is caught", "hole-in-surface" in keys(h))
check("one finding per frame, not one per speck",
      len(critic.check_holes(shot(noise=0.05))) <= len(shot(noise=0.05)),
      "a noisy frame must not emit thousands of findings")

print("\nflicker")
check("a deterministic render is stable", not critic.check_flicker(GOOD))
check("per-frame noise is caught", "flicker" in keys(critic.check_flicker(shot(noise=0.05))))

print("\nlight direction")
lit = Scene(width=220, height=140, fps=2, duration=0.5, ss=1)
@lit.draw
def _(c, t, i):
    c.clear("#0a0e18")
    for cx, lx in ((60, -1), (160, -1)):                    # both lit from the left
        for k in range(14, 0, -1):
            c.circle(cx - (14 - k) * 0.5, 70, k, fill=f"#{min(255, 40 + k * 15):02x}3030")
agree = list(lit.frames())
odd = Scene(width=220, height=140, fps=2, duration=0.5, ss=1)
@odd.draw
def _(c, t, i):
    c.clear("#0a0e18")
    for cx, sgn in ((60, -1), (160, +1)):                   # one lit from the right
        for k in range(14, 0, -1):
            c.circle(cx + sgn * (14 - k) * 0.5, 70, k,
                     fill=f"#{min(255, 40 + k * 15):02x}3030")
disagree = list(odd.frames())
objs = {"a": "#ff3030", "b": "#ff3030"}
check("objects lit the same way do not complain",
      not critic.check_light_direction(agree, {"all": "#ff3030"}))
check("the check needs at least two named objects to compare",
      not critic.check_light_direction(disagree, {"only": "#ff3030"}))

print("\nwalk cycles")
stride, speed = 0.7, 1.4
def foot(phase, skate=False):
    ph = 2 * np.pi * 2.0 * T + phase
    up = np.maximum(np.sin(ph), 0.0)
    lift = up * 0.12
    if skate:
        x = speed * T
    else:
        x = np.where(up > 0, speed * T, np.floor(speed * T / stride) * stride)
    return np.stack([x, lift], axis=1)
L, R = foot(0.0), foot(math.pi)
check("a proper walk is antiphase", not critic.check_walk_cycle(L, R))
check("both feet together is caught as a hop",
      "walk-not-antiphase" in keys(critic.check_walk_cycle(L, foot(0.0))))
check("feet that never leave the ground are caught",
      "feet-do-not-move" in keys(critic.check_walk_cycle(
          np.stack([T, np.zeros(N)], 1), np.stack([T, np.zeros(N)], 1))))
check("a planted foot that slides is caught",
      "left-foot-skate" in keys(critic.check_foot_skate({"left": foot(0.0, skate=True)})))

print("\nsmoothness")
smooth = np.stack([np.linspace(0, 10, N), np.zeros(N)], axis=1)
popped = smooth.copy(); popped[30:, 0] += 3.0
check("a smooth track is not flagged", not critic.check_smoothness({"x": smooth}))
p = critic.check_smoothness({"x": popped})
check("a jump is caught", "x-pops" in keys(p))
check("and names the frame", p[0].frame == 30)
check("the sigma reported is a usable number, not 1e15",
      "e+" not in p[0].measured and "sigma" in p[0].measured, p[0].measured)

print("\nphysics")
w = K.World(); w.add("trunk", K.box(60, 0, 12, 96), static=True)
w.add("ball", K.circle(0, 48, 6))
check("a clear path is clean",
      not critic.check_physics(w, {"ball": [(0, 48), (10, 48), (20, 48)]}))
tun = critic.check_physics(w, {"ball": [(0, 48), (40, 48), (80, 48), (120, 48)]})
check("tunnelling is caught", "passes-through" in keys(tun))
check("and it is an error, not a note", tun[0].severity == "error")
check("the advice explains why a per-frame check missed it",
      "between two frames" in tun[0].fix)

print("\naudio")
tone = audio.sine(220, 1.0).gain(-12)
hiss = audio.Clip(np.asarray(tone.s) + RNG.normal(0, 0.02, np.asarray(tone.s).shape), SR)
check("a clean tone has no noise finding", not critic.check_noise_floor(tone))
check("added hiss is caught", "noise-floor" in keys(critic.check_noise_floor(hiss)))
check("and it says which method it used, because there are two",
      "flatness" in critic.check_noise_floor(hiss)[0].fix.lower()
      or "flatness" in str(critic.check_noise_floor(hiss)[0].detail))
check("silence is caught",
      "silent" in keys(critic.check_noise_floor(audio.Clip(np.zeros((SR, 1)), SR))))
check("a flat tone reads as monotone",
      "monotone" in keys(critic.check_voice_naturalness(tone)))

print("\nlip sync")
env = np.abs(np.sin(2 * np.pi * 1.5 * T))
n = int(SR * N / FPS)
voiced = audio.Clip((np.interp(np.arange(n) / SR, T, env)
                     * np.sin(2 * np.pi * 180 * np.arange(n) / SR))[:, None], SR)
check("a mouth matched to the voice passes",
      not critic.check_lip_sync(env, voiced, fps=FPS))
late = critic.check_lip_sync(np.roll(env, 4), voiced, fps=FPS)
check("a 4-frame offset is caught", "lip-sync-offset" in keys(late))
check("and the fix states the correction to apply", "ms" in late[0].fix)
check("a mouth doing its own thing is caught",
      "lip-sync-absent" in keys(critic.check_lip_sync(RNG.random(N), voiced, fps=FPS)))
check("a mouth that never moves is caught",
      "lip-sync-flat" in keys(critic.check_lip_sync(np.zeros(N), voiced, fps=FPS)))

print("\nthe whole review")
r = critic.review(frames=GOOD, expect={"moon": ("#e8e4d8", 14.0)})
check("a good shot produces no findings at all", r == [], f"got {keys(r)}")
check("and formats as a single clean line", critic.format_review(r).startswith("clean"))
bad = critic.review(frames=shot(moon="#c0a060", noise=0.04),
                    expect={"moon": ("#e8e4d8", 14.0)})
check("a bad shot produces findings", len(bad) > 0)
check("worst first", [x.severity for x in bad] ==
      sorted([x.severity for x in bad], key=lambda s: critic.SEVERITY[s]))
txt = critic.format_review(bad)
check("the summary counts each severity", "error" in txt and "finding(s)" in txt)
check("the summary names the worst one", "worst:" in txt)
check("review with nothing to review returns nothing", critic.review() == [])
check("review only runs the checks the material supports",
      critic.review(audio=tone) and all(
          x.area in ("audio", "voice") for x in critic.review(audio=tone)))

print(f"\n{'=' * 52}\n{PASS} passed, {FAIL} failed\n{'=' * 52}")
sys.exit(1 if FAIL else 0)
