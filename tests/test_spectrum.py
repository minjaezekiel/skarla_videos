# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for spectral matching.

The claim this module makes is narrow and checkable: it measures how a
reference set's energy is distributed across frequency, builds the
attenuation that carries another image to that distribution, and applies
it without moving an edge. So these tests check the measurement on
signals whose spectrum is known by construction, check that the filter
can only ever remove energy, and check the zero-phase property directly
on a step -- the property that keeps a filtered anchor pixel-aligned
with the flow field computed from the unfiltered one.

Run: python3 tests/test_spectrum.py
"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import spectrum as sp

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def pink(h=128, w=160, seed=0, slope=1.0):
    """Noise shaped by 1/f**slope -- the first-order model of a photograph."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        F = np.fft.fftshift(np.fft.fft2(rng.standard_normal((h, w))))
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) + 1.0
        a = np.real(np.fft.ifft2(np.fft.ifftshift(F / r ** slope)))
        a = (a - a.min()) / max(float(np.ptp(a)), 1e-12)
        out.append(a)
    return np.clip(np.stack(out, -1), 0, 1).astype(np.float32)


def sine(h=128, w=128, cycles=16):
    """A pure horizontal sinusoid: all its energy sits at one frequency."""
    x = np.arange(w)
    a = 0.5 + 0.4 * np.cos(2 * np.pi * cycles * x / w)
    return np.repeat(a[None, :], h, 0).astype(np.float32)


print("-- the radial spectrum reads what is actually there --")

c, p = sp.radial_power(sine(128, 128, cycles=16))
# A sinusoid at 16 cycles across 128 px sits at 16/64 = 0.25 of the way
# to Nyquist, which on this radius convention is r = 0.25.
peak = float(c[int(np.argmax(p))])
check("a pure sinusoid peaks at its own frequency", abs(peak - 0.25) < 0.05,
      f"peak at r={peak:.3f}, expected 0.25")

c2, p2 = sp.radial_power(sine(128, 128, cycles=48))
peak2 = float(c2[int(np.argmax(p2))])
check("and moves when the sinusoid does", abs(peak2 - 0.75) < 0.05,
      f"peak at r={peak2:.3f}, expected 0.75")
check("bins run out to the corner of the spectrum",
      abs(float(sp.bin_centres(64)[-1]) - sp.RMAX) < 0.03)

flat = np.random.default_rng(1).random((128, 160, 3)).astype(np.float32)
_, pf = sp.radial_power(flat)
lo, hi = pf[4:12].mean(), pf[40:48].mean()
check("white noise is flat across frequency", 0.5 < hi / max(lo, 1e-12) < 2.0,
      f"high/low = {hi/max(lo,1e-12):.2f}")
_, pp = sp.radial_power(pink())
check("and pink noise is not", pp[4:12].mean() > 20 * pp[40:48].mean(),
      f"low {pp[4:12].mean():.3e} high {pp[40:48].mean():.3e}")

print("\n-- the profile describes shape, not exposure --")

a = pink(seed=2)
_, p_a = sp.profile([a])
_, p_2a = sp.profile([np.clip(a * 0.5 + 0.25, 0, 1)])
check("halving contrast leaves the profile alone",
      np.allclose(p_a, p_2a, rtol=1e-4),
      f"max rel {np.max(np.abs(p_a - p_2a) / np.maximum(p_a, 1e-12)):.2e}")
head = (a * 0.7).astype(np.float32)          # headroom, so nothing clips
_, p_lo = sp.profile([head])
_, p_hi = sp.profile([head + 0.25])
check("and a constant offset leaves it identical",
      np.allclose(p_lo, p_hi, rtol=1e-5),
      f"max rel {np.max(np.abs(p_lo - p_hi) / np.maximum(p_lo, 1e-12)):.2e}")
mid = (sp.bin_centres() > sp.BAND[0]) & (sp.bin_centres() <= sp.BAND[1])
check("the profile is normalised on the mid band",
      abs(float(p_a[mid].sum()) - 1.0) < 1e-9,
      f"mid-band sum {float(p_a[mid].sum()):.6f}")
check("profile() accepts one bare image", sp.profile(a)[1].shape == (sp.BINS,))
try:
    sp.profile([]); check("an empty set is refused", False)
except ValueError:
    check("an empty set is refused", True)

print("\n-- the gain can only take energy away --")

sharp, soft = pink(seed=3, slope=0.6), pink(seed=3, slope=1.6)
_, ps = sp.profile([sharp])
_, pq = sp.profile([soft])
g = sp.gain_for(ps, pq)
check("gain never exceeds 1 by default", g.max() <= 1.0 + 1e-9,
      f"max gain {g.max():.4f}")
check("gain is monotone non-increasing", np.all(np.diff(g) <= 1e-9))
check("the mid band and below are untouched",
      np.allclose(g[sp.bin_centres() <= sp.BAND[1]], 1.0))
check("and the top is not", g[-1] < 0.95, f"top gain {g[-1]:.3f}")
check("matching a profile to itself is the identity filter",
      np.allclose(sp.gain_for(ps, ps), 1.0, atol=1e-6))
g_up = sp.gain_for(pq, ps, lowpass_only=False, monotone=False)
check("lowpass_only=False will boost a deficient band", g_up[-1] > 1.0,
      f"top gain {g_up[-1]:.3f}")
try:
    sp.gain_for(np.ones(8), np.ones(9)); check("mismatched profiles refused", False)
except ValueError:
    check("mismatched profiles refused", True)

print("\n-- applying it --")

f = sp.fit([sharp], [soft])
y = f.apply(sharp)
check("output keeps the input's shape and dtype",
      y.shape == sharp.shape and y.dtype == np.float32)
check("the mean survives (DC is untouched)",
      abs(float(y.mean()) - float(sharp.mean())) < 2e-3,
      f"{sharp.mean():.5f} -> {y.mean():.5f}")
check("output stays in range", y.min() >= 0.0 and y.max() <= 1.0)

before = abs(sp.octave(sharp) - sp.octave(soft))
after = abs(sp.octave(y) - sp.octave(soft))
check("it moves the image toward the target spectrum", after < before,
      f"gap {before:.5f} -> {after:.5f}")
check("an identity filter is a no-op",
      np.allclose(sp.Filter(sp.bin_centres(), np.ones(sp.BINS)).apply(sharp),
                  sharp, atol=2e-3))

# Zero phase is the property that matters for the pipeline: the anchor
# must stay pixel-aligned with a flow field measured before filtering.
step = np.zeros((128, 128), np.float32); step[:, 64:] = 1.0
row = f.apply(step)[64]
cross = int(np.argmin(np.abs(row - 0.5)))
check("a step edge does not move", cross in (63, 64), f"crossing at x={cross}")
check("and the blur around it is symmetric",
      abs(float((row[64:80] - 0.5).sum() + (row[48:64] - 0.5).sum())) < 1e-4)
check("greyscale input is handled", f.apply(step).shape == step.shape)
u8 = (sharp * 255).astype(np.uint8)
yu = f.apply(u8)
check("so is 0-255 input", yu.max() > 1.5 and yu.max() <= 255.0,
      f"max {yu.max():.1f}")

# An FFT treats the frame as periodic; without padding the left edge
# bleeds into the right one. A frame that is bright on one side and dark
# on the other is the worst case for that.
ramp = np.zeros((96, 96), np.float32); ramp[:, :48] = 1.0
hard = sp.Filter(sp.bin_centres(), np.clip(1.0 - sp.bin_centres(), 0, 1))
out = hard.apply(ramp)
check("reflect padding keeps the far edge clean",
      float(out[:, -1].mean()) < 0.05 and float(out[:, 0].mean()) > 0.95,
      f"left {out[:, 0].mean():.3f} right {out[:, -1].mean():.3f}")

print("\n-- the strength knob --")

check("alpha=0 is the identity", np.allclose(f.apply(sharp, alpha=0.0), sharp,
                                             atol=2e-3))
check("alpha=1 is the fitted filter",
      np.allclose(f.apply(sharp, alpha=1.0), y))
oc = [sp.octave(f.apply(sharp, alpha=a)) for a in (0.0, 0.5, 1.0, 2.0)]
check("and it moves the spectrum monotonically",
      all(oc[i] >= oc[i + 1] - 1e-9 for i in range(3)),
      " ".join(f"{v:.5f}" for v in oc))
check("at() returns a filter, not an image",
      isinstance(f.at(0.5), sp.Filter) and
      np.allclose(f.at(0.5).gain, np.sqrt(f.gain)))
try:
    f.at(-1); check("a negative alpha is refused", False)
except ValueError:
    check("a negative alpha is refused", True)

print("\n-- the top-octave fraction, as a control variable --")

check("noise puts far more energy in the top octave than pink does",
      sp.octave(flat) > 3 * sp.octave(pink(seed=4)),
      f"{sp.octave(flat):.4f} vs {sp.octave(pink(seed=4)):.4f}")
check("octave is a fraction", 0.0 < sp.octave(pink(seed=5)) < 1.0)
check("octave_of averages a set",
      abs(sp.octave_of([flat, flat]) - sp.octave(flat)) < 1e-9)
check("octave_of accepts one bare image",
      abs(sp.octave_of(flat) - sp.octave(flat)) < 1e-9)

tgt = sp.octave(soft)
m = sp.match_octave(sharp, tgt)
check("match_octave hits its target",
      abs(sp.octave(m) - tgt) < 0.25 * tgt,
      f"asked {tgt:.5f}, got {sp.octave(m):.5f}")
check("and leaves the mean alone",
      abs(float(m.mean()) - float(sharp.mean())) < 2e-3)
check("asking for the spectrum it already has changes little",
      abs(sp.octave(sp.match_octave(sharp, sp.octave(sharp)))
          - sp.octave(sharp)) < 0.05 * sp.octave(sharp))
for bad in (0.0, 1.0, -0.2, 1.5):
    try:
        sp.match_octave(sharp, bad); check(f"target {bad} refused", False); break
    except ValueError:
        pass
else:
    check("targets outside (0,1) are refused", True)

print("\n-- reporting --")

check("cutoff finds the half-gain frequency",
      abs(sp.Filter(sp.bin_centres(),
                    np.where(sp.bin_centres() < 0.5, 1.0, 0.4)).cutoff() - 0.5)
      < 0.05)
check("and reports 1.0 when the gain never halves",
      sp.Filter(sp.bin_centres(), np.full(sp.BINS, 0.9)).cutoff() == 1.0)
check("report mentions the cutoff", "half-gain" in f.report())
text = sp.compare([sharp, soft], [soft])
check("compare writes a line per image", len(text.splitlines()) == 3)
check("and says which one already matches",
      "1.00x" in text.splitlines()[2] or "1.0" in text.splitlines()[2],
      text.splitlines()[2])

print("\n-- the finding this module exists for --")

# The rendered anchor's defect is excess high frequency, not a shortage.
# Reproduce that shape in miniature: an aliased image is sharp noise laid
# over structure, and the filter should take it back toward the target
# without touching the structure.
rng = np.random.default_rng(7)
base = pink(seed=8, slope=1.3)
aliased = np.clip(base + 0.06 * rng.standard_normal(base.shape), 0, 1).astype(np.float32)
check("the aliased image overshoots the reference",
      sp.octave(aliased) > 1.5 * sp.octave(base),
      f"{sp.octave(aliased):.5f} vs {sp.octave(base):.5f}")
fixed = sp.match(aliased, [base])
check("and the fitted filter brings it back",
      abs(sp.octave(fixed) - sp.octave(base))
      < 0.5 * abs(sp.octave(aliased) - sp.octave(base)),
      f"{sp.octave(aliased):.5f} -> {sp.octave(fixed):.5f}, "
      f"target {sp.octave(base):.5f}")
check("without inventing anything: it is strictly an attenuation",
      sp.fit([aliased], [base]).gain.max() <= 1.0 + 1e-9)

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
