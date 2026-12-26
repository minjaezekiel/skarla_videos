# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the synthesised vowels really are the vowels they claim.

`voice.formant_speak` builds speech from arithmetic: a glottal source and
three resonances per vowel, no recording and no system TTS. This script
takes the claim apart by measuring the output rather than listening to it
-- the whole toolkit's habit -- using linear prediction, which is the
standard way to estimate formants.

    $ python3 examples/formants.py

    vowel   reference F1/F2/F3       measured F1/F2/F3        error
      a      730 1090 2440            709 1099 2434          21   9   6 Hz
      e      530 1840 2480            518 1820 2501          12  20  21 Hz
      i      270 2290 3010            275 2280 3013           5  10   3 Hz
      o      570  840 2410            557  853 2415          13  13   5 Hz
      u      300  870 2240            305  880 2251           5  10  11 Hz

    mean 11 Hz, worst 21 Hz, across 15 formants of 5 vowels

Two things had to be right to get that, and both are easy to get wrong:

**Decimate before fitting.** LPC order has to be about one pole per kHz of
sample rate plus a few, so 44.1 kHz wants order ~46 and is ill-conditioned
there. Order 12 at full rate finds two formants and misses the other
thirteen. Lowpass to ~11 kHz first and order 14 is right.

**Rank the poles by bandwidth, not by frequency.** A resonance is narrow; a
spurious pole is wide. Taking the three lowest-frequency candidates put a
690 Hz artefact in `e` between F1 and F2 and pushed F3 off the end.
"""
import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from skarla import voice


def formants(clip, n=3, order=14, target_sr=11025):
    """The n strongest resonances of the loudest window, by linear prediction."""
    a = np.asarray(clip.s, np.float64).mean(axis=1)
    sr = clip.sample_rate
    d = max(1, int(round(sr / target_sr)))
    k = np.hanning(4 * d + 1)
    a, sr = np.convolve(a, k / k.sum(), "same")[::d], sr / d

    w = min(512, len(a))
    i = int(np.argmax(np.convolve(a ** 2, np.ones(w) / w, "same")))
    x = a[max(0, i - w // 2):][:w]
    if len(x) < w:
        x = np.pad(x, (0, w - len(x)))
    x = np.append(x[0], x[1:] - 0.97 * x[:-1]) * np.hamming(len(x))

    r = np.correlate(x, x, "full")[len(x) - 1:][:order + 1]
    A, e = np.array([1.0]), r[0]
    for m in range(1, order + 1):                       # Levinson-Durbin
        kk = -(A @ r[m:0:-1]) / e
        A = np.append(A, 0.0) + kk * np.append(0.0, A[::-1])
        e *= (1 - kk * kk)

    cand = []
    for z in np.roots(A):
        if np.imag(z) <= 0:
            continue
        f = float(np.angle(z) * sr / (2 * np.pi))
        bw = float(-(sr / np.pi) * np.log(abs(z)))
        if 180 < f < 4000 and bw < 700:
            cand.append((bw, f))
    cand.sort()                                          # narrowest first
    return sorted(round(f) for _, f in cand[:n])


def main():
    print("vowel   reference F1/F2/F3       measured F1/F2/F3        error")
    err_all = []
    for v in "aeiou":
        ref = voice.FORMANTS[v]
        got = (formants(voice.formant_speak(v * 8, f0=110.0)) + [0, 0, 0])[:3]
        err = [abs(a - b) for a, b in zip(got, ref)]
        err_all += err
        print(f"  {v}      {ref[0]:4d} {ref[1]:4d} {ref[2]:4d}"
              f"           {got[0]:4d} {got[1]:4d} {got[2]:4d}"
              f"         {err[0]:3d} {err[1]:3d} {err[2]:3d} Hz")
    worst = max(err_all)
    print(f"\nmean {np.mean(err_all):.0f} Hz, worst {worst} Hz, "
          f"across {len(err_all)} formants of 5 vowels")
    ok = worst < 60
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
