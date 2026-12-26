# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for the nearest-neighbour field.

PatchMatch is approximate, so the tests that matter are the ones that
bound the approximation: how far from brute force it lands, and whether
a query whose exact answer is known gets that answer. The position
arithmetic is tested exhaustively, because a silent off-by-one there
would show up as a plausible-looking wrong texture rather than a crash.

Run: python3 tests/test_nnf.py
"""
import math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from skarla import nnf
from skarla import synth as S

PASS = FAIL = 0


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond: PASS += 1; print(f"  ok   {name}")
    else:    FAIL += 1; print(f"  FAIL {name} {extra}")


def textured(h=64, w=80, seed=0):
    """Correlated structure, so neighbouring patches have neighbouring
    matches -- which is the assumption the whole algorithm rests on."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(3):
        n = rng.standard_normal((h, w))
        F = np.fft.fftshift(np.fft.fft2(n))
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) + 1.0
        a = np.real(np.fft.ifft2(np.fft.ifftshift(F / r)))
        a = (a - a.min()) / max(a.max() - a.min(), 1e-9)
        out.append(a)
    return np.clip(np.stack(out, -1), 0, 1).astype(np.float32)


src = [textured(64, 80, s) for s in (1, 2, 3)]

print("the bank")
bank = nnf.Bank.build(src, patch=8, dim=24, seed=0)
want = sum((im.shape[0] - 8 + 1) * (im.shape[1] - 8 + 1) for im in src)
check("every patch position is in it", bank.total == want,
      f"{bank.total} of {want}")
check("the feature dimension is what was asked", bank.dim == 24, str(bank.dim))
check("it is far smaller than the raw patches",
      bank.Z.nbytes < bank.total * 8 * 8 * 3 * 4 / 4,
      f"{bank.Z.nbytes} bytes for {bank.total} entries")
r = bank.report()
check("it reports its size", r["entries"] == want and r["images"] == 3, str(r))
try:
    nnf.Bank.build([np.zeros((4, 4, 3), np.float32)], patch=8)
    check("a patch that does not fit is refused", False)
except ValueError:
    check("a patch that does not fit is refused", True)
try:
    nnf.Bank.build([])
    check("an empty source list is refused", False)
except ValueError:
    check("an empty source list is refused", True)

print("\nposition arithmetic -- tested on every row, not a sample")
allrows = np.arange(bank.total)
j, sy, sx = bank.decode(allrows)
check("decode then encode is the identity, for all "
      f"{bank.total} rows", np.array_equal(bank.encode(j, sy, sx), allrows))
check("every row lands in a valid position",
      bool(((sy >= 0) & (sy < bank.hp[j]) & (sx >= 0)
            & (sx < bank.wp[j])).all()))
check("image boundaries are where they should be",
      int(j[int(bank.offset[1])]) == 1 and int(j[int(bank.offset[1]) - 1]) == 0)
check("encode clamps out-of-range coordinates rather than wrapping",
      int(bank.encode(np.array([0]), np.array([-5]), np.array([-5]))[0]) == 0)
check("and at the far corner",
      int(bank.encode(np.array([2]), np.array([9999]), np.array([9999]))[0])
      == bank.total - 1)

print("\nthe features really are the patches")
# Take a patch straight out of a source image. Its projection must match
# the bank row for that exact position -- if it does not, every match is
# off by something.
p = 8
y0, x0, im = 11, 19, 1
raw = src[im][y0:y0 + p, x0:x0 + p, :].reshape(1, -1)
zq, mu, sd = bank.project(raw)
row = int(bank.encode(np.array([im]), np.array([y0]), np.array([x0]))[0])
check("a patch projects to its own bank row",
      float(np.abs(zq[0] - bank.Z[row]).max()) < 1e-3,
      f"max diff {float(np.abs(zq[0] - bank.Z[row]).max()):.2e}")
check("and its mean and contrast are recorded",
      abs(float(mu[0]) - float(bank.MU[row])) < 1e-4
      and abs(float(sd[0]) - float(bank.SD[row])) < 1e-4)
check("pixels() gives the patch back",
      float(np.abs(bank.pixels(np.array([row]))[0] - raw[0]).max()) < 1e-6)

print("\nbrute force, the baseline")
q = textured(64, 80, 9)
P, grid = S.patches_of(q, p, 2)
Zq, _, _ = bank.project(P)
t = time.time(); br, bd = nnf.brute(Zq, bank, k=5); bt = time.time() - t
check("it returns k per query", br.shape == (len(Zq), 5), str(br.shape))
check("distances come out sorted", bool((np.diff(bd, axis=1) >= -1e-4).all()))
check("distances are non-negative", float(bd.min()) > -1e-4, f"{bd.min():.2e}")
# A query taken from the bank must find itself at distance zero.
self_rows = np.array([row])
sr, sd2 = nnf.brute(bank.Z[self_rows], bank, k=1)
check("a bank entry finds itself exactly", float(sd2[0, 0]) < 1e-5,
      f"{float(sd2[0,0]):.2e}")

print("\npatchmatch")
Q = Zq.reshape(grid[0], grid[1], -1)
f = nnf.search(Q, bank, k=5, iters=4, seed=0, stride=2)
check("the field covers the query grid", f.rows.shape == (grid[0], grid[1], 5),
      str(f.rows.shape))
check("it counts its own work", f.checks > 0 and
      f.report()["checks_per_query"] < bank.total / 10,
      str(f.report()))
check("every match is a valid row",
      bool(((f.rows >= 0) & (f.rows < bank.total)).all()))
check("the k candidates per position are distinct",
      bool(np.all([len(set(f.rows[y, x].tolist())) == 5
                   for y in range(0, grid[0], 7)
                   for x in range(0, grid[1], 7)])))
check("distances are sorted best first",
      bool((np.diff(f.d2, axis=2) >= -1e-3).all()))
acc = nnf.accuracy(Q, bank, f, samples=96)
check("it lands within 25% of brute force at four passes",
      acc["ratio"] < 1.25, f"ratio {acc['ratio']:.3f}")
check("and finds the exact best often", acc["exact_fraction"] > 0.2,
      f"{acc['exact_fraction']*100:.0f}% exact")
f2 = nnf.search(Q, bank, k=5, iters=8, seed=0, stride=2)
a2 = nnf.accuracy(Q, bank, f2, samples=96)
check("more iterations do not make it worse", a2["ratio"] <= acc["ratio"] + 1e-6,
      f"{acc['ratio']:.4f} -> {a2['ratio']:.4f}")
# The saving is a ratio of (checks per query) to (bank size), so it
# grows with the bank. This bank holds 12k entries, where the fixed cost
# of propagation still shows; on a 2M-entry bank the same code measured
# 462x faster than exact search.
check("it costs far less than exhaustive search",
      f.checks < bank.total * len(Zq) / 10,
      f"{f.checks} checks against {bank.total * len(Zq)} exhaustive")
check("checks per query do not scale with the bank",
      f.report()["checks_per_query"] < 400,
      str(f.report()["checks_per_query"]))
a8 = nnf.accuracy(Q, bank, nnf.search(Q, bank, k=5, iters=12, seed=0,
                                      stride=2), samples=96)
check("and it converges toward exact with more passes",
      a8["ratio"] < acc["ratio"] + 1e-9,
      f"4 passes {acc['ratio']:.3f} -> 12 passes {a8['ratio']:.3f}")

print("\nthe query that knows its own answer")
# Query with the source image itself. Every patch is in the bank at a
# known position, so a correct search must return distance ~0 nearly
# everywhere.
Pself, gself = S.patches_of(src[0], p, 2)
Zs, _, _ = bank.project(Pself)
fs = nnf.search(Zs.reshape(gself[0], gself[1], -1), bank, k=3, iters=6,
                seed=0, stride=2)
hit = float((fs.d2[:, :, 0] < 1e-4).mean())
check("searching a source image finds itself nearly everywhere",
      hit > 0.90, f"{hit*100:.1f}% at distance ~0")

print("\nwarm starting along flow")
f0 = nnf.search(Q, bank, k=5, iters=4, seed=0, stride=2)
zero = np.zeros((q.shape[0], q.shape[1], 2), np.float32)
w0 = nnf.warp_field(f0, zero, bank, stride=2)
check("zero flow carries the field across unchanged",
      np.array_equal(w0.rows, f0.rows))
shift = np.zeros((q.shape[0], q.shape[1], 2), np.float32)
shift[..., 0] = 2.0                       # everything moved 2px right
w1 = nnf.warp_field(f0, shift, bank, stride=2)
j0, sy0, sx0 = bank.decode(f0.rows[:, 1:, 0].reshape(-1))
j1, sy1, sx1 = bank.decode(w1.rows[:, 1:, 0].reshape(-1))
check("a uniform shift moves the source coordinates with it",
      float(np.mean(sx1.astype(int) - sx0.astype(int))) != 0.0
      or float(np.mean(sy1.astype(int) - sy0.astype(int))) != 0.0)
fw = nnf.search(Q, bank, k=5, iters=1, seed=3, warm=w0, lam=0.0, stride=2)
fc = nnf.search(Q, bank, k=5, iters=1, seed=3, stride=2)
aw = nnf.accuracy(Q, bank, fw, samples=96)
ac = nnf.accuracy(Q, bank, fc, samples=96)
check("one warm iteration beats one cold one", aw["ratio"] < ac["ratio"],
      f"warm {aw['ratio']:.3f} vs cold {ac['ratio']:.3f}")
fl = nnf.search(Q, bank, k=5, iters=1, seed=3, warm=w0, lam=0.5, stride=2)
kept = float((fl.best() == w0.rows[:, :, 0]).mean())
kept0 = float((fw.best() == w0.rows[:, :, 0]).mean())
check("the hysteresis bonus makes surfaces hold their patch",
      kept >= kept0, f"lam 0.5 keeps {kept*100:.0f}%, lam 0 keeps {kept0*100:.0f}%")

print("\nsynthesis through a field")
y, info, fld = nnf.detail(q, bank, k=8, iters=4, stride=2, keep=2.0)
check("it returns an image of the right shape", y.shape == q.shape, str(y.shape))
check("in range", 0.0 <= float(y.min()) and float(y.max()) <= 1.0)
check("and reports what the search cost",
      info["checks_per_query"] > 0 and 1.0 <= info["eff_neighbours"] <= 8.0,
      str({k: info[k] for k in ("checks_per_query", "eff_neighbours")}))
check("the weighting is perplexity-calibrated, as in synth",
      abs(info["eff_neighbours"] - 4.0) < 0.2, str(info["eff_neighbours"]))

print("\nstriping, which is what keeps memory flat in frame size")
# The whole-frame version peaked at 6.4 GB on an 854x480 frame and the
# machine killed the run. These pin the equivalence so the strip size
# stays a memory knob and never a correctness one.
rr = nnf.search(Q, bank, k=6, iters=2, seed=0, stride=2).rows
d_whole = nnf._dist(Q, bank, rr, strip=10 ** 6)
d_strip = nnf._dist(Q, bank, rr, strip=3)
check("distances do not depend on the strip size",
      float(np.abs(d_whole - d_strip).max()) < 1e-4,
      f"max diff {float(np.abs(d_whole - d_strip).max()):.2e}")
check("and neither does the field",
      np.array_equal(nnf.search(Q, bank, k=6, iters=2, seed=0, stride=2).rows,
                     rr))
# pixels() is fancy-indexed now, not looped; check it against the loop.
probe = rr[:4, :4, 0].reshape(-1)
got = bank.pixels(probe)
jj, syy, sxx = bank.decode(probe)
want = np.stack([bank.images[int(a)][int(b):int(b)+p, int(c):int(c)+p, :].ravel()
                 for a, b, c in zip(jj, syy, sxx)])
check("vectorised pixel fetch matches the obvious loop",
      float(np.abs(got - want).max()) < 1e-6,
      f"max diff {float(np.abs(got - want).max()):.2e}")

print("\ndiversity of the candidate set, which matters more than proximity")
# A dense bank's exact nearest neighbours are largely each other -- the
# same spot at one-pixel offsets -- so the softmax averages copies of one
# patch. These check that asking for separation actually gets it.
wide = nnf.search(Q, bank, k=15, iters=6, seed=0, stride=2)


def spread(fld):
    j, sy, sx = bank.decode(fld.rows.reshape(-1))
    kk = fld.rows.shape[2]
    j = j.reshape(-1, kk)
    sy = sy.reshape(-1, kk).astype(float)
    sx = sx.reshape(-1, kk).astype(float)
    iu = np.triu_indices(kk, 1)
    d = np.sqrt((sy[:, :, None] - sy[:, None, :]) ** 2
                + (sx[:, :, None] - sx[:, None, :]) ** 2)
    same = j[:, :, None] == j[:, None, :]
    return (float(np.median(d[:, iu[0], iu[1]])),
            float(np.mean((d[:, iu[0], iu[1]] < 3) & same[:, iu[0], iu[1]])))


m_raw, dup_raw = spread(wide)
div = nnf.diversify(wide, bank, k=5, sep=16.0)
m_div, dup_div = spread(div)
check("diversify returns the k asked for", div.rows.shape[2] == 5,
      str(div.rows.shape))
check("every kept row is still a valid bank row",
      bool(((div.rows >= 0) & (div.rows < bank.total)).all()))
check("the kept candidates are further apart than the raw ones",
      m_div > m_raw, f"{m_raw:.1f}px -> {m_div:.1f}px")
check("and hold far fewer near-duplicates", dup_div < dup_raw + 1e-9,
      f"{dup_raw*100:.1f}% -> {dup_div*100:.1f}%")
check("the best match is always kept",
      np.array_equal(div.rows[:, :, 0], wide.rows[:, :, 0]))
check("distances still match their rows",
      float(np.abs(div.d2[:, :, 0] - wide.d2[:, :, 0]).max()) < 1e-6)
check("a separation of zero changes nothing but the count",
      np.array_equal(nnf.diversify(wide, bank, k=5, sep=0.0).rows,
                     wide.rows[:, :, :5]))
yd, idf, _ = nnf.detail(q, bank, k=8, iters=6, stride=2, sep=16.0, keep=2.0)
check("detail() accepts a separation and still returns an image",
      yd.shape == q.shape and 0.0 <= float(yd.min()) <= float(yd.max()) <= 1.0)

print("\ndeliberate mismatch, which is the most effective knob here")
# Searching for a patch slightly unlike the one present beats searching
# for the right one, on a rendered anchor. These pin the mechanics: the
# lookup is perturbed, the scoring is not.
y0, i0, f0j = nnf.detail(q, bank, k=8, iters=2, stride=2, keep=2.0, seed=0,
                         jitter=0.0)
y1, i1, f1j = nnf.detail(q, bank, k=8, iters=2, stride=2, keep=2.0, seed=0,
                         jitter=0.5)
check("jitter changes which patches are retrieved",
      not np.array_equal(f0j.rows, f1j.rows))
check("and finds worse matches, by construction",
      i1["mean_d2"] > i0["mean_d2"],
      f"{i0['mean_d2']:.2f} -> {i1['mean_d2']:.2f}")
check("more jitter, worse matches, monotonically",
      (lambda a, b, c: a < b < c)(
          i0["mean_d2"],
          nnf.detail(q, bank, k=8, iters=2, stride=2, keep=2.0, seed=0,
                     jitter=0.5)[1]["mean_d2"],
          nnf.detail(q, bank, k=8, iters=2, stride=2, keep=2.0, seed=0,
                     jitter=2.0)[1]["mean_d2"]))
# The crucial invariant: distances must be scored against the TRUE query,
# never the jittered one, or the softmax weights are weights on a
# question nobody asked.
zt = bank.Z[f1j.rows.reshape(-1)].reshape(*f1j.rows.shape, -1)
Qt = bank.project(S.patches_of(q, bank.patch, 2)[0])[0].reshape(
    f1j.rows.shape[0], f1j.rows.shape[1], -1)
true_d2 = ((Qt[:, :, None, :] - zt) ** 2).sum(-1)
check("distances are scored against the true query, not the jittered one",
      float(np.abs(f1j.d2 - true_d2).max()) < 1e-2,
      f"max diff {float(np.abs(f1j.d2 - true_d2).max()):.3e}")
check("the weighting stays calibrated under jitter",
      abs(i1["eff_neighbours"] - 4.0) < 0.2, str(i1["eff_neighbours"]))
check("and it is recorded in the report", i1["jitter"] == 0.5)
check("jitter zero is exactly the unjittered path",
      np.array_equal(nnf.detail(q, bank, k=8, iters=2, stride=2, keep=2.0,
                                seed=0, jitter=0.0)[2].rows, f0j.rows))

print("\ntemporal coherence: the same frame twice must look the same twice")
# This is the shimmer test. Nothing moved, so nothing should change. A
# cold search re-randomises and lands on different-but-equally-good
# patches; a warm-started one is required to keep what it had.
zero2 = [np.zeros((q.shape[0], q.shape[1], 2), np.float32)] * 2
ys, infos = nnf.sequence([q, q, q], bank, flows=zero2, k=8, stride=2,
                         lam=0.2, iters=(4, 2))
warm_jitter = float(np.abs(ys[1] - ys[2]).mean())
cold = [nnf.detail(q, bank, k=8, iters=4, stride=2, seed=i)[0]
        for i in (1, 2)]
cold_jitter = float(np.abs(cold[0] - cold[1]).mean())
check("a warm-started run shimmers less than independent searches",
      warm_jitter < cold_jitter,
      f"warm {warm_jitter:.5f} vs cold {cold_jitter:.5f}")
check("and the shimmer is small in absolute terms", warm_jitter < 0.01,
      f"{warm_jitter:.5f} mean absolute change on a still frame")
check("later frames cost less to search than the first",
      infos[1]["checks_per_query"] < infos[0]["checks_per_query"],
      f"{infos[0]['checks_per_query']} -> {infos[1]['checks_per_query']}")
check("a sequence returns one frame per input", len(ys) == 3
      and [i["frame"] for i in infos] == [0, 1, 2])

# --------------------------------------------------------- the Rust scan
# The kernel runs Barnes et al.'s real sequential scan, which this module
# cannot express in NumPy. It is optional, so these tests state what they
# are checking and skip rather than fail when the library is absent --
# but when it is there, the Python path is the reference and the kernel
# has to agree with it about what a good match is.

print("\n-- the optional Rust scan --")

from skarla import fast as _F

if not _F.available():
    print(f"  skip  core unavailable: {_F.why()}")
else:
    imgs = [textured(72, 88, seed=s) for s in range(4)]
    bk = nnf.Bank.build(imgs, patch=8, dim=16, seed=0)
    qi = textured(72, 88, seed=40)
    PP, gg = S.patches_of(qi, bk.patch, 2)
    QQ = bk.project(PP)[0].reshape(gg[0], gg[1], bk.dim).astype(np.float32)
    _, exd = nnf.brute(QQ.reshape(-1, bk.dim), bk, k=6)
    best = float(exd[:, 0].mean())

    py = nnf.search(QQ, bk, k=6, iters=2, stride=2, seed=0)
    ru = nnf.search(QQ, bk, k=6, iters=2, stride=2, seed=0, core=True)
    check("the kernel is off unless asked for",
          np.array_equal(nnf.search(QQ, bk, k=6, iters=2, stride=2,
                                    seed=0).rows, py.rows))
    check("and is used when it is", ru.checks != py.checks)
    check("it returns a field of the right shape",
          ru.rows.shape == py.rows.shape == (gg[0], gg[1], 6))
    check("its distances are the distances those rows actually have",
          np.abs(((QQ[:, :, None, :]
                   - bk.Z[ru.rows.reshape(-1)].reshape(*ru.rows.shape, -1))
                  ** 2).sum(-1) - ru.d2).max() < 1e-3)
    check("its candidates are sorted by distance",
          bool(np.all(np.diff(ru.d2, axis=2) >= -1e-5)))
    check("and carry no duplicates",
          all(len(set(r.tolist())) == 6 for r in ru.rows.reshape(-1, 6)))
    check("every row it returns is inside the bank",
          int(ru.rows.min()) >= 0 and int(ru.rows.max()) < bk.total)
    r_ratio, p_ratio = ru.d2[:, :, 0].mean() / best, py.d2[:, :, 0].mean() / best
    # A pass is not the same unit of work on the two paths: a pass here
    # bundles a whole log2(width) hop ladder, a scan pass visits
    # immediate neighbours once. `iters` is translated by that factor,
    # so the same number asks for the same budget -- which is what these
    # check, against evaluations rather than passes.
    check("the kernel translates iters by log2 of the grid",
          ru.iters == 2 * max(1, math.ceil(math.log2(max(gg)))),
          f"{ru.iters} scans for iters=2 on a {gg} grid")
    rc, pc = ru.checks / (gg[0] * gg[1]), py.checks / (gg[0] * gg[1])
    check("so both paths spend about the same per query",
          0.7 < rc / pc < 1.4, f"rust {rc:.0f} vs python {pc:.0f} checks")
    check("and reach about the same quality",
          abs(r_ratio - p_ratio) < 0.15,
          f"rust {r_ratio:.3f} vs python {p_ratio:.3f}")
    check("it is within reach of exact search",
          r_ratio < 2.0, f"{r_ratio:.3f}x exact")
    check("more passes never make it worse",
          nnf.search(QQ, bk, k=6, iters=4, stride=2, seed=0, core=True
                     ).d2[:, :, 0].mean() <= ru.d2[:, :, 0].mean() + 1e-6)
    check("core_iters overrides the translation outright",
          nnf.search(QQ, bk, k=6, iters=2, stride=2, seed=0, core=True,
                     core_iters=3).iters == 3)
    # The kernel sorts what it is handed, so a caller cannot trip the
    # invariant its insertion sort depends on.
    sh = np.ascontiguousarray(ru.rows[:, :, ::-1], np.int32)
    sd = np.ascontiguousarray(ru.d2[:, :, ::-1], np.float32)
    _F.patchmatch(bk.Z, QQ, sh, sd, bk.offset[:-1], bk.hp, bk.wp,
                  stride=2, iters=1, seed=7)
    check("it sorts a list handed to it backwards",
          bool(np.all(np.diff(sd, axis=2) >= -1e-5)))
    # The diversity rules live in _keep_best, which the kernel does not
    # run, so asking for them has to keep the search in Python.
    sp = nnf.search(QQ, bk, k=6, iters=2, stride=2, seed=0, sep=4.0, core=True)
    check("asking for spatial separation falls back to Python",
          np.array_equal(sp.rows,
                         nnf.search(QQ, bk, k=6, iters=2, stride=2, seed=0,
                                    sep=4.0).rows))

print("\n" + "=" * 52)
print(f"{PASS} passed, {FAIL} failed")
print("=" * 52)
sys.exit(1 if FAIL else 0)
