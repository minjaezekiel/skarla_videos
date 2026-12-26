# Contributing

## Sign your commits off

skarla is dual-licensed (see [LICENSING.md](LICENSING.md)), and that depends on
clear provenance for every line. Sign each commit off under the
[Developer Certificate of Origin](https://developercertificate.org/):

```bash
git commit -s
```

That adds a `Signed-off-by:` line stating you have the right to submit the work
under the project's licence. Commits without it cannot be merged — not as
bureaucracy, but because a single unattributed contribution permanently ends
the project's ability to offer a commercial licence.

Substantial contributions may additionally be asked to sign a contributor
licence agreement.

## Running the tests

```bash
python3 tests/run_all.py            # all 25 suites, ~165s
python3 tests/run_all.py rig camera # only matching suites
python3 tests/test_rig_qc.py        # one suite, full output
SKARLA_NO_RUST=1 python3 tests/run_all.py   # again, without the Rust core
```

**Run it both ways.** The optional Rust rasteriser is on whenever it is
built, so the ordinary run exercises it and the pure-Python renderer goes
untested unless you ask for it. `tests/test_fast.py` compares the two, but
see the second bullet below: that comparison cannot catch a bug they share,
and what does catch those is the rest of the suite -- which asserts against
analytic answers -- running on each backend in turn.

The suites are plain scripts with no framework: each prints `N passed, M
failed` and exits non-zero on failure. `run_all.py` runs each in its own
interpreter and aggregates, counting a suite that dies before printing a tally
as a failure regardless of its exit code.

**A new module needs a new suite.** Assert against published tables, hand-
computed answers, or analytic cases wherever one exists — several real bugs in
this codebase were found that way and would not have been found by a snapshot
test.

Two things that do not count as tests:

* `check("...", True)` — asserts nothing. If reaching the line is the
  assertion, say so by testing the thing that got you there.
* comparing an implementation against itself. A differential test between a
  fast path and a reference path cannot catch a bug they share; the near-plane
  clipper bug in `three.py` survived exactly such a test and was caught by a
  tessellation-invariance property instead.

## OpenCV is optional, and must stay optional

Every `cv2` call sits behind `if _cv2 is not None:` with a NumPy fallback in
[`skarla/_imageops.py`](skarla/_imageops.py). CI runs the whole suite with cv2
absent, because this claim was once false: resizing round-tripped through
uint8, the pyramid upsample was nearest-neighbour, `np.gradient` stood in for a
Sobel, and connected components silently reported "one piece" for every matte.

If you add a cv2 call, add its fallback and verify the two agree numerically.

## Platform code

macOS Vision and `say` are reached through helper processes that exchange
JSON. Keep it that way: it is what makes a MediaPipe or ONNX backend a matter
of emitting the same JSON rather than a rewrite.

## Style

Follow the surrounding code. Comments explain *why*, especially where a
decision looks arbitrary but was forced by a measurement — those comments are
load-bearing and several record bugs that took real work to find.
