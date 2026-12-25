# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run every suite and report one number.

The suites are plain scripts on purpose: no framework, no plugins, no
collection magic, and each one is runnable on its own while you work on the
module it covers. What was missing was a single command for CI and for anyone
who just wants to know whether the thing is sound.

Each suite is run in its own interpreter, so one crashing cannot take the rest
down with it, and its "N passed, M failed" tail is parsed back out.

    python3 tests/run_all.py            # everything
    python3 tests/run_all.py rig camera # only suites matching these words
    python3 tests/run_all.py -q         # one line per suite
"""
from __future__ import annotations
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TAIL = re.compile(r"(\d+)\s+passed,\s+(\d+)\s+failed")


def suites(filters):
    names = sorted(f for f in os.listdir(HERE)
                   if f.startswith("test_") and f.endswith(".py"))
    if filters:
        names = [n for n in names if any(f.lower() in n.lower() for f in filters)]
    return names


def run(name, quiet):
    path = os.path.join(HERE, name)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    t0 = time.time()
    p = subprocess.run([sys.executable, path], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    out = p.stdout + p.stderr
    m = None
    for line in reversed(out.splitlines()):
        m = TAIL.search(line)
        if m:
            break
    passed, failed = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    # A suite that dies before printing its tail has not passed, whatever its
    # exit code says; count it as one failure so the total can never flatter.
    crashed = m is None
    if crashed:
        failed = max(failed, 1)
    if not quiet:
        sys.stdout.write(out)
    status = "CRASH" if crashed else ("FAIL" if failed or p.returncode else "ok")
    print(f"  {status:<5} {name:<26} {passed:>4} passed  {failed:>3} failed"
          f"   {time.time() - t0:5.1f}s")
    return passed, failed, (crashed or failed or p.returncode)


def main(argv):
    quiet = "-q" in argv or "--quiet" in argv
    filters = [a for a in argv if not a.startswith("-")]
    names = suites(filters)
    if not names:
        print(f"no suites match {filters}", file=sys.stderr)
        return 2
    print(f"running {len(names)} suite(s) with {sys.executable}\n")
    tp = tf = bad = 0
    t0 = time.time()
    for n in names:
        if not quiet:
            print(f"\n{'=' * 60}\n{n}\n{'=' * 60}")
        p, f, b = run(n, quiet)
        tp += p
        tf += f
        bad += bool(b)
    print(f"\n{'=' * 60}")
    print(f"{tp} passed, {tf} failed across {len(names)} suites "
          f"in {time.time() - t0:.1f}s")
    if bad:
        print(f"{bad} suite(s) did not pass")
    print("=" * 60)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
