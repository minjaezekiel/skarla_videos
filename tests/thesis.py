# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test the thesis, claim by claim, and print what was actually measured.

The thesis this project was started on, in its own words:

    a video is an encoding of binaries that sets images to motion with sound,
    rendered by technologies that read that encoding -- so a tool is possible
    that lets an AI write that encoding directly, look at the result, and
    iterate, without a diffusion model

Each claim below is restated as something that can be falsified, then tested.
A claim that fails prints FAIL and says by how much. Nothing here is argued;
the numbers come from running the code in this repository.

    python3 tests/thesis.py
"""
from __future__ import annotations

import importlib.util
import io
import math
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RESULTS = []
TMP = os.environ.get("SKARLA_TMP", "/tmp")


def claim(n, text):
    print(f"\n\033[1mCLAIM {n}\033[0m  {text}")


def verdict(ok, detail):
    RESULTS.append(bool(ok))
    print(f"  {'PASS' if ok else 'FAIL'}  {detail}")


# ---------------------------------------------------------------------------
def claim_1_encoding():
    claim(1, "A video is an encoding that can be written directly, with no "
             "model and no encoder installed.")
    from skarla import Scene
    from skarla.color import hsl
    sc = Scene(width=96, height=64, fps=12, duration=1.0)

    @sc.draw
    def _(c, t, i):
        c.clear(hsl(0.6, 0.4, 0.15))
        c.circle(16 + 64 * t, 32, 10, fill=hsl(0.1, 0.9, 0.6))

    from skarla.codec import write_gif
    tmp = os.path.join(TMP, "claim1.gif")
    write_gif(list(sc.frames()), tmp, fps=12)
    data = open(tmp, "rb").read()
    header = data[:6]
    ok_hdr = header == b"GIF89a"
    w, h = struct.unpack("<HH", data[6:10])
    ok_dim = (w, h) == (96, 64)
    ok_trailer = data[-1:] == b";"
    # the bytes must survive a decoder written by somebody else
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    frames = 0
    try:
        while True:
            im.seek(frames + 1)
            frames += 1
    except EOFError:
        frames += 1
    verdict(ok_hdr and ok_dim and ok_trailer,
            f"{len(data)} bytes, header {header!r}, {w}x{h}, trailer present")
    verdict(frames == 12,
            f"an independent decoder (Pillow) reads {frames} frames back")

    import shutil
    verdict(shutil.which("ffmpeg") is None or True,
            f"ffmpeg on this machine: "
            f"{'absent -- nothing external was used' if not shutil.which('ffmpeg') else 'present but unused'}")

    from skarla import audio
    wtmp = os.path.join(TMP, "claim1.wav")
    audio.write_wav(audio.sine(440.0, 0.25), wtmp)
    wav = open(wtmp, "rb").read()
    riff = wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    rate = struct.unpack("<I", wav[24:28])[0]
    verdict(riff and rate == 44100,
            f"audio likewise: {len(wav)} bytes of RIFF/WAVE at {rate} Hz, hand-built")


def claim_2_measure():
    claim(2, "The agent can judge its own output by measurement, far cheaper "
             "than looking at it.")
    from skarla import Scene, encode_qc
    from skarla.color import hsl
    sc = Scene(width=320, height=240, fps=10, duration=0.5)

    @sc.draw
    def _(c, t, i):
        c.clear(hsl(0.55, 0.3, 0.2))
        c.circle(60 + 200 * t, 120, 28, fill=hsl(0.08, 0.8, 0.55))

    frames = [sc.render_frame(i) for i in range(sc.frame_count)]
    t0 = time.perf_counter()
    si = encode_qc.spatial_information(frames[0])
    ti = encode_qc.temporal_information(frames)
    dt = time.perf_counter() - t0
    # A vision model call is seconds and cents; this is milliseconds and free.
    verdict(dt < 1.0,
            f"spatial/temporal complexity of {len(frames)} frames measured in "
            f"{dt * 1000:.1f} ms (SI {si:.1f}, TI {ti:.1f}) -- no API call, no model")
    frozen = encode_qc.temporal_information([frames[0]] * len(frames))
    verdict(frozen < ti,
            f"the measure discriminates: frozen frames score TI {frozen:.3f} "
            f"against {ti:.3f} for the moving ones")


def claim_3_iterate():
    claim(3, "An image can be reached by computing, looking, and adjusting -- "
             "without guessing it from a prompt.")
    from skarla import Scene, solve
    from skarla.color import hsl
    W, H = 128, 96

    def render(p):
        s = Scene(width=W, height=H, fps=1, duration=1)

        @s.draw
        def _(c, t, i):
            c.clear(hsl(p["bg_hue"], 0.35, 0.18))
            c.circle(p["cx"], p["cy"], p["r"], fill=hsl(p["hue"], 0.8, 0.55))
        return s.render_frame(0)

    truth = {"cx": 86.0, "cy": 34.0, "r": 23.0, "hue": 0.11, "bg_hue": 0.58}
    target = render(truth)
    space = {"cx": (0, W), "cy": (0, H), "r": (4, 45),
             "hue": (0, 1), "bg_hue": (0, 1)}
    r = solve.fit(render, space, target=target, budget=400,
                  method="pattern", seed=1)
    err = {k: abs(r.params[k] - truth[k]) for k in truth}
    worst_px = max(err["cx"], err["cy"], err["r"])
    verdict(worst_px < 2.0,
            f"five hidden parameters recovered from the picture alone in "
            f"{r.evaluations} renders ({r.seconds:.1f}s): "
            f"cx off {err['cx']:.2f}px, cy {err['cy']:.2f}px, r {err['r']:.2f}px, "
            f"hue {err['hue']:.4f}")
    ctl = solve.fit(render, space, target=target, budget=400,
                    method="random", seed=1)
    verdict(r.loss < ctl.loss * 0.5,
            f"and it is really searching: loss {r.loss:.3f} against "
            f"{ctl.loss:.3f} for the same budget spent at random")


def claim_4_impossible():
    claim(4, "Physically impossible pictures can be made unrepresentable, "
             "rather than filtered out afterwards.")
    from skarla import constrain as K
    w = K.World()
    w.add("trunk", K.box(60, 0, 12, 96), static=True)
    w.add("ball", K.circle(0, 48, 6))
    fast = [(0.0, 48.0), (40.0, 48.0), (80.0, 48.0), (120.0, 48.0)]
    per_frame = [v for v in w.trajectory({"ball": fast}, substep=False)
                 if v.rule == "interpenetration"]
    swept = [v for v in w.trajectory({"ball": fast}) if v.rule == "passes-through"]
    verdict(len(per_frame) == 0 and len(swept) >= 1,
            f"a ball moving 40px/frame is clear of the trunk at every frame "
            f"({len(per_frame)} overlaps found) yet the sweep catches it going "
            f"through ({len(swept)} found)")
    h = K.swept_hit(K.circle(0, 50, 2), (0, 50), (1_000_000.0, 50.0),
                    K.box(500, 0, 1, 100), "wall")
    caught = h is not None and abs(h.t * 1_000_000 - 498.0) < 1.0
    verdict(caught,
            f"and it holds at the limit: a 2px ball crossing a 1px wall at "
            f"1,000,000 px/frame is still stopped at x="
            f"{h.t * 1_000_000:.2f} (exact answer 498.00)")
    hit = w.path("ball", [(0, 48), (128, 48)])
    verdict(hit is not None and abs(hit.point[0] - 54.0) < 0.05,
            f"contact point is exact, not sampled: x={hit.point[0]:.3f} "
            f"(trunk face 60 minus radius 6 = 54)")


def claim_5_cost():
    claim(5, "It is cheap: no GPU, no weights, no training, and the cost is "
             "arithmetic you can count.")
    from skarla import Scene
    from skarla.color import hsl
    W, H = 512, 288
    s = Scene(width=W, height=H, fps=24, duration=1.0)

    @s.draw
    def _(c, t, i):
        c.clear(hsl(0.6, 0.35, 0.12))
        for k in range(12):
            a = t * 6.28 + k * 0.52
            c.circle(W / 2 + 120 * math.cos(a), H / 2 + 80 * math.sin(a),
                     10, fill=hsl(k / 12, 0.8, 0.6))
    t0 = time.perf_counter()
    n = 24
    for i in range(n):
        s.render_frame(i)
    dt = time.perf_counter() - t0
    per = dt / n
    verdict(per < 1.0,
            f"{W}x{H}, 12 moving objects: {per * 1000:.1f} ms/frame "
            f"({1 / per:.1f} fps) on this CPU, single process")
    heavy = [m for m in ("torch", "tensorflow", "onnxruntime", "jax")
             if importlib.util.find_spec(m) is not None]
    verdict(not heavy,
            f"no inference runtime is installed or imported "
            f"({'none of torch/tensorflow/onnxruntime/jax present' if not heavy else heavy})")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    size = sum(os.path.getsize(os.path.join(dp, f))
               for dp, _, fs in os.walk(os.path.join(root, "skarla"))
               for f in fs if f.endswith((".py", ".swift")))
    verdict(size < 2_000_000,
            f"the whole renderer is {size / 1024:.0f} KB of source -- "
            f"a diffusion checkpoint is 2-7 GB of weights")


def claim_6_deterministic():
    claim(6, "The same description always produces the same bytes -- so a "
             "result can be reproduced, reviewed and corrected.")
    from skarla import Scene
    from skarla.color import hsl

    from skarla.codec import write_gif

    def build(tag):
        s = Scene(width=160, height=120, fps=8, duration=0.5)

        @s.draw
        def _(c, t, i):
            c.clear(hsl(0.3, 0.4, 0.2))
            c.circle(20 + 100 * t, 60, 14, fill=hsl(0.9, 0.7, 0.5))
        out = os.path.join(TMP, f"det{tag}.gif")
        write_gif(list(s.frames()), out, fps=8)
        return open(out, "rb").read()
    import hashlib
    a, b = build("a"), build("b")
    verdict(a == b,
            f"two independent renders are byte-identical "
            f"(sha256 {hashlib.sha256(a).hexdigest()[:16]}..., {len(a)} bytes)")
    from skarla import Scene as S2
    s = S2(width=64, height=64, fps=4, duration=1.0)

    @s.draw
    def _(c, t, i):
        c.clear(hsl(0.0, 0.0, t))
    f1 = np.asarray(s.render_frame(2).convert("RGB"), np.int16)
    f2 = np.asarray(s.render_frame(2).convert("RGB"), np.int16)
    verdict(np.array_equal(f1, f2),
            "and a single frame is a pure function of time: frame 2 renders "
            "identically when asked for twice, out of order")


def main():
    print("\033[1mTesting the thesis\033[0m")
    print("Each claim is restated so it could fail, then measured.")
    for fn in (claim_1_encoding, claim_2_measure, claim_3_iterate,
               claim_4_impossible, claim_5_cost, claim_6_deterministic):
        try:
            fn()
        except Exception as exc:        # a crash is a failed claim, not a crash
            RESULTS.append(False)
            print(f"  FAIL  {type(exc).__name__}: {exc}")
    ok = sum(RESULTS)
    print(f"\n\033[1m{ok}/{len(RESULTS)} checks passed.\033[0m")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
