# SPDX-License-Identifier: AGPL-3.0-or-later
"""Drive skarla with a local model through Ollama.

Same tool registry as the MCP server, different transport: this talks to
http://localhost:11434 so a model running on the user's own machine can
generate and edit video with no API cost and no data leaving the box.

    python3 -m skarla.ollama_agent --model qwen3-coder:30b \\
        "Make a 3 second title card that says LAUNCH, then render it to out/launch.gif"
"""
from __future__ import annotations
import argparse, json, sys, urllib.error, urllib.request

from . import tools as T

HOST = "http://localhost:11434"

SYSTEM = """You generate and edit video, animation and sound by writing Python for the
skarla toolkit, then verifying the result by measurement.

A scene file defines a module-level `scene` and a draw function that is a pure
function of time:

    from skarla import Scene, keys, osc
    scene = Scene(640, 360, fps=24, duration=3.0, bg="#0b0e14", name="demo")

    @scene.draw
    def draw(c, t, f):
        c.gradient("#18243a", "#0a0d14", angle=90)
        c.circle(keys(t, [(0, 80), (1.5, 560)], ease="out_cubic"), 180, 30, fill="#ff6b4a")
        c.text(320, 320, "hello", size=28, anchor="mm")

Canvas methods: clear rect circle ellipse line polygon arc pie ring star ngon
text gradient radial image layer compose blur glow translate push pop.
Timing: keys(t, [(time, value), ...], ease=...), tween, stagger, osc, pingpong.
For 3D use skarla.three (Stage, Camera, Material, Light, uv_sphere, box,
cylinder, torus, terrain, plane) and finish with skarla.post.finish.

Rules of work:
1. write_scene validates immediately -- read what it returns.
2. probe_scene and track_color are nearly free. Use them to check your work.
3. scene_sheet costs a vision call. Use it to judge how something looks, never
   to find out whether it is broken.
4. To match existing footage: ingest_video, scaffold_from_profile, then loop on
   compare_scene and act on its per-metric advice.
5. Finish by calling render_scene, and say where the file is.
"""


def _post(path, payload, timeout=900):
    req = urllib.request.Request(
        HOST + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def available() -> bool:
    try:
        urllib.request.urlopen(HOST + "/api/tags", timeout=3)
        return True
    except Exception:
        return False


def models() -> list[str]:
    try:
        with urllib.request.urlopen(HOST + "/api/tags", timeout=5) as r:
            return [m["name"] for m in json.loads(r.read().decode()).get("models", [])]
    except Exception:
        return []


def run(prompt, model="qwen3-coder:30b", max_steps=14, verbose=True):
    """Run one task to completion, executing tool calls as the model asks for them."""
    if not available():
        raise RuntimeError("Ollama is not reachable at localhost:11434. Start it with "
                           "`ollama serve`.")
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}]
    transcript = []

    for step in range(max_steps):
        resp = _post("/api/chat", {"model": model, "messages": msgs,
                                   "tools": T.openai_schemas(), "stream": False})
        m = resp.get("message", {}) or {}
        msgs.append(m)
        calls = m.get("tool_calls") or []

        if m.get("content") and verbose:
            print(f"\n[{model}] {m['content'].strip()[:700]}")

        if not calls:
            transcript.append({"step": step, "final": m.get("content", "")})
            break

        for tc in calls:
            fn = tc.get("function", {}) or {}
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try: args = json.loads(args)
                except Exception: args = {}
            if verbose:
                print(f"  -> {name}({json.dumps(args)[:150]})")
            content = T.call(name, args)
            # Local models rarely accept images; summarise those instead.
            parts = []
            for c in content:
                if c["type"] == "text":
                    parts.append(c["text"])
                else:
                    parts.append(f"[image returned: {len(c['data'])} base64 bytes of PNG. "
                                 f"You cannot see it; rely on probe_scene and compare_scene.]")
            out = "\n".join(parts)[:6000]
            if verbose:
                print(f"     {out.splitlines()[0][:150] if out.strip() else '(empty)'}")
            transcript.append({"step": step, "tool": name, "args": args, "result": out})
            msgs.append({"role": "tool", "content": out})
    return transcript


def main(argv=None):
    ap = argparse.ArgumentParser(prog="skarla.ollama_agent", description=__doc__)
    ap.add_argument("prompt", nargs="*", help="what to make or change")
    ap.add_argument("--model", default="qwen3-coder:30b")
    ap.add_argument("--steps", type=int, default=14)
    ap.add_argument("--list", action="store_true", help="list local models and exit")
    a = ap.parse_args(argv)
    if a.list or not a.prompt:
        print("ollama reachable:", available())
        for m in models():
            print("  ", m)
        print(f"\n{len(T.REGISTRY)} skarla tools exposed to the model")
        return 0
    run(" ".join(a.prompt), model=a.model, max_steps=a.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
