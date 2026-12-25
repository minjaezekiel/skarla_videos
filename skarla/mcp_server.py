# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP server: exposes skarla's tools to any MCP client over stdio.

Pure stdlib JSON-RPC 2.0 -- no SDK dependency, so the install stays pillow+numpy.
Register it with a client (Claude Desktop, Claude Code, any MCP host) as:

    {"command": "python3", "args": ["-m", "skarla.mcp_server"],
     "cwd": "/path/to/skarla_videos"}

Text tools return measurements; image tools return base64 PNGs, which a vision
model reads directly.
"""
from __future__ import annotations
import json, sys

from . import tools as T

PROTOCOL = "2024-11-05"


def _send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _result(rid, result):
    _send({"jsonrpc": "2.0", "id": rid, "result": result})


def _error(rid, code, message):
    _send({"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}})


def handle(msg: dict):
    method, rid = msg.get("method"), msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return _result(rid, {
            "protocolVersion": PROTOCOL,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "skarla", "version": "0.1.0"},
            "instructions": (
                "skarla generates and edits video, animation and sound as code. "
                "Measure before you look: probe_scene and track_color are near-free "
                "and catch most mistakes; scene_sheet costs a vision call, so use it "
                "to judge craft, not to find bugs. To work from existing footage, run "
                "ingest_video, then scaffold_from_profile, then iterate with "
                "compare_scene until the score is high."),
        })

    if method in ("notifications/initialized", "initialized", "notifications/cancelled"):
        return
    if method == "ping":
        return _result(rid, {})

    if method == "tools/list":
        return _result(rid, {"tools": T.schemas()})

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        content = T.call(name, args)
        is_err = any(c.get("type") == "text" and str(c.get("text", "")).startswith("ERROR")
                     for c in content)
        return _result(rid, {"content": content, "isError": is_err})

    if method in ("resources/list", "prompts/list"):
        key = "resources" if method.startswith("resources") else "prompts"
        return _result(rid, {key: []})

    if rid is not None:
        _error(rid, -32601, f"method not found: {method}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            handle(msg)
        except Exception as e:
            if msg.get("id") is not None:
                _error(msg["id"], -32603, f"{type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
