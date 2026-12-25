# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional H.264 / WebM / ProRes export by piping raw RGB frames into ffmpeg.

This is the one place we hand off to a real codec: entropy-coded, motion-
compensated compression is not something to reimplement, and not where the
authoring leverage lives.
"""
from __future__ import annotations
import shutil, subprocess
import numpy as np

PRESETS = {
    ".mp4":  ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart"],
    ".mov":  ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
    ".webm": ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-pix_fmt", "yuv420p"],
    ".mkv":  ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"],
}


def available() -> bool:
    return shutil.which("ffmpeg") is not None


def version() -> str | None:
    if not available(): return None
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True,
                              timeout=10).stdout.splitlines()[0]
    except Exception:
        return None


def write_video(frames, path, fps=24, audio=None, extra=None, quiet=True):
    """Stream frames to ffmpeg as rawvideo. `audio` is an optional file path."""
    if not available():
        raise RuntimeError(
            "ffmpeg not found. Install it (macOS: `brew install ffmpeg`) or export "
            "to .apng / .gif, which skarla writes itself with no dependencies.")
    frames = iter(frames)
    first = next(frames)
    w, h = first.size
    ext = "." + str(path).rsplit(".", 1)[-1].lower()
    codec = PRESETS.get(ext, PRESETS[".mp4"])

    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-"]
    if audio:
        cmd += ["-i", str(audio), "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += codec + (extra or []) + [str(path)]
    if quiet:
        cmd[1:1] = ["-loglevel", "error"]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL if quiet else None,
                            stderr=subprocess.PIPE)
    n = 0
    try:
        for img in [first, *frames]:
            proc.stdin.write(np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes())
            n += 1
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (exit {rc}):\n{err.strip()}")
    return n
