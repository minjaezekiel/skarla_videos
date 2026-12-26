# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional H.264 / WebM / ProRes export by piping raw RGB frames into ffmpeg.

This is the one place we hand off to a real codec: entropy-coded, motion-
compensated compression is not something to reimplement, and not where the
authoring leverage lives.
"""
from __future__ import annotations
import os, shutil, subprocess
import numpy as np

PRESETS = {
    ".mp4":  ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart"],
    ".mov":  ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"],
    ".webm": ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0", "-pix_fmt", "yuv420p"],
    ".mkv":  ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"],
}


def binary() -> str | None:
    """Where ffmpeg is, or None.

    Three places, in order. `SKARLA_FFMPEG` wins, so a project can pin a
    build without touching the machine. Then `PATH`, the ordinary case.
    Then the `imageio-ffmpeg` wheel, which carries a static binary and is a
    plain `pip install` -- worth trying before telling anyone to install
    software system-wide, because this is the only dependency in the
    toolkit that cannot be done without: H.264 and AAC are the price of a
    file that plays in a browser, and neither is something to reimplement.
    """
    env = os.environ.get("SKARLA_FFMPEG")
    if env and os.path.exists(env):
        return env
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        got = imageio_ffmpeg.get_ffmpeg_exe()
        return got if got and os.path.exists(got) else None
    except Exception:
        return None


def available() -> bool:
    return binary() is not None


def version() -> str | None:
    exe = binary()
    if not exe: return None
    try:
        return subprocess.run([exe, "-version"], capture_output=True, text=True,
                              timeout=10).stdout.splitlines()[0]
    except Exception:
        return None


def write_video(frames, path, fps=24, audio=None, extra=None, quiet=True):
    """Stream frames to ffmpeg as rawvideo. `audio` is an optional file path."""
    exe = binary()
    if not exe:
        raise RuntimeError(
            "ffmpeg not found. Either `pip install imageio-ffmpeg`, which puts a "
            "static build inside the Python environment and needs no system "
            "change, or install it system-wide (macOS: `brew install ffmpeg`), or "
            "set SKARLA_FFMPEG to a binary. Or export to .apng / .gif, which "
            "skarla writes itself with no dependencies at all.")
    frames = iter(frames)
    first = next(frames)
    w, h = first.size
    ext = "." + str(path).rsplit(".", 1)[-1].lower()
    codec = PRESETS.get(ext, PRESETS[".mp4"])

    cmd = [exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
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
