# SPDX-License-Identifier: AGPL-3.0-or-later
from .apng import write_apng, write_png
from .gif import write_gif, lzw_encode
from . import ffmpeg

SELF_WRITTEN = {".apng", ".png", ".gif"}
DELEGATED = {".mp4", ".mov", ".webm", ".mkv"}

__all__ = ["write_apng", "write_png", "write_gif", "lzw_encode", "ffmpeg",
           "SELF_WRITTEN", "DELEGATED"]
