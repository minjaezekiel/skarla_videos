# SPDX-License-Identifier: AGPL-3.0-or-later
"""skarla -- write video and animation directly, then look at it.

Author frames as code, verify them with contact sheets and diagnostics, export
to formats this package encodes itself (APNG, GIF) or hands to ffmpeg (MP4...).
"""
from .canvas import Canvas, load_font
from .anim import Scene, keys, tween, lerp, stagger, osc, pingpong, loop
from . import ease, color, codec

__version__ = "0.1.0"
__all__ = ["Canvas", "Scene", "keys", "tween", "lerp", "stagger", "osc",
           "pingpong", "loop", "ease", "color", "codec", "load_font"]
