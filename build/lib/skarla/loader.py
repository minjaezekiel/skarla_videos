# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load a Scene out of a .py file, fresh each time (so hot reload works)."""
from __future__ import annotations
import importlib.util, os, sys


def load_scene(path: str, attr: str | None = None):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    name = "skarla_scene_" + os.path.basename(path).replace(".", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    from .anim import Scene
    if attr:
        return getattr(mod, attr)
    if hasattr(mod, "scene") and isinstance(mod.scene, Scene):
        return mod.scene
    for v in vars(mod).values():
        if isinstance(v, Scene):
            return v
    raise AttributeError(f"{path} defines no Scene (expected a module-level `scene`)")
