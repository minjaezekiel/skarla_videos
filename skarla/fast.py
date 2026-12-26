# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional Rust core: the same pictures, sooner.

Frames are pure functions of time, so they parallelise perfectly and the
only thing standing between this toolkit and real-time was the constant
factor on the rasteriser. This module loads a small Rust library that does
the visibility pass -- which triangle is seen at each pixel, and with what
weights -- and nothing else.

**It is optional, and it is not the reference.** `three.py` contains a
complete rasteriser in NumPy; that one defines what a correct frame is, and
this one is tested against it. If the library is missing, mis-built or
simply switched off, every function here reports unavailable and the
renderer takes the Python path. A toolkit whose claim is that you can
install it anywhere with NumPy and Pillow cannot have a mandatory compiler.

    SKARLA_NO_RUST=1     take the Python path even if the library is there
    SKARLA_CORE=/path    load the library from somewhere specific

Shading is deliberately *not* here. Every material is a Python closure, and
a renderer that could only use materials written in Rust would have traded
the thing that makes the library worth using for a constant factor.
"""
from __future__ import annotations

import ctypes
import os
import sys
from ctypes import POINTER, c_float, c_int, c_size_t, c_uint32

import numpy as np

__all__ = ["available", "why", "version", "threads", "raster", "raster_depth",
           "patchmatch", "build", "library_path"]

F32 = POINTER(c_float)
I32 = POINTER(ctypes.c_int32)

_LIB = None
_WHY = "not yet loaded"


def _names() -> tuple:
    if sys.platform == "darwin":
        return ("libskarla_core.dylib",)
    if sys.platform == "win32":
        return ("skarla_core.dll",)
    return ("libskarla_core.so",)


def _candidates() -> list:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    out = []
    env = os.environ.get("SKARLA_CORE")
    if env:
        out.append(env)
    for n in _names():
        # Installed beside the package first, then a local cargo build, so a
        # developer's fresh `cargo build` wins over nothing and an installed
        # wheel never depends on a checkout.
        out.append(os.path.join(here, "_lib", n))
        out.append(os.path.join(root, "rust", "target", "release", n))
    return out


def library_path():
    """Where the core was loaded from, or None."""
    return getattr(_LIB, "_skarla_path", None) if _LIB else None


def _load():
    global _LIB, _WHY
    if _LIB is not None:
        return _LIB
    if os.environ.get("SKARLA_NO_RUST"):
        _WHY = "disabled by SKARLA_NO_RUST"
        return None
    tried = []
    for path in _candidates():
        if not os.path.exists(path):
            tried.append(path)
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.skarla_core_version.restype = c_uint32
            lib.skarla_core_version.argtypes = []
            if lib.skarla_core_version() != 3:
                _WHY = f"{path}: built for a different interface"
                continue
            lib.skarla_raster.restype = None
            lib.skarla_raster.argtypes = [F32, F32, F32, F32, F32, F32,
                                          c_size_t, c_int, c_int, I32, F32,
                                          F32, F32, F32, c_int]
            lib.skarla_raster_depth.restype = None
            lib.skarla_raster_depth.argtypes = [F32, F32, F32, F32, c_size_t,
                                                c_int, F32, c_int]
            lib.skarla_patchmatch.restype = ctypes.c_uint64
            lib.skarla_patchmatch.argtypes = [
                F32, c_size_t, c_int, F32, c_int, c_int, c_int,
                I32, I32, I32, c_int, I32, F32, c_int, c_int,
                ctypes.c_uint64]
            lib._skarla_path = path
            _LIB, _WHY = lib, "loaded"
            return lib
        except OSError as e:
            _WHY = f"{path}: {e}"
    if _WHY == "not yet loaded":
        _WHY = ("no library found; run `skarla core --build` "
                f"(looked in {len(tried)} places)")
    return None


def available() -> bool:
    """True if the Rust core is loaded and usable."""
    return _load() is not None


def why() -> str:
    """Why the core is or is not available, in one line."""
    _load()
    return _WHY


def version():
    """The core's interface version, or None."""
    lib = _load()
    return int(lib.skarla_core_version()) if lib else None


def threads(n=None) -> int:
    """Threads the core will use. 0 means one per CPU. Set with `n`."""
    global _THREADS
    if n is not None:
        _THREADS = max(0, int(n))
    return _THREADS


_THREADS = int(os.environ.get("SKARLA_THREADS", "0") or 0)


def _p(a, dtype=np.float32):
    """A C-contiguous array of the right dtype, and a pointer to it.

    The array is returned alongside the pointer so the caller keeps it
    alive: a pointer into a temporary that NumPy has already freed is the
    one way this interface can go wrong quietly.
    """
    arr = np.ascontiguousarray(a, dtype)
    return arr, arr.ctypes.data_as(POINTER(c_float) if dtype == np.float32
                                   else POINTER(ctypes.c_int32))


def raster(sx, sy, wz, area, width, height, normals=None, positions=None):
    """Visibility with perspective-correct weights.

    Returns `(tri, z, bary, nrm, pos)`: for each of `width * height` pixels,
    the index of the winning triangle or -1, its depth, the three vertex
    weights, and -- when `normals` and `positions` are given -- those
    attributes interpolated and the normal renormalised. `nrm` and `pos` are
    None when the attributes were not supplied.

    Passing the attributes is much faster than interpolating them after the
    fact: doing it in NumPy means gathering two `(pixels, 3, 3)` arrays,
    which on a 720p frame is sixty megabytes of traffic to recompute what
    the rasteriser already had in registers.

    Raises if the core is unavailable -- callers check `available()` first.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the Rust core is not available: {why()}")
    n = len(area)
    w, h = int(width), int(height)
    hold = []
    def ptr(a):
        arr, p = _p(a)
        hold.append(arr)
        return p
    p_sx, p_sy, p_wz, p_ar = ptr(sx), ptr(sy), ptr(wz), ptr(area)
    want = normals is not None and positions is not None
    p_tn = ptr(normals) if want else ctypes.cast(None, F32)
    p_tv = ptr(positions) if want else ctypes.cast(None, F32)
    tri = np.full(h * w, -1, np.int32)
    z = np.full(h * w, np.inf, np.float32)
    bary = np.zeros(h * w * 3, np.float32)
    nrm = np.zeros(h * w * 3, np.float32) if want else None
    pos = np.zeros(h * w * 3, np.float32) if want else None
    lib.skarla_raster(
        p_sx, p_sy, p_wz, p_ar, p_tn, p_tv, c_size_t(n), c_int(w), c_int(h),
        tri.ctypes.data_as(I32), z.ctypes.data_as(F32),
        bary.ctypes.data_as(F32),
        nrm.ctypes.data_as(F32) if want else ctypes.cast(None, F32),
        pos.ctypes.data_as(F32) if want else ctypes.cast(None, F32),
        c_int(_THREADS))
    del hold
    return (tri, z, bary.reshape(h * w, 3),
            nrm.reshape(h * w, 3) if want else None,
            pos.reshape(h * w, 3) if want else None)


def raster_depth(sx, sy, wz, area, size):
    """Linearly interpolated depth only: the orthographic shadow pass."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the Rust core is not available: {why()}")
    n = len(area)
    s = int(size)
    a_sx, p_sx = _p(sx)
    a_sy, p_sy = _p(sy)
    a_wz, p_wz = _p(wz)
    a_ar, p_ar = _p(area)
    depth = np.full(s * s, np.inf, np.float32)
    lib.skarla_raster_depth(p_sx, p_sy, p_wz, p_ar, c_size_t(n), c_int(s),
                            depth.ctypes.data_as(F32), c_int(_THREADS))
    del a_sx, a_sy, a_wz, a_ar
    return depth


def patchmatch(Z, Q, rows, d2, offs, hp, wp, stride, iters=2, seed=0):
    """Sequential PatchMatch, improving a seeded field in place.

    The Python path in `nnf.search` is the reference and this is checked
    against it. What this has that NumPy cannot is the *scan*: Barnes et
    al.'s algorithm propagates a good match to its neighbour within the
    same pass, and a vectorised shift necessarily reads the state from
    before the pass started. Python substitutes jump flooding, which
    needs a hop ladder and several passes to cover the same ground.

    `rows` and `d2` arrive seeded -- randomly, or carried from the last
    frame along the flow -- and are rewritten. Returns the number of
    distance evaluations, which is what `nnf` reports as `checks`.

    Raises if the core is unavailable; callers check `available()` first.
    """
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the Rust core is not available: {why()}")
    gy, gx, k = rows.shape
    n_rows, dim = Z.shape
    hold = []
    def ptr(a, dt=np.float32):
        arr, p = _p(a, dt)
        hold.append(arr)
        return p
    pz, pq = ptr(Z), ptr(Q)
    po, ph, pw = (ptr(offs, np.int32), ptr(hp, np.int32), ptr(wp, np.int32))
    if not (rows.flags.c_contiguous and rows.dtype == np.int32):
        raise ValueError("rows must be a C-contiguous int32 array, written in place")
    if not (d2.flags.c_contiguous and d2.dtype == np.float32):
        raise ValueError("d2 must be a C-contiguous float32 array, written in place")
    n = lib.skarla_patchmatch(
        pz, c_size_t(int(n_rows)), c_int(int(dim)), pq,
        c_int(int(gy)), c_int(int(gx)), c_int(int(stride)),
        po, ph, pw, c_int(len(offs)),
        rows.ctypes.data_as(I32), d2.ctypes.data_as(F32),
        c_int(int(k)), c_int(int(iters)), ctypes.c_uint64(int(seed)))
    del hold
    return int(n)


def build(release=True, quiet=False) -> dict:
    """Compile the core with cargo, if there is a toolchain and a crate."""
    import shutil
    import subprocess
    global _LIB, _WHY
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    crate = os.path.join(root, "rust")
    if not os.path.isdir(crate):
        return {"built": False, "error": f"no crate at {crate}"}
    if shutil.which("cargo") is None:
        return {"built": False,
                "error": "cargo is not on PATH; install Rust from rustup.rs"}
    cmd = ["cargo", "build"] + (["--release"] if release else [])
    r = subprocess.run(cmd, cwd=crate, capture_output=True, text=True)
    if r.returncode != 0:
        return {"built": False, "error": (r.stderr or r.stdout)[-2000:]}
    _LIB, _WHY = None, "not yet loaded"
    ok = available()
    if not quiet:
        print(f"built: {library_path() or why()}")
    return {"built": ok, "path": library_path(), "why": why()}
