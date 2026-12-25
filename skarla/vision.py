# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cheap, numeric computer vision over rendered frames.

The expensive way to check an animation is to look at it. The cheap way is to
measure it. These functions answer questions like 'where is the orange ball at
t=1.0?' or 'does the title ever overlap the logo?' as numbers, so an agent can
verify geometry, timing and occlusion without spending a single vision token.
"""
from __future__ import annotations
import numpy as np
from . import color as _c


def _rgb(img) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.int16)


def mask_color(img, target, tol=40) -> np.ndarray:
    """Boolean mask of pixels within `tol` (max channel distance) of a colour."""
    a = _rgb(img)
    t = np.array(_c.parse(target)[:3], dtype=np.int16)
    return np.abs(a - t).max(axis=2) <= tol


def find(img, target, tol=40) -> dict | None:
    """Locate a coloured object. Returns centroid, bbox, area -- or None.

        find(frame, "#ff6b4a")  ->  {"cx": 280.1, "cy": 90.0, "bbox": (...), ...}
    """
    m = mask_color(img, target, tol)
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    h, w = m.shape
    area = int(m.sum())
    return {
        "cx": round(float(xs.mean()), 2), "cy": round(float(ys.mean()), 2),
        "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
        "area": area,
        "coverage": round(area / (w * h), 5),
        "width": int(xs.max() - xs.min() + 1), "height": int(ys.max() - ys.min() + 1),
    }


def track(scene, target, tol=40, samples=None, scale=1.0) -> list[dict]:
    """Follow a coloured object across the scene. One row per sampled frame.

    This is the motion ground truth: positions as numbers. Compare it to the
    motion you intended and you have a pass/fail, not an impression.
    """
    n = scene.frame_count
    idx = list(range(n)) if samples is None else \
        sorted(set(round(i * (n - 1) / max(1, samples - 1)) for i in range(min(samples, n))))
    rows = []
    for i in idx:
        im = scene.render_frame(i, scale=scale)
        r = find(im, target, tol)
        rows.append({"i": i, "t": round(i / scene.fps, 4),
                     **(r if r else {"cx": None, "cy": None, "bbox": None,
                                     "area": 0, "coverage": 0.0,
                                     "width": 0, "height": 0})})
    return rows


def path_summary(rows: list[dict]) -> dict:
    """Reduce a track() to the numbers that tell you if the motion is right."""
    seen = [r for r in rows if r["cx"] is not None]
    if not seen:
        return {"visible_frames": 0, "error": "object never found - wrong colour or tolerance?"}
    xs = [r["cx"] for r in seen]; ys = [r["cy"] for r in seen]
    ts = [r["t"] for r in seen]
    dist = sum(((xs[i] - xs[i - 1]) ** 2 + (ys[i] - ys[i - 1]) ** 2) ** 0.5
               for i in range(1, len(seen)))
    span = (ts[-1] - ts[0]) or 1e-9
    speeds = [(((xs[i] - xs[i - 1]) ** 2 + (ys[i] - ys[i - 1]) ** 2) ** 0.5) /
              ((ts[i] - ts[i - 1]) or 1e-9) for i in range(1, len(seen))]
    return {
        "visible_frames": len(seen), "total_frames": len(rows),
        "first_seen_t": ts[0], "last_seen_t": ts[-1],
        "start": (xs[0], ys[0]), "end": (xs[-1], ys[-1]),
        "x_range": (round(min(xs), 2), round(max(xs), 2)),
        "y_range": (round(min(ys), 2), round(max(ys), 2)),
        "path_length_px": round(dist, 2),
        "mean_speed_px_s": round(dist / span, 2),
        "peak_speed_px_s": round(max(speeds), 2) if speeds else 0.0,
        "area_range": (min(r["area"] for r in seen), max(r["area"] for r in seen)),
    }


def overlap(img, a, b, tol=40) -> dict:
    """Do two coloured things collide in this frame? Numbers, not eyeballs."""
    ma, mb = mask_color(img, a, tol), mask_color(img, b, tol)
    inter = int((ma & mb).sum())
    return {"a_area": int(ma.sum()), "b_area": int(mb.sum()),
            "intersection": inter, "overlapping": inter > 0}


def occupancy(img, grid=(4, 4), bg=None, tol=8) -> list[list[float]]:
    """Fraction of non-background pixels per grid cell -- a coarse layout read.

    Useful for composition checks ('is the subject in the lower third?') that
    would otherwise need a look.
    """
    a = _rgb(img)
    if bg is None:
        corners = np.array([a[0, 0], a[0, -1], a[-1, 0], a[-1, -1]], dtype=np.int16)
        bgv = np.median(corners, axis=0)
    else:
        bgv = np.array(_c.parse(bg)[:3], dtype=np.int16)
    m = np.abs(a - bgv).max(axis=2) > tol
    gh, gw = grid
    h, w = m.shape
    out = []
    for r in range(gh):
        row = []
        for c in range(gw):
            cell = m[r * h // gh:(r + 1) * h // gh, c * w // gw:(c + 1) * w // gw]
            row.append(round(float(cell.mean()), 3))
        out.append(row)
    return out


# ---- assertions -------------------------------------------------------------
class CheckError(AssertionError):
    pass


def expect_at(scene, t, target, cx=None, cy=None, tol_px=12, color_tol=40):
    """Assert a coloured object sits near (cx, cy) at time t. Raises CheckError."""
    im = scene.render_at(t)
    r = find(im, target, color_tol)
    if r is None:
        raise CheckError(f"t={t}: no pixels matching {target} (tol {color_tol})")
    if cx is not None and abs(r["cx"] - cx) > tol_px:
        raise CheckError(f"t={t}: {target} cx={r['cx']}, expected ~{cx} (+/-{tol_px})")
    if cy is not None and abs(r["cy"] - cy) > tol_px:
        raise CheckError(f"t={t}: {target} cy={r['cy']}, expected ~{cy} (+/-{tol_px})")
    return r


def expect_motion(scene, min_delta=0.1, samples=12):
    """Assert the scene actually moves."""
    from .inspect import motion_profile
    prof = motion_profile(scene.render_frame(i) for i in
                          sorted(set(round(i * (scene.frame_count - 1) / max(1, samples - 1))
                                     for i in range(samples))))
    mx = max(prof[1:]) if len(prof) > 1 else 0.0
    if mx < min_delta:
        raise CheckError(f"scene is static: max inter-frame delta {mx:.4f} < {min_delta}")
    return mx


def expect_visible(scene, target, t=None, min_coverage=0.0005, color_tol=40):
    """Assert something is on screen and big enough to see."""
    ts = [t] if t is not None else [0.0, scene.duration / 2, max(0, scene.duration - 1 / scene.fps)]
    for tt in ts:
        r = find(scene.render_at(tt), target, color_tol)
        if r is None or r["coverage"] < min_coverage:
            cov = 0.0 if r is None else r["coverage"]
            raise CheckError(f"t={tt:.3f}: {target} coverage {cov} < {min_coverage}")
    return True
