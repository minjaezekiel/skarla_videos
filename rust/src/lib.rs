// SPDX-License-Identifier: AGPL-3.0-or-later
//! Rasterisation kernels for skarla.
//!
//! This crate does one job: decide which triangle is visible at each pixel,
//! and with what weights. It does not shade. Shading stays in Python because
//! every material is a Python closure, and a renderer that could only use
//! materials written in Rust would have traded the thing that makes the
//! library worth using for a constant factor.
//!
//! The Python implementation in `three.py` is the reference. These kernels
//! are checked against it, not the other way round, and the library is
//! optional: if it is missing, nothing changes except the clock.
//!
//! Why this beats the vectorised NumPy path, which is already careful: that
//! path has to *materialise* every candidate pixel in every triangle's
//! bounding box as an element of a flat array, test them all, and throw most
//! away -- a triangle covers at best half its box, and far less when it is
//! thin or diagonal. Here the candidates never exist. Each thread owns a
//! band of scanlines and walks only the triangles that touch it.

use std::ffi::c_int;

/// A raw pointer that may cross a thread boundary.
///
/// Sound here because the bands partition the rows: two threads never hold
/// the same pixel, and each pixel is written by exactly one of them. That is
/// also why the output does not depend on how many threads ran.
#[derive(Clone, Copy)]
struct Shared<T>(*mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

/// Per-triangle setup, hoisted out of the pixel loop.
struct Tri {
    idx: i32,
    x: [f32; 3],
    y: [f32; 3],
    wz: [f32; 3],
    inv_a: f32,
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
}

/// Project, cull and bound every triangle once.
///
/// Triangles that are degenerate or wholly offscreen are dropped here so the
/// inner loop never sees them. `idx` carries the caller's original index,
/// which is how Python maps a pixel back to its own arrays after the cull.
fn prepare(sx: &[f32], sy: &[f32], wz: &[f32], area: &[f32], n: usize, w: i32, h: i32) -> Vec<Tri> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = area[i];
        if !(a.abs() > 1e-9) || !a.is_finite() {
            continue;
        }
        let x = [sx[i * 3], sx[i * 3 + 1], sx[i * 3 + 2]];
        let y = [sy[i * 3], sy[i * 3 + 1], sy[i * 3 + 2]];
        let z = [wz[i * 3], wz[i * 3 + 1], wz[i * 3 + 2]];
        // NaN has to be rejected explicitly. `f32::min` returns the
        // non-NaN operand, so a NaN vertex vanishes from the bounding box
        // and the triangle looks ordinary -- then its edge functions are
        // NaN, every `< 0.0` test against NaN is false, and the pixel is
        // accepted. The NumPy path culls these pixels, so this one must.
        if x.iter().chain(&y).chain(&z).any(|v| !v.is_finite()) {
            continue;
        }
        let (xmin, xmax) = (x[0].min(x[1]).min(x[2]), x[0].max(x[1]).max(x[2]));
        let (ymin, ymax) = (y[0].min(y[1]).min(y[2]), y[0].max(y[1]).max(y[2]));
        if !(xmax >= 0.0) || !(xmin < w as f32) || !(ymax >= 0.0) || !(ymin < h as f32) {
            continue;
        }
        out.push(Tri {
            idx: i as i32,
            x,
            y,
            wz: z,
            inv_a: 1.0 / a,
            x0: (xmin.floor() as i32).clamp(0, w - 1),
            x1: (xmax.ceil() as i32).clamp(0, w - 1),
            y0: (ymin.floor() as i32).clamp(0, h - 1),
            y1: (ymax.ceil() as i32).clamp(0, h - 1),
        });
    }
    out
}

/// How many threads to use, and the row bands they own.
fn bands(h: i32, threads: i32) -> Vec<(i32, i32)> {
    let t = if threads > 0 {
        threads as usize
    } else {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    };
    // One band per thread is wrong when the geometry sits in a few rows, but
    // several bands per thread would need a work queue and a queue would
    // make the result depend on scheduling. Determinism wins here: a frame
    // has to be reproducible for the solver to search it.
    let t = t.clamp(1, h.max(1) as usize);
    let rows = (h as usize).div_ceil(t);
    (0..t)
        .map(|i| ((i * rows) as i32, (((i + 1) * rows) as i32).min(h)))
        .filter(|(a, b)| a < b)
        .collect()
}

/// The barycentric pair, in exactly the order `three.py` computes them.
#[inline(always)]
fn bary(t: &Tri, fx: f32, fy: f32) -> (f32, f32, f32) {
    let l0 = ((t.x[1] - t.x[0]) * (fy - t.y[0]) - (fx - t.x[0]) * (t.y[1] - t.y[0])) * t.inv_a;
    let l1 = ((t.x[2] - t.x[1]) * (fy - t.y[1]) - (fx - t.x[1]) * (t.y[2] - t.y[1])) * t.inv_a;
    (l0, l1, 1.0 - l0 - l1)
}

/// Visibility with perspective-correct weights: the colour pass.
///
/// Writes, for every covered pixel, the winning triangle's index, its depth,
/// and the three perspective-correct vertex weights. Buffers must already
/// hold -1, +inf and anything respectively; this only ever lowers a depth.
///
/// `tn` and `tv` are optional per-vertex attributes -- world normals and
/// view-space positions, `9 * n_tris` floats each. When given, they are
/// interpolated with the same weights and written to `nrm_out` and
/// `pos_out`, and the normal is returned unit length. This is not a
/// convenience: doing it in Python means gathering two `(pixels, 3, 3)`
/// arrays, which on a 720p frame is sixty megabytes of traffic to compute
/// something the rasteriser already had in registers. Pass null to skip.
///
/// # Safety
/// Every pointer must be valid for the length implied by `n_tris`, `w` and
/// `h`: `sx`, `sy`, `wz` for `3 * n_tris` floats, `area` for `n_tris`,
/// `tn` and `tv` for `9 * n_tris` or null, `tri_out` and `z_out` for
/// `w * h`, and `bary_out`, `nrm_out`, `pos_out` for `3 * w * h` or null.
#[no_mangle]
pub unsafe extern "C" fn skarla_raster(
    sx: *const f32,
    sy: *const f32,
    wz: *const f32,
    area: *const f32,
    tn: *const f32,
    tv: *const f32,
    n_tris: usize,
    w: c_int,
    h: c_int,
    tri_out: *mut i32,
    z_out: *mut f32,
    bary_out: *mut f32,
    nrm_out: *mut f32,
    pos_out: *mut f32,
    threads: c_int,
) {
    if n_tris == 0 || w <= 0 || h <= 0 {
        return;
    }
    let n = n_tris;
    let (sx, sy) = (
        std::slice::from_raw_parts(sx, n * 3),
        std::slice::from_raw_parts(sy, n * 3),
    );
    let wz = std::slice::from_raw_parts(wz, n * 3);
    let area = std::slice::from_raw_parts(area, n);
    let tris = prepare(sx, sy, wz, area, n, w, h);
    if tris.is_empty() {
        return;
    }
    let attrs = !tn.is_null() && !tv.is_null() && !nrm_out.is_null() && !pos_out.is_null();
    let a_tn = if attrs { std::slice::from_raw_parts(tn, n * 9) } else { &[] };
    let a_tv = if attrs { std::slice::from_raw_parts(tv, n * 9) } else { &[] };
    let (tp, zp, bp) = (Shared(tri_out), Shared(z_out), Shared(bary_out));
    let (np_, pp) = (Shared(nrm_out), Shared(pos_out));
    let tris = &tris;

    std::thread::scope(|scope| {
        for (lo, hi) in bands(h, threads) {
            scope.spawn(move || {
                let (tp, zp, bp, np_, pp) = (tp, zp, bp, np_, pp);
                for t in tris.iter() {
                    let ylo = t.y0.max(lo);
                    let yhi = t.y1.min(hi - 1);
                    if ylo > yhi {
                        continue;
                    }
                    for py in ylo..=yhi {
                        let fy = py as f32 + 0.5;
                        let row = (py as isize) * (w as isize);
                        for px in t.x0..=t.x1 {
                            let (l0, l1, l2) = bary(t, px as f32 + 0.5, fy);
                            if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                                continue;
                            }
                            // Perspective correction: interpolate 1/w
                            // linearly in screen space, then invert. The
                            // vertex order here is the one three.py uses --
                            // weight l1 belongs to vertex 0.
                            let i0 = l1 / t.wz[0];
                            let i1 = l2 / t.wz[1];
                            let i2 = l0 / t.wz[2];
                            let s = i0 + i1 + i2;
                            // `s > 1e-12` is false for NaN, so clamping
                            // here would turn a NaN into a finite 1e12 and
                            // write it as a perfectly plausible depth.
                            if !(s > 1e-12) {
                                continue;
                            }
                            let z = 1.0 / s;
                            let o = row + px as isize;
                            let zslot = zp.0.offset(o);
                            // Strictly less, so the first triangle to reach
                            // a tie keeps it. Triangles are visited in the
                            // caller's order, so the winner is the lowest
                            // index -- which is what the NumPy path's
                            // stable sort settles on too.
                            if z < *zslot {
                                *zslot = z;
                                *tp.0.offset(o) = t.idx;
                                let (b0, b1, b2) = (i0 * z, i1 * z, i2 * z);
                                let b = bp.0.offset(o * 3);
                                *b = b0;
                                *b.offset(1) = b1;
                                *b.offset(2) = b2;
                                if attrs {
                                    let k = t.idx as usize * 9;
                                    let nd = np_.0.offset(o * 3);
                                    let pd = pp.0.offset(o * 3);
                                    let mut nn = [0.0f32; 3];
                                    for c in 0..3 {
                                        nn[c] = b0 * a_tn[k + c]
                                            + b1 * a_tn[k + 3 + c]
                                            + b2 * a_tn[k + 6 + c];
                                        *pd.add(c) = b0 * a_tv[k + c]
                                            + b1 * a_tv[k + 3 + c]
                                            + b2 * a_tv[k + 6 + c];
                                    }
                                    // Interpolating unit normals does not
                                    // give a unit normal; the shader needs
                                    // one, so it is renormalised here where
                                    // the values are already in registers.
                                    let m = (nn[0] * nn[0] + nn[1] * nn[1]
                                        + nn[2] * nn[2])
                                        .sqrt()
                                        .max(1e-12);
                                    for c in 0..3 {
                                        *nd.add(c) = nn[c] / m;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Depth only, interpolated linearly: the shadow pass.
///
/// A shadow map is rendered orthographically, so there is no perspective to
/// correct and depth is linear in screen space. Separate from the colour
/// kernel because conflating the two would make one of them wrong.
///
/// # Safety
/// As `skarla_raster`, with `depth_out` valid for `size * size` floats.
#[no_mangle]
pub unsafe extern "C" fn skarla_raster_depth(
    sx: *const f32,
    sy: *const f32,
    wz: *const f32,
    area: *const f32,
    n_tris: usize,
    size: c_int,
    depth_out: *mut f32,
    threads: c_int,
) {
    if n_tris == 0 || size <= 0 {
        return;
    }
    let n = n_tris;
    let (sx, sy) = (
        std::slice::from_raw_parts(sx, n * 3),
        std::slice::from_raw_parts(sy, n * 3),
    );
    let wz = std::slice::from_raw_parts(wz, n * 3);
    let area = std::slice::from_raw_parts(area, n);
    let tris = prepare(sx, sy, wz, area, n, size, size);
    if tris.is_empty() {
        return;
    }
    let dp = Shared(depth_out);
    let tris = &tris;

    std::thread::scope(|scope| {
        for (lo, hi) in bands(size, threads) {
            scope.spawn(move || {
                let dp = dp;
                for t in tris.iter() {
                    let ylo = t.y0.max(lo);
                    let yhi = t.y1.min(hi - 1);
                    if ylo > yhi {
                        continue;
                    }
                    for py in ylo..=yhi {
                        let fy = py as f32 + 0.5;
                        let row = (py as isize) * (size as isize);
                        for px in t.x0..=t.x1 {
                            let (l0, l1, l2) = bary(t, px as f32 + 0.5, fy);
                            if l0 < 0.0 || l1 < 0.0 || l2 < 0.0 {
                                continue;
                            }
                            let z = l1 * t.wz[0] + l2 * t.wz[1] + l0 * t.wz[2];
                            let slot = dp.0.offset(row + px as isize);
                            if z < *slot {
                                *slot = z;
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Build stamp, so Python can report which core it loaded.
#[no_mangle]
pub extern "C" fn skarla_core_version() -> u32 {
    2
}
