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
///
/// 3 added `skarla_patchmatch`. A mismatch is not an error: Python drops
/// to its own path and says so.
#[no_mangle]
pub extern "C" fn skarla_core_version() -> u32 {
    3
}

// ---------------------------------------------------------------- patchmatch
//
// The second kernel, and it is here for a different reason than the first.
// The rasteriser was slow in Python because NumPy had to materialise every
// candidate pixel. PatchMatch is slow in Python because its actual
// algorithm is *sequential*: Barnes et al. scan the grid in raster order so
// that a good match found at one position is available to its neighbour
// immediately, within the same pass. NumPy cannot express that -- a
// vectorised shift reads the state from before the pass began -- so the
// Python path substitutes jump flooding, which propagates in log steps and
// needs several passes to cover the distance one scan covers.
//
// Here the scan is just a loop, and the propagation is free.
//
// Two things make it fast beyond that. The distance is abandoned the moment
// it exceeds the worst candidate already held, which on a converged field
// is after a handful of the 32 dimensions. And the index is a flat slice of
// f32 in PCA space, so a candidate's descriptor is one contiguous read.
//
// As with the rasteriser: `nnf.py` is the reference, this is checked
// against it, and if the library is absent nothing changes but the clock.

/// Where a row of the index sits: which image, and where in it.
struct Layout<'a> {
    offs: &'a [i32],
    hp: &'a [i32],
    wp: &'a [i32],
}

impl<'a> Layout<'a> {
    /// Row index to (image, patch row, patch column).
    fn decode(&self, row: i32) -> (usize, i32, i32) {
        let mut lo = 0usize;
        let mut hi = self.offs.len() - 1;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if self.offs[mid] <= row { lo = mid } else { hi = mid - 1 }
        }
        let r = row - self.offs[lo];
        (lo, r / self.wp[lo], r % self.wp[lo])
    }

    /// And back, or -1 if that position is off the edge of that image.
    fn encode(&self, j: usize, sy: i32, sx: i32) -> i32 {
        if sy < 0 || sx < 0 || sy >= self.hp[j] || sx >= self.wp[j] {
            return -1;
        }
        self.offs[j] + sy * self.wp[j] + sx
    }
}

/// Squared distance, abandoned as soon as it cannot win.
///
/// The bound check costs a branch every four dimensions and saves the
/// other twenty-eight on a candidate that was never going to be kept,
/// which on a converged field is almost all of them.
#[inline]
fn d2_bounded(a: &[f32], b: &[f32], bound: f32) -> f32 {
    let mut s = 0.0f32;
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        if s >= bound {
            return s;
        }
        i += 4;
    }
    while i < n {
        let d = a[i] - b[i];
        s += d * d;
        i += 1;
    }
    s
}

/// Offer a candidate to a query's k-best list, which is kept sorted.
///
/// Duplicates are refused rather than demoted: unlike the Python path,
/// which has to keep a fixed-width array full, here a row that is already
/// held simply is not a new candidate.
#[inline]
fn offer(rows: &mut [i32], d2s: &mut [f32], k: usize, row: i32, d: f32) {
    if d >= d2s[k - 1] {
        return;
    }
    for i in 0..k {
        if rows[i] == row {
            return;
        }
    }
    let mut i = k - 1;
    while i > 0 && d2s[i - 1] > d {
        rows[i] = rows[i - 1];
        d2s[i] = d2s[i - 1];
        i -= 1;
    }
    rows[i] = row;
    d2s[i] = d;
}

/// xorshift64*, so the random search is reproducible without a dependency.
#[inline]
fn next_rand(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Sequential PatchMatch over a flat, PCA-projected index.
///
/// `rows_io` and `d2_io` arrive seeded -- from a random draw, or from the
/// previous frame's field carried along the flow -- and are improved in
/// place; they are sorted on entry, so a caller need not. Each pass
/// alternates direction, so information travels down-right on even passes
/// and up-left on odd ones.
///
/// A pass here is a much smaller unit of work than a pass of the Python
/// path, which bundles a whole log2(width) hop ladder: measured at 44
/// distance evaluations per query against 405. Per *evaluation* the two
/// sit on the same quality curve, with this marginally ahead -- 1.474 at
/// 521 checks against 1.507 at 509. So callers should scale the pass
/// count by log2(width), which `nnf.search` does for them.
///
/// Returns the number of distance evaluations, which is the honest measure
/// of what the search cost and is what the Python path reports as `checks`.
///
/// # Safety
/// `z` must be valid for `n_rows * dim` floats and `q` for `gy * gx * dim`;
/// `offs`, `hp` and `wp` for `n_imgs` each; `rows_io` and `d2_io` for
/// `gy * gx * k`. Every value in `rows_io` must be a valid row index.
#[no_mangle]
pub unsafe extern "C" fn skarla_patchmatch(
    z: *const f32,
    n_rows: usize,
    dim: c_int,
    q: *const f32,
    gy: c_int,
    gx: c_int,
    stride: c_int,
    offs: *const i32,
    hp: *const i32,
    wp: *const i32,
    n_imgs: c_int,
    rows_io: *mut i32,
    d2_io: *mut f32,
    k: c_int,
    iters: c_int,
    seed: u64,
) -> u64 {
    let (dim, gy, gx) = (dim as usize, gy as i64, gx as i64);
    let (k, stride) = (k as usize, stride);
    if dim == 0 || k == 0 || gy <= 0 || gx <= 0 || n_rows == 0 {
        return 0;
    }
    let zs = std::slice::from_raw_parts(z, n_rows * dim);
    let qs = std::slice::from_raw_parts(q, (gy * gx) as usize * dim);
    let lay = Layout {
        offs: std::slice::from_raw_parts(offs, n_imgs as usize),
        hp: std::slice::from_raw_parts(hp, n_imgs as usize),
        wp: std::slice::from_raw_parts(wp, n_imgs as usize),
    };
    let nq = (gy * gx) as usize;
    let rws = std::slice::from_raw_parts_mut(rows_io, nq * k);
    let dss = std::slice::from_raw_parts_mut(d2_io, nq * k);
    let mut state = seed | 1;
    let mut checks: u64 = 0;

    // Each query's list is kept sorted by insertion from here on, and
    // `offer` compares a candidate against the last element as the worst
    // one -- so a list that arrives unsorted silently rejects good
    // matches. Sorting once here costs nothing against the search and
    // means no caller can trip over the invariant.
    for qi in 0..nq {
        let base = qi * k;
        for i in 1..k {
            let (r0, d0) = (rws[base + i], dss[base + i]);
            let mut j = i;
            while j > 0 && dss[base + j - 1] > d0 {
                rws[base + j] = rws[base + j - 1];
                dss[base + j] = dss[base + j - 1];
                j -= 1;
            }
            rws[base + j] = r0;
            dss[base + j] = d0;
        }
    }

    let span = lay.hp.iter().chain(lay.wp.iter()).copied().max().unwrap_or(1);

    for it in 0..iters as i64 {
        let fwd = it % 2 == 0;
        for step in 0..nq as i64 {
            let idx = if fwd { step } else { nq as i64 - 1 - step };
            let (y, x) = (idx / gx, idx % gx);
            let qi = idx as usize * dim;
            let qv = &qs[qi..qi + dim];
            let base = idx as usize * k;

            // Propagation. A good match at a neighbour is probably a good
            // match here, one patch step over -- and because the scan is
            // sequential, the neighbour was improved earlier in this very
            // pass rather than in the previous one.
            let nbrs: [(i64, i64); 2] = if fwd { [(-1, 0), (0, -1)] } else { [(1, 0), (0, 1)] };
            for (ny, nx) in nbrs {
                let (py, px) = (y + ny, x + nx);
                if py < 0 || px < 0 || py >= gy || px >= gx {
                    continue;
                }
                let nb = (py * gx + px) as usize * k;
                for t in 0..k {
                    let r = rws[nb + t];
                    if r < 0 {
                        continue;
                    }
                    let (j, sy, sx) = lay.decode(r);
                    let cand = lay.encode(j, sy - ny as i32 * stride, sx - nx as i32 * stride);
                    if cand < 0 {
                        continue;
                    }
                    let ci = cand as usize * dim;
                    checks += 1;
                    let d = d2_bounded(qv, &zs[ci..ci + dim], dss[base + k - 1]);
                    offer(&mut rws[base..base + k], &mut dss[base..base + k], k, cand, d);
                }
            }

            // One throw that can land anywhere in the index. Propagation
            // and the radius ladder below both stay inside the image the
            // current match came from, so without this the search can
            // never discover that a different source image is better --
            // and the bank holds several.
            {
                let cand = (next_rand(&mut state) % n_rows as u64) as i32;
                let ci = cand as usize * dim;
                checks += 1;
                let d = d2_bounded(qv, &zs[ci..ci + dim], dss[base + k - 1]);
                offer(&mut rws[base..base + k], &mut dss[base..base + k], k, cand, d);
            }

            // Random search, at a radius that halves. The first throws
            // can land anywhere in the image; the last ones only jitter
            // the match it already has, which is what refines it.
            let seed_row = rws[base];
            if seed_row < 0 {
                continue;
            }
            let (j0, sy0, sx0) = lay.decode(seed_row);
            let mut rad = span;
            while rad >= 1 {
                let r1 = next_rand(&mut state);
                let dy = (r1 % (2 * rad as u64 + 1)) as i32 - rad;
                let r2 = next_rand(&mut state);
                let dx = (r2 % (2 * rad as u64 + 1)) as i32 - rad;
                let cand = lay.encode(j0, sy0 + dy, sx0 + dx);
                if cand >= 0 {
                    let ci = cand as usize * dim;
                    checks += 1;
                    let d = d2_bounded(qv, &zs[ci..ci + dim], dss[base + k - 1]);
                    offer(&mut rws[base..base + k], &mut dss[base..base + k], k, cand, d);
                }
                rad /= 2;
            }
        }
    }
    checks
}
