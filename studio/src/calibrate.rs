//! Grid calibration: sub-pixel pitch, lattice phase, board ROI refinement, cell slicing.
//! Direct port of studio/grid_calibrator.py.

use crate::imgproc::{gray, median, pyround, sobel, Image};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
}

fn unbiased_autocorr(profile: &[f64]) -> Vec<f64> {
    let n = profile.len();
    let mean = profile.iter().sum::<f64>() / n as f64;
    let p: Vec<f64> = profile.iter().map(|v| v - mean).collect();
    let mut c = vec![0.0; n];
    for lag in 0..n {
        let mut s = 0.0;
        for i in 0..n - lag {
            s += p[i] * p[i + lag];
        }
        c[lag] = s / (n - lag) as f64;
    }
    if c[0] > 1e-9 {
        let c0 = c[0];
        for v in c.iter_mut() {
            *v /= c0;
        }
    }
    c
}

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

struct AxisSignals {
    px: Vec<f64>,
    py: Vec<f64>,
    ex: Vec<f64>,
    ey: Vec<f64>,
    vx: Vec<f64>,
    vy: Vec<f64>,
}

/// Compute horizontal/vertical gradient projections, orientation-agnostic total edge energy,
/// and per-column/per-row RGB standard deviation (universally low on grid boundaries/gaps
/// and high through tile centers for square, diamond, circular, and borderless tiles).
fn compute_axis_signals(img: &Image) -> AxisSignals {
    let (w, h) = (img.w, img.h);
    let g = gray(img);
    let gx = sobel(&g, w, h, true);
    let gy = sobel(&g, w, h, false);

    let mut px = vec![0.0; w];
    let mut py = vec![0.0; h];
    let mut ex = vec![0.0; w];
    let mut ey = vec![0.0; h];

    let mut col_sum = vec![[0.0f64; 3]; w];
    let mut col_sq = vec![[0.0f64; 3]; w];
    let mut row_sum = vec![[0.0f64; 3]; h];
    let mut row_sq = vec![[0.0f64; 3]; h];

    for y in 0..h {
        for x in 0..w {
            let ax = gx[y * w + x].abs();
            let ay = gy[y * w + x].abs();
            let mag = (ax * ax + ay * ay).sqrt();
            px[x] += ax;
            py[y] += ay;
            ex[x] += mag;
            ey[y] += mag;

            let rgb = img.get(x, y);
            for ch in 0..3 {
                let v = rgb[ch] as f64;
                col_sum[x][ch] += v;
                col_sq[x][ch] += v * v;
                row_sum[y][ch] += v;
                row_sq[y][ch] += v * v;
            }
        }
    }

    let hf = h.max(1) as f64;
    let wf = w.max(1) as f64;
    px.iter_mut().for_each(|v| *v /= hf);
    py.iter_mut().for_each(|v| *v /= wf);
    ex.iter_mut().for_each(|v| *v /= hf);
    ey.iter_mut().for_each(|v| *v /= wf);

    let vx: Vec<f64> = (0..w)
        .map(|x| {
            let mut s = 0.0;
            for ch in 0..3 {
                let mean = col_sum[x][ch] / hf;
                let var = (col_sq[x][ch] / hf - mean * mean).max(0.0);
                s += var.sqrt();
            }
            s / 3.0
        })
        .collect();
    let vy: Vec<f64> = (0..h)
        .map(|y| {
            let mut s = 0.0;
            for ch in 0..3 {
                let mean = row_sum[y][ch] / wf;
                let var = (row_sq[y][ch] / wf - mean * mean).max(0.0);
                s += var.sqrt();
            }
            s / 3.0
        })
        .collect();

    AxisSignals { px, py, ex, ey, vx, vy }
}

fn combined_autocorr(grad: &[f64], energy: &[f64], var: &[f64]) -> Vec<f64> {
    let cg = unbiased_autocorr(grad);
    let ce = unbiased_autocorr(energy);
    let cv = unbiased_autocorr(var);
    (0..cg.len())
        .map(|i| 0.45 * cg[i] + 0.25 * ce[i] + 0.30 * cv[i])
        .collect()
}

fn comb_score_at(c: &[f64], l: f64) -> f64 {
    let n = c.len();
    let mut vals = Vec::new();
    for k in 1..=6 {
        let pos = pyround(k as f64 * l) as usize;
        if pos + 1 >= n || k as f64 * l > n as f64 * 0.6 {
            break;
        }
        let lo = pos.saturating_sub(1);
        vals.push(c[lo..pos + 2].iter().cloned().fold(f64::MIN, f64::max));
    }
    if vals.is_empty() { 0.0 } else { vals.iter().sum::<f64>() / vals.len() as f64 }
}

fn refine_pitch_harmonics(c: &[f64], p0: f64) -> f64 {
    let n = c.len();
    let mut pk = p0;
    let (mut ks, mut ls): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    for k in 1..=12usize {
        if k as f64 * pk >= n as f64 * 0.6 {
            break;
        }
        let half = 1.5 + 0.3 * k as f64;
        let lo = (pyround(k as f64 * pk - half)).max(1) as usize;
        let hi = (pyround(k as f64 * pk + half)).min(n as i64 - 2) as usize;
        if hi <= lo {
            break;
        }
        let j = lo + argmax(&c[lo..=hi]);
        if j == lo || j == hi || c[j] <= 0.12 {
            continue;
        }
        let d = c[j - 1] - 2.0 * c[j] + c[j + 1];
        let off = if d < 0.0 { 0.5 * (c[j - 1] - c[j + 1]) / d } else { 0.0 };
        ks.push(k as f64);
        ls.push(j as f64 + off);
        let num: f64 = ks.iter().zip(&ls).map(|(a, b)| a * b).sum();
        let den: f64 = ks.iter().map(|a| a * a).sum();
        pk = num / den;
    }
    if ks.is_empty() { p0 } else { pk }
}

fn pitch_candidates_from_autocorr(c: &[f64]) -> Vec<(f64, f64)> {
    let (min_lag, fallback) = (15usize, 45.0);
    let n = c.len();
    let max_lag = 160usize.min(n / 2);
    if max_lag <= min_lag + 2 {
        return vec![(fallback, 0.0)];
    }
    let cand: Vec<usize> = (min_lag..max_lag)
        .filter(|&i| c[i] > c[i - 1] && c[i] >= c[i + 1] && c[i] > 0.08)
        .collect();
    if cand.is_empty() {
        return vec![(fallback, 0.0)];
    }
    let mut scored: Vec<(usize, f64)> = cand.iter().map(|&i| (i, comb_score_at(c, i as f64))).collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (lag, sc) in scored.into_iter().take(12) {
        let p = refine_pitch_harmonics(c, lag as f64);
        if !out.iter().any(|(ep, _)| (ep - p).abs() < 1.5) {
            out.push((p, sc));
        }
    }
    if out.is_empty() {
        out.push((fallback, 0.0));
    }
    out
}

/// Jointly select `(pitch_x, pitch_y)` from both axes' autocorrelation candidates so that
/// single-axis half-pitch/double-pitch harmonic errors (common on diamond or borderless tiles)
/// are rejected via tile aspect-ratio consistency.
fn estimate_pitch_pair(sig: &AxisSignals) -> (f64, f64) {
    let cx = combined_autocorr(&sig.px, &sig.ex, &sig.vx);
    let cy = combined_autocorr(&sig.py, &sig.ey, &sig.vy);
    let xs = pitch_candidates_from_autocorr(&cx);
    let ys = pitch_candidates_from_autocorr(&cy);

    let max_sx = xs.iter().map(|v| v.1).fold(0.0f64, f64::max).max(1e-6);
    let max_sy = ys.iter().map(|v| v.1).fold(0.0f64, f64::max).max(1e-6);

    // Penalise a candidate if any integer sub-multiple (p/2, p/3, p/4, p/5) is also a strong
    // fundamental peak on the same axis — prevents picking 2x/3x/4x harmonics.
    let harmonic_pen = |cands: &[(f64, f64)], p: f64, sc: f64| -> f64 {
        let is_multiple = (2..=5).any(|m| {
            let sub = p / m as f64;
            sub >= 14.0
                && cands.iter().any(|&(hp, hsc)| {
                    (hp - sub).abs() <= (sub * 0.08).max(2.0) && hsc >= 0.65 * sc
                })
        });
        if is_multiple { 0.45 } else { 0.0 }
    };

    let mut best = (xs[0].0, ys[0].0);
    let mut best_score = f64::MIN;
    for &(px, sx) in &xs {
        let nx = sx / max_sx - harmonic_pen(&xs, px, sx);
        for &(py, sy) in &ys {
            let ny = sy / max_sy - harmonic_pen(&ys, py, sy);
            let r = (px / py).max(py / px);
            let aspect_pen = if r <= 1.35 {
                0.0
            } else if r <= 1.65 {
                (r - 1.35) * 0.45
            } else {
                0.135 + (r - 1.65) * 1.4
            };
            let total = nx + ny - aspect_pen;
            if total > best_score {
                best_score = total;
                best = (px, py);
            }
        }
    }
    best
}

#[allow(dead_code)]
pub fn estimate_pitch(profile: &[f64]) -> f64 {
    let (min_lag, fallback) = (15usize, 45.0);
    let n = profile.len();
    let max_lag = 160usize.min(n / 2);
    if max_lag <= min_lag + 2 {
        return fallback;
    }
    let c = unbiased_autocorr(profile);
    let cand: Vec<usize> = (min_lag..max_lag)
        .filter(|&i| c[i] > c[i - 1] && c[i] >= c[i + 1] && c[i] > 0.1)
        .collect();
    if cand.is_empty() {
        return fallback;
    }
    let scores: Vec<f64> = cand.iter().map(|&i| comb_score_at(&c, i as f64)).collect();
    let top = scores.iter().cloned().fold(f64::MIN, f64::max);
    let p0 = cand.iter().zip(&scores).find(|(_, &s)| s >= 0.65 * top).map(|(&i, _)| i).unwrap() as f64;
    refine_pitch_harmonics(&c, p0)
}

fn fmod(x: f64, m: f64) -> f64 {
    x - (x / m).floor() * m
}

fn fold(profile: &[f64], pitch: f64, nb: usize) -> Vec<f64> {
    let mut sum = vec![0.0; nb];
    let mut cnt = vec![0.0f64; nb];
    for (i, &v) in profile.iter().enumerate() {
        let idx = ((fmod(i as f64, pitch) / pitch * nb as f64) as i64).rem_euclid(nb as i64) as usize;
        sum[idx] += v;
        cnt[idx] += 1.0;
    }
    (0..nb).map(|i| sum[i] / cnt[i].max(1.0)).collect()
}

fn circular_smooth(f: &[f64], win: usize) -> Vec<f64> {
    let nb = f.len();
    let mut ext = Vec::with_capacity(nb + 2 * win);
    ext.extend_from_slice(&f[nb - win..]);
    ext.extend_from_slice(f);
    ext.extend_from_slice(&f[..win]);
    let nfull = ext.len() + win - 1;
    let mut full = vec![0.0; nfull];
    for (i, &e) in ext.iter().enumerate() {
        for j in 0..win {
            full[i + j] += e / win as f64;
        }
    }
    let start = (win - 1) / 2;
    let same = &full[start..start + ext.len()];
    same[win..same.len() - win].to_vec()
}

fn circular_symmetry(f: &[f64]) -> Vec<f64> {
    let nb = f.len();
    let h = nb / 2;
    let mean = f.iter().sum::<f64>() / nb as f64;
    let fc: Vec<f64> = f.iter().map(|v| v - mean).collect();
    let sym: Vec<f64> = (0..nb)
        .map(|k| (1..h).map(|t| fc[(k + t) % nb] * fc[(k + nb - t) % nb]).sum())
        .collect();
    let scale = sym.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(1e-9);
    sym.into_iter().map(|v| v / scale).collect()
}

/// Phase of the cell boundary using BOTH gradient projection (`grad`) and cross-line color
/// variance (`var`). Finds the two conjugate symmetry axes `k` and `k + h` (boundary vs center),
/// then selects the boundary via minimum cross-line color variance (which holds for square
/// borders, diamonds, circles, and borderless icons alike), falling back to gradient peak when
/// variance is inconclusive.
fn lattice_phase_combined(grad: &[f64], var: &[f64], pitch: f64) -> f64 {
    let mut nb = 8usize.max(pyround(pitch * 2.0) as usize);
    nb += nb % 2;
    let fg = fold(grad, pitch, nb);
    let fv = fold(var, pitch, nb);
    let h = nb / 2;
    let sg = circular_symmetry(&fg);
    let sv = circular_symmetry(&fv);
    let comb: Vec<f64> = (0..h).map(|k| (sg[k] + sg[k + h]) + (sv[k] + sv[k + h])).collect();
    let k = argmax(&comb);

    let win = 3usize.max(pyround(0.14 * nb as f64) as usize);
    let sm_v = circular_smooth(&fv, win);
    let vk = sm_v[k];
    let vkh = sm_v[k + h];
    let vmax = vk.max(vkh).max(1e-6);

    let best = if (vk - vkh).abs() > 0.08 * vmax {
        // Boundary lies at the valley of cross-line color variance (uniform border or background gap)
        if vk <= vkh { k } else { k + h }
    } else {
        // Fallback: classic gradient peak near the border
        let sm_g = circular_smooth(&fg, win);
        let peak = argmax(&sm_g) as i64;
        let dist = |c: usize| {
            let c = c as i64;
            ((c - peak).rem_euclid(nb as i64)).min((peak - c).rem_euclid(nb as i64))
        };
        if dist(k) <= dist(k + h) { k } else { k + h }
    };
    (best % nb) as f64 / nb as f64 * pitch
}

fn axis_lattice_combined(grad: &[f64], var: &[f64], size: usize, pitch: f64) -> (f64, usize) {
    let mut first = fmod(lattice_phase_combined(grad, var, pitch), pitch);
    if first - pitch > -0.15 * pitch {
        first -= pitch;
    }
    let n = ((size as f64 - first) / pitch + 0.15).floor() as i64;
    (first, n.max(1) as usize)
}

fn boundary_ok_combined(
    grad: &[f64],
    var: &[f64],
    first: f64,
    pitch: f64,
    ncell: usize,
    size: usize,
) -> Vec<bool> {
    let win = 3i64.max(pyround(pitch * 0.2));
    let mut e: Vec<Option<f64>> = Vec::new();
    for k in 0..=ncell {
        let pos = first + k as f64 * pitch;
        let lo = pyround(pos - win as f64);
        let hi = pyround(pos + win as f64) + 1;
        if hi > 0 && lo < size as i64 && hi > lo {
            let a = lo.max(0) as usize;
            let b = (hi.min(size as i64)) as usize;
            e.push(Some(grad[a..b].iter().cloned().fold(f64::MIN, f64::max)));
        } else {
            e.push(None);
        }
    }
    let vals: Vec<f64> = e.iter().flatten().cloned().collect();
    let r = if vals.is_empty() { 1.0 } else { median(&vals) };
    let e: Vec<f64> = e.into_iter().map(|v| v.unwrap_or(r)).collect();

    // Also measure cell interior foreground variance (supports diamond / borderless tiles whose
    // borders do not produce sharp vertical/horizontal edge spikes).
    let mut interior: Vec<f64> = Vec::with_capacity(ncell);
    for k in 0..ncell {
        let c0 = pyround(first + (k as f64 + 0.2) * pitch).max(0) as usize;
        let c1 = (pyround(first + (k as f64 + 0.8) * pitch).min(size as i64)).max(0) as usize;
        if c1 > c0 {
            let mean = var[c0..c1].iter().sum::<f64>() / (c1 - c0) as f64;
            interior.push(mean);
        } else {
            interior.push(0.0);
        }
    }
    let iv_med = if interior.is_empty() { 1.0 } else { median(&interior) };

    (0..ncell)
        .map(|k| {
            let border_hit = e[k] >= 0.25 * r && e[k + 1] >= 0.25 * r;
            let interior_hit = interior[k] >= (0.25 * iv_med).max(3.0);
            border_hit || interior_hit
        })
        .collect()
}

/// Lattice alignment inside `approx` (the user's rough selection).
pub fn align_grid_lattice(img: &Image, approx: Option<Roi>) -> Roi {
    let approx = approx.unwrap_or(Roi { x: 0, y: 0, w: img.w as i64, h: img.h as i64 });
    let rx = approx.x.max(0);
    let ry = approx.y.max(0);
    let rw = approx.w.min(img.w as i64 - rx);
    let rh = approx.h.min(img.h as i64 - ry);
    let sub = img.crop(rx as usize, ry as usize, rw as usize, rh as usize);
    let (w, h) = (sub.w, sub.h);
    let sig = compute_axis_signals(&sub);

    let (pitch_x, pitch_y) = estimate_pitch_pair(&sig);
    let (fx, ncx) = axis_lattice_combined(&sig.px, &sig.vx, w, pitch_x);
    let (fy, ncy) = axis_lattice_combined(&sig.py, &sig.vy, h, pitch_y);

    let mut col_ok = boundary_ok_combined(&sig.px, &sig.vx, fx, pitch_x, ncx, w);
    let mut row_ok = boundary_ok_combined(&sig.py, &sig.vy, fy, pitch_y, ncy, h);
    if !col_ok.iter().any(|&b| b) {
        col_ok.iter_mut().for_each(|b| *b = true);
    }
    if !row_ok.iter().any(|&b| b) {
        row_ok.iter_mut().for_each(|b| *b = true);
    }
    let c0 = col_ok.iter().position(|&b| b).unwrap();
    let c1 = ncx - col_ok.iter().rev().position(|&b| b).unwrap();
    let r0 = row_ok.iter().position(|&b| b).unwrap();
    let r1 = ncy - row_ok.iter().rev().position(|&b| b).unwrap();
    let (rows, cols) = (r1 - r0, c1 - c0);

    let x0 = fx + c0 as f64 * pitch_x;
    let y0 = fy + r0 as f64 * pitch_y;
    let final_x = pyround(x0.max(0.0));
    let final_y = pyround(y0.max(0.0));
    let final_w = pyround(cols as f64 * pitch_x).min(rw - final_x);
    let final_h = pyround(rows as f64 * pitch_y).min(rh - final_y);

    Roi { x: rx + final_x, y: ry + final_y, w: final_w, h: final_h }
}

pub fn refine_board_roi(img: &Image, rough: Roi) -> Roi {
    align_grid_lattice(img, Some(rough))
}

pub struct GridInfo {
    pub rows: usize,
    pub cols: usize,
    pub cell_w: f64,
    pub cell_h: f64,
    pub pitch_x: f64,
    pub pitch_y: f64,
}

/// estimate_adaptive_grid(): rows/cols of an already cropped board image.
pub fn estimate_adaptive_grid(roi_img: &Image) -> GridInfo {
    let (w, h) = (roi_img.w, roi_img.h);
    let sig = compute_axis_signals(roi_img);
    let (pitch_x, pitch_y) = estimate_pitch_pair(&sig);
    let cols = pyround(w as f64 / pitch_x).max(1) as usize;
    let rows = pyround(h as f64 / pitch_y).max(1) as usize;
    GridInfo { rows, cols, cell_w: w as f64 / cols as f64, cell_h: h as f64 / rows as f64, pitch_x, pitch_y }
}

pub struct Cell {
    pub row: usize,
    pub col: usize,
    pub image: Image,
}

/// slice_cells(): rows*cols sub-images of the board region.
pub fn slice_cells(img: &Image, roi: Roi, rows: usize, cols: usize) -> Vec<Cell> {
    let board = img.crop(roi.x as usize, roi.y as usize, roi.w as usize, roi.h as usize);
    let (w, h) = (board.w as i64, board.h as i64);
    let cw = w as f64 / cols as f64;
    let ch = h as f64 / rows as f64;
    let mut cells = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let x1 = pyround(c as f64 * cw);
            let y1 = pyround(r as f64 * ch);
            let x2 = pyround((c + 1) as f64 * cw).min(w);
            let y2 = pyround((r + 1) as f64 * ch).min(h);
            cells.push(Cell {
                row: r,
                col: c,
                image: board.crop(x1 as usize, y1 as usize, (x2 - x1).max(0) as usize, (y2 - y1).max(0) as usize),
            });
        }
    }
    cells
}

/// Result of fitting a grid with a KNOWN number of rows / columns.
pub struct KnownFit {
    pub roi: Roi,
    /// 0..1: mean edge strength on the fitted grid lines relative to the strongest lines (low = unreliable).
    pub confidence: f64,
}

/// Fit one axis: `n` cells, start near `rough_start` (±1 cell), pitch in `[p_lo, p_hi]`.
/// Maximises the summed edge strength on the n+1 grid lines. Returns (start, pitch, score per line).
fn fit_axis(profile: &[f64], origin: f64, rough_start: f64, n: usize, p_lo: f64, p_hi: f64) -> (f64, f64, f64) {
    // tolerance: edge peaks are 1-3 px wide, take the local max in +-1 px
    let at = |pos: f64| -> f64 {
        let i = pos.round() as i64 - origin.round() as i64;
        let mut m = 0.0f64;
        for d in -1..=1 {
            let j = i + d;
            if j >= 0 && (j as usize) < profile.len() {
                m = m.max(profile[j as usize]);
            }
        }
        m
    };
    let score = |x0: f64, p: f64| -> f64 { (0..=n).map(|k| at(x0 + k as f64 * p)).sum::<f64>() };
    let mut best = (rough_start, (p_lo + p_hi) / 2.0, f64::MIN);
    let mut p = p_lo;
    while p <= p_hi {
        let span = p;
        let mut x0 = rough_start - span;
        while x0 <= rough_start + span {
            let s = score(x0, p);
            if s > best.2 {
                best = (x0, p, s);
            }
            x0 += 0.5;
        }
        p += 0.1;
    }
    // local refinement around the optimum
    let (bx, bp, _) = best;
    let mut best2 = best;
    let mut dp = -0.2;
    while dp <= 0.2 {
        let mut dx = -0.75;
        while dx <= 0.75 {
            let s = score(bx + dx, bp + dp);
            if s > best2.2 {
                best2 = (bx + dx, bp + dp, s);
            }
            dx += 0.125;
        }
        dp += 0.025;
    }
    (best2.0, best2.1, best2.2 / (n + 1) as f64)
}

/// Assisted boundary snap for manual ROI selection: given the user's drawn `user_roi` and
/// `(rows, cols)`, gently snaps all 4 edges to the strongest grid boundaries strictly within
/// `±0.5 cell` of the user's selection (never shifts more than half a cell and never changes
/// `rows`/`cols`). Combines Sobel gradient peaks with cross-line color variance valleys so it
/// assists both square-bordered and diamond/borderless tiles.
#[allow(dead_code)]
pub fn snap_roi_within_half_cell(img: &Image, user_roi: Roi, rows: usize, cols: usize) -> Roi {
    let rows = rows.max(1);
    let cols = cols.max(1);
    let (iw, ih) = (img.w as i64, img.h as i64);
    let cw = (user_roi.w as f64 / cols as f64).max(4.0);
    let ch = (user_roi.h as f64 / rows as f64).max(4.0);

    let max_dx = (0.5 * cw).floor().max(1.0);
    let max_dy = (0.5 * ch).floor().max(1.0);
    let pad_x = (max_dx.ceil() as i64) + 2;
    let pad_y = (max_dy.ceil() as i64) + 2;

    let wx0 = (user_roi.x - pad_x).max(0);
    let wy0 = (user_roi.y - pad_y).max(0);
    let wx1 = (user_roi.x + user_roi.w + pad_x).min(iw);
    let wy1 = (user_roi.y + user_roi.h + pad_y).min(ih);
    if wx1 <= wx0 + 4 || wy1 <= wy0 + 4 {
        return user_roi;
    }

    let sub = img.crop(wx0 as usize, wy0 as usize, (wx1 - wx0) as usize, (wy1 - wy0) as usize);
    let (w, h) = (sub.w, sub.h);
    let g = gray(&sub);
    let gx = sobel(&g, w, h, true);
    let gy = sobel(&g, w, h, false);

    // Measure vertical lines over the user's Y span and horizontal lines over the user's X span
    let (ry0, ry1) = (
        ((user_roi.y - wy0).max(0) as usize).min(h),
        ((user_roi.y + user_roi.h - wy0).max(0) as usize).min(h),
    );
    let (rx0, rx1) = (
        ((user_roi.x - wx0).max(0) as usize).min(w),
        ((user_roi.x + user_roi.w - wx0).max(0) as usize).min(w),
    );
    let mut px = vec![0.0; w];
    let mut py = vec![0.0; h];
    let mut col_sum = vec![[0.0f64; 3]; w];
    let mut col_sq = vec![[0.0f64; 3]; w];
    let mut row_sum = vec![[0.0f64; 3]; h];
    let mut row_sq = vec![[0.0f64; 3]; h];

    let ry_len = (ry1 - ry0).max(1) as f64;
    let rx_len = (rx1 - rx0).max(1) as f64;
    for y in ry0..ry1 {
        for x in 0..w {
            px[x] += gx[y * w + x].abs();
            let rgb = sub.get(x, y);
            for ch_i in 0..3 {
                let v = rgb[ch_i] as f64;
                col_sum[x][ch_i] += v;
                col_sq[x][ch_i] += v * v;
            }
        }
    }
    for y in 0..h {
        for x in rx0..rx1 {
            py[y] += gy[y * w + x].abs();
            let rgb = sub.get(x, y);
            for ch_i in 0..3 {
                let v = rgb[ch_i] as f64;
                row_sum[y][ch_i] += v;
                row_sq[y][ch_i] += v * v;
            }
        }
    }
    px.iter_mut().for_each(|v| *v /= ry_len);
    py.iter_mut().for_each(|v| *v /= rx_len);

    let to_std = |sums: &[[f64; 3]], sqs: &[[f64; 3]], len: f64| -> Vec<f64> {
        sums.iter()
            .zip(sqs)
            .map(|(s, q)| {
                let mut tot = 0.0;
                for ch_i in 0..3 {
                    let m = s[ch_i] / len;
                    tot += (q[ch_i] / len - m * m).max(0.0).sqrt();
                }
                tot / 3.0
            })
            .collect()
    };
    let vx = to_std(&col_sum, &col_sq, ry_len);
    let vy = to_std(&row_sum, &row_sq, rx_len);

    // Combined boundary score in [0, 1]: low cross-line color variance is universal for both
    // square borders (uniform frame) and diamond/borderless tiles (uniform background gap),
    // boosted by sharp edge gradients where a square border exists.
    let combine_boundary = |grad: &[f64], var: &[f64]| -> Vec<f64> {
        let gmax = grad.iter().cloned().fold(0.0f64, f64::max).max(1e-6);
        let vmax = var.iter().cloned().fold(0.0f64, f64::max).max(1e-6);
        grad.iter()
            .zip(var)
            .map(|(&gv, &vv)| {
                let inv_var = (1.0 - (vv / vmax)).max(0.0);
                inv_var * (0.70 + 0.30 * (gv / gmax))
            })
            .collect()
    };
    let bx = combine_boundary(&px, &vx);
    let by = combine_boundary(&py, &vy);

    let snap_axis = |score_line: &[f64], u0: f64, u1: f64, n: usize, max_shift: f64| -> (f64, f64) {
        let at = |pos: f64| -> f64 {
            let i = pos.round() as i64;
            let mut m = 0.0f64;
            for d in -1..=1 {
                let j = i + d;
                if j >= 0 && (j as usize) < score_line.len() {
                    m = m.max(score_line[j as usize]);
                }
            }
            m
        };
        let eval = |s0: f64, s1: f64| -> f64 {
            let p = (s1 - s0) / n as f64;
            if p < 4.0 {
                return f64::NEG_INFINITY;
            }
            let sum: f64 = (0..=n).map(|k| at(s0 + k as f64 * p)).sum();
            let avg = sum / (n + 1) as f64;
            // Gentle tie-breaker towards the user's original edges when scores are flat
            let disp = ((s0 - u0).abs() + (s1 - u1).abs()) / (2.0 * max_shift.max(1.0));
            avg - 0.03 * disp
        };

        let mut best = (u0, u1, eval(u0, u1));
        let step_coarse = if max_shift > 14.0 { 1.0 } else { 0.5 };
        let mut d0 = -max_shift;
        while d0 <= max_shift + 1e-6 {
            let s0 = u0 + d0;
            let mut d1 = -max_shift;
            while d1 <= max_shift + 1e-6 {
                let s1 = u1 + d1;
                let sc = eval(s0, s1);
                if sc > best.2 {
                    best = (s0, s1, sc);
                }
                d1 += step_coarse;
            }
            d0 += step_coarse;
        }
        // Fine 0.25px refinement around the coarse optimum (strictly clamped to +-max_shift)
        let (b0, b1, _) = best;
        let mut best2 = best;
        let mut f0 = -1.0;
        while f0 <= 1.0 + 1e-6 {
            let s0 = (b0 + f0).clamp(u0 - max_shift, u0 + max_shift);
            let mut f1 = -1.0;
            while f1 <= 1.0 + 1e-6 {
                let s1 = (b1 + f1).clamp(u1 - max_shift, u1 + max_shift);
                let sc = eval(s0, s1);
                if sc > best2.2 {
                    best2 = (s0, s1, sc);
                }
                f1 += 0.25;
            }
            f0 += 0.25;
        }
        (best2.0, best2.1)
    };

    let (sx0, sx1) = snap_axis(
        &bx,
        (user_roi.x - wx0) as f64,
        (user_roi.x + user_roi.w - wx0) as f64,
        cols,
        max_dx,
    );
    let (sy0, sy1) = snap_axis(
        &by,
        (user_roi.y - wy0) as f64,
        (user_roi.y + user_roi.h - wy0) as f64,
        rows,
        max_dy,
    );

    let nx0 = pyround(wx0 as f64 + sx0).clamp(0, iw - 2);
    let ny0 = pyround(wy0 as f64 + sy0).clamp(0, ih - 2);
    let nx1 = pyround(wx0 as f64 + sx1).clamp(nx0 + 2, iw);
    let ny1 = pyround(wy0 as f64 + sy1).clamp(ny0 + 2, ih);

    Roi {
        x: nx0,
        y: ny0,
        w: nx1 - nx0,
        h: ny1 - ny0,
    }
}

/// Re-find the board frame when rows/cols are KNOWN (e.g. the game window was scaled):
/// the user's rough rectangle (at most ~1 tile larger/smaller than the board) only seeds the
/// search; position and cell size are fitted to the image's grid lines.
pub fn fit_known_grid(img: &Image, rough: Roi, rows: usize, cols: usize) -> KnownFit {
    let (iw, ih) = (img.w as i64, img.h as i64);
    let pad_x = (rough.w as f64 / cols as f64 * 1.6) as i64;
    let pad_y = (rough.h as f64 / rows as f64 * 1.6) as i64;
    let wx0 = (rough.x - pad_x).max(0);
    let wy0 = (rough.y - pad_y).max(0);
    let wx1 = (rough.x + rough.w + pad_x).min(iw);
    let wy1 = (rough.y + rough.h + pad_y).min(ih);
    let sub = img.crop(wx0 as usize, wy0 as usize, (wx1 - wx0) as usize, (wy1 - wy0) as usize);
    let (w, h) = (sub.w, sub.h);
    let g = gray(&sub);
    let gx = sobel(&g, w, h, true);
    let gy = sobel(&g, w, h, false);
    // vertical lines are measured over the rough board rows only (and vice versa) so the surroundings don't pollute
    let (ry0, ry1) = (((rough.y - wy0).max(0) as usize).min(h), ((rough.y + rough.h - wy0).max(0) as usize).min(h));
    let (rx0, rx1) = (((rough.x - wx0).max(0) as usize).min(w), ((rough.x + rough.w - wx0).max(0) as usize).min(w));
    let mut px = vec![0.0; w];
    let mut py = vec![0.0; h];
    for y in ry0..ry1 {
        for x in 0..w {
            px[x] += gx[y * w + x].abs();
        }
    }
    for y in 0..h {
        for x in rx0..rx1 {
            py[y] += gy[y * w + x].abs();
        }
    }
    px.iter_mut().for_each(|v| *v /= (ry1 - ry0).max(1) as f64);
    py.iter_mut().for_each(|v| *v /= (rx1 - rx0).max(1) as f64);

    // the rough rectangle holds the board plus up to ~1 tile of slack on each axis
    let range = |len: f64, n: usize| (len / (n as f64 + 1.3), len / (n as f64 - 0.3).max(1.0));
    let (xl, xh) = range(rough.w as f64, cols);
    let (yl, yh) = range(rough.h as f64, rows);
    let (sx, pxit, scx) = fit_axis(&px, 0.0, (rough.x - wx0) as f64, cols, xl, xh);
    let (sy, pyit, scy) = fit_axis(&py, 0.0, (rough.y - wy0) as f64, rows, yl, yh);

    // confidence: fitted line strength vs the profile's own strong peaks
    let top = |p: &[f64]| {
        let mut v: Vec<f64> = p.to_vec();
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let k = (v.len() / 10).max(1);
        v[..k].iter().sum::<f64>() / k as f64
    };
    let conf = ((scx / top(&px).max(1e-9)) + (scy / top(&py).max(1e-9))) / 2.0;

    let x = wx0 as f64 + sx;
    let y = wy0 as f64 + sy;
    KnownFit {
        roi: Roi {
            x: pyround(x),
            y: pyround(y),
            w: pyround(cols as f64 * pxit),
            h: pyround(rows as f64 * pyit),
        },
        confidence: conf.clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::resize;

    /// Scale the whole screenshot, then re-find the frame from a sloppy rectangle.
    #[test]
    fn known_grid_refit_after_scaling() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../test_data/data5-1.jpg");
        let Ok(img) = image::open(path) else { return };
        let img = Image::from_rgb(&img.to_rgb8());
        let roi = refine_board_roi(&img, Roi { x: 0, y: 0, w: img.w as i64, h: img.h as i64 });
        let g = estimate_adaptive_grid(&img.crop(roi.x as usize, roi.y as usize, roi.w as usize, roi.h as usize));
        for &f in &[0.75f64, 1.0, 1.3] {
            let sc = resize(&img, (img.w as f64 * f) as usize, (img.h as f64 * f) as usize);
            // expected frame after scaling
            let exp = Roi { x: (roi.x as f64 * f) as i64, y: (roi.y as f64 * f) as i64, w: (roi.w as f64 * f) as i64, h: (roi.h as f64 * f) as i64 };
            let cell = exp.w as f64 / g.cols as f64;
            // sloppy rough: shifted by 0.4 cell and ~0.8 cell larger
            let rough = Roi {
                x: exp.x - (0.4 * cell) as i64,
                y: exp.y + (0.3 * cell) as i64,
                w: exp.w + (0.8 * cell) as i64,
                h: exp.h + (0.7 * cell) as i64,
            };
            let fit = known_fit_for_test(&sc, rough, g.rows, g.cols);
            let tol = 2 + (f * 1.5) as i64;
            assert!((fit.roi.x - exp.x).abs() <= tol && (fit.roi.y - exp.y).abs() <= tol, "f={f} pos {:?} vs {:?}", fit.roi, exp);
            assert!((fit.roi.w - exp.w).abs() <= tol * 2 && (fit.roi.h - exp.h).abs() <= tol * 2, "f={f} size {:?} vs {:?}", fit.roi, exp);
        }
    }

    fn known_fit_for_test(img: &Image, rough: Roi, rows: usize, cols: usize) -> KnownFit {
        fit_known_grid(img, rough, rows, cols)
    }

    /// Synthetic 8x10 board of diamond-shaped tiles (no square borders!) on a dark background
    /// with outer margin: verify pitch, rows/cols, and phase alignment (no 2:1 stretch or half-cell shift).
    #[test]
    fn diamond_tiles_grid_calibration_no_stretch() {
        let (rows, cols) = (8usize, 10usize);
        let (cw, ch) = (48usize, 48usize);
        let (mx, my) = (32usize, 26usize);
        let w = cols * cw + 2 * mx;
        let h = rows * ch + 2 * my;
        let mut img = Image::new(w, h);
        // Dark background
        for px in img.data.chunks_exact_mut(3) {
            px[0] = 24;
            px[1] = 28;
            px[2] = 36;
        }
        let palette: [[u8; 3]; 6] = [
            [230, 70, 70],
            [70, 210, 90],
            [70, 140, 240],
            [240, 200, 50],
            [210, 80, 220],
            [60, 215, 215],
        ];
        let rad = 20i32;
        for r in 0..rows {
            for c in 0..cols {
                let col = palette[(r * 3 + c * 5) % palette.len()];
                let cx = (mx + c * cw + cw / 2) as i32;
                let cy = (my + r * ch + ch / 2) as i32;
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        let manhattan = dx.abs() + dy.abs();
                        if manhattan <= rad {
                            let x = (cx + dx) as usize;
                            let y = (cy + dy) as usize;
                            let i = (y * w + x) * 3;
                            // Bright rim + coloured diamond body
                            let boost = if manhattan >= rad - 2 { 35i16 } else { 0 };
                            img.data[i] = (col[0] as i16 + boost).clamp(0, 255) as u8;
                            img.data[i + 1] = (col[1] as i16 + boost).clamp(0, 255) as u8;
                            img.data[i + 2] = (col[2] as i16 + boost).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }

        // User drags a rough ROI with ~12px slack around the diamond board
        let rough = Roi {
            x: (mx - 12) as i64,
            y: (my - 10) as i64,
            w: (cols * cw + 24) as i64,
            h: (rows * ch + 20) as i64,
        };
        let refined = refine_board_roi(&img, rough);
        let cropped = img.crop(
            refined.x as usize,
            refined.y as usize,
            refined.w as usize,
            refined.h as usize,
        );
        let grid = estimate_adaptive_grid(&cropped);

        assert_eq!(grid.rows, rows, "rows mismatch: got {} (pitch_y={:.2})", grid.rows, grid.pitch_y);
        assert_eq!(grid.cols, cols, "cols mismatch: got {} (pitch_x={:.2})", grid.cols, grid.pitch_x);
        assert!((grid.cell_w - cw as f64).abs() <= 2.0, "cell_w stretched: {:.2}", grid.cell_w);
        assert!((grid.cell_h - ch as f64).abs() <= 2.0, "cell_h stretched: {:.2}", grid.cell_h);
        // Phase check: refined.x / refined.y should align near (mx, my), NOT shifted by half a tile (24px)
        assert!(
            (refined.x - mx as i64).abs() <= 5,
            "x phase shifted: got {}, expected ~{}",
            refined.x,
            mx
        );
        assert!(
            (refined.y - my as i64).abs() <= 5,
            "y phase shifted: got {}, expected ~{}",
            refined.y,
            my
        );

        // Also test assisted half-cell snap when user's manual selection has ~6-8px jitter
        let jittered = Roi {
            x: mx as i64 + 7,
            y: my as i64 - 6,
            w: (cols * cw) as i64 - 13,
            h: (rows * ch) as i64 + 11,
        };
        let snapped = snap_roi_within_half_cell(&img, jittered, rows, cols);
        // Strictly within +-0.5 cell of user's selection
        assert!((snapped.x - jittered.x).abs() <= (cw / 2) as i64);
        assert!((snapped.y - jittered.y).abs() <= (ch / 2) as i64);
        // Snapped back onto the true diamond board boundaries (8px empty gap between diamonds)
        assert!(
            (snapped.x - mx as i64).abs() <= 5 && (snapped.y - my as i64).abs() <= 5,
            "snap pos off: {:?} vs ({}, {})",
            snapped,
            mx,
            my
        );
        assert!(
            (snapped.w - (cols * cw) as i64).abs() <= 6 && (snapped.h - (rows * ch) as i64).abs() <= 6,
            "snap size off: {:?} vs ({}x{})",
            snapped,
            cols * cw,
            rows * ch
        );
    }
}
