use crate::board::{Board, EMPTY, OBSTACLE, UNKNOWN};
use crate::profile::TileEntry;
use anyhow::{bail, Result};
use image::{imageops::FilterType, DynamicImage, RgbImage, RgbaImage};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Max translation (in pixels of the normalised cell) tolerated when comparing a cell to a
/// template. Real boards are never sliced perfectly on the tile edge.
const SHIFT: i32 = 3;
/// Number of distinct top tile classes from the 0-shift coarse pass that undergo ±SHIFT refinement.
const COARSE_TOP_CLASSES: usize = 8;
/// A non-flat cell this close (mean abs. RGB diff, 0..255) to the obstacle/empty sample is
/// still accepted as that sample.
const SPECIAL_MAX_DIFF: f32 = 30.0;
/// Minimum similarity between the two cells of a verified eliminated pair to accept them as clean.
const ADAPT_PAIR_MIN_SIM: f32 = 0.85;
/// Minimum similarity to the class's anchor template to prevent drift/pollution.
const ADAPT_ANCHOR_MIN_SIM: f32 = 0.60;
/// Below this similarity (and >= ADAPT_ANCHOR_MIN_SIM), add/replace an adapted sample.
const ADAPT_NEW_MAX_SIM: f32 = 0.90;
/// Between ADAPT_NEW_MAX_SIM and this, gently EMA-refine an existing adapted sample in place.
const ADAPT_EMA_MAX_SIM: f32 = 0.97;
const ADAPT_EMA_ALPHA: f32 = 0.20;

#[derive(Debug, Clone)]
pub struct Template {
    pub id: i32,
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// Full resized RGB image, row-major, 3 values per pixel.
    pub rgb: Vec<f32>,
    /// Centre patch (outer 15 % removed) used for correlation.
    pub core: Vec<f32>,
    pub core_mean: f32,
    pub core_norm: f32, // sqrt(sum((x - mean)^2))
    /// Original anchor templates are never overwritten or pruned by online adaptation.
    pub is_anchor: bool,
    /// Disk path of this sample (used for persisting/pruning adapted samples).
    pub file_path: Option<PathBuf>,
    pub hits: u32,
    pub misses: u32,
    pub last_used_seq: u64,
}

fn margin_of(w: usize, h: usize) -> usize {
    ((w.min(h) as f32) * 0.15).round() as usize
}

/// Copy a `(w-2m) x (h-2m)` window of an RGB buffer, shifted by (dx, dy).
fn core_patch(rgb: &[f32], w: usize, h: usize, m: usize, dx: i32, dy: i32) -> Vec<f32> {
    let cw = w - 2 * m;
    let ch = h - 2 * m;
    let mut out = Vec::with_capacity(cw * ch * 3);
    for y in 0..ch {
        let sy = (m as i32 + dy + y as i32).clamp(0, h as i32 - 1) as usize;
        for x in 0..cw {
            let sx = (m as i32 + dx + x as i32).clamp(0, w as i32 - 1) as usize;
            let i = (sy * w + sx) * 3;
            out.extend_from_slice(&rgb[i..i + 3]);
        }
    }
    out
}

fn mean_norm(v: &[f32]) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    let mean = v.iter().sum::<f32>() / v.len() as f32;
    let ss: f32 = v.iter().map(|x| (x - mean) * (x - mean)).sum();
    (mean, ss.sqrt())
}

/// Minimum / maximum contrast ratio (`cell_norm / template_norm`) and maximum mean RGB
/// brightness offset allowed for a tile match. Prevents low-contrast or dark/bright complex
/// background textures from falsely scoring high on scale-invariant NCC.
const MATCH_MIN_NORM_RATIO: f32 = 0.45;
const MATCH_MAX_NORM_RATIO: f32 = 2.20;
const MATCH_MAX_MEAN_DIFF: f32 = 65.0;

#[inline]
fn appearance_compatible(cell_mean: f32, cell_norm: f32, tpl_mean: f32, tpl_norm: f32) -> bool {
    if tpl_norm < 1e-4 {
        return false;
    }
    let ratio = cell_norm / tpl_norm;
    ratio >= MATCH_MIN_NORM_RATIO
        && ratio <= MATCH_MAX_NORM_RATIO
        && (cell_mean - tpl_mean).abs() <= MATCH_MAX_MEAN_DIFF
}

/// Colour-aware normalised cross-correlation: ONE scalar mean over all R,G,B values, so
/// the offsets between channels (the colour of the tile) stay part of the signal.
/// A yellow moon and a grey moon therefore no longer look alike.
fn ncc(a: &[f32], a_mean: f32, a_norm: f32, b: &[f32], b_mean: f32, b_norm: f32) -> f32 {
    if a_norm < 1e-4 || b_norm < 1e-4 {
        return -1.0;
    }
    let mut dot = 0.0f32;
    for i in 0..a.len() {
        dot += (a[i] - a_mean) * (b[i] - b_mean);
    }
    dot / (a_norm * b_norm)
}

/// Mean absolute RGB difference between two equally sized buffers (0..255).
fn mean_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return f32::MAX;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

/// Average per-channel standard deviation of an RGB buffer.
fn colour_std(v: &[f32]) -> f32 {
    let n = v.len() / 3;
    if n == 0 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for ch in 0..3 {
        let mean = (0..n).map(|i| v[i * 3 + ch]).sum::<f32>() / n as f32;
        let var = (0..n).map(|i| (v[i * 3 + ch] - mean).powi(2)).sum::<f32>() / n as f32;
        total += var.sqrt();
    }
    total / 3.0
}

/// True if every RGB value in the buffer is a flat synthetic placeholder gray (e.g. studio's
/// legacy dummy `obstacle.png` filled with solid 120 or `empty.png` filled with solid 180).
fn is_dummy_gray_placeholder(rgb: &[f32], target: f32) -> bool {
    !rgb.is_empty() && rgb.iter().all(|&v| (v - target).abs() <= 1.5)
}

fn to_rgb_vec(img: &DynamicImage, w: u32, h: u32) -> Vec<f32> {
    let resized = img.resize_exact(w, h, FilterType::Triangle).to_rgb8();
    resized.as_raw().iter().map(|&v| v as f32).collect()
}

impl Template {
    pub fn from_rgb(id: i32, name: &str, w: u32, h: u32, rgb: Vec<f32>) -> Self {
        let m = margin_of(w as usize, h as usize);
        let core = core_patch(&rgb, w as usize, h as usize, m, 0, 0);
        let (core_mean, core_norm) = mean_norm(&core);
        Self {
            id,
            name: name.to_string(),
            width: w,
            height: h,
            rgb,
            core,
            core_mean,
            core_norm,
            is_anchor: true,
            file_path: None,
            hits: 0,
            misses: 0,
            last_used_seq: 0,
        }
    }

    fn update_rgb(&mut self, rgb: Vec<f32>) {
        let (w, h) = (self.width as usize, self.height as usize);
        let m = margin_of(w, h);
        let core = core_patch(&rgb, w, h, m, 0, 0);
        let (core_mean, core_norm) = mean_norm(&core);
        self.rgb = rgb;
        self.core = core;
        self.core_mean = core_mean;
        self.core_norm = core_norm;
    }
}

/// Same lookup order as studio: as written, relative to the profile, then by file name in the template folder.
fn resolve_sample(file: &str, profile_dir: &Path, template_dir: &Path) -> Option<std::path::PathBuf> {
    let base = Path::new(file).file_name()?.to_owned();
    [
        std::path::PathBuf::from(file),
        profile_dir.join(file),
        template_dir.join(&base),
        profile_dir.join(template_dir).join(&base),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

#[derive(Debug, Clone)]
pub struct MatcherConfig {
    pub threshold: f32,
    /// A cell whose centre has an (average per-channel) colour standard deviation below this
    /// value is "flat": blank ground or an obstacle block (decided against the samples).
    /// 0..255 scale; studio-made profiles use 15.
    pub empty_variance_threshold: f32,
    pub cell_target_width: u32,
    pub cell_target_height: u32,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        Self {
            threshold: 0.75,
            empty_variance_threshold: 15.0,
            cell_target_width: 32,
            cell_target_height: 32,
        }
    }
}

pub struct Matcher {
    pub config: MatcherConfig,
    pub templates: Vec<Template>,
    use_seq: u64,
}

impl Matcher {
    pub fn new(config: MatcherConfig) -> Self {
        Self {
            config,
            templates: Vec::new(),
            use_seq: 0,
        }
    }

    pub fn add_template(&mut self, id: i32, name: &str, img: &DynamicImage) {
        self.add_template_with_meta(id, name, img, true, None);
    }

    pub fn add_template_with_meta(
        &mut self,
        id: i32,
        name: &str,
        img: &DynamicImage,
        is_anchor: bool,
        file_path: Option<PathBuf>,
    ) {
        let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
        let rgb = to_rgb_vec(img, w, h);
        let mut t = Template::from_rgb(id, name, w, h, rgb);
        t.is_anchor = is_anchor;
        t.file_path = file_path;
        self.templates.push(t);
    }

    /// Load template images from directory. Files named `1.png`, `2.png`, etc. or `obstacle.png`, `empty.png`
    pub fn load_templates_from_dir<P: AsRef<Path>>(&mut self, dir: P) -> Result<usize> {
        let dir = dir.as_ref();
        if !dir.exists() || !dir.is_dir() {
            bail!("Template directory {:?} does not exist", dir);
        }

        let mut loaded = 0;
        let entries = std::fs::read_dir(dir)?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }

            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if ext != "png" && ext != "jpg" && ext != "jpeg" && ext != "bmp" {
                continue;
            }

            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();

            let id = if stem == "empty" {
                EMPTY
            } else if stem == "obstacle" || stem == "block" {
                OBSTACLE
            } else if let Ok(parsed_id) = stem.parse::<i32>() {
                parsed_id
            } else {
                continue;
            };

            if let Ok(img) = image::open(&path) {
                let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
                let rgb = to_rgb_vec(&img, w, h);
                if (id == OBSTACLE && is_dummy_gray_placeholder(&rgb, 120.0))
                    || (id == EMPTY && is_dummy_gray_placeholder(&rgb, 180.0))
                {
                    continue;
                }
                self.add_template_with_meta(id, &stem, &img, true, Some(path));
                loaded += 1;
            }
        }

        Ok(loaded)
    }

    /// Load the samples listed in a studio `tile_mapping`:
    ///  - matchable: every file of the class becomes a template of that id (merged classes have several);
    ///  - obstacle: every file becomes an OBSTACLE sample, whatever its class id;
    ///  - empty: EMPTY sample.
    /// Files are looked up as given, next to the profile, and in the template folder. Missing files
    /// are reported and skipped. Returns how many templates were loaded.
    pub fn load_templates_from_profile(&mut self, entries: &[TileEntry], profile_dir: &Path, template_dir: &Path) -> usize {
        let mut loaded = 0;
        for e in entries {
            let id = match e.kind.as_str() {
                "matchable" if e.id > 0 => e.id,
                "obstacle" => OBSTACLE,
                "empty" => EMPTY,
                _ => continue,
            };
            for f in e.sample_files() {
                let Some(path) = resolve_sample(f, profile_dir, template_dir) else {
                    eprintln!("[Matcher] Warning: sample {:?} of class {} not found, skipped", f, e.id);
                    continue;
                };
                match image::open(&path) {
                    Ok(img) => {
                        let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
                        let rgb = to_rgb_vec(&img, w, h);
                        if (id == OBSTACLE && is_dummy_gray_placeholder(&rgb, 120.0))
                            || (id == EMPTY && is_dummy_gray_placeholder(&rgb, 180.0))
                        {
                            continue;
                        }
                        let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("sample").to_string();
                        let is_anchor = !name.contains("_adapt_");
                        self.add_template_with_meta(id, &name, &img, is_anchor, Some(path));
                        loaded += 1;
                    }
                    Err(err) => eprintln!("[Matcher] Warning: cannot read {:?}: {}", path, err),
                }
            }
        }
        loaded
    }

    /// Nearest of the EMPTY / OBSTACLE samples by mean absolute colour difference.
    fn nearest_special(&self, cell_rgb: &[f32]) -> Option<(i32, f32)> {
        self.templates
            .iter()
            .filter(|t| t.id <= 0)
            .map(|t| (t.id, mean_abs_diff(cell_rgb, &t.rgb)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Match a single cropped cell image against the templates.
    /// Returns (id, confidence). `EMPTY` / `OBSTACLE` for blank ground / blocks,
    /// a positive tile id for a recognised tile, `UNKNOWN` when it is none of those.
    pub fn match_cell(&self, cell_img: &DynamicImage) -> (i32, f32) {
        let (id, conf, _) = self.match_cell_detailed(cell_img);
        (id, conf)
    }

    /// Same as `match_cell`, plus the index of the winning template in `self.templates` (if matched).
    pub fn match_cell_detailed(&self, cell_img: &DynamicImage) -> (i32, f32, Option<usize>) {
        if self.templates.is_empty() {
            return (EMPTY, 0.0, None);
        }

        let w = self.config.cell_target_width;
        let h = self.config.cell_target_height;
        let (wu, hu) = (w as usize, h as usize);
        let m = margin_of(wu, hu);
        let cell_rgb = to_rgb_vec(cell_img, w, h);

        // 1. Flat centre => blank ground or obstacle block.
        let core0 = core_patch(&cell_rgb, wu, hu, m, 0, 0);
        if colour_std(&core0) < self.config.empty_variance_threshold {
            return match self.nearest_special(&cell_rgb) {
                Some((OBSTACLE, diff)) if diff < SPECIAL_MAX_DIFF => {
                    (OBSTACLE, (1.0 - diff / 255.0).max(0.0), None)
                }
                Some((EMPTY, diff)) => (EMPTY, (1.0 - diff / 255.0).max(0.0), None),
                _ => (EMPTY, 1.0, None),
            };
        }

        // 2. Tile templates: coarse pass without shift, deduplicated by class (top COARSE_TOP_CLASSES),
        //    then refine with ±SHIFT translation alignment.
        let (c_mean, c_norm) = mean_norm(&core0);
        let mut coarse: Vec<(usize, f32)> = self
            .templates
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.id > 0 && appearance_compatible(c_mean, c_norm, t.core_mean, t.core_norm)
            })
            .map(|(i, t)| (i, ncc(&core0, c_mean, c_norm, &t.core, t.core_mean, t.core_norm)))
            .collect();
        coarse.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut seen_classes: HashSet<i32> = HashSet::new();
        let mut top_candidates: Vec<(usize, f32)> = Vec::with_capacity(COARSE_TOP_CLASSES);
        for &(ti, base) in &coarse {
            let cid = self.templates[ti].id;
            if seen_classes.insert(cid) {
                top_candidates.push((ti, base));
                if top_candidates.len() >= COARSE_TOP_CLASSES {
                    break;
                }
            }
        }

        let mut best_id = UNKNOWN;
        let mut best_idx = None;
        let mut best = -1.0f32;
        for (ti, base) in top_candidates {
            let t = &self.templates[ti];
            let mut score = base;
            for dy in -SHIFT..=SHIFT {
                for dx in -SHIFT..=SHIFT {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let patch = core_patch(&cell_rgb, wu, hu, m, dx, dy);
                    let (pm, pn) = mean_norm(&patch);
                    if !appearance_compatible(pm, pn, t.core_mean, t.core_norm) {
                        continue;
                    }
                    let s = ncc(&patch, pm, pn, &t.core, t.core_mean, t.core_norm);
                    if s > score {
                        score = s;
                    }
                }
            }
            if score > best {
                best = score;
                best_id = t.id;
                best_idx = Some(ti);
            }
        }

        if best >= self.config.threshold {
            return (best_id, best, best_idx);
        }

        // 3. Textured but looks like an obstacle / blank sample (e.g. a bevelled stone).
        if let Some((id, diff)) = self.nearest_special(&cell_rgb) {
            if diff < SPECIAL_MAX_DIFF {
                return (id, (1.0 - diff / 255.0).max(0.0), None);
            }
        }

        // Not blank, not a known tile: do NOT pretend it is empty (the solver would route
        // through a real tile). Report UNKNOWN.
        (UNKNOWN, best, None)
    }

    /// Shift-aligned similarity between an RGB buffer (`w x h`) and a specific template.
    fn shift_ncc_with_template(&self, cell_rgb: &[f32], t: &Template) -> f32 {
        let (wu, hu) = (self.config.cell_target_width as usize, self.config.cell_target_height as usize);
        let m = margin_of(wu, hu);
        let mut best = -1.0f32;
        for dy in -SHIFT..=SHIFT {
            for dx in -SHIFT..=SHIFT {
                let patch = core_patch(cell_rgb, wu, hu, m, dx, dy);
                let (pm, pn) = mean_norm(&patch);
                let s = ncc(&patch, pm, pn, &t.core, t.core_mean, t.core_norm);
                if s > best {
                    best = s;
                }
            }
        }
        best
    }

    /// Mean absolute RGB difference (0..255) between two cell crops (resized to matcher size).
    /// Used by the double-frame stability gate to reject tiles undergoing flip/flash animations.
    pub fn cell_mean_abs_diff(&self, a: &RgbaImage, b: &RgbaImage) -> f32 {
        let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
        let va = to_rgb_vec(&DynamicImage::ImageRgba8(a.clone()), w, h);
        let vb = to_rgb_vec(&DynamicImage::ImageRgba8(b.clone()), w, h);
        mean_abs_diff(&va, &vb)
    }

    /// Shift-tolerant colour NCC between two cell crops.
    /// Used by the pair consistency gate to reject pairs where one tile had a cursor/effect.
    pub fn cell_pair_similarity(&self, a: &RgbaImage, b: &RgbaImage) -> f32 {
        let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
        let va = to_rgb_vec(&DynamicImage::ImageRgba8(a.clone()), w, h);
        let vb = to_rgb_vec(&DynamicImage::ImageRgba8(b.clone()), w, h);
        let tb = Template::from_rgb(0, "pair", w, h, vb);
        self.shift_ncc_with_template(&va, &tb)
    }

    /// Record a verified elimination of `(cell1, cell2)` as `tile_id`.
    /// Applies Pair Consistency Gate + Anchor Guardrail + EMA refinement / new sample / LRU replacement.
    /// Persists adapted 45x45 PNGs to `templates_dir` and updates `game_profile.json` when changed.
    pub fn record_match_success(
        &mut self,
        tile_id: i32,
        cell1: &RgbaImage,
        cell2: &RgbaImage,
        max_samples_per_class: usize,
        profile_path: &Path,
        templates_dir: &Path,
    ) -> Option<String> {
        if tile_id <= 0 {
            return None;
        }
        let max_samples = max_samples_per_class.clamp(1, 5);
        self.use_seq += 1;
        let seq = self.use_seq;

        // Gate 3: Pair Consistency Check (both pre-click crops must agree closely)
        let pair_sim = self.cell_pair_similarity(cell1, cell2);
        if pair_sim < ADAPT_PAIR_MIN_SIM {
            return None;
        }

        let (w, h) = (self.config.cell_target_width, self.config.cell_target_height);
        let rgb1 = to_rgb_vec(&DynamicImage::ImageRgba8(cell1.clone()), w, h);
        let rgb2 = to_rgb_vec(&DynamicImage::ImageRgba8(cell2.clone()), w, h);
        let avg_rgb: Vec<f32> = rgb1.iter().zip(&rgb2).map(|(a, b)| 0.5 * (a + b)).collect();

        // Gate 4: Anchor Guardrail (must remain reasonably close to an original anchor of this class)
        let anchor_best = self
            .templates
            .iter()
            .filter(|t| t.id == tile_id && t.is_anchor)
            .map(|t| self.shift_ncc_with_template(&avg_rgb, t))
            .fold(-1.0f32, f32::max);
        if anchor_best < ADAPT_ANCHOR_MIN_SIM {
            return None;
        }

        // Find best matching existing sample of this class and update hit stats
        let class_indices: Vec<usize> = self
            .templates
            .iter()
            .enumerate()
            .filter(|(_, t)| t.id == tile_id)
            .map(|(i, _)| i)
            .collect();
        if class_indices.is_empty() {
            return None;
        }
        let mut best_idx = class_indices[0];
        let mut best_sim = -1.0f32;
        for &i in &class_indices {
            let s = self.shift_ncc_with_template(&avg_rgb, &self.templates[i]);
            if s > best_sim {
                best_sim = s;
                best_idx = i;
            }
        }
        self.templates[best_idx].hits = self.templates[best_idx].hits.saturating_add(1);
        self.templates[best_idx].last_used_seq = seq;

        if max_samples <= 1 {
            return None;
        }

        // Case A: Close to an existing adapted sample -> gentle in-place EMA refinement
        if best_sim >= ADAPT_NEW_MAX_SIM
            && best_sim < ADAPT_EMA_MAX_SIM
            && !self.templates[best_idx].is_anchor
        {
            let blended: Vec<f32> = self.templates[best_idx]
                .rgb
                .iter()
                .zip(&avg_rgb)
                .map(|(old, new)| old * (1.0 - ADAPT_EMA_ALPHA) + new * ADAPT_EMA_ALPHA)
                .collect();
            self.templates[best_idx].update_rgb(blended);
            if let Some(path) = self.templates[best_idx].file_path.clone() {
                let _ = save_rgb_as_45_png(&self.templates[best_idx].rgb, w, h, &path);
            }
            return Some(format!(
                "[Adapt] 微調類別 #{tile_id} 適應樣本 {}（相似度 {:.2}）",
                self.templates[best_idx].name, best_sim
            ));
        }

        // Case B: Distinct new environment variant -> add new sample or LRU-replace worst adapted sample
        if best_sim < ADAPT_NEW_MAX_SIM {
            let _ = std::fs::create_dir_all(templates_dir);
            if class_indices.len() < max_samples {
                // Find first unused adapt slot number
                let mut slot = 1usize;
                loop {
                    let cand_name = format!("{tile_id}_adapt_{slot}");
                    if !self.templates.iter().any(|t| t.name == cand_name) {
                        break;
                    }
                    slot += 1;
                }
                let name = format!("{tile_id}_adapt_{slot}");
                let file_path = templates_dir.join(format!("{name}.png"));
                let _ = save_pair_avg_45_png(cell1, cell2, &file_path);

                let mut t = Template::from_rgb(tile_id, &name, w, h, avg_rgb);
                t.is_anchor = false;
                t.file_path = Some(file_path.clone());
                t.hits = 1;
                t.last_used_seq = seq;
                self.templates.push(t);
                let _ = sync_adapted_file_in_profile(profile_path, tile_id, &file_path, true);
                return Some(format!(
                    "[Adapt] 類別 #{tile_id} 新增環境樣本 {name}.png（原相似度 {:.2}，現有 {}/{max_samples} 張）",
                    best_sim,
                    class_indices.len() + 1
                ));
            } else {
                // Full: replace the worst non-anchor sample (highest misses, then oldest LRU)
                let victim = class_indices
                    .iter()
                    .copied()
                    .filter(|&i| !self.templates[i].is_anchor)
                    .max_by_key(|&i| {
                        let t = &self.templates[i];
                        (t.misses, u64::MAX - t.last_used_seq)
                    });
                if let Some(vi) = victim {
                    let vname = self.templates[vi].name.clone();
                    if let Some(path) = self.templates[vi].file_path.clone() {
                        let _ = save_pair_avg_45_png(cell1, cell2, &path);
                    }
                    self.templates[vi].update_rgb(avg_rgb);
                    self.templates[vi].hits = 1;
                    self.templates[vi].misses = 0;
                    self.templates[vi].last_used_seq = seq;
                    return Some(format!(
                        "[Adapt] 類別 #{tile_id} 已達上限({max_samples})，汰換並更新樣本 {vname}.png（原相似度 {:.2}）",
                        best_sim
                    ));
                }
            }
        }
        None
    }

    /// Record a verification failure for a pair matched by `tpl_idx`.
    /// Never touches original anchor templates; auto-prunes bad adapted samples.
    pub fn record_match_failure(
        &mut self,
        tile_id: i32,
        tpl_idx: Option<usize>,
        profile_path: &Path,
    ) -> Option<String> {
        let idx = tpl_idx?;
        if idx >= self.templates.len() {
            return None;
        }
        let t = &mut self.templates[idx];
        if t.id != tile_id || t.is_anchor {
            return None;
        }
        t.misses = t.misses.saturating_add(1);
        if t.misses >= 2 && t.misses > t.hits {
            let removed = self.templates.remove(idx);
            if let Some(path) = &removed.file_path {
                let _ = std::fs::remove_file(path);
                let _ = sync_adapted_file_in_profile(profile_path, tile_id, path, false);
            }
            return Some(format!(
                "[Adapt] 樣本 {} 驗證失敗過多（misses={}, hits={}），已自動剔除",
                removed.name, removed.misses, removed.hits
            ));
        }
        None
    }

    /// Extract a single `(row, col)` cell crop from a captured board ROI image.
    pub fn crop_board_cell(
        board_img: &RgbaImage,
        rows: usize,
        cols: usize,
        row: usize,
        col: usize,
    ) -> Option<RgbaImage> {
        if rows == 0 || cols == 0 || row >= rows || col >= cols {
            return None;
        }
        let (w, h) = board_img.dimensions();
        let cell_w_f = w as f64 / cols as f64;
        let cell_h_f = h as f64 / rows as f64;
        let x = (col as f64 * cell_w_f).round() as u32;
        let y = (row as f64 * cell_h_f).round() as u32;
        let next_x = ((col + 1) as f64 * cell_w_f).round() as u32;
        let next_y = ((row + 1) as f64 * cell_h_f).round() as u32;
        let cur_w = next_x.saturating_sub(x).min(w.saturating_sub(x));
        let cur_h = next_y.saturating_sub(y).min(h.saturating_sub(y));
        if cur_w == 0 || cur_h == 0 {
            return None;
        }
        Some(image::imageops::crop_imm(board_img, x, y, cur_w, cur_h).to_image())
    }

    /// Converts a board image into a Board matrix by slicing into cells and matching
    pub fn match_board_image(
        &self,
        board_img: &RgbaImage,
        rows: usize,
        cols: usize,
    ) -> Result<Board> {
        let (w, h) = board_img.dimensions();
        if rows == 0 || cols == 0 {
            bail!("Invalid grid dimensions: rows={}, cols={}", rows, cols);
        }

        let cell_w_f = w as f64 / cols as f64;
        let cell_h_f = h as f64 / rows as f64;

        if cell_w_f < 1.0 || cell_h_f < 1.0 {
            bail!("Board dimensions too small for grid size {}x{}", rows, cols);
        }

        let mut board = Board::new(rows, cols);

        for r in 0..rows {
            for c in 0..cols {
                let x = (c as f64 * cell_w_f).round() as u32;
                let y = (r as f64 * cell_h_f).round() as u32;
                let next_x = ((c + 1) as f64 * cell_w_f).round() as u32;
                let next_y = ((r + 1) as f64 * cell_h_f).round() as u32;

                let cur_w = (next_x - x).min(w.saturating_sub(x));
                let cur_h = (next_y - y).min(h.saturating_sub(y));

                if cur_w == 0 || cur_h == 0 {
                    continue;
                }

                let sub_view = image::imageops::crop_imm(board_img, x, y, cur_w, cur_h);
                let dyn_cell = DynamicImage::ImageRgba8(sub_view.to_image());

                let (id, _conf) = self.match_cell(&dyn_cell);
                board.set(r as i32, c as i32, id);
            }
        }

        Ok(board)
    }
}

fn save_rgb_as_45_png(rgb: &[f32], w: u32, h: u32, path: &Path) -> Result<()> {
    let raw: Vec<u8> = rgb.iter().map(|&v| v.round().clamp(0.0, 255.0) as u8).collect();
    let img = RgbImage::from_raw(w, h, raw)
        .ok_or_else(|| anyhow::anyhow!("invalid rgb buffer"))?;
    let resized = DynamicImage::ImageRgb8(img).resize_exact(45, 45, FilterType::Triangle);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    resized.save(path)?;
    Ok(())
}

fn save_pair_avg_45_png(a: &RgbaImage, b: &RgbaImage, path: &Path) -> Result<()> {
    let ra = DynamicImage::ImageRgba8(a.clone())
        .resize_exact(45, 45, FilterType::Triangle)
        .to_rgb8();
    let rb = DynamicImage::ImageRgba8(b.clone())
        .resize_exact(45, 45, FilterType::Triangle)
        .to_rgb8();
    let raw: Vec<u8> = ra
        .as_raw()
        .iter()
        .zip(rb.as_raw())
        .map(|(&x, &y)| ((x as u16 + y as u16) / 2) as u8)
        .collect();
    let out = RgbImage::from_raw(45, 45, raw)
        .ok_or_else(|| anyhow::anyhow!("invalid pair avg buffer"))?;
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    out.save(path)?;
    Ok(())
}

/// Add or remove an adapted sample file inside `game_profile.json`'s `tile_mapping[id].files`.
fn sync_adapted_file_in_profile(
    profile_path: &Path,
    tile_id: i32,
    sample_path: &Path,
    add: bool,
) -> Result<()> {
    if !profile_path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read_to_string(profile_path)?;
    let mut prof: serde_json::Value = serde_json::from_str(&raw)?;
    let pdir = std::fs::canonicalize(profile_path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let rel_str = if let (Some(pd), Ok(abs_s)) = (&pdir, std::fs::canonicalize(sample_path)) {
        abs_s
            .strip_prefix(pd)
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| sample_path.to_string_lossy().replace('\\', "/"))
    } else {
        sample_path.to_string_lossy().replace('\\', "/")
    };
    let target_name = sample_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let Some(arr) = prof["tile_mapping"].as_array_mut() else {
        return Ok(());
    };
    for item in arr.iter_mut() {
        if item["id"].as_i64() == Some(tile_id as i64)
            && item["type"].as_str() == Some("matchable")
        {
            let primary = item["file"].as_str().unwrap_or("").to_string();
            let mut files: Vec<String> = match item["files"].as_array() {
                Some(a) => a
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect(),
                None => {
                    if primary.is_empty() {
                        Vec::new()
                    } else {
                        vec![primary.clone()]
                    }
                }
            };
            if add {
                let exists = files.iter().any(|f| {
                    Path::new(f)
                        .file_name()
                        .and_then(|s| s.to_str())
                        == Some(target_name)
                });
                if !exists {
                    files.push(rel_str);
                }
            } else {
                files.retain(|f| {
                    Path::new(f)
                        .file_name()
                        .and_then(|s| s.to_str())
                        != Some(target_name)
                });
            }
            if files.len() > 1 {
                item["files"] = serde_json::json!(files);
            } else if let Some(obj) = item.as_object_mut() {
                obj.remove("files");
            }
            break;
        }
    }
    std::fs::write(profile_path, serde_json::to_string_pretty(&prof)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    #[test]
    fn test_template_exact_ncc_match() {
        let mut tmpl_img = GrayImage::new(16, 16);
        for x in 0..16 {
            for y in 0..16 {
                let val = if (x + y) % 2 == 0 { 200u8 } else { 50u8 };
                tmpl_img.put_pixel(x, y, Luma([val]));
            }
        }

        let mut matcher = Matcher::new(MatcherConfig {
            threshold: 0.8,
            cell_target_width: 16,
            cell_target_height: 16,
            ..Default::default()
        });

        matcher.add_template(42, "tile_42", &DynamicImage::ImageLuma8(tmpl_img.clone()));

        // Match against exact same image
        let (id, ncc) = matcher.match_cell(&DynamicImage::ImageLuma8(tmpl_img));
        assert_eq!(id, 42);
        assert!((ncc - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_empty_variance_detection() {
        // Flat gray image (empty cell)
        let flat_img = GrayImage::from_pixel(16, 16, Luma([128u8]));

        let mut matcher = Matcher::new(MatcherConfig {
            threshold: 0.8,
            empty_variance_threshold: 5.0,
            cell_target_width: 16,
            cell_target_height: 16,
        });

        // Add dummy template with pattern
        let mut pat_img = GrayImage::new(16, 16);
        for i in 0..16 {
            pat_img.put_pixel(i, i, Luma([255]));
        }
        matcher.add_template(1, "pattern", &DynamicImage::ImageLuma8(pat_img));

        let (id, _) = matcher.match_cell(&DynamicImage::ImageLuma8(flat_img));
        assert_eq!(id, EMPTY);
    }

    fn stripes_img(vertical: bool) -> GrayImage {
        let mut im = GrayImage::new(16, 16);
        for y in 0..16 {
            for x in 0..16 {
                let on = if vertical { x % 2 == 0 } else { y % 2 == 0 };
                im.put_pixel(x, y, Luma([if on { 230 } else { 20 }]));
            }
        }
        im
    }

    #[test]
    fn test_profile_mapping_merged_and_obstacle_samples() {
        let dir = std::env::temp_dir().join(format!("llk_matcher_map_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let v = stripes_img(true);
        let h = stripes_img(false);
        let mut diag = GrayImage::new(16, 16);
        for i in 0..16 {
            for j in 0..16 {
                diag.put_pixel(i, j, Luma([if (i + j) % 5 < 2 { 240 } else { 30 }]));
            }
        }
        v.save(dir.join("1.png")).unwrap();
        h.save(dir.join("2.png")).unwrap(); // merged into class 1
        diag.save(dir.join("3.png")).unwrap(); // textured obstacle class
        let entries: Vec<TileEntry> = serde_json::from_str(
            r#"[{"id":1,"type":"matchable","file":"1.png","files":["1.png","2.png"],"merged_from":[2]},
                {"id":3,"type":"obstacle","file":"3.png"},
                {"id":9,"type":"matchable","file":"missing.png"}]"#,
        )
        .unwrap();

        let mut m = Matcher::new(MatcherConfig {
            threshold: 0.8,
            empty_variance_threshold: 5.0,
            cell_target_width: 16,
            cell_target_height: 16,
        });
        let n = m.load_templates_from_profile(&entries, Path::new("."), &dir);
        assert_eq!(n, 3, "two samples of class 1 + one obstacle sample; the missing file is skipped");

        let id_of = |im: &GrayImage| m.match_cell(&DynamicImage::ImageLuma8(im.clone())).0;
        assert_eq!(id_of(&v), 1);
        assert_eq!(id_of(&h), 1, "the merged sample is recognised as class 1, not as its own tile");
        assert_eq!(id_of(&diag), OBSTACLE, "an obstacle class is an obstacle, never a tile");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_unrecognised_cell_is_unknown_not_empty() {
        let mut matcher = Matcher::new(MatcherConfig {
            threshold: 0.8,
            empty_variance_threshold: 5.0,
            cell_target_width: 16,
            cell_target_height: 16,
        });
        let mut diag = GrayImage::new(16, 16);
        for i in 0..16 {
            diag.put_pixel(i, i, Luma([255]));
        }
        matcher.add_template(1, "diag", &DynamicImage::ImageLuma8(diag));

        // Textured cell that looks nothing like the template (vertical stripes)
        let mut stripes = GrayImage::new(16, 16);
        for y in 0..16 {
            for x in (0..16).step_by(2) {
                stripes.put_pixel(x, y, Luma([255]));
            }
        }
        let (id, _) = matcher.match_cell(&DynamicImage::ImageLuma8(stripes));
        assert_eq!(id, UNKNOWN);
    }

    #[test]
    fn test_adaptive_samples_cap_and_prune() {
        let dir = std::env::temp_dir().join("llk_adapt_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let prof_path = dir.join("game_profile.json");
        let tmpl_dir = dir.join("templates");
        std::fs::create_dir_all(&tmpl_dir).unwrap();

        // Build a synthetic anchor tile (32x32)
        let make_tile = |noise: i32, tint: i32| -> RgbaImage {
            let mut im = RgbaImage::new(32, 32);
            for y in 0..32 {
                for x in 0..32 {
                    let in_box = (x >= 8 && x < 24 && y >= 8 && y < 24) as i32;
                    let diag = ((x as i32 - y as i32).abs() <= 3) as i32;
                    let r = (40 + in_box * 150 + diag * 40 + tint).clamp(0, 255) as u8;
                    let g = (40 + in_box * 60 + ((x as i32 * noise) % 35)).clamp(0, 255) as u8;
                    let b = (200 - in_box * 140 + ((y as i32 * noise) % 35)).clamp(0, 255) as u8;
                    im.put_pixel(x, y, image::Rgba([r, g, b, 255]));
                }
            }
            im
        };

        let anchor = make_tile(0, 0);
        let anchor_file = tmpl_dir.join("1.png");
        anchor.save(&anchor_file).unwrap();
        std::fs::write(
            &prof_path,
            serde_json::json!({
                "name": "test",
                "board": {"rows": 2, "cols": 2, "roi": {"x": 0, "y": 0, "width": 64, "height": 64}},
                "matcher": {"threshold": 0.70, "template_dir": "templates", "auto_adapt": true, "max_samples_per_class": 3},
                "tile_mapping": [{"id": 1, "type": "matchable", "file": "templates/1.png"}]
            })
            .to_string(),
        )
        .unwrap();

        let mut matcher = Matcher::new(MatcherConfig {
            threshold: 0.70,
            ..Default::default()
        });
        matcher.add_template_with_meta(
            1,
            "1",
            &DynamicImage::ImageRgba8(anchor.clone()),
            true,
            Some(anchor_file),
        );

        // Variant with noticeable environment shift (similarity between 0.60 and 0.90)
        let variant = make_tile(17, -45);
        // Gate 3 rejects mismatched pair (anchor vs completely flat/different)
        let bad_other = RgbaImage::from_pixel(32, 32, image::Rgba([10, 240, 10, 255]));
        assert!(matcher
            .record_match_success(1, &variant, &bad_other, 3, &prof_path, &tmpl_dir)
            .is_none());

        // Matching pair of variant -> should add an adapted sample (count becomes 2)
        let sim_to_anchor = matcher.cell_pair_similarity(&anchor, &variant);
        if (ADAPT_ANCHOR_MIN_SIM..ADAPT_NEW_MAX_SIM).contains(&sim_to_anchor) {
            let msg = matcher.record_match_success(1, &variant, &variant, 3, &prof_path, &tmpl_dir);
            assert!(msg.is_some());
            assert_eq!(matcher.templates.iter().filter(|t| t.id == 1).count(), 2);

            // Auto-prune bad adapted sample after 2 misses (misses > hits)
            let adapt_idx = matcher.templates.iter().position(|t| !t.is_anchor).unwrap();
            assert!(matcher.record_match_failure(1, Some(adapt_idx), &prof_path).is_none());
            assert!(matcher.record_match_failure(1, Some(adapt_idx), &prof_path).is_some());
            assert_eq!(matcher.templates.iter().filter(|t| t.id == 1).count(), 1);
            // Anchor is never pruned
            assert!(matcher.record_match_failure(1, Some(0), &prof_path).is_none());
            assert!(matcher.record_match_failure(1, Some(0), &prof_path).is_none());
            assert_eq!(matcher.templates.iter().filter(|t| t.id == 1).count(), 1);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dark_low_contrast_background_not_matched_as_tile() {
        let mut matcher = Matcher::new(MatcherConfig::default());
        // Bright, high-contrast tile template (id = 7)
        let mut tile = RgbaImage::new(32, 32);
        // Dark, low-contrast textured background with the exact same spatial gradient
        // (would score NCC = 1.0 without brightness/contrast guardrails!)
        let mut bg = RgbaImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                let v = if x < 16 { 240u8 } else { 80u8 };
                let g = if y < 16 { 220u8 } else { 100u8 };
                tile.put_pixel(x, y, image::Rgba([v, g, 180, 255]));

                // Dark background texture with the exact same spatial pattern (colour_std ~27 > 15,
                // so it is not flat EMPTY, and pure NCC would be ~1.0 without appearance checks)
                let bv = if x < 16 { 95u8 } else { 25u8 };
                let bgv = if y < 16 { 85u8 } else { 25u8 };
                let bb = if x < 16 { 55u8 } else { 25u8 };
                bg.put_pixel(x, y, image::Rgba([bv, bgv, bb, 255]));
            }
        }
        matcher.add_template(7, "7", &DynamicImage::ImageRgba8(tile));

        let (id, _) = matcher.match_cell(&DynamicImage::ImageRgba8(bg));
        assert_eq!(id, UNKNOWN, "dark low-contrast background must not match bright tile #7");
    }
}
