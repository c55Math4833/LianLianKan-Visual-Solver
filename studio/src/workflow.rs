//! High-level Studio workflows for the native GUI (no CLI prompts, no HTML/HTTP server).

use crate::augment::{self, load_library, prep, resolve, Summary};
use crate::calibrate::{
    estimate_adaptive_grid, fit_known_grid, refine_board_roi, slice_cells,
    snap_roi_within_half_cell, Roi,
};
use crate::capture::{self, Monitor};
use crate::cluster::{agglomerative, cluster_tiles, similarity, Linkage, Prepared};
use crate::export::png_bytes;
use crate::features::{classify_cells, CellType};
use crate::imgproc::{resize, resize_area, Image};
use crate::select::{self, Placement};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellKind {
    Empty,
    Obstacle,
    Matchable,
}

#[derive(Debug, Clone)]
pub struct EditorCell {
    pub row: usize,
    pub col: usize,
    pub orig_kind: CellKind,
    pub orig_id: i64,
    pub kind: CellKind,
    pub id: i64,
    pub edited: bool,
    pub image: Image,
}

#[derive(Debug, Clone)]
pub struct EditorTemplate {
    pub id: i64,
    pub file: String,
    pub image: Image, // 45x45 RGB
    pub is_obstacle: bool,
    pub merged_into: Option<i64>,
    pub is_new: bool,
    /// Online-adapted environment sample files (`*_adapt_*.png`) preserved across GUI saves.
    pub extra_adapted_files: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct SavedBoard {
    pub id: String,
    pub label: String,
    pub rows: usize,
    pub cols: usize,
    pub augment_mode: bool,
    pub cells: Vec<EditorCell>,
    pub board_image: Image,
}

#[derive(Debug, Clone)]
pub struct BoardEditorData {
    pub rows: usize,
    pub cols: usize,
    pub roi: Roi,
    pub augment_mode: bool,
    pub cells: Vec<EditorCell>,
    pub board_image: Option<Image>,
    pub templates: Vec<EditorTemplate>,
    pub generic_obstacle: Option<Image>,
    pub profile_json: Value,
}

#[derive(Debug, Clone)]
pub struct ReaimResult {
    pub old_roi: Roi,
    pub new_roi: Roi,
    pub old_rows: usize,
    pub old_cols: usize,
    pub new_rows: usize,
    pub new_cols: usize,
    pub confidence: f64,
    pub fx: f64,
    pub fy: f64,
    pub rescaled_count: usize,
    pub tiles: usize,
    pub known: usize,
    pub avg_sim: f64,
    pub updated_ids: Vec<i64>,
    pub editor_data: BoardEditorData,
}

impl BoardEditorData {
    /// Follow merge chains to find the root class id.
    pub fn root_of(&self, id: i64) -> i64 {
        let mut cur = id;
        for _ in 0..32 {
            match self.templates.iter().find(|t| t.id == cur).and_then(|t| t.merged_into) {
                Some(next) if next != cur => cur = next,
                _ => break,
            }
        }
        cur
    }

    pub fn is_obstacle_class(&self, id: i64) -> bool {
        let root = self.root_of(id);
        self.templates.iter().find(|t| t.id == root).map(|t| t.is_obstacle).unwrap_or(false)
    }

    /// Effective (kind, resolved_id) of a cell considering class merges & obstacle flags.
    pub fn effective_cell(&self, cell: &EditorCell) -> (CellKind, i64) {
        match cell.kind {
            CellKind::Empty => (CellKind::Empty, 0),
            CellKind::Obstacle => (CellKind::Obstacle, -1),
            CellKind::Matchable => {
                let root = self.root_of(cell.id);
                if self.is_obstacle_class(root) {
                    (CellKind::Obstacle, -1)
                } else {
                    (CellKind::Matchable, root)
                }
            }
        }
    }

    /// Count of each resolved matchable class id on the current board.
    pub fn class_counts(&self) -> BTreeMap<i64, usize> {
        let mut counts = BTreeMap::new();
        for c in &self.cells {
            let (k, id) = self.effective_cell(c);
            if k == CellKind::Matchable && id > 0 {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        counts
    }

    pub fn parity_ok(&self) -> bool {
        if self.cells.is_empty() {
            return true;
        }
        self.class_counts().values().all(|&n| n % 2 == 0)
    }

    pub fn next_template_id(&self) -> i64 {
        self.templates.iter().map(|t| t.id).max().unwrap_or(0) + 1
    }
}

fn relative_template_dir(templates: &Path, profile: &Path) -> String {
    let abs = |p: &Path| std::fs::canonicalize(p).ok();
    let pdir = profile.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    if let (Some(t), Some(p)) = (abs(templates), abs(pdir)) {
        if let Ok(rel) = t.strip_prefix(&p) {
            let s = rel.to_string_lossy().replace('\\', "/");
            return if s.is_empty() { ".".into() } else { s };
        }
    }
    templates.to_string_lossy().replace('\\', "/")
}

fn save_png(path: &Path, img: &Image) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, png_bytes(img))?;
    Ok(())
}

fn load_png(path: &Path) -> Option<Image> {
    image::open(path).ok().map(|i| Image::from_rgb(&i.to_rgb8()))
}

/// Capture the chosen monitor and open the borderless ROI selector.
/// Returns `Ok(Some((full_screen_image, rough_roi_in_monitor_coords)))` or `Ok(None)` if cancelled.
pub fn select_roi_on_monitor(mon: &Monitor, initial: Option<Roi>) -> Result<Option<(Image, Roi)>> {
    select_roi_on_monitor_with_grid(mon, initial, None)
}

pub fn select_roi_on_monitor_with_grid(
    mon: &Monitor,
    initial: Option<Roi>,
    grid: Option<(usize, usize)>,
) -> Result<Option<(Image, Roi)>> {
    let screen = capture::capture_rect(mon.x, mon.y, mon.w, mon.h)?;
    let place = Placement {
        at: Some((mon.x as isize, mon.y as isize)),
        size: (mon.w as usize, mon.h as usize),
        borderless: true,
    };
    let title = "LianLianKan ROI 框選 — 拖曳框選棋盤，Enter 確認，Esc 取消";
    let roi = select::select_roi_with_grid(&screen, title, &place, initial, grid)?
        .filter(|r| r.w > 20 && r.h > 20);
    Ok(roi.map(|r| (screen, r)))
}

/// Capture the chosen monitor and open the interactive grid ROI selector (`W/S` rows, `A/D` cols).
pub fn select_roi_on_monitor_interactive(
    mon: &Monitor,
    initial: Option<Roi>,
    initial_grid: (usize, usize),
) -> Result<Option<(Image, Roi, (usize, usize))>> {
    let screen = capture::capture_rect(mon.x, mon.y, mon.w, mon.h)?;
    let place = Placement {
        at: Some((mon.x as isize, mon.y as isize)),
        size: (mon.w as usize, mon.h as usize),
        borderless: true,
    };
    let title = "LianLianKan 精準框選 — 拖曳框選棋盤，W/S 調列、A/D 調欄、方向鍵微調，Enter 確認";
    let res = select::select_roi_interactive_grid(&screen, title, &place, initial, initial_grid)?
        .filter(|(r, _)| r.w > 20 && r.h > 20);
    Ok(res.map(|(r, g)| (screen, r, g)))
}

/// Remove existing modeling artifacts: profile JSON, templates directory, and `.llk_boards/` cache.
pub fn clear_modeling_data(profile_path: &Path, templates_dir: &Path) -> Result<()> {
    if profile_path.is_file() {
        std::fs::remove_file(profile_path)
            .with_context(|| format!("無法刪除設定檔 {:?}", profile_path))?;
    }
    if templates_dir.is_dir() {
        std::fs::remove_dir_all(templates_dir)
            .with_context(|| format!("無法刪除模板資料夾 {:?}", templates_dir))?;
    }
    let boards_dir = boards_cache_dir(profile_path);
    if boards_dir.is_dir() {
        std::fs::remove_dir_all(&boards_dir)
            .with_context(|| format!("無法刪除盤面紀錄 {:?}", boards_dir))?;
    }
    Ok(())
}

/// Open an image file and let the user drag-select the board ROI.
pub fn select_roi_on_image(path: &Path) -> Result<Option<(Image, Roi)>> {
    let img = Image::from_rgb(
        &image::open(path)
            .with_context(|| format!("無法讀取圖片 {:?}", path))?
            .to_rgb8(),
    );
    let mons = capture::monitors();
    let (mw, mh) = mons.first().map(|m| (m.w as f64, m.h as f64)).unwrap_or((1280.0, 720.0));
    let sc = (mw * 0.85 / img.w as f64).min(mh * 0.85 / img.h as f64).min(1.0);
    let size = (
        ((img.w as f64 * sc) as usize).max(200),
        ((img.h as f64 * sc) as usize).max(200),
    );
    let place = Placement { at: None, size, borderless: false };
    let title = "LianLianKan 圖片框選 — 拖曳框選棋盤，Enter 確認，Esc 取消";
    let roi = select::select_roi(&img, title, &place, None)?.filter(|r| r.w > 20 && r.h > 20);
    Ok(roi.map(|r| (img, r)))
}

/// Snap rough ROI to board lattice, crop, analyze grid/cells/clusters, save profile & templates,
/// and return structured data for the GUI editor.
pub fn analyze_rough_roi_and_save(
    full_img: &Image,
    rough_roi: Roi,
    screen_offset: (i64, i64),
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<BoardEditorData> {
    let local_roi = refine_board_roi(full_img, rough_roi);
    let board = full_img.crop(
        local_roi.x as usize,
        local_roi.y as usize,
        local_roi.w as usize,
        local_roi.h as usize,
    );
    let profile_roi = Roi {
        x: screen_offset.0 + local_roi.x,
        y: screen_offset.1 + local_roi.y,
        w: local_roi.w,
        h: local_roi.h,
    };
    analyze_board_and_save(&board, profile_roi, profile_path, templates_dir)
}

/// Assisted manual modeling: gently snaps the user's ROI strictly within `±0.5 cell` for the
/// chosen `(rows, cols)`, crops, slices, clusters, and saves the profile.
pub fn analyze_manual_roi_and_save(
    full_img: &Image,
    user_roi: Roi,
    rows: usize,
    cols: usize,
    screen_offset: (i64, i64),
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<BoardEditorData> {
    let local_roi = snap_roi_within_half_cell(full_img, user_roi, rows, cols);
    let board = full_img.crop(
        local_roi.x as usize,
        local_roi.y as usize,
        local_roi.w as usize,
        local_roi.h as usize,
    );
    let profile_roi = Roi {
        x: screen_offset.0 + local_roi.x,
        y: screen_offset.1 + local_roi.y,
        w: local_roi.w,
        h: local_roi.h,
    };
    analyze_board_with_grid_and_save(&board, profile_roi, rows, cols, profile_path, templates_dir)
}

/// Analyze an already-cropped board image using automatic grid estimation, write
/// `game_profile.json` + `templates/*.png`, and return `BoardEditorData`.
pub fn analyze_board_and_save(
    board: &Image,
    profile_roi: Roi,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<BoardEditorData> {
    let grid = estimate_adaptive_grid(board);
    analyze_board_with_grid_and_save(
        board,
        profile_roi,
        grid.rows,
        grid.cols,
        profile_path,
        templates_dir,
    )
}

/// Analyze an already-cropped board image with explicit `(rows, cols)`, write
/// `game_profile.json` + `templates/*.png`, and return `BoardEditorData`.
pub fn analyze_board_with_grid_and_save(
    board: &Image,
    profile_roi: Roi,
    rows: usize,
    cols: usize,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<BoardEditorData> {
    let rows = rows.max(1);
    let cols = cols.max(1);
    let cell_w = board.w as f64 / cols as f64;
    let cell_h = board.h as f64 / rows as f64;
    let board_roi = Roi { x: 0, y: 0, w: board.w as i64, h: board.h as i64 };
    let classified = classify_cells(slice_cells(board, board_roi, rows, cols));
    let tile_indices: Vec<usize> = (0..classified.len())
        .filter(|&i| classified[i].ty == CellType::Matchable)
        .collect();
    let tile_images: Vec<&Image> = tile_indices.iter().map(|&i| &classified[i].cell.image).collect();
    let (clusters, _parity_ok) = cluster_tiles(&tile_images);

    let mut ids = vec![0i64; classified.len()];
    for cl in &clusters {
        for &m in &cl.members {
            ids[tile_indices[m]] = cl.id as i64;
        }
    }

    let cells: Vec<EditorCell> = classified
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (kind, id) = match c.ty {
                CellType::Matchable => (CellKind::Matchable, ids[i]),
                CellType::Obstacle => (CellKind::Obstacle, -1),
                CellType::Empty | CellType::Flat => (CellKind::Empty, 0),
            };
            EditorCell {
                row: c.cell.row,
                col: c.cell.col,
                orig_kind: kind,
                orig_id: id,
                kind,
                id,
                edited: false,
                image: c.cell.image.clone(),
            }
        })
        .collect();

    std::fs::create_dir_all(templates_dir)?;
    let norm = |p: PathBuf| p.to_string_lossy().replace('\\', "/");

    let mut tile_mapping = Vec::new();
    if let Some(c) = cells.iter().find(|c| c.kind == CellKind::Empty) {
        let empty_sample = resize(&c.image, 45, 45);
        let empty_file = norm(templates_dir.join("empty.png"));
        save_png(Path::new(&empty_file), &empty_sample)?;
        tile_mapping.push(json!({"id": 0, "type": "empty", "file": empty_file}));
    }
    let obstacle_sample = cells.iter().find(|c| c.kind == CellKind::Obstacle).map(|c| {
        let img = resize(&c.image, 45, 45);
        let obstacle_file = norm(templates_dir.join("obstacle.png"));
        let _ = save_png(Path::new(&obstacle_file), &img);
        tile_mapping.push(json!({"id": -1, "type": "obstacle", "file": obstacle_file}));
        img
    });
    let mut templates = Vec::new();
    for cl in &clusters {
        let img = resize(tile_images[cl.medoid], 45, 45);
        let file = norm(templates_dir.join(format!("{}.png", cl.id)));
        save_png(Path::new(&file), &img)?;
        tile_mapping.push(json!({"id": cl.id, "type": "matchable", "file": file}));
        templates.push(EditorTemplate {
            id: cl.id as i64,
            file,
            image: img,
            is_obstacle: false,
            merged_into: None,
            is_new: false,
            extra_adapted_files: Vec::new(),
        });
    }

    let r2 = |v: f64| (v * 100.0).round() / 100.0;
    let profile_json = json!({
        "name": "LianLianKan Studio Profile",
        "version": "1.0",
        "board": {
            "rows": rows,
            "cols": cols,
            "roi": {"x": profile_roi.x, "y": profile_roi.y, "width": profile_roi.w, "height": profile_roi.h},
            "cell_size": {"w": r2(cell_w), "h": r2(cell_h)},
            "offset": {"x": profile_roi.x, "y": profile_roi.y}
        },
        "matcher": {
            "threshold": 0.75,
            "empty_variance_threshold": 15.0,
            "template_dir": relative_template_dir(templates_dir, profile_path),
            "auto_adapt": true,
            "max_samples_per_class": 3
        },
        "rules": {"allow_outer_path": true, "ignore_obstacles_when_stuck": true},
        "timing": {"click_interval_ms": 35, "animation_delay_ms": 160, "verify_timeout_ms": 600},
        "tile_mapping": tile_mapping
    });
    std::fs::write(profile_path, serde_json::to_string_pretty(&profile_json)?)?;

    Ok(BoardEditorData {
        rows,
        cols,
        roi: profile_roi,
        augment_mode: false,
        cells,
        board_image: Some(board.clone()),
        templates,
        generic_obstacle: obstacle_sample,
        profile_json,
    })
}

/// Load an existing `game_profile.json` and its templates for editing (without board cells).
pub fn load_profile_for_editor(profile_path: &Path, templates_dir: &Path) -> Result<BoardEditorData> {
    let profile_json: Value = serde_json::from_str(
        &std::fs::read_to_string(profile_path)
            .with_context(|| format!("無法讀取設定檔 {:?}", profile_path))?,
    )
    .with_context(|| format!("{:?} 不是有效的 JSON", profile_path))?;

    let pdir = profile_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let tdir = {
        let rel = profile_json["matcher"]["template_dir"].as_str().unwrap_or("templates");
        let cand = pdir.join(rel);
        if cand.is_dir() { cand } else { templates_dir.to_path_buf() }
    };

    let rows = profile_json["board"]["rows"].as_u64().unwrap_or(0) as usize;
    let cols = profile_json["board"]["cols"].as_u64().unwrap_or(0) as usize;
    let roi = Roi {
        x: profile_json["board"]["roi"]["x"].as_i64().unwrap_or(0),
        y: profile_json["board"]["roi"]["y"].as_i64().unwrap_or(0),
        w: profile_json["board"]["roi"]["width"]
            .as_i64()
            .or_else(|| profile_json["board"]["roi"]["w"].as_i64())
            .unwrap_or(0),
        h: profile_json["board"]["roi"]["height"]
            .as_i64()
            .or_else(|| profile_json["board"]["roi"]["h"].as_i64())
            .unwrap_or(0),
    };

    let mut generic_obstacle = None;
    let mut templates = Vec::new();
    for item in profile_json["tile_mapping"].as_array().cloned().unwrap_or_default() {
        let id = item["id"].as_i64().unwrap_or(0);
        let kind = item["type"].as_str().unwrap_or("");
        if id == -1 {
            if let Some(f) = item["file"].as_str() {
                generic_obstacle = resolve(f, &pdir, &tdir).and_then(|p| load_png(&p));
            }
            continue;
        }
        if id <= 0 || (kind != "matchable" && kind != "obstacle") {
            continue;
        }
        let primary = item["file"].as_str().unwrap_or("").to_string();
        let mut group: Vec<i64> = vec![id];
        if let Some(arr) = item["merged_from"].as_array() {
            group.extend(arr.iter().filter_map(|v| v.as_i64()));
        }
        group.sort_unstable();
        let all_files: Vec<String> = item["files"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let adapted_files: Vec<String> = all_files
            .iter()
            .filter(|f| f.contains("_adapt_"))
            .cloned()
            .collect();
        let files: Vec<String> = all_files
            .into_iter()
            .filter(|f| !f.contains("_adapt_"))
            .collect();
        let aligned = files.len() == group.len();
        let mut spare = files.iter().filter(|f| **f != primary);

        for (i, &gid) in group.iter().enumerate() {
            let file = if gid == id {
                primary.clone()
            } else if aligned {
                files[i].clone()
            } else {
                spare.next().cloned().unwrap_or_else(|| primary.clone())
            };
            let img = resolve(&file, &pdir, &tdir)
                .and_then(|p| load_png(&p))
                .map(|im| resize(&im, 45, 45))
                .unwrap_or_else(|| Image { w: 45, h: 45, data: vec![60; 45 * 45 * 3] });
            templates.push(EditorTemplate {
                id: gid,
                file,
                image: img,
                is_obstacle: kind == "obstacle",
                merged_into: if gid != id { Some(id) } else { None },
                is_new: false,
                extra_adapted_files: if gid == id { adapted_files.clone() } else { Vec::new() },
            });
        }
    }
    templates.sort_by_key(|t| t.id);

    Ok(BoardEditorData {
        rows,
        cols,
        roi,
        augment_mode: false,
        cells: Vec::new(),
        board_image: None,
        templates,
        generic_obstacle,
        profile_json,
    })
}

/// Re-slice an already-cropped board image with explicit `(rows, cols)` while PRESERVING
/// all existing templates in `game_profile.json` (used when reslicing a board in a multi-board
/// project so templates from other boards are never wiped).
pub fn reslice_board_preserving_library(
    board: &Image,
    profile_roi: Roi,
    rows: usize,
    cols: usize,
    update_roi: bool,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<(BoardEditorData, Summary)> {
    const KNOWN_SIM: f64 = 0.80;
    const NEW_CLUSTER_DIST: f64 = 0.25;

    let rows = rows.max(1);
    let cols = cols.max(1);
    let cell_w = board.w as f64 / cols as f64;
    let cell_h = board.h as f64 / rows as f64;

    let mut profile_json: Value = serde_json::from_str(
        &std::fs::read_to_string(profile_path)
            .with_context(|| format!("無法讀取設定檔 {:?}", profile_path))?,
    )?;
    let profile_dir = std::fs::canonicalize(profile_path)
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut tdir = templates_dir.to_path_buf();
    if !tdir.is_dir() {
        if let Some(alt) = profile_json["matcher"]["template_dir"].as_str() {
            tdir = profile_dir.join(alt);
        }
    }

    let (library, max_id) = load_library(&profile_json, &profile_dir, &tdir)?;
    let board_roi = Roi { x: 0, y: 0, w: board.w as i64, h: board.h as i64 };
    let classified = classify_cells(slice_cells(board, board_roi, rows, cols));
    let tile_idx: Vec<usize> = (0..classified.len())
        .filter(|&i| classified[i].ty == CellType::Matchable)
        .collect();

    let mut kinds: Vec<CellKind> = classified
        .iter()
        .map(|c| match c.ty {
            CellType::Obstacle => CellKind::Obstacle,
            CellType::Matchable => CellKind::Matchable,
            CellType::Empty | CellType::Flat => CellKind::Empty,
        })
        .collect();
    let mut assigned: Vec<i64> = vec![0; classified.len()];
    let mut unmatched: Vec<usize> = Vec::new();

    for &i in &tile_idx {
        let p = prep(&classified[i].cell.image);
        let (mut best_id, mut best_sim, mut best_kind) = (0i64, -1.0f64, "");
        for e in &library {
            for lp in &e.prepared {
                let s = similarity(&p, lp);
                if s > best_sim {
                    best_sim = s;
                    best_id = e.id;
                    best_kind = &e.kind;
                }
            }
        }
        if best_sim >= KNOWN_SIM {
            if best_kind == "obstacle" {
                kinds[i] = CellKind::Obstacle;
                assigned[i] = -1;
            } else {
                assigned[i] = best_id;
            }
        } else {
            unmatched.push(i);
        }
    }

    struct Group {
        members: Vec<usize>,
        medoid: usize,
    }
    let mut groups: Vec<Group> = Vec::new();
    if !unmatched.is_empty() {
        let prepared: Vec<Prepared> = unmatched.iter().map(|&i| prep(&classified[i].cell.image)).collect();
        let n = unmatched.len();
        let mut dist = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = (1.0 - similarity(&prepared[i], &prepared[j])).max(0.0);
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }
        let labels = agglomerative(&dist, NEW_CLUSTER_DIST, Linkage::Average);
        let mut uniq = labels.clone();
        uniq.sort();
        uniq.dedup();
        for l in uniq {
            let idx: Vec<usize> = (0..n).filter(|&i| labels[i] == l).collect();
            let mut best = (f64::INFINITY, idx[0]);
            for &i in &idx {
                let s: f64 = idx.iter().map(|&j| dist[i][j]).sum();
                if s < best.0 {
                    best = (s, i);
                }
            }
            groups.push(Group {
                members: idx.iter().map(|&k| unmatched[k]).collect(),
                medoid: unmatched[best.1],
            });
        }
        groups.sort_by_key(|g| std::cmp::Reverse(g.members.len()));
    }

    std::fs::create_dir_all(&tdir)?;
    let tdir_str = tdir.to_string_lossy().replace('\\', "/");
    let mut new_ids = Vec::new();
    let mut new_counts = Vec::new();
    let mut next_id = max_id + 1;
    for g in &groups {
        let nid = next_id;
        next_id += 1;
        let tpl = resize(&classified[g.medoid].cell.image, 45, 45);
        let file = format!("{}/{}.png", tdir_str.trim_end_matches('/'), nid);
        save_png(Path::new(&file), &tpl)?;
        profile_json["tile_mapping"]
            .as_array_mut()
            .context("profile 缺少 tile_mapping")?
            .push(json!({"id": nid, "type": "matchable", "file": file}));
        for &m in &g.members {
            assigned[m] = nid;
        }
        new_ids.push(nid);
        new_counts.push(g.members.len());
    }
    if update_roi {
        let r2 = |v: f64| (v * 100.0).round() / 100.0;
        profile_json["board"]["rows"] = json!(rows);
        profile_json["board"]["cols"] = json!(cols);
        profile_json["board"]["roi"] = json!({
            "x": profile_roi.x,
            "y": profile_roi.y,
            "width": profile_roi.w,
            "height": profile_roi.h
        });
        profile_json["board"]["cell_size"] = json!({
            "w": r2(cell_w),
            "h": r2(cell_h)
        });
        profile_json["board"]["offset"] = json!({"x": profile_roi.x, "y": profile_roi.y});
    }
    std::fs::write(profile_path, serde_json::to_string_pretty(&profile_json)?)?;

    let mut editor_data = load_profile_for_editor(profile_path, &tdir)?;
    editor_data.rows = rows;
    editor_data.cols = cols;
    editor_data.augment_mode = !update_roi;
    editor_data.board_image = Some(board.clone());
    editor_data.cells = classified
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let id = match kinds[i] {
                CellKind::Matchable => assigned[i],
                CellKind::Obstacle => -1,
                CellKind::Empty => 0,
            };
            EditorCell {
                row: c.cell.row,
                col: c.cell.col,
                orig_kind: kinds[i],
                orig_id: id,
                kind: kinds[i],
                id,
                edited: false,
                image: c.cell.image.clone(),
            }
        })
        .collect();

    let summary = Summary {
        rows,
        cols,
        tiles: tile_idx.len(),
        known: tile_idx.len() - unmatched.len(),
        new_ids,
        new_counts,
    };
    Ok((editor_data, summary))
}

/// Add new objects from another board screenshot to an existing profile & templates folder.
/// If `update_roi_offset` is `Some((mon_x, mon_y))`, also updates `board.rows/cols/roi/cell_size/offset`
/// to the newly selected board while preserving all existing template IDs.
/// If `manual_grid` is `Some((rows, cols))`, uses `snap_roi_within_half_cell` instead of full
/// automatic `refine_board_roi` + `estimate_adaptive_grid`.
pub fn augment_board_and_save(
    full_img: &Image,
    rough_roi: Roi,
    update_roi_offset: Option<(i64, i64)>,
    manual_grid: Option<(usize, usize)>,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<(BoardEditorData, Summary)> {
    const KNOWN_SIM: f64 = 0.80;
    const NEW_CLUSTER_DIST: f64 = 0.25;

    let local_roi = match manual_grid {
        Some((r, c)) => snap_roi_within_half_cell(full_img, rough_roi, r, c),
        None => refine_board_roi(full_img, rough_roi),
    };
    let board = full_img.crop(
        local_roi.x as usize,
        local_roi.y as usize,
        local_roi.w as usize,
        local_roi.h as usize,
    );

    let mut profile_json: Value = serde_json::from_str(
        &std::fs::read_to_string(profile_path)
            .with_context(|| format!("無法讀取設定檔 {:?}", profile_path))?,
    )?;
    let profile_dir = std::fs::canonicalize(profile_path)
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut tdir = templates_dir.to_path_buf();
    if !tdir.is_dir() {
        if let Some(alt) = profile_json["matcher"]["template_dir"].as_str() {
            tdir = profile_dir.join(alt);
        }
    }

    let (library, max_id) = load_library(&profile_json, &profile_dir, &tdir)?;
    let grid = match manual_grid {
        Some((r, c)) => {
            let r = r.max(1);
            let c = c.max(1);
            crate::calibrate::GridInfo {
                rows: r,
                cols: c,
                cell_w: board.w as f64 / c as f64,
                cell_h: board.h as f64 / r as f64,
                pitch_x: board.w as f64 / c as f64,
                pitch_y: board.h as f64 / r as f64,
            }
        }
        None => estimate_adaptive_grid(&board),
    };
    let roi = Roi { x: 0, y: 0, w: board.w as i64, h: board.h as i64 };
    let classified = classify_cells(slice_cells(&board, roi, grid.rows, grid.cols));
    let tile_idx: Vec<usize> = (0..classified.len())
        .filter(|&i| classified[i].ty == CellType::Matchable)
        .collect();

    let mut kinds: Vec<CellKind> = classified
        .iter()
        .map(|c| match c.ty {
            CellType::Obstacle => CellKind::Obstacle,
            CellType::Matchable => CellKind::Matchable,
            CellType::Empty | CellType::Flat => CellKind::Empty,
        })
        .collect();
    let mut assigned = vec![0i64; classified.len()];
    let mut unmatched = Vec::new();
    for &i in &tile_idx {
        let p = prep(&classified[i].cell.image);
        let (mut best_id, mut best_sim, mut best_kind) = (0i64, -1.0f64, "");
        for e in &library {
            for lp in &e.prepared {
                let s = similarity(&p, lp);
                if s > best_sim {
                    best_sim = s;
                    best_id = e.id;
                    best_kind = &e.kind;
                }
            }
        }
        if best_sim >= KNOWN_SIM {
            if best_kind == "obstacle" {
                kinds[i] = CellKind::Obstacle;
                assigned[i] = -1;
            } else {
                assigned[i] = best_id;
            }
        } else {
            unmatched.push(i);
        }
    }

    struct Group {
        members: Vec<usize>,
        medoid: usize,
    }
    let mut groups = Vec::new();
    if !unmatched.is_empty() {
        let prepared: Vec<Prepared> = unmatched.iter().map(|&i| prep(&classified[i].cell.image)).collect();
        let n = unmatched.len();
        let mut dist = vec![vec![0.0f64; n]; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = (1.0 - similarity(&prepared[i], &prepared[j])).max(0.0);
                dist[i][j] = d;
                dist[j][i] = d;
            }
        }
        let labels = agglomerative(&dist, NEW_CLUSTER_DIST, Linkage::Average);
        let mut uniq = labels.clone();
        uniq.sort();
        uniq.dedup();
        for l in uniq {
            let idx: Vec<usize> = (0..n).filter(|&i| labels[i] == l).collect();
            let mut best = (f64::INFINITY, idx[0]);
            for &i in &idx {
                let s: f64 = idx.iter().map(|&j| dist[i][j]).sum();
                if s < best.0 {
                    best = (s, i);
                }
            }
            groups.push(Group {
                members: idx.iter().map(|&k| unmatched[k]).collect(),
                medoid: unmatched[best.1],
            });
        }
        groups.sort_by_key(|g| std::cmp::Reverse(g.members.len()));
    }

    std::fs::create_dir_all(&tdir)?;
    let tdir_str = tdir.to_string_lossy().replace('\\', "/");
    let mut new_ids = Vec::new();
    let mut new_counts = Vec::new();
    let mut next_id = max_id + 1;
    for g in &groups {
        let nid = next_id;
        next_id += 1;
        let tpl = resize(&classified[g.medoid].cell.image, 45, 45);
        let file = format!("{}/{}.png", tdir_str.trim_end_matches('/'), nid);
        save_png(Path::new(&file), &tpl)?;
        profile_json["tile_mapping"]
            .as_array_mut()
            .context("profile 缺少 tile_mapping")?
            .push(json!({"id": nid, "type": "matchable", "file": file}));
        for &m in &g.members {
            assigned[m] = nid;
        }
        new_ids.push(nid);
        new_counts.push(g.members.len());
    }
    if let Some((ox, oy)) = update_roi_offset {
        let profile_roi = Roi {
            x: ox + local_roi.x,
            y: oy + local_roi.y,
            w: local_roi.w,
            h: local_roi.h,
        };
        let r2 = |v: f64| (v * 100.0).round() / 100.0;
        profile_json["board"]["rows"] = json!(grid.rows);
        profile_json["board"]["cols"] = json!(grid.cols);
        profile_json["board"]["roi"] = json!({
            "x": profile_roi.x,
            "y": profile_roi.y,
            "width": profile_roi.w,
            "height": profile_roi.h
        });
        profile_json["board"]["cell_size"] = json!({
            "w": r2(grid.cell_w),
            "h": r2(grid.cell_h)
        });
        profile_json["board"]["offset"] = json!({"x": profile_roi.x, "y": profile_roi.y});
    }
    std::fs::write(profile_path, serde_json::to_string_pretty(&profile_json)?)?;

    let mut editor_data = load_profile_for_editor(profile_path, &tdir)?;
    editor_data.rows = grid.rows;
    editor_data.cols = grid.cols;
    editor_data.augment_mode = update_roi_offset.is_none();
    editor_data.board_image = Some(board);
    editor_data.cells = classified
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let id = match kinds[i] {
                CellKind::Matchable => assigned[i],
                CellKind::Obstacle => -1,
                CellKind::Empty => 0,
            };
            EditorCell {
                row: c.cell.row,
                col: c.cell.col,
                orig_kind: kinds[i],
                orig_id: id,
                kind: kinds[i],
                id,
                edited: false,
                image: c.cell.image.clone(),
            }
        })
        .collect();

    let summary = Summary {
        rows: grid.rows,
        cols: grid.cols,
        tiles: tile_idx.len(),
        known: tile_idx.len() - unmatched.len(),
        new_ids,
        new_counts,
    };
    Ok((editor_data, summary))
}

fn rescale_templates(dir: &Path, fx: f64, fy: f64) -> Result<usize> {
    let mut n = 0;
    for entry in std::fs::read_dir(dir)?.flatten() {
        let path = entry.path();
        if !path.is_file()
            || path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_lowercase())
                != Some("png".into())
        {
            continue;
        }
        let Ok(img) = image::open(&path) else { continue };
        let img = Image::from_rgb(&img.to_rgb8());
        let nw = ((img.w as f64 * fx).round() as usize).max(8);
        let nh = ((img.h as f64 * fy).round() as usize).max(8);
        if (nw, nh) == (img.w, img.h) {
            continue;
        }
        let out = if nw <= img.w && nh <= img.h {
            resize_area(&img, nw, nh)
        } else {
            resize(&img, nw, nh)
        };
        std::fs::write(&path, png_bytes(&out))?;
        n += 1;
    }
    Ok(n)
}

/// Re-aim an existing profile's ROI and re-infer `(rows, cols)` WITHOUT assuming the board
/// kept its previous dimensions. Combines adaptive grid calibration with template-library
/// verification so games that freely change rows, columns, or tile sizes are handled accurately.
pub fn reaim_profile_roi(
    screen: &Image,
    mon: &Monitor,
    rough: Roi,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<ReaimResult> {
    if !profile_path.is_file() {
        bail!("找不到既有設定檔 {:?}", profile_path);
    }
    let mut prof: Value = serde_json::from_slice(&std::fs::read(profile_path)?)?;
    let b = &prof["board"];
    let old_rows = b["rows"].as_i64().unwrap_or(1).max(1) as usize;
    let old_cols = b["cols"].as_i64().unwrap_or(1).max(1) as usize;
    let old_roi = Roi {
        x: b["roi"]["x"].as_i64().unwrap_or(0),
        y: b["roi"]["y"].as_i64().unwrap_or(0),
        w: b["roi"]["width"].as_i64().unwrap_or(rough.w).max(1),
        h: b["roi"]["height"].as_i64().unwrap_or(rough.h).max(1),
    };
    let (ocw, och) = (
        (old_roi.w as f64 / old_cols as f64).max(1.0),
        (old_roi.h as f64 / old_rows as f64).max(1.0),
    );

    let pdir = std::fs::canonicalize(profile_path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let tdir = {
        let rel = prof["matcher"]["template_dir"].as_str().unwrap_or("templates");
        let cand = pdir.join(rel);
        if cand.is_dir() { cand } else { templates_dir.to_path_buf() }
    };
    let library = if tdir.is_dir() {
        load_library(&prof, &pdir, &tdir).ok().map(|l| l.0).filter(|l| !l.is_empty())
    } else {
        None
    };

    // 1. Dimension-independent adaptive calibration on `rough`
    let auto_roi = refine_board_roi(screen, rough);
    let auto_crop = screen.crop(
        auto_roi.x.max(0) as usize,
        auto_roi.y.max(0) as usize,
        auto_roi.w.max(1) as usize,
        auto_roi.h.max(1) as usize,
    );
    let auto_grid = estimate_adaptive_grid(&auto_crop);
    let rough_crop = screen.crop(
        rough.x.max(0) as usize,
        rough.y.max(0) as usize,
        rough.w.max(1) as usize,
        rough.h.max(1) as usize,
    );
    let rough_grid = estimate_adaptive_grid(&rough_crop);

    let mut froi = auto_roi;
    let mut new_rows = auto_grid.rows;
    let mut new_cols = auto_grid.cols;
    let mut confidence = 0.75f64;

    if let Some(lib) = &library {
        // 2. Build diverse (roi, rows, cols) hypotheses:
        //    - adaptive lattice + adaptive grid
        //    - user rough ROI + adaptive grid
        //    - same-tile-size inference from previous cell_w/cell_h
        //    - old (rows, cols) as just one competing hypothesis
        //    - +-1 neighborhood around adaptive grid estimates
        let mut rc_seeds: Vec<(usize, usize)> = vec![
            (auto_grid.rows, auto_grid.cols),
            (rough_grid.rows, rough_grid.cols),
            (old_rows, old_cols),
        ];
        if ocw >= 12.0 && och >= 12.0 {
            let est_r = (rough.h as f64 / och).round().max(1.0) as usize;
            let est_c = (rough.w as f64 / ocw).round().max(1.0) as usize;
            rc_seeds.push((est_r, est_c));
        }

        let mut rc_pool: Vec<(usize, usize)> = Vec::new();
        let mut push_rc = |r: usize, c: usize| {
            if r == 0 || c == 0 || r > 40 || c > 40 {
                return;
            }
            let cw = rough.w as f64 / c as f64;
            let ch = rough.h as f64 / r as f64;
            if cw < 14.0 || ch < 14.0 {
                return;
            }
            let aspect = (cw / ch).max(ch / cw);
            if aspect > 2.2 {
                return;
            }
            if !rc_pool.contains(&(r, c)) {
                rc_pool.push((r, c));
            }
        };
        for &(r, c) in &rc_seeds {
            push_rc(r, c);
        }
        for &(base_r, base_c) in &[(auto_grid.rows, auto_grid.cols), (rough_grid.rows, rough_grid.cols)] {
            for dr in -1i32..=1 {
                for dc in -1i32..=1 {
                    let r = (base_r as i32 + dr).max(1) as usize;
                    let c = (base_c as i32 + dc).max(1) as usize;
                    push_rc(r, c);
                }
            }
        }

        // Coarse template-quality ranking over (roi, r, c) candidates
        let mut ranked: Vec<(f64, Roi, usize, usize)> = Vec::new();
        for &(r, c) in &rc_pool {
            let mut rois_for_rc: Vec<Roi> = vec![rough];
            if auto_roi != rough {
                rois_for_rc.push(auto_roi);
            }
            let mut best_for_rc = (f64::NEG_INFINITY, rough);
            for cand_roi in rois_for_rc {
                let (q, _, _) = augment::frame_grid_quality(screen, cand_roi, r, c, lib, true);
                if q > best_for_rc.0 {
                    best_for_rc = (q, cand_roi);
                }
            }
            if best_for_rc.0.is_finite() {
                ranked.push((best_for_rc.0, best_for_rc.1, r, c));
            }
        }
        ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        // 3. Refine ROI on the top candidate (rows, cols) hypotheses (only check #2/#3 when the
        //    coarse winner isn't already a clear match), then choose the global best by full quality.
        let refine_limit = if ranked.len() >= 2
            && ranked[0].0 >= 0.55
            && (ranked[0].0 - ranked[1].0) >= 0.15
        {
            1
        } else {
            ranked.len().min(3)
        };
        let mut best_full = (f64::NEG_INFINITY, auto_roi, auto_grid.rows, auto_grid.cols);
        for &(_, seed_roi, r, c) in ranked.iter().take(refine_limit) {
            let mut cand_rois = vec![seed_roi];
            let kfit = fit_known_grid(screen, rough, r, c);
            if kfit.confidence >= 0.45 && !cand_rois.contains(&kfit.roi) {
                cand_rois.push(kfit.roi);
            }
            let refined_seed = augment::refine_frame(screen, seed_roi, r, c, lib, true);
            if !cand_rois.contains(&refined_seed) {
                cand_rois.push(refined_seed);
            }
            let fit_distinct = (kfit.roi.x - seed_roi.x).abs() > 3
                || (kfit.roi.y - seed_roi.y).abs() > 3
                || (kfit.roi.w - seed_roi.w).abs() > 3
                || (kfit.roi.h - seed_roi.h).abs() > 3;
            if kfit.confidence >= 0.45 && fit_distinct {
                let refined_fit =
                    augment::refine_frame(screen, kfit.roi, r, c, lib, kfit.confidence >= 0.6);
                if !cand_rois.contains(&refined_fit) {
                    cand_rois.push(refined_fit);
                }
            }
            for cr in cand_rois {
                let (q, _, _) = augment::frame_grid_quality(screen, cr, r, c, lib, false);
                if q > best_full.0 {
                    best_full = (q, cr, r, c);
                }
            }
        }

        if best_full.0.is_finite() {
            froi = best_full.1;
            new_rows = best_full.2;
            new_cols = best_full.3;
            confidence = (best_full.0 / 0.80).clamp(0.0, 1.0);
        }
    }

    let new_roi = Roi {
        x: mon.x as i64 + froi.x,
        y: mon.y as i64 + froi.y,
        w: froi.w,
        h: froi.h,
    };
    let (ncw, nch) = (froi.w as f64 / new_cols as f64, froi.h as f64 / new_rows as f64);
    let (fx, fy) = (ncw / ocw, nch / och);

    let board = screen.crop(
        froi.x.max(0) as usize,
        froi.y.max(0) as usize,
        froi.w.max(1) as usize,
        froi.h.max(1) as usize,
    );
    let mut rescaled_count = 0;
    let (mut tiles, mut known, mut avg_sim, mut updated_ids) = (0, 0, 0.0, Vec::new());
    if tdir.is_dir() {
        if (fx - 1.0).abs() > 0.03 || (fy - 1.0).abs() > 0.03 {
            rescaled_count = rescale_templates(&tdir, fx, fy)?;
        }
        if let Some(lib) = &library {
            let rs = augment::resample_templates(&board, new_rows, new_cols, lib, &tdir)?;
            tiles = rs.tiles;
            known = rs.known;
            avg_sim = rs.avg_sim;
            updated_ids = rs.updated_ids;
        }
    }

    let r2 = |v: f64| (v * 100.0).round() / 100.0;
    prof["board"]["rows"] = json!(new_rows);
    prof["board"]["cols"] = json!(new_cols);
    prof["board"]["roi"] = json!({"x": new_roi.x, "y": new_roi.y, "width": new_roi.w, "height": new_roi.h});
    prof["board"]["cell_size"] = json!({"w": r2(ncw), "h": r2(nch)});
    prof["board"]["offset"] = json!({"x": new_roi.x, "y": new_roi.y});
    std::fs::write(profile_path, serde_json::to_string_pretty(&prof)?)?;

    let editor_data = load_profile_for_editor(profile_path, &tdir)?;
    Ok(ReaimResult {
        old_roi,
        new_roi,
        old_rows,
        old_cols,
        new_rows,
        new_cols,
        confidence,
        fx,
        fy,
        rescaled_count,
        tiles,
        known,
        avg_sim,
        updated_ids,
        editor_data,
    })
}

/// Save the edited templates (merges, obstacles, new classes) and profile settings directly to disk.
pub fn save_editor_state(
    data: &mut BoardEditorData,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<usize> {
    std::fs::create_dir_all(templates_dir)?;
    let mut saved_pngs = 0usize;

    // 1. Write any newly added template PNGs
    for tpl in &mut data.templates {
        if tpl.is_new {
            let out_path = templates_dir.join(format!("{}.png", tpl.id));
            save_png(&out_path, &tpl.image)?;
            tpl.file = out_path.to_string_lossy().replace('\\', "/");
            tpl.is_new = false;
            saved_pngs += 1;
        }
    }

    // 2. Preserve generic entries (id <= 0: empty & generic obstacle)
    let mut new_mapping: Vec<Value> = data
        .profile_json["tile_mapping"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|e| e["id"].as_i64().unwrap_or(0) <= 0)
        .collect();

    // 3. Group templates by their resolved root id
    let mut groups: BTreeMap<i64, Vec<&EditorTemplate>> = BTreeMap::new();
    for tpl in &data.templates {
        let root = data.root_of(tpl.id);
        groups.entry(root).or_default().push(tpl);
    }

    for (root_id, mut members) in groups {
        members.sort_by_key(|t| t.id);
        let root_tpl = members.iter().find(|t| t.id == root_id).copied().unwrap_or(members[0]);
        let kind = if root_tpl.is_obstacle { "obstacle" } else { "matchable" };
        let mut files: Vec<String> = members.iter().map(|t| t.file.clone()).collect();
        for m in &members {
            for af in &m.extra_adapted_files {
                if !files.contains(af) {
                    files.push(af.clone());
                }
            }
        }
        let merged_from: Vec<i64> = members.iter().filter(|t| t.id != root_id).map(|t| t.id).collect();
        let mut obj = json!({
            "id": root_id,
            "type": kind,
            "file": root_tpl.file,
        });
        if files.len() > 1 {
            obj["files"] = json!(files);
        }
        if !merged_from.is_empty() {
            obj["merged_from"] = json!(merged_from);
        }
        new_mapping.push(obj);
    }

    data.profile_json["tile_mapping"] = Value::Array(new_mapping);
    data.profile_json["board"]["rows"] = json!(data.rows);
    data.profile_json["board"]["cols"] = json!(data.cols);
    data.profile_json["board"]["roi"] = json!({
        "x": data.roi.x,
        "y": data.roi.y,
        "width": data.roi.w,
        "height": data.roi.h
    });

    std::fs::write(profile_path, serde_json::to_string_pretty(&data.profile_json)?)?;
    Ok(saved_pngs)
}

// ---------------------------------------------------------------------------------------------
// Persistent Board Snapshot History (.llk_boards next to game_profile.json)
// ---------------------------------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct PersistedCell {
    row: usize,
    col: usize,
    orig_kind: CellKind,
    orig_id: i64,
    kind: CellKind,
    id: i64,
    edited: bool,
}

#[derive(Serialize, Deserialize)]
struct PersistedBoard {
    id: String,
    label: String,
    rows: usize,
    cols: usize,
    augment_mode: bool,
    cells: Vec<PersistedCell>,
}

pub fn boards_cache_dir(profile_path: &Path) -> PathBuf {
    let base = profile_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    base.join(".llk_boards")
}

pub fn make_board_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("board_{ms}")
}

pub fn save_board_snapshot(profile_path: &Path, board: &SavedBoard) -> Result<()> {
    let dir = boards_cache_dir(profile_path);
    std::fs::create_dir_all(&dir)?;
    let png_path = dir.join(format!("{}.png", board.id));
    if !png_path.is_file() {
        save_png(&png_path, &board.board_image)?;
    }
    let meta = PersistedBoard {
        id: board.id.clone(),
        label: board.label.clone(),
        rows: board.rows,
        cols: board.cols,
        augment_mode: board.augment_mode,
        cells: board
            .cells
            .iter()
            .map(|c| PersistedCell {
                row: c.row,
                col: c.col,
                orig_kind: c.orig_kind,
                orig_id: c.orig_id,
                kind: c.kind,
                id: c.id,
                edited: c.edited,
            })
            .collect(),
    };
    let json_path = dir.join(format!("{}.json", board.id));
    std::fs::write(json_path, serde_json::to_string_pretty(&meta)?)?;
    Ok(())
}

pub fn load_board_snapshots(profile_path: &Path) -> Vec<SavedBoard> {
    let dir = boards_cache_dir(profile_path);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut json_files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    json_files.sort();

    let mut out = Vec::new();
    for jp in json_files {
        let Ok(raw) = std::fs::read_to_string(&jp) else { continue };
        let Ok(meta) = serde_json::from_str::<PersistedBoard>(&raw) else { continue };
        let png_path = dir.join(format!("{}.png", meta.id));
        let Some(board_img) = load_png(&png_path) else { continue };
        if meta.rows == 0 || meta.cols == 0 {
            continue;
        }
        let roi = Roi {
            x: 0,
            y: 0,
            w: board_img.w as i64,
            h: board_img.h as i64,
        };
        let sliced = slice_cells(&board_img, roi, meta.rows, meta.cols);
        if sliced.len() != meta.cells.len() {
            continue;
        }
        let cells: Vec<EditorCell> = meta
            .cells
            .into_iter()
            .zip(sliced)
            .map(|(mc, sc)| EditorCell {
                row: mc.row,
                col: mc.col,
                orig_kind: mc.orig_kind,
                orig_id: mc.orig_id,
                kind: mc.kind,
                id: mc.id,
                edited: mc.edited,
                image: sc.image,
            })
            .collect();
        out.push(SavedBoard {
            id: meta.id,
            label: meta.label,
            rows: meta.rows,
            cols: meta.cols,
            augment_mode: meta.augment_mode,
            cells,
            board_image: board_img,
        });
    }
    out
}

pub fn delete_board_snapshot(profile_path: &Path, id: &str) -> Result<()> {
    let dir = boards_cache_dir(profile_path);
    let _ = std::fs::remove_file(dir.join(format!("{id}.json")));
    let _ = std::fs::remove_file(dir.join(format!("{id}.png")));
    Ok(())
}

/// Re-classify a saved board's cells using the current `game_profile.json` template library.
/// Preserves cell images; updates cell kinds/ids and persists the refreshed snapshot.
/// Returns `(matched_tiles, unmatched_tiles)`.
pub fn rematch_saved_board(
    board: &mut SavedBoard,
    profile_path: &Path,
    templates_dir: &Path,
) -> Result<(usize, usize)> {
    const KNOWN_SIM: f64 = 0.80;
    let profile_json: Value = serde_json::from_str(
        &std::fs::read_to_string(profile_path)
            .with_context(|| format!("無法讀取設定檔 {:?}", profile_path))?,
    )?;
    let profile_dir = std::fs::canonicalize(profile_path)
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut tdir = templates_dir.to_path_buf();
    if !tdir.is_dir() {
        if let Some(alt) = profile_json["matcher"]["template_dir"].as_str() {
            tdir = profile_dir.join(alt);
        }
    }
    let (library, _) = load_library(&profile_json, &profile_dir, &tdir)?;

    let mut matched = 0usize;
    let mut unmatched = 0usize;
    for cell in &mut board.cells {
        if cell.kind == CellKind::Empty {
            continue;
        }
        let p = prep(&cell.image);
        let (mut best_id, mut best_sim, mut best_kind) = (0i64, -1.0f64, "");
        for e in &library {
            for lp in &e.prepared {
                let s = similarity(&p, lp);
                if s > best_sim {
                    best_sim = s;
                    best_id = e.id;
                    best_kind = &e.kind;
                }
            }
        }
        if best_sim >= KNOWN_SIM {
            if best_kind == "obstacle" {
                cell.kind = CellKind::Obstacle;
                cell.id = -1;
            } else {
                cell.kind = CellKind::Matchable;
                cell.id = best_id;
            }
            cell.orig_kind = cell.kind;
            cell.orig_id = cell.id;
            cell.edited = false;
            matched += 1;
        } else {
            unmatched += 1;
        }
    }
    save_board_snapshot(profile_path, board)?;
    Ok((matched, unmatched))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_synthetic_board(rows: usize, cols: usize, cw: usize, ch: usize, mx: usize, my: usize) -> Image {
        let w = cols * cw + 2 * mx;
        let h = rows * ch + 2 * my;
        let mut img = Image::new(w, h);
        for px in img.data.chunks_exact_mut(3) {
            px[0] = 20;
            px[1] = 24;
            px[2] = 32;
        }
        let palette: [[u8; 3]; 6] = [
            [235, 65, 65],
            [65, 215, 85],
            [65, 135, 240],
            [240, 200, 45],
            [215, 75, 225],
            [55, 220, 220],
        ];
        let rad = (cw.min(ch) as i32 * 40) / 100;
        for r in 0..rows {
            for c in 0..cols {
                let id = (r * 3 + c * 5) % palette.len();
                let col = palette[id];
                let cx = (mx + c * cw + cw / 2) as i32;
                let cy = (my + r * ch + ch / 2) as i32;
                for dy in -rad..=rad {
                    for dx in -rad..=rad {
                        let m = dx.abs() + dy.abs();
                        if m <= rad {
                            let x = (cx + dx) as usize;
                            let y = (cy + dy) as usize;
                            let i = (y * w + x) * 3;
                            // Distinct inner stripe per class so templates match uniquely
                            let inner = if (id % 2 == 0 && dx.abs() <= rad / 4)
                                || (id % 2 == 1 && dy.abs() <= rad / 4)
                            {
                                35i16
                            } else {
                                0
                            };
                            img.data[i] = (col[0] as i16 + inner).clamp(0, 255) as u8;
                            img.data[i + 1] = (col[1] as i16 + inner).clamp(0, 255) as u8;
                            img.data[i + 2] = (col[2] as i16 + inner).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
        img
    }

    /// Profile modelled on an 8x10 board (48x48 tiles), then re-aimed onto a completely
    /// different 6x12 board (40x40 tiles): `reaim_profile_roi` must automatically re-infer
    /// `6x12` and update ROI without relying on the old `8x10` dimensions.
    #[test]
    fn reaim_infers_changed_rows_and_cols_from_templates() {
        let tmp = std::env::temp_dir().join(format!(
            "llk_reaim_vargrid_{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        let profile_path = tmp.join("game_profile.json");
        let templates_dir = tmp.join("templates");
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Model initial 8x10 board with 48x48 diamond tiles
        let init_screen = draw_synthetic_board(8, 10, 48, 48, 30, 30);
        let init_rough = Roi { x: 20, y: 20, w: 10 * 48 + 20, h: 8 * 48 + 20 };
        let init_data = analyze_rough_roi_and_save(
            &init_screen,
            init_rough,
            (0, 0),
            &profile_path,
            &templates_dir,
        )
        .unwrap();
        assert_eq!((init_data.rows, init_data.cols), (8, 10));

        // 2. Re-aim onto a DIFFERENT 6x12 board with 40x40 diamond tiles
        let new_screen = draw_synthetic_board(6, 12, 40, 40, 36, 28);
        let new_rough = Roi { x: 28, y: 20, w: 12 * 40 + 16, h: 6 * 40 + 16 };
        let mon = Monitor {
            index: 1,
            device: "test".into(),
            x: 0,
            y: 0,
            w: new_screen.w as u32,
            h: new_screen.h as u32,
            scale_percent: 100,
            primary: true,
        };
        let res = reaim_profile_roi(&new_screen, &mon, new_rough, &profile_path, &templates_dir).unwrap();

        let _ = std::fs::remove_dir_all(&tmp);

        assert_eq!((res.old_rows, res.old_cols), (8, 10));
        assert_eq!(
            (res.new_rows, res.new_cols),
            (6, 12),
            "expected reaim to infer 6x12, got {}x{} (roi={:?})",
            res.new_rows,
            res.new_cols,
            res.new_roi
        );
        assert!(
            (res.new_roi.w - (12 * 40) as i64).abs() <= 14,
            "unexpected roi width: {:?}",
            res.new_roi
        );
        assert!(
            (res.new_roi.h - (6 * 40) as i64).abs() <= 14,
            "unexpected roi height: {:?}",
            res.new_roi
        );
    }
}
