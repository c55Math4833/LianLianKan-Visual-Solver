use crate::{ui_engine, ui_settings, ui_studio, ui_templates};
use egui::{Color32, ColorImage, RichText, TextureHandle, TextureOptions};
use engine::runner::{
    run_check_once, run_solver_loop, EngineControl, EngineEvent, EngineState, RunOptions,
};
use engine::Point;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Duration;
use studio::calibrate::Roi;
use studio::capture::{self, Monitor};
use studio::imgproc::{resize, Image};
use studio::workflow::{
    analyze_board_with_grid_and_save, analyze_manual_roi_and_save, analyze_rough_roi_and_save,
    augment_board_and_save, clear_modeling_data, delete_board_snapshot, load_board_snapshots,
    load_profile_for_editor, make_board_id, reaim_profile_roi, rematch_saved_board,
    reslice_board_preserving_library, save_board_snapshot, save_editor_state,
    select_roi_on_monitor, select_roi_on_monitor_interactive, select_roi_on_monitor_with_grid,
    BoardEditorData, CellKind, EditorTemplate, SavedBoard,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Engine,
    Studio,
    Templates,
    Settings,
}

#[derive(Debug, Clone)]
pub struct LiveBoardSnapshot {
    pub rows: usize,
    pub cols: usize,
    pub cells: Vec<i32>,
    pub remaining: usize,
    pub unknown: usize,
    pub total_moves: usize,
    pub elapsed_ms: u64,
    pub last_move: Option<(Point, Point, i32)>,
}

enum StudioBgMsg {
    Done {
        data: BoardEditorData,
        status: String,
        board_source: Option<&'static str>,
        switch_to_studio: bool,
    },
    Cancelled(String),
    Error(String),
}

pub struct LianLianKanApp {
    pub active_tab: Tab,
    pub profile_path: PathBuf,
    pub templates_dir: PathBuf,

    // Status message banner
    pub status_msg: String,
    pub status_is_error: bool,
    pub dirty: bool,

    // Monitors
    pub monitors: Vec<Monitor>,
    pub selected_monitor_idx: usize,

    // Studio / Editor state
    pub editor_data: Option<BoardEditorData>,
    pub saved_boards: Vec<SavedBoard>,
    pub active_board_idx: Option<usize>,
    pub cell_textures: HashMap<(usize, usize), TextureHandle>,
    pub template_textures: HashMap<i64, TextureHandle>,
    pub selected_cells: BTreeSet<(usize, usize)>,
    pub highlight_class_id: Option<i64>,
    pub assign_class_id: i64,
    pub edit_rows: usize,
    pub edit_cols: usize,
    pub auto_align_roi: bool,
    pub manual_grid_rows: usize,
    pub manual_grid_cols: usize,
    pub pending_deleted_files: Vec<String>,
    pub confirm_clear_modeling: bool,
    pub studio_busy: bool,
    studio_rx: Option<Receiver<StudioBgMsg>>,
    should_restore_window: bool,

    // Engine state
    pub engine_state: EngineState,
    pub wait_for_f8: bool,
    pub show_engine_logs: bool,
    pub move_delay_ms: u64,
    pub use_max_moves: bool,
    pub max_moves: usize,
    pub live_board: Option<LiveBoardSnapshot>,
    pub logs: Vec<String>,
    pub check_texture: Option<TextureHandle>,
    pub check_summary: Option<String>,
    pub show_check_image: bool,
    engine_ctrl: Option<EngineControl>,
    engine_rx: Option<Receiver<EngineEvent>>,
}

impl LianLianKanApp {
    pub fn new(ctx: &egui::Context) -> Self {
        let monitors = capture::monitors();
        let selected_monitor_idx = monitors
            .iter()
            .position(|m| m.primary)
            .unwrap_or(0);

        let mut app = Self {
            active_tab: Tab::Engine,
            profile_path: PathBuf::from("game_profile.json"),
            templates_dir: PathBuf::from("templates"),
            status_msg: "就緒。".into(),
            status_is_error: false,
            dirty: false,
            monitors,
            selected_monitor_idx,
            editor_data: None,
            saved_boards: Vec::new(),
            active_board_idx: None,
            cell_textures: HashMap::new(),
            template_textures: HashMap::new(),
            selected_cells: BTreeSet::new(),
            highlight_class_id: None,
            assign_class_id: 1,
            edit_rows: 0,
            edit_cols: 0,
            auto_align_roi: true,
            manual_grid_rows: 8,
            manual_grid_cols: 12,
            pending_deleted_files: Vec::new(),
            confirm_clear_modeling: false,
            studio_busy: false,
            studio_rx: None,
            should_restore_window: false,
            engine_state: EngineState::Idle,
            wait_for_f8: true,
            show_engine_logs: false,
            move_delay_ms: 50,
            use_max_moves: false,
            max_moves: 100,
            live_board: None,
            logs: Vec::new(),
            check_texture: None,
            check_summary: None,
            show_check_image: false,
            engine_ctrl: None,
            engine_rx: None,
        };

        if app.profile_path.is_file() {
            app.reload_profile(ctx);
        } else {
            app.active_tab = Tab::Studio;
            app.set_status(
                "尚未找到 game_profile.json，請先進行「螢幕框選建模」或載入既有設定檔。",
                false,
            );
        }
        app
    }

    pub fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_msg = msg.into();
        self.status_is_error = is_error;
    }

    pub fn push_log(&mut self, msg: impl Into<String>) {
        self.logs.push(msg.into());
        if self.logs.len() > 500 {
            let drain = self.logs.len() - 500;
            self.logs.drain(0..drain);
        }
    }

    pub fn refresh_monitors(&mut self) {
        self.monitors = capture::monitors();
        if self.selected_monitor_idx >= self.monitors.len() {
            self.selected_monitor_idx = 0;
        }
    }

    pub fn reload_profile(&mut self, ctx: &egui::Context) {
        match load_profile_for_editor(&self.profile_path, &self.templates_dir) {
            Ok(data) => {
                self.saved_boards = load_board_snapshots(&self.profile_path);
                let n_boards = self.saved_boards.len();
                let msg = format!(
                    "已載入 {:?}（{}×{}，{} 個類別，{} 筆盤面紀錄）",
                    self.profile_path,
                    data.rows,
                    data.cols,
                    data.templates.len(),
                    n_boards
                );
                self.load_editor_data(ctx, data);
                if n_boards > 0 {
                    self.active_board_idx = None;
                    self.select_saved_board(ctx, n_boards - 1);
                } else {
                    self.active_board_idx = None;
                }
                self.dirty = false;
                self.pending_deleted_files.clear();
                self.set_status(msg, false);
            }
            Err(e) => {
                self.set_status(format!("載入設定檔失敗：{e:#}"), true);
            }
        }
    }

    pub fn sync_active_board_to_history(&mut self) {
        let Some(idx) = self.active_board_idx else { return };
        let (Some(data), Some(sb)) = (&self.editor_data, self.saved_boards.get_mut(idx)) else {
            return;
        };
        if !data.cells.is_empty() && data.cells.len() == sb.cells.len() {
            sb.cells = data.cells.clone();
            let _ = save_board_snapshot(&self.profile_path, sb);
        }
    }

    pub fn select_saved_board(&mut self, ctx: &egui::Context, idx: usize) {
        if self.active_board_idx == Some(idx) {
            return;
        }
        self.sync_active_board_to_history();
        let Some(sb) = self.saved_boards.get(idx).cloned() else {
            return;
        };
        self.cell_textures.clear();
        self.selected_cells.clear();
        self.highlight_class_id = None;
        for c in &sb.cells {
            let tex = rgb_to_texture(ctx, format!("cell_{}_{}_{}", idx, c.row, c.col), &c.image);
            self.cell_textures.insert((c.row, c.col), tex);
        }
        if let Some(data) = &mut self.editor_data {
            data.rows = sb.rows;
            data.cols = sb.cols;
            data.augment_mode = sb.augment_mode;
            data.cells = sb.cells;
            data.board_image = Some(sb.board_image);
        }
        self.edit_rows = sb.rows;
        self.edit_cols = sb.cols;
        self.active_board_idx = Some(idx);
    }

    pub fn delete_active_saved_board(&mut self, ctx: &egui::Context) {
        let Some(idx) = self.active_board_idx else { return };
        if idx >= self.saved_boards.len() {
            return;
        }
        // Sync current edits to the board before removing so removed.cells has the latest IDs
        self.sync_active_board_to_history();
        let removed = self.saved_boards.remove(idx);
        let _ = delete_board_snapshot(&self.profile_path, &removed.id);
        self.active_board_idx = None;

        // If other saved boards remain, prune template classes that ONLY existed on the deleted
        // board (so deleting a wrongly-modeled board also cleans up its garbage templates without
        // touching any template used by the other valid boards).
        let mut pruned_count = 0usize;
        if !self.saved_boards.is_empty() {
            if let Some(data) = &mut self.editor_data {
                let mut removed_ids: BTreeSet<i64> = BTreeSet::new();
                for c in &removed.cells {
                    if c.kind == CellKind::Matchable && c.id > 0 {
                        removed_ids.insert(c.id);
                        removed_ids.insert(data.root_of(c.id));
                    }
                }
                let mut still_used: BTreeSet<i64> = BTreeSet::new();
                for sb in &self.saved_boards {
                    for c in &sb.cells {
                        if c.kind == CellKind::Matchable && c.id > 0 {
                            still_used.insert(c.id);
                            still_used.insert(data.root_of(c.id));
                        }
                    }
                }
                let to_remove: BTreeSet<i64> = removed_ids
                    .into_iter()
                    .filter(|cid| !still_used.contains(cid))
                    .collect();
                if !to_remove.is_empty() {
                    let mut pruned_ids: Vec<i64> = Vec::new();
                    for t in &data.templates {
                        let remove_this = to_remove.contains(&t.id)
                            || t.merged_into.map(|m| to_remove.contains(&m)).unwrap_or(false);
                        if remove_this {
                            if !t.is_new && !t.file.is_empty() {
                                self.pending_deleted_files.push(t.file.clone());
                            }
                            for af in &t.extra_adapted_files {
                                self.pending_deleted_files.push(af.clone());
                            }
                            pruned_ids.push(t.id);
                        }
                    }
                    let pruned_set: BTreeSet<i64> = pruned_ids.iter().copied().collect();
                    data.templates.retain(|t| !pruned_set.contains(&t.id));
                    for t in &mut data.templates {
                        if let Some(m) = t.merged_into {
                            if pruned_set.contains(&m) {
                                t.merged_into = None;
                            }
                        }
                    }
                    for pid in &pruned_ids {
                        self.template_textures.remove(pid);
                        if self.highlight_class_id == Some(*pid) {
                            self.highlight_class_id = None;
                        }
                    }
                    pruned_count = pruned_ids.len();
                    if pruned_count > 0 {
                        self.dirty = true;
                    }
                }
            }
            let next_idx = idx.min(self.saved_boards.len() - 1);
            self.select_saved_board(ctx, next_idx);
        } else {
            self.cell_textures.clear();
            self.selected_cells.clear();
            self.highlight_class_id = None;
            if let Some(data) = &mut self.editor_data {
                data.cells.clear();
                data.board_image = None;
            }
        }
        if pruned_count > 0 {
            self.set_status(
                format!(
                    "已刪除盤面紀錄「{}」，並自動移除 {} 個僅屬於該盤面的模板（請點「💾 儲存到專案」套用）",
                    removed.label, pruned_count
                ),
                false,
            );
        } else {
            self.set_status(format!("已刪除盤面紀錄「{}」", removed.label), false);
        }
    }

    pub fn save_current_profile(&mut self) {
        self.sync_active_board_to_history();
        let Some(data) = &mut self.editor_data else {
            self.set_status("沒有可儲存的設定檔資料。", true);
            return;
        };
        match save_editor_state(data, &self.profile_path, &self.templates_dir) {
            Ok(new_pngs) => {
                // Remove template PNGs that were deleted by the user (if not still referenced)
                let still_used: std::collections::HashSet<String> =
                    data.templates.iter().map(|t| t.file.clone()).collect();
                let pdir = self
                    .profile_path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(std::path::Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                for f in self.pending_deleted_files.drain(..) {
                    if !still_used.contains(&f) {
                        if let Some(resolved) =
                            studio::augment::resolve(&f, &pdir, &self.templates_dir)
                        {
                            let _ = std::fs::remove_file(resolved);
                        }
                    }
                }
                self.dirty = false;
                let msg = if new_pngs > 0 {
                    format!(
                        "已儲存 {:?}（並寫入 {} 張新模板至 {:?}）",
                        self.profile_path, new_pngs, self.templates_dir
                    )
                } else {
                    format!("已儲存 {:?}", self.profile_path)
                };
                self.push_log(format!("[Studio] {msg}"));
                self.set_status(msg, false);
            }
            Err(e) => {
                self.set_status(format!("儲存失敗：{e:#}"), true);
            }
        }
    }

    fn load_editor_data(&mut self, ctx: &egui::Context, data: BoardEditorData) {
        self.cell_textures.clear();
        self.template_textures.clear();
        self.selected_cells.clear();
        self.highlight_class_id = None;

        for c in &data.cells {
            let tex = rgb_to_texture(ctx, format!("cell_{}_{}", c.row, c.col), &c.image);
            self.cell_textures.insert((c.row, c.col), tex);
        }
        for t in &data.templates {
            let tex = rgb_to_texture(ctx, format!("tpl_{}", t.id), &t.image);
            self.template_textures.insert(t.id, tex);
        }
        self.edit_rows = data.rows;
        self.edit_cols = data.cols;
        self.editor_data = Some(data);
    }

    /// Re-slice and re-cluster the active board image using user-specified `(edit_rows, edit_cols)`.
    /// Preserves the existing template library whenever other saved boards exist so templates from
    /// previous boards are never wiped.
    pub fn reslice_active_board(&mut self, ctx: &egui::Context) {
        let rows = self.edit_rows.max(1);
        let cols = self.edit_cols.max(1);
        let Some((board_img, roi, augment_mode)) = self
            .editor_data
            .as_ref()
            .and_then(|d| d.board_image.clone().map(|img| (img, d.roi, d.augment_mode)))
        else {
            self.set_status("目前沒有可重新切格的原始盤面影像。", true);
            return;
        };

        let preserve_existing = self.saved_boards.len() > 1 && self.profile_path.is_file();
        let res = if preserve_existing {
            reslice_board_preserving_library(
                &board_img,
                roi,
                rows,
                cols,
                !augment_mode,
                &self.profile_path,
                &self.templates_dir,
            )
            .map(|(data, sum)| {
                let msg = format!(
                    "已依 {}×{} 重新切格並保留既有模板庫（沿用 {} 格，新增 {} 種物件，共 {} 個類別）",
                    sum.rows,
                    sum.cols,
                    sum.known,
                    sum.new_ids.len(),
                    data.templates.len()
                );
                (data, msg)
            })
        } else {
            analyze_board_with_grid_and_save(
                &board_img,
                roi,
                rows,
                cols,
                &self.profile_path,
                &self.templates_dir,
            )
            .map(|data| {
                let msg = format!(
                    "已依 {}×{} 重新切格並聚類（共 {} 個類別，已更新 {:?}）",
                    data.rows,
                    data.cols,
                    data.templates.len(),
                    self.profile_path
                );
                (data, msg)
            })
        };

        match res {
            Ok((data, msg)) => {
                if let Some(idx) = self.active_board_idx {
                    if let Some(sb) = self.saved_boards.get_mut(idx) {
                        sb.rows = data.rows;
                        sb.cols = data.cols;
                        sb.cells = data.cells.clone();
                        sb.board_image = board_img;
                        let _ = save_board_snapshot(&self.profile_path, sb);
                    }
                }
                self.load_editor_data(ctx, data);
                self.dirty = false;
                self.push_log(format!("[Studio] {msg}"));
                self.set_status(msg, false);
            }
            Err(e) => {
                self.set_status(format!("重新切格失敗：{e:#}"), true);
            }
        }
    }

    // ── Studio Background Actions ────────────────────────────────────────────

    pub fn start_studio_snip(&mut self) {
        let Some(mon) = self.monitors.get(self.selected_monitor_idx).cloned() else {
            self.set_status("找不到可用的顯示器。", true);
            return;
        };
        let profile_path = self.profile_path.clone();
        let templates_dir = self.templates_dir.clone();
        let has_existing = profile_path.is_file();
        let auto_align = self.auto_align_roi;
        let init_grid = (
            self.manual_grid_rows.clamp(1, 40),
            self.manual_grid_cols.clamp(1, 40),
        );
        let (tx, rx) = mpsc::channel();
        self.studio_rx = Some(rx);
        self.studio_busy = true;
        self.should_restore_window = true;
        self.set_status(
            if auto_align {
                "正在開啟螢幕框選視窗…"
            } else {
                "精準框選模式：拖曳框選棋盤，W/S 調列、A/D 調欄、方向鍵微調，Enter 確認（將自動在 ±半格內輔助對齊）"
            },
            false,
        );

        thread::spawn(move || {
            thread::sleep(Duration::from_millis(260));
            let res = (|| -> anyhow::Result<Option<(BoardEditorData, String)>> {
                let (screen, rough, manual_grid) = if auto_align {
                    let Some((s, r)) = select_roi_on_monitor(&mon, None)? else {
                        return Ok(None);
                    };
                    (s, r, None)
                } else {
                    let Some((s, r, g)) = select_roi_on_monitor_interactive(&mon, None, init_grid)?
                    else {
                        return Ok(None);
                    };
                    (s, r, Some(g))
                };
                if has_existing {
                    let (data, sum) = augment_board_and_save(
                        &screen,
                        rough,
                        Some((mon.x as i64, mon.y as i64)),
                        manual_grid,
                        &profile_path,
                        &templates_dir,
                    )?;
                    let s = format!(
                        "已更新盤面與 ROI（{}×{}，沿用既有模板 {} 格，新增 {} 種物件；過去盤面紀錄已保留）",
                        sum.rows,
                        sum.cols,
                        sum.known,
                        sum.new_ids.len()
                    );
                    Ok(Some((data, s)))
                } else {
                    let data = match manual_grid {
                        Some((mr, mc)) => analyze_manual_roi_and_save(
                            &screen,
                            rough,
                            mr,
                            mc,
                            (mon.x as i64, mon.y as i64),
                            &profile_path,
                            &templates_dir,
                        )?,
                        None => analyze_rough_roi_and_save(
                            &screen,
                            rough,
                            (mon.x as i64, mon.y as i64),
                            &profile_path,
                            &templates_dir,
                        )?,
                    };
                    let s = format!(
                        "建模完成：{}×{}，共 {} 個類別（已寫入 {:?}）",
                        data.rows,
                        data.cols,
                        data.templates.len(),
                        profile_path
                    );
                    Ok(Some((data, s)))
                }
            })();
            let msg = match res {
                Ok(Some((data, s))) => StudioBgMsg::Done {
                    data,
                    status: s,
                    board_source: Some("螢幕建模"),
                    switch_to_studio: true,
                },
                Ok(None) => StudioBgMsg::Cancelled("已取消框選。".into()),
                Err(e) => StudioBgMsg::Error(format!("建模失敗：{e:#}")),
            };
            let _ = tx.send(msg);
        });
    }

    pub fn start_studio_augment(&mut self) {
        if !self.profile_path.is_file() {
            self.set_status("找不到既有設定檔，請先使用「螢幕框選建模」建立第一份 Profile。", true);
            return;
        }
        let Some(mon) = self.monitors.get(self.selected_monitor_idx).cloned() else {
            self.set_status("找不到可用的顯示器。", true);
            return;
        };

        let profile_path = self.profile_path.clone();
        let templates_dir = self.templates_dir.clone();
        let auto_align = self.auto_align_roi;
        let init_grid = (
            self.manual_grid_rows.clamp(1, 40),
            self.manual_grid_cols.clamp(1, 40),
        );
        let (tx, rx) = mpsc::channel();
        self.studio_rx = Some(rx);
        self.studio_busy = true;
        self.should_restore_window = true;
        self.set_status(
            if auto_align {
                "正在開啟追加物件框選視窗…"
            } else {
                "精準追加模式：拖曳框選棋盤，W/S 調列、A/D 調欄、方向鍵微調，Enter 確認（±半格輔助對齊）"
            },
            false,
        );

        thread::spawn(move || {
            thread::sleep(Duration::from_millis(260));
            let res = (|| -> anyhow::Result<Option<(BoardEditorData, studio::augment::Summary)>> {
                let (img, rough, manual_grid) = if auto_align {
                    let Some((s, r)) = select_roi_on_monitor(&mon, None)? else {
                        return Ok(None);
                    };
                    (s, r, None)
                } else {
                    let Some((s, r, g)) = select_roi_on_monitor_interactive(&mon, None, init_grid)?
                    else {
                        return Ok(None);
                    };
                    (s, r, Some(g))
                };
                let out = augment_board_and_save(
                    &img,
                    rough,
                    None,
                    manual_grid,
                    &profile_path,
                    &templates_dir,
                )?;
                Ok(Some(out))
            })();
            let msg = match res {
                Ok(Some((data, sum))) => {
                    let s = format!(
                        "追加完成：{}×{}，已知 {} 格，新增 {} 種物件 ({:?})",
                        sum.rows,
                        sum.cols,
                        sum.known,
                        sum.new_ids.len(),
                        sum.new_ids
                    );
                    StudioBgMsg::Done {
                        data,
                        status: s,
                        board_source: Some("追加物件"),
                        switch_to_studio: true,
                    }
                }
                Ok(None) => StudioBgMsg::Cancelled("已取消追加物件。".into()),
                Err(e) => StudioBgMsg::Error(format!("追加物件失敗：{e:#}")),
            };
            let _ = tx.send(msg);
        });
    }

    pub fn clear_all_modeling(&mut self) {
        match clear_modeling_data(&self.profile_path, &self.templates_dir) {
            Ok(()) => {
                self.editor_data = None;
                self.saved_boards.clear();
                self.active_board_idx = None;
                self.cell_textures.clear();
                self.template_textures.clear();
                self.selected_cells.clear();
                self.highlight_class_id = None;
                self.check_texture = None;
                self.check_summary = None;
                self.live_board = None;
                self.dirty = false;
                let msg = "已清理建模資料（game_profile.json、templates/ 與盤面紀錄）。";
                self.push_log(format!("[Studio] {msg}"));
                self.set_status(msg, false);
            }
            Err(e) => {
                self.set_status(format!("清理建模失敗：{e:#}"), true);
            }
        }
    }

    pub fn rematch_active_board(&mut self, ctx: &egui::Context) {
        if self.dirty {
            self.save_current_profile();
        }
        let Some(idx) = self.active_board_idx else { return };
        let Some(sb) = self.saved_boards.get_mut(idx) else { return };
        match rematch_saved_board(sb, &self.profile_path, &self.templates_dir) {
            Ok((matched, unmatched)) => {
                let cells = sb.cells.clone();
                if let Some(data) = &mut self.editor_data {
                    data.cells = cells;
                }
                self.selected_cells.clear();
                self.highlight_class_id = None;
                if let Some(data) = &self.editor_data {
                    for c in &data.cells {
                        let tex =
                            rgb_to_texture(ctx, format!("cell_{}_{}_{}", idx, c.row, c.col), &c.image);
                        self.cell_textures.insert((c.row, c.col), tex);
                    }
                }
                let msg = format!(
                    "已用目前模板庫重新辨識此盤面：比對成功 {} 格，未比對 {} 格",
                    matched, unmatched
                );
                self.push_log(format!("[Studio] {msg}"));
                self.set_status(msg, false);
            }
            Err(e) => {
                self.set_status(format!("重新辨識失敗：{e:#}"), true);
            }
        }
    }

    pub fn start_studio_reaim(&mut self) {
        if !self.profile_path.is_file() {
            self.set_status("找不到既有設定檔，請先建立 Profile。", true);
            return;
        }
        let Some(mon) = self.monitors.get(self.selected_monitor_idx).cloned() else {
            self.set_status("找不到可用的顯示器。", true);
            return;
        };
        let initial = self.editor_data.as_ref().map(|d| {
            let r = d.roi;
            let cx = r.x + r.w / 2;
            let cy = r.y + r.h / 2;
            let on_this = cx >= mon.x as i64
                && cx < mon.x as i64 + mon.w as i64
                && cy >= mon.y as i64
                && cy < mon.y as i64 + mon.h as i64;
            if on_this {
                Roi { x: r.x - mon.x as i64, y: r.y - mon.y as i64, w: r.w, h: r.h }
            } else {
                let w = r.w.min(mon.w as i64 - 40).max(100);
                let h = r.h.min(mon.h as i64 - 40).max(100);
                Roi { x: (mon.w as i64 - w) / 2, y: (mon.h as i64 - h) / 2, w, h }
            }
        });

        let profile_path = self.profile_path.clone();
        let templates_dir = self.templates_dir.clone();
        let (tx, rx) = mpsc::channel();
        self.studio_rx = Some(rx);
        self.studio_busy = true;
        self.should_restore_window = true;
        self.set_status("請在螢幕上框選新的棋盤範圍（將自動透過辨識與模板重新歸納列數、欄數與 ROI）…", false);

        thread::spawn(move || {
            thread::sleep(Duration::from_millis(260));
            let res = (|| -> anyhow::Result<Option<studio::workflow::ReaimResult>> {
                let Some((screen, rough)) =
                    select_roi_on_monitor_with_grid(&mon, initial, None)?
                else {
                    return Ok(None);
                };
                let out = reaim_profile_roi(&screen, &mon, rough, &profile_path, &templates_dir)?;
                Ok(Some(out))
            })();
            let msg = match res {
                Ok(Some(r)) => {
                    let dim_info = if (r.old_rows, r.old_cols) != (r.new_rows, r.new_cols) {
                        format!("格數 {}×{} → {}×{}", r.old_rows, r.old_cols, r.new_rows, r.new_cols)
                    } else {
                        format!("格數 {}×{}", r.new_rows, r.new_cols)
                    };
                    let s = format!(
                        "重新對準完成！{}，新 ROI ({},{},{}×{})，縮放 {:.2}x/{:.2}x，可信度 {:.0}%，即時更新 {} 種模板",
                        dim_info,
                        r.new_roi.x,
                        r.new_roi.y,
                        r.new_roi.w,
                        r.new_roi.h,
                        r.fx,
                        r.fy,
                        r.confidence * 100.0,
                        r.updated_ids.len()
                    );
                    StudioBgMsg::Done {
                        data: r.editor_data,
                        status: s,
                        board_source: None,
                        switch_to_studio: false,
                    }
                }
                Ok(None) => StudioBgMsg::Cancelled("已取消重新對準 ROI。".into()),
                Err(e) => StudioBgMsg::Error(format!("重新對準 ROI 失敗：{e:#}")),
            };
            let _ = tx.send(msg);
        });
    }

    // ── Board / Template Editing Helpers ─────────────────────────────────────

    pub fn apply_selected_cells_kind(&mut self, kind: CellKind, id: i64) {
        let Some(data) = &mut self.editor_data else { return };
        let mut affected_ids: BTreeSet<i64> = BTreeSet::new();
        for &(r, c) in &self.selected_cells {
            if let Some(cell) = data.cells.get(r * data.cols + c) {
                if cell.kind == CellKind::Matchable && cell.id > 0 {
                    affected_ids.insert(cell.id);
                    affected_ids.insert(data.root_of(cell.id));
                }
            }
        }
        for &(r, c) in &self.selected_cells {
            if let Some(cell) = data.cells.get_mut(r * data.cols + c) {
                cell.kind = kind;
                cell.id = id;
                cell.edited = cell.kind != cell.orig_kind || cell.id != cell.orig_id;
            }
        }

        // Automatically prune any affected matchable class that now has 0 cells across all boards
        let mut pruned_ids: Vec<i64> = Vec::new();
        if !affected_ids.is_empty() {
            let mut still_used: BTreeSet<i64> = BTreeSet::new();
            for c in &data.cells {
                if c.kind == CellKind::Matchable && c.id > 0 {
                    still_used.insert(c.id);
                    still_used.insert(data.root_of(c.id));
                }
            }
            for (idx, sb) in self.saved_boards.iter().enumerate() {
                if self.active_board_idx == Some(idx) {
                    continue;
                }
                for c in &sb.cells {
                    if c.kind == CellKind::Matchable && c.id > 0 {
                        still_used.insert(c.id);
                        still_used.insert(data.root_of(c.id));
                    }
                }
            }

            let to_remove: BTreeSet<i64> = affected_ids
                .into_iter()
                .filter(|cid| !still_used.contains(cid))
                .collect();

            if !to_remove.is_empty() {
                for t in &data.templates {
                    let remove_this = to_remove.contains(&t.id)
                        || t.merged_into.map(|m| to_remove.contains(&m)).unwrap_or(false);
                    if remove_this {
                        if !t.is_new && !t.file.is_empty() {
                            self.pending_deleted_files.push(t.file.clone());
                        }
                        for af in &t.extra_adapted_files {
                            self.pending_deleted_files.push(af.clone());
                        }
                        pruned_ids.push(t.id);
                    }
                }
                let pruned_set: BTreeSet<i64> = pruned_ids.iter().copied().collect();
                data.templates.retain(|t| !pruned_set.contains(&t.id));
                for t in &mut data.templates {
                    if let Some(m) = t.merged_into {
                        if pruned_set.contains(&m) {
                            t.merged_into = None;
                        }
                    }
                }
                for pid in &pruned_ids {
                    self.template_textures.remove(pid);
                    if self.highlight_class_id == Some(*pid) {
                        self.highlight_class_id = None;
                    }
                }
            }
        }

        self.dirty = true;
        if !pruned_ids.is_empty() {
            self.set_status(
                format!(
                    "已更新選取格子，並自動從類別模板庫移除 {} 個已無對應格子的類別（請點上方「💾 儲存到專案」）",
                    pruned_ids.len()
                ),
                false,
            );
        }
    }

    pub fn revert_selected_cells(&mut self) {
        let Some(data) = &mut self.editor_data else { return };
        for &(r, c) in &self.selected_cells {
            if let Some(cell) = data.cells.get_mut(r * data.cols + c) {
                cell.kind = cell.orig_kind;
                cell.id = cell.orig_id;
                cell.edited = false;
            }
        }
        self.dirty = true;
    }

    pub fn create_class_from_selected(&mut self, ctx: &egui::Context, as_obstacle: bool) {
        let Some(&(r0, c0)) = self.selected_cells.iter().next() else { return };
        let Some(data) = &mut self.editor_data else { return };
        let Some(first_img) = data.cells.get(r0 * data.cols + c0).map(|c| c.image.clone()) else {
            return;
        };
        let new_id = data.next_template_id();
        let tpl_img = resize(&first_img, 45, 45);
        let tdir_str = self.templates_dir.to_string_lossy().replace('\\', "/");
        let file = format!("{}/{}.png", tdir_str.trim_end_matches('/'), new_id);

        let tex = rgb_to_texture(ctx, format!("tpl_{new_id}"), &tpl_img);
        self.template_textures.insert(new_id, tex);
        data.templates.push(EditorTemplate {
            id: new_id,
            file,
            image: tpl_img,
            is_obstacle: as_obstacle,
            merged_into: None,
            is_new: true,
            extra_adapted_files: Vec::new(),
        });
        for &(r, c) in &self.selected_cells {
            if let Some(cell) = data.cells.get_mut(r * data.cols + c) {
                cell.kind = if as_obstacle { CellKind::Obstacle } else { CellKind::Matchable };
                cell.id = if as_obstacle { -1 } else { new_id };
                cell.edited = true;
            }
        }
        self.assign_class_id = new_id;
        self.dirty = true;
        self.set_status(
            format!(
                "已建立新{} #{}（請點上方「💾 儲存到專案」）",
                if as_obstacle { "障礙物樣本" } else { "磚塊類別" },
                new_id
            ),
            false,
        );
    }

    pub fn add_template_from_file(&mut self, ctx: &egui::Context, as_obstacle: bool) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("圖片檔案", &["png", "jpg", "jpeg", "bmp", "webp"])
            .pick_file()
        else {
            return;
        };
        let Ok(opened) = image::open(&path) else {
            self.set_status(format!("無法讀取圖片 {:?}", path), true);
            return;
        };
        let Some(data) = &mut self.editor_data else { return };
        let img = resize(&Image::from_rgb(&opened.to_rgb8()), 45, 45);
        let new_id = data.next_template_id();
        let tdir_str = self.templates_dir.to_string_lossy().replace('\\', "/");
        let file = format!("{}/{}.png", tdir_str.trim_end_matches('/'), new_id);
        let tex = rgb_to_texture(ctx, format!("tpl_{new_id}"), &img);
        self.template_textures.insert(new_id, tex);
        data.templates.push(EditorTemplate {
            id: new_id,
            file,
            image: img,
            is_obstacle: as_obstacle,
            merged_into: None,
            is_new: true,
            extra_adapted_files: Vec::new(),
        });
        self.dirty = true;
        self.set_status(
            format!("已新增模板 #{}（請點上方「💾 儲存到專案」）", new_id),
            false,
        );
    }

    // ── Engine Actions ───────────────────────────────────────────────────────

    pub fn start_engine(&mut self) {
        if !self.profile_path.is_file() {
            self.set_status("找不到設定檔，請先建立或載入 game_profile.json。", true);
            return;
        }
        if self.dirty {
            self.save_current_profile();
        }
        let ctrl = EngineControl::default();
        let (tx, rx) = mpsc::channel();
        let opts = RunOptions {
            profile_path: self.profile_path.clone(),
            templates_dir: None,
            dry_run: false,
            wait_for_f8: self.wait_for_f8,
            max_moves: self.use_max_moves.then_some(self.max_moves),
            move_delay_ms: self.move_delay_ms,
        };
        self.engine_ctrl = Some(ctrl.clone());
        self.engine_rx = Some(rx);
        self.show_check_image = false;
        self.engine_state = if self.wait_for_f8 {
            EngineState::WaitingForStart
        } else {
            EngineState::Running
        };

        let tx_err = tx.clone();
        thread::spawn(move || {
            if let Err(e) = run_solver_loop(opts, ctrl, tx) {
                let _ = tx_err.send(EngineEvent::Log(format!("[錯誤] {e:#}")));
                let _ = tx_err.send(EngineEvent::StateChanged(EngineState::Error(format!("{e:#}"))));
            }
        });
    }

    pub fn engine_start_now(&mut self) {
        if let Some(ctrl) = &self.engine_ctrl {
            ctrl.start_now.store(true, Ordering::Relaxed);
        }
    }

    pub fn toggle_engine_pause(&mut self) {
        if let Some(ctrl) = &self.engine_ctrl {
            let next = !ctrl.pause.load(Ordering::Relaxed);
            ctrl.pause.store(next, Ordering::Relaxed);
        }
    }

    pub fn stop_engine(&mut self) {
        if let Some(ctrl) = &self.engine_ctrl {
            ctrl.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn run_engine_check(&mut self, ctx: &egui::Context) {
        if !self.profile_path.is_file() {
            self.set_status("找不到設定檔，請先建立或載入 game_profile.json。", true);
            return;
        }
        if self.dirty {
            self.save_current_profile();
        }
        match run_check_once(&self.profile_path, None) {
            Ok(res) => {
                let color_img = ColorImage::from_rgba_unmultiplied(
                    [res.width as usize, res.height as usize],
                    &res.annotated_rgba,
                );
                let tex = ctx.load_texture("engine_check", color_img, TextureOptions::LINEAR);
                self.check_texture = Some(tex);
                let summary = format!(
                    "辨識結果：磚塊 {} 格 ｜ 空格 {} ｜ 障礙物 {} ｜ 無法辨識 {}",
                    res.tiles, res.empty, res.obstacles, res.unknown
                );
                self.check_summary = Some(summary.clone());
                self.live_board = Some(LiveBoardSnapshot {
                    rows: res.rows,
                    cols: res.cols,
                    cells: res.cells,
                    remaining: res.tiles,
                    unknown: res.unknown,
                    total_moves: 0,
                    elapsed_ms: 0,
                    last_move: None,
                });
                self.show_check_image = true;
                self.push_log(format!("[Check] {summary}"));
                self.set_status(summary, false);
            }
            Err(e) => {
                let msg = format!("單次辨識檢查失敗：{e:#}");
                self.push_log(format!("[Check 錯誤] {e:#}"));
                self.set_status(msg, true);
            }
        }
    }

    fn poll_background_tasks(&mut self, ctx: &egui::Context) {
        // Minimize right after starting a screen snip so the game board isn't obscured
        if self.should_restore_window && self.studio_busy {
            // Only minimize on the frame it was launched; handled in start_studio_* via viewport cmd below
        }

        if let Some(rx) = &self.studio_rx {
            if let Ok(msg) = rx.try_recv() {
                self.studio_busy = false;
                self.studio_rx = None;
                if self.should_restore_window {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                    self.should_restore_window = false;
                }
                match msg {
                    StudioBgMsg::Done {
                        data,
                        status,
                        board_source,
                        switch_to_studio,
                    } => {
                        self.sync_active_board_to_history();
                        let new_snapshot = if let (Some(src), Some(bimg)) =
                            (board_source, data.board_image.clone())
                        {
                            if !data.cells.is_empty() {
                                let seq = self.saved_boards.len() + 1;
                                let label = format!(
                                    "盤面 #{seq} ({} {}×{})",
                                    if data.augment_mode { "追加物件" } else { src },
                                    data.rows,
                                    data.cols
                                );
                                let sb = SavedBoard {
                                    id: make_board_id(),
                                    label,
                                    rows: data.rows,
                                    cols: data.cols,
                                    augment_mode: data.augment_mode,
                                    cells: data.cells.clone(),
                                    board_image: bimg,
                                };
                                let _ = save_board_snapshot(&self.profile_path, &sb);
                                Some(sb)
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        self.load_editor_data(ctx, data);
                        if let Some(sb) = new_snapshot {
                            self.saved_boards.push(sb);
                            self.active_board_idx = Some(self.saved_boards.len() - 1);
                        } else if let Some(idx) = self.active_board_idx {
                            // Re-aim updated ROI/templates without replacing the active board view
                            self.active_board_idx = None;
                            self.select_saved_board(ctx, idx);
                        }
                        self.dirty = false;
                        self.push_log(format!("[Studio] {status}"));
                        self.set_status(status, false);
                        if switch_to_studio {
                            self.active_tab = Tab::Studio;
                        }
                    }
                    StudioBgMsg::Cancelled(s) => self.set_status(s, false),
                    StudioBgMsg::Error(e) => {
                        self.push_log(format!("[Studio 錯誤] {e}"));
                        self.set_status(e, true);
                    }
                }
            }
        }

        let mut engine_events = Vec::new();
        if let Some(rx) = &self.engine_rx {
            while let Ok(ev) = rx.try_recv() {
                engine_events.push(ev);
            }
        }
        let mut engine_done = false;
        for ev in engine_events {
            match ev {
                EngineEvent::Log(s) => self.push_log(s),
                EngineEvent::StateChanged(st) => {
                    if matches!(
                        st,
                        EngineState::Victory | EngineState::Stopped | EngineState::Error(_)
                    ) {
                        engine_done = true;
                    }
                    self.engine_state = st;
                }
                EngineEvent::BoardSnapshot {
                    rows,
                    cols,
                    cells,
                    remaining,
                    unknown,
                    total_moves,
                    elapsed_ms,
                    last_move,
                } => {
                    self.live_board = Some(LiveBoardSnapshot {
                        rows,
                        cols,
                        cells,
                        remaining,
                        unknown,
                        total_moves,
                        elapsed_ms,
                        last_move,
                    });
                }
            }
        }
        if engine_done {
            self.engine_rx = None;
            self.engine_ctrl = None;
        }
    }
}

impl eframe::App for LianLianKanApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let was_busy = self.studio_busy;
        self.poll_background_tasks(ctx);

        // Keep repainting while background tasks are active
        if self.studio_busy
            || matches!(
                self.engine_state,
                EngineState::WaitingForStart | EngineState::Running | EngineState::Paused
            )
        {
            ctx.request_repaint_after(Duration::from_millis(60));
        }

        // ── Top Bar: Navigation Tabs & Project File Controls ─────────────────
        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.active_tab, Tab::Engine, "🎯 執行引擎");
                ui.selectable_value(&mut self.active_tab, Tab::Studio, "📐 盤面建模與編輯");
                ui.selectable_value(&mut self.active_tab, Tab::Templates, "🧩 類別模板庫");
                ui.selectable_value(&mut self.active_tab, Tab::Settings, "⚙️ 引擎設定");

                ui.separator();

                let prof_label = self
                    .profile_path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "game_profile.json".into());
                ui.label(RichText::new(format!("Profile: {prof_label}")).small().color(Color32::LIGHT_GRAY));

                if ui.small_button("📂 開啟").on_hover_text("選擇 game_profile.json").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("JSON Profile", &["json"])
                        .pick_file()
                    {
                        self.profile_path = p;
                        if let Some(parent) = self.profile_path.parent() {
                            let cand = parent.join("templates");
                            if cand.is_dir() {
                                self.templates_dir = cand;
                            }
                        }
                        self.reload_profile(ctx);
                    }
                }
                if ui.small_button("🔄 重新載入").clicked() {
                    self.reload_profile(ctx);
                }

                let save_label = if self.dirty {
                    "💾 儲存到專案 *"
                } else {
                    "💾 儲存到專案"
                };
                let save_btn = if self.dirty {
                    egui::Button::new(RichText::new(save_label).strong().color(Color32::WHITE))
                        .fill(Color32::from_rgb(35, 134, 54))
                } else {
                    egui::Button::new(save_label)
                };
                if ui
                    .add_enabled(self.editor_data.is_some(), save_btn)
                    .on_hover_text("儲存 game_profile.json 與新模板")
                    .clicked()
                {
                    self.save_current_profile();
                }
            });
            ui.add_space(4.0);
        });

        // ── Bottom Status Bar ────────────────────────────────────────────────
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                let col = if self.status_is_error {
                    Color32::from_rgb(248, 81, 73)
                } else {
                    Color32::from_rgb(160, 175, 190)
                };
                ui.label(RichText::new(&self.status_msg).small().color(col));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new("全域快捷鍵：F8 開始/暫停 ｜ ESC 停止引擎")
                            .small()
                            .color(Color32::GRAY),
                    );
                });
            });
        });

        // ── Main Content Area ────────────────────────────────────────────────
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            Tab::Engine => ui_engine::show(self, ctx, ui),
            Tab::Studio => ui_studio::show(self, ctx, ui),
            Tab::Templates => ui_templates::show(self, ctx, ui),
            Tab::Settings => ui_settings::show(self, ui),
        });

        // Confirmation dialog for clearing modeling data
        if self.confirm_clear_modeling {
            let mut close = false;
            let mut do_clear = false;
            egui::Window::new("⚠ 確認清理建模資料")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label("確定要清理目前的建模資料嗎？");
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(
                            "這將會刪除 game_profile.json、templates/ 模板資料夾與所有已保留的盤面紀錄。",
                        )
                        .small()
                        .color(Color32::from_rgb(248, 130, 120)),
                    );
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let del_btn = egui::Button::new(
                            RichText::new("🗑 確定清理").strong().color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(200, 50, 50));
                        if ui.add(del_btn).clicked() {
                            do_clear = true;
                            close = true;
                        }
                        if ui.button("取消").clicked() {
                            close = true;
                        }
                    });
                });
            if do_clear {
                self.clear_all_modeling();
            }
            if close {
                self.confirm_clear_modeling = false;
            }
        }

        // If a screen snip was just kicked off during this frame, minimize so the game board is visible
        if !was_busy && self.studio_busy && self.should_restore_window {
            ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
        }
    }
}

fn rgb_to_texture(ctx: &egui::Context, name: String, img: &Image) -> TextureHandle {
    let color_img = ColorImage::from_rgb([img.w, img.h], &img.data);
    ctx.load_texture(name, color_img, TextureOptions::LINEAR)
}
