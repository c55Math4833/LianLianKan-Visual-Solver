use crate::{
    board::{EMPTY, OBSTACLE, UNKNOWN},
    capture::create_capturer,
    Controller, GameProfile, Matcher, MatcherConfig, Point, Solver, SolverConfig,
};
use anyhow::{Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::Sender,
    Arc,
};
use std::thread::sleep;
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

const VK_ESCAPE: i32 = 0x1B;
const VK_F8: i32 = 0x77;

fn check_key_pressed(vk: i32) -> bool {
    #[cfg(windows)]
    unsafe {
        (GetAsyncKeyState(vk) as u16 & 0x8000) != 0
    }
    #[cfg(not(windows))]
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineState {
    Idle,
    WaitingForStart,
    Running,
    Paused,
    Victory,
    Stopped,
    Error(String),
}

#[derive(Debug, Clone)]
pub enum EngineEvent {
    Log(String),
    StateChanged(EngineState),
    BoardSnapshot {
        rows: usize,
        cols: usize,
        cells: Vec<i32>,
        remaining: usize,
        unknown: usize,
        total_moves: usize,
        elapsed_ms: u64,
        last_move: Option<(Point, Point, i32)>,
    },
}

#[derive(Debug, Clone)]
pub struct EngineControl {
    pub stop: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
    pub start_now: Arc<AtomicBool>,
}

impl Default for EngineControl {
    fn default() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            start_now: Arc::new(AtomicBool::new(false)),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub profile_path: PathBuf,
    pub templates_dir: Option<PathBuf>,
    pub dry_run: bool,
    pub wait_for_f8: bool,
    pub max_moves: Option<usize>,
    pub move_delay_ms: u64,
}

#[derive(Debug, Clone)]
pub struct CheckResult {
    pub width: u32,
    pub height: u32,
    pub annotated_rgba: Vec<u8>,
    pub rows: usize,
    pub cols: usize,
    pub cells: Vec<i32>,
    pub tiles: usize,
    pub empty: usize,
    pub obstacles: usize,
    pub unknown: usize,
}

fn load_matcher_for_profile(
    profile: &GameProfile,
    profile_path: &Path,
    templates_dir: Option<&Path>,
    log: &mut dyn FnMut(String),
) -> Result<Matcher> {
    let tmpl_dir = templates_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from(&profile.matcher.template_dir));

    let mut matcher = Matcher::new(MatcherConfig {
        threshold: profile.matcher.threshold,
        empty_variance_threshold: profile.matcher.empty_variance_threshold,
        ..Default::default()
    });

    let mut from_profile = 0;
    if !profile.tile_mapping.is_empty() && templates_dir.is_none() {
        let pdir = profile_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        from_profile = matcher.load_templates_from_profile(&profile.tile_mapping, &pdir, &tmpl_dir);
        log(format!("[Matcher] 從 profile tile_mapping 載入 {} 張模板", from_profile));
    }
    if from_profile == 0 {
        if tmpl_dir.exists() {
            let count = matcher.load_templates_from_dir(&tmpl_dir)?;
            log(format!("[Matcher] 從 {:?} 載入 {} 張模板", tmpl_dir, count));
        } else {
            log(format!("[Matcher] 警告：找不到模板資料夾 {:?}", tmpl_dir));
        }
    }
    Ok(matcher)
}

pub fn run_check_once(profile_path: &Path, templates_dir: Option<&Path>) -> Result<CheckResult> {
    let profile = GameProfile::load_from_file(profile_path)
        .with_context(|| format!("無法讀取設定檔 {:?}", profile_path))?;
    let mut noop = |_s: String| {};
    let matcher = load_matcher_for_profile(&profile, profile_path, templates_dir, &mut noop)?;
    let mut capturer = create_capturer();
    let roi = &profile.board.roi;
    let img = capturer.capture_roi(roi.x, roi.y, roi.width, roi.height)?;
    let (rows, cols) = (profile.board.rows, profile.board.cols);
    let board = matcher.match_board_image(&img, rows, cols)?;
    let mut out = image::RgbaImage::from_raw(img.width(), img.height(), img.as_raw().clone())
        .context("無法建立預覽影像")?;
    let (cw, ch) = (img.width() as f64 / cols as f64, img.height() as f64 / rows as f64);
    let (mut tiles, mut empty, mut obstacles, mut unknown) = (0, 0, 0, 0);
    for r in 0..rows {
        for c in 0..cols {
            let id = board.get(r as i32, c as i32).unwrap_or(UNKNOWN);
            let col = match id {
                EMPTY => {
                    empty += 1;
                    [60, 120, 255, 255]
                }
                OBSTACLE => {
                    obstacles += 1;
                    [255, 160, 0, 255]
                }
                UNKNOWN => {
                    unknown += 1;
                    [255, 0, 0, 255]
                }
                _ => {
                    tiles += 1;
                    [0, 220, 0, 255]
                }
            };
            let (x0, y0) = ((c as f64 * cw) as u32, (r as f64 * ch) as u32);
            let (x1, y1) = (
                (((c + 1) as f64 * cw) as u32).min(img.width().saturating_sub(1)),
                (((r + 1) as f64 * ch) as u32).min(img.height().saturating_sub(1)),
            );
            for x in x0..=x1 {
                out.put_pixel(x, y0, image::Rgba(col));
                out.put_pixel(x, y1, image::Rgba(col));
            }
            for y in y0..=y1 {
                out.put_pixel(x0, y, image::Rgba(col));
                out.put_pixel(x1, y, image::Rgba(col));
            }
        }
    }
    Ok(CheckResult {
        width: out.width(),
        height: out.height(),
        annotated_rgba: out.into_raw(),
        rows,
        cols,
        cells: board.cells,
        tiles,
        empty,
        obstacles,
        unknown,
    })
}

pub fn run_solver_loop(opts: RunOptions, ctrl: EngineControl, tx: Sender<EngineEvent>) -> Result<()> {
    let send_log = |msg: String| {
        let _ = tx.send(EngineEvent::Log(msg));
    };
    let send_state = |st: EngineState| {
        let _ = tx.send(EngineEvent::StateChanged(st));
    };

    let profile = GameProfile::load_from_file(&opts.profile_path)
        .with_context(|| format!("無法讀取設定檔 {:?}", opts.profile_path))?;

    let mut log_fn = |s: String| send_log(s);
    let mut matcher = load_matcher_for_profile(
        &profile,
        &opts.profile_path,
        opts.templates_dir.as_deref(),
        &mut log_fn,
    )?;

    let resolved_templates_dir = opts.templates_dir.clone().unwrap_or_else(|| {
        let pdir = opts
            .profile_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let cand = pdir.join(&profile.matcher.template_dir);
        if cand.is_dir() { cand } else { PathBuf::from(&profile.matcher.template_dir) }
    });

    let solver = Solver::with_config(SolverConfig {
        allow_outer_path: profile.rules.allow_outer_path,
        ..Default::default()
    });
    send_log(format!(
        "[Engine] 棋盤 {}x{}，ROI: ({}, {}, {}x{})，外圍路徑: {}，動態改進模板: {}",
        profile.board.rows,
        profile.board.cols,
        profile.board.roi.x,
        profile.board.roi.y,
        profile.board.roi.width,
        profile.board.roi.height,
        if profile.rules.allow_outer_path { "允許" } else { "禁止" },
        if profile.matcher.auto_adapt {
            format!("開啟（每類上限 {} 張）", profile.matcher.max_samples_per_class.clamp(1, 5))
        } else {
            "關閉".into()
        }
    ));
    if opts.dry_run {
        send_log("[Engine] Dry-Run 模擬模式（不會注入滑鼠點擊）".into());
    }

    let controller = Controller::new(profile.timing.click_interval_ms);
    let mut capturer = create_capturer();

    if opts.wait_for_f8 {
        send_state(EngineState::WaitingForStart);
        send_log("[Engine] 等待中：請切換到遊戲視窗，按 [F8] 開始（或點 GUI 立即開始 / [ESC] 取消）".into());
        while check_key_pressed(VK_F8) || check_key_pressed(VK_ESCAPE) {
            if ctrl.stop.load(Ordering::Relaxed) {
                send_state(EngineState::Stopped);
                return Ok(());
            }
            sleep(Duration::from_millis(20));
        }
        loop {
            if ctrl.stop.load(Ordering::Relaxed) || check_key_pressed(VK_ESCAPE) {
                send_log("[Engine] 已取消，未開始執行。".into());
                send_state(EngineState::Stopped);
                return Ok(());
            }
            if ctrl.start_now.swap(false, Ordering::Relaxed) || check_key_pressed(VK_F8) {
                while check_key_pressed(VK_F8) {
                    sleep(Duration::from_millis(20));
                }
                sleep(Duration::from_millis(250));
                break;
            }
            sleep(Duration::from_millis(30));
        }
    }

    send_state(EngineState::Running);
    send_log("[Engine] 開始執行！（[F8] 暫停/繼續，[ESC] 結束）".into());

    let mut total_moves = 0usize;
    let start_time = Instant::now();
    let mut failed_pairs: HashSet<(Point, Point)> = HashSet::new();
    let mut pair_fail_counts: HashMap<(Point, Point), u8> = HashMap::new();
    let mut stuck_logged = false;
    let pair_key = |a: Point, b: Point| if a <= b { (a, b) } else { (b, a) };
    let mut last_signature: Vec<i32> = Vec::new();
    let mut last_unknown_report: Vec<Point> = Vec::new();
    let mut last_move: Option<(Point, Point, i32)> = None;
    let mut was_paused = false;
    let mut prev_roi_img: Option<image::RgbaImage> = None;

    loop {
        if ctrl.stop.load(Ordering::Relaxed) || check_key_pressed(VK_ESCAPE) {
            send_log("[Engine] 偵測到停止指令 / ESC，結束執行。".into());
            send_state(EngineState::Stopped);
            break;
        }

        if check_key_pressed(VK_F8) {
            let next = !ctrl.pause.load(Ordering::Relaxed);
            ctrl.pause.store(next, Ordering::Relaxed);
            sleep(Duration::from_millis(300));
        }

        let paused = ctrl.pause.load(Ordering::Relaxed);
        if paused != was_paused {
            was_paused = paused;
            if paused {
                send_log("[Engine] 已暫停（再按 F8 或點擊「繼續」恢復）".into());
                send_state(EngineState::Paused);
            } else {
                send_log("[Engine] 已恢復執行".into());
                send_state(EngineState::Running);
            }
        }
        if paused {
            sleep(Duration::from_millis(50));
            continue;
        }

        if let Some(limit) = opts.max_moves {
            if total_moves >= limit {
                send_log(format!("[Engine] 已達最大步數上限 ({})", limit));
                send_state(EngineState::Stopped);
                break;
            }
        }

        let roi_img = match capturer.capture_roi(
            profile.board.roi.x,
            profile.board.roi.y,
            profile.board.roi.width,
            profile.board.roi.height,
        ) {
            Ok(img) => img,
            Err(e) => {
                send_log(format!("[Capture] 截圖失敗: {:?}", e));
                sleep(Duration::from_millis(100));
                continue;
            }
        };

        let mut board = match matcher.match_board_image(
            &roi_img,
            profile.board.rows,
            profile.board.cols,
        ) {
            Ok(b) => b,
            Err(e) => {
                send_log(format!("[Matcher] 盤面辨識失敗: {:?}", e));
                sleep(Duration::from_millis(100));
                continue;
            }
        };

        if board.cells != last_signature {
            failed_pairs.clear();
            pair_fail_counts.clear();
            stuck_logged = false;
            last_signature = board.cells.clone();
        }

        let unknown = board.unknown_points();
        if unknown != last_unknown_report {
            if !unknown.is_empty() {
                send_log(format!(
                    "[Matcher] {} 格無法辨識（視為阻擋）: {:?}",
                    unknown.len(),
                    unknown.iter().map(|p| (p.row, p.col)).collect::<Vec<_>>()
                ));
            }
            last_unknown_report = unknown.clone();
        }

        let remaining = board.remaining_tiles_count();
        let _ = tx.send(EngineEvent::BoardSnapshot {
            rows: profile.board.rows,
            cols: profile.board.cols,
            cells: board.cells.clone(),
            remaining,
            unknown: unknown.len(),
            total_moves,
            elapsed_ms: start_time.elapsed().as_millis() as u64,
            last_move,
        });

        if remaining == 0 && !unknown.is_empty() {
            sleep(Duration::from_millis(200));
            continue;
        }
        if remaining == 0 {
            send_log(format!(
                "🎉 [完成] 所有磚塊已消除！耗時 {:.2}s，共 {} 步。",
                start_time.elapsed().as_secs_f64(),
                total_moves
            ));
            send_state(EngineState::Victory);
            break;
        }

        let mut best_match = solver
            .find_all_matches(&board)
            .into_iter()
            .find(|c| !failed_pairs.contains(&pair_key(c.p1, c.p2)));

        if best_match.is_none() && profile.rules.ignore_obstacles_when_stuck {
            let relaxed = board.without_obstacles();
            if relaxed.cells != board.cells {
                best_match = solver
                    .find_all_matches(&relaxed)
                    .into_iter()
                    .find(|c| !failed_pairs.contains(&pair_key(c.p1, c.p2)));
                if let Some(m) = &best_match {
                    send_log(format!(
                        "[Fallback] 無一般解，嘗試忽略障礙物: {} <-> {} (Tile #{})",
                        m.p1, m.p2, m.tile_id
                    ));
                }
            }
        }
        if best_match.is_none() && profile.rules.ignore_obstacles_when_stuck {
            let relaxed_unk = board.without_obstacles_and_unknown();
            if relaxed_unk.cells != board.cells {
                best_match = solver
                    .find_all_matches(&relaxed_unk)
                    .into_iter()
                    .find(|c| !failed_pairs.contains(&pair_key(c.p1, c.p2)));
                if let Some(m) = &best_match {
                    send_log(format!(
                        "[Fallback] 無一般解，嘗試穿過未知格 (?): {} <-> {} (Tile #{})",
                        m.p1, m.p2, m.tile_id
                    ));
                }
            }
        }

        // Pre-click recheck + Gate 1 (pre-click snapshot) & Gate 2 (double-frame stability check)
        let mut pre_click_pair: Option<(image::RgbaImage, image::RgbaImage, bool)> = None;
        let mut matched_tpl_indices: [Option<usize>; 2] = [None, None];
        if let (Some(m), false) = (&best_match, opts.dry_run) {
            let mut still_valid = true;
            let mut crops: Vec<image::RgbaImage> = Vec::with_capacity(2);
            let mut both_static = true;
            for (k, p) in [m.p1, m.p2].iter().enumerate() {
                let (x, y, w, h) = Controller::calculate_cell_rect(&profile, *p);
                match capturer.capture_roi(x, y, w, h) {
                    Ok(img) => {
                        let (id, _, tpl_idx) =
                            matcher.match_cell_detailed(&image::DynamicImage::ImageRgba8(img.clone()));
                        if id != m.tile_id {
                            still_valid = false;
                        } else {
                            matched_tpl_indices[k] = tpl_idx;
                            // Gate 2: compare against the earlier board scan crop (and previous frame if available)
                            if let Some(scan_crop) = Matcher::crop_board_cell(
                                &roi_img,
                                profile.board.rows,
                                profile.board.cols,
                                p.row as usize,
                                p.col as usize,
                            ) {
                                if matcher.cell_mean_abs_diff(&scan_crop, &img) >= 3.0 {
                                    both_static = false;
                                }
                                if let Some(prev) = &prev_roi_img {
                                    if let Some(prev_crop) = Matcher::crop_board_cell(
                                        prev,
                                        profile.board.rows,
                                        profile.board.cols,
                                        p.row as usize,
                                        p.col as usize,
                                    ) {
                                        if matcher.cell_mean_abs_diff(&scan_crop, &prev_crop) >= 3.0 {
                                            both_static = false;
                                        }
                                    }
                                }
                            } else {
                                both_static = false;
                            }
                            crops.push(img);
                        }
                    }
                    Err(_) => still_valid = false,
                }
            }
            if !still_valid {
                send_log(format!(
                    "[Recheck] {} <-> {} 已非 Tile #{}，略過並重新掃描",
                    m.p1, m.p2, m.tile_id
                ));
                let key = pair_key(m.p1, m.p2);
                *pair_fail_counts.entry(key).or_insert(0) += 1;
                failed_pairs.insert(key);
                prev_roi_img = Some(roi_img);
                sleep(Duration::from_millis(60));
                continue;
            }
            if crops.len() == 2 {
                pre_click_pair = Some((crops[0].clone(), crops[1].clone(), both_static));
            }
        }

        prev_roi_img = Some(roi_img);

        match best_match {
            Some(m) => {
                send_log(format!(
                    "[步 #{:03}] 消除 Tile #{:2}: {} <-> {} ({:?}, 剩餘 {})",
                    total_moves + 1,
                    m.tile_id,
                    m.p1,
                    m.p2,
                    m.match_type,
                    remaining
                ));
                last_move = Some((m.p1, m.p2, m.tile_id));

                if !opts.dry_run {
                    match controller.execute_pair_and_verify(
                        &mut *capturer,
                        &matcher,
                        &profile,
                        m.p1,
                        m.p2,
                    ) {
                        Ok(true) => {
                            total_moves += 1;
                            if profile.matcher.auto_adapt {
                                if let Some((c1, c2, true)) = &pre_click_pair {
                                    if let Some(msg) = matcher.record_match_success(
                                        m.tile_id,
                                        c1,
                                        c2,
                                        profile.matcher.max_samples_per_class,
                                        &opts.profile_path,
                                        &resolved_templates_dir,
                                    ) {
                                        send_log(msg);
                                    }
                                }
                            }
                        }
                        Ok(false) => {
                            send_log(format!(
                                "[驗證逾時] {} <-> {} 未消除，略過此配對並重掃",
                                m.p1, m.p2
                            ));
                            let key = pair_key(m.p1, m.p2);
                            *pair_fail_counts.entry(key).or_insert(0) += 1;
                            failed_pairs.insert(key);
                            if profile.matcher.auto_adapt {
                                // Track failures on adapted templates (reverse index order if pruning)
                                let mut idxs: Vec<usize> = matched_tpl_indices
                                    .into_iter()
                                    .flatten()
                                    .collect();
                                idxs.sort_unstable();
                                idxs.dedup();
                                for ti in idxs.into_iter().rev() {
                                    if let Some(msg) = matcher.record_match_failure(
                                        m.tile_id,
                                        Some(ti),
                                        &opts.profile_path,
                                    ) {
                                        send_log(msg);
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            send_log(format!("[點擊錯誤] {:?}", e));
                            let key = pair_key(m.p1, m.p2);
                            *pair_fail_counts.entry(key).or_insert(0) += 1;
                            failed_pairs.insert(key);
                        }
                    }
                } else {
                    board.set_point(m.p1, EMPTY);
                    board.set_point(m.p2, EMPTY);
                    total_moves += 1;
                }

                sleep(Duration::from_millis(opts.move_delay_ms));
            }
            None => {
                // Allow at most 1 retry per pair on an unchanged board (for transient animations);
                // pairs that already failed >= 2 times stay locked out until the board changes.
                let prev_len = failed_pairs.len();
                failed_pairs.retain(|k| pair_fail_counts.get(k).copied().unwrap_or(0) >= 2);
                if failed_pairs.len() == prev_len {
                    if !stuck_logged {
                        send_log(format!(
                            "[Engine] 找不到合法連線（剩餘 {} 格，已略過 {} 組無效配對），等待畫面變化…",
                            remaining,
                            failed_pairs.len()
                        ));
                        stuck_logged = true;
                    }
                }
                sleep(Duration::from_millis(200));
            }
        }
    }

    Ok(())
}
