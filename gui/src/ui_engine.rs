use crate::app::LianLianKanApp;
use egui::{Color32, RichText, Stroke, Vec2};
use engine::board::{EMPTY, OBSTACLE, UNKNOWN};
use engine::runner::EngineState;

pub fn show(app: &mut LianLianKanApp, ctx: &egui::Context, ui: &mut egui::Ui) {
    // ── Top Control Bar (fixed height) ───────────────────────────────────────
    egui::TopBottomPanel::top("engine_controls_bar")
        .frame(egui::Frame::group(ui.style()).inner_margin(10.0))
        .show_inside(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                let running = matches!(
                    app.engine_state,
                    EngineState::WaitingForStart | EngineState::Running | EngineState::Paused
                );

                if !running {
                    let start_btn = egui::Button::new(
                        RichText::new("▶ 啟動引擎").strong().color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(31, 111, 235));
                    if ui.add(start_btn).clicked() {
                        app.start_engine();
                    }
                } else {
                    if app.engine_state == EngineState::WaitingForStart {
                        let go_btn = egui::Button::new(
                            RichText::new("⚡ 立即開始 (略過等待 F8)")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(Color32::from_rgb(35, 134, 54));
                        if ui.add(go_btn).clicked() {
                            app.engine_start_now();
                        }
                    } else {
                        let paused = app.engine_state == EngineState::Paused;
                        let label = if paused { "▶ 繼續 (F8)" } else { "⏸ 暫停 (F8)" };
                        if ui.button(label).clicked() {
                            app.toggle_engine_pause();
                        }
                    }
                    let stop_btn = egui::Button::new(
                        RichText::new("⏹ 停止 (ESC)").strong().color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(200, 50, 50));
                    if ui.add(stop_btn).clicked() {
                        app.stop_engine();
                    }
                }

                ui.separator();

                if ui
                    .add_enabled(!running, egui::Button::new("🔍 單次辨識檢查 (Check)"))
                    .on_hover_text("擷取目前 ROI 一次，顯示格線對齊與各格辨識狀態（不點擊滑鼠）")
                    .clicked()
                {
                    app.run_engine_check(ctx);
                }

                ui.separator();

                ui.checkbox(&mut app.wait_for_f8, "啟動後等待按 F8")
                    .on_hover_text("勾選後會先待命，讓你切換到遊戲視窗再按 F8 開始消除");

                ui.separator();
                ui.label("每步延遲(ms):");
                ui.add(egui::DragValue::new(&mut app.move_delay_ms).range(0..=2000).speed(5));

                ui.checkbox(&mut app.use_max_moves, "步數上限:");
                if app.use_max_moves {
                    ui.add(egui::DragValue::new(&mut app.max_moves).range(1..=9999));
                }

                ui.separator();
                let log_btn_text = if app.show_engine_logs {
                    "▶ 收起執行紀錄".to_string()
                } else {
                    format!("📋 展開執行紀錄 ({})", app.logs.len())
                };
                if ui.button(log_btn_text).clicked() {
                    app.show_engine_logs = !app.show_engine_logs;
                }
            });

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                let (badge_text, badge_color) = match &app.engine_state {
                    EngineState::Idle => ("待命中", Color32::from_rgb(130, 140, 150)),
                    EngineState::WaitingForStart => (
                        "等待切到遊戲視窗按 [F8] 開始…",
                        Color32::from_rgb(210, 153, 34),
                    ),
                    EngineState::Running => {
                        ("執行中 (F8 暫停 / ESC 停止)", Color32::from_rgb(63, 185, 80))
                    }
                    EngineState::Paused => ("已暫停 (按 F8 繼續)", Color32::from_rgb(210, 153, 34)),
                    EngineState::Victory => ("🎉 全部消除完成！", Color32::from_rgb(63, 185, 80)),
                    EngineState::Stopped => ("已停止", Color32::from_rgb(150, 160, 170)),
                    EngineState::Error(e) => (e.as_str(), Color32::from_rgb(248, 81, 73)),
                };
                ui.label(
                    RichText::new(format!("狀態：{badge_text}"))
                        .strong()
                        .color(badge_color),
                );

                if let Some(snap) = &app.live_board {
                    ui.separator();
                    ui.label(format!(
                        "已執行 {} 步 ｜ 剩餘 {} 格 ｜ 未辨識 {} 格 ｜ 耗時 {:.1}s",
                        snap.total_moves,
                        snap.remaining,
                        snap.unknown,
                        snap.elapsed_ms as f64 / 1000.0
                    ));
                }
            });
        });

    // ── Right Panel: Independent Scrolling Log Console (collapsed by default) ─
    if app.show_engine_logs {
        egui::SidePanel::right("engine_log_panel")
            .resizable(true)
            .default_width(360.0)
            .min_width(240.0)
            .max_width(680.0)
            .frame(egui::Frame::group(ui.style()).inner_margin(8.0))
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("執行紀錄");
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("收起").clicked() {
                            app.show_engine_logs = false;
                        }
                        if ui.small_button("清除").clicked() {
                            app.logs.clear();
                        }
                    });
                });
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("engine_log_scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in &app.logs {
                            let color = if line.contains("錯誤")
                                || line.contains("失敗")
                                || line.contains("逾時")
                            {
                                Color32::from_rgb(248, 110, 100)
                            } else if line.contains("🎉") || line.contains("完成") {
                                Color32::from_rgb(86, 211, 100)
                            } else if line.contains("警告")
                                || line.contains("暫停")
                                || line.contains("等待")
                            {
                                Color32::from_rgb(227, 179, 65)
                            } else {
                                Color32::from_rgb(210, 218, 226)
                            };
                            ui.label(RichText::new(line).monospace().size(12.0).color(color));
                        }
                    });
            });
    }

    // ── Center Panel: Independent Live Board / Check Preview ─────────────────
    egui::CentralPanel::default()
        .frame(egui::Frame::group(ui.style()).inner_margin(8.0))
        .show_inside(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("即時盤面監控");
                if app.check_texture.is_some() {
                    ui.separator();
                    ui.selectable_value(&mut app.show_check_image, false, "矩陣視圖");
                    ui.selectable_value(&mut app.show_check_image, true, "辨識截圖 (Check)");
                }
            });
            ui.separator();

            if app.show_check_image {
                if let Some(tex) = &app.check_texture {
                    if let Some(info) = &app.check_summary {
                        ui.label(RichText::new(info).color(Color32::LIGHT_GRAY));
                        ui.label(
                            RichText::new(
                                "綠框=已辨識磚塊 ｜ 藍框=空格 ｜ 橘框=障礙物 ｜ 紅框=無法辨識",
                            )
                            .small()
                            .color(Color32::GRAY),
                        );
                    }
                    egui::ScrollArea::both()
                        .id_salt("engine_check_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let orig = tex.size_vec2();
                            let avail = ui.available_size();
                            let scale = (avail.x / orig.x)
                                .min(avail.y / orig.y)
                                .min(1.0)
                                .max(0.2);
                            ui.image((tex.id(), orig * scale));
                        });
                }
            } else if let Some(snap) = &app.live_board {
                let avail = ui.available_size();
                let spacing = 2.0_f32;
                let max_cell_w = ((avail.x - spacing * snap.cols as f32) / snap.cols.max(1) as f32).floor();
                let max_cell_h = ((avail.y - spacing * snap.rows as f32) / snap.rows.max(1) as f32).floor();
                let cell_sz = max_cell_w.min(max_cell_h).clamp(18.0, 38.0);

                egui::ScrollArea::both()
                    .id_salt("engine_board_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        egui::Grid::new("live_board_grid")
                            .spacing([spacing, spacing])
                            .show(ui, |ui| {
                                for r in 0..snap.rows {
                                    for c in 0..snap.cols {
                                        let id = snap.cells[r * snap.cols + c];
                                        let is_last = snap
                                            .last_move
                                            .map(|(p1, p2, _)| {
                                                (p1.row == r as i32 && p1.col == c as i32)
                                                    || (p2.row == r as i32 && p2.col == c as i32)
                                            })
                                            .unwrap_or(false);

                                        let (bg, fg, txt) = match id {
                                            EMPTY => (
                                                Color32::from_rgb(22, 27, 34),
                                                Color32::from_rgb(70, 80, 95),
                                                "·".to_string(),
                                            ),
                                            OBSTACLE => (
                                                Color32::from_rgb(90, 65, 25),
                                                Color32::from_rgb(255, 190, 80),
                                                "■".to_string(),
                                            ),
                                            UNKNOWN => (
                                                Color32::from_rgb(120, 30, 30),
                                                Color32::WHITE,
                                                "?".to_string(),
                                            ),
                                            v => {
                                                let hue = ((v as u32 * 53) % 360) as f32;
                                                let rgb = hsv_to_rgb(hue, 0.55, 0.38);
                                                (rgb, Color32::WHITE, v.to_string())
                                            }
                                        };

                                        let (rect, _) = ui.allocate_exact_size(
                                            Vec2::splat(cell_sz),
                                            egui::Sense::hover(),
                                        );
                                        let painter = ui.painter();
                                        painter.rect_filled(rect, 3.0, bg);
                                        let stroke = if is_last {
                                            Stroke::new(2.0_f32, Color32::from_rgb(255, 220, 60))
                                        } else {
                                            Stroke::new(1.0_f32, Color32::from_rgb(48, 54, 61))
                                        };
                                        painter.rect_stroke(
                                            rect,
                                            3.0,
                                            stroke,
                                            egui::StrokeKind::Inside,
                                        );
                                        painter.text(
                                            rect.center(),
                                            egui::Align2::CENTER_CENTER,
                                            txt,
                                            egui::FontId::monospace(
                                                if cell_sz >= 26.0 { 11.0 } else { 9.0 },
                                            ),
                                            fg,
                                        );
                                    }
                                    ui.end_row();
                                }
                            });
                    });
            } else {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    ui.label(
                        RichText::new(
                            "尚未取得盤面資料\n請點擊「🔍 單次辨識檢查」或「▶ 啟動引擎」",
                        )
                        .color(Color32::GRAY),
                    );
                });
            }
        });
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> Color32 {
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as i32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r + m) * 255.0) as u8,
        ((g + m) * 255.0) as u8,
        ((b + m) * 255.0) as u8,
    )
}
