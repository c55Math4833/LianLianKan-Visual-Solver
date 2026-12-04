use crate::app::LianLianKanApp;
use egui::{Color32, RichText, Stroke, Vec2};
use studio::workflow::CellKind;

pub fn show(app: &mut LianLianKanApp, ctx: &egui::Context, ui: &mut egui::Ui) {
    // ── Capture & Calibration Toolbar ────────────────────────────────────────
    egui::Frame::group(ui.style())
        .inner_margin(10.0)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("顯示器:");
                let current_label = app
                    .monitors
                    .get(app.selected_monitor_idx)
                    .map(|m| {
                        format!(
                            "#{} {} ({}x{}, {}%){}",
                            m.index,
                            m.device,
                            m.w,
                            m.h,
                            m.scale_percent,
                            if m.primary { " [主]" } else { "" }
                        )
                    })
                    .unwrap_or_else(|| "無顯示器".into());
                egui::ComboBox::from_id_salt("monitor_select")
                    .selected_text(current_label)
                    .show_ui(ui, |ui| {
                        for (idx, m) in app.monitors.iter().enumerate() {
                            let lbl = format!(
                                "#{} {} ({}x{}, {}%){}",
                                m.index,
                                m.device,
                                m.w,
                                m.h,
                                m.scale_percent,
                                if m.primary { " [主]" } else { "" }
                            );
                            ui.selectable_value(&mut app.selected_monitor_idx, idx, lbl);
                        }
                    });
                if ui.small_button("🔄").on_hover_text("重新偵測顯示器").clicked() {
                    app.refresh_monitors();
                }

                ui.separator();

                let busy = app.studio_busy;
                let has_profile = app.profile_path.is_file();

                // 沒有 json 時「螢幕框選建模」為藍色主按鈕；有 json 時「追加新物件」才是藍色主按鈕
                let snip_btn = if !has_profile {
                    egui::Button::new(
                        RichText::new("📷 螢幕框選建模").strong().color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(31, 111, 235))
                } else {
                    egui::Button::new("📷 螢幕框選建模")
                };
                let snip_tip = if !has_profile {
                    "擷取選定螢幕並手動框選棋盤，自動網格校正、分群並建立第一份設定檔與模板庫"
                } else {
                    "重新框選棋盤並更新 ROI（會沿用既有模板編號並保留過去盤面紀錄；若要完全重來請先點「清理建模」）"
                };
                if ui
                    .add_enabled(!busy, snip_btn)
                    .on_hover_text(snip_tip)
                    .clicked()
                {
                    app.start_studio_snip();
                }

                let clear_btn = egui::Button::new(
                    RichText::new("🗑 清理建模").strong().color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(200, 50, 50));
                if ui
                    .add_enabled(
                        !busy && (has_profile || app.editor_data.is_some()),
                        clear_btn,
                    )
                    .on_hover_text("刪除現有 game_profile.json、templates/ 與保留的盤面紀錄")
                    .clicked()
                {
                    app.confirm_clear_modeling = true;
                }

                ui.separator();

                let add_btn = if has_profile {
                    egui::Button::new(
                        RichText::new("➕ 追加新物件").strong().color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(31, 111, 235))
                } else {
                    egui::Button::new("➕ 追加新物件")
                };
                if ui
                    .add_enabled(!busy && has_profile, add_btn)
                    .on_hover_text("新關卡出現新圖塊時，從螢幕框選並將新物件補進現有模板庫")
                    .clicked()
                {
                    app.start_studio_augment();
                }

                ui.separator();

                if ui
                    .add_enabled(!busy && has_profile, egui::Button::new("🎯 重新對準 ROI"))
                    .on_hover_text("遊戲視窗移動或縮放後，保留既有模板與設定，僅重新貼合 ROI 並縮放模板")
                    .clicked()
                {
                    app.start_studio_reaim();
                }

                ui.separator();

                ui.checkbox(&mut app.auto_align_roi, "自動偵測格線")
                    .on_hover_text(
                        "勾選：自動偵測棋盤邊界與格數（適合一般滿盤）。\n取消勾選：依右側指定的格線數量顯示青色輔助格線（框選時亦可用 W/S 調列、A/D 調欄、方向鍵微調），確認後僅在 ±半格範圍內輔助對齊邊緣。",
                    );
                if !app.auto_align_roi {
                    ui.add(
                        egui::DragValue::new(&mut app.manual_grid_rows)
                            .range(1..=40)
                            .prefix("列 "),
                    );
                    ui.label("×");
                    ui.add(
                        egui::DragValue::new(&mut app.manual_grid_cols)
                            .range(1..=40)
                            .prefix("欄 "),
                    );
                }

                if busy {
                    ui.spinner();
                    ui.label(RichText::new("請在框選視窗操作（Enter 確認 / Esc 取消）…").color(Color32::from_rgb(227, 179, 65)));
                }
            });
        });

    ui.add_space(6.0);

    // ── Saved Board History Bar ──────────────────────────────────────────────
    if !app.saved_boards.is_empty() {
        let mut switch_to: Option<usize> = None;
        let mut rematch_active = false;
        let mut delete_active = false;
        egui::Frame::group(ui.style())
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!("📋 已保留盤面 ({})：", app.saved_boards.len()))
                            .strong(),
                    );
                    for (idx, sb) in app.saved_boards.iter().enumerate() {
                        let selected = app.active_board_idx == Some(idx);
                        if ui.selectable_label(selected, &sb.label).clicked() {
                            switch_to = Some(idx);
                        }
                    }
                    if app.active_board_idx.is_some() {
                        ui.separator();
                        if ui
                            .small_button("🔄 以目前模板庫重新辨識")
                            .on_hover_text("使用目前最新的模板庫（包含新增、合併與手動裁切的模板）重新比對這張歷史盤面")
                            .clicked()
                        {
                            rematch_active = true;
                        }
                        if ui
                            .small_button("🗑 刪除此盤面")
                            .on_hover_text("從盤面紀錄中移除目前檢視的盤面（不影響已建立的模板庫）")
                            .clicked()
                        {
                            delete_active = true;
                        }
                    }
                });
            });
        if let Some(idx) = switch_to {
            app.select_saved_board(ctx, idx);
        } else if rematch_active {
            app.rematch_active_board(ctx);
        } else if delete_active {
            app.delete_active_saved_board(ctx);
        }
        ui.add_space(6.0);
    }

    // ── Board Editor Section ─────────────────────────────────────────────────
    let Some(data) = &app.editor_data else {
        ui.vertical_centered(|ui| {
            ui.add_space(80.0);
            ui.label(
                RichText::new("尚未載入任何盤面或設定檔。\n請點上方「📷 螢幕框選建模」建立新的 Profile。")
                    .size(15.0)
                    .color(Color32::GRAY),
            );
        });
        return;
    };

    if data.cells.is_empty() {
        ui.vertical_centered(|ui| {
            ui.add_space(60.0);
            ui.label(
                RichText::new(format!(
                    "已載入設定檔：{} 列 × {} 欄（ROI: {}, {}, {}×{}），共 {} 個類別。",
                    data.rows,
                    data.cols,
                    data.roi.x,
                    data.roi.y,
                    data.roi.w,
                    data.roi.h,
                    data.templates.len()
                ))
                .size(15.0),
            );
            ui.add_space(8.0);
            ui.label(
                RichText::new("目前為「純設定檔模式」（不含單張盤面切片）。\n你可以切換到「🧩 類別模板庫」或「⚙️ 引擎設定」進行編輯，或點上方「📷 螢幕框選建模 / ➕ 追加新物件」開啟盤面格點編輯器。")
                    .color(Color32::GRAY),
            );
        });
        return;
    }

    // Stats & Parity header
    let counts = data.class_counts();
    let parity_ok = data.parity_ok();
    let mut n_empty = 0usize;
    let mut n_obst = 0usize;
    let mut n_match = 0usize;
    for c in &data.cells {
        match data.effective_cell(c).0 {
            CellKind::Empty => n_empty += 1,
            CellKind::Obstacle => n_obst += 1,
            CellKind::Matchable => n_match += 1,
        }
    }

    let has_board_image = data.board_image.is_some();
    let augment_mode = data.augment_mode;
    let cur_rows = data.rows;
    let cur_cols = data.cols;
    let class_count = counts.len();

    let mut do_reslice = false;
    ui.horizontal_wrapped(|ui| {
        if !augment_mode {
            let (txt, col) = if parity_ok {
                ("✔ 奇偶性檢查通過", Color32::from_rgb(63, 185, 80))
            } else {
                ("⚠ 奇偶性異常（有類別出現奇數次）", Color32::from_rgb(248, 81, 73))
            };
            ui.label(RichText::new(txt).strong().color(col));
            ui.separator();
        }
        ui.label(format!(
            "棋盤 {}×{} ｜ 可消除 {} 格（{} 類）｜ 障礙物 {} 格 ｜ 空格 {} 格",
            cur_rows,
            cur_cols,
            n_match,
            class_count,
            n_obst,
            n_empty
        ));
        if has_board_image {
            ui.separator();
            ui.label("格數修正:");
            ui.add(
                egui::DragValue::new(&mut app.edit_rows)
                    .range(1..=40)
                    .prefix("列 "),
            );
            ui.label("×");
            ui.add(
                egui::DragValue::new(&mut app.edit_cols)
                    .range(1..=40)
                    .prefix("欄 "),
            );
            if ui
                .small_button("🔄 依此格數重切")
                .on_hover_text("若自動估計的列數/欄數有誤或物件被拉伸，可手動輸入正確格數並立即重新切格聚類")
                .clicked()
            {
                do_reslice = true;
            }
        }
    });
    if do_reslice {
        app.reslice_active_board(ctx);
        return;
    }

    ui.add_space(4.0);

    // Selection actions bar
    let sel_count = app.selected_cells.len();
    let mut action_set_empty = false;
    let mut action_set_obs = false;
    let mut action_set_cls = false;
    let mut action_new_cls = false;
    let mut action_new_obs = false;
    let mut action_revert = false;
    let mut action_clear_sel = false;

    let active_class_ids: Vec<i64> = data
        .templates
        .iter()
        .filter(|t| t.merged_into.is_none() && !t.is_obstacle)
        .map(|t| t.id)
        .collect();
    if app.assign_class_id == 0 || !active_class_ids.contains(&app.assign_class_id) {
        app.assign_class_id = active_class_ids.first().copied().unwrap_or(1);
    }

    egui::Frame::group(ui.style())
        .inner_margin(6.0)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("已選 {sel_count} 格 →")).strong());
                if ui.add_enabled(sel_count > 0, egui::Button::new("設為空格")).clicked() {
                    action_set_empty = true;
                }
                if ui.add_enabled(sel_count > 0, egui::Button::new("設為障礙物")).clicked() {
                    action_set_obs = true;
                }
                ui.separator();
                egui::ComboBox::from_id_salt("assign_cls_combo")
                    .selected_text(format!("類別 #{}", app.assign_class_id))
                    .width(95.0)
                    .show_ui(ui, |ui| {
                        for &cid in &active_class_ids {
                            ui.selectable_value(&mut app.assign_class_id, cid, format!("類別 #{cid}"));
                        }
                    });
                if ui.add_enabled(sel_count > 0, egui::Button::new("設為此類別")).clicked() {
                    action_set_cls = true;
                }
                ui.separator();
                if ui
                    .add_enabled(sel_count > 0, egui::Button::new("＋以所選格建立新類別"))
                    .clicked()
                {
                    action_new_cls = true;
                }
                if ui
                    .add_enabled(sel_count > 0, egui::Button::new("＋以所選格建立障礙物樣本"))
                    .clicked()
                {
                    action_new_obs = true;
                }
                ui.separator();
                if ui.add_enabled(sel_count > 0, egui::Button::new("還原所選格")).clicked() {
                    action_revert = true;
                }
                if ui.add_enabled(sel_count > 0, egui::Button::new("取消選取")).clicked() {
                    action_clear_sel = true;
                }
            });
        });

    if action_set_empty {
        app.apply_selected_cells_kind(CellKind::Empty, 0);
    } else if action_set_obs {
        app.apply_selected_cells_kind(CellKind::Obstacle, -1);
    } else if action_set_cls {
        let cid = app.assign_class_id;
        app.apply_selected_cells_kind(CellKind::Matchable, cid);
    } else if action_new_cls {
        app.create_class_from_selected(ctx, false);
    } else if action_new_obs {
        app.create_class_from_selected(ctx, true);
    } else if action_revert {
        app.revert_selected_cells();
    } else if action_clear_sel {
        app.selected_cells.clear();
        app.highlight_class_id = None;
    }

    ui.add_space(6.0);

    // Interactive board grid (preserve real cell aspect ratio instead of forcing squares)
    let Some(data) = &app.editor_data else { return };
    let rows = data.rows;
    let cols = data.cols;
    let base_px = if rows.max(cols) <= 16 { 46.0_f32 } else { 34.0_f32 };
    let aspect = data
        .cells
        .first()
        .filter(|c| c.image.w > 0 && c.image.h > 0)
        .map(|c| (c.image.w as f32 / c.image.h as f32).clamp(0.55, 1.8))
        .unwrap_or(1.0);
    let cell_size = if aspect >= 1.0 {
        Vec2::new(base_px, (base_px / aspect).max(20.0))
    } else {
        Vec2::new((base_px * aspect).max(20.0), base_px)
    };
    let mut clicked_cell: Option<(usize, usize)> = None;

    egui::ScrollArea::both()
        .id_salt("studio_board_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
        egui::Grid::new("studio_board_editor_grid")
            .spacing([3.0, 3.0])
            .show(ui, |ui| {
                for r in 0..rows {
                    for c in 0..cols {
                        let idx = r * cols + c;
                        let Some(cell) = data.cells.get(idx) else { continue };
                        let (eff_kind, eff_id) = data.effective_cell(cell);
                        let is_sel = app.selected_cells.contains(&(r, c));
                        let is_hl = app.highlight_class_id == Some(eff_id) && eff_kind == CellKind::Matchable;

                        let (rect, resp) = ui.allocate_exact_size(
                            cell_size,
                            egui::Sense::click(),
                        );
                        if resp.clicked() {
                            clicked_cell = Some((r, c));
                        }

                        let painter = ui.painter();
                        let bg = match eff_kind {
                            CellKind::Empty => Color32::from_rgb(18, 22, 28),
                            CellKind::Obstacle => Color32::from_rgb(45, 48, 56),
                            CellKind::Matchable => Color32::from_rgb(24, 30, 38),
                        };
                        painter.rect_filled(rect, 4.0, bg);

                        if let Some(tex) = app.cell_textures.get(&(r, c)) {
                            let img_rect = rect.shrink(3.0);
                            let tint = if eff_kind == CellKind::Empty {
                                Color32::from_rgba_unmultiplied(255, 255, 255, 110)
                            } else {
                                Color32::WHITE
                            };
                            painter.image(
                                tex.id(),
                                img_rect,
                                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                                tint,
                            );
                        }

                        let border = if is_sel {
                            Stroke::new(3.0_f32, Color32::from_rgb(235, 185, 40))
                        } else if is_hl {
                            Stroke::new(3.0_f32, Color32::from_rgb(63, 185, 80))
                        } else {
                            match eff_kind {
                                CellKind::Empty => Stroke::new(1.0_f32, Color32::from_rgb(72, 79, 88)),
                                CellKind::Obstacle => Stroke::new(2.0_f32, Color32::from_rgb(210, 140, 50)),
                                CellKind::Matchable => Stroke::new(1.0_f32, Color32::from_rgb(88, 166, 255)),
                            }
                        };
                        painter.rect_stroke(rect, 4.0, border, egui::StrokeKind::Inside);

                        if cell.edited {
                            painter.circle_filled(
                                egui::pos2(rect.left() + 6.0, rect.top() + 6.0),
                                3.5,
                                Color32::from_rgb(248, 81, 73),
                            );
                        }

                        let tag = match eff_kind {
                            CellKind::Empty => "空".to_string(),
                            CellKind::Obstacle => "障".to_string(),
                            CellKind::Matchable => format!("{eff_id}"),
                        };
                        let tag_rect = egui::Rect::from_min_max(
                            egui::pos2(rect.right() - 18.0, rect.bottom() - 13.0),
                            rect.max,
                        );
                        painter.rect_filled(tag_rect, 2.0, Color32::from_rgba_unmultiplied(0, 0, 0, 195));
                        painter.text(
                            tag_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            tag,
                            egui::FontId::monospace(9.5),
                            Color32::WHITE,
                        );
                    }
                    ui.end_row();
                }
            });
    });

    if let Some((r, c)) = clicked_cell {
        if !app.selected_cells.remove(&(r, c)) {
            app.selected_cells.insert((r, c));
        }
    }
}
