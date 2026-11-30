use crate::app::{LianLianKanApp, Tab};
use egui::{Color32, RichText, Stroke, Vec2};
use studio::workflow::CellKind;

pub fn show(app: &mut LianLianKanApp, ctx: &egui::Context, ui: &mut egui::Ui) {
    let Some(_) = &app.editor_data else {
        ui.vertical_centered(|ui| {
            ui.add_space(80.0);
            ui.label(
                RichText::new("尚未載入 Profile。請先載入既有設定檔或進行建模。")
                    .color(Color32::GRAY),
            );
        });
        return;
    };

    // Toolbar
    egui::Frame::group(ui.style())
        .inner_margin(8.0)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("＋ 上傳圖片新增磚塊類別").clicked() {
                    app.add_template_from_file(ctx, false);
                }
                if ui.button("＋ 上傳圖片新增障礙物樣本").clicked() {
                    app.add_template_from_file(ctx, true);
                }
                ui.separator();
                ui.label(
                    RichText::new("提示：點擊圖示可在「盤面編輯」高亮並選取該類別所有格子；修改後請點上方「💾 儲存到專案」。")
                        .small()
                        .color(Color32::GRAY),
                );
            });
        });

    ui.add_space(8.0);

    let (counts, has_cells, all_ids, tpl_snapshot) = {
        let data = app.editor_data.as_ref().unwrap();
        let counts = data.class_counts();
        let has_cells = !data.cells.is_empty();
        let all_ids: Vec<i64> = data
            .templates
            .iter()
            .filter(|t| t.merged_into.is_none())
            .map(|t| t.id)
            .collect();
        let snap: Vec<(i64, bool, Option<i64>, bool, i64)> = data
            .templates
            .iter()
            .map(|t| (t.id, t.is_obstacle, t.merged_into, t.is_new, data.root_of(t.id)))
            .collect();
        (counts, has_cells, all_ids, snap)
    };

    let mut set_obstacle: Option<(i64, bool)> = None;
    let mut set_merge: Option<(i64, Option<i64>)> = None;
    let mut delete_cls: Option<i64> = None;
    let mut select_class_on_board: Option<i64> = None;

    let matchable_items: Vec<(i64, bool, Option<i64>, bool, i64)> = tpl_snapshot
        .iter()
        .copied()
        .filter(|&(_, is_obs, _, _, root_id)| {
            let root_is_obs = tpl_snapshot
                .iter()
                .find(|x| x.0 == root_id)
                .map(|x| x.1)
                .unwrap_or(is_obs);
            !root_is_obs
        })
        .collect();

    let obstacle_items: Vec<(i64, bool, Option<i64>, bool, i64)> = tpl_snapshot
        .iter()
        .copied()
        .filter(|&(_, is_obs, _, _, root_id)| {
            let root_is_obs = tpl_snapshot
                .iter()
                .find(|x| x.0 == root_id)
                .map(|x| x.1)
                .unwrap_or(is_obs);
            root_is_obs
        })
        .collect();

    egui::ScrollArea::vertical()
        .id_salt("templates_gallery_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Compute responsive grid columns based on current viewport width (never overflows!)
            let avail_w = (ui.available_width() - 12.0).max(240.0);
            let gap = 10.0_f32;
            let min_card_w = 248.0_f32;
            let n_cols = ((avail_w + gap) / (min_card_w + gap)).floor().max(1.0) as usize;
            let card_w = ((avail_w - gap * (n_cols.saturating_sub(1) as f32)) / n_cols as f32)
                .floor()
                .max(210.0);

            // Section 1: Matchable tiles
            ui.heading(format!("一般磚塊類別（共 {} 項）", matchable_items.len()));
            ui.add_space(6.0);
            if matchable_items.is_empty() {
                ui.label(RichText::new("目前沒有一般磚塊類別。").color(Color32::GRAY));
            } else {
                for row in matchable_items.chunks(n_cols) {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for &(id, _, merged_into, is_new, root_id) in row {
                            let cnt = counts.get(&root_id).copied().unwrap_or(0);
                            let is_odd = has_cells && merged_into.is_none() && cnt % 2 == 1;
                            ui.allocate_ui_with_layout(
                                Vec2::new(card_w, 94.0),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    render_template_card(
                                        app,
                                        ui,
                                        card_w,
                                        id,
                                        false,
                                        merged_into,
                                        is_new,
                                        has_cells.then_some(cnt),
                                        is_odd,
                                        &all_ids,
                                        &mut set_obstacle,
                                        &mut set_merge,
                                        &mut delete_cls,
                                        &mut select_class_on_board,
                                    );
                                },
                            );
                        }
                    });
                    ui.add_space(gap);
                }
            }

            ui.add_space(14.0);
            ui.separator();
            ui.add_space(6.0);

            // Section 2: Obstacles
            ui.heading(format!(
                "障礙物樣本（共 {} 項 — 每種障礙物各放一張樣本，引擎才認得）",
                obstacle_items.len()
            ));
            ui.add_space(6.0);
            if obstacle_items.is_empty() {
                ui.label(RichText::new("目前沒有自訂障礙物樣本。").color(Color32::GRAY));
            } else {
                for row in obstacle_items.chunks(n_cols) {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for &(id, _, merged_into, is_new, _) in row {
                            ui.allocate_ui_with_layout(
                                Vec2::new(card_w, 94.0),
                                egui::Layout::top_down(egui::Align::Min),
                                |ui| {
                                    render_template_card(
                                        app,
                                        ui,
                                        card_w,
                                        id,
                                        true,
                                        merged_into,
                                        is_new,
                                        None,
                                        false,
                                        &all_ids,
                                        &mut set_obstacle,
                                        &mut set_merge,
                                        &mut delete_cls,
                                        &mut select_class_on_board,
                                    );
                                },
                            );
                        }
                    });
                    ui.add_space(gap);
                }
            }
        });

    // Apply mutations
    if let Some((id, obs)) = set_obstacle {
        if let Some(data) = &mut app.editor_data {
            if let Some(t) = data.templates.iter_mut().find(|t| t.id == id) {
                t.is_obstacle = obs;
                t.merged_into = None;
                app.dirty = true;
            }
        }
    }
    if let Some((id, target)) = set_merge {
        if let Some(data) = &mut app.editor_data {
            if let Some(t) = data.templates.iter_mut().find(|t| t.id == id) {
                t.merged_into = target;
                app.dirty = true;
            }
        }
    }
    if let Some(id) = delete_cls {
        if let Some(data) = &mut app.editor_data {
            if let Some(removed) = data.templates.iter().find(|t| t.id == id) {
                if !removed.is_new && !removed.file.is_empty() {
                    app.pending_deleted_files.push(removed.file.clone());
                }
                for af in &removed.extra_adapted_files {
                    app.pending_deleted_files.push(af.clone());
                }
            }
            data.templates.retain(|t| t.id != id);
            for t in &mut data.templates {
                if t.merged_into == Some(id) {
                    t.merged_into = None;
                }
            }
            for c in &mut data.cells {
                if c.kind == CellKind::Matchable && c.id == id {
                    if c.orig_kind != CellKind::Matchable || c.orig_id != id {
                        c.kind = c.orig_kind;
                        c.id = c.orig_id;
                        c.edited = false;
                    } else {
                        c.kind = CellKind::Empty;
                        c.id = 0;
                        c.edited = true;
                    }
                }
            }
            for sb in &mut app.saved_boards {
                for c in &mut sb.cells {
                    if c.kind == CellKind::Matchable && c.id == id {
                        c.kind = CellKind::Empty;
                        c.id = 0;
                        c.edited = true;
                    }
                }
            }
            app.template_textures.remove(&id);
            if app.highlight_class_id == Some(id) {
                app.highlight_class_id = None;
            }
            app.dirty = true;
            app.set_status(
                format!("已刪除類別 #{id}（請點上方「💾 儲存到專案」生效）"),
                false,
            );
        }
    }
    if let Some(cid) = select_class_on_board {
        app.highlight_class_id = Some(cid);
        app.selected_cells.clear();
        if let Some(data) = &app.editor_data {
            for c in &data.cells {
                let (k, eid) = data.effective_cell(c);
                if k == CellKind::Matchable && eid == cid {
                    app.selected_cells.insert((c.row, c.col));
                }
            }
        }
        app.active_tab = Tab::Studio;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_template_card(
    app: &LianLianKanApp,
    ui: &mut egui::Ui,
    card_w: f32,
    id: i64,
    is_obs: bool,
    merged_into: Option<i64>,
    is_new: bool,
    count: Option<usize>,
    is_odd: bool,
    all_ids: &[i64],
    set_obstacle: &mut Option<(i64, bool)>,
    set_merge: &mut Option<(i64, Option<i64>)>,
    delete_new: &mut Option<i64>,
    select_class_on_board: &mut Option<i64>,
) {
    let stroke_color = if is_odd {
        Color32::from_rgb(248, 81, 73)
    } else if merged_into.is_some() {
        Color32::from_rgb(80, 88, 98)
    } else {
        Color32::from_rgb(46, 54, 66)
    };

    let inner_w = (card_w - 18.0).max(180.0);
    let combo_w = (inner_w - 115.0).clamp(78.0, 140.0);

    egui::Frame::new()
        .fill(Color32::from_rgb(22, 27, 34))
        .stroke(Stroke::new(if is_odd { 2.0_f32 } else { 1.0_f32 }, stroke_color))
        .corner_radius(6.0)
        .inner_margin(8.0)
        .show(ui, |ui| {
            ui.set_min_width(inner_w);
            ui.set_max_width(inner_w);
            ui.horizontal(|ui| {
                // Clickable thumbnail
                let (rect, resp) = ui.allocate_exact_size(Vec2::splat(48.0), egui::Sense::click());
                if let Some(tex) = app.template_textures.get(&id) {
                    ui.painter().image(
                        tex.id(),
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        if merged_into.is_some() {
                            Color32::from_rgba_unmultiplied(255, 255, 255, 140)
                        } else {
                            Color32::WHITE
                        },
                    );
                }
                if resp
                    .on_hover_text("點擊在盤面上高亮並選取此類別")
                    .clicked()
                {
                    *select_class_on_board = Some(id);
                }

                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        let title = if is_new {
                            format!("類別 #{id} (新增)")
                        } else {
                            format!("類別 #{id}")
                        };
                        ui.label(RichText::new(title).strong());
                        if let Some(n) = count {
                            let col = if is_odd {
                                Color32::from_rgb(248, 81, 73)
                            } else {
                                Color32::LIGHT_GRAY
                            };
                            ui.label(RichText::new(format!("({n} 格)")).color(col).small());
                        }
                        if ui
                            .small_button("🗑")
                            .on_hover_text("刪除此類別（儲存後會從 profile 與模板資料夾移除）")
                            .clicked()
                        {
                            *delete_new = Some(id);
                        }
                    });

                    // Purpose selector
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("用途:").small().color(Color32::GRAY));
                        let mut cur_obs = is_obs;
                        egui::ComboBox::from_id_salt(("obs_combo", id))
                            .selected_text(if cur_obs { "障礙物" } else { "一般磚塊" })
                            .width(combo_w)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut cur_obs, false, "一般磚塊");
                                ui.selectable_value(&mut cur_obs, true, "障礙物");
                            });
                        if cur_obs != is_obs {
                            *set_obstacle = Some((id, cur_obs));
                        }
                    });

                    // Merge target selector
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("合併到:").small().color(Color32::GRAY));
                        let mut cur_merge = merged_into;
                        let sel_txt = cur_merge
                            .map(|m| format!("類別 #{m}"))
                            .unwrap_or_else(|| "獨立類別".into());
                        egui::ComboBox::from_id_salt(("merge_combo", id))
                            .selected_text(sel_txt)
                            .width(combo_w)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut cur_merge, None, "獨立類別");
                                for &other in all_ids {
                                    if other != id {
                                        ui.selectable_value(
                                            &mut cur_merge,
                                            Some(other),
                                            format!("類別 #{other}"),
                                        );
                                    }
                                }
                            });
                        if cur_merge != merged_into {
                            *set_merge = Some((id, cur_merge));
                        }
                    });
                });
            });
        });
}
