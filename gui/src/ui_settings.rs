use crate::app::LianLianKanApp;
use egui::{Color32, RichText};
use serde_json::json;

pub fn show(app: &mut LianLianKanApp, ui: &mut egui::Ui) {
    let Some(data) = &mut app.editor_data else {
        ui.vertical_centered(|ui| {
            ui.add_space(80.0);
            ui.label(RichText::new("尚未載入 Profile。請先載入既有設定檔或進行建模。").color(Color32::GRAY));
        });
        return;
    };

    let mut changed = false;

    egui::ScrollArea::vertical().show(ui, |ui| {
        // ── Rules ────────────────────────────────────────────────────────────
        egui::Frame::group(ui.style())
            .inner_margin(12.0)
            .show(ui, |ui| {
                ui.heading("遊戲規則");
                ui.add_space(6.0);

                let mut allow_outer = data.profile_json["rules"]["allow_outer_path"]
                    .as_bool()
                    .unwrap_or(true);
                if ui
                    .checkbox(
                        &mut allow_outer,
                        "允許連線繞行棋盤外圍（取消勾選＝路徑只能留在棋盤內）",
                    )
                    .changed()
                {
                    data.profile_json["rules"]["allow_outer_path"] = json!(allow_outer);
                    changed = true;
                }

                let mut ignore_obs = data.profile_json["rules"]["ignore_obstacles_when_stuck"]
                    .as_bool()
                    .unwrap_or(true);
                if ui
                    .checkbox(
                        &mut ignore_obs,
                        "無一般解時嘗試忽略障礙物（部分關卡障礙物其實可繞過）",
                    )
                    .changed()
                {
                    data.profile_json["rules"]["ignore_obstacles_when_stuck"] = json!(ignore_obs);
                    changed = true;
                }
            });

        ui.add_space(10.0);

        // ── Matcher Settings ─────────────────────────────────────────────────
        egui::Frame::group(ui.style())
            .inner_margin(12.0)
            .show(ui, |ui| {
                ui.heading("影像辨識設定 (Matcher)");
                ui.add_space(6.0);

                egui::Grid::new("matcher_settings_grid")
                    .num_columns(3)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        let mut threshold = data.profile_json["matcher"]["threshold"]
                            .as_f64()
                            .unwrap_or(0.75);
                        ui.label("相似度門檻 (threshold):");
                        if ui
                            .add(
                                egui::DragValue::new(&mut threshold)
                                    .range(0.30..=0.99)
                                    .speed(0.01)
                                    .fixed_decimals(2),
                            )
                            .changed()
                        {
                            data.profile_json["matcher"]["threshold"] =
                                json!((threshold * 100.0).round() / 100.0);
                            changed = true;
                        }
                        ui.label(RichText::new("預設 0.75；若辨識不到磚塊可略微調低（如 0.68）").small().color(Color32::GRAY));
                        ui.end_row();

                        let mut empty_var = data.profile_json["matcher"]["empty_variance_threshold"]
                            .as_f64()
                            .unwrap_or(15.0);
                        ui.label("空格變異數門檻:");
                        if ui
                            .add(
                                egui::DragValue::new(&mut empty_var)
                                    .range(1.0..=100.0)
                                    .speed(0.5)
                                    .fixed_decimals(1),
                            )
                            .changed()
                        {
                            data.profile_json["matcher"]["empty_variance_threshold"] =
                                json!((empty_var * 10.0).round() / 10.0);
                            changed = true;
                        }
                        ui.label(RichText::new("預設 15.0；低於此標準差的格子視為空格").small().color(Color32::GRAY));
                        ui.end_row();

                        let mut auto_adapt = data.profile_json["matcher"]["auto_adapt"]
                            .as_bool()
                            .unwrap_or(true);
                        ui.label("執行期動態模板改進:");
                        if ui.checkbox(&mut auto_adapt, "啟用 (auto_adapt)").changed() {
                            data.profile_json["matcher"]["auto_adapt"] = json!(auto_adapt);
                            changed = true;
                        }
                        ui.label(
                            RichText::new("消除成功且通過雙幀靜止檢查後，自動補齊／微調環境樣本；失敗過多的適應樣本會自動剔除")
                                .small()
                                .color(Color32::GRAY),
                        );
                        ui.end_row();

                        let mut max_samples = data.profile_json["matcher"]["max_samples_per_class"]
                            .as_u64()
                            .unwrap_or(3)
                            .clamp(1, 5);
                        ui.label("每類最大樣本數:");
                        if ui
                            .add_enabled(
                                auto_adapt,
                                egui::DragValue::new(&mut max_samples).range(1..=5),
                            )
                            .changed()
                        {
                            data.profile_json["matcher"]["max_samples_per_class"] =
                                json!(max_samples);
                            changed = true;
                        }
                        ui.label(
                            RichText::new("預設 3 張（範圍 1～5；含 1 張原始錨點＋最多 2～4 張動態適應樣本）")
                                .small()
                                .color(Color32::GRAY),
                        );
                        ui.end_row();
                    });
            });

        ui.add_space(10.0);

        // ── Timing Settings ──────────────────────────────────────────────────
        egui::Frame::group(ui.style())
            .inner_margin(12.0)
            .show(ui, |ui| {
                ui.heading("點擊與動畫時序 (Timing)");
                ui.add_space(6.0);

                egui::Grid::new("timing_settings_grid")
                    .num_columns(3)
                    .spacing([16.0, 8.0])
                    .show(ui, |ui| {
                        let mut click_ms = data.profile_json["timing"]["click_interval_ms"]
                            .as_u64()
                            .unwrap_or(35);
                        ui.label("兩次點擊間隔 (ms):");
                        if ui
                            .add(egui::DragValue::new(&mut click_ms).range(5..=1000).speed(5))
                            .changed()
                        {
                            data.profile_json["timing"]["click_interval_ms"] = json!(click_ms);
                            changed = true;
                        }
                        ui.label(RichText::new("預設 35 ms；點第一格與第二格之間的延遲").small().color(Color32::GRAY));
                        ui.end_row();

                        let mut anim_ms = data.profile_json["timing"]["animation_delay_ms"]
                            .as_u64()
                            .unwrap_or(160);
                        ui.label("消除動畫等待 (ms):");
                        if ui
                            .add(egui::DragValue::new(&mut anim_ms).range(0..=2000).speed(10))
                            .changed()
                        {
                            data.profile_json["timing"]["animation_delay_ms"] = json!(anim_ms);
                            changed = true;
                        }
                        ui.label(RichText::new("預設 160 ms；點擊後等待消除動畫播放完畢").small().color(Color32::GRAY));
                        ui.end_row();

                        let mut verify_ms = data.profile_json["timing"]["verify_timeout_ms"]
                            .as_u64()
                            .unwrap_or(600);
                        ui.label("狀態驗證逾時 (ms):");
                        if ui
                            .add(egui::DragValue::new(&mut verify_ms).range(50..=5000).speed(20))
                            .changed()
                        {
                            data.profile_json["timing"]["verify_timeout_ms"] = json!(verify_ms);
                            changed = true;
                        }
                        ui.label(RichText::new("預設 600 ms；確認目標磚塊確實消失的最大等待時間").small().color(Color32::GRAY));
                        ui.end_row();
                    });
            });

        ui.add_space(10.0);

        // ── Board ROI & Dimensions ───────────────────────────────────────────
        egui::Frame::group(ui.style())
            .inner_margin(12.0)
            .show(ui, |ui| {
                ui.heading("棋盤區域與網格 (Board ROI)");
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label("列數 (Rows):");
                    if ui.add(egui::DragValue::new(&mut data.rows).range(1..=40)).changed() {
                        changed = true;
                    }
                    ui.label("欄數 (Cols):");
                    if ui.add(egui::DragValue::new(&mut data.cols).range(1..=40)).changed() {
                        changed = true;
                    }
                    ui.separator();
                    ui.label("X:");
                    if ui.add(egui::DragValue::new(&mut data.roi.x)).changed() {
                        changed = true;
                    }
                    ui.label("Y:");
                    if ui.add(egui::DragValue::new(&mut data.roi.y)).changed() {
                        changed = true;
                    }
                    ui.label("寬:");
                    if ui.add(egui::DragValue::new(&mut data.roi.w).range(20..=8000)).changed() {
                        changed = true;
                    }
                    ui.label("高:");
                    if ui.add(egui::DragValue::new(&mut data.roi.h).range(20..=8000)).changed() {
                        changed = true;
                    }
                });
            });

        ui.add_space(10.0);

        ui.horizontal(|ui| {
            if ui.button("↺ 恢復引擎預設值").clicked() {
                data.profile_json["matcher"]["threshold"] = json!(0.75);
                data.profile_json["matcher"]["empty_variance_threshold"] = json!(15.0);
                data.profile_json["matcher"]["auto_adapt"] = json!(true);
                data.profile_json["matcher"]["max_samples_per_class"] = json!(3);
                data.profile_json["timing"]["click_interval_ms"] = json!(35);
                data.profile_json["timing"]["animation_delay_ms"] = json!(160);
                data.profile_json["timing"]["verify_timeout_ms"] = json!(600);
                data.profile_json["rules"]["allow_outer_path"] = json!(true);
                data.profile_json["rules"]["ignore_obstacles_when_stuck"] = json!(true);
                changed = true;
            }
        });
    });

    if changed {
        app.dirty = true;
    }
}
