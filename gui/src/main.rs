#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod ui_engine;
mod ui_settings;
mod ui_studio;
mod ui_templates;

use app::LianLianKanApp;
use egui::{FontData, FontDefinitions, FontFamily};
use std::sync::Arc;

fn load_chinese_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let candidates = [
        r"C:\Windows\Fonts\msjh.ttc",     // Microsoft JhengHei (繁體中文首選)
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",  // MingLiU
        r"C:\Windows\Fonts\msyh.ttc",     // Microsoft YaHei
        r"C:\Windows\Fonts\simhei.ttf",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("cjk".to_owned(), Arc::new(FontData::from_owned(bytes)));
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk".to_owned());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .push("cjk".to_owned());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

fn main() -> eframe::Result<()> {
    engine::capture::enable_dpi_awareness();
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LianLianKan — 連連看視覺解題與建模工具")
            .with_inner_size([1180.0, 780.0])
            .with_min_inner_size([860.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "LianLianKan",
        options,
        Box::new(|cc| {
            load_chinese_fonts(&cc.egui_ctx);
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(LianLianKanApp::new(&cc.egui_ctx)))
        }),
    )
}
