#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 840.0])
            .with_title("Table Royale — RL Furniture Combat Arena"),
        ..Default::default()
    };

    eframe::run_native(
        "Table Royale",
        options,
        Box::new(|cc| Ok(Box::new(viewer::TableRoyaleApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {}
