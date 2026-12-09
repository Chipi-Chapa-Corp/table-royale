pub mod app;
pub mod audio;
#[cfg(not(target_arch = "wasm32"))]
pub mod leaderboard;
pub mod mesh_loader;
pub mod renderer;
pub mod tournament;
pub mod ui_icons;
pub mod web_bridge;

pub use app::TableRoyaleApp;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn tr_register_fighter_glb(fighter_id: &str, bytes: &[u8]) {
    web_bridge::push_fighter_glb(fighter_id.to_string(), bytes.to_vec());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn tr_register_fighter_banner(fighter_id: &str, bytes: &[u8]) {
    web_bridge::push_fighter_banner(fighter_id.to_string(), bytes.to_vec());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn tr_load_replay(bytes: &[u8]) -> Result<(), JsValue> {
    web_bridge::push_replay_bytes(bytes).map_err(|e| JsValue::from_str(&e))
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn start_wasm() -> Result<(), JsValue> {
    use wasm_bindgen::JsCast;

    console_error_panic_hook::set_once();

    let web_options = eframe::WebOptions::default();
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window()
            .expect("window")
            .document()
            .expect("document");
        let canvas = document
            .get_element_by_id("table_royale_canvas")
            .expect("canvas #table_royale_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("HtmlCanvasElement");

        let _ = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(TableRoyaleApp::new(cc)))),
            )
            .await;
    });

    Ok(())
}
