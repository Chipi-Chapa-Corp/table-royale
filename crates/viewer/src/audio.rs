use serde::{Deserialize, Serialize};

pub const MAT_WOOD: u8 = 0;
pub const MAT_PLASTIC: u8 = 1;
pub const MAT_METAL: u8 = 2;
pub const MAT_UPHOLSTERY: u8 = 3;

pub fn fighter_material(fighter_id: &str) -> u8 {
    match fighter_id {
        "monobloc_chair" => MAT_PLASTIC,
        "barber_chair" | "school_desk" | "tool_cart" | "electric_stove" | "tool_chest" | "wheelchair" => MAT_METAL,
        "velvet_sofa" | "tufted_ottoman" => MAT_UPHOLSTERY,
        _ => MAT_WOOD,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedSettings {
    pub muted: bool,
    pub variance: f32,
    pub sim_speed: f32,
    pub auto_orbit: bool,
    pub seed: u64,
}

impl Default for SavedSettings {
    fn default() -> Self {
        Self {
            muted: false,
            variance: 0.06,
            sim_speed: 1.0,
            auto_orbit: false,
            seed: 4242,
        }
    }
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playImpact)]
    fn js_play_impact(intensity: f32, material: u8, is_break: bool, damage: f32);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playFloorHit)]
    fn js_play_floor_hit(intensity: f32, material: u8);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playScrape)]
    fn js_play_scrape(intensity: f32, material: u8);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playJointCreak)]
    fn js_play_joint_creak(kind: u8, intensity: f32);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playCrowdReact)]
    fn js_play_crowd_react(level: f32);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playBell)]
    fn js_play_bell();

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playFinalHit)]
    fn js_play_final_hit();

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = playRingOut)]
    fn js_play_ring_out();

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = setMuted)]
    fn js_set_muted(muted: bool);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = loadSettings)]
    fn js_load_settings() -> String;

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = saveSettings)]
    fn js_save_settings(json_str: &str);
}

pub fn play_impact(intensity: f32, material: u8, is_break: bool, damage: f32) {
    #[cfg(target_arch = "wasm32")]
    js_play_impact(intensity, material, is_break, damage);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (intensity, material, is_break, damage);
}

pub fn play_floor_hit(intensity: f32, material: u8) {
    #[cfg(target_arch = "wasm32")]
    js_play_floor_hit(intensity, material);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (intensity, material);
}

pub fn play_scrape(intensity: f32, material: u8) {
    #[cfg(target_arch = "wasm32")]
    js_play_scrape(intensity, material);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (intensity, material);
}

pub fn play_joint_creak(kind: u8, intensity: f32) {
    #[cfg(target_arch = "wasm32")]
    js_play_joint_creak(kind, intensity);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (kind, intensity);
}

pub fn play_crowd_react(level: f32) {
    #[cfg(target_arch = "wasm32")]
    js_play_crowd_react(level);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = level;
}

pub fn play_bell() {
    #[cfg(target_arch = "wasm32")]
    js_play_bell();
}

pub fn play_final_hit() {
    #[cfg(target_arch = "wasm32")]
    js_play_final_hit();
}

pub fn play_ring_out() {
    #[cfg(target_arch = "wasm32")]
    js_play_ring_out();
}

pub fn set_muted(muted: bool) {
    #[cfg(target_arch = "wasm32")]
    js_set_muted(muted);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = muted;
}

pub fn load_settings() -> SavedSettings {
    #[cfg(target_arch = "wasm32")]
    {
        let raw = js_load_settings();
        if !raw.is_empty() {
            if let Ok(parsed) = serde_json::from_str::<SavedSettings>(&raw) {
                return parsed;
            }
        }
        SavedSettings::default()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(raw) = std::fs::read_to_string("data/settings.json") {
            if let Ok(parsed) = serde_json::from_str::<SavedSettings>(&raw) {
                return parsed;
            }
        }
        SavedSettings::default()
    }
}

pub fn save_settings(s: &SavedSettings) {
    let Ok(json) = serde_json::to_string(s) else {
        return;
    };
    #[cfg(target_arch = "wasm32")]
    js_save_settings(&json);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = std::fs::create_dir_all("data");
        let _ = std::fs::write("data/settings.json", json);
    }
}
