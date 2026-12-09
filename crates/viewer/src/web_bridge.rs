use std::cell::RefCell;

use arena_core::MatchReplay;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum WebCommand {
    ReplayFromStart,
    SetPaused { paused: bool },
    SetSpeed { speed: f32 },
    SetAutoOrbit { auto_orbit: bool },
    SetMuted { muted: bool },
    BackToLobby,
}

#[derive(Serialize)]
pub struct WebPopup {
    pub x: f32,
    pub y: f32,
    pub text: String,
    pub kind: &'static str,
    pub alpha: f32,
}

#[derive(Serialize)]
pub struct WebResult {
    pub winner: Option<usize>,
    pub reason: &'static str,
    pub duration: f32,
    pub dmg0: f32,
    pub dmg1: f32,
}

#[derive(Serialize)]
pub struct WebFrameState {
    pub fighter0_id: String,
    pub fighter1_id: String,
    pub fighter0_name: String,
    pub fighter1_name: String,
    pub hp0: f32,
    pub max_hp0: f32,
    pub hp1: f32,
    pub max_hp1: f32,
    pub time: f32,
    pub max_dur: f32,
    pub sudden_death: bool,
    pub paused: bool,
    pub speed: f32,
    pub ko_cutscene: f32,
    pub ko_flash: f32,
    pub done: bool,
    pub result: Option<WebResult>,
    pub popups: Vec<WebPopup>,
}

thread_local! {
    static PENDING_GLBS: RefCell<Vec<(String, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
    static PENDING_BANNERS: RefCell<Vec<(String, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
    static PENDING_REPLAY: RefCell<Option<MatchReplay>> = const { RefCell::new(None) };
}

pub fn push_fighter_glb(fighter_id: String, bytes: Vec<u8>) {
    PENDING_GLBS.with(|q| q.borrow_mut().push((fighter_id, bytes)));
}

pub fn push_fighter_banner(fighter_id: String, bytes: Vec<u8>) {
    PENDING_BANNERS.with(|q| q.borrow_mut().push((fighter_id, bytes)));
}

pub fn push_replay_bytes(bytes: &[u8]) -> Result<(), String> {
    let rep = MatchReplay::decode_binary(bytes)?;
    PENDING_REPLAY.with(|slot| *slot.borrow_mut() = Some(rep));
    Ok(())
}

pub fn drain_pending_glbs() -> Vec<(String, Vec<u8>)> {
    PENDING_GLBS.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

pub fn drain_pending_banners() -> Vec<(String, Vec<u8>)> {
    PENDING_BANNERS.with(|q| std::mem::take(&mut *q.borrow_mut()))
}

pub fn take_pending_replay() -> Option<MatchReplay> {
    PENDING_REPLAY.with(|slot| slot.borrow_mut().take())
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = onReady)]
    fn js_on_ready();

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = drainCommands)]
    fn js_drain_commands() -> String;

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = onFrame)]
    fn js_on_frame(state_json: &str);
}

pub fn notify_ready() {
    #[cfg(target_arch = "wasm32")]
    js_on_ready();
}

pub fn drain_commands() -> Vec<WebCommand> {
    #[cfg(target_arch = "wasm32")]
    {
        let raw = js_drain_commands();
        if raw.is_empty() {
            return Vec::new();
        }
        serde_json::from_str::<Vec<WebCommand>>(&raw).unwrap_or_default()
    }
    #[cfg(not(target_arch = "wasm32"))]
    Vec::new()
}

pub fn send_frame_state(state: &WebFrameState) {
    #[cfg(target_arch = "wasm32")]
    if let Ok(json) = serde_json::to_string(state) {
        js_on_frame(&json);
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = state;
}
