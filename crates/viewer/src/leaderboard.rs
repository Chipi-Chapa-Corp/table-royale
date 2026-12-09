use arena_core::{MatchResult, WinReason};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterStanding {
    pub id: String,
    pub name: String,
    pub elo: f32,
    pub wins: u32,
    pub losses: u32,
    pub draws: u32,
    pub kos: u32,
    pub ringouts: u32,
    pub total_dmg: f32,
    pub parts_broken: u32,
    pub matches: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentMatchRow {
    pub id: i64,
    pub ts: i64,
    pub fighter0: String,
    pub fighter1: String,
    pub winner: Option<usize>,
    pub reason: String,
    pub duration: f32,
    pub dmg0: f32,
    pub dmg1: f32,
    pub brk0: u32,
    pub brk1: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LeaderboardData {
    pub fighters: Vec<FighterStanding>,
    pub recent: Vec<RecentMatchRow>,
}

#[derive(Serialize)]
struct MatchPayload {
    fighter0: String,
    fighter1: String,
    winner: Option<usize>,
    reason: String,
    duration: f32,
    dmg0: f32,
    dmg1: f32,
    brk0: u32,
    brk1: u32,
}

fn payload_from_result(res: &MatchResult) -> String {
    let reason = match res.reason {
        WinReason::Destruction => "Destruction",
        WinReason::RingOut => "RingOut",
        WinReason::Immobilized => "Immobilized",
        WinReason::JudgesDecision => "JudgesDecision",
        WinReason::Draw => "Draw",
    };
    let p = MatchPayload {
        fighter0: res.telemetry[0].fighter_id.clone(),
        fighter1: res.telemetry[1].fighter_id.clone(),
        winner: res.winner,
        reason: reason.to_string(),
        duration: res.duration_secs,
        dmg0: res.telemetry[0].damage_dealt,
        dmg1: res.telemetry[1].damage_dealt,
        brk0: res.telemetry[0].parts_broken_off_opponent,
        brk1: res.telemetry[1].parts_broken_off_opponent,
    };
    serde_json::to_string(&p).unwrap_or_default()
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = fetchLeaderboard)]
    fn js_fetch_leaderboard();

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = submitMatch)]
    fn js_submit_match(json_str: &str);

    #[wasm_bindgen(js_namespace = ["window", "TableRoyaleBridge"], js_name = pollLeaderboard)]
    fn js_poll_leaderboard() -> String;
}

pub struct LeaderboardClient {
    pub data: LeaderboardData,
    #[cfg(not(target_arch = "wasm32"))]
    rx: std::sync::mpsc::Receiver<LeaderboardData>,
    #[cfg(not(target_arch = "wasm32"))]
    tx: std::sync::mpsc::Sender<LeaderboardData>,
}

impl LeaderboardClient {
    pub fn new() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let (tx, rx) = std::sync::mpsc::channel();
        let mut client = Self {
            data: LeaderboardData::default(),
            #[cfg(not(target_arch = "wasm32"))]
            rx,
            #[cfg(not(target_arch = "wasm32"))]
            tx,
        };
        client.refresh();
        client
    }

    pub fn refresh(&mut self) {
        #[cfg(target_arch = "wasm32")]
        js_fetch_leaderboard();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                if let Some(board) = native_sqlite_query(None) {
                    let _ = tx.send(board);
                }
            });
        }
    }

    pub fn record_match(&mut self, res: &MatchResult) {
        let json = payload_from_result(res);
        #[cfg(target_arch = "wasm32")]
        js_submit_match(&json);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                if let Some(board) = native_sqlite_query(Some(json)) {
                    let _ = tx.send(board);
                }
            });
        }
    }

    pub fn poll(&mut self) {
        #[cfg(target_arch = "wasm32")]
        {
            let txt = js_poll_leaderboard();
            if !txt.is_empty() {
                if let Ok(parsed) = serde_json::from_str::<LeaderboardData>(&txt) {
                    self.data = parsed;
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            while let Ok(board) = self.rx.try_recv() {
                self.data = board;
            }
        }
    }

    pub fn elo_for(&self, fighter_id: &str) -> Option<f32> {
        self.data
            .fighters
            .iter()
            .find(|f| f.id == fighter_id)
            .map(|f| f.elo)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn native_sqlite_query(match_json: Option<String>) -> Option<LeaderboardData> {
    let script = r#"
import json, os, sys
sys.path.insert(0, os.path.abspath("server"))
os.environ.setdefault("DB_PATH", os.path.abspath("data/leaderboard.db"))
import api
api.init_db()
raw = sys.stdin.read().strip()
if raw:
    out = api.record_match(json.loads(raw))
else:
    with api.connect() as conn:
        out = api.query_leaderboard(conn)
print(json.dumps(out))
"#;
    let mut child = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        if let Some(payload) = match_json {
            let _ = stdin.write_all(payload.as_bytes());
        }
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice::<LeaderboardData>(&out.stdout).ok()
}
