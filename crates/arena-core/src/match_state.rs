use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchConfig {
    pub match_id: u64,
    pub seed: u64,
    pub fighter_ids: [String; 2],
    pub max_duration_secs: f32,
    pub sudden_death_secs: f32,
    pub arena_radius: f32,
    pub stochastic_temp: f32,
    #[serde(default = "default_true")]
    pub record_events: bool,
}

impl MatchConfig {
    pub fn new(fighter_a: impl Into<String>, fighter_b: impl Into<String>, seed: u64) -> Self {
        Self {
            match_id: seed,
            seed,
            fighter_ids: [fighter_a.into(), fighter_b.into()],
            max_duration_secs: 32.0,
            sudden_death_secs: 18.0,
            arena_radius: 4.0,
            stochastic_temp: 0.0,
            record_events: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WinReason {
    RingOut,
    Destruction,
    Immobilized,
    JudgesDecision,
    Draw,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FighterTelemetry {
    pub fighter_id: String,
    pub display_name: String,
    pub core_hp: f32,
    pub max_core_hp: f32,
    pub parts_intact: usize,
    pub parts_total: usize,
    pub damage_dealt: f32,
    pub hits_landed: u32,
    pub parts_broken_off_opponent: u32,
    pub aggression_score: f32,
    pub judge_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResult {
    pub match_id: u64,
    pub seed: u64,
    pub winner: Option<usize>,
    pub reason: WinReason,
    pub duration_secs: f32,
    pub telemetry: [FighterTelemetry; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CombatEvent {
    Impact {
        time: f32,
        attacker: usize,
        defender: usize,
        part_name: String,
        damage: f32,
        world_pos: [f32; 3],
        intensity: f32,
    },
    PartBroken {
        time: f32,
        victim: usize,
        part_name: String,
        world_pos: [f32; 3],
    },
    HazardHit {
        time: f32,
        victim: usize,
        damage: f32,
        world_pos: [f32; 3],
    },
    RingOut {
        time: f32,
        victim: usize,
    },
    MatchEnd {
        result: MatchResult,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartTransform {
    pub fighter_slot: usize,
    pub part_index: usize,
    pub part_id: String,
    pub broken: bool,
    pub hp_ratio: f32,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub half_extents: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparkEvent {
    pub pos: [f32; 3],
    pub intensity: f32,
    pub is_break: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaSnapshot {
    pub tick: u32,
    pub time_secs: f32,
    pub max_duration_secs: f32,
    pub sudden_death: bool,
    pub arena_radius: f32,
    pub hazard_angle: f32,
    pub fighter_ids: [String; 2],
    pub telemetry: [FighterTelemetry; 2],
    pub parts: Vec<PartTransform>,
    pub sparks: Vec<SparkEvent>,
    pub recent_events: Vec<CombatEvent>,
    pub result: Option<MatchResult>,
}
