use serde::{Deserialize, Serialize};

use crate::match_state::{ArenaSnapshot, CombatEvent, MatchResult, PartTransform};

pub const REPLAY_MAGIC: &[u8; 4] = b"TRR1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayPartMeta {
    pub fighter_slot: u8,
    pub part_id: String,
    pub half_extents: [f32; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayHeader {
    pub fighter_ids: [String; 2],
    pub fighter_names: [String; 2],
    pub accent_colors: [[f32; 3]; 2],
    pub arena_radius: f32,
    pub max_duration_secs: f32,
    pub max_hp: [f32; 2],
    pub dt: f32,
    pub main_frame_count: u32,
    pub total_frame_count: u32,
    pub parts: Vec<ReplayPartMeta>,
    pub events: Vec<CombatEvent>,
    pub result: MatchResult,
}

#[derive(Debug, Clone)]
pub struct ReplayFrame {
    pub time_secs: f32,
    pub hp: [f32; 2],
    pub sudden_death: bool,
    pub broken_mask: u32,
    pub transforms: Vec<[f32; 7]>,
}

#[derive(Debug, Clone)]
pub struct MatchReplay {
    pub header: ReplayHeader,
    pub frames: Vec<ReplayFrame>,
}

impl MatchReplay {
    pub fn encode_binary(&self) -> Vec<u8> {
        let header_json = serde_json::to_vec(&self.header).expect("serialize replay header");
        let n_parts = self.header.parts.len();
        let frame_bytes = 4 + 4 + 4 + 4 + 4 + n_parts * 28;
        let mut out = Vec::with_capacity(8 + header_json.len() + self.frames.len() * frame_bytes);
        out.extend_from_slice(REPLAY_MAGIC);
        out.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
        out.extend_from_slice(&header_json);
        for f in &self.frames {
            out.extend_from_slice(&f.time_secs.to_le_bytes());
            out.extend_from_slice(&f.hp[0].to_le_bytes());
            out.extend_from_slice(&f.hp[1].to_le_bytes());
            let flags: u32 = if f.sudden_death { 1 } else { 0 };
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&f.broken_mask.to_le_bytes());
            for t in &f.transforms {
                for v in t {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    pub fn decode_binary(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 || &data[0..4] != REPLAY_MAGIC {
            return Err("invalid replay magic".into());
        }
        let hdr_len = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if data.len() < 8 + hdr_len {
            return Err("truncated replay header".into());
        }
        let header: ReplayHeader = serde_json::from_slice(&data[8..8 + hdr_len])
            .map_err(|e| format!("bad replay header: {e}"))?;
        let n_parts = header.parts.len();
        let n_frames = header.total_frame_count as usize;
        let frame_bytes = 20 + n_parts * 28;
        let body = &data[8 + hdr_len..];
        if body.len() < n_frames * frame_bytes {
            return Err("truncated replay frame buffer".into());
        }

        let mut frames = Vec::with_capacity(n_frames);
        let mut cur = 0usize;
        let read_f32 = |buf: &[u8], off: usize| -> f32 {
            f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let read_u32 = |buf: &[u8], off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };

        for _ in 0..n_frames {
            let time_secs = read_f32(body, cur);
            let hp0 = read_f32(body, cur + 4);
            let hp1 = read_f32(body, cur + 8);
            let flags = read_u32(body, cur + 12);
            let broken_mask = read_u32(body, cur + 16);
            cur += 20;
            let mut transforms = Vec::with_capacity(n_parts);
            for _ in 0..n_parts {
                let mut t = [0.0f32; 7];
                for v in &mut t {
                    *v = read_f32(body, cur);
                    cur += 4;
                }
                transforms.push(t);
            }
            frames.push(ReplayFrame {
                time_secs,
                hp: [hp0, hp1],
                sudden_death: (flags & 1) != 0,
                broken_mask,
                transforms,
            });
        }
        Ok(Self { header, frames })
    }

    pub fn snapshot_at(&self, frame_idx: usize, include_result: bool) -> ArenaSnapshot {
        let idx = frame_idx.min(self.frames.len().saturating_sub(1));
        let f = &self.frames[idx];
        let parts: Vec<PartTransform> = self
            .header
            .parts
            .iter()
            .enumerate()
            .map(|(i, meta)| {
                let t = f.transforms[i];
                let broken = (f.broken_mask & (1u32 << (i.min(31)))) != 0;
                PartTransform {
                    fighter_slot: meta.fighter_slot as usize,
                    part_index: i,
                    part_id: meta.part_id.clone(),
                    broken,
                    hp_ratio: if broken { 0.0 } else { 1.0 },
                    pos: [t[0], t[1], t[2]],
                    rot: [t[3], t[4], t[5], t[6]],
                    half_extents: meta.half_extents,
                }
            })
            .collect();
        let make_tel = |slot: usize| {
            let mut t = self.header.result.telemetry[slot].clone();
            t.core_hp = f.hp[slot];
            t.max_core_hp = self.header.max_hp[slot];
            t
        };
        ArenaSnapshot {
            tick: idx as u32,
            time_secs: f.time_secs,
            max_duration_secs: self.header.max_duration_secs,
            arena_radius: self.header.arena_radius,
            sudden_death: f.sudden_death,
            hazard_angle: 0.0,
            fighter_ids: self.header.fighter_ids.clone(),
            parts,
            telemetry: [make_tel(0), make_tel(1)],
            sparks: Vec::new(),
            recent_events: Vec::new(),
            result: if include_result {
                Some(self.header.result.clone())
            } else {
                None
            },
        }
    }
}
