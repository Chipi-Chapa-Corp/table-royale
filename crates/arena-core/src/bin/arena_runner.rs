use std::env;
use std::fs;

use arena_core::replay::{MatchReplay, ReplayFrame, ReplayHeader, ReplayPartMeta};
use arena_core::{
    ArenaSim, BuiltinRoster, CombatEvent, DNA_DIM, MatchConfig, PHYSICS_DT, PolicyWeights,
    SUBSTEPS_PER_ACTION, WinReason,
};
use k256::ecdsa::{RecoveryId, Signature, VerifyingKey};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use sha3::{Digest, Keccak256};

const CHAMPION_JSON: &str = include_str!("../../../../assets/policies/universal_champion.json");
const VARIANCE: f32 = 0.06;
const RECORD_STRIDE: usize = 2; // Record at 30 Hz (every 2 physics substeps), interpolated to 120/144/165+ Hz on client
const AFTERMATH_FRAMES: usize = 54; // 1.8s real aftermath -> ~7.5s at 0.22x slow-mo KO cutscene

fn record_frame(sim: &mut ArenaSim) -> ReplayFrame {
    let snap = sim.snapshot();
    let mut broken_mask = 0u32;
    let mut transforms = Vec::with_capacity(snap.parts.len());
    for (i, p) in snap.parts.iter().enumerate() {
        if p.broken && i < 32 {
            broken_mask |= 1u32 << i;
        }
        transforms.push([
            p.pos[0], p.pos[1], p.pos[2], p.rot[0], p.rot[1], p.rot[2], p.rot[3],
        ]);
    }
    ReplayFrame {
        time_secs: snap.time_secs,
        hp: [snap.telemetry[0].core_hp, snap.telemetry[1].core_hp],
        sudden_death: snap.sudden_death,
        broken_mask,
        transforms,
    }
}

fn simulate_once(
    roster: &BuiltinRoster,
    policy: &PolicyWeights,
    f0_id: &str,
    f1_id: &str,
    dna0: &[f32; DNA_DIM],
    dna1: &[f32; DNA_DIM],
    variance: f32,
    seed: u64,
) -> MatchReplay {
    let r0 = roster.by_id(f0_id).clone();
    let r1 = roster.by_id(f1_id).clone();
    let names = [r0.name.clone(), r1.name.clone()];
    let accents = [r0.accent_color, r1.accent_color];
    let max_hp = [r0.core_hp, r1.core_hp];
    let cfg = MatchConfig::new(r0.id.clone(), r1.id.clone(), seed);
    let arena_radius = cfg.arena_radius;
    let max_duration_secs = cfg.max_duration_secs;

    let mut sim = ArenaSim::new(cfg, [r0, r1]);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);

    let init_snap = sim.snapshot();
    let parts_meta: Vec<ReplayPartMeta> = init_snap
        .parts
        .iter()
        .map(|p| ReplayPartMeta {
            fighter_slot: p.fighter_slot as u8,
            part_id: p.part_id.clone(),
            half_extents: p.half_extents,
        })
        .collect();

    let mut frames = Vec::with_capacity(640);
    frames.push(record_frame(&mut sim));

    let mut all_events: Vec<CombatEvent> = Vec::new();
    let mut last_ev_len = 0usize;
    let mut sub_count = 0usize;

    for _action_tick in 0..540 {
        if sim.is_done() {
            break;
        }
        let obs = sim.observations();
        let a0 = policy.act_dna(&obs[0], dna0, &mut rng, variance);
        let a1 = policy.act_dna(&obs[1], dna1, &mut rng, variance);
        let smoothed = sim.begin_action_step([a0, a1]);
        for _ in 0..SUBSTEPS_PER_ACTION {
            sim.step_one_substep(smoothed);
            sub_count += 1;
            if sub_count % RECORD_STRIDE == 0 || sim.is_done() {
                frames.push(record_frame(&mut sim));
            }
            if sim.is_done() {
                break;
            }
        }
        sim.finish_action_step(smoothed);
        let snap = sim.snapshot();
        if snap.recent_events.len() > last_ev_len {
            all_events.extend_from_slice(&snap.recent_events[last_ev_len..]);
            last_ev_len = snap.recent_events.len();
        }
    }

    let main_frame_count = frames.len() as u32;
    let result = sim
        .result()
        .cloned()
        .expect("match must terminate within 540 action steps");

    // Record real physics aftermath frames for the dramatic slow-motion KO cutscene!
    for _ in 0..AFTERMATH_FRAMES {
        for _ in 0..RECORD_STRIDE {
            sim.step_aftermath_substep();
        }
        frames.push(record_frame(&mut sim));
    }

    let header = ReplayHeader {
        fighter_ids: [f0_id.to_string(), f1_id.to_string()],
        fighter_names: names,
        accent_colors: accents,
        arena_radius,
        max_duration_secs,
        max_hp,
        dt: PHYSICS_DT * RECORD_STRIDE as f32,
        main_frame_count,
        total_frame_count: frames.len() as u32,
        parts: parts_meta,
        events: all_events,
        result,
    };

    MatchReplay { header, frames }
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    let hex = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char).to_digit(16)?;
        let lo = (bytes[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn verify_eth_personal_sign(expected_addr: &str, message: &[u8], sig_hex: &str) -> Result<String, &'static str> {
    let expected = decode_hex(expected_addr).ok_or("invalid address hex")?;
    if expected.len() != 20 {
        return Err("address must be 20 bytes");
    }
    let sig_bytes = decode_hex(sig_hex).ok_or("invalid signature hex")?;
    if sig_bytes.len() != 65 {
        return Err("signature must be 65 bytes");
    }
    let v_raw = sig_bytes[64];
    let rec_byte = match v_raw {
        0 | 1 => v_raw,
        27 | 28 => v_raw - 27,
        _ => return Err("invalid recovery id"),
    };
    let rec_id = RecoveryId::from_byte(rec_byte).ok_or("invalid recovery id")?;
    let sig = Signature::from_slice(&sig_bytes[..64]).map_err(|_| "invalid signature bytes")?;

    let prefix = format!("\x19Ethereum Signed Message:\n{}", message.len());
    let mut hasher = Keccak256::new();
    hasher.update(prefix.as_bytes());
    hasher.update(message);
    let digest: [u8; 32] = hasher.finalize().into();

    let vk = VerifyingKey::recover_from_prehash(&digest, &sig, rec_id)
        .map_err(|_| "ecrecover failed")?;
    let uncompressed = vk.to_encoded_point(false);
    let pub_bytes = uncompressed.as_bytes();
    if pub_bytes.len() != 65 || pub_bytes[0] != 0x04 {
        return Err("invalid recovered key");
    }
    let mut addr_hasher = Keccak256::new();
    addr_hasher.update(&pub_bytes[1..]);
    let addr_hash = addr_hasher.finalize();
    let recovered = &addr_hash[12..32];

    let mut diff = 0u8;
    for (a, b) in recovered.iter().zip(expected.iter()) {
        diff |= a ^ b;
    }
    if diff != 0 {
        return Err("signer mismatch");
    }
    let mut hex_addr = String::with_capacity(42);
    hex_addr.push_str("0x");
    for b in recovered {
        use std::fmt::Write as _;
        let _ = write!(&mut hex_addr, "{b:02x}");
    }
    Ok(hex_addr)
}

fn parse_dna_csv(raw: &str) -> [f32; DNA_DIM] {
    let mut out = [0.0f32; DNA_DIM];
    for (i, tok) in raw.split(',').take(DNA_DIM).enumerate() {
        if let Ok(v) = tok.trim().parse::<f32>() {
            if v.is_finite() {
                out[i] = v.clamp(-1.0, 1.0);
            }
        }
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "verify-eth" {
        if args.len() != 5 {
            eprintln!("Usage: arena-runner verify-eth <address> <message_hex> <signature_hex>");
            std::process::exit(2);
        }
        let msg = match decode_hex(&args[3]) {
            Some(m) => m,
            None => {
                println!("{}", serde_json::json!({"ok": false, "error": "invalid message hex"}));
                std::process::exit(1);
            }
        };
        match verify_eth_personal_sign(&args[2], &msg, &args[4]) {
            Ok(addr) => {
                println!("{}", serde_json::json!({"ok": true, "address": addr}));
                return;
            }
            Err(err) => {
                println!("{}", serde_json::json!({"ok": false, "error": err}));
                std::process::exit(1);
            }
        }
    }
    if args.len() < 5 {
        eprintln!("Usage: arena-runner <fighter0> <fighter1> <seed> <out_replay_path> [--policy path] [--dna0 csv] [--dna1 csv] [--variance f32] [--no-reroll]");
        std::process::exit(2);
    }
    let f0 = &args[1];
    let f1 = &args[2];
    let base_seed: u64 = args[3].parse().expect("valid u64 seed");
    let out_path = &args[4];

    let mut policy_path: Option<String> = None;
    let mut dna0 = [0.0f32; DNA_DIM];
    let mut dna1 = [0.0f32; DNA_DIM];
    let mut variance = VARIANCE;
    let mut max_attempts = 10u64;

    let mut idx = 5;
    while idx < args.len() {
        match args[idx].as_str() {
            "--policy" if idx + 1 < args.len() => {
                policy_path = Some(args[idx + 1].clone());
                idx += 2;
            }
            "--dna0" if idx + 1 < args.len() => {
                dna0 = parse_dna_csv(&args[idx + 1]);
                idx += 2;
            }
            "--dna1" if idx + 1 < args.len() => {
                dna1 = parse_dna_csv(&args[idx + 1]);
                idx += 2;
            }
            "--variance" if idx + 1 < args.len() => {
                variance = args[idx + 1].parse::<f32>().unwrap_or(VARIANCE).clamp(0.0, 0.5);
                idx += 2;
            }
            "--no-reroll" => {
                max_attempts = 1;
                idx += 1;
            }
            _ => idx += 1,
        }
    }

    let roster = BuiltinRoster::load();
    let policy = match policy_path {
        Some(ref p) => {
            let txt = fs::read_to_string(p).expect("read external policy json");
            PolicyWeights::from_json(&txt).expect("valid external policy")
        }
        None => PolicyWeights::from_json(CHAMPION_JSON).expect("valid embedded policy"),
    };

    // Re-roll up to 10 derived seeds if a fight draws, so bettors always get a decisive KO/Ring-Out!
    let mut chosen_replay = None;
    let mut chosen_seed = base_seed;
    for attempt in 0..max_attempts {
        let seed = base_seed.wrapping_add(attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15)) & 0x7FFF_FFFF_FFFF_FFFF;
        let rep = simulate_once(&roster, &policy, f0, f1, &dna0, &dna1, variance, seed);
        if rep.header.result.winner.is_some() {
            chosen_seed = seed;
            chosen_replay = Some(rep);
            break;
        }
        chosen_seed = seed;
        chosen_replay = Some(rep);
    }

    let replay = chosen_replay.expect("replay produced");
    let bin = replay.encode_binary();
    fs::write(out_path, &bin).expect("write replay binary");

    let res = &replay.header.result;
    let reason = match res.reason {
        WinReason::RingOut => "RING-OUT",
        WinReason::Destruction => "KNOCKOUT",
        WinReason::Draw => "DRAW",
        _ => "FINISH",
    };
    let summary = serde_json::json!({
        "seed": chosen_seed,
        "winner": res.winner,
        "reason": reason,
        "duration": res.duration_secs,
        "dmg0": res.telemetry[0].damage_dealt,
        "dmg1": res.telemetry[1].damage_dealt,
        "brk0": res.telemetry[0].parts_broken_off_opponent,
        "brk1": res.telemetry[1].parts_broken_off_opponent,
        "frames": replay.header.total_frame_count,
        "bytes": bin.len(),
    });
    println!("{summary}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use k256::ecdsa::SigningKey;

    fn sign_eip191(sk: &SigningKey, message: &[u8]) -> (String, String) {
        let prefix = format!("\x19Ethereum Signed Message:\n{}", message.len());
        let mut h = Keccak256::new();
        h.update(prefix.as_bytes());
        h.update(message);
        let digest: [u8; 32] = h.finalize().into();

        let (sig, rec_id) = sk.sign_prehash_recoverable(&digest).expect("sign");
        let mut sig_bytes = [0u8; 65];
        sig_bytes[..64].copy_from_slice(&sig.to_bytes());
        sig_bytes[64] = rec_id.to_byte() + 27;

        let vk = sk.verifying_key();
        let pub_uncompressed = vk.to_encoded_point(false);
        let mut ah = Keccak256::new();
        ah.update(&pub_uncompressed.as_bytes()[1..]);
        let addr_bytes = &ah.finalize()[12..32];

        let mut addr_hex = String::from("0x");
        for b in addr_bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut addr_hex, "{b:02x}");
        }
        let mut sig_hex = String::from("0x");
        for b in sig_bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut sig_hex, "{b:02x}");
        }
        (addr_hex, sig_hex)
    }

    #[test]
    fn verifies_valid_eip191_signature_and_rejects_tampering() {
        let sk = SigningKey::from_bytes((&[0x42u8; 32]).into()).unwrap();
        let msg = b"table-royale wants you to sign in\nNonce: abc123";
        let (addr, sig) = sign_eip191(&sk, msg);

        assert_eq!(verify_eth_personal_sign(&addr, msg, &sig).unwrap(), addr);
        assert!(verify_eth_personal_sign(&addr, b"tampered message", &sig).is_err());
        assert!(verify_eth_personal_sign("0x000000000000000000000000000000000000dead", msg, &sig).is_err());
    }
}
