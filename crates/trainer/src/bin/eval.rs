use std::path::PathBuf;

use arena_core::{
    ACTION_DIM, ACTION_DT, ArenaSim, BuiltinRoster, MatchConfig, PolicyWeights, WinReason,
    scripted_brawler_action,
};

fn main() {
    let policy_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("assets/policies/universal_champion.json"));

    let roster = BuiltinRoster::load();
    let policy = PolicyWeights::from_json(
        &std::fs::read_to_string(&policy_path).expect("read policy json"),
    )
    .expect("valid policy json");

    println!("=== 1. OPEN-LOOP MOBILITY CHECK (fwd=+1.0, yaw=0.0, 3 seconds) ===");
    for rig in &roster.rigs {
        let cfg = MatchConfig::new(rig.id.clone(), rig.id.clone(), 777);
        let mut sim = ArenaSim::new(cfg, [rig.clone(), rig.clone()]);
        let snap0 = sim.snapshot();
        let p0_start = snap0.parts[0].pos;
        let p1_start = snap0.parts.iter().find(|p| p.fighter_slot == 1).unwrap().pos;
        let d_start = ((p1_start[0] - p0_start[0]).powi(2) + (p1_start[2] - p0_start[2]).powi(2)).sqrt();

        let mut max_disp = 0.0f32;
        let mut min_dist = d_start;
        for step in 0..45 {
            let phase = step as f32 * 0.5;
            let a = [
                phase.sin(),
                (-phase).sin(),
                phase.cos(),
                (-phase).cos(),
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let out = sim.step([a, [0.0; ACTION_DIM]]);
            let s = sim.snapshot();
            let p0 = s.parts[0].pos;
            let p1 = s.parts.iter().find(|p| p.fighter_slot == 1).unwrap().pos;
            let disp = ((p0[0] - p0_start[0]).powi(2) + (p0[2] - p0_start[2]).powi(2)).sqrt();
            let dist = ((p1[0] - p0[0]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
            max_disp = max_disp.max(disp);
            min_dist = min_dist.min(dist);
            if out.done {
                break;
            }
        }
        let s_end = sim.snapshot();
        println!(
            "  {:16} | start_dist={:.2}m -> min_dist={:.2}m | max_disp={:.2}m | dmg0={:.1} hits0={}",
            rig.id, d_start, min_dist, max_disp, s_end.telemetry[0].damage_dealt, s_end.telemetry[0].hits_landed
        );
    }

    println!("\n=== 2. CHAMPION TRACE (wooden_table vs barber_chair, seed=4242) ===");
    {
        let cfg = MatchConfig::new("wooden_table", "barber_chair", 4242);
        let mut sim = ArenaSim::new(
            cfg,
            [
                roster.by_id("wooden_table").clone(),
                roster.by_id("barber_chair").clone(),
            ],
        );
        let mut obs = sim.observations();
        for step in 0..460 {
            let a0 = policy.forward_mean(&obs[0]);
            let a1 = policy.forward_mean(&obs[1]);
            let out = sim.step([a0, a1]);
            if step % 30 == 0 || out.done {
                let s = sim.snapshot();
                let p0 = s.parts[0].pos;
                let p1 = s.parts.iter().find(|p| p.fighter_slot == 1).unwrap().pos;
                let dist = ((p1[0] - p0[0]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
                println!(
                    "  t={:4.1}s | dist={:.2}m | p0=({:+.2},{:+.2},{:+.2}) fwd0={:+.2} yaw0={:+.2} | p1=({:+.2},{:+.2},{:+.2}) fwd1={:+.2} yaw1={:+.2} | dmg={:.0}/{:.0} hp={:.0}/{:.0}",
                    s.time_secs, dist,
                    p0[0], p0[1], p0[2], a0[4], a0[5],
                    p1[0], p1[1], p1[2], a1[4], a1[5],
                    s.telemetry[0].damage_dealt, s.telemetry[1].damage_dealt,
                    s.telemetry[0].core_hp, s.telemetry[1].core_hp,
                );
            }
            obs = out.obs;
            if out.done {
                println!("  RESULT: {:?}", out.result.as_ref().map(|r| (r.winner, r.reason, r.duration_secs)));
                break;
            }
        }
    }

    println!("\n=== 3. 32-MATCH BENCHMARK: CHAMPION vs CHAMPION ===");
    eval_suite(&roster, &policy, false);

    println!("\n=== 4. 32-MATCH BENCHMARK: CHAMPION vs SCRIPTED BRAWLER ===");
    eval_suite(&roster, &policy, true);
}

fn eval_suite(roster: &BuiltinRoster, policy: &PolicyWeights, opp_scripted: bool) {
    let n = roster.rigs.len();
    let mut ko = 0u32;
    let mut ringout = 0u32;
    let mut self_ro = 0u32;
    let mut destr = 0u32;
    let mut judge = 0u32;
    let mut draw = 0u32;
    let mut p0_wins = 0u32;
    let mut total_dmg = 0.0f32;
    let mut total_brk = 0u32;
    let mut total_dur = 0.0f32;
    let mut upright_steps = 0u64;
    let mut total_steps = 0u64;
    let mut count = 0u32;
    let mut fighter_wins = vec![0u32; n];
    let mut fighter_self_ro = vec![0u32; n];
    let mut fighter_games = vec![0u32; n];

    for i in 0..n {
        for k in 0..5 {
            let j = (i * 3 + k * 4 + 1) % n;
            let seed = 1000 + (i * 100 + j * 10 + k) as u64;
            let r0 = roster.rigs[i].clone();
            let r1 = roster.rigs[j].clone();
            let mut sim = ArenaSim::new(MatchConfig::new(r0.id.clone(), r1.id.clone(), seed), [r0, r1]);
            let mut obs = sim.observations();
            for step in 0..500 {
                let a0 = policy.forward_mean(&obs[0]);
                let a1 = if opp_scripted {
                    scripted_brawler_action(&obs[1], step as f32 * ACTION_DT)
                } else {
                    policy.forward_mean(&obs[1])
                };
                let out = sim.step([a0, a1]);
                total_steps += 2;
                if out.obs[0][2] > 0.68 {
                    upright_steps += 1;
                }
                if out.obs[1][2] > 0.68 {
                    upright_steps += 1;
                }
                obs = out.obs;
                if out.done {
                    break;
                }
            }
            let self_ro_victim = sim.last_self_ringout_victim();
            let s = sim.snapshot();
            if let Some(res) = s.result {
                count += 1;
                fighter_games[i] += 1;
                total_dur += res.duration_secs;
                total_dmg += res.telemetry[0].damage_dealt + res.telemetry[1].damage_dealt;
                total_brk += res.telemetry[0].parts_broken_off_opponent + res.telemetry[1].parts_broken_off_opponent;
                if res.winner == Some(0) {
                    p0_wins += 1;
                    fighter_wins[i] += 1;
                }
                if self_ro_victim == Some(0) {
                    fighter_self_ro[i] += 1;
                }
                match res.reason {
                    WinReason::RingOut => {
                        ko += 1;
                        ringout += 1;
                        if self_ro_victim.is_some() {
                            self_ro += 1;
                        }
                    }
                    WinReason::Destruction | WinReason::Immobilized => { ko += 1; destr += 1; }
                    WinReason::JudgesDecision => judge += 1,
                    WinReason::Draw => draw += 1,
                }
            }
        }
    }
    let c = count.max(1) as f32;
    let upright_pct = upright_steps as f32 * 100.0 / total_steps.max(1) as f32;
    println!(
        "  Matches={count} | P0 Win={:.0}% | KO={:.0}% (TrueRO={:.0}%, SelfRO={:.0}%, Destr={:.0}%) | Judge={:.0}% | Draw={:.0}% | Upright={:.0}% | AvgDur={:.1}s | AvgDmg={:.1} | AvgBrk={:.2}",
        p0_wins as f32 * 100.0 / c,
        ko as f32 * 100.0 / c,
        (ringout - self_ro) as f32 * 100.0 / c,
        self_ro as f32 * 100.0 / c,
        destr as f32 * 100.0 / c,
        judge as f32 * 100.0 / c,
        draw as f32 * 100.0 / c,
        upright_pct,
        total_dur / c,
        total_dmg / c,
        total_brk as f32 / c,
    );
    for i in 0..n {
        let g = fighter_games[i].max(1) as f32;
        println!(
            "    {:16} | Win={:3.0}% | P0 SelfRO={:2.0}%",
            roster.rigs[i].id,
            fighter_wins[i] as f32 * 100.0 / g,
            fighter_self_ro[i] as f32 * 100.0 / g,
        );
    }
}
