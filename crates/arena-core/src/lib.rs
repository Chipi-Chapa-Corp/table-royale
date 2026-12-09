pub mod match_state;
pub mod policy;
pub mod replay;
pub mod rig;
pub mod sim;

pub use match_state::{
    ArenaSnapshot, CombatEvent, FighterTelemetry, MatchConfig, MatchResult, PartTransform,
    SparkEvent, WinReason,
};
pub use policy::{DNA_BUDGET, DNA_DIM, HIDDEN_DIM, PolicyWeights, scripted_brawler_action};
pub use replay::{MatchReplay, ReplayFrame, ReplayHeader, ReplayPartMeta};
pub use rig::{
    ACTION_DIM, BuiltinRoster, ColliderShape, FighterRig, JointKind, JointSpec, MAX_JOINTS,
    NUM_FIGHTER_ARCHETYPES, OBS_DIM, PartSpec,
};
pub use sim::{ACTION_DT, ArenaSim, PHYSICS_DT, SUBSTEPS_PER_ACTION, StepOutput};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_match_across_runs() {
        let roster = BuiltinRoster::load();
        let cfg = MatchConfig::new("wooden_table", "monobloc_chair", 4242);
        let p0 = PolicyWeights::random_init("p0", "wooden_table", 11);
        let p1 = PolicyWeights::random_init("p1", "monobloc_chair", 22);

        let run = || {
            let mut sim = ArenaSim::new(
                cfg.clone(),
                [
                    roster.by_id("wooden_table").clone(),
                    roster.by_id("monobloc_chair").clone(),
                ],
            );
            let mut obs = sim.observations();
            for _ in 0..240 {
                let a0 = p0.forward_mean(&obs[0]);
                let a1 = p1.forward_mean(&obs[1]);
                let out = sim.step([a0, a1]);
                obs = out.obs;
                if out.done {
                    break;
                }
            }
            sim.snapshot()
        };

        let s1 = run();
        let s2 = run();
        assert_eq!(s1.tick, s2.tick);
        assert_eq!(s1.parts.len(), s2.parts.len());
        for (a, b) in s1.parts.iter().zip(s2.parts.iter()) {
            assert_eq!(a.pos, b.pos);
            assert_eq!(a.rot, b.rot);
            assert_eq!(a.broken, b.broken);
        }
    }

    #[test]
    fn all_fighter_pairs_simulate_cleanly_and_deal_damage() {
        let roster = BuiltinRoster::load();
        assert_eq!(roster.rigs.len(), 25);
        let ids = BuiltinRoster::all_ids();
        let mut total_hits = 0u32;

        for i in 0..ids.len() {
            let j = (i + 1) % ids.len();
            let cfg = MatchConfig::new(ids[i], ids[j], 100 + i as u64);
            let mut sim = ArenaSim::new(
                cfg,
                [roster.by_id(ids[i]).clone(), roster.by_id(ids[j]).clone()],
            );
            let mut obs = sim.observations();
            for step in 0..500 {
                let t = step as f32 * ACTION_DT;
                let a0 = scripted_brawler_action(&obs[0], t);
                let a1 = scripted_brawler_action(&obs[1], t + 0.5);
                let out = sim.step([a0, a1]);
                for f in out.obs[0].iter().chain(out.obs[1].iter()) {
                    assert!(f.is_finite(), "NaN/Inf in observation");
                }
                obs = out.obs;
                if out.done {
                    break;
                }
            }
            let snap = sim.snapshot();
            assert!(snap.result.is_some(), "match should terminate within 30s");
            total_hits += snap.telemetry[0].hits_landed + snap.telemetry[1].hits_landed;
        }
        assert!(total_hits > 0, "brawlers should land kinetic hits");
    }

    #[test]
    fn cabinet_door_slam_on_charge_deals_strong_damage() {
        let roster = BuiltinRoster::load();
        let cfg = MatchConfig::new("gothic_cabinet", "wooden_table", 9009);
        let mut sim = ArenaSim::new(
            cfg,
            [
                roster.by_id("gothic_cabinet").clone(),
                roster.by_id("wooden_table").clone(),
            ],
        );
        let a_idle = [0.0; ACTION_DIM];
        let mut max_hit = 0.0f32;
        for step in 0..55 {
            // Charge forward with doors closed, then snap all 4 doors wide open right as we reach the table!
            let open = step >= 18;
            let a_slam = if open {
                [-1.0, 1.0, -1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            } else {
                [1.0, -1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            };
            sim.step([a_slam, a_idle]);
            let snap = sim.snapshot();
            for ev in &snap.recent_events {
                if let CombatEvent::Impact { attacker: 0, damage, .. } = ev {
                    max_hit = max_hit.max(*damage);
                }
            }
        }
        assert!(
            max_hit >= 10.0,
            "charging cabinet door slam should land a strong kinetic hit (max_hit={max_hit:.1})"
        );
    }

    #[test]
    fn drawers_stay_seated_inside_cabinet_rails() {
        let roster = BuiltinRoster::load();
        let rig = roster.by_id("drawer_cabinet").clone();
        let cfg = MatchConfig::new("drawer_cabinet", "wooden_table", 9001);
        let mut sim = ArenaSim::new(cfg, [rig, roster.by_id("wooden_table").clone()]);
        let a_extend = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let a_idle = [0.0; ACTION_DIM];
        let mut max_ext = 0.0f32;

        for _ in 0..35 {
            sim.step([a_extend, a_idle]);
            let snap = sim.snapshot();
            let core = snap
                .parts
                .iter()
                .find(|p| p.fighter_slot == 0 && p.part_id == "core")
                .unwrap();
            for p in snap
                .parts
                .iter()
                .filter(|p| p.fighter_slot == 0 && p.part_id.starts_with("drawer_"))
            {
                let dx = p.pos[0] - core.pos[0];
                let dz = p.pos[2] - core.pos[2];
                let horiz = (dx * dx + dz * dz).sqrt();
                max_ext = max_ext.max(horiz);
            }
        }
        assert!(
            max_ext <= 0.21,
            "drawers must stay seated inside cabinet rails (max_ext={max_ext:.3}m)"
        );
    }

    #[test]
    fn hutch_doors_swing_outward_not_inward() {
        let roster = BuiltinRoster::load();
        let rig = roster.by_id("vintage_cabinet").clone();
        let cfg = MatchConfig::new("vintage_cabinet", "wooden_table", 9002);
        let mut sim = ArenaSim::new(cfg, [rig, roster.by_id("wooden_table").clone()]);
        let snap0 = sim.snapshot();
        let core0 = snap0
            .parts
            .iter()
            .find(|p| p.fighter_slot == 0 && p.part_id == "core")
            .unwrap();
        use rapier3d::prelude::{Rotation, Vector};
        let q0 = Rotation::from_xyzw(core0.rot[0], core0.rot[1], core0.rot[2], core0.rot[3]);
        let init_z: std::collections::HashMap<String, f32> = snap0
            .parts
            .iter()
            .filter(|p| p.fighter_slot == 0 && p.part_id.starts_with("door_"))
            .map(|p| {
                let rel = Vector::from_array(p.pos) - Vector::from_array(core0.pos);
                (p.part_id.clone(), (q0.inverse() * rel).z)
            })
            .collect();

        // door_fl ([-2,0]) -> cmd=-1 opens; door_ml ([0,2]) -> cmd=+1 opens; door_mr -> -1; door_fr -> +1
        let a_open = [-1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let a_idle = [0.0; ACTION_DIM];
        for _ in 0..18 {
            sim.step([a_open, a_idle]);
        }
        let snap1 = sim.snapshot();
        let core1 = snap1
            .parts
            .iter()
            .find(|p| p.fighter_slot == 0 && p.part_id == "core")
            .unwrap();
        let q1 = Rotation::from_xyzw(core1.rot[0], core1.rot[1], core1.rot[2], core1.rot[3]);
        for p in snap1
            .parts
            .iter()
            .filter(|p| p.fighter_slot == 0 && p.part_id.starts_with("door_"))
        {
            let rel = Vector::from_array(p.pos) - Vector::from_array(core1.pos);
            let local_z = (q1.inverse() * rel).z;
            let dz = local_z - init_z[&p.part_id];
            assert!(
                dz > 0.05,
                "{} swung inward instead of outward (dz={dz:+.3}m)",
                p.part_id
            );
        }
    }

    #[test]
    fn grounded_vertical_foot_push_hops_and_lands() {
        let roster = BuiltinRoster::load();
        let rig = roster.by_id("monobloc_chair").clone();
        let cfg = MatchConfig::new("monobloc_chair", "wooden_table", 9003);
        let mut sim = ArenaSim::new(cfg, [rig, roster.by_id("wooden_table").clone()]);
        let y_start = sim.snapshot().parts[0].pos[1];
        let a_hop = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let a_idle = [0.0; ACTION_DIM];
        let mut max_y = y_start;
        for _ in 0..25 {
            sim.step([a_hop, a_idle]);
            let y = sim.snapshot().parts[0].pos[1];
            max_y = max_y.max(y);
        }
        assert!(
            max_y > y_start + 0.14 && max_y < y_start + 1.2,
            "monobloc should hop cleanly off the floor without flying away (start={y_start:.2}, max={max_y:.2})"
        );
    }

    #[test]
    fn fighters_do_not_self_trip_when_accelerating_forward() {
        let roster = BuiltinRoster::load();
        for rig in &roster.rigs {
            let cfg = MatchConfig::new(rig.id.clone(), rig.id.clone(), 555);
            let mut sim = ArenaSim::new(cfg, [rig.clone(), rig.clone()]);
            let a_drive = [0.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0];
            let a_idle = [0.0; ACTION_DIM];
            for _ in 0..12 {
                let out = sim.step([a_drive, a_idle]);
                let up_y = out.obs[0][2];
                assert!(
                    up_y > 0.65,
                    "{} self-tripped during normal forward drive (up_y={up_y:.2})",
                    rig.id
                );
            }
        }
    }

    #[test]
    fn slow_leaning_contact_deals_zero_damage() {
        let roster = BuiltinRoster::load();
        let cfg = MatchConfig::new("wooden_table", "drawer_cabinet", 9004);
        let mut sim = ArenaSim::new(
            cfg,
            [
                roster.by_id("wooden_table").clone(),
                roster.by_id("drawer_cabinet").clone(),
            ],
        );
        let a_idle = [0.0; ACTION_DIM];
        let a_crawl = [0.0, 0.0, 0.0, 0.0, 0.18, 0.0, 0.0, 0.0, 0.0, 0.0];
        for _ in 0..120 {
            sim.step([a_idle, a_crawl]);
        }
        let snap = sim.snapshot();
        assert_eq!(
            snap.telemetry[0].damage_dealt + snap.telemetry[1].damage_dealt,
            0.0,
            "slow leaning/pushing contact must deal zero damage"
        );
    }

    #[test]
    fn all_fighter_cores_touch_floor_at_spawn() {
        let roster = BuiltinRoster::load();
        for rig in &roster.rigs {
            let core = &rig.parts[rig.core_index()];
            let bot = core.initial_pos[1] - core.half_extents[1];
            assert!(
                bot <= 0.015,
                "{} core collider floats above floor (bot={bot:.3}m)",
                rig.id
            );
        }
    }

    #[test]
    fn timeout_always_draws_even_with_damage_lead_and_punishes_both() {
        let roster = BuiltinRoster::load();
        let mut cfg = MatchConfig::new("wooden_table", "monobloc_chair", 9009);
        cfg.max_duration_secs = 2.0;
        let mut sim = ArenaSim::new(
            cfg,
            [
                roster.by_id("wooden_table").clone(),
                roster.by_id("monobloc_chair").clone(),
            ],
        );
        let charge = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let idle = [0.0; ACTION_DIM];
        let mut final_out = None;
        for _ in 0..100 {
            let out = sim.step([charge, idle]);
            if out.done {
                final_out = Some(out);
                break;
            }
        }
        let out = final_out.expect("match should finish at max_duration_secs");
        let res = out.result.expect("result present");
        assert_eq!(res.reason, WinReason::Draw);
        assert_eq!(res.winner, None);
        assert!(
            out.rewards[0] <= -14.0 && out.rewards[1] <= -14.0,
            "draw must punish both fighters like a loss, got {:?}",
            out.rewards
        );
    }
}
