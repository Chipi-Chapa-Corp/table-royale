use std::path::PathBuf;
use std::time::Instant;

use trainer::{GpuPpoLearner, PpoHyperparams, VecArenaEnv};

fn pfsp_weights(stats: &[(f32, f32)]) -> Vec<f32> {
    stats
        .iter()
        .map(|&(wins, games)| {
            let wr = if games > 0.5 { wins / games } else { 0.5 };
            let hardness = (1.0 - wr + 0.15).clamp(0.05, 1.15);
            hardness * hardness
        })
        .collect()
}

fn main() {
    let mut target_steps: u64 = 8_000_000;
    let mut num_envs: usize = 256;
    let mut horizon: usize = 64;
    let mut out_path = PathBuf::from("assets/policies/universal_champion.json");
    let mut target_fighter: Option<String> = None;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => {
                target_steps = args[i + 1].parse().expect("valid --steps");
                i += 2;
            }
            "--envs" if i + 1 < args.len() => {
                num_envs = args[i + 1].parse().expect("valid --envs");
                i += 2;
            }
            "--horizon" if i + 1 < args.len() => {
                horizon = args[i + 1].parse().expect("valid --horizon");
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--fighter" if i + 1 < args.len() => {
                target_fighter = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut learner = GpuPpoLearner::new(2026);
    let mut env = VecArenaEnv::new(num_envs, 2026, target_fighter.clone());
    println!("Table Royale GPU Trainer | Device: {}", learner.device_label);
    println!(
        "Config: envs={num_envs} ({} active streams), horizon={horizon}, target_steps={target_steps}, out={}",
        env.num_streams(),
        out_path.display()
    );

    let mut hp = PpoHyperparams::default();
    let base_lr = hp.learning_rate;
    let base_ent = hp.entropy_coef;
    let fighter_tag = target_fighter.unwrap_or_else(|| "universal".to_string());
    let mut pool = Vec::new();
    let mut pool_stats: Vec<(f32, f32)> = Vec::new();
    let mut total_steps = 0u64;
    let mut iter = 0u64;
    let start_all = Instant::now();

    while total_steps < target_steps {
        let frac = (total_steps as f64 / target_steps.max(1) as f64).clamp(0.0, 1.0);
        hp.learning_rate = base_lr * (1.0 - 0.85 * frac);
        hp.entropy_coef = base_ent * (1.0 - frac as f32).max(0.0);
        let brawler_prob = (0.35 - 0.25 * frac as f32).clamp(0.10, 0.35);
        let weights = pfsp_weights(&pool_stats);

        let t0 = Instant::now();
        let pol = learner.export_policy("table_royale_ppo", &fighter_tag, total_steps);

        let r0 = Instant::now();
        let batch = env.collect_rollout(&pol, &pool, &weights, brawler_prob, horizon);
        let r_ms = r0.elapsed().as_secs_f32() * 1000.0;

        for &(idx, won) in &batch.pool_outcomes {
            if let Some((w, g)) = pool_stats.get_mut(idx) {
                *w = *w * 0.96 + if won { 1.0 } else { 0.0 };
                *g = *g * 0.96 + 1.0;
            }
        }

        let u0 = Instant::now();
        let stats = learner.update(&batch, &hp);
        let u_ms = u0.elapsed().as_secs_f32() * 1000.0;

        iter += 1;
        let delta = (batch.num_steps * batch.num_streams) as u64;
        total_steps += delta;
        let sps = delta as f32 / t0.elapsed().as_secs_f32().max(1e-4);

        if iter % 8 == 0 {
            pool.push(learner.export_policy("table_royale_ppo", &fighter_tag, total_steps));
            pool_stats.push((0.0, 0.0));
            if pool.len() > 16 {
                pool.remove(0);
                pool_stats.remove(0);
            }
        }

        let n_ep = batch.completed_episodes.len().max(1) as f32;
        let mean_rew = batch
            .completed_episodes
            .iter()
            .map(|e| e.reward_sum)
            .sum::<f32>()
            / n_ep;
        let mean_dmg = batch
            .completed_episodes
            .iter()
            .map(|e| e.damage_dealt)
            .sum::<f32>()
            / n_ep;
        let mean_brk = batch
            .completed_episodes
            .iter()
            .map(|e| e.parts_broken as f32)
            .sum::<f32>()
            / n_ep;
        let win_pct =
            batch.completed_episodes.iter().filter(|e| e.won).count() as f32 * 100.0 / n_ep;
        let ko_pct =
            batch.completed_episodes.iter().filter(|e| e.ko_win).count() as f32 * 100.0 / n_ep;
        let draw_pct =
            batch.completed_episodes.iter().filter(|e| e.draw).count() as f32 * 100.0 / n_ep;

        if iter == 1 || iter % 5 == 0 || total_steps >= target_steps {
            println!(
                "iter {:4} | steps {:9} | {:7.0} sps (sim {:5.1}ms, gpu {:5.1}ms) | rew {:+6.2} | dmg {:5.1} | brk {:4.2} | win {:4.1}% | ko {:4.1}% | draw {:4.1}% | kl {:.4} | std {:.2}",
                iter,
                total_steps,
                sps,
                r_ms,
                u_ms,
                mean_rew,
                mean_dmg,
                mean_brk,
                win_pct,
                ko_pct,
                draw_pct,
                stats.approx_kl,
                stats.mean_std
            );
        }
    }

    let final_pol = learner.export_policy("table_royale_champion", &fighter_tag, total_steps);
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("create policy output dir");
    }
    std::fs::write(&out_path, final_pol.to_json_pretty()).expect("write champion policy");
    let kb = std::fs::metadata(&out_path).map(|m| m.len() / 1024).unwrap_or(0);
    println!(
        "Done in {:.1}s! Saved {} ({} KB, {} steps)",
        start_all.elapsed().as_secs_f32(),
        out_path.display(),
        kb,
        total_steps
    );
}
