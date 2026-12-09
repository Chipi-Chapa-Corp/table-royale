use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use arena_core::{ArenaSnapshot, PolicyWeights};

use crate::ppo::{GpuPpoLearner, PpoHyperparams};
use crate::vec_env::VecArenaEnv;

#[derive(Debug, Clone)]
pub struct TrainingConfig {
    pub num_envs: usize,
    pub horizon: usize,
    pub seed: u64,
    pub target_fighter: Option<String>,
    pub hyperparams: PpoHyperparams,
    pub checkpoint_path: PathBuf,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            num_envs: 128,
            horizon: 128,
            seed: 2026,
            target_fighter: None,
            hyperparams: PpoHyperparams::default(),
            checkpoint_path: PathBuf::from("assets/policies/universal_champion.json"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct IterationMetrics {
    pub iteration: u64,
    pub total_steps: u64,
    pub steps_per_sec: f32,
    pub rollout_ms: f32,
    pub gpu_update_ms: f32,
    pub mean_reward: f32,
    pub mean_damage: f32,
    pub mean_parts_broken: f32,
    pub win_rate: f32,
    pub ko_rate: f32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub action_std: f32,
    pub pool_size: usize,
}

pub enum TrainerCommand {
    SetPaused(bool),
    UpdateHyperparams(PpoHyperparams),
    SaveCheckpoint(PathBuf),
    Stop,
}

pub struct TrainerSharedState {
    pub device_label: RwLock<String>,
    pub latest_policy: RwLock<PolicyWeights>,
    pub latest_preview: RwLock<Option<ArenaSnapshot>>,
    pub history: RwLock<Vec<IterationMetrics>>,
    pub paused: AtomicBool,
    pub running: AtomicBool,
    pub last_saved_msg: RwLock<Option<String>>,
}

pub struct TrainingSession {
    cmd_tx: Sender<TrainerCommand>,
    pub shared: Arc<TrainerSharedState>,
    handle: Option<JoinHandle<()>>,
}

impl TrainingSession {
    pub fn start(config: TrainingConfig) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let initial_policy = PolicyWeights::random_init(
            "init",
            config
                .target_fighter
                .as_deref()
                .unwrap_or("universal"),
            config.seed,
        );

        let shared = Arc::new(TrainerSharedState {
            device_label: RwLock::new("Initializing AMD RX 6800 XT (WGPU Vulkan)...".into()),
            latest_policy: RwLock::new(initial_policy),
            latest_preview: RwLock::new(None),
            history: RwLock::new(Vec::new()),
            paused: AtomicBool::new(false),
            running: AtomicBool::new(true),
            last_saved_msg: RwLock::new(None),
        });

        let shared_bg = Arc::clone(&shared);
        let handle = thread::spawn(move || run_training_loop(config, cmd_rx, shared_bg));

        Self {
            cmd_tx,
            shared,
            handle: Some(handle),
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Relaxed);
        let _ = self.cmd_tx.send(TrainerCommand::SetPaused(paused));
    }

    pub fn update_hyperparams(&self, hp: PpoHyperparams) {
        let _ = self.cmd_tx.send(TrainerCommand::UpdateHyperparams(hp));
    }

    pub fn save_checkpoint(&self, path: PathBuf) {
        let _ = self.cmd_tx.send(TrainerCommand::SaveCheckpoint(path));
    }

    pub fn stop(&mut self) {
        self.shared.running.store(false, Ordering::Relaxed);
        let _ = self.cmd_tx.send(TrainerCommand::Stop);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for TrainingSession {
    fn drop(&mut self) {
        self.stop();
    }
}

fn run_training_loop(
    config: TrainingConfig,
    cmd_rx: Receiver<TrainerCommand>,
    shared: Arc<TrainerSharedState>,
) {
    let mut learner = GpuPpoLearner::new(config.seed);
    *shared.device_label.write().unwrap() = learner.device_label.clone();

    let mut env = VecArenaEnv::new(config.num_envs, config.seed, config.target_fighter.clone());
    let mut hp = config.hyperparams.clone();
    let fighter_tag = config
        .target_fighter
        .clone()
        .unwrap_or_else(|| "universal".to_string());

    let mut opponent_pool: Vec<PolicyWeights> = Vec::new();
    let mut pool_stats: Vec<(f32, f32)> = Vec::new();
    let mut iteration = 0u64;
    let mut total_steps = 0u64;
    let mut paused = false;

    while shared.running.load(Ordering::Relaxed) {
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                TrainerCommand::SetPaused(p) => paused = p,
                TrainerCommand::UpdateHyperparams(new_hp) => hp = new_hp,
                TrainerCommand::SaveCheckpoint(path) => {
                    let pol = learner.export_policy("table_royale_ppo", &fighter_tag, total_steps);
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let msg = match std::fs::write(&path, pol.to_json_pretty()) {
                        Ok(_) => format!("Saved {} ({} steps)", path.display(), total_steps),
                        Err(e) => format!("Save failed: {e}"),
                    };
                    *shared.last_saved_msg.write().unwrap() = Some(msg);
                }
                TrainerCommand::Stop => {
                    shared.running.store(false, Ordering::Relaxed);
                    return;
                }
            }
        }

        if paused {
            thread::sleep(std::time::Duration::from_millis(40));
            continue;
        }

        let iter_start = Instant::now();
        let policy_snapshot = learner.export_policy("table_royale_ppo", &fighter_tag, total_steps);
        let pool_weights: Vec<f32> = pool_stats
            .iter()
            .map(|&(w, g)| {
                let wr = if g > 0.5 { w / g } else { 0.5 };
                let h = (1.0 - wr + 0.15).clamp(0.05, 1.15);
                h * h
            })
            .collect();
        let brawler_prob = (0.35 - 0.25 * (total_steps as f32 / 8_000_000.0).clamp(0.0, 1.0))
            .clamp(0.10, 0.35);

        let rollout_start = Instant::now();
        let batch = env.collect_rollout(
            &policy_snapshot,
            &opponent_pool,
            &pool_weights,
            brawler_prob,
            config.horizon,
        );
        let rollout_ms = rollout_start.elapsed().as_secs_f32() * 1000.0;

        for &(idx, won) in &batch.pool_outcomes {
            if let Some((w, g)) = pool_stats.get_mut(idx) {
                *w = *w * 0.96 + if won { 1.0 } else { 0.0 };
                *g = *g * 0.96 + 1.0;
            }
        }

        let update_start = Instant::now();
        let ppo_stats = learner.update(&batch, &hp);
        let gpu_update_ms = update_start.elapsed().as_secs_f32() * 1000.0;

        iteration += 1;
        let step_delta = (batch.num_steps * batch.num_streams) as u64;
        total_steps += step_delta;
        let iter_secs = iter_start.elapsed().as_secs_f32().max(1e-4);
        let sps = step_delta as f32 / iter_secs;

        let latest_pol = learner.export_policy("table_royale_ppo", &fighter_tag, total_steps);
        *shared.latest_policy.write().unwrap() = latest_pol.clone();
        *shared.latest_preview.write().unwrap() = Some(env.preview_snapshot());

        if iteration % 8 == 0 {
            opponent_pool.push(latest_pol);
            pool_stats.push((0.0, 0.0));
            if opponent_pool.len() > 16 {
                opponent_pool.remove(0);
                pool_stats.remove(0);
            }
        }

        let n_ep = batch.completed_episodes.len().max(1) as f32;
        let mean_reward = if batch.completed_episodes.is_empty() {
            batch.rewards.iter().sum::<f32>() / batch.num_streams as f32
        } else {
            batch.completed_episodes.iter().map(|e| e.reward_sum).sum::<f32>() / n_ep
        };
        let mean_damage =
            batch.completed_episodes.iter().map(|e| e.damage_dealt).sum::<f32>() / n_ep;
        let mean_parts_broken = batch
            .completed_episodes
            .iter()
            .map(|e| e.parts_broken as f32)
            .sum::<f32>()
            / n_ep;
        let win_rate = batch
            .completed_episodes
            .iter()
            .filter(|e| e.won)
            .count() as f32
            / n_ep;
        let ko_rate = batch
            .completed_episodes
            .iter()
            .filter(|e| e.ko_win)
            .count() as f32
            / n_ep;

        let metrics = IterationMetrics {
            iteration,
            total_steps,
            steps_per_sec: sps,
            rollout_ms,
            gpu_update_ms,
            mean_reward,
            mean_damage,
            mean_parts_broken,
            win_rate,
            ko_rate,
            policy_loss: ppo_stats.policy_loss,
            value_loss: ppo_stats.value_loss,
            entropy: ppo_stats.entropy,
            action_std: ppo_stats.mean_std,
            pool_size: opponent_pool.len(),
        };

        let mut hist = shared.history.write().unwrap();
        hist.push(metrics);
        if hist.len() > 600 {
            hist.remove(0);
        }
    }
}
