use arena_core::{
    ACTION_DIM, ACTION_DT, ArenaSim, ArenaSnapshot, BuiltinRoster, MatchConfig, OBS_DIM,
    PolicyWeights, WinReason, scripted_brawler_action,
};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

pub const CRITIC_OBS_DIM: usize = OBS_DIM * 2;
pub const LOG_STD_MIN: f32 = -2.2;
pub const LOG_STD_MAX: f32 = -0.25;

#[derive(Debug, Clone)]
pub struct EpisodeStats {
    pub reward_sum: f32,
    pub damage_dealt: f32,
    pub parts_broken: u32,
    pub ko_win: bool,
    pub ringout: bool,
    pub won: bool,
    pub draw: bool,
    pub duration_secs: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpponentMode {
    MirrorSelfPlay,
    HistoricalPool(usize),
    ScriptedBrawler,
}

struct EnvWorker {
    sim: ArenaSim,
    obs: [[f32; OBS_DIM]; 2],
    rng: ChaCha8Rng,
    dedicated_mirror: bool,
    opp_mode: OpponentMode,
    ep_reward: [f32; 2],
    step_in_ep: u32,
}

pub struct RolloutBatch {
    pub obs: Vec<f32>,
    pub critic_obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub old_log_probs: Vec<f32>,
    pub rewards: Vec<f32>,
    pub dones: Vec<f32>,
    pub next_critic_obs: Vec<f32>,
    pub num_steps: usize,
    pub num_streams: usize,
    pub completed_episodes: Vec<EpisodeStats>,
    pub pool_outcomes: Vec<(usize, bool)>,
}

pub struct VecArenaEnv {
    roster: BuiltinRoster,
    workers: Vec<EnvWorker>,
    mirror_envs: usize,
    target_fighter: Option<String>,
    seed_counter: u64,
}

impl VecArenaEnv {
    pub fn new(num_envs: usize, seed: u64, target_fighter: Option<String>) -> Self {
        let roster = BuiltinRoster::load();
        let mirror_envs = if target_fighter.is_some() {
            (num_envs * 45) / 100
        } else {
            (num_envs * 60) / 100
        };
        let mut workers = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let dedicated_mirror = i < mirror_envs;
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(i as u64 * 7919 + 1));
            let (sim, opp_mode) = Self::make_sim(
                &roster,
                &mut rng,
                &target_fighter,
                dedicated_mirror,
                &[],
                1.0,
                i as u64 + 1,
            );
            let obs = sim.observations();
            workers.push(EnvWorker {
                sim,
                obs,
                rng,
                dedicated_mirror,
                opp_mode,
                ep_reward: [0.0, 0.0],
                step_in_ep: 0,
            });
        }
        Self {
            roster,
            workers,
            mirror_envs,
            target_fighter,
            seed_counter: num_envs as u64 + 10,
        }
    }

    pub fn num_envs(&self) -> usize {
        self.workers.len()
    }

    pub fn num_streams(&self) -> usize {
        self.workers.len() + self.mirror_envs
    }

    fn pick_pool_index(rng: &mut ChaCha8Rng, pool_weights: &[f32]) -> usize {
        let total: f32 = pool_weights.iter().sum();
        if total <= 1e-6 {
            return rng.random_range(0..pool_weights.len());
        }
        let mut r = rng.random::<f32>() * total;
        for (i, &w) in pool_weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        pool_weights.len() - 1
    }

    fn make_sim(
        roster: &BuiltinRoster,
        rng: &mut ChaCha8Rng,
        target_fighter: &Option<String>,
        dedicated_mirror: bool,
        pool_weights: &[f32],
        brawler_prob: f32,
        match_seed: u64,
    ) -> (ArenaSim, OpponentMode) {
        let n = roster.rigs.len();
        let id0 = match target_fighter {
            Some(fid) => fid.clone(),
            None => roster.rigs[rng.random_range(0..n)].id.clone(),
        };
        let id1 = roster.rigs[rng.random_range(0..n)].id.clone();

        let opp_mode = if dedicated_mirror {
            OpponentMode::MirrorSelfPlay
        } else if !pool_weights.is_empty() && rng.random::<f32>() >= brawler_prob {
            OpponentMode::HistoricalPool(Self::pick_pool_index(rng, pool_weights))
        } else {
            OpponentMode::ScriptedBrawler
        };

        let mut cfg = MatchConfig::new(id0.clone(), id1.clone(), match_seed);
        cfg.record_events = false;
        let sim = ArenaSim::new(cfg, [roster.by_id(&id0).clone(), roster.by_id(&id1).clone()]);
        (sim, opp_mode)
    }

    pub fn collect_rollout(
        &mut self,
        policy: &PolicyWeights,
        opponent_pool: &[PolicyWeights],
        pool_weights: &[f32],
        brawler_prob: f32,
        horizon: usize,
    ) -> RolloutBatch {
        let num_envs = self.workers.len();
        let num_streams = self.num_streams();
        let pool_len = opponent_pool.len();
        let roster = &self.roster;
        let target_fighter = &self.target_fighter;
        let base_seed = self.seed_counter;
        self.seed_counter = self
            .seed_counter
            .wrapping_add((num_envs * horizon) as u64 + 17);

        struct WorkerRollout {
            streams: usize,
            obs: Vec<f32>,
            critic_obs: Vec<f32>,
            act: Vec<f32>,
            logp: Vec<f32>,
            rew: Vec<f32>,
            done: Vec<f32>,
            next_critic_obs: Vec<f32>,
            episodes: Vec<EpisodeStats>,
            pool_outcomes: Vec<(usize, bool)>,
        }

        let per_env: Vec<WorkerRollout> = self
            .workers
            .par_iter_mut()
            .enumerate()
            .map(|(env_idx, w)| {
                let dual = w.dedicated_mirror;
                let s_cnt = if dual { 2 } else { 1 };
                let mut obs_buf = Vec::with_capacity(horizon * s_cnt * OBS_DIM);
                let mut c_obs_buf = Vec::with_capacity(horizon * s_cnt * CRITIC_OBS_DIM);
                let mut act_buf = Vec::with_capacity(horizon * s_cnt * ACTION_DIM);
                let mut logp_buf = Vec::with_capacity(horizon * s_cnt);
                let mut rew_buf = Vec::with_capacity(horizon * s_cnt);
                let mut done_buf = Vec::with_capacity(horizon * s_cnt);
                let mut episodes = Vec::new();
                let mut pool_outcomes = Vec::new();
                let mut local_reset_count = 0u64;

                for _ in 0..horizon {
                    let obs0 = w.obs[0];
                    let obs1 = w.obs[1];

                    let (raw0, env_act0, logp0) = sample_policy_action(policy, &obs0, &mut w.rng);
                    let (raw1_opt, env_act1, logp1) = match w.opp_mode {
                        OpponentMode::MirrorSelfPlay => {
                            let (r1, e1, lp1) = sample_policy_action(policy, &obs1, &mut w.rng);
                            (Some(r1), e1, lp1)
                        }
                        OpponentMode::HistoricalPool(idx) if idx < pool_len => {
                            let (_, e1, _) =
                                sample_policy_action(&opponent_pool[idx], &obs1, &mut w.rng);
                            (None, e1, 0.0)
                        }
                        _ => (
                            None,
                            scripted_brawler_action(&obs1, w.step_in_ep as f32 * ACTION_DT),
                            0.0,
                        ),
                    };

                    let out = w.sim.step([env_act0, env_act1]);
                    w.step_in_ep += 1;
                    w.ep_reward[0] += out.rewards[0];
                    w.ep_reward[1] += out.rewards[1];
                    let done_f = if out.done { 1.0 } else { 0.0 };

                    obs_buf.extend_from_slice(&obs0);
                    c_obs_buf.extend_from_slice(&obs0);
                    c_obs_buf.extend_from_slice(&obs1);
                    act_buf.extend_from_slice(&raw0);
                    logp_buf.push(logp0);
                    rew_buf.push(out.rewards[0]);
                    done_buf.push(done_f);

                    if dual {
                        let raw1 = raw1_opt.expect("mirror raw1");
                        obs_buf.extend_from_slice(&obs1);
                        c_obs_buf.extend_from_slice(&obs1);
                        c_obs_buf.extend_from_slice(&obs0);
                        act_buf.extend_from_slice(&raw1);
                        logp_buf.push(logp1);
                        rew_buf.push(out.rewards[1]);
                        done_buf.push(done_f);
                    }

                    if out.done {
                        if let Some(res) = &out.result {
                            let won = res.winner == Some(0);
                            let draw = res.winner.is_none();
                            let ko_match = res.winner.is_some()
                                && matches!(
                                    res.reason,
                                    WinReason::RingOut
                                        | WinReason::Destruction
                                        | WinReason::Immobilized
                                );
                            if let OpponentMode::HistoricalPool(idx) = w.opp_mode {
                                if idx < pool_len {
                                    pool_outcomes.push((idx, won));
                                }
                            }
                            episodes.push(EpisodeStats {
                                reward_sum: w.ep_reward[0],
                                damage_dealt: res.telemetry[0].damage_dealt,
                                parts_broken: res.telemetry[0].parts_broken_off_opponent,
                                ko_win: ko_match,
                                ringout: res.reason == WinReason::RingOut,
                                won,
                                draw,
                                duration_secs: res.duration_secs,
                            });
                        }
                        local_reset_count += 1;
                        let new_seed = base_seed
                            .wrapping_add((env_idx as u64) * 1009)
                            .wrapping_add(local_reset_count * 97);
                        let (new_sim, new_mode) = Self::make_sim(
                            roster,
                            &mut w.rng,
                            target_fighter,
                            w.dedicated_mirror,
                            pool_weights,
                            brawler_prob,
                            new_seed,
                        );
                        w.obs = new_sim.observations();
                        w.sim = new_sim;
                        w.opp_mode = new_mode;
                        w.ep_reward = [0.0, 0.0];
                        w.step_in_ep = 0;
                    } else {
                        w.obs = out.obs;
                    }
                }

                let mut next_critic_obs = Vec::with_capacity(s_cnt * CRITIC_OBS_DIM);
                next_critic_obs.extend_from_slice(&w.obs[0]);
                next_critic_obs.extend_from_slice(&w.obs[1]);
                if dual {
                    next_critic_obs.extend_from_slice(&w.obs[1]);
                    next_critic_obs.extend_from_slice(&w.obs[0]);
                }

                WorkerRollout {
                    streams: s_cnt,
                    obs: obs_buf,
                    critic_obs: c_obs_buf,
                    act: act_buf,
                    logp: logp_buf,
                    rew: rew_buf,
                    done: done_buf,
                    next_critic_obs,
                    episodes,
                    pool_outcomes,
                }
            })
            .collect();

        let total = horizon * num_streams;
        let mut obs = vec![0.0f32; total * OBS_DIM];
        let mut critic_obs = vec![0.0f32; total * CRITIC_OBS_DIM];
        let mut actions = vec![0.0f32; total * ACTION_DIM];
        let mut old_log_probs = vec![0.0f32; total];
        let mut rewards = vec![0.0f32; total];
        let mut dones = vec![0.0f32; total];
        let mut next_critic_obs = vec![0.0f32; num_streams * CRITIC_OBS_DIM];
        let mut completed_episodes = Vec::new();
        let mut pool_outcomes = Vec::new();

        let mut stream_cursor = 0usize;
        for wr in per_env {
            completed_episodes.extend(wr.episodes);
            pool_outcomes.extend(wr.pool_outcomes);
            let s_cnt = wr.streams;
            for local_s in 0..s_cnt {
                let s_idx = stream_cursor + local_s;
                next_critic_obs[s_idx * CRITIC_OBS_DIM..(s_idx + 1) * CRITIC_OBS_DIM]
                    .copy_from_slice(
                        &wr.next_critic_obs
                            [local_s * CRITIC_OBS_DIM..(local_s + 1) * CRITIC_OBS_DIM],
                    );
                for t in 0..horizon {
                    let src = t * s_cnt + local_s;
                    let dst = t * num_streams + s_idx;
                    obs[dst * OBS_DIM..(dst + 1) * OBS_DIM]
                        .copy_from_slice(&wr.obs[src * OBS_DIM..(src + 1) * OBS_DIM]);
                    critic_obs[dst * CRITIC_OBS_DIM..(dst + 1) * CRITIC_OBS_DIM].copy_from_slice(
                        &wr.critic_obs[src * CRITIC_OBS_DIM..(src + 1) * CRITIC_OBS_DIM],
                    );
                    actions[dst * ACTION_DIM..(dst + 1) * ACTION_DIM]
                        .copy_from_slice(&wr.act[src * ACTION_DIM..(src + 1) * ACTION_DIM]);
                    old_log_probs[dst] = wr.logp[src];
                    rewards[dst] = wr.rew[src];
                    dones[dst] = wr.done[src];
                }
            }
            stream_cursor += s_cnt;
        }

        RolloutBatch {
            obs,
            critic_obs,
            actions,
            old_log_probs,
            rewards,
            dones,
            next_critic_obs,
            num_steps: horizon,
            num_streams,
            completed_episodes,
            pool_outcomes,
        }
    }

    pub fn preview_snapshot(&mut self) -> ArenaSnapshot {
        self.workers[0].sim.snapshot()
    }
}

pub fn sample_policy_action(
    policy: &PolicyWeights,
    obs: &[f32; OBS_DIM],
    rng: &mut impl Rng,
) -> ([f32; ACTION_DIM], [f32; ACTION_DIM], f32) {
    let mean = policy.forward_mean(obs);
    let mut raw_act = [0.0f32; ACTION_DIM];
    let mut env_act = [0.0f32; ACTION_DIM];
    let mut log_prob = 0.0f32;
    let half_ln_2pi = 0.5 * (std::f32::consts::TAU).ln();

    for i in 0..ACTION_DIM {
        let log_std = policy.log_std[i].clamp(LOG_STD_MIN, LOG_STD_MAX);
        let std = log_std.exp();
        let u1: f32 = rng.random::<f32>().max(1e-6);
        let u2: f32 = rng.random::<f32>();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        let raw = mean[i] + z * std;
        raw_act[i] = raw;
        env_act[i] = raw.clamp(-1.0, 1.0);
        log_prob += -0.5 * z * z - log_std - half_ln_2pi;
    }

    (raw_act, env_act, log_prob)
}
