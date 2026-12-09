use std::path::PathBuf;
use std::time::Instant;

use arena_core::{
    ACTION_DIM, ACTION_DT, ArenaSim, BuiltinRoster, DNA_BUDGET, DNA_DIM, HIDDEN_DIM, MatchConfig,
    OBS_DIM, PolicyWeights, WinReason, scripted_brawler_action,
};
use burn::backend::wgpu::{WgpuBackend, WgpuDevice};
use burn::backend::{Device as BackendDevice, DeviceId};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::activation::{relu, tanh};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const CRITIC_OBS_DIM: usize = (OBS_DIM + DNA_DIM) * 2 + BEH_DIM;
const CRITIC_HIDDEN_DIM: usize = 256;
const MECH_DIM: usize = DNA_DIM;
const BEH_DIM: usize = MECH_DIM;
const FILM_SCALE: f32 = 1.15;
const LOG_STD_MIN: f32 = -2.2;
const LOG_STD_MAX: f32 = -0.25;
const AXIS_NAMES: [&str; DNA_DIM] = ["FrontLegs", "RearLegs", "Hinges", "Spin", "Drive", "Air"];

#[derive(Module, Debug)]
struct DnaTrunk {
    actor_fc1: Linear,
    actor_fc2: Linear,
    actor_out: Linear,
    log_std: Param<Tensor<1>>,
}

#[derive(Module, Debug)]
struct DnaFilm {
    film1: Linear,
    film2: Linear,
}

#[derive(Module, Debug)]
struct DnaCritic {
    critic_fc1: Linear,
    critic_fc2: Linear,
    critic_out: Linear,
}

fn load_linear_from_row_major(
    w_row_major: &[f32],
    b_vec: &[f32],
    in_dim: usize,
    out_dim: usize,
    device: &Device,
) -> Linear {
    assert_eq!(w_row_major.len(), out_dim * in_dim);
    assert_eq!(b_vec.len(), out_dim);
    let mut col_major = vec![0.0f32; in_dim * out_dim];
    for o in 0..out_dim {
        for i in 0..in_dim {
            col_major[i * out_dim + o] = w_row_major[o * in_dim + i];
        }
    }
    let mut lin = LinearConfig::new(in_dim, out_dim).init(device);
    lin.weight = Param::from_tensor(
        Tensor::<1>::from_floats(col_major.as_slice(), device).reshape([in_dim, out_dim]),
    );
    lin.bias = Some(Param::from_tensor(
        Tensor::<1>::from_floats(b_vec, device),
    ));
    lin
}

impl DnaTrunk {
    fn new(device: &Device, init_trunk: Option<&PolicyWeights>) -> Self {
        let (actor_fc1, actor_fc2, actor_out) = if let Some(p) = init_trunk {
            (
                load_linear_from_row_major(&p.w1, &p.b1, OBS_DIM, HIDDEN_DIM, device),
                load_linear_from_row_major(&p.w2, &p.b2, HIDDEN_DIM, HIDDEN_DIM, device),
                load_linear_from_row_major(&p.w_out, &p.b_out, HIDDEN_DIM, ACTION_DIM, device),
            )
        } else {
            (
                LinearConfig::new(OBS_DIM, HIDDEN_DIM).init(device),
                LinearConfig::new(HIDDEN_DIM, HIDDEN_DIM).init(device),
                LinearConfig::new(HIDDEN_DIM, ACTION_DIM)
                    .with_initializer(Initializer::Uniform {
                        min: -0.02,
                        max: 0.02,
                    })
                    .init(device),
            )
        };
        Self {
            actor_fc1,
            actor_fc2,
            actor_out,
            log_std: Param::from_tensor(Tensor::<1>::full([ACTION_DIM], -0.55, device)),
        }
    }

    fn forward_with_film(&self, film: &DnaFilm, obs: Tensor<2>, dna: Tensor<2>) -> Tensor<2> {
        let batch = obs.dims()[0];
        let f1 = tanh(film.film1.forward(dna.clone())) * FILM_SCALE;
        let g1 = f1.clone().slice([0..batch, 0..HIDDEN_DIM]);
        let bf1 = f1.slice([0..batch, HIDDEN_DIM..(HIDDEN_DIM * 2)]);
        let pre1 = self.actor_fc1.forward(obs);
        let h1 = tanh(pre1 * (g1 + 1.0) + bf1);

        let f2 = tanh(film.film2.forward(dna)) * FILM_SCALE;
        let g2 = f2.clone().slice([0..batch, 0..HIDDEN_DIM]);
        let bf2 = f2.slice([0..batch, HIDDEN_DIM..(HIDDEN_DIM * 2)]);
        let pre2 = self.actor_fc2.forward(h1);
        let h2 = tanh(pre2 * (g2 + 1.0) + bf2);

        tanh(self.actor_out.forward(h2))
    }

    fn log_std_clamped(&self) -> Tensor<1> {
        self.log_std.val().clamp(LOG_STD_MIN, LOG_STD_MAX)
    }
}

impl DnaFilm {
    fn new(device: &Device) -> Self {
        let film1 = LinearConfig::new(DNA_DIM, HIDDEN_DIM * 2)
            .with_initializer(Initializer::Uniform {
                min: -0.18,
                max: 0.18,
            })
            .init(device);
        let film2 = LinearConfig::new(DNA_DIM, HIDDEN_DIM * 2)
            .with_initializer(Initializer::Uniform {
                min: -0.18,
                max: 0.18,
            })
            .init(device);
        Self { film1, film2 }
    }
}

impl DnaCritic {
    fn new(device: &Device) -> Self {
        Self {
            critic_fc1: LinearConfig::new(CRITIC_OBS_DIM, CRITIC_HIDDEN_DIM).init(device),
            critic_fc2: LinearConfig::new(CRITIC_HIDDEN_DIM, HIDDEN_DIM).init(device),
            critic_out: LinearConfig::new(HIDDEN_DIM, 1).init(device),
        }
    }

    fn forward_critic(&self, critic_obs: Tensor<2>) -> Tensor<1> {
        let h1 = tanh(self.critic_fc1.forward(critic_obs));
        let h2 = tanh(self.critic_fc2.forward(h1));
        self.critic_out.forward(h2).squeeze_dim(1)
    }
}

struct MechanicBasis {
    mean: Vec<[f32; MECH_DIM]>,
    inv_std: Vec<[f32; MECH_DIM]>,
}

impl MechanicBasis {
    fn calibrate(fighters: &[String], base_policy: Option<&PolicyWeights>) -> Self {
        let roster = BuiltinRoster::load();
        let nf = fighters.len();
        let samples_per_fighter: Vec<Vec<[f32; MECH_DIM]>> = (0..nf)
            .into_par_iter()
            .map(|f_idx| {
                let mut local = Vec::with_capacity(6000);
                for ep in 0..36u64 {
                    let mut rng = ChaCha8Rng::seed_from_u64(900_001 + (f_idx as u64) * 10_007 + ep * 131);
                    let f0 = &fighters[f_idx];
                    let f1 = &fighters[(f_idx + 1 + (ep as usize % nf.max(1))) % nf];
                    let mut cfg = MatchConfig::new(f0.clone(), f1.clone(), 80_000 + ep * 17 + f_idx as u64);
                    cfg.record_events = false;
                    let mut sim = ArenaSim::new(cfg, [roster.by_id(f0).clone(), roster.by_id(f1).clone()]);
                    let mut obs = sim.observations();
                    let mut prev_a0 = [0.0f32; ACTION_DIM];
                    let mut ema = extract_mechanics(&obs[0], &obs[0], &prev_a0, &prev_a0);
                    for step in 0..220 {
                        let act_for = |o: &[f32; OBS_DIM], r: &mut ChaCha8Rng| -> [f32; ACTION_DIM] {
                            if let Some(p) = base_policy {
                                let m = p.forward_mean(o);
                                let mut a = [0.0f32; ACTION_DIM];
                                for k in 0..ACTION_DIM {
                                    a[k] = (m[k] + (r.random::<f32>() * 2.0 - 1.0) * 0.65).clamp(-1.0, 1.0);
                                }
                                a
                            } else {
                                let mut a = [0.0f32; ACTION_DIM];
                                for v in &mut a {
                                    *v = r.random::<f32>() * 2.0 - 1.0;
                                }
                                a
                            }
                        };
                        let a0 = act_for(&obs[0], &mut rng);
                        let a1 = act_for(&obs[1], &mut rng);
                        let out = sim.step([a0, a1]);
                        let m0 = extract_mechanics(&obs[0], &out.obs[0], &a0, &prev_a0);
                        prev_a0 = a0;
                        for j in 0..MECH_DIM {
                            ema[j] = ema[j] * 0.75 + m0[j] * 0.25;
                        }
                        if step >= 10 {
                            local.push(ema);
                        }
                        obs = out.obs;
                        if out.done {
                            break;
                        }
                    }
                }
                local
            })
            .collect();

        let mut mean = vec![[0.0f32; MECH_DIM]; nf];
        let mut inv_std = vec![[1.0f32; MECH_DIM]; nf];

        println!("Calibrated 6 per-fighter body-mechanic axes:");
        for (fi, samples) in samples_per_fighter.iter().enumerate() {
            let n = samples.len().max(1) as f64;
            let mut m = [0.0f64; MECH_DIM];
            for s in samples {
                for j in 0..MECH_DIM {
                    m[j] += s[j] as f64;
                }
            }
            for j in 0..MECH_DIM {
                m[j] /= n;
            }
            let mut v = [0.0f64; MECH_DIM];
            for s in samples {
                for j in 0..MECH_DIM {
                    let d = s[j] as f64 - m[j];
                    v[j] += d * d;
                }
            }
            for j in 0..MECH_DIM {
                mean[fi][j] = m[j] as f32;
                let std = (v[j] / n).sqrt().max(0.025);
                inv_std[fi][j] = (1.0 / std) as f32;
            }
            println!(
                "  {:15} | mean=[{:.2},{:.2},{:.2},{:.2},{:+.2},{:.2}] std=[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]",
                fighters[fi],
                mean[fi][0], mean[fi][1], mean[fi][2], mean[fi][3], mean[fi][4], mean[fi][5],
                1.0 / inv_std[fi][0], 1.0 / inv_std[fi][1], 1.0 / inv_std[fi][2],
                1.0 / inv_std[fi][3], 1.0 / inv_std[fi][4], 1.0 / inv_std[fi][5],
            );
        }

        Self { mean, inv_std }
    }

    fn normalize(&self, fighter_idx: usize, ema: &[f32]) -> [f32; DNA_DIM] {
        let m = &self.mean[fighter_idx];
        let is = &self.inv_std[fighter_idx];
        let mut u = [0.0f32; DNA_DIM];
        for k in 0..DNA_DIM {
            u[k] = ((ema[k] - m[k]) * is[k]).clamp(-2.8, 2.8);
        }
        u
    }
}

fn extract_linear_row_major(w: &Tensor<2>, in_dim: usize, out_dim: usize) -> Vec<f32> {
    assert_eq!(w.dims(), [in_dim, out_dim]);
    let data = w.clone().into_data().try_to_vec::<f32>().expect("weight f32");
    let mut out = vec![0.0f32; out_dim * in_dim];
    for i in 0..in_dim {
        for o in 0..out_dim {
            out[o * in_dim + i] = data[i * out_dim + o];
        }
    }
    out
}

fn extract_bias(opt: &Option<Param<Tensor<1>>>, len: usize) -> Vec<f32> {
    opt.as_ref()
        .map(|b| b.val().into_data().try_to_vec::<f32>().expect("bias f32"))
        .unwrap_or_else(|| vec![0.0; len])
}

fn extract_mechanics(
    prev_obs: &[f32; OBS_DIM],
    out_obs: &[f32; OBS_DIM],
    act: &[f32; ACTION_DIM],
    prev_act: &[f32; ACTION_DIM],
) -> [f32; MECH_DIM] {
    let g0 = prev_obs[40];
    let g1 = prev_obs[41];
    let g2 = prev_obs[42];
    let g3 = prev_obs[43];
    let ng0 = out_obs[40];
    let ng1 = out_obs[41];
    let ng2 = out_obs[42];
    let ng3 = out_obs[43];

    let front_ground = 0.5 * (ng0 + ng1);
    let rear_ground = 0.5 * (ng2 + ng3);
    let grounded = 0.5 * (front_ground + rear_ground);
    let upright = ((out_obs[2] - 0.60) * 2.5).clamp(0.0, 1.0);

    let front_legs = 0.5 * (act[6].max(0.0) * g0 + act[7].max(0.0) * g1)
        + 0.35 * upright * (1.0 - front_ground) * rear_ground;
    let rear_legs = 0.5 * (act[8].max(0.0) * g2 + act[9].max(0.0) * g3)
        + 0.35 * upright * (1.0 - rear_ground) * front_ground;

    let mut hinge_sum = 0.0f32;
    let mut motor_cnt = 0.0f32;
    for m in 0..4 {
        if out_obs[28 + m * 3 + 2] > 0.5 {
            let delta = (act[m] - prev_act[m]).abs();
            let mag = act[m].abs();
            let speed = out_obs[28 + m * 3 + 1].min(2.0);
            hinge_sum += 0.45 * delta + 0.40 * mag + 0.15 * speed;
            motor_cnt += 1.0;
        }
    }
    let hinges = if motor_cnt > 0.5 {
        hinge_sum / motor_cnt
    } else {
        let side_diff = 0.5 * ((act[6] - act[7]).abs() + (act[8] - act[9]).abs());
        let roll_rate = 0.5 * (out_obs[7].abs() + out_obs[9].abs());
        0.55 * side_diff + 0.45 * upright * roll_rate
    };

    let spin = upright * (0.50 * out_obs[8].abs() + 0.50 * act[5].abs());
    let drive = out_obs[6];
    let all_legs_jump = 0.25
        * (act[6].max(0.0) * g0
            + act[7].max(0.0) * g1
            + act[8].max(0.0) * g2
            + act[9].max(0.0) * g3);
    let upright_air = upright * (0.50 * (1.0 - grounded) + 0.50 * out_obs[5].abs());
    let air = 0.60 * all_legs_jump + 0.40 * upright_air;

    [front_legs, rear_legs, hinges, spin, drive, air]
}

fn clamp_l1_budget(mut z: [f32; DNA_DIM]) -> [f32; DNA_DIM] {
    let mut l1 = 0.0f32;
    for v in &mut z {
        *v = v.clamp(-1.0, 1.0);
        l1 += v.abs();
    }
    if l1 > DNA_BUDGET {
        let scale = DNA_BUDGET / l1;
        for v in &mut z {
            *v *= scale;
        }
    }
    z
}

fn sample_dna(rng: &mut ChaCha8Rng) -> [f32; DNA_DIM] {
    let mut z = [0.0f32; DNA_DIM];
    let mode = rng.random::<f32>();
    if mode < 0.40 {
        let k = rng.random_range(0..DNA_DIM);
        z[k] = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
    } else if mode < 0.78 {
        let count = if rng.random_bool(0.55) { 2 } else { 3 };
        let mut idxs: [usize; DNA_DIM] = [0, 1, 2, 3, 4, 5];
        idxs.shuffle(rng);
        let mut rem = DNA_BUDGET;
        for &k in idxs.iter().take(count) {
            if rem <= 0.05 {
                break;
            }
            let mag = (0.4 + 0.6 * rng.random::<f32>()).min(rem).min(1.0);
            z[k] = if rng.random_bool(0.5) { mag } else { -mag };
            rem -= mag;
        }
    } else if mode < 0.92 {
        for v in &mut z {
            *v = rng.random::<f32>() * 2.0 - 1.0;
        }
        z = clamp_l1_budget(z);
    }
    z
}

fn sample_dna_action(
    policy: &PolicyWeights,
    obs: &[f32; OBS_DIM],
    dna: &[f32; DNA_DIM],
    rng: &mut ChaCha8Rng,
) -> ([f32; ACTION_DIM], [f32; ACTION_DIM], f32) {
    let mean = policy.forward_mean_dna(obs, dna);
    let mut raw = [0.0f32; ACTION_DIM];
    let mut env_act = [0.0f32; ACTION_DIM];
    let mut log_prob = 0.0f32;
    let half_ln_2pi = 0.5 * std::f32::consts::TAU.ln();

    for i in 0..ACTION_DIM {
        let log_std = policy.log_std[i].clamp(LOG_STD_MIN, LOG_STD_MAX);
        let std = log_std.exp();
        let u1 = rng.random::<f32>().max(1e-7);
        let u2 = rng.random::<f32>();
        let eps = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        let a = mean[i] + std * eps;
        raw[i] = a;
        env_act[i] = a.clamp(-1.0, 1.0);
        let z = (a - mean[i]) / std;
        log_prob += -0.5 * z * z - log_std - half_ln_2pi;
    }
    (raw, env_act, log_prob)
}

#[derive(Clone, Copy)]
enum OppMode {
    Mirror,
    Pool(usize),
    Brawler,
}

struct DnaWorker {
    sim: ArenaSim,
    fighter_idx: [usize; 2],
    obs: [[f32; OBS_DIM]; 2],
    prev_act: [[f32; ACTION_DIM]; 2],
    dna: [[f32; DNA_DIM]; 2],
    beh_ema: [[f32; MECH_DIM]; 2],
    rng: ChaCha8Rng,
    dual: bool,
    opp_mode: OppMode,
    ep_reward: [f32; 2],
    step_in_ep: u32,
}

struct EpSummary {
    reward_sum: f32,
    damage: f32,
    parts_broken: u32,
    ko_win: bool,
    ringout: bool,
    won: bool,
    draw: bool,
}

struct DnaRolloutBatch {
    obs: Vec<f32>,
    dna: Vec<f32>,
    beh: Vec<f32>,
    fighter_idx: Vec<usize>,
    critic_obs: Vec<f32>,
    actions: Vec<f32>,
    old_log_probs: Vec<f32>,
    rewards: Vec<f32>,
    dones: Vec<f32>,
    next_critic_obs: Vec<f32>,
    num_steps: usize,
    num_streams: usize,
    episodes: Vec<EpSummary>,
    pool_outcomes: Vec<(usize, bool)>,
}

struct DnaVecEnv {
    roster: BuiltinRoster,
    allowed_ids: Vec<String>,
    workers: Vec<DnaWorker>,
    mirror_envs: usize,
    seed_counter: u64,
}

impl DnaVecEnv {
    fn new(num_envs: usize, seed: u64, allowed_ids: Vec<String>) -> Self {
        let roster = BuiltinRoster::load();
        for fid in &allowed_ids {
            let _ = roster.by_id(fid);
        }
        let mirror_envs = (num_envs * 60) / 100;
        let mut workers = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let dual = i < mirror_envs;
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(i as u64 * 7919 + 3));
            let (sim, fighter_idx, opp_mode) =
                Self::make_sim(&roster, &allowed_ids, &mut rng, dual, &[], 1.0, i as u64 + 1);
            let obs = sim.observations();
            let dna = [sample_dna(&mut rng), sample_dna(&mut rng)];
            let zero_a = [0.0f32; ACTION_DIM];
            let beh_ema = [
                extract_mechanics(&obs[0], &obs[0], &zero_a, &zero_a),
                extract_mechanics(&obs[1], &obs[1], &zero_a, &zero_a),
            ];
            workers.push(DnaWorker {
                sim,
                fighter_idx,
                obs,
                prev_act: [zero_a, zero_a],
                dna,
                beh_ema,
                rng,
                dual,
                opp_mode,
                ep_reward: [0.0, 0.0],
                step_in_ep: 0,
            });
        }
        Self {
            roster,
            allowed_ids,
            workers,
            mirror_envs,
            seed_counter: num_envs as u64 + 17,
        }
    }

    fn num_streams(&self) -> usize {
        self.workers.len() + self.mirror_envs
    }

    fn pick_pool_idx(rng: &mut ChaCha8Rng, weights: &[f32]) -> usize {
        let total: f32 = weights.iter().sum();
        if total <= 1e-6 {
            return rng.random_range(0..weights.len());
        }
        let mut r = rng.random::<f32>() * total;
        for (i, &w) in weights.iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    fn make_sim(
        roster: &BuiltinRoster,
        allowed_ids: &[String],
        rng: &mut ChaCha8Rng,
        dual: bool,
        pool_weights: &[f32],
        brawler_prob: f32,
        match_seed: u64,
    ) -> (ArenaSim, [usize; 2], OppMode) {
        let n = allowed_ids.len();
        let fi0 = rng.random_range(0..n);
        let fi1 = rng.random_range(0..n);
        let id0 = allowed_ids[fi0].clone();
        let id1 = allowed_ids[fi1].clone();
        let opp_mode = if dual {
            OppMode::Mirror
        } else if !pool_weights.is_empty() && rng.random::<f32>() >= brawler_prob {
            OppMode::Pool(Self::pick_pool_idx(rng, pool_weights))
        } else {
            OppMode::Brawler
        };
        let mut cfg = MatchConfig::new(id0.clone(), id1.clone(), match_seed);
        cfg.record_events = false;
        let sim = ArenaSim::new(cfg, [roster.by_id(&id0).clone(), roster.by_id(&id1).clone()]);
        (sim, [fi0, fi1], opp_mode)
    }

    fn collect(
        &mut self,
        policy: &PolicyWeights,
        pool: &[PolicyWeights],
        pool_weights: &[f32],
        brawler_prob: f32,
        horizon: usize,
    ) -> DnaRolloutBatch {
        let num_streams = self.num_streams();
        let pool_len = pool.len();
        let roster = &self.roster;
        let allowed_ids = &self.allowed_ids;
        let base_seed = self.seed_counter;
        self.seed_counter = self.seed_counter.wrapping_add((self.workers.len() * horizon) as u64 + 29);

        struct LocalOut {
            streams: usize,
            obs: Vec<f32>,
            dna: Vec<f32>,
            beh: Vec<f32>,
            f_idx: Vec<usize>,
            c_obs: Vec<f32>,
            act: Vec<f32>,
            logp: Vec<f32>,
            rew: Vec<f32>,
            done: Vec<f32>,
            next_c_obs: Vec<f32>,
            episodes: Vec<EpSummary>,
            pool_outcomes: Vec<(usize, bool)>,
        }

        let per_env: Vec<LocalOut> = self
            .workers
            .par_iter_mut()
            .enumerate()
            .map(|(env_idx, w)| {
                let s_cnt = if w.dual { 2 } else { 1 };
                let mut obs_buf = Vec::with_capacity(horizon * s_cnt * OBS_DIM);
                let mut dna_buf = Vec::with_capacity(horizon * s_cnt * DNA_DIM);
                let mut beh_buf = Vec::with_capacity(horizon * s_cnt * BEH_DIM);
                let mut f_idx_buf = Vec::with_capacity(horizon * s_cnt);
                let mut c_obs_buf = Vec::with_capacity(horizon * s_cnt * CRITIC_OBS_DIM);
                let mut act_buf = Vec::with_capacity(horizon * s_cnt * ACTION_DIM);
                let mut logp_buf = Vec::with_capacity(horizon * s_cnt);
                let mut rew_buf = Vec::with_capacity(horizon * s_cnt);
                let mut done_buf = Vec::with_capacity(horizon * s_cnt);
                let mut episodes = Vec::new();
                let mut pool_outcomes = Vec::new();
                let mut resets = 0u64;

                for _ in 0..horizon {
                    let obs0 = w.obs[0];
                    let obs1 = w.obs[1];
                    let dna0 = w.dna[0];
                    let dna1 = w.dna[1];

                    let (raw0, env_act0, logp0) = sample_dna_action(policy, &obs0, &dna0, &mut w.rng);
                    let (raw1_opt, env_act1, logp1) = match w.opp_mode {
                        OppMode::Mirror => {
                            let (r1, e1, lp1) = sample_dna_action(policy, &obs1, &dna1, &mut w.rng);
                            (Some(r1), e1, lp1)
                        }
                        OppMode::Pool(idx) if idx < pool_len => {
                            let (_, e1, _) = sample_dna_action(&pool[idx], &obs1, &dna1, &mut w.rng);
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

                    let prev_ema0 = w.beh_ema[0];
                    let prev_ema1 = w.beh_ema[1];
                    let m0 = extract_mechanics(&obs0, &out.obs[0], &env_act0, &w.prev_act[0]);
                    w.prev_act[0] = env_act0;
                    for j in 0..MECH_DIM {
                        w.beh_ema[0][j] = w.beh_ema[0][j] * 0.75 + m0[j] * 0.25;
                    }
                    obs_buf.extend_from_slice(&obs0);
                    dna_buf.extend_from_slice(&dna0);
                    beh_buf.extend_from_slice(&w.beh_ema[0]);
                    f_idx_buf.push(w.fighter_idx[0]);
                    c_obs_buf.extend_from_slice(&obs0);
                    c_obs_buf.extend_from_slice(&dna0);
                    c_obs_buf.extend_from_slice(&obs1);
                    c_obs_buf.extend_from_slice(&dna1);
                    c_obs_buf.extend_from_slice(&prev_ema0);
                    act_buf.extend_from_slice(&raw0);
                    logp_buf.push(logp0);
                    rew_buf.push(out.rewards[0]);
                    done_buf.push(done_f);

                    if w.dual {
                        let raw1 = raw1_opt.expect("mirror raw1");
                        let m1 = extract_mechanics(&obs1, &out.obs[1], &env_act1, &w.prev_act[1]);
                        w.prev_act[1] = env_act1;
                        for j in 0..MECH_DIM {
                            w.beh_ema[1][j] = w.beh_ema[1][j] * 0.75 + m1[j] * 0.25;
                        }
                        obs_buf.extend_from_slice(&obs1);
                        dna_buf.extend_from_slice(&dna1);
                        beh_buf.extend_from_slice(&w.beh_ema[1]);
                        f_idx_buf.push(w.fighter_idx[1]);
                        c_obs_buf.extend_from_slice(&obs1);
                        c_obs_buf.extend_from_slice(&dna1);
                        c_obs_buf.extend_from_slice(&obs0);
                        c_obs_buf.extend_from_slice(&dna0);
                        c_obs_buf.extend_from_slice(&prev_ema1);
                        act_buf.extend_from_slice(&raw1);
                        logp_buf.push(logp1);
                        rew_buf.push(out.rewards[1]);
                        done_buf.push(done_f);
                    }

                    if out.done {
                        if let Some(res) = out.result {
                            if let OppMode::Pool(pidx) = w.opp_mode {
                                pool_outcomes.push((pidx, res.winner == Some(0)));
                            }
                            let record = |slot: usize| EpSummary {
                                reward_sum: w.ep_reward[slot],
                                damage: res.telemetry[slot].damage_dealt,
                                parts_broken: res.telemetry[slot].parts_broken_off_opponent,
                                ko_win: res.winner == Some(slot)
                                    && matches!(res.reason, WinReason::Destruction | WinReason::RingOut),
                                ringout: res.winner == Some(slot) && res.reason == WinReason::RingOut,
                                won: res.winner == Some(slot),
                                draw: res.winner.is_none(),
                            };
                            episodes.push(record(0));
                            if w.dual {
                                episodes.push(record(1));
                            }
                        }
                        resets += 1;
                        let next_seed = base_seed
                            .wrapping_add(env_idx as u64 * 100_003)
                            .wrapping_add(resets * 997);
                        let (sim, fighter_idx, opp_mode) = Self::make_sim(
                            roster,
                            allowed_ids,
                            &mut w.rng,
                            w.dual,
                            pool_weights,
                            brawler_prob,
                            next_seed,
                        );
                        w.sim = sim;
                        w.fighter_idx = fighter_idx;
                        w.obs = w.sim.observations();
                        w.dna = [sample_dna(&mut w.rng), sample_dna(&mut w.rng)];
                        let zero_a = [0.0f32; ACTION_DIM];
                        w.prev_act = [zero_a, zero_a];
                        w.beh_ema = [
                            extract_mechanics(&w.obs[0], &w.obs[0], &zero_a, &zero_a),
                            extract_mechanics(&w.obs[1], &w.obs[1], &zero_a, &zero_a),
                        ];
                        w.opp_mode = opp_mode;
                        w.ep_reward = [0.0, 0.0];
                        w.step_in_ep = 0;
                    } else {
                        w.obs = out.obs;
                    }
                }

                let mut next_c_obs = Vec::with_capacity(s_cnt * CRITIC_OBS_DIM);
                next_c_obs.extend_from_slice(&w.obs[0]);
                next_c_obs.extend_from_slice(&w.dna[0]);
                next_c_obs.extend_from_slice(&w.obs[1]);
                next_c_obs.extend_from_slice(&w.dna[1]);
                next_c_obs.extend_from_slice(&w.beh_ema[0]);
                if w.dual {
                    next_c_obs.extend_from_slice(&w.obs[1]);
                    next_c_obs.extend_from_slice(&w.dna[1]);
                    next_c_obs.extend_from_slice(&w.obs[0]);
                    next_c_obs.extend_from_slice(&w.dna[0]);
                    next_c_obs.extend_from_slice(&w.beh_ema[1]);
                }

                LocalOut {
                    streams: s_cnt,
                    obs: obs_buf,
                    dna: dna_buf,
                    beh: beh_buf,
                    f_idx: f_idx_buf,
                    c_obs: c_obs_buf,
                    act: act_buf,
                    logp: logp_buf,
                    rew: rew_buf,
                    done: done_buf,
                    next_c_obs,
                    episodes,
                    pool_outcomes,
                }
            })
            .collect();

        let total = horizon * num_streams;
        let mut obs = vec![0.0f32; total * OBS_DIM];
        let mut dna = vec![0.0f32; total * DNA_DIM];
        let mut beh = vec![0.0f32; total * BEH_DIM];
        let mut fighter_idx = vec![0usize; total];
        let mut critic_obs = vec![0.0f32; total * CRITIC_OBS_DIM];
        let mut actions = vec![0.0f32; total * ACTION_DIM];
        let mut old_log_probs = vec![0.0f32; total];
        let mut rewards = vec![0.0f32; total];
        let mut dones = vec![0.0f32; total];
        let mut next_critic_obs = Vec::with_capacity(num_streams * CRITIC_OBS_DIM);
        let mut episodes = Vec::new();
        let mut pool_outcomes = Vec::new();

        let mut stream_offset = 0usize;
        for local in per_env {
            let sc = local.streams;
            for t in 0..horizon {
                for s in 0..sc {
                    let src = t * sc + s;
                    let dst = t * num_streams + stream_offset + s;
                    obs[dst * OBS_DIM..(dst + 1) * OBS_DIM]
                        .copy_from_slice(&local.obs[src * OBS_DIM..(src + 1) * OBS_DIM]);
                    dna[dst * DNA_DIM..(dst + 1) * DNA_DIM]
                        .copy_from_slice(&local.dna[src * DNA_DIM..(src + 1) * DNA_DIM]);
                    beh[dst * BEH_DIM..(dst + 1) * BEH_DIM]
                        .copy_from_slice(&local.beh[src * BEH_DIM..(src + 1) * BEH_DIM]);
                    fighter_idx[dst] = local.f_idx[src];
                    critic_obs[dst * CRITIC_OBS_DIM..(dst + 1) * CRITIC_OBS_DIM]
                        .copy_from_slice(&local.c_obs[src * CRITIC_OBS_DIM..(src + 1) * CRITIC_OBS_DIM]);
                    actions[dst * ACTION_DIM..(dst + 1) * ACTION_DIM]
                        .copy_from_slice(&local.act[src * ACTION_DIM..(src + 1) * ACTION_DIM]);
                    old_log_probs[dst] = local.logp[src];
                    rewards[dst] = local.rew[src];
                    dones[dst] = local.done[src];
                }
            }
            next_critic_obs.extend_from_slice(&local.next_c_obs);
            episodes.extend(local.episodes);
            pool_outcomes.extend(local.pool_outcomes);
            stream_offset += sc;
        }

        DnaRolloutBatch {
            obs,
            dna,
            beh,
            fighter_idx,
            critic_obs,
            actions,
            old_log_probs,
            rewards,
            dones,
            next_critic_obs,
            num_steps: horizon,
            num_streams,
            episodes,
            pool_outcomes,
        }
    }
}

struct UpdateMetrics {
    mean_std: f32,
    mean_corr: f32,
    gene_corr: [f32; DNA_DIM],
}

struct GpuDnaLearner {
    infer_device: Device,
    train_device: Device,
    trunk: DnaTrunk,
    film: DnaFilm,
    critic: DnaCritic,
    trunk_optim: ModuleOptimizer,
    film_optim: ModuleOptimizer,
    critic_optim: ModuleOptimizer,
    ema_gene_corr: [f32; DNA_DIM],
    rng: ChaCha8Rng,
}

impl GpuDnaLearner {
    fn new(seed: u64, init_trunk: Option<&PolicyWeights>) -> Self {
        let wgpu_dev = WgpuDevice::from_id(DeviceId::new(0, 0)).on(WgpuBackend::Vulkan);
        let infer_device: Device = wgpu_dev.into();
        let train_device = Device::autodiff(infer_device.clone());
        let trunk = DnaTrunk::new(&train_device, init_trunk);
        let film = DnaFilm::new(&train_device);
        let critic = DnaCritic::new(&train_device);
        let trunk_optim = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
            .init();
        let film_optim = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();
        let critic_optim = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(1.0)))
            .init();
        Self {
            infer_device,
            train_device,
            trunk,
            film,
            critic,
            trunk_optim,
            film_optim,
            critic_optim,
            ema_gene_corr: [0.0; DNA_DIM],
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    fn export_policy(&self, name: &str, tag: &str, steps: u64) -> PolicyWeights {
        let v = self.trunk.valid();
        let vf = self.film.valid();
        let w1 = extract_linear_row_major(&v.actor_fc1.weight.val(), OBS_DIM, HIDDEN_DIM);
        let b1 = extract_bias(&v.actor_fc1.bias, HIDDEN_DIM);
        let w2 = extract_linear_row_major(&v.actor_fc2.weight.val(), HIDDEN_DIM, HIDDEN_DIM);
        let b2 = extract_bias(&v.actor_fc2.bias, HIDDEN_DIM);
        let w_out = extract_linear_row_major(&v.actor_out.weight.val(), HIDDEN_DIM, ACTION_DIM);
        let b_out = extract_bias(&v.actor_out.bias, ACTION_DIM);
        let film1_w = extract_linear_row_major(&vf.film1.weight.val(), DNA_DIM, HIDDEN_DIM * 2);
        let film1_b = extract_bias(&vf.film1.bias, HIDDEN_DIM * 2);
        let film2_w = extract_linear_row_major(&vf.film2.weight.val(), DNA_DIM, HIDDEN_DIM * 2);
        let film2_b = extract_bias(&vf.film2.bias, HIDDEN_DIM * 2);
        let log_std = v
            .log_std_clamped()
            .into_data()
            .try_to_vec::<f32>()
            .expect("log_std f32");

        PolicyWeights {
            name: name.to_string(),
            fighter_id: tag.to_string(),
            training_steps: steps,
            obs_dim: OBS_DIM,
            hidden_dim: HIDDEN_DIM,
            action_dim: ACTION_DIM,
            dna_dim: DNA_DIM,
            w1,
            b1,
            w2,
            b2,
            w_out,
            b_out,
            log_std,
            film1_w,
            film1_b,
            film2_w,
            film2_b,
        }
    }

    fn update(
        &mut self,
        batch: &DnaRolloutBatch,
        basis: &MechanicBasis,
        lr: f64,
        entropy_coef: f32,
        diayn_coef: f32,
    ) -> UpdateMetrics {
        let n_steps = batch.num_steps;
        let n_streams = batch.num_streams;
        let total = n_steps * n_streams;

        let mut u_all = vec![0.0f32; total * DNA_DIM];
        let mut sum_z = [0.0f64; DNA_DIM];
        let mut sum_u = [0.0f64; DNA_DIM];
        let mut sum_zz = [0.0f64; DNA_DIM];
        let mut sum_uu = [0.0f64; DNA_DIM];
        let mut sum_zu = [0.0f64; DNA_DIM];
        for i in 0..total {
            let u = basis.normalize(batch.fighter_idx[i], &batch.beh[i * BEH_DIM..(i + 1) * BEH_DIM]);
            u_all[i * DNA_DIM..(i + 1) * DNA_DIM].copy_from_slice(&u);
            let z = &batch.dna[i * DNA_DIM..(i + 1) * DNA_DIM];
            for k in 0..DNA_DIM {
                let zk = z[k] as f64;
                let uk = u[k] as f64;
                sum_z[k] += zk;
                sum_u[k] += uk;
                sum_zz[k] += zk * zk;
                sum_uu[k] += uk * uk;
                sum_zu[k] += zk * uk;
            }
        }
        let inv_n = 1.0 / total as f64;
        let mut gene_corr = [0.0f32; DNA_DIM];
        let mut mean_corr = 0.0f32;
        for k in 0..DNA_DIM {
            let mz = sum_z[k] * inv_n;
            let mu = sum_u[k] * inv_n;
            let vz = (sum_zz[k] * inv_n - mz * mz).max(1e-6);
            let vu = (sum_uu[k] * inv_n - mu * mu).max(1e-6);
            let cov = sum_zu[k] * inv_n - mz * mu;
            gene_corr[k] = (cov / (vz * vu).sqrt()) as f32;
            self.ema_gene_corr[k] = self.ema_gene_corr[k] * 0.85 + gene_corr[k] * 0.15;
            mean_corr += gene_corr[k];
        }
        mean_corr /= DNA_DIM as f32;

        let mut gene_w = [1.0f32; DNA_DIM];
        let mut w_sum = 0.0f32;
        for k in 0..DNA_DIM {
            gene_w[k] = (1.15 - self.ema_gene_corr[k]).max(0.25).powf(1.5).clamp(0.30, 2.60);
            w_sum += gene_w[k];
        }
        let w_scale = DNA_DIM as f32 / w_sum.max(1e-4);
        for w in &mut gene_w {
            *w *= w_scale;
        }

        // Combat-gated, zero-mean stationary eigen-behavior alignment reward: z · U(ema_t)
        let mut total_rewards = batch.rewards.clone();
        if diayn_coef > 0.0 {
            let mut raw_div = vec![0.0f32; total];
            let mut sum_div = 0.0f64;
            for i in 0..total {
                let z = &batch.dna[i * DNA_DIM..(i + 1) * DNA_DIM];
                let u = &u_all[i * DNA_DIM..(i + 1) * DNA_DIM];
                let mut dot = 0.0f32;
                let mut z_norm_sq = 0.0f32;
                for k in 0..DNA_DIM {
                    dot += gene_w[k] * z[k] * u[k];
                    z_norm_sq += z[k] * z[k];
                }
                let align = (dot / (z_norm_sq.sqrt() + 0.35)).clamp(-2.2, 2.2);
                raw_div[i] = align;
                sum_div += align as f64;
            }
            let mean_div = (sum_div / total as f64) as f32;
            for i in 0..total {
                let idle_norm = batch.obs[i * OBS_DIM + 44];
                let mut r_d = diayn_coef * (raw_div[i] - mean_div);
                if idle_norm > 0.56 && r_d > 0.0 {
                    r_d *= (1.0 - (idle_norm - 0.56) * 2.5).clamp(0.0, 1.0);
                }
                total_rewards[i] += r_d;
            }
        }

        let mut r_c_abs = 0.0f64;
        let mut r_d_abs = 0.0f64;
        for i in 0..total {
            r_c_abs += batch.rewards[i].abs() as f64;
            r_d_abs += (total_rewards[i] - batch.rewards[i]).abs() as f64;
        }
        r_c_abs /= total as f64;
        r_d_abs /= total as f64;
        let valid_critic = self.critic.valid();
        let all_c_obs_infer =
            Tensor::<1>::from_floats(batch.critic_obs.as_slice(), &self.infer_device)
                .reshape([total, CRITIC_OBS_DIM]);
        let values = valid_critic
            .forward_critic(all_c_obs_infer)
            .into_data()
            .try_to_vec::<f32>()
            .expect("values f32");

        let next_c_obs_t =
            Tensor::<1>::from_floats(batch.next_critic_obs.as_slice(), &self.infer_device)
                .reshape([n_streams, CRITIC_OBS_DIM]);
        let next_values = valid_critic
            .forward_critic(next_c_obs_t)
            .into_data()
            .try_to_vec::<f32>()
            .expect("next_values f32");

        let gamma = 0.992f32;
        let gae_lambda = 0.95f32;
        let mut advantages = vec![0.0f32; total];
        let mut returns = vec![0.0f32; total];
        let mut last_gae = vec![0.0f32; n_streams];

        for t in (0..n_steps).rev() {
            for s in 0..n_streams {
                let idx = t * n_streams + s;
                let non_term = 1.0 - batch.dones[idx];
                let next_v = if t + 1 == n_steps {
                    next_values[s]
                } else {
                    values[(t + 1) * n_streams + s]
                };
                let delta = total_rewards[idx] + gamma * next_v * non_term - values[idx];
                last_gae[s] = delta + gamma * gae_lambda * non_term * last_gae[s];
                advantages[idx] = last_gae[s];
                returns[idx] = last_gae[s] + values[idx];
            }
        }

        let adv_mean = advantages.iter().sum::<f32>() / total as f32;
        let adv_std = (advantages
            .iter()
            .map(|a| (a - adv_mean) * (a - adv_mean))
            .sum::<f32>()
            / total as f32)
            .sqrt()
            .max(1e-6);
        for a in &mut advantages {
            *a = (*a - adv_mean) / adv_std;
        }

        // 3. Upload rollout tensors to VRAM once
        let all_obs_gpu = Tensor::<1>::from_floats(batch.obs.as_slice(), &self.train_device)
            .reshape([total, OBS_DIM]);
        let all_dna_gpu = Tensor::<1>::from_floats(batch.dna.as_slice(), &self.train_device)
            .reshape([total, DNA_DIM]);
        let all_c_obs_gpu =
            Tensor::<1>::from_floats(batch.critic_obs.as_slice(), &self.train_device)
                .reshape([total, CRITIC_OBS_DIM]);
        let all_act_gpu = Tensor::<1>::from_floats(batch.actions.as_slice(), &self.train_device)
            .reshape([total, ACTION_DIM]);
        let all_old_lp_gpu =
            Tensor::<1>::from_floats(batch.old_log_probs.as_slice(), &self.train_device);
        let all_adv_gpu = Tensor::<1>::from_floats(advantages.as_slice(), &self.train_device);
        let all_ret_gpu = Tensor::<1>::from_floats(returns.as_slice(), &self.train_device);

        let mut indices: Vec<i32> = (0..total as i32).collect();
        let mb_size = 2048usize.min(total).max(64);
        let num_mbs = total / mb_size;
        let half_ln_2pi = 0.5 * std::f32::consts::TAU.ln();

        // 4. PPO Actor-Critic update (4 epochs with KL early-stop)
        let mut acc_kl = 0.0f32;
        let mut epochs_done = 0u32;
        for _ in 0..4 {
            indices.shuffle(&mut self.rng);
            let idx_t = Tensor::<1, Int>::from_ints(indices.as_slice(), &self.train_device);
            let ep_obs = all_obs_gpu.clone().select(0, idx_t.clone());
            let ep_dna = all_dna_gpu.clone().select(0, idx_t.clone());
            let ep_c_obs = all_c_obs_gpu.clone().select(0, idx_t.clone());
            let ep_act = all_act_gpu.clone().select(0, idx_t.clone());
            let ep_old_lp = all_old_lp_gpu.clone().select(0, idx_t.clone());
            let ep_adv = all_adv_gpu.clone().select(0, idx_t.clone());
            let ep_ret = all_ret_gpu.clone().select(0, idx_t);

            let mut ep_kl_t = Tensor::<1>::zeros([1], &self.train_device);
            for mb in 0..num_mbs {
                let s = mb * mb_size;
                let e = s + mb_size;
                let obs_t = ep_obs.clone().slice([s..e, 0..OBS_DIM]);
                let dna_t = ep_dna.clone().slice([s..e, 0..DNA_DIM]);
                let c_obs_t = ep_c_obs.clone().slice([s..e, 0..CRITIC_OBS_DIM]);
                let act_t = ep_act.clone().slice([s..e, 0..ACTION_DIM]);
                let old_lp_t = ep_old_lp.clone().slice([s..e]);
                let adv_t = ep_adv.clone().slice([s..e]);
                let ret_t = ep_ret.clone().slice([s..e]);

                let mean = self.trunk.forward_with_film(&self.film, obs_t, dna_t);
                let log_std = self.trunk.log_std_clamped();
                let std = log_std.clone().exp();

                let log_std_2d = log_std.clone().unsqueeze_dim::<2>(0);
                let std_2d = std.unsqueeze_dim::<2>(0);
                let diff = (act_t - mean) / std_2d;
                let new_lp = (diff.clone() * diff * -0.5 - log_std_2d - half_ln_2pi)
                    .sum_dim(1)
                    .squeeze_dim::<1>(1);

                let log_ratio = (new_lp - old_lp_t).clamp(-10.0, 10.0);
                let ratio = log_ratio.clone().exp();
                let approx_kl = ((ratio.clone() - 1.0) - log_ratio).mean();

                let surr1 = ratio.clone() * adv_t.clone();
                let surr2 = ratio.clamp(0.8, 1.2) * adv_t;
                let min_surr = surr1.clone() - relu(surr1 - surr2);
                let pg_loss = min_surr.mean().neg();
                let entropy = (log_std + (0.5 + half_ln_2pi)).sum();

                let actor_loss = pg_loss.clone() - entropy * entropy_coef;
                let grads = actor_loss.backward();
                if mb % 3 == 0 {
                    let t_grads = GradientsParams::from_grads(grads, &self.trunk);
                    self.trunk = self.trunk_optim.step(lr * 0.7, self.trunk.clone(), t_grads);
                } else {
                    let f_grads = GradientsParams::from_grads(grads, &self.film);
                    self.film = self.film_optim.step(lr * 12.0, self.film.clone(), f_grads);
                }

                let v_pred = self.critic.forward_critic(c_obs_t);
                let v_err = v_pred - ret_t;
                let v_loss = (v_err.clone() * v_err).mean() * 0.5;
                let c_grads = v_loss.backward();
                let c_grads = GradientsParams::from_grads(c_grads, &self.critic);
                self.critic = self.critic_optim.step(lr * 2.5, self.critic.clone(), c_grads);

                ep_kl_t = ep_kl_t + approx_kl.detach().reshape([1]);
            }

            let ep_kl = ep_kl_t.into_scalar::<f32>() / num_mbs.max(1) as f32;
            acc_kl += ep_kl;
            epochs_done += 1;
            if ep_kl > 0.035 {
                break;
            }
        }

        let mean_std = self
            .trunk
            .valid()
            .log_std_clamped()
            .exp()
            .mean()
            .into_scalar::<f32>();
        let _ = (acc_kl, epochs_done, r_c_abs, r_d_abs);

        UpdateMetrics {
            mean_std,
            mean_corr,
            gene_corr,
        }
    }
}

fn pfsp_weights(stats: &[(f32, f32)]) -> Vec<f32> {
    stats
        .iter()
        .map(|&(w, g)| {
            let wr = if g > 0.5 { w / g } else { 0.5 };
            let h = (1.0 - wr + 0.15).clamp(0.05, 1.15);
            h * h
        })
        .collect()
}

fn eval_gene_diversity(policy: &PolicyWeights, fighters: &[String]) {
    let roster = BuiltinRoster::load();
    let nf = fighters.len();
    println!("\n=== 6-AXIS BODY-MECHANIC EVALUATION ({nf} FIGHTERS, L1 BUDGET <= {DNA_BUDGET}) ===");
    let mut rng = ChaCha8Rng::seed_from_u64(999_123);

    let zero_dna = [0.0f32; DNA_DIM];
    let n_eval = nf.max(16) as u64;
    let measure = |z: &[f32; DNA_DIM]| -> [f32; MECH_DIM] {
        let mut acc = [0.0f64; MECH_DIM];
        let mut steps = 0u64;
        for i in 0..n_eval {
            let f0 = &fighters[(i as usize) % nf];
            let f1 = &fighters[((i as usize) * 7 + 3) % nf];
            let mut cfg = MatchConfig::new(f0.clone(), f1.clone(), 77_000 + i);
            cfg.record_events = false;
            let mut sim = ArenaSim::new(cfg, [roster.by_id(f0).clone(), roster.by_id(f1).clone()]);
            let mut m_rng = ChaCha8Rng::seed_from_u64(77_000 + i);
            let mut obs = sim.observations();
            let mut prev_a0 = [0.0f32; ACTION_DIM];
            for _ in 0..240 {
                let a0 = policy.act_dna(&obs[0], z, &mut m_rng, 0.02);
                let a1 = policy.act_dna(&obs[1], &zero_dna, &mut m_rng, 0.02);
                let out = sim.step([a0, a1]);
                let m0 = extract_mechanics(&obs[0], &out.obs[0], &a0, &prev_a0);
                prev_a0 = a0;
                for k in 0..MECH_DIM {
                    acc[k] += m0[k] as f64;
                }
                steps += 1;
                obs = out.obs;
                if out.done {
                    break;
                }
            }
        }
        let inv = 1.0 / steps.max(1) as f64;
        let mut res = [0.0f32; MECH_DIM];
        for k in 0..MECH_DIM {
            res[k] = (acc[k] * inv) as f32;
        }
        res
    };

    let base = measure(&zero_dna);
    println!("Per-axis causal response (-1.0 vs 0.0 vs +1.0 across {n_eval} matched fights):");
    for k in 0..DNA_DIM {
        let mut zp = [0.0f32; DNA_DIM];
        let mut zm = [0.0f32; DNA_DIM];
        zp[k] = 1.0;
        zm[k] = -1.0;
        let sp = measure(&zp);
        let sm = measure(&zm);
        println!(
            "  {:10} | own: {:+.3} (-1) -> {:+.3} (0) -> {:+.3} (+1) | delta={:+.3}",
            AXIS_NAMES[k],
            sm[k],
            base[k],
            sp[k],
            sp[k] - sm[k],
        );
    }

    let combo = [0.0, 1.0, 1.0, -0.5, 0.0, 0.0];
    let sc = measure(&combo);
    println!(
        "  Combo (RearLegs=+1, Hinges=+1, Spin=-0.5): Rear={:.3} (base {:.3}) | Hinges={:.3} (base {:.3}) | Spin={:.3} (base {:.3})",
        sc[1], base[1], sc[2], base[2], sc[3], base[3],
    );

    let mut total_fights = 0u32;
    let mut ko_cnt = 0u32;
    let mut ro_cnt = 0u32;
    let mut draw_cnt = 0u32;
    let mut dur_sum = 0.0f32;
    let mut brk_sum = 0.0f32;

    for i in 0..100u64 {
        let f0 = &fighters[(i as usize) % nf];
        let f1 = &fighters[((i as usize) * 11 + 5) % nf];
        let z0 = sample_dna(&mut rng);
        let z1 = sample_dna(&mut rng);
        let mut cfg = MatchConfig::new(f0.clone(), f1.clone(), 50_000 + i);
        cfg.record_events = false;
        let mut sim = ArenaSim::new(cfg, [roster.by_id(f0).clone(), roster.by_id(f1).clone()]);
        let mut m_rng = ChaCha8Rng::seed_from_u64(50_000 + i);
        let mut obs = sim.observations();
        for _ in 0..540 {
            let a0 = policy.act_dna(&obs[0], &z0, &mut m_rng, 0.05);
            let a1 = policy.act_dna(&obs[1], &z1, &mut m_rng, 0.05);
            let out = sim.step([a0, a1]);
            obs = out.obs;
            if out.done {
                break;
            }
        }
        if let Some(res) = sim.result() {
            total_fights += 1;
            dur_sum += res.duration_secs;
            brk_sum += (res.telemetry[0].parts_broken_off_opponent + res.telemetry[1].parts_broken_off_opponent) as f32;
            match res.reason {
                WinReason::Destruction => ko_cnt += 1,
                WinReason::RingOut => ro_cnt += 1,
                _ => draw_cnt += 1,
            }
        }
    }
    let nf = total_fights.max(1) as f32;
    println!(
        "100 random DNA duels ({nf} fighters): Decisive {:.1}% (KO {:.1}%, RingOut {:.1}%, Draw {:.1}%) | AvgDur {:.1}s | AvgPartsBroken {:.2}",
        (ko_cnt + ro_cnt) as f32 * 100.0 / nf,
        ko_cnt as f32 * 100.0 / nf,
        ro_cnt as f32 * 100.0 / nf,
        draw_cnt as f32 * 100.0 / nf,
        dur_sum / nf,
        brk_sum / nf,
    );
}

fn main() {
    let mut target_steps: u64 = 6_000_000;
    let mut num_envs: usize = 256;
    let mut horizon: usize = 64;
    let mut diayn_max: f32 = 0.32;
    let mut out_path = PathBuf::from("assets/policies/dna_4fighters.json");
    let mut init_policy_path: Option<PathBuf> = None;
    let mut fighters: Vec<String> = vec![
        "gothic_cabinet".to_string(),
        "wheelchair".to_string(),
        "step_ladder".to_string(),
        "electric_stove".to_string(),
    ];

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
            "--diayn" if i + 1 < args.len() => {
                diayn_max = args[i + 1].parse().expect("valid --diayn");
                i += 2;
            }
            "--fighters" if i + 1 < args.len() => {
                if args[i + 1].trim().eq_ignore_ascii_case("all") {
                    fighters = BuiltinRoster::all_ids().iter().map(|s| s.to_string()).collect();
                } else {
                    fighters = args[i + 1]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--init-policy" if i + 1 < args.len() => {
                init_policy_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let init_pol = init_policy_path.as_ref().map(|p| {
        let raw = std::fs::read_to_string(p).expect("read --init-policy");
        PolicyWeights::from_json(&raw).expect("parse --init-policy")
    });
    let basis = MechanicBasis::calibrate(&fighters, init_pol.as_ref());
    let mut learner = GpuDnaLearner::new(4242, init_pol.as_ref());
    let mut env = DnaVecEnv::new(num_envs, 4242, fighters.clone());
    println!(
        "Table Royale 6-Axis Body-Mechanic FiLM(z) GPU Trainer | RX 6800 XT | fighters={:?} | dna_dim={DNA_DIM} | budget={DNA_BUDGET} | steps={target_steps} | diayn_max={diayn_max} | init={}",
        fighters,
        init_policy_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "scratch".to_string()),
    );

    let mut pool: Vec<PolicyWeights> = Vec::new();
    let mut pool_stats: Vec<(f32, f32)> = Vec::new();
    if let Some(ref base) = init_pol {
        pool.push(base.clone());
        pool_stats.push((0.0, 0.0));
    }
    let mut total_steps = 0u64;
    let mut iter = 0u64;
    let t_start = Instant::now();

    while total_steps < target_steps {
        let frac = (total_steps as f64 / target_steps.max(1) as f64).clamp(0.0, 1.0);
        let lr = if init_pol.is_some() {
            3.5e-4 * (1.0 - 0.78 * frac)
        } else {
            5e-4 * (1.0 - 0.80 * frac)
        };
        let ent = 0.0018 * (1.0 - 0.85 * frac as f32).max(0.15);
        let brawler_prob = if init_pol.is_some() {
            (0.12 - 0.08 * frac as f32).clamp(0.04, 0.12)
        } else {
            (0.35 - 0.25 * frac as f32).clamp(0.10, 0.35)
        };
        let diayn_coef = if init_pol.is_some() {
            if frac < 0.03 {
                0.0
            } else if frac < 0.14 {
                diayn_max * ((frac - 0.03) / 0.11) as f32
            } else {
                diayn_max
            }
        } else if frac < 0.08 {
            0.0
        } else if frac < 0.24 {
            diayn_max * ((frac - 0.08) / 0.16) as f32
        } else {
            diayn_max
        };

        let weights = pfsp_weights(&pool_stats);
        let t0 = Instant::now();
        let pol = learner.export_policy("dna_lab_ppo", "dna_4", total_steps);

        let r0 = Instant::now();
        let batch = env.collect(&pol, &pool, &weights, brawler_prob, horizon);
        let r_ms = r0.elapsed().as_secs_f32() * 1000.0;

        for &(idx, won) in &batch.pool_outcomes {
            if let Some((w, g)) = pool_stats.get_mut(idx) {
                *w = *w * 0.96 + if won { 1.0 } else { 0.0 };
                *g = *g * 0.96 + 1.0;
            }
        }

        let u0 = Instant::now();
        let m = learner.update(&batch, &basis, lr, ent, diayn_coef);
        let u_ms = u0.elapsed().as_secs_f32() * 1000.0;

        iter += 1;
        let delta = (batch.num_steps * batch.num_streams) as u64;
        total_steps += delta;
        let sps = delta as f32 / t0.elapsed().as_secs_f32().max(1e-4);

        if iter % 8 == 0 {
            pool.push(learner.export_policy("dna_lab_ppo", "dna_4", total_steps));
            pool_stats.push((0.0, 0.0));
            if pool.len() > 14 {
                pool.remove(0);
                pool_stats.remove(0);
            }
        }

        let n_ep = batch.episodes.len().max(1) as f32;
        let mean_rew = batch.episodes.iter().map(|e| e.reward_sum).sum::<f32>() / n_ep;
        let mean_dmg = batch.episodes.iter().map(|e| e.damage).sum::<f32>() / n_ep;
        let mean_brk = batch.episodes.iter().map(|e| e.parts_broken as f32).sum::<f32>() / n_ep;
        let ko_pct = batch.episodes.iter().filter(|e| e.ko_win).count() as f32 * 100.0 / n_ep;
        let ro_pct = batch.episodes.iter().filter(|e| e.ringout).count() as f32 * 100.0 / n_ep;
        let draw_pct = batch.episodes.iter().filter(|e| e.draw).count() as f32 * 100.0 / n_ep;

        if iter == 1 || iter % 10 == 0 || total_steps >= target_steps {
            println!(
                "iter {:4} | steps {:8} | {:6.0} sps (sim {:4.0}ms gpu {:4.0}ms) | rew {:+6.1} | dmg {:4.1} | brk {:3.1} | dec {:4.1}% (ro {:3.1}% drw {:3.1}%) | div_c {:.2} | Corr {:+.2} [F{:+.2} R{:+.2} H{:+.2} S{:+.2} D{:+.2} A{:+.2}] | std {:.2}",
                iter,
                total_steps,
                sps,
                r_ms,
                u_ms,
                mean_rew,
                mean_dmg,
                mean_brk,
                ko_pct,
                ro_pct,
                draw_pct,
                diayn_coef,
                m.mean_corr,
                m.gene_corr[0],
                m.gene_corr[1],
                m.gene_corr[2],
                m.gene_corr[3],
                m.gene_corr[4],
                m.gene_corr[5],
                m.mean_std,
            );
        }
    }

    let final_pol = learner.export_policy("table_royale_dna_4", "dna_4", total_steps);

    let test_obs = [0.23f32; OBS_DIM];
    let test_dna = [0.8, -0.6, 0.4, -0.5, 0.1, -0.1];
    let cpu_out = final_pol.forward_mean_dna(&test_obs, &test_dna);
    let valid_t = learner.trunk.valid();
    let valid_f = learner.film.valid();
    let gpu_out = valid_t
        .forward_with_film(
            &valid_f,
            Tensor::<1>::from_floats(test_obs.as_slice(), &learner.infer_device).reshape([1, OBS_DIM]),
            Tensor::<1>::from_floats(test_dna.as_slice(), &learner.infer_device).reshape([1, DNA_DIM]),
        )
        .into_data()
        .try_to_vec::<f32>()
        .expect("gpu parity");
    for k in 0..ACTION_DIM {
        assert!(
            (cpu_out[k] - gpu_out[k]).abs() < 1e-4,
            "CPU/GPU FiLM parity mismatch at {k}: cpu={} gpu={}",
            cpu_out[k],
            gpu_out[k]
        );
    }
    println!("[PASS] CPU/GPU FiLM(z) forward parity verified (<1e-4)!");

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).expect("create policy dir");
    }
    std::fs::write(&out_path, final_pol.to_json_pretty()).expect("save dna policy");
    let kb = std::fs::metadata(&out_path).map(|m| m.len() / 1024).unwrap_or(0);
    println!(
        "Saved {} ({} KB) in {:.1}s!",
        out_path.display(),
        kb,
        t_start.elapsed().as_secs_f32()
    );

    eval_gene_diversity(&final_pol, &fighters);
}
