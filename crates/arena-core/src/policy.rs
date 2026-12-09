use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::rig::{ACTION_DIM, OBS_DIM};

pub const HIDDEN_DIM: usize = 128;
pub const DNA_DIM: usize = 6;
pub const DNA_BUDGET: f32 = 2.5;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyWeights {
    pub name: String,
    pub fighter_id: String,
    pub training_steps: u64,
    pub obs_dim: usize,
    pub hidden_dim: usize,
    pub action_dim: usize,
    #[serde(default)]
    pub dna_dim: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    pub log_std: Vec<f32>,
    #[serde(default)]
    pub film1_w: Vec<f32>,
    #[serde(default)]
    pub film1_b: Vec<f32>,
    #[serde(default)]
    pub film2_w: Vec<f32>,
    #[serde(default)]
    pub film2_b: Vec<f32>,
}

impl PolicyWeights {
    pub fn random_init(name: impl Into<String>, fighter_id: impl Into<String>, seed: u64) -> Self {
        use rand::SeedableRng;
        use rand_chacha::ChaCha8Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let mut init_mat = |rows: usize, cols: usize, scale: f32| -> Vec<f32> {
            (0..rows * cols)
                .map(|_| (rng.random::<f32>() * 2.0 - 1.0) * scale)
                .collect()
        };

        let s1 = (2.0 / (OBS_DIM + HIDDEN_DIM) as f32).sqrt();
        let s2 = (2.0 / (HIDDEN_DIM + HIDDEN_DIM) as f32).sqrt();
        let s3 = 0.05;

        Self {
            name: name.into(),
            fighter_id: fighter_id.into(),
            training_steps: 0,
            obs_dim: OBS_DIM,
            hidden_dim: HIDDEN_DIM,
            action_dim: ACTION_DIM,
            dna_dim: 0,
            w1: init_mat(HIDDEN_DIM, OBS_DIM, s1),
            b1: vec![0.0; HIDDEN_DIM],
            w2: init_mat(HIDDEN_DIM, HIDDEN_DIM, s2),
            b2: vec![0.0; HIDDEN_DIM],
            w_out: init_mat(ACTION_DIM, HIDDEN_DIM, s3),
            b_out: vec![0.0; ACTION_DIM],
            log_std: vec![-0.4; ACTION_DIM],
            film1_w: Vec::new(),
            film1_b: Vec::new(),
            film2_w: Vec::new(),
            film2_b: Vec::new(),
        }
    }

    #[inline]
    pub fn has_dna(&self) -> bool {
        self.dna_dim == DNA_DIM
            && self.film1_w.len() == 2 * self.hidden_dim * DNA_DIM
            && self.film1_b.len() == 2 * self.hidden_dim
            && self.film2_w.len() == 2 * self.hidden_dim * DNA_DIM
            && self.film2_b.len() == 2 * self.hidden_dim
    }

    pub fn forward_mean(&self, obs: &[f32; OBS_DIM]) -> [f32; ACTION_DIM] {
        if self.has_dna() {
            return self.forward_mean_dna(obs, &[0.0; DNA_DIM]);
        }
        let h = self.hidden_dim;
        if h == HIDDEN_DIM && self.obs_dim == OBS_DIM && self.action_dim == ACTION_DIM {
            let mut h1 = [0.0f32; HIDDEN_DIM];
            for i in 0..HIDDEN_DIM {
                let row = &self.w1[i * OBS_DIM..(i + 1) * OBS_DIM];
                let mut sum = self.b1[i];
                for j in 0..OBS_DIM {
                    sum += row[j] * obs[j];
                }
                h1[i] = sum.tanh();
            }

            let mut h2 = [0.0f32; HIDDEN_DIM];
            for i in 0..HIDDEN_DIM {
                let row = &self.w2[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let mut sum = self.b2[i];
                for j in 0..HIDDEN_DIM {
                    sum += row[j] * h1[j];
                }
                h2[i] = sum.tanh();
            }

            let mut out = [0.0f32; ACTION_DIM];
            for i in 0..ACTION_DIM {
                let row = &self.w_out[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let mut sum = self.b_out[i];
                for j in 0..HIDDEN_DIM {
                    sum += row[j] * h2[j];
                }
                out[i] = sum.tanh();
            }
            return out;
        }

        let mut h1 = vec![0.0f32; h];
        for i in 0..h {
            let row = &self.w1[i * self.obs_dim..(i + 1) * self.obs_dim];
            let mut sum = self.b1[i];
            for j in 0..self.obs_dim {
                sum += row[j] * obs[j];
            }
            h1[i] = sum.tanh();
        }

        let mut h2 = vec![0.0f32; h];
        for i in 0..h {
            let row = &self.w2[i * h..(i + 1) * h];
            let mut sum = self.b2[i];
            for j in 0..h {
                sum += row[j] * h1[j];
            }
            h2[i] = sum.tanh();
        }

        let mut out = [0.0f32; ACTION_DIM];
        for i in 0..self.action_dim {
            let row = &self.w_out[i * h..(i + 1) * h];
            let mut sum = self.b_out[i];
            for j in 0..h {
                sum += row[j] * h2[j];
            }
            out[i] = sum.tanh();
        }
        out
    }

    pub fn forward_mean_dna(&self, obs: &[f32; OBS_DIM], dna: &[f32; DNA_DIM]) -> [f32; ACTION_DIM] {
        if !self.has_dna() {
            return self.forward_mean(obs);
        }
        let h = self.hidden_dim;
        let mut z = [0.0f32; DNA_DIM];
        for k in 0..DNA_DIM {
            z[k] = dna[k].clamp(-1.0, 1.0);
        }

        let mut g1 = [0.0f32; HIDDEN_DIM];
        let mut bf1 = [0.0f32; HIDDEN_DIM];
        let mut g2 = [0.0f32; HIDDEN_DIM];
        let mut bf2 = [0.0f32; HIDDEN_DIM];

        if h == HIDDEN_DIM && self.obs_dim == OBS_DIM && self.action_dim == ACTION_DIM {
            for i in 0..HIDDEN_DIM {
                let mut sg1 = self.film1_b[i];
                let mut sb1 = self.film1_b[HIDDEN_DIM + i];
                let r_g1 = &self.film1_w[i * DNA_DIM..(i + 1) * DNA_DIM];
                let r_b1 = &self.film1_w[(HIDDEN_DIM + i) * DNA_DIM..(HIDDEN_DIM + i + 1) * DNA_DIM];

                let mut sg2 = self.film2_b[i];
                let mut sb2 = self.film2_b[HIDDEN_DIM + i];
                let r_g2 = &self.film2_w[i * DNA_DIM..(i + 1) * DNA_DIM];
                let r_b2 = &self.film2_w[(HIDDEN_DIM + i) * DNA_DIM..(HIDDEN_DIM + i + 1) * DNA_DIM];

                for k in 0..DNA_DIM {
                    sg1 += r_g1[k] * z[k];
                    sb1 += r_b1[k] * z[k];
                    sg2 += r_g2[k] * z[k];
                    sb2 += r_b2[k] * z[k];
                }
                g1[i] = 1.15 * sg1.tanh();
                bf1[i] = 1.15 * sb1.tanh();
                g2[i] = 1.15 * sg2.tanh();
                bf2[i] = 1.15 * sb2.tanh();
            }

            let mut h1 = [0.0f32; HIDDEN_DIM];
            for i in 0..HIDDEN_DIM {
                let row = &self.w1[i * OBS_DIM..(i + 1) * OBS_DIM];
                let mut sum = self.b1[i];
                for j in 0..OBS_DIM {
                    sum += row[j] * obs[j];
                }
                h1[i] = (sum * (1.0 + g1[i]) + bf1[i]).tanh();
            }

            let mut h2 = [0.0f32; HIDDEN_DIM];
            for i in 0..HIDDEN_DIM {
                let row = &self.w2[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let mut sum = self.b2[i];
                for j in 0..HIDDEN_DIM {
                    sum += row[j] * h1[j];
                }
                h2[i] = (sum * (1.0 + g2[i]) + bf2[i]).tanh();
            }

            let mut out = [0.0f32; ACTION_DIM];
            for i in 0..ACTION_DIM {
                let row = &self.w_out[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM];
                let mut sum = self.b_out[i];
                for j in 0..HIDDEN_DIM {
                    sum += row[j] * h2[j];
                }
                out[i] = sum.tanh();
            }
            return out;
        }
        self.forward_mean(obs)
    }

    pub fn act_dna(
        &self,
        obs: &[f32; OBS_DIM],
        dna: &[f32; DNA_DIM],
        rng: &mut impl Rng,
        temp: f32,
    ) -> [f32; ACTION_DIM] {
        let mut mean = self.forward_mean_dna(obs, dna);
        if temp > 0.0 {
            for i in 0..ACTION_DIM {
                let std = self.log_std[i].clamp(-2.5, 0.5).exp() * temp;
                let u1: f32 = rng.random::<f32>().max(1e-6);
                let u2: f32 = rng.random::<f32>();
                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                mean[i] = (mean[i] + g * std).clamp(-1.0, 1.0);
            }
        }
        mean
    }

    pub fn act(&self, obs: &[f32; OBS_DIM], rng: &mut impl Rng, temp: f32) -> [f32; ACTION_DIM] {
        let mut mean = self.forward_mean(obs);
        if temp > 0.0 {
            for i in 0..ACTION_DIM {
                let std = self.log_std[i].clamp(-2.5, 0.5).exp() * temp;
                let u1: f32 = rng.random::<f32>().max(1e-6);
                let u2: f32 = rng.random::<f32>();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                mean[i] = (mean[i] + z * std).clamp(-1.0, 1.0);
            }
        }
        mean
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string(self).expect("serialize policy weights")
    }

    pub fn from_json(raw: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(raw)
    }
}

pub fn scripted_brawler_action(obs: &[f32; OBS_DIM], time: f32) -> [f32; ACTION_DIM] {
    let dist_center = obs[10];
    let center_x = obs[11];
    let center_z = obs[12];
    let rel_x = obs[14];
    let rel_z = obs[16];
    let dist = (rel_x * rel_x + rel_z * rel_z).sqrt();
    let gap_ahead = obs[51];
    let outward_vel = obs[52];

    let (fwd_cmd, yaw_cmd) = if dist_center > 0.74 && (gap_ahead > 0.0 || outward_vel > 0.15) {
        let yaw = (center_x * 2.4).clamp(-1.0, 1.0);
        let fwd = if center_z > 0.15 { 0.85 } else { -0.75 };
        (fwd, yaw)
    } else {
        let yaw = (rel_x * 2.5).clamp(-1.0, 1.0);
        let fwd = if rel_z > -0.1 {
            (0.82 + 0.18 * (time * 3.5).sin()).clamp(-1.0, 1.0)
        } else {
            -0.55
        };
        (fwd, yaw)
    };

    let phase = time * 5.2;
    let strike = if dist < 0.45 { 0.95 } else { 0.40 };
    let hop = if dist < 0.55 && (phase * 0.4).sin() > 0.82 {
        0.55
    } else {
        0.0
    };
    [
        (phase.sin() * strike).clamp(-1.0, 1.0),
        ((phase + 1.5).sin() * strike).clamp(-1.0, 1.0),
        ((phase + 3.0).sin() * strike).clamp(-1.0, 1.0),
        ((phase + 4.5).sin() * strike).clamp(-1.0, 1.0),
        fwd_cmd,
        yaw_cmd,
        hop,
        hop,
        hop,
        hop,
    ]
}
