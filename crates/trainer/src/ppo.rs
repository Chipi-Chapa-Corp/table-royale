use arena_core::{ACTION_DIM, HIDDEN_DIM, OBS_DIM, PolicyWeights};
use burn::backend::wgpu::{WgpuBackend, WgpuDevice};
use burn::backend::{Device as BackendDevice, DeviceId};
use burn::grad_clipping::GradientClippingConfig;
use burn::module::{Module, Param};
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::activation::{relu, tanh};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::vec_env::{CRITIC_OBS_DIM, LOG_STD_MAX, LOG_STD_MIN, RolloutBatch};

const CRITIC_HIDDEN_DIM: usize = 256;

#[derive(Debug, Clone)]
pub struct PpoHyperparams {
    pub learning_rate: f64,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub ppo_epochs: usize,
    pub minibatch_size: usize,
    pub target_kl: f32,
}

impl Default for PpoHyperparams {
    fn default() -> Self {
        Self {
            learning_rate: 5e-4,
            gamma: 0.992,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            entropy_coef: 0.0012,
            value_coef: 0.5,
            ppo_epochs: 4,
            minibatch_size: 2048,
            target_kl: 0.035,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PpoUpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub mean_std: f32,
    pub approx_kl: f32,
}

#[derive(Module, Debug)]
pub struct ActorCritic {
    actor_fc1: Linear,
    actor_fc2: Linear,
    actor_out: Linear,
    log_std: Param<Tensor<1>>,
    critic_fc1: Linear,
    critic_fc2: Linear,
    critic_out: Linear,
}

impl ActorCritic {
    pub fn new(device: &Device) -> Self {
        let actor_out = LinearConfig::new(HIDDEN_DIM, ACTION_DIM)
            .with_initializer(Initializer::Uniform {
                min: -0.02,
                max: 0.02,
            })
            .init(device);
        Self {
            actor_fc1: LinearConfig::new(OBS_DIM, HIDDEN_DIM).init(device),
            actor_fc2: LinearConfig::new(HIDDEN_DIM, HIDDEN_DIM).init(device),
            actor_out,
            log_std: Param::from_tensor(Tensor::<1>::full([ACTION_DIM], -0.55, device)),
            critic_fc1: LinearConfig::new(CRITIC_OBS_DIM, CRITIC_HIDDEN_DIM).init(device),
            critic_fc2: LinearConfig::new(CRITIC_HIDDEN_DIM, HIDDEN_DIM).init(device),
            critic_out: LinearConfig::new(HIDDEN_DIM, 1).init(device),
        }
    }

    pub fn forward_actor(&self, obs: Tensor<2>) -> Tensor<2> {
        let h1 = tanh(self.actor_fc1.forward(obs));
        let h2 = tanh(self.actor_fc2.forward(h1));
        tanh(self.actor_out.forward(h2))
    }

    pub fn forward_critic(&self, critic_obs: Tensor<2>) -> Tensor<1> {
        let h1 = tanh(self.critic_fc1.forward(critic_obs));
        let h2 = tanh(self.critic_fc2.forward(h1));
        self.critic_out.forward(h2).squeeze_dim(1)
    }

    pub fn forward_both(&self, obs: Tensor<2>, critic_obs: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let mean = self.forward_actor(obs);
        let val = self.forward_critic(critic_obs);
        (mean, val)
    }

    pub fn log_std_clamped(&self) -> Tensor<1> {
        self.log_std.val().clamp(LOG_STD_MIN, LOG_STD_MAX)
    }
}

pub struct GpuPpoLearner {
    infer_device: Device,
    train_device: Device,
    model: ActorCritic,
    optim: ModuleOptimizer,
    rng: ChaCha8Rng,
    pub device_label: String,
}

impl GpuPpoLearner {
    pub fn new(seed: u64) -> Self {
        let wgpu_dev = WgpuDevice::from_id(DeviceId::new(0, 0)).on(WgpuBackend::Vulkan);
        let infer_device: Device = wgpu_dev.into();
        let train_device = Device::autodiff(infer_device.clone());
        let device_label = "AMD Radeon RX 6800 XT (WGPU Vulkan DiscreteGpu #0)".to_string();

        let model = ActorCritic::new(&train_device);
        let optim = AdamConfig::new()
            .with_grad_clipping(Some(GradientClippingConfig::Norm(0.5)))
            .init();
        Self {
            infer_device,
            train_device,
            model,
            optim,
            rng: ChaCha8Rng::seed_from_u64(seed),
            device_label,
        }
    }

    pub fn export_policy(
        &self,
        name: &str,
        fighter_id: &str,
        training_steps: u64,
    ) -> PolicyWeights {
        let valid = self.model.valid();

        let w1 = extract_linear_weight_row_major(&valid.actor_fc1.weight.val(), OBS_DIM, HIDDEN_DIM);
        let b1 = valid
            .actor_fc1
            .bias
            .as_ref()
            .map(|b| b.val().into_data().try_to_vec::<f32>().expect("b1 f32"))
            .unwrap_or_else(|| vec![0.0; HIDDEN_DIM]);

        let w2 = extract_linear_weight_row_major(
            &valid.actor_fc2.weight.val(),
            HIDDEN_DIM,
            HIDDEN_DIM,
        );
        let b2 = valid
            .actor_fc2
            .bias
            .as_ref()
            .map(|b| b.val().into_data().try_to_vec::<f32>().expect("b2 f32"))
            .unwrap_or_else(|| vec![0.0; HIDDEN_DIM]);

        let w_out = extract_linear_weight_row_major(
            &valid.actor_out.weight.val(),
            HIDDEN_DIM,
            ACTION_DIM,
        );
        let b_out = valid
            .actor_out
            .bias
            .as_ref()
            .map(|b| b.val().into_data().try_to_vec::<f32>().expect("b_out f32"))
            .unwrap_or_else(|| vec![0.0; ACTION_DIM]);

        let log_std = valid
            .log_std_clamped()
            .into_data()
            .try_to_vec::<f32>()
            .expect("log_std f32");

        PolicyWeights {
            name: name.to_string(),
            fighter_id: fighter_id.to_string(),
            training_steps,
            obs_dim: OBS_DIM,
            hidden_dim: HIDDEN_DIM,
            action_dim: ACTION_DIM,
            dna_dim: 0,
            w1,
            b1,
            w2,
            b2,
            w_out,
            b_out,
            log_std,
            film1_w: Vec::new(),
            film1_b: Vec::new(),
            film2_w: Vec::new(),
            film2_b: Vec::new(),
        }
    }

    pub fn update(&mut self, batch: &RolloutBatch, hp: &PpoHyperparams) -> PpoUpdateStats {
        let n_steps = batch.num_steps;
        let n_streams = batch.num_streams;
        let total = n_steps * n_streams;

        let valid_model = self.model.valid();
        let all_c_obs_infer =
            Tensor::<1>::from_floats(batch.critic_obs.as_slice(), &self.infer_device)
                .reshape([total, CRITIC_OBS_DIM]);
        let values = valid_model
            .forward_critic(all_c_obs_infer)
            .into_data()
            .try_to_vec::<f32>()
            .expect("values f32");

        let next_c_obs_t =
            Tensor::<1>::from_floats(batch.next_critic_obs.as_slice(), &self.infer_device)
                .reshape([n_streams, CRITIC_OBS_DIM]);
        let next_values = valid_model
            .forward_critic(next_c_obs_t)
            .into_data()
            .try_to_vec::<f32>()
            .expect("next_values f32");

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
                let delta = batch.rewards[idx] + hp.gamma * next_v * non_term - values[idx];
                last_gae[s] = delta + hp.gamma * hp.gae_lambda * non_term * last_gae[s];
                advantages[idx] = last_gae[s];
                returns[idx] = last_gae[s] + values[idx];
            }
        }

        let adv_mean = advantages.iter().sum::<f32>() / total as f32;
        let adv_var = advantages
            .iter()
            .map(|a| (a - adv_mean) * (a - adv_mean))
            .sum::<f32>()
            / total as f32;
        let adv_std = adv_var.sqrt().max(1e-6);
        for a in &mut advantages {
            *a = (*a - adv_mean) / adv_std;
        }

        // Single CPU -> VRAM upload for the entire rollout batch!
        let all_obs_gpu = Tensor::<1>::from_floats(batch.obs.as_slice(), &self.train_device)
            .reshape([total, OBS_DIM]);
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
        let mb_size = hp.minibatch_size.min(total).max(64);
        let num_mbs = total / mb_size;
        let half_ln_2pi = 0.5 * std::f32::consts::TAU.ln();

        let mut acc_pg_loss = 0.0f32;
        let mut acc_v_loss = 0.0f32;
        let mut acc_ent = 0.0f32;
        let mut acc_kl = 0.0f32;
        let mut epochs_done = 0u32;

        for _ in 0..hp.ppo_epochs {
            indices.shuffle(&mut self.rng);
            let idx_t = Tensor::<1, Int>::from_ints(indices.as_slice(), &self.train_device);
            let ep_obs = all_obs_gpu.clone().select(0, idx_t.clone());
            let ep_c_obs = all_c_obs_gpu.clone().select(0, idx_t.clone());
            let ep_act = all_act_gpu.clone().select(0, idx_t.clone());
            let ep_old_lp = all_old_lp_gpu.clone().select(0, idx_t.clone());
            let ep_adv = all_adv_gpu.clone().select(0, idx_t.clone());
            let ep_ret = all_ret_gpu.clone().select(0, idx_t);

            let mut ep_pg_t = Tensor::<1>::zeros([1], &self.train_device);
            let mut ep_v_t = Tensor::<1>::zeros([1], &self.train_device);
            let mut ep_ent_t = Tensor::<1>::zeros([1], &self.train_device);
            let mut ep_kl_t = Tensor::<1>::zeros([1], &self.train_device);

            for mb in 0..num_mbs {
                let s = mb * mb_size;
                let e = s + mb_size;

                let obs_t = ep_obs.clone().slice([s..e, 0..OBS_DIM]);
                let c_obs_t = ep_c_obs.clone().slice([s..e, 0..CRITIC_OBS_DIM]);
                let act_t = ep_act.clone().slice([s..e, 0..ACTION_DIM]);
                let old_lp_t = ep_old_lp.clone().slice([s..e]);
                let adv_t = ep_adv.clone().slice([s..e]);
                let ret_t = ep_ret.clone().slice([s..e]);

                let (mean, v_pred) = self.model.forward_both(obs_t, c_obs_t);
                let log_std = self.model.log_std_clamped();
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
                let surr2 = ratio.clamp(1.0 - hp.clip_eps, 1.0 + hp.clip_eps) * adv_t;
                let diff_surr = surr1.clone() - surr2;
                let min_surr = surr1 - relu(diff_surr);
                let pg_loss = min_surr.mean().neg();

                let v_err = v_pred - ret_t;
                let v_loss = (v_err.clone() * v_err).mean() * 0.5;

                let entropy = (log_std + (0.5 + half_ln_2pi)).sum();

                let total_loss = pg_loss.clone()
                    + v_loss.clone() * hp.value_coef
                    - entropy.clone() * hp.entropy_coef;

                let grads = total_loss.backward();
                let grads = GradientsParams::from_grads(grads, &self.model);
                self.model = self.optim.step(hp.learning_rate, self.model.clone(), grads);

                // Accumulate metrics asynchronously on GPU — ZERO pipeline stalls inside loop!
                ep_pg_t = ep_pg_t + pg_loss.detach().reshape([1]);
                ep_v_t = ep_v_t + v_loss.detach().reshape([1]);
                ep_ent_t = ep_ent_t + entropy.detach().reshape([1]);
                ep_kl_t = ep_kl_t + approx_kl.detach().reshape([1]);
            }

            let inv_mb = 1.0 / num_mbs.max(1) as f32;
            let ep_stats = Tensor::cat(vec![ep_pg_t, ep_v_t, ep_ent_t, ep_kl_t], 0)
                .into_data()
                .try_to_vec::<f32>()
                .expect("epoch stats f32");
            let ep_kl = ep_stats[3] * inv_mb;
            acc_pg_loss += ep_stats[0] * inv_mb;
            acc_v_loss += ep_stats[1] * inv_mb;
            acc_ent += ep_stats[2] * inv_mb;
            acc_kl += ep_kl;
            epochs_done += 1;

            if hp.target_kl > 0.0 && ep_kl > hp.target_kl {
                break;
            }
        }

        let mean_std = self
            .model
            .valid()
            .log_std_clamped()
            .exp()
            .mean()
            .into_scalar::<f32>();
        let inv = 1.0 / epochs_done.max(1) as f32;
        PpoUpdateStats {
            policy_loss: acc_pg_loss * inv,
            value_loss: acc_v_loss * inv,
            entropy: acc_ent * inv,
            mean_std,
            approx_kl: acc_kl * inv,
        }
    }
}

fn extract_linear_weight_row_major(w: &Tensor<2>, in_dim: usize, out_dim: usize) -> Vec<f32> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_policy_matches_gpu_actor_output() {
        let learner = GpuPpoLearner::new(99);
        let exported = learner.export_policy("test", "universal", 0);
        let obs = [0.25f32; OBS_DIM];
        let cpu_out = exported.forward_mean(&obs);

        let valid = learner.model.valid();
        let obs_t = Tensor::<1>::from_floats(obs.as_slice(), &learner.infer_device)
            .reshape([1, OBS_DIM]);
        let gpu_out = valid
            .forward_actor(obs_t)
            .into_data()
            .try_to_vec::<f32>()
            .expect("gpu out");

        for i in 0..ACTION_DIM {
            assert!(
                (cpu_out[i] - gpu_out[i]).abs() < 1e-4,
                "mismatch at {i}: cpu={} gpu={}",
                cpu_out[i],
                gpu_out[i]
            );
        }
    }
}
