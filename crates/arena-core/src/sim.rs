use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rapier3d::prelude::*;

use crate::match_state::{
    ArenaSnapshot, CombatEvent, FighterTelemetry, MatchConfig, MatchResult, PartTransform,
    SparkEvent, WinReason,
};
use crate::rig::{ACTION_DIM, ColliderShape, FighterRig, JointKind, MAX_JOINTS, OBS_DIM};

pub const PHYSICS_DT: f32 = 1.0 / 60.0;
pub const SUBSTEPS_PER_ACTION: usize = 4;
pub const ACTION_DT: f32 = PHYSICS_DT * SUBSTEPS_PER_ACTION as f32;

const GROUP_ARENA: Group = Group::GROUP_1;
const GROUP_FIGHTER_0: Group = Group::GROUP_2;
const GROUP_FIGHTER_1: Group = Group::GROUP_3;
const GROUP_DEBRIS: Group = Group::GROUP_4;

const TAG_ARENA: u128 = 0;

fn make_part_tag(slot: usize, part_idx: usize) -> u128 {
    (((slot + 1) as u128) << 16) | (part_idx as u128)
}

fn decode_part_tag(tag: u128) -> Option<(usize, usize)> {
    let slot_plus_1 = (tag >> 16) as usize;
    if slot_plus_1 == 0 {
        None
    } else {
        Some((slot_plus_1 - 1, (tag & 0xFFFF) as usize))
    }
}

struct JointRuntime {
    spec_idx: usize,
    handle: ImpulseJointHandle,
    child_part_idx: usize,
    broken: bool,
    current_target: f32,
}

struct PartRuntime {
    spec_idx: usize,
    body: RigidBodyHandle,
    collider: ColliderHandle,
    hp: f32,
    max_hp: f32,
    broken: bool,
}

struct FighterRuntime {
    rig: FighterRig,
    core_part_idx: usize,
    parts: Vec<PartRuntime>,
    joints: Vec<JointRuntime>,
    core_hp: f32,
    max_core_hp: f32,
    damage_dealt: f32,
    hits_landed: u32,
    parts_broken_off_opp: u32,
    aggression_score: f32,
    smoothed_action: [f32; ACTION_DIM],
    prev_action: [f32; ACTION_DIM],
    foot_grounded: [bool; 4],
    foot_points: [[f32; 3]; 4],
    num_feet: usize,
    core_half_max: f32,
    morphology: [f32; 5],
}

impl FighterRuntime {
    fn core_body(&self) -> RigidBodyHandle {
        self.parts[self.core_part_idx].body
    }

    fn intact_joints(&self) -> usize {
        self.joints.iter().filter(|j| !j.broken).count()
    }

    fn total_joints(&self) -> usize {
        self.joints.len()
    }

    fn intact_parts_count(&self) -> usize {
        self.parts.iter().filter(|p| !p.broken).count()
    }

    fn judge_score(&self) -> f32 {
        let hp_ratio = (self.core_hp / self.max_core_hp).clamp(0.0, 1.0);
        self.damage_dealt * 0.60
            + self.parts_broken_off_opp as f32 * 16.0
            + self.aggression_score * 0.25
            + hp_ratio * 25.0
    }

    fn telemetry(&self) -> FighterTelemetry {
        FighterTelemetry {
            fighter_id: self.rig.id.clone(),
            display_name: self.rig.name.clone(),
            core_hp: self.core_hp.max(0.0),
            max_core_hp: self.max_core_hp,
            parts_intact: self.intact_parts_count(),
            parts_total: self.parts.len(),
            damage_dealt: self.damage_dealt,
            hits_landed: self.hits_landed,
            parts_broken_off_opponent: self.parts_broken_off_opp,
            aggression_score: self.aggression_score,
            judge_score: self.judge_score(),
        }
    }
}

pub struct StepOutput {
    pub obs: [[f32; OBS_DIM]; 2],
    pub rewards: [f32; 2],
    pub done: bool,
    pub result: Option<MatchResult>,
}

pub struct ArenaSim {
    pub config: MatchConfig,
    gravity: Vector,
    integration_parameters: IntegrationParameters,
    physics_pipeline: PhysicsPipeline,
    island_manager: IslandManager,
    broad_phase: DefaultBroadPhase,
    narrow_phase: NarrowPhase,
    rigid_body_set: RigidBodySet,
    collider_set: ColliderSet,
    impulse_joint_set: ImpulseJointSet,
    multibody_joint_set: MultibodyJointSet,
    soft_body_set: SoftBodySet,
    ccd_solver: CCDSolver,

    turntable_angle: f32,

    fighters: [FighterRuntime; 2],
    next_hit_time: f32,
    pre_kin: [Vec<(Vector, Vector, Vector)>; 2],
    tick: u32,
    time_secs: f32,
    last_combat_time: f32,
    done: bool,
    result: Option<MatchResult>,

    pending_sparks: Vec<SparkEvent>,
    recent_events: Vec<CombatEvent>,
    prev_opp_center_dist: [f32; 2],
    prev_dist_between: f32,
    last_hit_by_opp_time: [f32; 2],
    self_ringout_victim: Option<usize>,
}

fn gap_openness(x: f32, z: f32) -> f32 {
    if x * x + z * z < 1e-4 {
        return 0.0;
    }
    (4.0 * z.atan2(x)).cos()
}

fn directional_damage_mult(def_core_pos: Vector, def_core_rot: Rotation, contact_pt: Vector) -> f32 {
    let rel = contact_pt - def_core_pos;
    if rel.length_squared() < 1e-6 {
        return 1.0;
    }
    let local = (def_core_rot.inverse() * rel).normalize_or_zero();
    let front_align = local.z.clamp(-1.0, 1.0);
    let vert_align = local.y.abs().clamp(0.0, 1.0);
    (1.0 + 0.38 * (1.0 - front_align) + 0.38 * vert_align).clamp(1.0, 1.90)
}

impl ArenaSim {
    pub fn new(config: MatchConfig, rigs: [FighterRig; 2]) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

        let mut rigid_body_set = RigidBodySet::new();
        let mut collider_set = ColliderSet::new();
        let mut impulse_joint_set = ImpulseJointSet::new();

        let arena_r = config.arena_radius;
        let floor_groups = InteractionGroups::new(GROUP_ARENA, Group::ALL, InteractionTestMode::And);

        let floor_body = rigid_body_set.insert(RigidBodyBuilder::fixed().build());
        collider_set.insert_with_parent(
            ColliderBuilder::cylinder(0.25, arena_r)
                .translation(Vector::new(0.0, -0.25, 0.0))
                .friction(0.12)
                .restitution(0.16)
                .collision_groups(floor_groups)
                .user_data(TAG_ARENA)
                .build(),
            floor_body,
            &mut rigid_body_set,
        );

        // 4 alternating chamfered steel guard rails (4 open drop-off gaps for real ring-outs)
        let wall_half_len = arena_r * (std::f32::consts::PI / 8.0).tan() * 0.94;
        let wall_dist = arena_r * 0.97;
        for side in 0..4 {
            let angle = (side as f32) * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
            let wx = angle.cos() * wall_dist;
            let wz = angle.sin() * wall_dist;
            let pose = Pose::new(Vector::new(wx, 0.24, wz), Vector::new(0.0, -angle, 0.0));
            collider_set.insert_with_parent(
                ColliderBuilder::cuboid(0.11, 0.24, wall_half_len)
                    .position(pose)
                    .friction(0.35)
                    .restitution(0.45)
                    .collision_groups(floor_groups)
                    .user_data(TAG_ARENA)
                    .build(),
                floor_body,
                &mut rigid_body_set,
            );
        }

        let base_angle = rng.random_range(0.0..std::f32::consts::TAU);
        let spawn_r = arena_r * 0.36;
        let [rig0, rig1] = rigs;

        let spawn0_ang = base_angle + rng.random_range(-0.14..0.14);
        let spawn1_ang = base_angle + std::f32::consts::PI + rng.random_range(-0.14..0.14);
        let pos0 = Vector::new(spawn0_ang.cos() * spawn_r, 0.03, spawn0_ang.sin() * spawn_r);
        let pos1 = Vector::new(spawn1_ang.cos() * spawn_r, 0.03, spawn1_ang.sin() * spawn_r);

        let dir01 = pos1 - pos0;
        let yaw0 = dir01.x.atan2(dir01.z) + rng.random_range(-0.16..0.16);
        let yaw1 = (-dir01.x).atan2(-dir01.z) + rng.random_range(-0.16..0.16);

        let f0 = Self::spawn_fighter(
            0,
            rig0,
            pos0,
            yaw0,
            &mut rigid_body_set,
            &mut collider_set,
            &mut impulse_joint_set,
        );
        let f1 = Self::spawn_fighter(
            1,
            rig1,
            pos1,
            yaw1,
            &mut rigid_body_set,
            &mut collider_set,
            &mut impulse_joint_set,
        );

        let mut integration_parameters = IntegrationParameters::default();
        integration_parameters.dt = PHYSICS_DT;

        let dist_between = (pos1 - pos0).length();
        let c0 = (pos0.x * pos0.x + pos0.z * pos0.z).sqrt();
        let c1 = (pos1.x * pos1.x + pos1.z * pos1.z).sqrt();

        let pre_kin = [
            Vec::with_capacity(f0.parts.len()),
            Vec::with_capacity(f1.parts.len()),
        ];

        Self {
            config,
            gravity: Vector::new(0.0, -9.81, 0.0),
            integration_parameters,
            physics_pipeline: PhysicsPipeline::new(),
            island_manager: IslandManager::new(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            rigid_body_set,
            collider_set,
            impulse_joint_set,
            multibody_joint_set: MultibodyJointSet::new(),
            soft_body_set: SoftBodySet::new(),
            ccd_solver: CCDSolver::new(),
            turntable_angle: 0.0,
            fighters: [f0, f1],
            next_hit_time: -1.0,
            pre_kin,
            tick: 0,
            time_secs: 0.0,
            last_combat_time: 0.0,
            done: false,
            result: None,
            pending_sparks: Vec::new(),
            recent_events: Vec::new(),
            prev_opp_center_dist: [c1, c0],
            prev_dist_between: dist_between,
            last_hit_by_opp_time: [-10.0, -10.0],
            self_ringout_victim: None,
        }
    }

    pub fn last_self_ringout_victim(&self) -> Option<usize> {
        self.self_ringout_victim
    }

    fn spawn_fighter(
        slot: usize,
        rig: FighterRig,
        spawn_origin: Vector,
        spawn_yaw: f32,
        rigid_body_set: &mut RigidBodySet,
        collider_set: &mut ColliderSet,
        impulse_joint_set: &mut ImpulseJointSet,
    ) -> FighterRuntime {
        let my_group = if slot == 0 {
            GROUP_FIGHTER_0
        } else {
            GROUP_FIGHTER_1
        };
        let opp_group = if slot == 0 {
            GROUP_FIGHTER_1
        } else {
            GROUP_FIGHTER_0
        };
        let collision_groups = InteractionGroups::new(
            my_group,
            GROUP_ARENA | opp_group | GROUP_DEBRIS,
            InteractionTestMode::And,
        );

        let spawn_rot = Rotation::from_rotation_y(spawn_yaw);
        let core_part_idx = rig.core_index();

        let mut parts = Vec::with_capacity(rig.parts.len());
        for (idx, p) in rig.parts.iter().enumerate() {
            let local_pos = Vector::new(p.initial_pos[0], p.initial_pos[1], p.initial_pos[2]);
            let world_pos = spawn_origin + (spawn_rot * local_pos);
            let pose = Pose::from_parts(world_pos, spawn_rot);

            let body = rigid_body_set.insert(
                RigidBodyBuilder::dynamic()
                    .pose(pose)
                    .linear_damping(0.32)
                    .angular_damping(0.75)
                    .can_sleep(false)
                    .build(),
            );
            let hx = p.half_extents[0].max(0.03);
            let hy = p.half_extents[1].max(0.03);
            let hz = p.half_extents[2].max(0.03);
            let collider_builder = match p.collider_shape {
                ColliderShape::Box => ColliderBuilder::cuboid(hx, hy, hz),
                ColliderShape::Cylinder => ColliderBuilder::cylinder(hy, hx.min(hz)),
                ColliderShape::Rocker => {
                    // Genuine curved 2-runner rocking-chair compound collider:
                    // raised seat/backrest box + 2 smooth curved runner arcs along x = ±rx!
                    let rx = hx * 0.72;
                    let r_tube = 0.026f32;
                    let mut shapes: Vec<(Pose, SharedShape)> = Vec::with_capacity(11);
                    // Upper body/seat raised above runners so flat box corners never touch the floor
                    let upper_hy = (hy - 0.08).max(0.05);
                    shapes.push((
                        Pose::translation(0.0, 0.08, 0.0),
                        SharedShape::cuboid(hx * 0.85, upper_hy, hz * 0.78),
                    ));
                    // 5-segment curved wooden rocker arc on left and right runners
                    let z_steps = [-0.88f32, -0.46, 0.0, 0.46, 0.88];
                    for &side in &[-1.0f32, 1.0] {
                        for &zf in &z_steps {
                            let z = zf * hz;
                            let lift = 0.085 * zf * zf;
                            let y = -hy + r_tube + lift;
                            shapes.push((
                                Pose::translation(side * rx, y, z),
                                SharedShape::ball(r_tube),
                            ));
                        }
                    }
                    ColliderBuilder::compound(shapes)
                }
            };
            let collider = collider_set.insert_with_parent(
                collider_builder
                    .mass(p.mass)
                    .friction((p.friction * 0.30).clamp(0.12, 0.20))
                    .restitution(p.restitution.max(0.28))
                    .collision_groups(collision_groups)
                    .active_events(ActiveEvents::empty())
                    .user_data(make_part_tag(slot, idx))
                    .build(),
                body,
                rigid_body_set,
            );
            parts.push(PartRuntime {
                spec_idx: idx,
                body,
                collider,
                hp: p.joint_hp,
                max_hp: p.joint_hp,
                broken: false,
            });
        }

        let mut joints = Vec::with_capacity(rig.joints.len());
        for (j_idx, j) in rig.joints.iter().enumerate() {
            let parent_idx = rig.part_index(&j.parent);
            let child_idx = rig.part_index(&j.child);
            let axis = Vector::new(j.axis[0], j.axis[1], j.axis[2]).normalize_or_zero();
            let pa = Vector::new(j.parent_anchor[0], j.parent_anchor[1], j.parent_anchor[2]);
            let ca = Vector::new(j.child_anchor[0], j.child_anchor[1], j.child_anchor[2]);

            let joint: GenericJoint = match j.kind {
                JointKind::Revolute => RevoluteJointBuilder::new(axis)
                    .local_anchor1(pa)
                    .local_anchor2(ca)
                    .limits([j.limits[0], j.limits[1]])
                    .motor_position(0.0, j.stiffness, j.damping)
                    .motor_max_force(j.max_force)
                    .build()
                    .into(),
                JointKind::Continuous => RevoluteJointBuilder::new(axis)
                    .local_anchor1(pa)
                    .local_anchor2(ca)
                    .motor_velocity(0.0, j.damping)
                    .motor_max_force(j.max_force)
                    .build()
                    .into(),
                JointKind::Prismatic => PrismaticJointBuilder::new(axis)
                    .local_anchor1(pa)
                    .local_anchor2(ca)
                    .limits([j.limits[0], j.limits[1]])
                    .motor_position(0.0, j.stiffness, j.damping)
                    .motor_max_force(j.max_force)
                    .build()
                    .into(),
                JointKind::Fixed => FixedJointBuilder::new()
                    .local_anchor1(pa)
                    .local_anchor2(ca)
                    .build()
                    .into(),
            };

            let handle =
                impulse_joint_set.insert(parts[parent_idx].body, parts[child_idx].body, joint, true);
            joints.push(JointRuntime {
                spec_idx: j_idx,
                handle,
                child_part_idx: child_idx,
                broken: false,
                current_target: 0.0,
            });
        }

        let max_core_hp = rig.core_hp;
        let morphology = rig.morphology_features();
        let num_feet = rig.foot_points.len().clamp(1, 4);
        let mut foot_points = [[0.0f32; 3]; 4];
        for (i, fp) in rig.foot_points.iter().take(4).enumerate() {
            foot_points[i] = *fp;
        }
        let core_half_max = rig.parts[core_part_idx]
            .half_extents
            .iter()
            .copied()
            .fold(0.1f32, f32::max);
        FighterRuntime {
            rig,
            core_part_idx,
            parts,
            joints,
            core_hp: max_core_hp,
            max_core_hp,
            damage_dealt: 0.0,
            hits_landed: 0,
            parts_broken_off_opp: 0,
            aggression_score: 0.0,
            smoothed_action: [0.0; ACTION_DIM],
            prev_action: [0.0; ACTION_DIM],
            foot_grounded: [true; 4],
            foot_points,
            num_feet,
            core_half_max,
            morphology,
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    pub fn step_aftermath_substep(&mut self) {
        self.physics_pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.soft_body_set,
            &mut self.ccd_solver,
            &(),
            &(),
        );
    }

    pub fn result(&self) -> Option<&MatchResult> {
        self.result.as_ref()
    }

    pub fn observations(&self) -> [[f32; OBS_DIM]; 2] {
        [self.build_obs(0), self.build_obs(1)]
    }

    fn build_obs(&self, slot: usize) -> [f32; OBS_DIM] {
        let mut obs = [0.0f32; OBS_DIM];
        let opp_slot = 1 - slot;
        let me = &self.fighters[slot];
        let opp = &self.fighters[opp_slot];

        let my_core = &self.rigid_body_set[me.core_body()];
        let opp_core = &self.rigid_body_set[opp.core_body()];

        let my_pos = my_core.translation();
        let my_rot = *my_core.rotation();
        let inv_rot = my_rot.inverse();
        let my_lin = inv_rot * my_core.linvel();
        let my_ang = inv_rot * my_core.angvel();
        let my_up = my_rot * Vector::Y;

        // [0..10] Self core kinematics in ego frame
        obs[0] = (my_pos.y / 2.0).clamp(-2.0, 2.0);
        obs[1] = my_up.x;
        obs[2] = my_up.y;
        obs[3] = my_up.z;
        obs[4] = (my_lin.x / 5.0).clamp(-2.0, 2.0);
        obs[5] = (my_lin.y / 5.0).clamp(-2.0, 2.0);
        obs[6] = (my_lin.z / 5.0).clamp(-2.0, 2.0);
        obs[7] = (my_ang.x / 6.0).clamp(-2.0, 2.0);
        obs[8] = (my_ang.y / 6.0).clamp(-2.0, 2.0);
        obs[9] = (my_ang.z / 6.0).clamp(-2.0, 2.0);

        // [10..14] Arena awareness
        let arena_r = self.config.arena_radius;
        let center_world = Vector::new(-my_pos.x, 0.0, -my_pos.z);
        let dist_center = (my_pos.x * my_pos.x + my_pos.z * my_pos.z).sqrt();
        let center_local = inv_rot * center_world;
        let center_dir_norm = (center_local.x * center_local.x + center_local.z * center_local.z)
            .sqrt()
            .max(1e-4);
        obs[10] = (dist_center / arena_r).clamp(0.0, 1.5);
        obs[11] = center_local.x / center_dir_norm;
        obs[12] = center_local.z / center_dir_norm;
        obs[13] = ((arena_r - dist_center) / arena_r).clamp(-1.0, 1.0);

        // [14..24] Opponent relative kinematics
        let rel_pos = inv_rot * (opp_core.translation() - my_pos);
        let rel_vel = inv_rot * (opp_core.linvel() - my_core.linvel());
        let opp_fwd = *opp_core.rotation() * Vector::Z;
        let opp_fwd_local = inv_rot * opp_fwd;

        obs[14] = (rel_pos.x / arena_r).clamp(-2.0, 2.0);
        obs[15] = (rel_pos.y / 2.0).clamp(-2.0, 2.0);
        obs[16] = (rel_pos.z / arena_r).clamp(-2.0, 2.0);
        obs[17] = (rel_vel.x / 5.0).clamp(-2.0, 2.0);
        obs[18] = (rel_vel.y / 5.0).clamp(-2.0, 2.0);
        obs[19] = (rel_vel.z / 5.0).clamp(-2.0, 2.0);
        obs[20] = opp_fwd_local.x;
        obs[21] = opp_fwd_local.z;
        obs[22] = (opp.core_hp / opp.max_core_hp).clamp(0.0, 1.0);
        obs[23] = if opp.total_joints() > 0 {
            opp.intact_joints() as f32 / opp.total_joints() as f32
        } else {
            1.0
        };

        // [24..28] Self integrity & clock
        obs[24] = (me.core_hp / me.max_core_hp).clamp(0.0, 1.0);
        obs[25] = if me.total_joints() > 0 {
            me.intact_joints() as f32 / me.total_joints() as f32
        } else {
            1.0
        };
        obs[26] = (self.time_secs / self.config.max_duration_secs).clamp(0.0, 1.0);
        obs[27] = if self.time_secs >= self.config.sudden_death_secs {
            1.0
        } else {
            0.0
        };

        // [28..40] Up to 4 motorized mechanical joints (skip non-motorized Fixed structural welds)
        let mut motor_slot = 0usize;
        for j in &me.joints {
            if me.rig.joints[j.spec_idx].kind == JointKind::Fixed {
                continue;
            }
            if motor_slot >= MAX_JOINTS {
                break;
            }
            let base = 28 + motor_slot * 3;
            let child_body = &self.rigid_body_set[me.parts[j.child_part_idx].body];
            let child_vel = (child_body.linvel() - my_core.linvel()).length();
            obs[base] = j.current_target.clamp(-1.0, 1.0);
            obs[base + 1] = (child_vel / 6.0).clamp(0.0, 2.0);
            obs[base + 2] = if j.broken { 0.0 } else { 1.0 };
            motor_slot += 1;
        }

        // [40..44] 4 real foot-tip floor contact sensors
        for f_i in 0..4 {
            obs[40 + f_i] = if me.foot_grounded[f_i] { 1.0 } else { 0.0 };
        }

        // [44] Combat idle timer
        obs[44] = ((self.time_secs - self.last_combat_time) / 5.0).clamp(0.0, 1.5);

        // [45..50] Continuous physical morphology (mass, height, width, depth, joint kind)
        // Generalizes seamlessly across all 15+ fighters without sparse one-hot bloat
        obs[45..50].copy_from_slice(&me.morphology);

        // [50..56] Arena wall/gap awareness, cliff time, and opponent posture
        let my_vel_w = my_core.linvel();
        let radial_out = if dist_center > 1e-4 {
            Vector::new(my_pos.x / dist_center, 0.0, my_pos.z / dist_center)
        } else {
            Vector::ZERO
        };
        let outward_speed = my_vel_w.x * radial_out.x + my_vel_w.z * radial_out.z;
        let look_x = my_pos.x + my_vel_w.x * 0.7;
        let look_z = my_pos.z + my_vel_w.z * 0.7;
        let cliff_time = ((arena_r - dist_center).max(0.0) / outward_speed.max(0.30)).clamp(0.0, 3.0) / 3.0;

        let opp_pos = opp_core.translation();
        let opp_dist_c = (opp_pos.x * opp_pos.x + opp_pos.z * opp_pos.z).sqrt();
        let opp_up_y = (*opp_core.rotation() * Vector::Y).y;

        obs[50] = gap_openness(my_pos.x, my_pos.z);
        obs[51] = gap_openness(look_x, look_z);
        obs[52] = (outward_speed / 4.0).clamp(-1.5, 1.5);
        obs[53] = cliff_time;
        obs[54] = opp_up_y;
        obs[55] = gap_openness(opp_pos.x, opp_pos.z) * (opp_dist_c / arena_r).clamp(0.0, 1.0);

        obs
    }

    pub fn begin_action_step(&mut self, raw_actions: [[f32; ACTION_DIM]; 2]) -> [[f32; ACTION_DIM]; 2] {
        let mut actions = [[0.0f32; ACTION_DIM]; 2];
        for slot in 0..2 {
            for k in 0..ACTION_DIM {
                let target = raw_actions[slot][k].clamp(-1.0, 1.0);
                let prev = self.fighters[slot].smoothed_action[k];
                let smoothed = prev + 0.52 * (target - prev);
                self.fighters[slot].smoothed_action[k] = smoothed;
                actions[slot][k] = smoothed;
            }
        }
        self.apply_real_joint_motors(actions);
        actions
    }

    pub fn step_one_substep(&mut self, actions: [[f32; ACTION_DIM]; 2]) {
        if self.done {
            return;
        }
        self.step_physics_substep(actions);
    }

    pub fn finish_action_step(&mut self, actions: [[f32; ACTION_DIM]; 2]) {
        self.fighters[0].prev_action = actions[0];
        self.fighters[1].prev_action = actions[1];
    }

    pub fn step(&mut self, raw_actions: [[f32; ACTION_DIM]; 2]) -> StepOutput {
        if self.done {
            return StepOutput {
                obs: self.observations(),
                rewards: [0.0, 0.0],
                done: true,
                result: self.result.clone(),
            };
        }

        let prev_hp = [self.fighters[0].core_hp, self.fighters[1].core_hp];
        let prev_broken = [
            self.fighters[0].parts_broken_off_opp,
            self.fighters[1].parts_broken_off_opp,
        ];
        let prev_dmg_dealt = [self.fighters[0].damage_dealt, self.fighters[1].damage_dealt];

        let actions = self.begin_action_step(raw_actions);

        for _ in 0..SUBSTEPS_PER_ACTION {
            self.step_physics_substep(actions);
            if self.done {
                break;
            }
        }

        let rewards = self.compute_rewards(actions, prev_hp, prev_dmg_dealt, prev_broken);
        self.fighters[0].prev_action = actions[0];
        self.fighters[1].prev_action = actions[1];

        StepOutput {
            obs: self.observations(),
            rewards,
            done: self.done,
            result: self.result.clone(),
        }
    }

    fn apply_real_joint_motors(&mut self, actions: [[f32; ACTION_DIM]; 2]) {
        for slot in 0..2 {
            let fighter = &mut self.fighters[slot];
            let mut motor_slot = 0usize;
            for joint_rt in &mut fighter.joints {
                let spec = &fighter.rig.joints[joint_rt.spec_idx];
                if spec.kind == JointKind::Fixed {
                    continue;
                }
                if motor_slot >= MAX_JOINTS {
                    break;
                }
                let cmd_idx = motor_slot;
                motor_slot += 1;
                if joint_rt.broken {
                    continue;
                }
                let cmd = actions[slot][cmd_idx].clamp(-1.0, 1.0);
                joint_rt.current_target = cmd;
                if let Some(joint) = self.impulse_joint_set.get_mut(joint_rt.handle, true) {
                    match spec.kind {
                        JointKind::Revolute => {
                            let target = 0.5 * (spec.limits[0] + spec.limits[1])
                                + 0.5 * (spec.limits[1] - spec.limits[0]) * cmd;
                            joint.data.set_motor_position(
                                JointAxis::AngX,
                                target,
                                spec.stiffness,
                                spec.damping,
                            );
                        }
                        JointKind::Continuous => {
                            joint.data.set_motor_velocity(
                                JointAxis::AngX,
                                cmd * spec.max_speed,
                                spec.damping,
                            );
                        }
                        JointKind::Prismatic => {
                            let target = 0.5 * (spec.limits[0] + spec.limits[1])
                                + 0.5 * (spec.limits[1] - spec.limits[0]) * cmd;
                            joint.data.set_motor_position(
                                JointAxis::LinX,
                                target,
                                spec.stiffness,
                                spec.damping,
                            );
                        }
                        JointKind::Fixed => {}
                    }
                }
            }
        }
    }

    fn step_physics_substep(&mut self, actions: [[f32; ACTION_DIM]; 2]) {
        self.tick += 1;
        self.time_secs = self.tick as f32 * PHYSICS_DT;

        let _sudden_death = self.time_secs >= self.config.sudden_death_secs;
        self.turntable_angle = 0.0;

        let arena_r = self.config.arena_radius;

        // Pure physical foot-tip impulses: horizontal traction + 4 independent vertical foot pushes
        // NO artificial upright gyro stabilizer, NO artificial jump cooldown!
        for slot in 0..2 {
            let core_handle = self.fighters[slot].core_body();
            let core_spec = &self.fighters[slot].rig.parts[self.fighters[slot].core_part_idx];
            let core_mass = core_spec.mass;
            let total_mass: f32 = self.fighters[slot]
                .rig
                .parts
                .iter()
                .zip(self.fighters[slot].parts.iter())
                .filter(|(_, rt)| !rt.broken)
                .map(|(spec, _)| spec.mass)
                .sum::<f32>()
                .max(core_mass);
            let core_half_max = self.fighters[slot].core_half_max;
            let foot_points = self.fighters[slot].foot_points;
            let num_feet = self.fighters[slot].num_feet;

            let (core_pos, core_rot, cur_vel, cur_ang) = {
                let b = &self.rigid_body_set[core_handle];
                (b.translation(), *b.rotation(), b.linvel(), b.angvel())
            };

            let my_up = core_rot * Vector::Y;
            let is_upright = my_up.y > 0.62;

            let mut grounded_flags = [false; 4];
            let mut world_feet = [Vector::ZERO; 4];
            let mut grounded_count = 0usize;

            for (fi, fp) in foot_points.iter().take(num_feet).enumerate() {
                let local_fp = Vector::new(fp[0], fp[1], fp[2]);
                let wp = core_pos + (core_rot * local_fp);
                world_feet[fi] = wp;
                let r2 = wp.x * wp.x + wp.z * wp.z;
                if is_upright && r2 <= (arena_r + 0.08).powi(2) && wp.y <= 0.14 && wp.y >= -0.15 {
                    grounded_flags[fi] = true;
                    grounded_count += 1;
                }
            }
            self.fighters[slot].foot_grounded = grounded_flags;

            let fwd_cmd = actions[slot][MAX_JOINTS].clamp(-1.0, 1.0);
            let yaw_cmd = actions[slot][MAX_JOINTS + 1].clamp(-1.0, 1.0);

            if let Some(body) = self.rigid_body_set.get_mut(core_handle) {
                let r_center = (core_pos.x * core_pos.x + core_pos.z * core_pos.z).sqrt();
                if is_upright && grounded_count > 0 {
                    let contact_frac = grounded_count as f32 / num_feet as f32;
                    let mut fwd = core_rot * Vector::Z;
                    fwd.y = 0.0;
                    let fwd = if fwd.length_squared() > 1e-4 {
                        fwd.normalize()
                    } else {
                        Vector::Z
                    };
                    let right = Vector::new(-fwd.z, 0.0, fwd.x);

                    // Weighty, readable furniture speeds (1.45..2.35 m/s) scaled cleanly by 1/sqrt(m)
                    let max_speed = (8.2 / total_mass.sqrt()).clamp(1.45, 2.35);
                    let cur_fwd = cur_vel.x * fwd.x + cur_vel.z * fwd.z;
                    let desired_fwd = fwd_cmd * max_speed;
                    let dv = desired_fwd - cur_fwd;
                    let is_braking = cur_fwd * dv < 0.0;
                    let max_drive_force = (105.0 + 4.4 * core_mass) * if is_braking { 1.65 } else { 1.0 };
                    let req_force = (dv * 9.5 * total_mass).clamp(-max_drive_force, max_drive_force);
                    let thrust = fwd * (req_force * PHYSICS_DT * (0.35 + 0.65 * contact_frac));

                    body.apply_impulse(thrust, true);

                    // Independent per-foot vertical impulses ONLY at feet/runners touching the floor!
                    // For 2-runner curved rocking chairs, actions[8..10] also rock forward/backward along the curved runners.
                    let max_leg_force = (95.0 + 3.2 * core_mass) * (4.0 / num_feet as f32).min(2.0);
                    for fi in 0..num_feet {
                        if !grounded_flags[fi] {
                            continue;
                        }
                        let leg_push = actions[slot][MAX_JOINTS + 2 + fi].clamp(0.0, 1.0);
                        if leg_push > 0.01 {
                            let lift = Vector::new(0.0, leg_push * max_leg_force * PHYSICS_DT, 0.0);
                            body.apply_impulse_at_point(lift, world_feet[fi], true);
                        }
                    }
                    if num_feet == 2 {
                        let rock_cmd = (actions[slot][MAX_JOINTS + 4] - actions[slot][MAX_JOINTS + 5])
                            .clamp(-1.0, 1.0);
                        let pitch_axis = core_rot * Vector::X;
                        body.apply_torque_impulse(
                            pitch_axis * (rock_cmd * core_mass * 1.45 * contact_frac * PHYSICS_DT),
                            true,
                        );
                    }

                    // Lateral foot traction grip prevents sideways ice-skating off the platform
                    let lat_speed = cur_vel.x * right.x + cur_vel.z * right.z;
                    body.apply_impulse(
                        right * (-lat_speed * 5.2 * total_mass * PHYSICS_DT * contact_frac),
                        true,
                    );

                    // Deliberate, weighty foot-pivot yaw torque
                    let max_yaw_speed = (16.0 / total_mass.sqrt()).clamp(2.1, 4.2);
                    let desired_yaw = yaw_cmd * max_yaw_speed * (0.40 + 0.60 * contact_frac);
                    let max_yaw_torque = 26.0 + 1.0 * core_mass;
                    let yaw_torque = ((desired_yaw - cur_ang.y) * 4.2 * total_mass * contact_frac)
                        .clamp(-max_yaw_torque, max_yaw_torque);
                    body.apply_torque_impulse(Vector::new(0.0, yaw_torque, 0.0) * PHYSICS_DT, true);
                } else if r_center <= arena_r + 0.1
                    && core_pos.y <= core_half_max + 0.18
                    && core_pos.y > -0.25
                {
                    // Tipped over on floor: ZERO horizontal sliding drive!
                    // Scrapes to a stop while slowly trying to heave back upright (real punish window).
                    let horiz_vel = Vector::new(cur_vel.x, 0.0, cur_vel.z);
                    body.apply_impulse(-horiz_vel * (total_mass * 2.4 * PHYSICS_DT), true);

                    let tilt_axis = my_up.cross(Vector::Y);
                    let struggle = tilt_axis * (total_mass * 3.4)
                        - Vector::new(cur_ang.x, 0.0, cur_ang.z) * (total_mass * 0.85);
                    body.apply_torque_impulse(
                        Vector::new(struggle.x, yaw_cmd * core_mass * 0.45, struggle.z) * PHYSICS_DT,
                        true,
                    );
                }
            }
        }

        for slot in 0..2 {
            self.pre_kin[slot].clear();
            for p in &self.fighters[slot].parts {
                let b = &self.rigid_body_set[p.body];
                self.pre_kin[slot].push((b.translation(), b.linvel(), b.angvel()));
            }
        }

        self.physics_pipeline.step(
            self.gravity,
            &self.integration_parameters,
            &mut self.island_manager,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_body_set,
            &mut self.collider_set,
            &mut self.impulse_joint_set,
            &mut self.multibody_joint_set,
            &mut self.soft_body_set,
            &mut self.ccd_solver,
            &(),
            &(),
        );

        self.process_combat_contacts();
        self.check_win_conditions();
    }

    fn process_combat_contacts(&mut self) {
        let now = self.time_secs;

        struct PendingHit {
            attacker: usize,
            defender: usize,
            defender_part_idx: usize,
            from_moving_part: bool,
            damage: f32,
            world_pos: [f32; 3],
            intensity: f32,
            pop_dir: Vector,
        }

        let mut best_hit: [Option<PendingHit>; 2] = [None, None];

        for pair in self.narrow_phase.contact_pairs() {
            if !pair.has_any_active_contact() {
                continue;
            }
            let (Some(c1), Some(c2)) = (
                self.collider_set.get(pair.collider1),
                self.collider_set.get(pair.collider2),
            ) else {
                continue;
            };
            let t1 = c1.user_data;
            let t2 = c2.user_data;
            if t1 == TAG_ARENA || t2 == TAG_ARENA {
                continue;
            }

            let (Some((s1, p1_idx)), Some((s2, p2_idx))) =
                (decode_part_tag(t1), decode_part_tag(t2))
            else {
                continue;
            };
            if s1 == s2 {
                continue;
            }

            let impulse = pair.total_impulse_magnitude();
            if impulse >= 2.5 {
                self.last_hit_by_opp_time[s1] = now;
                self.last_hit_by_opp_time[s2] = now;
            }
            if self.next_hit_time > now || impulse < 4.5 {
                continue;
            }

            let mut contact_pt = Vector::ZERO;
            let mut normal = Vector::ZERO;
            let mut found = false;
            for manifold in pair.manifolds() {
                if let Some(cp) = manifold.find_deepest_contact() {
                    let p1 = c1.position().transform_point(cp.local_p1);
                    let p2 = c2.position().transform_point(cp.local_p2);
                    contact_pt = (p1 + p2) * 0.5;
                    normal = manifold.data.normal;
                    found = true;
                    break;
                }
            }
            if !found {
                continue;
            }

            let (Some(b1_h), Some(b2_h)) = (c1.parent(), c2.parent()) else {
                continue;
            };
            let b1 = &self.rigid_body_set[b1_h];
            let b2 = &self.rigid_body_set[b2_h];

            let center_diff = b2.translation() - b1.translation();
            let mut n_1to2 = if normal.length_squared() > 1e-4 {
                normal.normalize()
            } else {
                center_diff.normalize_or_zero()
            };
            if center_diff.dot(n_1to2) < 0.0 {
                n_1to2 = -n_1to2;
            }

            let (pos1, lin1, ang1) = self.pre_kin[s1][p1_idx];
            let (pos2, lin2, ang2) = self.pre_kin[s2][p2_idx];
            let v1_pt = lin1 + ang1.cross(contact_pt - pos1);
            let v2_pt = lin2 + ang2.cross(contact_pt - pos2);

            let closing_speed = (v1_pt - v2_pt).dot(n_1to2);
            if closing_speed < 0.85 {
                continue;
            }

            let p1_spec = &self.fighters[s1].rig.parts[p1_idx];
            let p2_spec = &self.fighters[s2].rig.parts[p2_idx];
            let p1_broken = self.fighters[s1].parts[p1_idx].broken;
            let p2_broken = self.fighters[s2].parts[p2_idx].broken;
            let p1_motorized = self.fighters[s1].joints.iter().any(|j| {
                j.child_part_idx == p1_idx
                    && !j.broken
                    && self.fighters[s1].rig.joints[j.spec_idx].kind != JointKind::Fixed
            });
            let p2_motorized = self.fighters[s2].joints.iter().any(|j| {
                j.child_part_idx == p2_idx
                    && !j.broken
                    && self.fighters[s2].rig.joints[j.spec_idx].kind != JointKind::Fixed
            });
            let p1_brace = if p1_motorized {
                1.85
            } else if !p1_spec.is_core && !p1_broken {
                1.40
            } else {
                1.0
            };
            let p2_brace = if p2_motorized {
                1.85
            } else if !p2_spec.is_core && !p2_broken {
                1.40
            } else {
                1.0
            };

            let e_kin = 0.5 * impulse * closing_speed;
            let base_dmg_1 = ((e_kin * p1_brace - 2.0) * 0.64).clamp(0.0, 29.0);
            let base_dmg_2 = ((e_kin * p2_brace - 2.0) * 0.64).clamp(0.0, 29.0);

            let v1_into = v1_pt.dot(n_1to2).max(0.0);
            let v2_into = (-v2_pt.dot(n_1to2)).max(0.0);
            let dom1 = v1_into * p1_spec.weapon_mult * (if p1_motorized { 1.55 } else { 1.0 });
            let dom2 = v2_into * p2_spec.weapon_mult * (if p2_motorized { 1.55 } else { 1.0 });

            let def2_core = &self.rigid_body_set[self.fighters[s2].core_body()];
            let def1_core = &self.rigid_body_set[self.fighters[s1].core_body()];
            let ang_mult_on_2 = directional_damage_mult(def2_core.translation(), *def2_core.rotation(), contact_pt);
            let ang_mult_on_1 = directional_damage_mult(def1_core.translation(), *def1_core.rotation(), contact_pt);

            let wp = [contact_pt.x, contact_pt.y, contact_pt.z];
            let intensity = (e_kin / 30.0).clamp(0.3, 1.5);

            let (dmg_to_2, dmg_to_1) = if dom1 > dom2 * 1.15 {
                ((base_dmg_1 * p1_spec.weapon_mult * ang_mult_on_2).clamp(0.0, 36.0), 0.0)
            } else if dom2 > dom1 * 1.15 {
                (0.0, (base_dmg_2 * p2_spec.weapon_mult * ang_mult_on_1).clamp(0.0, 36.0))
            } else {
                (
                    (base_dmg_1 * p1_spec.weapon_mult * ang_mult_on_2 * 0.35).clamp(0.0, 12.0),
                    (base_dmg_2 * p2_spec.weapon_mult * ang_mult_on_1 * 0.35).clamp(0.0, 12.0),
                )
            };

            if dmg_to_2 >= 2.0 && best_hit[s1].as_ref().is_none_or(|h| dmg_to_2 > h.damage) {
                let d = (b2.translation() - b1.translation()).normalize_or_zero();
                best_hit[s1] = Some(PendingHit {
                    attacker: s1,
                    defender: s2,
                    defender_part_idx: p2_idx,
                    from_moving_part: p1_motorized,
                    damage: dmg_to_2,
                    world_pos: wp,
                    intensity,
                    pop_dir: if d.length_squared() > 1e-4 { d } else { Vector::Y },
                });
            }
            if dmg_to_1 >= 2.0 && best_hit[s2].as_ref().is_none_or(|h| dmg_to_1 > h.damage) {
                let d = (b1.translation() - b2.translation()).normalize_or_zero();
                best_hit[s2] = Some(PendingHit {
                    attacker: s2,
                    defender: s1,
                    defender_part_idx: p1_idx,
                    from_moving_part: p2_motorized,
                    damage: dmg_to_1,
                    world_pos: wp,
                    intensity,
                    pop_dir: if d.length_squared() > 1e-4 { d } else { Vector::Y },
                });
            }
        }

        let mut any_hit = false;
        for hit in best_hit.into_iter().flatten() {
            any_hit = true;
            self.apply_fighter_damage(
                hit.attacker,
                hit.defender,
                hit.defender_part_idx,
                hit.from_moving_part,
                hit.damage,
                hit.world_pos,
                hit.intensity,
                hit.pop_dir,
            );
        }
        if any_hit {
            self.next_hit_time = now + 0.26;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_fighter_damage(
        &mut self,
        attacker: usize,
        defender: usize,
        part_idx: usize,
        from_moving_part: bool,
        damage: f32,
        world_pos: [f32; 3],
        intensity: f32,
        pop_dir: Vector,
    ) {
        if self.fighters[defender].parts[part_idx].broken {
            return;
        }
        let is_core = self.fighters[defender].rig.parts[part_idx].is_core;

        self.fighters[attacker].damage_dealt += damage;
        self.fighters[attacker].hits_landed += 1;
        self.last_combat_time = self.time_secs;
        self.last_hit_by_opp_time[defender] = self.time_secs;

        let core_dmg = if is_core { damage } else { damage * 0.80 };
        self.fighters[defender].core_hp = (self.fighters[defender].core_hp - core_dmg).max(0.0);

        if self.config.record_events {
            let part_name = self.fighters[defender].rig.parts[part_idx].id.clone();
            self.pending_sparks.push(SparkEvent {
                pos: world_pos,
                intensity,
                is_break: false,
            });
            self.push_event(CombatEvent::Impact {
                time: self.time_secs,
                attacker,
                defender,
                part_name,
                damage,
                world_pos,
                intensity,
            });
        }

        // Clean Newtonian knockback: real moving mechanical parts (doors/drawers/swivel) deliver heavy impulse at impact point!
        if damage >= 3.0 {
            let def_core = self.fighters[defender].core_body();
            let atk_core = self.fighters[attacker].core_body();
            let dir = Vector::new(pop_dir.x, if from_moving_part { 0.22 } else { 0.14 }, pop_dir.z)
                .normalize_or_zero();
            let kb_mult = if from_moving_part { 3.45 } else { 2.05 };
            if let Some(b) = self.rigid_body_set.get_mut(def_core) {
                let pt = Vector::new(world_pos[0], world_pos[1], world_pos[2]);
                b.apply_impulse_at_point(dir * (damage * kb_mult), pt, true);
            }
            if let Some(a) = self.rigid_body_set.get_mut(atk_core) {
                a.apply_impulse(-dir * (damage * 0.45), true);
            }
        }

        // Breakable structural parts (shelves, boards, rails, doors, drawers, backrests) snap off under damage!
        let mut target_break_idx: Option<(usize, f32)> = None;
        if !is_core {
            target_break_idx = Some((part_idx, damage * 1.85));
        } else if damage >= 7.0 {
            // Cascade structural shock from core impact into the nearest intact breakable part!
            let hit_v = Vector::new(world_pos[0], world_pos[1], world_pos[2]);
            let mut best: Option<(usize, f32)> = None;
            for (idx, prt) in self.fighters[defender].parts.iter().enumerate() {
                if prt.broken || self.fighters[defender].rig.parts[prt.spec_idx].is_core {
                    continue;
                }
                let d2 = (self.rigid_body_set[prt.body].translation() - hit_v).length_squared();
                if best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                    best = Some((idx, d2));
                }
            }
            if let Some((idx, _)) = best {
                target_break_idx = Some((idx, damage * 0.78));
            }
        }

        if let Some((b_idx, part_dmg)) = target_break_idx {
            let broken_now = {
                let part = &mut self.fighters[defender].parts[b_idx];
                part.hp = (part.hp - part_dmg).max(0.0);
                part.hp <= 0.0 && !part.broken
            };
            if broken_now {
                self.detach_fighter_part(attacker, defender, b_idx, world_pos, pop_dir);
            }
        }

        // On fatal KO blow, pop off up to 2 remaining structural pieces for dramatic slow-mo destruction!
        if self.fighters[defender].core_hp <= 0.0 {
            let mut extra = 0usize;
            for b_idx in 0..self.fighters[defender].parts.len() {
                if extra >= 2 {
                    break;
                }
                if !self.fighters[defender].parts[b_idx].broken
                    && !self.fighters[defender].rig.parts[b_idx].is_core
                {
                    let p_pos = self.rigid_body_set[self.fighters[defender].parts[b_idx].body]
                        .translation();
                    self.detach_fighter_part(
                        attacker,
                        defender,
                        b_idx,
                        [p_pos.x, p_pos.y, p_pos.z],
                        pop_dir,
                    );
                    extra += 1;
                }
            }
        }
    }

    fn detach_fighter_part(
        &mut self,
        attacker: usize,
        defender: usize,
        b_idx: usize,
        world_pos: [f32; 3],
        pop_dir: Vector,
    ) {
        let (part_body, part_collider) = {
            let part = &mut self.fighters[defender].parts[b_idx];
            part.broken = true;
            part.hp = 0.0;
            (part.body, part.collider)
        };

        if let Some(j_rt) = self.fighters[defender]
            .joints
            .iter_mut()
            .find(|j| j.child_part_idx == b_idx && !j.broken)
        {
            j_rt.broken = true;
            self.impulse_joint_set.remove(j_rt.handle, true);
        }

        if let Some(col) = self.collider_set.get_mut(part_collider) {
            col.set_collision_groups(InteractionGroups::new(
                GROUP_DEBRIS,
                Group::ALL,
                InteractionTestMode::And,
            ));
        }
        if let Some(body) = self.rigid_body_set.get_mut(part_body) {
            let pop = (pop_dir + Vector::new(0.0, 0.72, 0.0)).normalize_or_zero() * 5.8;
            body.apply_impulse(pop, true);
            body.apply_torque_impulse(Vector::new(1.4, 2.2, -1.1), true);
        }

        self.fighters[defender].core_hp = (self.fighters[defender].core_hp - 6.0).max(0.0);
        self.fighters[attacker].parts_broken_off_opp += 1;
        self.fighters[attacker].damage_dealt += 6.0;

        if self.config.record_events {
            self.pending_sparks.push(SparkEvent {
                pos: world_pos,
                intensity: 1.5,
                is_break: true,
            });
            self.push_event(CombatEvent::PartBroken {
                time: self.time_secs,
                victim: defender,
                part_name: self.fighters[defender].rig.parts[b_idx].id.clone(),
                world_pos,
            });
        }
    }

    fn check_win_conditions(&mut self) {
        if self.done {
            return;
        }
        let y0 = self.rigid_body_set[self.fighters[0].core_body()].translation().y;
        let y1 = self.rigid_body_set[self.fighters[1].core_body()].translation().y;

        let out0 = y0 < -1.30;
        let out1 = y1 < -1.30;
        if out0 || out1 {
            if out0 {
                self.push_event(CombatEvent::RingOut {
                    time: self.time_secs,
                    victim: 0,
                });
            }
            if out1 {
                self.push_event(CombatEvent::RingOut {
                    time: self.time_secs,
                    victim: 1,
                });
            }
            let winner = match (out0, out1) {
                (true, false) => {
                    if self.time_secs - self.last_hit_by_opp_time[0] > 2.2 {
                        self.self_ringout_victim = Some(0);
                    }
                    Some(1)
                }
                (false, true) => {
                    if self.time_secs - self.last_hit_by_opp_time[1] > 2.2 {
                        self.self_ringout_victim = Some(1);
                    }
                    Some(0)
                }
                _ => None,
            };
            self.finish_match(winner, WinReason::RingOut);
            return;
        }

        let dead0 = self.fighters[0].core_hp <= 0.0;
        let dead1 = self.fighters[1].core_hp <= 0.0;
        if dead0 || dead1 {
            let winner = match (dead0, dead1) {
                (true, false) => Some(1),
                (false, true) => Some(0),
                _ => None,
            };
            self.finish_match(winner, WinReason::Destruction);
            return;
        }

        if self.time_secs >= self.config.max_duration_secs {
            self.finish_match(None, WinReason::Draw);
        }
    }

    fn finish_match(&mut self, winner: Option<usize>, reason: WinReason) {
        self.done = true;
        let result = MatchResult {
            match_id: self.config.match_id,
            seed: self.config.seed,
            winner,
            reason,
            duration_secs: self.time_secs,
            telemetry: [self.fighters[0].telemetry(), self.fighters[1].telemetry()],
        };
        self.push_event(CombatEvent::MatchEnd {
            result: result.clone(),
        });
        self.result = Some(result);
    }

    fn compute_rewards(
        &mut self,
        actions: [[f32; ACTION_DIM]; 2],
        _prev_hp: [f32; 2],
        prev_dmg_dealt: [f32; 2],
        prev_broken: [u32; 2],
    ) -> [f32; 2] {
        let p0 = self.rigid_body_set[self.fighters[0].core_body()].translation();
        let p1 = self.rigid_body_set[self.fighters[1].core_body()].translation();
        let v0 = self.rigid_body_set[self.fighters[0].core_body()].linvel();
        let v1 = self.rigid_body_set[self.fighters[1].core_body()].linvel();
        let rot0 = *self.rigid_body_set[self.fighters[0].core_body()].rotation();
        let rot1 = *self.rigid_body_set[self.fighters[1].core_body()].rotation();

        let d_vec = p1 - p0;
        let dist = (d_vec.x * d_vec.x + d_vec.z * d_vec.z).sqrt().max(1e-4);
        let dir01 = Vector::new(d_vec.x / dist, 0.0, d_vec.z / dist);

        let c_dist = [
            (p0.x * p0.x + p0.z * p0.z).sqrt(),
            (p1.x * p1.x + p1.z * p1.z).sqrt(),
        ];

        let dmg_delta = [
            self.fighters[0].damage_dealt - prev_dmg_dealt[0],
            self.fighters[1].damage_dealt - prev_dmg_dealt[1],
        ];
        let brk_delta = [
            (self.fighters[0].parts_broken_off_opp - prev_broken[0]) as f32,
            (self.fighters[1].parts_broken_off_opp - prev_broken[1]) as f32,
        ];

        let arena_r = self.config.arena_radius;
        let idle_secs = (self.time_secs - self.last_combat_time).max(0.0);
        let dist_closed = (self.prev_dist_between - dist).clamp(-0.5, 0.5);
        let mut rewards = [0.0f32; 2];

        for slot in 0..2 {
            let opp = 1 - slot;
            let my_vel = if slot == 0 { v0 } else { v1 };
            let my_rot = if slot == 0 { rot0 } else { rot1 };
            let to_opp = if slot == 0 { dir01 } else { -dir01 };

            let r_dmg = 0.18 * dmg_delta[slot] - 0.07 * dmg_delta[opp];
            let r_brk = 3.5 * brk_delta[slot] - 1.5 * brk_delta[opp];

            let approach_speed = (my_vel.x * to_opp.x + my_vel.z * to_opp.z).clamp(-1.5, 4.2);
            // Encourage closing when far apart, but NEVER punish backing up in mid-range (1.0..2.1m) to wind up a kinetic ram!
            let r_close = if dist > 2.1 {
                0.28 * dist_closed + 0.035 * approach_speed
            } else {
                0.0
            };

            let mut my_fwd = my_rot * Vector::Z;
            my_fwd.y = 0.0;
            let facing = if my_fwd.length_squared() > 1e-4 {
                my_fwd.normalize().dot(to_opp)
            } else {
                0.0
            };
            let r_face = 0.015 * facing;

            // Escalating anti-stall penalty breaks nose-to-nose hugging and rewards active repositioning / re-ramming
            let r_stall = if idle_secs > 1.8 {
                -0.06 * (idle_secs - 1.8).min(3.5)
            } else if dist > 2.1 && approach_speed < 0.45 {
                -0.025
            } else {
                0.0
            };

            if approach_speed > 0.35 || dist < 1.45 {
                self.fighters[slot].aggression_score +=
                    ACTION_DT * (0.6 + approach_speed.max(0.0));
            }

            let opp_edge_delta = c_dist[opp] - self.prev_opp_center_dist[slot];
            let r_push = if dist < 2.2 {
                0.42 * opp_edge_delta
            } else {
                0.0
            };

            // Strong cliff-edge survival awareness: punish charging outward toward an open drop-off gap
            let my_pos = if slot == 0 { p0 } else { p1 };
            let r_norm = c_dist[slot] / arena_r;
            let r_center = -0.045 * r_norm.powi(4);
            let radial_out = if c_dist[slot] > 1e-4 {
                Vector::new(my_pos.x / c_dist[slot], 0.0, my_pos.z / c_dist[slot])
            } else {
                Vector::ZERO
            };
            let outward_vel = (my_vel.x * radial_out.x + my_vel.z * radial_out.z).max(0.0);
            let gap_here = gap_openness(my_pos.x, my_pos.z).max(0.0);
            let gap_ahead = gap_openness(my_pos.x + my_vel.x * 0.65, my_pos.z + my_vel.z * 0.65).max(0.0);
            let gap_danger = gap_here.max(gap_ahead);
            let edge_prox = ((r_norm - 0.62) / 0.38).clamp(0.0, 1.3);
            let r_cliff = -0.35 * outward_vel * gap_danger * edge_prox;

            // Natural fear of falling: only penalize when actually tipped over, never restrict dynamic leaning/hopping
            let my_up_y = (my_rot * Vector::Y).y;
            let r_upright = if my_up_y < 0.62 {
                -0.06 * (0.62 - my_up_y)
            } else {
                0.0
            };

            let mut action_diff_sq = 0.0f32;
            for k in 0..ACTION_DIM {
                let d = actions[slot][k] - self.fighters[slot].prev_action[k];
                action_diff_sq += d * d;
            }
            let r_smooth = -0.002 * (action_diff_sq / ACTION_DIM as f32);

            rewards[slot] = r_dmg
                + r_brk
                + r_close
                + r_face
                + r_stall
                + r_push
                + r_center
                + r_cliff
                + r_upright
                + r_smooth;
        }

        if let Some(res) = &self.result {
            let speed_bonus = 1.0
                + 0.35 * (1.0 - (res.duration_secs / self.config.max_duration_secs).clamp(0.0, 1.0));
            const LOSS_PENALTY: f32 = 20.0;
            match res.reason {
                WinReason::RingOut => {
                    if let Some(w) = res.winner {
                        let victim = 1 - w;
                        if self.self_ringout_victim == Some(victim) {
                            rewards[victim] -= 28.0;
                            rewards[w] += 3.0;
                        } else {
                            rewards[w] += 30.0 * speed_bonus;
                            rewards[victim] -= LOSS_PENALTY;
                        }
                    } else {
                        rewards[0] -= LOSS_PENALTY;
                        rewards[1] -= LOSS_PENALTY;
                    }
                }
                WinReason::Destruction | WinReason::Immobilized => {
                    if let Some(w) = res.winner {
                        rewards[w] += 30.0 * speed_bonus;
                        rewards[1 - w] -= LOSS_PENALTY;
                    } else {
                        rewards[0] -= LOSS_PENALTY;
                        rewards[1] -= LOSS_PENALTY;
                    }
                }
                WinReason::Draw | WinReason::JudgesDecision => {
                    rewards[0] -= LOSS_PENALTY;
                    rewards[1] -= LOSS_PENALTY;
                }
            }
        }

        self.prev_opp_center_dist = [c_dist[1], c_dist[0]];
        self.prev_dist_between = dist;
        rewards
    }

    fn push_event(&mut self, ev: CombatEvent) {
        if !self.config.record_events {
            return;
        }
        self.recent_events.push(ev);
        if self.recent_events.len() > 24 {
            self.recent_events.remove(0);
        }
    }

    pub fn snapshot(&mut self) -> ArenaSnapshot {
        let mut parts = Vec::with_capacity(12);
        for slot in 0..2 {
            let f = &self.fighters[slot];
            for p in &f.parts {
                let b = &self.rigid_body_set[p.body];
                let t = b.translation();
                let q = *b.rotation();
                let spec = &f.rig.parts[p.spec_idx];
                parts.push(PartTransform {
                    fighter_slot: slot,
                    part_index: p.spec_idx,
                    part_id: spec.id.clone(),
                    broken: p.broken,
                    hp_ratio: if spec.is_core {
                        (f.core_hp / f.max_core_hp).clamp(0.0, 1.0)
                    } else {
                        (p.hp / p.max_hp).clamp(0.0, 1.0)
                    },
                    pos: [t.x, t.y, t.z],
                    rot: [q.x, q.y, q.z, q.w],
                    half_extents: spec.half_extents,
                });
            }
        }

        ArenaSnapshot {
            tick: self.tick,
            time_secs: self.time_secs,
            max_duration_secs: self.config.max_duration_secs,
            sudden_death: self.time_secs >= self.config.sudden_death_secs,
            arena_radius: self.config.arena_radius,
            hazard_angle: self.turntable_angle,
            fighter_ids: self.config.fighter_ids.clone(),
            telemetry: [self.fighters[0].telemetry(), self.fighters[1].telemetry()],
            parts,
            sparks: std::mem::take(&mut self.pending_sparks),
            recent_events: self.recent_events.clone(),
            result: self.result.clone(),
        }
    }
}
