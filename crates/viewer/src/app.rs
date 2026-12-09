use std::sync::Arc;

use arena_core::{
    ACTION_DIM, ArenaSim, ArenaSnapshot, BuiltinRoster, CombatEvent, FighterTelemetry, JointKind,
    MatchConfig, MatchReplay, PHYSICS_DT, PolicyWeights, SUBSTEPS_PER_ACTION, WinReason,
};
use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin,
    Pos2, Rect, RichText, Sense, Shape, Stroke, Vec2,
};
use eframe::egui_wgpu;
use glam::Vec3;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(not(target_arch = "wasm32"))]
use egui_plot::{Line, Plot, PlotPoints};
#[cfg(not(target_arch = "wasm32"))]
use trainer::{PpoHyperparams, TrainingConfig, TrainingSession};

use crate::audio::{self, SavedSettings};
#[cfg(not(target_arch = "wasm32"))]
use crate::leaderboard::LeaderboardClient;
use crate::renderer::{
    ActiveDust, ActiveFlash, ActiveShockwave, ActiveSpark, ArenaGpuResources, ArenaPaintCallback,
    CameraOrbit,
};
use crate::tournament::TournamentState;
use crate::ui_icons::{IconKind, circle_icon_button, draw_fighter_emblem, draw_icon};
use crate::web_bridge::{self, WebCommand, WebFrameState, WebPopup, WebResult};

#[cfg(not(target_arch = "wasm32"))]
const EMBEDDED_CHAMPION_JSON: &str =
    include_str!("../../../assets/policies/universal_champion.json");
const FONT_SANS: &[u8] = include_bytes!("../../../assets/fonts/sans.ttf");
const FONT_MONO: &[u8] = include_bytes!("../../../assets/fonts/mono.ttf");

fn empty_snapshot() -> ArenaSnapshot {
    let empty_tel = || FighterTelemetry {
        fighter_id: String::new(),
        display_name: String::new(),
        core_hp: 120.0,
        max_core_hp: 120.0,
        parts_intact: 0,
        parts_total: 0,
        damage_dealt: 0.0,
        hits_landed: 0,
        parts_broken_off_opponent: 0,
        aggression_score: 0.0,
        judge_score: 0.0,
    };
    ArenaSnapshot {
        tick: 0,
        time_secs: 0.0,
        max_duration_secs: 32.0,
        sudden_death: false,
        arena_radius: 4.0,
        hazard_angle: 0.0,
        fighter_ids: [String::new(), String::new()],
        telemetry: [empty_tel(), empty_tel()],
        parts: Vec::new(),
        sparks: Vec::new(),
        recent_events: Vec::new(),
        result: None,
    }
}

const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    Color32::from_rgba_premultiplied(
        ((r as u16 * a as u16 + 127) / 255) as u8,
        ((g as u16 * a as u16 + 127) / 255) as u8,
        ((b as u16 * a as u16 + 127) / 255) as u8,
        a,
    )
}

const BG_DARK: Color32 = Color32::from_rgb(10, 12, 17);
const SURFACE_CARD: Color32 = rgba(19, 22, 30, 232);
const SURFACE_ELEVATED: Color32 = rgba(24, 28, 38, 244);
const SURFACE_CONTROL: Color32 = rgba(34, 39, 52, 224);
const SURFACE_HOVER: Color32 = rgba(48, 55, 72, 240);
const HAIRLINE: Color32 = rgba(255, 255, 255, 18);
const HAIRLINE_STRONG: Color32 = rgba(255, 255, 255, 40);
const INK_PRIMARY: Color32 = Color32::from_rgb(245, 247, 252);
const INK_SECONDARY: Color32 = Color32::from_rgb(158, 166, 182);
const INK_MUTED: Color32 = Color32::from_rgb(104, 112, 128);
const CORNER_A: Color32 = Color32::from_rgb(66, 152, 248);
const CORNER_A_SOFT: Color32 = rgba(66, 152, 248, 34);
const CORNER_B: Color32 = Color32::from_rgb(238, 86, 82);
const CORNER_B_SOFT: Color32 = rgba(238, 86, 82, 34);
const ACCENT_GOLD: Color32 = Color32::from_rgb(234, 186, 98);
const ACCENT_GOLD_SOFT: Color32 = rgba(234, 186, 98, 34);

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppScreen {
    Lobby,
    Arena,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LobbyTab {
    QuickMatch,
    Tournament,
    Rankings,
}

#[derive(Clone)]
struct FloatingPopup {
    world_pos: Vec3,
    text: String,
    color: Color32,
    size: f32,
    age: f32,
    max_age: f32,
}

pub struct TableRoyaleApp {
    roster: BuiltinRoster,
    #[cfg(not(target_arch = "wasm32"))]
    champion_policy: PolicyWeights,
    screen: AppScreen,
    lobby_tab: LobbyTab,
    picking_slot: usize,
    fighter_idx: [usize; 2],
    tournament: TournamentState,
    in_tournament_bout: Option<(usize, usize)>,

    match_seed: u64,
    stochastic_temp: f32,
    sim_speed: f32,
    muted: bool,

    #[cfg(not(target_arch = "wasm32"))]
    sim: ArenaSim,
    active_replay: Option<MatchReplay>,
    replay_time: f32,
    replay_aftermath_time: f32,
    replay_interp_alpha: f32,
    replay_next_event_idx: usize,
    replay_ko_triggered: bool,
    pending_glbs: Vec<(String, Vec<u8>)>,
    pending_banners: Vec<(String, Vec<u8>)>,
    prev_snapshot: Arc<ArenaSnapshot>,
    snapshot: Arc<ArenaSnapshot>,
    current_actions: [[f32; ACTION_DIM]; 2],
    substep_in_action: usize,
    sparks: Vec<ActiveSpark>,
    shockwaves: Vec<ActiveShockwave>,
    dust: Vec<ActiveDust>,
    flashes: Vec<ActiveFlash>,
    popups: Vec<FloatingPopup>,
    sim_rng: ChaCha8Rng,

    display_hp: [f32; 2],
    prev_part_pos: Vec<[f32; 3]>,
    prev_part_vel: Vec<[f32; 3]>,
    floor_hit_cd: f32,
    scrape_cd: f32,
    web_state_cd: f32,
    hitstop_timer: f32,
    ko_cutscene_timer: f32,
    ko_cutscene_duration: f32,
    ko_focus_pos: Vec3,
    ko_pre_cam_dist: f32,
    ko_pre_cam_pitch: f32,
    ko_flash_alpha: f32,
    shattered_slot: Option<usize>,
    crowd_excitement: f32,
    crowd_target: f32,
    match_recorded: bool,
    bout_advanced: bool,
    draw_rematch_timer: f32,

    paused: bool,
    accumulator: f32,
    app_time: f32,

    camera: CameraOrbit,
    camera_shake: f32,
    #[cfg(not(target_arch = "wasm32"))]
    leaderboard: LeaderboardClient,

    #[cfg(not(target_arch = "wasm32"))]
    show_trainer: bool,
    #[cfg(not(target_arch = "wasm32"))]
    trainer_session: Option<TrainingSession>,
    #[cfg(not(target_arch = "wasm32"))]
    train_num_envs: usize,
    #[cfg(not(target_arch = "wasm32"))]
    train_horizon: usize,
    #[cfg(not(target_arch = "wasm32"))]
    train_hp: PpoHyperparams,
    #[cfg(not(target_arch = "wasm32"))]
    train_target_idx: usize,
    #[cfg(not(target_arch = "wasm32"))]
    auto_sync_live_policy: bool,
}

impl TableRoyaleApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::configure_fonts_and_theme(&cc.egui_ctx);

        if let Some(render_state) = &cc.wgpu_render_state {
            let gpu_res = ArenaGpuResources::new(
                &render_state.device,
                &render_state.queue,
                render_state.target_format,
            );
            render_state
                .renderer
                .write()
                .callback_resources
                .insert(gpu_res);
        }

        let saved = audio::load_settings();
        audio::set_muted(saved.muted);

        let roster = BuiltinRoster::load();
        #[cfg(not(target_arch = "wasm32"))]
        let champion_policy = PolicyWeights::from_json(EMBEDDED_CHAMPION_JSON)
            .unwrap_or_else(|_| PolicyWeights::random_init("fallback", "universal", 1));

        let fighter_idx = [5, 7];
        let match_seed = saved.seed;
        #[cfg(not(target_arch = "wasm32"))]
        let mut sim = Self::create_sim(&roster, fighter_idx, match_seed);
        #[cfg(not(target_arch = "wasm32"))]
        let snapshot = Arc::new(sim.snapshot());
        #[cfg(target_arch = "wasm32")]
        let snapshot = Arc::new(empty_snapshot());

        let hp0 = snapshot.telemetry[0].core_hp;
        let hp1 = snapshot.telemetry[1].core_hp;
        let prev_part_pos: Vec<[f32; 3]> = snapshot.parts.iter().map(|p| p.pos).collect();
        let prev_part_vel = vec![[0.0; 3]; prev_part_pos.len()];
        let prev_snapshot = Arc::clone(&snapshot);

        let mut camera = CameraOrbit::default();
        camera.auto_orbit = saved.auto_orbit;

        web_bridge::notify_ready();

        Self {
            roster,
            #[cfg(not(target_arch = "wasm32"))]
            champion_policy,
            screen: AppScreen::Lobby,
            lobby_tab: LobbyTab::QuickMatch,
            picking_slot: 0,
            fighter_idx,
            tournament: TournamentState::default(),
            in_tournament_bout: None,
            match_seed,
            stochastic_temp: saved.variance.clamp(0.0, 0.35),
            sim_speed: saved.sim_speed.clamp(0.5, 2.0),
            muted: saved.muted,
            #[cfg(not(target_arch = "wasm32"))]
            sim,
            active_replay: None,
            replay_time: 0.0,
            replay_aftermath_time: 0.0,
            replay_interp_alpha: 1.0,
            replay_next_event_idx: 0,
            replay_ko_triggered: false,
            pending_glbs: Vec::new(),
            pending_banners: Vec::new(),
            prev_snapshot,
            snapshot,
            current_actions: [[0.0; ACTION_DIM]; 2],
            substep_in_action: 0,
            sparks: Vec::new(),
            shockwaves: Vec::new(),
            dust: Vec::new(),
            flashes: Vec::new(),
            popups: Vec::new(),
            sim_rng: ChaCha8Rng::seed_from_u64(match_seed ^ 0xA5A5_5A5A),
            display_hp: [hp0, hp1],
            prev_part_pos,
            prev_part_vel,
            floor_hit_cd: 0.0,
            scrape_cd: 0.0,
            web_state_cd: 0.0,
            hitstop_timer: 0.0,
            ko_cutscene_timer: 0.0,
            ko_cutscene_duration: 2.55,
            ko_focus_pos: Vec3::new(0.0, 0.45, 0.0),
            ko_pre_cam_dist: 7.2,
            ko_pre_cam_pitch: 0.44,
            ko_flash_alpha: 0.0,
            shattered_slot: None,
            crowd_excitement: 0.10,
            crowd_target: 0.10,
            match_recorded: false,
            bout_advanced: false,
            draw_rematch_timer: 0.0,
            paused: false,
            accumulator: 0.0,
            app_time: 0.0,
            camera,
            camera_shake: 0.0,
            #[cfg(not(target_arch = "wasm32"))]
            leaderboard: LeaderboardClient::new(),
            #[cfg(not(target_arch = "wasm32"))]
            show_trainer: false,
            #[cfg(not(target_arch = "wasm32"))]
            trainer_session: None,
            #[cfg(not(target_arch = "wasm32"))]
            train_num_envs: 256,
            #[cfg(not(target_arch = "wasm32"))]
            train_horizon: 64,
            #[cfg(not(target_arch = "wasm32"))]
            train_hp: PpoHyperparams::default(),
            #[cfg(not(target_arch = "wasm32"))]
            train_target_idx: 0,
            #[cfg(not(target_arch = "wasm32"))]
            auto_sync_live_policy: true,
        }
    }

    fn persist_settings(&self) {
        audio::save_settings(&SavedSettings {
            muted: self.muted,
            variance: self.stochastic_temp,
            sim_speed: self.sim_speed,
            auto_orbit: self.camera.auto_orbit,
            seed: self.match_seed,
        });
    }

    fn configure_fonts_and_theme(ctx: &egui::Context) {
        let mut fonts = FontDefinitions::default();
        fonts.font_data.insert(
            "inter_sans".into(),
            Arc::new(FontData::from_static(FONT_SANS)),
        );
        fonts.font_data.insert(
            "adwaita_mono".into(),
            Arc::new(FontData::from_static(FONT_MONO)),
        );
        fonts
            .families
            .entry(FontFamily::Proportional)
            .or_default()
            .insert(0, "inter_sans".into());
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "adwaita_mono".into());
        ctx.set_fonts(fonts);

        ctx.set_theme(egui::Theme::Dark);
        let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
        style.spacing.button_padding = Vec2::new(14.0, 8.0);
        style.spacing.item_spacing = Vec2::new(10.0, 8.0);
        style.spacing.interact_size = Vec2::new(36.0, 32.0);

        let mut v = egui::Visuals::dark();
        v.override_text_color = Some(INK_PRIMARY);
        v.window_fill = SURFACE_ELEVATED;
        v.panel_fill = BG_DARK;
        v.window_corner_radius = CornerRadius::same(14);
        v.window_stroke = Stroke::new(1.0, HAIRLINE);

        v.widgets.noninteractive.bg_fill = SURFACE_CARD;
        v.widgets.noninteractive.bg_stroke = Stroke::NONE;
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, INK_SECONDARY);

        v.widgets.inactive.bg_fill = SURFACE_CONTROL;
        v.widgets.inactive.weak_bg_fill = rgba(30, 35, 46, 175);
        v.widgets.inactive.bg_stroke = Stroke::NONE;
        v.widgets.inactive.fg_stroke = Stroke::new(1.0, INK_PRIMARY);
        v.widgets.inactive.corner_radius = CornerRadius::same(10);

        v.widgets.hovered.bg_fill = SURFACE_HOVER;
        v.widgets.hovered.weak_bg_fill = SURFACE_HOVER;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0, HAIRLINE_STRONG);
        v.widgets.hovered.fg_stroke = Stroke::new(1.0, INK_PRIMARY);
        v.widgets.hovered.corner_radius = CornerRadius::same(10);

        v.widgets.active.bg_fill = Color32::from_rgb(64, 72, 92);
        v.widgets.active.bg_stroke = Stroke::new(1.0, HAIRLINE_STRONG);
        v.widgets.active.fg_stroke = Stroke::new(1.0, INK_PRIMARY);
        v.widgets.active.corner_radius = CornerRadius::same(10);

        v.selection.bg_fill = ACCENT_GOLD_SOFT;
        v.selection.stroke = Stroke::new(1.0, rgba(234, 186, 98, 150));

        style.visuals = v;
        ctx.set_style_of(egui::Theme::Dark, style);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn create_sim(roster: &BuiltinRoster, idx: [usize; 2], seed: u64) -> ArenaSim {
        let r0 = roster.rigs[idx[0]].clone();
        let r1 = roster.rigs[idx[1]].clone();
        let cfg = MatchConfig::new(r0.id.clone(), r1.id.clone(), seed);
        ArenaSim::new(cfg, [r0, r1])
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn launch_match(&mut self, fighters: [usize; 2], tournament_bout: Option<(usize, usize)>, new_seed: Option<u64>) {
        self.fighter_idx = fighters;
        self.in_tournament_bout = tournament_bout;
        self.screen = AppScreen::Arena;
        self.paused = false;
        self.restart_match(new_seed);
        audio::play_bell();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn restart_match(&mut self, new_seed: Option<u64>) {
        if let Some(s) = new_seed {
            self.match_seed = s;
            self.persist_settings();
        }
        self.sim = Self::create_sim(&self.roster, self.fighter_idx, self.match_seed);
        self.sim_rng = ChaCha8Rng::seed_from_u64(self.match_seed ^ 0xA5A5_5A5A);
        self.snapshot = Arc::new(self.sim.snapshot());
        self.prev_snapshot = Arc::clone(&self.snapshot);
        self.current_actions = [[0.0; ACTION_DIM]; 2];
        self.substep_in_action = 0;
        self.display_hp = [
            self.snapshot.telemetry[0].core_hp,
            self.snapshot.telemetry[1].core_hp,
        ];
        self.prev_part_pos = self.snapshot.parts.iter().map(|p| p.pos).collect();
        self.prev_part_vel = vec![[0.0; 3]; self.prev_part_pos.len()];
        self.floor_hit_cd = 0.0;
        self.scrape_cd = 0.0;
        self.web_state_cd = 0.0;
        self.sparks.clear();
        self.shockwaves.clear();
        self.dust.clear();
        self.flashes.clear();
        self.popups.clear();
        self.hitstop_timer = 0.0;
        self.ko_cutscene_timer = 0.0;
        self.ko_flash_alpha = 0.0;
        self.shattered_slot = None;
        self.crowd_excitement = 0.10;
        self.crowd_target = 0.10;
        self.match_recorded = false;
        self.bout_advanced = false;
        self.draw_rematch_timer = 0.0;
        self.accumulator = 0.0;
        self.camera_shake = 0.0;
        self.camera.target = Vec3::new(0.0, 0.35, 0.0);
        self.camera.distance = self.ko_pre_cam_dist.clamp(6.2, 9.2);
        self.camera.pitch = self.ko_pre_cam_pitch.clamp(0.36, 0.62);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn compute_policy_actions(&mut self) -> [[f32; ACTION_DIM]; 2] {
        let obs = self.sim.observations();
        let live_pol = if self.auto_sync_live_policy {
            self.trainer_session
                .as_ref()
                .map(|s| s.shared.latest_policy.read().unwrap().clone())
        } else {
            None
        };

        let mut acts = [[0.0f32; ACTION_DIM]; 2];
        for slot in 0..2 {
            let pol = live_pol.as_ref().unwrap_or(&self.champion_policy);
            acts[slot] = pol.act(&obs[slot], &mut self.sim_rng, self.stochastic_temp);
        }
        acts
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn step_one_policy_tick(&mut self) {
        let acts = self.compute_policy_actions();
        self.sim.step(acts);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn finish_match_now(&mut self) {
        if self.sim.is_done() {
            return;
        }
        self.paused = false;
        let mut safety = 0u32;
        while !self.sim.is_done() && safety < 540 {
            self.step_one_policy_tick();
            safety += 1;
        }
        let snap = self.sim.snapshot();
        self.display_hp = [snap.telemetry[0].core_hp, snap.telemetry[1].core_hp];
        if let Some(res) = snap.result.clone() {
            self.handle_match_end_records(&res, &snap, None);
            audio::play_final_hit();
            self.ko_cutscene_timer = 0.0;
        }
        self.snapshot = Arc::new(snap);
        self.prev_snapshot = Arc::clone(&self.snapshot);
        self.substep_in_action = 0;
        self.accumulator = 0.0;
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn simulate_bout_headless(&mut self, r_idx: usize, m_idx: usize, a: usize, b: usize) {
        let mut seed = self.match_seed.wrapping_add((r_idx as u64 + 1) * 97 + (m_idx as u64 + 1) * 31);
        for attempt in 0..6 {
            let mut sim = Self::create_sim(&self.roster, [a, b], seed);
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
            let mut steps = 0u32;
            while !sim.is_done() && steps < 540 {
                let obs = sim.observations();
                let a0 = self.champion_policy.act(&obs[0], &mut rng, self.stochastic_temp);
                let a1 = self.champion_policy.act(&obs[1], &mut rng, self.stochastic_temp);
                sim.step([a0, a1]);
                steps += 1;
            }
            if let Some(res) = sim.result().cloned() {
                self.leaderboard.record_match(&res);
                if let Some(w_slot) = res.winner {
                    let winner_idx = if w_slot == 0 { a } else { b };
                    let reason = match res.reason {
                        WinReason::RingOut => "RO",
                        WinReason::Destruction => "KO",
                        _ => "WIN",
                    };
                    self.tournament.record_bout_winner(r_idx, m_idx, winner_idx, reason.to_string());
                    return;
                }
                if attempt == 5 {
                    let winner_idx = if res.telemetry[0].damage_dealt >= res.telemetry[1].damage_dealt { a } else { b };
                    self.tournament.record_bout_winner(r_idx, m_idx, winner_idx, "OT".to_string());
                    return;
                }
            }
            seed = seed.wrapping_add(17);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn handle_match_end_records(
        &mut self,
        res: &arena_core::MatchResult,
        snap: &ArenaSnapshot,
        focus_override: Option<Vec3>,
    ) {
        if !self.match_recorded {
            self.leaderboard.record_match(res);
            self.match_recorded = true;
        }
        if let Some((r_idx, m_idx)) = self.in_tournament_bout {
            if !self.bout_advanced {
                if let Some(w_slot) = res.winner {
                    let winner_idx = self.fighter_idx[w_slot];
                    let reason = match res.reason {
                        WinReason::RingOut => "RO",
                        WinReason::Destruction => "KO",
                        _ => "WIN",
                    };
                    self.tournament.record_bout_winner(r_idx, m_idx, winner_idx, reason.to_string());
                    self.bout_advanced = true;
                } else {
                    // Tournament bouts cannot end in a draw — schedule instant overtime rematch!
                    self.draw_rematch_timer = 1.65;
                }
            }
        }
        if res.reason == WinReason::Destruction {
            if let Some(w) = res.winner {
                let loser = 1 - w;
                self.shattered_slot = Some(loser);
                let core_pos = snap
                    .parts
                    .iter()
                    .find(|p| p.fighter_slot == loser && p.part_id == "core")
                    .map(|p| Vec3::from_array(p.pos))
                    .or(focus_override)
                    .unwrap_or(Vec3::new(0.0, 0.5, 0.0));
                let accent = self.roster.rigs[self.fighter_idx[loser]].accent_color;
                self.spawn_shatter_explosion(core_pos, accent);
            }
        }
    }

    fn spawn_dust_cloud(&mut self, base_pos: Vec3, color: [f32; 3], count: usize, scale: f32) {
        for _ in 0..count {
            let vx = self.sim_rng.random_range(-1.4..1.4) * scale;
            let vy = self.sim_rng.random_range(0.35..1.55) * scale;
            let vz = self.sim_rng.random_range(-1.4..1.4) * scale;
            let max_life = self.sim_rng.random_range(0.55..1.15);
            let tone = self.sim_rng.random_range(0.75..1.15);
            self.dust.push(ActiveDust {
                pos: base_pos
                    + Vec3::new(
                        self.sim_rng.random_range(-0.18..0.18),
                        self.sim_rng.random_range(0.04..0.24),
                        self.sim_rng.random_range(-0.18..0.18),
                    ),
                vel: Vec3::new(vx, vy, vz),
                life: max_life,
                max_life,
                start_radius: self.sim_rng.random_range(0.14..0.28) * scale,
                end_radius: self.sim_rng.random_range(0.52..0.95) * scale,
                color: [
                    (color[0] * 0.55 + 0.35) * tone,
                    (color[1] * 0.55 + 0.33) * tone,
                    (color[2] * 0.55 + 0.30) * tone,
                ],
                alpha: self.sim_rng.random_range(0.34..0.58),
                seed: [self.sim_rng.random_range(0.0..10.0), self.sim_rng.random_range(0.0..10.0)],
            });
        }
    }

    fn spawn_furniture_splinters(&mut self, base_pos: Vec3, accent: [f32; 3], intensity: f32, is_break: bool) {
        let count = if is_break { 22 } else { 8 };
        for _ in 0..count {
            let spread = if is_break { 4.2 } else { 2.6 } * intensity.clamp(0.6, 1.4);
            let vx = self.sim_rng.random_range(-spread..spread);
            let vy = self.sim_rng.random_range(1.8..5.4) * intensity.clamp(0.7, 1.4);
            let vz = self.sim_rng.random_range(-spread..spread);
            let tone = self.sim_rng.random_range(0.66..1.20);
            let color = [
                (accent[0] * tone).clamp(0.12, 0.96),
                (accent[1] * tone).clamp(0.12, 0.96),
                (accent[2] * tone).clamp(0.12, 0.96),
            ];
            let len = if is_break {
                self.sim_rng.random_range(0.045..0.115)
            } else {
                self.sim_rng.random_range(0.022..0.056)
            };
            let wid = len * self.sim_rng.random_range(0.24..0.52);
            let thk = len * self.sim_rng.random_range(0.12..0.26);
            let max_life = if is_break { 1.65 } else { 0.85 };
            self.sparks.push(ActiveSpark {
                pos: base_pos + Vec3::new(0.0, 0.08, 0.0),
                vel: Vec3::new(vx, vy, vz),
                rot: Vec3::new(
                    self.sim_rng.random_range(0.0..6.28),
                    self.sim_rng.random_range(0.0..6.28),
                    self.sim_rng.random_range(0.0..6.28),
                ),
                ang_vel: Vec3::new(
                    self.sim_rng.random_range(-16.0..16.0),
                    self.sim_rng.random_range(-16.0..16.0),
                    self.sim_rng.random_range(-16.0..16.0),
                ),
                life: max_life,
                max_life,
                color,
                dims: [len, thk, wid],
            });
        }
        self.spawn_dust_cloud(base_pos, accent, if is_break { 7 } else { 3 }, if is_break { 1.15 } else { 0.72 });
    }

    fn spawn_shatter_explosion(&mut self, center: Vec3, accent: [f32; 3]) {
        for k in 0..52 {
            let ang = (k as f32 / 52.0) * std::f32::consts::TAU + self.sim_rng.random_range(-0.2..0.2);
            let speed = self.sim_rng.random_range(2.2..6.8);
            let vy = self.sim_rng.random_range(2.4..7.2);
            let tone = self.sim_rng.random_range(0.55..1.25);
            let is_slab = k < 16;
            let len = if is_slab {
                self.sim_rng.random_range(0.11..0.24)
            } else {
                self.sim_rng.random_range(0.04..0.11)
            };
            let wid = len * self.sim_rng.random_range(0.35..0.72);
            let thk = len * self.sim_rng.random_range(0.14..0.34);
            let max_life = self.sim_rng.random_range(2.4..3.8);
            self.sparks.push(ActiveSpark {
                pos: center
                    + Vec3::new(
                        self.sim_rng.random_range(-0.30..0.30),
                        self.sim_rng.random_range(-0.12..0.42),
                        self.sim_rng.random_range(-0.30..0.30),
                    ),
                vel: Vec3::new(ang.cos() * speed, vy, ang.sin() * speed),
                rot: Vec3::new(
                    self.sim_rng.random_range(0.0..6.28),
                    self.sim_rng.random_range(0.0..6.28),
                    self.sim_rng.random_range(0.0..6.28),
                ),
                ang_vel: Vec3::new(
                    self.sim_rng.random_range(-18.0..18.0),
                    self.sim_rng.random_range(-18.0..18.0),
                    self.sim_rng.random_range(-18.0..18.0),
                ),
                life: max_life,
                max_life,
                color: [
                    (accent[0] * tone).clamp(0.10, 0.98),
                    (accent[1] * tone).clamp(0.10, 0.98),
                    (accent[2] * tone).clamp(0.10, 0.98),
                ],
                dims: [len, thk, wid],
            });
        }
        self.spawn_dust_cloud(center, accent, 16, 1.55);
        self.flashes.push(ActiveFlash {
            pos: center + Vec3::new(0.0, 0.2, 0.0),
            life: 0.34,
            max_life: 0.34,
            radius: 1.55,
            angle: self.sim_rng.random_range(0.0..3.14),
            color: [1.0, 0.84, 0.50],
        });
        self.shockwaves.push(ActiveShockwave {
            pos: Vec3::new(center.x, 0.04, center.z),
            life: 0.90,
            max_life: 0.90,
            max_radius: 2.95,
            color: [0.96, 0.78, 0.44],
            alpha: 0.92,
        });
    }

    fn trigger_ko_cutscene(&mut self, focus: Vec3) {
        self.ko_pre_cam_dist = self.camera.distance;
        self.ko_pre_cam_pitch = self.camera.pitch;
        self.ko_focus_pos = focus;
        self.ko_cutscene_timer = self.ko_cutscene_duration;
        self.ko_flash_alpha = 0.65;
        self.camera_shake = 1.15;
        self.crowd_target = 1.0;
        audio::play_final_hit();

        self.shockwaves.push(ActiveShockwave {
            pos: Vec3::new(focus.x, 0.03, focus.z),
            life: 0.78,
            max_life: 0.78,
            max_radius: 2.45,
            color: [0.96, 0.80, 0.46],
            alpha: 0.90,
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn step_simulation(&mut self, dt: f32) {
        self.app_time += dt;
        self.leaderboard.poll();

        if self.screen != AppScreen::Arena {
            return;
        }

        // Smooth organic crowd excitement attack/decay (snappy reaction on hits, ZERO jerks!)
        self.crowd_target = (self.crowd_target - dt * 0.28).max(0.14);
        let ease_rate = if self.crowd_target > self.crowd_excitement { 6.2 } else { 1.9 };
        self.crowd_excitement += (self.crowd_target - self.crowd_excitement) * (dt * ease_rate).min(1.0);
        self.floor_hit_cd = (self.floor_hit_cd - dt).max(0.0);
        self.scrape_cd = (self.scrape_cd - dt).max(0.0);
        self.web_state_cd = (self.web_state_cd - dt).max(0.0);

        // Smooth health drain trails
        for i in 0..2 {
            let target_hp = self.snapshot.telemetry[i].core_hp;
            if self.display_hp[i] > target_hp {
                self.display_hp[i] = (self.display_hp[i] - dt * 44.0).max(target_hp);
            } else {
                self.display_hp[i] = target_hp;
            }
        }

        // Camera shake decay
        if self.camera_shake > 0.001 {
            self.camera_shake = (self.camera_shake - dt * 4.2).max(0.0);
            let amp = self.camera_shake * 0.14;
            self.camera.shake_offset = Vec3::new(
                (self.app_time * 57.0).sin() * amp,
                (self.app_time * 73.0).cos() * amp * 0.65,
                (self.app_time * 43.0).cos() * amp,
            );
        } else {
            self.camera.shake_offset = Vec3::ZERO;
        }

        // Slow-motion Final Hit Cutscene
        let particle_dt = if self.ko_cutscene_timer > 0.0 {
            self.ko_cutscene_timer = (self.ko_cutscene_timer - dt).max(0.0);
            self.ko_flash_alpha = (self.ko_flash_alpha - dt * 2.2).max(0.0);
            self.crowd_target = 1.0;

            let prog = 1.0 - (self.ko_cutscene_timer / self.ko_cutscene_duration).clamp(0.0, 1.0);
            let zoom_curve = (prog * 3.5).min(1.0) * (1.0 - ((prog - 0.78) / 0.22).clamp(0.0, 1.0));
            self.camera.target = self.camera.target.lerp(self.ko_focus_pos, (dt * 6.0).min(1.0));
            let desired_dist = self.ko_pre_cam_dist * (1.0 - 0.34 * zoom_curve);
            self.camera.distance += (desired_dist - self.camera.distance) * (dt * 6.5).min(1.0);
            self.camera.yaw += dt * 0.62;

            self.accumulator += dt * 0.22;
            let mut cut_stepped = false;
            while self.accumulator >= PHYSICS_DT {
                self.accumulator -= PHYSICS_DT;
                self.prev_snapshot = if cut_stepped {
                    Arc::new(self.sim.snapshot())
                } else {
                    Arc::clone(&self.snapshot)
                };
                self.sim.step_aftermath_substep();
                cut_stepped = true;
            }
            if cut_stepped {
                self.snapshot = Arc::new(self.sim.snapshot());
            }
            dt * 0.24
        } else {
            self.camera.target = self.camera.target.lerp(Vec3::new(0.0, 0.35, 0.0), (dt * 3.0).min(1.0));
            if self.camera.auto_orbit {
                self.camera.yaw += dt * 0.20;
            }
            dt
        };

        // Tournament draw instant overtime rematch
        if self.draw_rematch_timer > 0.0 && self.ko_cutscene_timer <= 0.0 {
            self.draw_rematch_timer -= dt;
            if self.draw_rematch_timer <= 0.0 {
                let next_seed = self.match_seed.wrapping_add(1);
                self.restart_match(Some(next_seed));
                audio::play_bell();
                return;
            }
        }

        // Update jagged debris shards with realistic bounce
        for s in &mut self.sparks {
            s.life -= particle_dt;
            s.vel.y -= 13.5 * particle_dt;
            s.pos += s.vel * particle_dt;
            s.rot += s.ang_vel * particle_dt;
            let r2 = s.pos.x * s.pos.x + s.pos.z * s.pos.z;
            let arena_r = self.snapshot.arena_radius;
            if s.pos.y < 0.025 && r2 <= arena_r * arena_r && s.vel.y < 0.0 {
                s.pos.y = 0.025;
                s.vel.y = -s.vel.y * 0.34;
                s.vel.x *= 0.64;
                s.vel.z *= 0.64;
                s.ang_vel *= 0.56;
            }
        }
        self.sparks.retain(|s| s.life > 0.0);

        // Update billowing dust puffs
        for d in &mut self.dust {
            d.life -= particle_dt;
            d.vel *= (1.0 - 2.6 * particle_dt).max(0.2);
            d.vel.y += 0.35 * particle_dt;
            d.pos += d.vel * particle_dt;
        }
        self.dust.retain(|d| d.life > 0.0);

        for sw in &mut self.shockwaves {
            sw.life -= particle_dt;
        }
        self.shockwaves.retain(|sw| sw.life > 0.0);

        for fl in &mut self.flashes {
            fl.life -= particle_dt;
        }
        self.flashes.retain(|fl| fl.life > 0.0);

        for pop in &mut self.popups {
            pop.age += dt;
            pop.world_pos.y += dt * 0.62;
        }
        self.popups.retain(|p| p.age < p.max_age);

        if self.paused || self.sim.is_done() {
            return;
        }

        if self.hitstop_timer > 0.0 {
            self.hitstop_timer -= dt;
            return;
        }

        let prev_event_time = self
            .snapshot
            .recent_events
            .last()
            .map(|e| match e {
                CombatEvent::Impact { time, .. }
                | CombatEvent::PartBroken { time, .. }
                | CombatEvent::HazardHit { time, .. }
                | CombatEvent::RingOut { time, .. } => *time,
                CombatEvent::MatchEnd { result } => result.duration_secs,
            })
            .unwrap_or(-1.0);

        self.accumulator += dt * self.sim_speed;
        let mut stepped = false;
        let mut sub_iters = 0usize;
        while self.accumulator >= PHYSICS_DT && !self.sim.is_done() && sub_iters < 8 {
            self.accumulator -= PHYSICS_DT;
            if self.substep_in_action == 0 {
                let raw_acts = self.compute_policy_actions();
                self.current_actions = self.sim.begin_action_step(raw_acts);
            }
            self.prev_snapshot = if stepped {
                Arc::new(self.sim.snapshot())
            } else {
                Arc::clone(&self.snapshot)
            };
            self.sim.step_one_substep(self.current_actions);
            self.substep_in_action += 1;
            if self.substep_in_action >= SUBSTEPS_PER_ACTION {
                self.sim.finish_action_step(self.current_actions);
                self.substep_in_action = 0;
            }
            stepped = true;
            sub_iters += 1;
        }

        if stepped {
            let snap = self.sim.snapshot();
            let step_dt = PHYSICS_DT * sub_iters.max(1) as f32;
            let arena_r2 = (snap.arena_radius + 0.22).powi(2);

            // Detect mechanical joint creaks, floor falls/tumbles, and grounded movement scrapes!
            if self.prev_part_pos.len() == snap.parts.len() && self.prev_part_vel.len() == snap.parts.len() {
                let mut best_floor_dv = 0.0f32;
                let mut best_floor_mat = 0u8;
                let mut best_floor_pos = Vec3::ZERO;
                let mut best_scrape_spd = 0.0f32;
                let mut best_scrape_mat = 0u8;

                for (i, p) in snap.parts.iter().enumerate() {
                    let prev = Vec3::from_array(self.prev_part_pos[i]);
                    let cur = Vec3::from_array(p.pos);
                    let vel = (cur - prev) / step_dt;
                    let prev_vel = Vec3::from_array(self.prev_part_vel[i]);
                    self.prev_part_vel[i] = vel.to_array();

                    let rig = &self.roster.rigs[self.fighter_idx[p.fighter_slot]];
                    let mat = audio::fighter_material(&rig.id);
                    let r2 = cur.x * cur.x + cur.z * cur.z;

                    // 1. Floor impact / chair tumble / detached part crash on concrete deck
                    if r2 <= arena_r2 && cur.y < 0.65 && prev.y < 0.78 && prev_vel.y < -0.65 {
                        let dv_y = vel.y - prev_vel.y;
                        if dv_y > 1.25 && dv_y > best_floor_dv {
                            best_floor_dv = dv_y;
                            best_floor_mat = mat;
                            best_floor_pos = Vec3::new(cur.x, 0.03, cur.z);
                        }
                    }

                    // 2. Grounded furniture movement / sliding scrape across the floor
                    if p.part_id == "core" && r2 <= arena_r2 && cur.y < 0.85 {
                        let horiz_spd = (vel.x * vel.x + vel.z * vel.z).sqrt();
                        if horiz_spd > 1.05 && horiz_spd > best_scrape_spd {
                            best_scrape_spd = horiz_spd;
                            best_scrape_mat = mat;
                        }
                    }

                    // 3. Articulated hinge / drawer / wheel creaks
                    if !p.broken && p.part_id != "core" {
                        let speed = vel.length();
                        if speed > 2.3 {
                            if let Some(j) = rig.joints.iter().find(|j| j.child == p.part_id) {
                                match j.kind {
                                    JointKind::Revolute => audio::play_joint_creak(0, (speed / 5.0).clamp(0.3, 1.0)),
                                    JointKind::Prismatic => audio::play_joint_creak(1, (speed / 4.5).clamp(0.3, 1.0)),
                                    JointKind::Continuous => audio::play_joint_creak(2, (speed / 5.0).clamp(0.3, 1.0)),
                                    JointKind::Fixed => {}
                                }
                            }
                        }
                    }
                }

                if best_floor_dv > 1.25 && self.floor_hit_cd <= 0.0 {
                    let intensity = (best_floor_dv / 3.8).clamp(0.28, 1.35);
                    audio::play_floor_hit(intensity, best_floor_mat);
                    self.floor_hit_cd = 0.075;
                    if best_floor_dv > 2.1 {
                        self.spawn_dust_cloud(best_floor_pos, [0.72, 0.70, 0.66], 2, 0.52);
                    }
                }

                if best_scrape_spd > 1.05 && self.scrape_cd <= 0.0 {
                    let intensity = (best_scrape_spd / 2.4).clamp(0.26, 1.0);
                    audio::play_scrape(intensity, best_scrape_mat);
                    self.scrape_cd = self.sim_rng.random_range(0.22..0.34);
                }
            }
            self.prev_part_pos = snap.parts.iter().map(|p| p.pos).collect();
            if self.prev_part_vel.len() != snap.parts.len() {
                self.prev_part_vel = vec![[0.0; 3]; snap.parts.len()];
            }

            let mut last_impact_pos = Vec3::new(0.0, 0.45, 0.0);

            for ev in &snap.recent_events {
                match ev {
                    CombatEvent::Impact {
                        time,
                        defender,
                        damage,
                        world_pos,
                        intensity,
                        ..
                    } if *time > prev_event_time + 1e-4 => {
                        let wp = Vec3::from_array(*world_pos);
                        last_impact_pos = wp;
                        let def_rig = &self.roster.rigs[self.fighter_idx[*defender]];
                        let mat = audio::fighter_material(&def_rig.id);
                        self.spawn_furniture_splinters(wp, def_rig.accent_color, *intensity, false);
                        audio::play_impact(*intensity, mat, false, *damage);

                        self.flashes.push(ActiveFlash {
                            pos: wp + Vec3::new(0.0, 0.06, 0.0),
                            life: if *damage >= 18.0 { 0.22 } else { 0.14 },
                            max_life: if *damage >= 18.0 { 0.22 } else { 0.14 },
                            radius: (0.36 + damage * 0.025).min(1.05),
                            angle: self.sim_rng.random_range(0.0..3.14),
                            color: if *damage >= 18.0 {
                                [1.0, 0.82, 0.42]
                            } else if mat == audio::MAT_METAL {
                                [0.85, 0.94, 1.0]
                            } else {
                                [1.0, 0.92, 0.78]
                            },
                        });

                        if *damage >= 5.0 {
                            self.crowd_target = self.crowd_target.max(0.46);
                        }
                        if *damage >= 11.0 {
                            self.camera_shake = self.camera_shake.max((damage / 28.0).clamp(0.25, 0.85));
                            self.shockwaves.push(ActiveShockwave {
                                pos: Vec3::new(wp.x, 0.03, wp.z),
                                life: 0.36,
                                max_life: 0.36,
                                max_radius: (0.85 + damage * 0.042).min(1.95),
                                color: [0.94, 0.86, 0.72],
                                alpha: 0.72,
                            });
                            self.crowd_target = self.crowd_target.max(0.74);
                            audio::play_crowd_react(0.55);
                        }
                        if *damage >= 18.0 {
                            self.hitstop_timer = 0.045;
                            self.crowd_target = self.crowd_target.max(0.92);
                            audio::play_crowd_react(0.80);
                        }
                        if *damage >= 6.0 {
                            let col = if *defender == 0 { CORNER_B } else { CORNER_A };
                            self.popups.push(FloatingPopup {
                                world_pos: wp + Vec3::new(0.0, 0.32, 0.0),
                                text: format!("-{:.0}", damage),
                                color: if *damage >= 18.0 { ACCENT_GOLD } else { col },
                                size: if *damage >= 18.0 { 22.0 } else { 15.5 },
                                age: 0.0,
                                max_age: 0.78,
                            });
                        }
                    }
                    CombatEvent::PartBroken {
                        time,
                        victim,
                        world_pos,
                        ..
                    } if *time > prev_event_time + 1e-4 => {
                        let wp = Vec3::from_array(*world_pos);
                        last_impact_pos = wp;
                        let vic_rig = &self.roster.rigs[self.fighter_idx[*victim]];
                        let mat = audio::fighter_material(&vic_rig.id);
                        self.spawn_furniture_splinters(wp, vic_rig.accent_color, 1.38, true);
                        audio::play_impact(1.38, mat, true, 24.0);
                        audio::play_crowd_react(0.80);
                        self.crowd_target = self.crowd_target.max(0.88);
                        self.camera_shake = self.camera_shake.max(0.72);
                        self.hitstop_timer = 0.055;
                        self.flashes.push(ActiveFlash {
                            pos: wp + Vec3::new(0.0, 0.08, 0.0),
                            life: 0.24,
                            max_life: 0.24,
                            radius: 1.15,
                            angle: self.sim_rng.random_range(0.0..3.14),
                            color: [1.0, 0.80, 0.38],
                        });
                        self.shockwaves.push(ActiveShockwave {
                            pos: Vec3::new(wp.x, 0.04, wp.z),
                            life: 0.48,
                            max_life: 0.48,
                            max_radius: 1.85,
                            color: [0.96, 0.80, 0.48],
                            alpha: 0.84,
                        });
                        self.popups.push(FloatingPopup {
                            world_pos: wp + Vec3::new(0.0, 0.44, 0.0),
                            text: "BREAK!".to_string(),
                            color: ACCENT_GOLD,
                            size: 19.0,
                            age: 0.0,
                            max_age: 1.0,
                        });
                    }
                    CombatEvent::RingOut { time, victim } if *time > prev_event_time + 1e-4 => {
                        audio::play_ring_out();
                        self.crowd_target = 1.0;
                        if let Some(p) = snap.parts.iter().find(|p| p.fighter_slot == *victim && p.part_id == "core") {
                            last_impact_pos = Vec3::new(p.pos[0], 0.1, p.pos[2]);
                        }
                    }
                    _ => {}
                }
            }

            if let Some(res) = snap.result.clone() {
                self.handle_match_end_records(&res, &snap, Some(last_impact_pos));
                if matches!(res.reason, WinReason::Destruction | WinReason::RingOut | WinReason::Immobilized) {
                    self.trigger_ko_cutscene(last_impact_pos);
                }
            }

            self.snapshot = Arc::new(snap);
        }
    }

    // -------------------------------------------------------------------------
    // START SCREEN / LOBBY / TOURNAMENT / RANKINGS
    // -------------------------------------------------------------------------

    fn start_replay(&mut self, replay: MatchReplay) {
        self.active_replay = Some(replay);
        self.screen = AppScreen::Arena;
        self.restart_replay();
        audio::play_bell();
    }

    fn restart_replay(&mut self) {
        let Some(rep) = &self.active_replay else {
            return;
        };
        let snap0 = Arc::new(rep.snapshot_at(0, false));
        self.snapshot = Arc::clone(&snap0);
        self.prev_snapshot = snap0;
        self.display_hp = [rep.header.max_hp[0], rep.header.max_hp[1]];
        self.prev_part_pos = self.snapshot.parts.iter().map(|p| p.pos).collect();
        self.prev_part_vel = vec![[0.0; 3]; self.prev_part_pos.len()];
        self.replay_time = 0.0;
        self.replay_aftermath_time = 0.0;
        self.replay_interp_alpha = 0.0;
        self.replay_next_event_idx = 0;
        self.replay_ko_triggered = false;
        self.paused = false;
        self.floor_hit_cd = 0.0;
        self.scrape_cd = 0.0;
        self.web_state_cd = 0.0;
        self.sparks.clear();
        self.shockwaves.clear();
        self.dust.clear();
        self.flashes.clear();
        self.popups.clear();
        self.hitstop_timer = 0.0;
        self.ko_cutscene_timer = 0.0;
        self.ko_flash_alpha = 0.0;
        self.shattered_slot = None;
        self.crowd_excitement = 0.14;
        self.crowd_target = 0.14;
        self.camera_shake = 0.0;
        self.camera.target = Vec3::new(0.0, 0.35, 0.0);
        self.camera.distance = self.ko_pre_cam_dist.clamp(6.2, 9.2);
        self.camera.pitch = self.ko_pre_cam_pitch.clamp(0.36, 0.62);
    }

    fn step_replay(&mut self, dt: f32) {
        self.app_time += dt;
        if self.screen != AppScreen::Arena {
            return;
        }
        let Some(rep_ref) = self.active_replay.as_ref() else {
            return;
        };
        let rep_dt = rep_ref.header.dt.max(1e-4);
        let main_count = (rep_ref.header.main_frame_count as usize).max(1);
        let total_count = rep_ref.frames.len().max(1);
        let main_last = main_count.saturating_sub(1);
        let main_dur = main_last as f32 * rep_dt;
        let fighter_ids = rep_ref.header.fighter_ids.clone();
        let accents = rep_ref.header.accent_colors;
        let arena_r2 = (rep_ref.header.arena_radius + 0.22).powi(2);

        self.crowd_target = (self.crowd_target - dt * 0.28).max(0.14);
        let ease_rate = if self.crowd_target > self.crowd_excitement { 6.2 } else { 1.9 };
        self.crowd_excitement += (self.crowd_target - self.crowd_excitement) * (dt * ease_rate).min(1.0);
        self.floor_hit_cd = (self.floor_hit_cd - dt).max(0.0);
        self.scrape_cd = (self.scrape_cd - dt).max(0.0);
        self.web_state_cd = (self.web_state_cd - dt).max(0.0);

        for i in 0..2 {
            let target_hp = self.snapshot.telemetry[i].core_hp;
            if self.display_hp[i] > target_hp {
                self.display_hp[i] = (self.display_hp[i] - dt * 44.0).max(target_hp);
            } else {
                self.display_hp[i] = target_hp;
            }
        }

        if self.camera_shake > 0.001 {
            self.camera_shake = (self.camera_shake - dt * 4.2).max(0.0);
            let amp = self.camera_shake * 0.14;
            self.camera.shake_offset = Vec3::new(
                (self.app_time * 57.0).sin() * amp,
                (self.app_time * 73.0).cos() * amp * 0.65,
                (self.app_time * 43.0).cos() * amp,
            );
        } else {
            self.camera.shake_offset = Vec3::ZERO;
        }

        let particle_dt = if self.ko_cutscene_timer > 0.0 {
            self.ko_cutscene_timer = (self.ko_cutscene_timer - dt).max(0.0);
            self.ko_flash_alpha = (self.ko_flash_alpha - dt * 2.2).max(0.0);
            self.crowd_target = 1.0;

            let prog = 1.0 - (self.ko_cutscene_timer / self.ko_cutscene_duration).clamp(0.0, 1.0);
            let zoom_curve = (prog * 3.5).min(1.0) * (1.0 - ((prog - 0.78) / 0.22).clamp(0.0, 1.0));
            self.camera.target = self.camera.target.lerp(self.ko_focus_pos, (dt * 6.0).min(1.0));
            let desired_dist = self.ko_pre_cam_dist * (1.0 - 0.34 * zoom_curve);
            self.camera.distance += (desired_dist - self.camera.distance) * (dt * 6.5).min(1.0);
            self.camera.yaw += dt * 0.62;

            self.replay_aftermath_time += dt * 0.24;
            let af_pos = main_last as f32 + self.replay_aftermath_time / rep_dt;
            let f0 = (af_pos.floor() as usize).min(total_count - 1);
            let f1 = (f0 + 1).min(total_count - 1);
            self.replay_interp_alpha = (af_pos - af_pos.floor()).clamp(0.0, 1.0);
            let rep = self.active_replay.as_ref().unwrap();
            self.prev_snapshot = Arc::new(rep.snapshot_at(f0, true));
            self.snapshot = Arc::new(rep.snapshot_at(f1, true));
            dt * 0.24
        } else {
            self.camera.target = self.camera.target.lerp(Vec3::new(0.0, 0.35, 0.0), (dt * 3.0).min(1.0));
            if self.camera.auto_orbit {
                self.camera.yaw += dt * 0.20;
            }
            dt
        };

        // Update debris shards, dust, shockwaves, flashes, popups
        let arena_r = self.snapshot.arena_radius;
        for s in &mut self.sparks {
            s.life -= particle_dt;
            s.vel.y -= 13.5 * particle_dt;
            s.pos += s.vel * particle_dt;
            s.rot += s.ang_vel * particle_dt;
            let r2 = s.pos.x * s.pos.x + s.pos.z * s.pos.z;
            if s.pos.y < 0.025 && r2 <= arena_r * arena_r && s.vel.y < 0.0 {
                s.pos.y = 0.025;
                s.vel.y = -s.vel.y * 0.34;
                s.vel.x *= 0.64;
                s.vel.z *= 0.64;
                s.ang_vel *= 0.56;
            }
        }
        self.sparks.retain(|s| s.life > 0.0);
        for d in &mut self.dust {
            d.life -= particle_dt;
            d.vel *= (1.0 - 2.6 * particle_dt).max(0.2);
            d.vel.y += 0.35 * particle_dt;
            d.pos += d.vel * particle_dt;
        }
        self.dust.retain(|d| d.life > 0.0);
        for sw in &mut self.shockwaves {
            sw.life -= particle_dt;
        }
        self.shockwaves.retain(|sw| sw.life > 0.0);
        for fl in &mut self.flashes {
            fl.life -= particle_dt;
        }
        self.flashes.retain(|fl| fl.life > 0.0);
        for pop in &mut self.popups {
            pop.age += dt;
            pop.world_pos.y += dt * 0.62;
        }
        self.popups.retain(|p| p.age < p.max_age);

        if self.paused || self.replay_ko_triggered {
            return;
        }
        if self.hitstop_timer > 0.0 {
            self.hitstop_timer -= dt;
            return;
        }

        let prev_t = self.replay_time;
        self.replay_time = (self.replay_time + dt * self.sim_speed).min(main_dur);
        let f_pos = self.replay_time / rep_dt;
        let f0 = (f_pos.floor() as usize).min(main_last);
        let f1 = (f0 + 1).min(main_last);
        self.replay_interp_alpha = if f0 == f1 { 1.0 } else { (f_pos - f_pos.floor()).clamp(0.0, 1.0) };

        let reached_end = self.replay_time >= main_dur - 1e-4;
        let (snap_prev, snap_cur, events_to_fire, final_res) = {
            let rep = self.active_replay.as_ref().unwrap();
            let sp = rep.snapshot_at(f0, reached_end);
            let sc = rep.snapshot_at(f1, reached_end);
            let mut evs = Vec::new();
            while self.replay_next_event_idx < rep.header.events.len() {
                let ev = &rep.header.events[self.replay_next_event_idx];
                let ev_t = match ev {
                    CombatEvent::Impact { time, .. }
                    | CombatEvent::PartBroken { time, .. }
                    | CombatEvent::HazardHit { time, .. }
                    | CombatEvent::RingOut { time, .. } => *time,
                    CombatEvent::MatchEnd { result } => result.duration_secs,
                };
                if ev_t <= self.replay_time + 1e-3 || reached_end {
                    evs.push(ev.clone());
                    self.replay_next_event_idx += 1;
                } else {
                    break;
                }
            }
            (sp, sc, evs, if reached_end { Some(rep.header.result.clone()) } else { None })
        };

        // Floor-fall slams & grounded movement scrapes from real replayed part kinematics
        let step_dt = (self.replay_time - prev_t).max(0.008);
        if self.prev_part_pos.len() == snap_cur.parts.len() && self.prev_part_vel.len() == snap_cur.parts.len() {
            let mut best_floor_dv = 0.0f32;
            let mut best_floor_mat = 0u8;
            let mut best_floor_pos = Vec3::ZERO;
            let mut best_scrape_spd = 0.0f32;
            let mut best_scrape_mat = 0u8;
            for (i, p) in snap_cur.parts.iter().enumerate() {
                let prev = Vec3::from_array(self.prev_part_pos[i]);
                let cur = Vec3::from_array(p.pos);
                let vel = (cur - prev) / step_dt;
                let prev_vel = Vec3::from_array(self.prev_part_vel[i]);
                self.prev_part_vel[i] = vel.to_array();
                let mat = audio::fighter_material(&fighter_ids[p.fighter_slot]);
                let r2 = cur.x * cur.x + cur.z * cur.z;
                if r2 <= arena_r2 && cur.y < 0.65 && prev.y < 0.78 && prev_vel.y < -0.65 {
                    let dv_y = vel.y - prev_vel.y;
                    if dv_y > 1.25 && dv_y > best_floor_dv {
                        best_floor_dv = dv_y;
                        best_floor_mat = mat;
                        best_floor_pos = Vec3::new(cur.x, 0.03, cur.z);
                    }
                }
                if p.part_id == "core" && r2 <= arena_r2 && cur.y < 0.85 {
                    let horiz_spd = (vel.x * vel.x + vel.z * vel.z).sqrt();
                    if horiz_spd > 1.05 && horiz_spd > best_scrape_spd {
                        best_scrape_spd = horiz_spd;
                        best_scrape_mat = mat;
                    }
                }
            }
            if best_floor_dv > 1.25 && self.floor_hit_cd <= 0.0 {
                audio::play_floor_hit((best_floor_dv / 3.8).clamp(0.28, 1.35), best_floor_mat);
                self.floor_hit_cd = 0.075;
                if best_floor_dv > 2.1 {
                    self.spawn_dust_cloud(best_floor_pos, [0.72, 0.70, 0.66], 2, 0.52);
                }
            }
            if best_scrape_spd > 1.05 && self.scrape_cd <= 0.0 {
                audio::play_scrape((best_scrape_spd / 2.4).clamp(0.26, 1.0), best_scrape_mat);
                self.scrape_cd = self.sim_rng.random_range(0.22..0.34);
            }
        }
        self.prev_part_pos = snap_cur.parts.iter().map(|p| p.pos).collect();
        if self.prev_part_vel.len() != snap_cur.parts.len() {
            self.prev_part_vel = vec![[0.0; 3]; snap_cur.parts.len()];
        }

        let mut last_impact_pos = Vec3::new(0.0, 0.45, 0.0);
        for ev in &events_to_fire {
            match ev {
                CombatEvent::Impact { defender, damage, world_pos, intensity, .. } => {
                    let wp = Vec3::from_array(*world_pos);
                    last_impact_pos = wp;
                    let mat = audio::fighter_material(&fighter_ids[*defender]);
                    self.spawn_furniture_splinters(wp, accents[*defender], *intensity, false);
                    audio::play_impact(*intensity, mat, false, *damage);
                    self.flashes.push(ActiveFlash {
                        pos: wp + Vec3::new(0.0, 0.06, 0.0),
                        life: if *damage >= 18.0 { 0.22 } else { 0.14 },
                        max_life: if *damage >= 18.0 { 0.22 } else { 0.14 },
                        radius: (0.36 + damage * 0.025).min(1.05),
                        angle: self.sim_rng.random_range(0.0..3.14),
                        color: if *damage >= 18.0 {
                            [1.0, 0.82, 0.42]
                        } else if mat == audio::MAT_METAL {
                            [0.85, 0.94, 1.0]
                        } else {
                            [1.0, 0.92, 0.78]
                        },
                    });
                    if *damage >= 5.0 {
                        self.crowd_target = self.crowd_target.max(0.46);
                    }
                    if *damage >= 11.0 {
                        self.camera_shake = self.camera_shake.max((damage / 28.0).clamp(0.25, 0.85));
                        self.shockwaves.push(ActiveShockwave {
                            pos: Vec3::new(wp.x, 0.03, wp.z),
                            life: 0.36,
                            max_life: 0.36,
                            max_radius: (0.85 + damage * 0.042).min(1.95),
                            color: [0.94, 0.86, 0.72],
                            alpha: 0.72,
                        });
                        self.crowd_target = self.crowd_target.max(0.74);
                        audio::play_crowd_react(0.55);
                    }
                    if *damage >= 18.0 {
                        self.hitstop_timer = 0.045;
                        self.crowd_target = self.crowd_target.max(0.92);
                        audio::play_crowd_react(0.80);
                    }
                    if *damage >= 6.0 {
                        let col = if *defender == 0 { CORNER_B } else { CORNER_A };
                        self.popups.push(FloatingPopup {
                            world_pos: wp + Vec3::new(0.0, 0.32, 0.0),
                            text: format!("-{:.0}", damage),
                            color: if *damage >= 18.0 { ACCENT_GOLD } else { col },
                            size: if *damage >= 18.0 { 22.0 } else { 15.5 },
                            age: 0.0,
                            max_age: 0.78,
                        });
                    }
                }
                CombatEvent::PartBroken { victim, world_pos, .. } => {
                    let wp = Vec3::from_array(*world_pos);
                    last_impact_pos = wp;
                    let mat = audio::fighter_material(&fighter_ids[*victim]);
                    self.spawn_furniture_splinters(wp, accents[*victim], 1.38, true);
                    audio::play_impact(1.38, mat, true, 24.0);
                    audio::play_crowd_react(0.85);
                    self.crowd_target = self.crowd_target.max(0.94);
                    self.camera_shake = self.camera_shake.max(0.72);
                    self.hitstop_timer = 0.055;
                    self.flashes.push(ActiveFlash {
                        pos: wp + Vec3::new(0.0, 0.08, 0.0),
                        life: 0.24,
                        max_life: 0.24,
                        radius: 1.15,
                        angle: self.sim_rng.random_range(0.0..3.14),
                        color: [1.0, 0.80, 0.38],
                    });
                    self.shockwaves.push(ActiveShockwave {
                        pos: Vec3::new(wp.x, 0.04, wp.z),
                        life: 0.48,
                        max_life: 0.48,
                        max_radius: 1.85,
                        color: [0.96, 0.80, 0.48],
                        alpha: 0.84,
                    });
                    self.popups.push(FloatingPopup {
                        world_pos: wp + Vec3::new(0.0, 0.44, 0.0),
                        text: "BREAK!".to_string(),
                        color: ACCENT_GOLD,
                        size: 19.0,
                        age: 0.0,
                        max_age: 1.0,
                    });
                }
                CombatEvent::RingOut { victim, .. } => {
                    audio::play_ring_out();
                    self.crowd_target = 1.0;
                    if let Some(p) = snap_cur.parts.iter().find(|p| p.fighter_slot == *victim && p.part_id == "core") {
                        last_impact_pos = Vec3::new(p.pos[0], 0.1, p.pos[2]);
                    }
                }
                _ => {}
            }
        }

        if let Some(res) = final_res {
            self.replay_ko_triggered = true;
            if res.reason == WinReason::Destruction {
                if let Some(w) = res.winner {
                    let loser = 1 - w;
                    self.shattered_slot = Some(loser);
                    let core_pos = snap_cur
                        .parts
                        .iter()
                        .find(|p| p.fighter_slot == loser && p.part_id == "core")
                        .map(|p| Vec3::from_array(p.pos))
                        .unwrap_or(last_impact_pos);
                    last_impact_pos = core_pos;
                    self.spawn_shatter_explosion(core_pos, accents[loser]);
                }
            }
            if matches!(res.reason, WinReason::Destruction | WinReason::RingOut | WinReason::Immobilized) {
                self.trigger_ko_cutscene(last_impact_pos);
            }
        }

        self.prev_snapshot = Arc::new(snap_prev);
        self.snapshot = Arc::new(snap_cur);
    }

    fn process_web_commands(&mut self) {
        self.pending_glbs.extend(web_bridge::drain_pending_glbs());
        self.pending_banners.extend(web_bridge::drain_pending_banners());
        if let Some(rep) = web_bridge::take_pending_replay() {
            self.start_replay(rep);
        }

        let cmds = web_bridge::drain_commands();
        for cmd in cmds {
            match cmd {
                WebCommand::ReplayFromStart => {
                    self.restart_replay();
                    audio::play_bell();
                }
                WebCommand::SetPaused { paused } => {
                    self.paused = paused;
                }
                WebCommand::SetSpeed { speed } => {
                    self.sim_speed = speed.clamp(0.5, 2.0);
                    self.persist_settings();
                }
                WebCommand::SetAutoOrbit { auto_orbit } => {
                    self.camera.auto_orbit = auto_orbit;
                    self.persist_settings();
                }
                WebCommand::SetMuted { muted } => {
                    self.muted = muted;
                    audio::set_muted(muted);
                    self.persist_settings();
                }
                WebCommand::BackToLobby => {
                    self.screen = AppScreen::Lobby;
                    self.paused = true;
                }
            }
        }
    }

    fn emit_web_frame_state(&self, vp: Rect) {
        let snap = &self.snapshot;
        let t0 = &snap.telemetry[0];
        let t1 = &snap.telemetry[1];
        let (f0_id, f1_id, f0_name, f1_name) = if let Some(rep) = &self.active_replay {
            (
                rep.header.fighter_ids[0].clone(),
                rep.header.fighter_ids[1].clone(),
                rep.header.fighter_names[0].clone(),
                rep.header.fighter_names[1].clone(),
            )
        } else {
            (
                t0.fighter_id.clone(),
                t1.fighter_id.clone(),
                t0.display_name.clone(),
                t1.display_name.clone(),
            )
        };
        let ko_prog = if self.ko_cutscene_timer > 0.0 {
            (1.0 - self.ko_cutscene_timer / self.ko_cutscene_duration).clamp(0.01, 1.0)
        } else {
            0.0
        };
        let result = snap.result.as_ref().map(|r| WebResult {
            winner: r.winner,
            reason: match r.reason {
                WinReason::RingOut => "RING-OUT",
                WinReason::Destruction => "KNOCKOUT",
                WinReason::Draw => "DRAW",
                _ => "FINISH",
            },
            duration: r.duration_secs,
            dmg0: r.telemetry[0].damage_dealt,
            dmg1: r.telemetry[1].damage_dealt,
        });
        let w = vp.width().max(1.0);
        let h = vp.height().max(1.0);
        let popups: Vec<WebPopup> = self
            .popups
            .iter()
            .filter_map(|pop| {
                let sp = self.camera.project_to_screen(pop.world_pos, vp)?;
                let alpha = (1.0 - (pop.age / pop.max_age).powi(2)).clamp(0.0, 1.0);
                let kind = if pop.text == "BREAK!" {
                    "break"
                } else if pop.color == ACCENT_GOLD {
                    "crit"
                } else {
                    "hit"
                };
                Some(WebPopup {
                    x: (sp.x - vp.min.x) / w,
                    y: (sp.y - vp.min.y) / h,
                    text: pop.text.clone(),
                    kind,
                    alpha,
                })
            })
            .collect();

        web_bridge::send_frame_state(&WebFrameState {
            fighter0_id: f0_id,
            fighter1_id: f1_id,
            fighter0_name: f0_name,
            fighter1_name: f1_name,
            hp0: t0.core_hp,
            max_hp0: t0.max_core_hp,
            hp1: t1.core_hp,
            max_hp1: t1.max_core_hp,
            time: snap.time_secs,
            max_dur: snap.max_duration_secs,
            sudden_death: snap.sudden_death,
            paused: self.paused,
            speed: self.sim_speed,
            ko_cutscene: ko_prog,
            ko_flash: self.ko_flash_alpha,
            done: snap.result.is_some(),
            result,
            popups,
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TableRoyaleApp {
    #[allow(unused_variables)]
    fn draw_lobby_screen(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_DARK))
            .show(ui, |ui| {
                let rect = ui.max_rect();
                let p = ui.painter();

                // Atmospheric dark championship studio backdrop (no cheesy neon, crisp architectural depth)
                let center_top = Pos2::new(rect.center().x, rect.min.y + 90.0);
                for (rad, alpha) in [(620.0, 14u8), (420.0, 18), (240.0, 22)] {
                    p.circle_filled(center_top, rad, rgba(234, 186, 98, alpha));
                }
                // Subtle architectural horizontal horizon rule
                p.line_segment(
                    [Pos2::new(rect.min.x, rect.min.y + 66.0), Pos2::new(rect.max.x, rect.min.y + 66.0)],
                    Stroke::new(1.0, HAIRLINE),
                );

                // Top Header Bar
                let header_rect = Rect::from_min_max(rect.min, Pos2::new(rect.max.x, rect.min.y + 66.0));
                ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.add_space(28.0);
                        ui.label(
                            RichText::new("TABLE ROYALE")
                                .size(19.0)
                                .strong()
                                .color(INK_PRIMARY),
                        );

                        ui.add_space(36.0);
                        for (tab, label) in [
                            (LobbyTab::QuickMatch, "1v1"),
                            (LobbyTab::Tournament, "TOURNAMENT"),
                            (LobbyTab::Rankings, "RANKINGS"),
                        ] {
                            let active = self.lobby_tab == tab;
                            let (t_rect, resp) = ui.allocate_exact_size(Vec2::new(112.0, 44.0), Sense::click());
                            let col = if active {
                                INK_PRIMARY
                            } else if resp.hovered() {
                                INK_SECONDARY
                            } else {
                                INK_MUTED
                            };
                            ui.painter().text(
                                t_rect.center(),
                                Align2::CENTER_CENTER,
                                label,
                                FontId::proportional(13.0),
                                col,
                            );
                            if active {
                                ui.painter().line_segment(
                                    [
                                        Pos2::new(t_rect.min.x + 18.0, header_rect.max.y - 1.5),
                                        Pos2::new(t_rect.max.x - 18.0, header_rect.max.y - 1.5),
                                    ],
                                    Stroke::new(2.5, ACCENT_GOLD),
                                );
                            }
                            if resp.clicked() {
                                self.lobby_tab = tab;
                                if tab == LobbyTab::Rankings {
                                    self.leaderboard.refresh();
                                }
                            }
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.add_space(24.0);
                            if circle_icon_button(
                                ui,
                                36.0,
                                if self.muted { IconKind::SpeakerOff } else { IconKind::SpeakerOn },
                                SURFACE_CONTROL,
                                SURFACE_HOVER,
                                if self.muted { INK_MUTED } else { INK_PRIMARY },
                                Some(HAIRLINE),
                                true,
                                if self.muted { "Unmute SFX" } else { "Mute SFX" },
                            )
                            .clicked()
                            {
                                self.muted = !self.muted;
                                audio::set_muted(self.muted);
                                self.persist_settings();
                            }

                            #[cfg(not(target_arch = "wasm32"))]
                            {
                                if ui
                                    .selectable_label(self.show_trainer, RichText::new("Trainer").size(12.5))
                                    .clicked()
                                {
                                    self.show_trainer = !self.show_trainer;
                                }
                            }
                        });
                    });
                });

                // Main Content Area
                let body_rect = Rect::from_min_max(
                    Pos2::new(rect.min.x, rect.min.y + 68.0),
                    rect.max,
                )
                .shrink2(Vec2::new(28.0, 18.0));

                ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                        let max_w = body_rect.width().min(1060.0);
                        let side_pad = ((body_rect.width() - max_w) * 0.5).max(0.0);
                        ui.horizontal(|ui| {
                            ui.add_space(side_pad);
                            ui.vertical(|ui| {
                                ui.set_width(max_w);
                                match self.lobby_tab {
                                    LobbyTab::QuickMatch => self.draw_quick_match_tab(ui, max_w),
                                    LobbyTab::Tournament => self.draw_tournament_tab(ui, max_w),
                                    LobbyTab::Rankings => self.draw_rankings_tab(ui, max_w),
                                }
                            });
                        });
                    });
                });
            });

        #[cfg(not(target_arch = "wasm32"))]
        if self.show_trainer {
            let mut open = self.show_trainer;
            egui::Window::new("GPU Trainer")
                .open(&mut open)
                .resizable(false)
                .default_width(310.0)
                .show(ctx, |ui| self.draw_trainer_contents(ui));
            self.show_trainer = open;
        }
    }

    fn draw_quick_match_tab(&mut self, ui: &mut egui::Ui, max_w: f32) {
        // 1. Dramatic Split Versus Stage Banner
        let vs_h = 114.0;
        let (vs_rect, _) = ui.allocate_exact_size(Vec2::new(max_w, vs_h), Sense::hover());
        let p = ui.painter();

        let half_w = (max_w - 64.0) * 0.5;
        let left_r = Rect::from_min_size(vs_rect.min, Vec2::new(half_w, vs_h));
        let right_r = Rect::from_min_size(Pos2::new(vs_rect.max.x - half_w, vs_rect.min.y), Vec2::new(half_w, vs_h));

        for (slot, card_r, accent, soft) in [
            (0usize, left_r, CORNER_A, CORNER_A_SOFT),
            (1usize, right_r, CORNER_B, CORNER_B_SOFT),
        ] {
            let resp = ui.interact(card_r, ui.scope_id().with(("vs_slot", slot)), Sense::click());
            let selected = self.picking_slot == slot;
            let fill = if selected { soft } else if resp.hovered() { SURFACE_ELEVATED } else { SURFACE_CARD };
            p.rect_filled(card_r, CornerRadius::same(14), fill);

            // Crisp architectural corner accent bar (no full border box!)
            let bar = if slot == 0 {
                Rect::from_min_size(card_r.min, Vec2::new(4.5, vs_h))
            } else {
                Rect::from_min_size(Pos2::new(card_r.max.x - 4.5, card_r.min.y), Vec2::new(4.5, vs_h))
            };
            p.rect_filled(bar, CornerRadius::same(2), accent);

            if selected {
                p.rect_stroke(card_r, CornerRadius::same(14), Stroke::new(1.5, accent), egui::StrokeKind::Inside);
            }

            let rig = &self.roster.rigs[self.fighter_idx[slot]];
            let elo = self.leaderboard.elo_for(&rig.id).unwrap_or(1500.0);

            let emblem_c = if slot == 0 {
                Pos2::new(card_r.min.x + 48.0, card_r.center().y)
            } else {
                Pos2::new(card_r.max.x - 48.0, card_r.center().y)
            };
            p.circle_filled(emblem_c, 26.0, rgba(255, 255, 255, 10));
            draw_fighter_emblem(p, emblem_c, 15.0, &rig.id, accent);

            let text_x = if slot == 0 { card_r.min.x + 90.0 } else { card_r.max.x - 90.0 };
            let align = if slot == 0 { Align2::LEFT_CENTER } else { Align2::RIGHT_CENTER };
            p.text(
                Pos2::new(text_x, card_r.center().y - 12.0),
                align,
                &rig.name.to_uppercase(),
                FontId::proportional(21.0),
                INK_PRIMARY,
            );
            p.text(
                Pos2::new(text_x, card_r.center().y + 16.0),
                align,
                &format!("{:.0} ELO", elo),
                FontId::monospace(13.5),
                ACCENT_GOLD,
            );

            if resp.clicked() {
                self.picking_slot = slot;
            }
        }

        // Center VS mark
        p.text(
            vs_rect.center(),
            Align2::CENTER_CENTER,
            "VS",
            FontId::proportional(20.0),
            INK_MUTED,
        );

        ui.add_space(18.0);

        // 2. Clean 5x3 Roster Grid
        let cols = 5usize;
        let gap = 10.0;
        let tile_w = (max_w - gap * (cols as f32 - 1.0)) / cols as f32;
        let tile_h = 78.0;

        for row in 0..3 {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for col in 0..cols {
                    let idx = row * cols + col;
                    if idx >= self.roster.rigs.len() {
                        continue;
                    }
                    let is_a = self.fighter_idx[0] == idx;
                    let is_b = self.fighter_idx[1] == idx;
                    let (t_rect, resp) = ui.allocate_exact_size(Vec2::new(tile_w, tile_h), Sense::click());
                    let tp = ui.painter();

                    let bg = if resp.hovered() {
                        SURFACE_HOVER
                    } else if is_a && is_b {
                        ACCENT_GOLD_SOFT
                    } else if is_a {
                        CORNER_A_SOFT
                    } else if is_b {
                        CORNER_B_SOFT
                    } else {
                        SURFACE_CARD
                    };
                    tp.rect_filled(t_rect, CornerRadius::same(11), bg);

                    if is_a {
                        tp.rect_filled(
                            Rect::from_min_size(t_rect.min, Vec2::new(t_rect.width(), 3.0)),
                            CornerRadius::same(2),
                            CORNER_A,
                        );
                    }
                    if is_b {
                        tp.rect_filled(
                            Rect::from_min_size(Pos2::new(t_rect.min.x, t_rect.max.y - 3.0), Vec2::new(t_rect.width(), 3.0)),
                            CornerRadius::same(2),
                            CORNER_B,
                        );
                    }

                    let rig = &self.roster.rigs[idx];
                    let elo = self.leaderboard.elo_for(&rig.id).unwrap_or(1500.0);
                    let emb_col = if is_a { CORNER_A } else if is_b { CORNER_B } else { INK_SECONDARY };
                    draw_fighter_emblem(tp, Pos2::new(t_rect.min.x + 26.0, t_rect.center().y), 11.5, &rig.id, emb_col);

                    tp.text(
                        Pos2::new(t_rect.min.x + 48.0, t_rect.center().y - 9.0),
                        Align2::LEFT_CENTER,
                        &rig.name,
                        FontId::proportional(13.0),
                        INK_PRIMARY,
                    );
                    tp.text(
                        Pos2::new(t_rect.min.x + 48.0, t_rect.center().y + 11.0),
                        Align2::LEFT_CENTER,
                        &format!("{:.0}", elo),
                        FontId::monospace(11.5),
                        ACCENT_GOLD,
                    );

                    if resp.clicked() {
                        self.fighter_idx[self.picking_slot] = idx;
                        self.picking_slot = 1 - self.picking_slot;
                    }
                }
            });
            ui.add_space(gap);
        }

        ui.add_space(12.0);

        // 3. Pre-Launch Settings Strip + Primary FIGHT CTA
        egui::Frame::new()
            .fill(SURFACE_CARD)
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(20, 14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 16.0;

                    let mut changed = false;
                    ui.label(RichText::new("Variance").size(12.5).color(INK_SECONDARY));
                    if ui
                        .add(
                            egui::Slider::new(&mut self.stochastic_temp, 0.0..=0.35)
                                .show_value(true)
                                .fixed_decimals(2),
                        )
                        .changed()
                    {
                        changed = true;
                    }

                    ui.label(RichText::new("Seed").size(12.5).color(INK_SECONDARY));
                    let mut seed_i = self.match_seed as i64;
                    if ui
                        .add(egui::DragValue::new(&mut seed_i).range(1..=999_999).speed(1))
                        .changed()
                    {
                        self.match_seed = seed_i.max(1) as u64;
                        changed = true;
                    }
                    if circle_icon_button(
                        ui,
                        32.0,
                        IconKind::Dice,
                        SURFACE_CONTROL,
                        SURFACE_HOVER,
                        INK_PRIMARY,
                        None,
                        true,
                        "Random seed",
                    )
                    .clicked()
                    {
                        self.match_seed = self.sim_rng.random_range(100..99_999);
                        changed = true;
                    }

                    let spd_txt = if (self.sim_speed - 1.0).abs() < 0.05 {
                        "1×".to_string()
                    } else {
                        format!("{:.1}×", self.sim_speed)
                    };
                    if ui
                        .button(RichText::new(spd_txt).monospace().size(12.5))
                        .on_hover_text("Simulation speed")
                        .clicked()
                    {
                        self.sim_speed = if self.sim_speed < 0.75 {
                            1.0
                        } else if self.sim_speed < 1.25 {
                            1.5
                        } else if self.sim_speed < 1.75 {
                            2.0
                        } else {
                            0.5
                        };
                        changed = true;
                    }

                    if circle_icon_button(
                        ui,
                        32.0,
                        IconKind::Orbit,
                        if self.camera.auto_orbit { ACCENT_GOLD_SOFT } else { SURFACE_CONTROL },
                        SURFACE_HOVER,
                        if self.camera.auto_orbit { ACCENT_GOLD } else { INK_SECONDARY },
                        None,
                        true,
                        "Slow camera orbit",
                    )
                    .clicked()
                    {
                        self.camera.auto_orbit = !self.camera.auto_orbit;
                        changed = true;
                    }

                    if changed {
                        self.persist_settings();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let fight_btn = egui::Button::new(
                            RichText::new("FIGHT")
                                .size(15.0)
                                .strong()
                                .color(Color32::from_rgb(14, 16, 22)),
                        )
                        .fill(ACCENT_GOLD)
                        .corner_radius(CornerRadius::same(10))
                        .min_size(Vec2::new(132.0, 40.0));
                        if ui.add(fight_btn).clicked() {
                            let pair = self.fighter_idx;
                            self.launch_match(pair, None, None);
                        }

                        if circle_icon_button(
                            ui,
                            40.0,
                            IconKind::Dice,
                            SURFACE_CONTROL,
                            SURFACE_HOVER,
                            INK_PRIMARY,
                            Some(HAIRLINE),
                            true,
                            "Random matchup",
                        )
                        .clicked()
                        {
                            let n = self.roster.rigs.len();
                            let a = self.sim_rng.random_range(0..n);
                            let mut b = self.sim_rng.random_range(0..n);
                            if b == a && n > 1 {
                                b = (a + 1 + self.sim_rng.random_range(0..n - 1)) % n;
                            }
                            self.fighter_idx = [a, b];
                        }
                    });
                });
            });
    }

    fn draw_tournament_tab(&mut self, ui: &mut egui::Ui, max_w: f32) {
        if !self.tournament.started {
            ui.horizontal(|ui| {
                for sz in [4usize, 8usize] {
                    let active = self.tournament.size == sz;
                    let btn = egui::Button::new(
                        RichText::new(format!("{sz} Fighters"))
                            .size(13.0)
                            .color(if active { Color32::from_rgb(14, 16, 22) } else { INK_PRIMARY }),
                    )
                    .fill(if active { ACCENT_GOLD } else { SURFACE_CONTROL });
                    if ui.add(btn).clicked() {
                        self.tournament.set_size(sz);
                    }
                }

                ui.add_space(10.0);
                if ui.button(RichText::new("Top ELO").size(12.5)).clicked() {
                    let mut ids: Vec<usize> = (0..self.roster.rigs.len()).collect();
                    ids.sort_by(|&a, &b| {
                        let ea = self.leaderboard.elo_for(&self.roster.rigs[a].id).unwrap_or(1500.0);
                        let eb = self.leaderboard.elo_for(&self.roster.rigs[b].id).unwrap_or(1500.0);
                        eb.partial_cmp(&ea).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    ids.truncate(self.tournament.size);
                    self.tournament.selected = ids;
                }
                if ui.button(RichText::new("Random Fill").size(12.5)).clicked() {
                    let mut ids: Vec<usize> = (0..self.roster.rigs.len()).collect();
                    for i in (1..ids.len()).rev() {
                        let j = self.sim_rng.random_range(0..=i);
                        ids.swap(i, j);
                    }
                    ids.truncate(self.tournament.size);
                    self.tournament.selected = ids;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let ready = self.tournament.selected.len() == self.tournament.size;
                    let start_btn = egui::Button::new(
                        RichText::new("START TOURNAMENT")
                            .size(13.5)
                            .strong()
                            .color(if ready { Color32::from_rgb(14, 16, 22) } else { INK_MUTED }),
                    )
                    .fill(if ready { ACCENT_GOLD } else { SURFACE_CONTROL })
                    .min_size(Vec2::new(165.0, 38.0));
                    if ui.add_enabled(ready, start_btn).clicked() {
                        self.tournament.start_bracket();
                    }
                    ui.label(
                        RichText::new(format!("{}/{}", self.tournament.selected.len(), self.tournament.size))
                            .monospace()
                            .size(13.5)
                            .color(if ready { ACCENT_GOLD } else { INK_SECONDARY }),
                    );
                });
            });

            ui.add_space(16.0);

            // 5x3 Entrant Selection Grid
            let cols = 5usize;
            let gap = 10.0;
            let tile_w = (max_w - gap * (cols as f32 - 1.0)) / cols as f32;
            let tile_h = 74.0;
            for row in 0..3 {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for col in 0..cols {
                        let idx = row * cols + col;
                        if idx >= self.roster.rigs.len() {
                            continue;
                        }
                        let seed_pos = self.tournament.selected.iter().position(|&x| x == idx);
                        let (t_rect, resp) = ui.allocate_exact_size(Vec2::new(tile_w, tile_h), Sense::click());
                        let tp = ui.painter();
                        let bg = if seed_pos.is_some() {
                            ACCENT_GOLD_SOFT
                        } else if resp.hovered() {
                            SURFACE_HOVER
                        } else {
                            SURFACE_CARD
                        };
                        tp.rect_filled(t_rect, CornerRadius::same(11), bg);
                        if seed_pos.is_some() {
                            tp.rect_stroke(t_rect, CornerRadius::same(11), Stroke::new(1.3, ACCENT_GOLD), egui::StrokeKind::Inside);
                        }

                        let rig = &self.roster.rigs[idx];
                        let elo = self.leaderboard.elo_for(&rig.id).unwrap_or(1500.0);
                        draw_fighter_emblem(
                            tp,
                            Pos2::new(t_rect.min.x + 26.0, t_rect.center().y),
                            11.5,
                            &rig.id,
                            if seed_pos.is_some() { ACCENT_GOLD } else { INK_SECONDARY },
                        );
                        tp.text(
                            Pos2::new(t_rect.min.x + 48.0, t_rect.center().y - 9.0),
                            Align2::LEFT_CENTER,
                            &rig.name,
                            FontId::proportional(13.0),
                            INK_PRIMARY,
                        );
                        tp.text(
                            Pos2::new(t_rect.min.x + 48.0, t_rect.center().y + 11.0),
                            Align2::LEFT_CENTER,
                            &format!("{:.0}", elo),
                            FontId::monospace(11.5),
                            INK_SECONDARY,
                        );
                        if let Some(pos) = seed_pos {
                            tp.text(
                                Pos2::new(t_rect.max.x - 10.0, t_rect.min.y + 14.0),
                                Align2::RIGHT_CENTER,
                                &format!("#{}", pos + 1),
                                FontId::monospace(11.0),
                                ACCENT_GOLD,
                            );
                        }

                        if resp.clicked() {
                            self.tournament.toggle_entrant(idx);
                        }
                    }
                });
                ui.add_space(gap);
            }
            return;
        }

        // Active Tournament Bracket View
        let next_bout = self.tournament.next_playable_bout();
        ui.horizontal(|ui| {
            if let Some(champ) = self.tournament.champion {
                ui.label(
                    RichText::new(format!("CHAMPION: {}", self.roster.rigs[champ].name.to_uppercase()))
                        .size(18.0)
                        .strong()
                        .color(ACCENT_GOLD),
                );
            } else if let Some((r, m, a, b)) = next_bout {
                let lbl = self.tournament.bout_label(r, m);
                ui.label(
                    RichText::new(format!(
                        "{lbl}  ·  {} vs {}",
                        self.roster.rigs[a].name,
                        self.roster.rigs[b].name
                    ))
                    .size(15.0)
                    .color(INK_PRIMARY),
                );
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button(RichText::new("New Bracket").size(12.5)).clicked() {
                    self.tournament.reset();
                }
                if let Some((r, m, a, b)) = next_bout {
                    if ui.button(RichText::new("Sim All").size(12.5)).clicked() {
                        while let Some((rr, mm, aa, bb)) = self.tournament.next_playable_bout() {
                            self.simulate_bout_headless(rr, mm, aa, bb);
                        }
                    }
                    if ui.button(RichText::new("Sim Bout").size(12.5)).clicked() {
                        self.simulate_bout_headless(r, m, a, b);
                    }
                    let watch_btn = egui::Button::new(
                        RichText::new("WATCH BOUT")
                            .size(13.5)
                            .strong()
                            .color(Color32::from_rgb(14, 16, 22)),
                    )
                    .fill(ACCENT_GOLD);
                    if ui.add(watch_btn).clicked() {
                        let next_s = self.match_seed.wrapping_add(1);
                        self.launch_match([a, b], Some((r, m)), Some(next_s));
                    }
                }
            });
        });

        ui.add_space(16.0);

        // Visual Single-Elimination Bracket Canvas
        let canvas_h = if self.tournament.size == 8 { 440.0 } else { 290.0 };
        let (rect, _) = ui.allocate_exact_size(Vec2::new(max_w, canvas_h), Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(16), SURFACE_CARD);

        let num_rounds = self.tournament.rounds.len();
        if num_rounds == 0 {
            return;
        }
        let col_w = (rect.width() - 48.0) / (num_rounds as f32 + 0.65);
        let box_w = (col_w - 36.0).clamp(150.0, 220.0);
        let box_h = 62.0;

        let mut centers: Vec<Vec<Pos2>> = Vec::with_capacity(num_rounds);
        for (r_idx, round) in self.tournament.rounds.iter().enumerate() {
            let mut r_centers = Vec::with_capacity(round.len());
            let x = rect.min.x + 28.0 + r_idx as f32 * col_w;
            let title = if r_idx + 1 == num_rounds {
                "FINAL"
            } else if r_idx + 2 == num_rounds {
                "SEMIFINALS"
            } else {
                "QUARTERFINALS"
            };
            p.text(
                Pos2::new(x + box_w * 0.5, rect.min.y + 22.0),
                Align2::CENTER_CENTER,
                title,
                FontId::proportional(11.0),
                INK_MUTED,
            );

            let top_pad = 44.0;
            let usable_h = rect.height() - top_pad - 20.0;
            for m_idx in 0..round.len() {
                let cy = if r_idx == 0 {
                    rect.min.y + top_pad + usable_h * ((m_idx as f32 + 0.5) / round.len() as f32)
                } else {
                    let c0 = centers[r_idx - 1][m_idx * 2].y;
                    let c1 = centers[r_idx - 1][m_idx * 2 + 1].y;
                    0.5 * (c0 + c1)
                };
                r_centers.push(Pos2::new(x + box_w * 0.5, cy));
            }
            centers.push(r_centers);
        }

        // Draw crisp orthogonal bracket connectors
        for r_idx in 0..num_rounds.saturating_sub(1) {
            for m_idx in 0..centers[r_idx].len() {
                let src = centers[r_idx][m_idx];
                let dst = centers[r_idx + 1][m_idx / 2];
                let x_src = src.x + box_w * 0.5;
                let x_dst = dst.x - box_w * 0.5;
                let x_mid = 0.5 * (x_src + x_dst);
                let line_col = if self.tournament.rounds[r_idx][m_idx].winner.is_some() {
                    rgba(234, 186, 98, 120)
                } else {
                    HAIRLINE_STRONG
                };
                let st = Stroke::new(1.5, line_col);
                p.line_segment([Pos2::new(x_src, src.y), Pos2::new(x_mid, src.y)], st);
                p.line_segment([Pos2::new(x_mid, src.y), Pos2::new(x_mid, dst.y)], st);
                p.line_segment([Pos2::new(x_mid, dst.y), Pos2::new(x_dst, dst.y)], st);
            }
        }

        // Draw match boxes
        let mut clicked_bout: Option<(usize, usize, usize, usize)> = None;
        for (r_idx, round) in self.tournament.rounds.iter().enumerate() {
            for (m_idx, m) in round.iter().enumerate() {
                let c = centers[r_idx][m_idx];
                let m_rect = Rect::from_center_size(c, Vec2::new(box_w, box_h));
                let is_next = next_bout.map(|(rr, mm, _, _)| rr == r_idx && mm == m_idx).unwrap_or(false);
                let resp = ui.interact(m_rect, ui.scope_id().with(("brk", r_idx, m_idx)), Sense::click());

                let fill = if is_next {
                    ACCENT_GOLD_SOFT
                } else if resp.hovered() && m.winner.is_none() && m.fighter_a.is_some() && m.fighter_b.is_some() {
                    SURFACE_HOVER
                } else {
                    SURFACE_ELEVATED
                };
                p.rect_filled(m_rect, CornerRadius::same(9), fill);
                p.rect_stroke(
                    m_rect,
                    CornerRadius::same(9),
                    Stroke::new(if is_next { 1.5 } else { 1.0 }, if is_next { ACCENT_GOLD } else { HAIRLINE }),
                    egui::StrokeKind::Inside,
                );
                p.line_segment(
                    [Pos2::new(m_rect.min.x + 8.0, c.y), Pos2::new(m_rect.max.x - 8.0, c.y)],
                    Stroke::new(1.0, HAIRLINE),
                );

                for (slot, fid_opt) in [(0, m.fighter_a), (1, m.fighter_b)] {
                    let row_y = if slot == 0 { c.y - 15.0 } else { c.y + 15.0 };
                    let Some(f_idx) = fid_opt else {
                        p.text(Pos2::new(m_rect.min.x + 12.0, row_y), Align2::LEFT_CENTER, "TBD", FontId::proportional(12.0), INK_MUTED);
                        continue;
                    };
                    let rig = &self.roster.rigs[f_idx];
                    let won = m.winner == Some(f_idx);
                    let lost = m.winner.is_some() && !won;
                    let col = if won { ACCENT_GOLD } else if lost { INK_MUTED } else { INK_PRIMARY };
                    p.text(
                        Pos2::new(m_rect.min.x + 12.0, row_y),
                        Align2::LEFT_CENTER,
                        &rig.name,
                        FontId::proportional(12.5),
                        col,
                    );
                    if won {
                        if let Some(rsn) = &m.reason {
                            p.text(
                                Pos2::new(m_rect.max.x - 10.0, row_y),
                                Align2::RIGHT_CENTER,
                                rsn,
                                FontId::monospace(10.5),
                                ACCENT_GOLD,
                            );
                        }
                    }
                }

                if resp.clicked() && m.winner.is_none() {
                    if let (Some(a), Some(b)) = (m.fighter_a, m.fighter_b) {
                        clicked_bout = Some((r_idx, m_idx, a, b));
                    }
                }
            }
        }

        // Champion Crown Node on the right
        if let Some(final_c) = centers.last().and_then(|v| v.first()).copied() {
            let cx = final_c.x + box_w * 0.5 + 78.0;
            let trophy_c = Pos2::new(cx, final_c.y);
            p.line_segment(
                [Pos2::new(final_c.x + box_w * 0.5, final_c.y), Pos2::new(cx - 28.0, final_c.y)],
                Stroke::new(1.5, if self.tournament.champion.is_some() { ACCENT_GOLD } else { HAIRLINE_STRONG }),
            );
            p.circle_filled(trophy_c, 26.0, if self.tournament.champion.is_some() { ACCENT_GOLD_SOFT } else { SURFACE_ELEVATED });
            draw_icon(p, trophy_c, 13.0, IconKind::Trophy, if self.tournament.champion.is_some() { ACCENT_GOLD } else { INK_MUTED });
            if let Some(champ) = self.tournament.champion {
                p.text(
                    Pos2::new(cx, final_c.y + 42.0),
                    Align2::CENTER_CENTER,
                    &self.roster.rigs[champ].name.to_uppercase(),
                    FontId::proportional(12.5),
                    ACCENT_GOLD,
                );
            }
        }

        if let Some((r, m, a, b)) = clicked_bout {
            let next_s = self.match_seed.wrapping_add(1);
            self.launch_match([a, b], Some((r, m)), Some(next_s));
        }
    }

    fn draw_rankings_tab(&mut self, ui: &mut egui::Ui, max_w: f32) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("ELO STANDINGS").size(16.0).strong().color(INK_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if circle_icon_button(
                    ui,
                    34.0,
                    IconKind::Refresh,
                    SURFACE_CONTROL,
                    SURFACE_HOVER,
                    INK_PRIMARY,
                    None,
                    true,
                    "Refresh standings",
                )
                .clicked()
                {
                    self.leaderboard.refresh();
                }
            });
        });
        ui.add_space(12.0);

        if self.leaderboard.data.fighters.is_empty() {
            ui.label(RichText::new("Loading standings...").size(13.5).color(INK_SECONDARY));
            return;
        }

        let left_w = (max_w * 0.64).min(680.0);
        let right_w = (max_w - left_w - 20.0).max(220.0);

        ui.horizontal_top(|ui| {
            // Left: Clean Editorial Standings Table
            egui::Frame::new()
                .fill(SURFACE_CARD)
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                    ui.set_width(left_w - 36.0);
                    let max_elo = self
                        .leaderboard
                        .data
                        .fighters
                        .iter()
                        .map(|f| f.elo)
                        .fold(1550.0f32, f32::max);
                    let min_elo = self
                        .leaderboard
                        .data
                        .fighters
                        .iter()
                        .map(|f| f.elo)
                        .fold(1450.0f32, f32::min);
                    let span = (max_elo - min_elo).max(60.0);

                    ui.horizontal(|ui| {
                        ui.add_sized([28.0, 20.0], egui::Label::new(RichText::new("#").monospace().size(11.0).color(INK_MUTED)));
                        ui.add_sized([165.0, 20.0], egui::Label::new(RichText::new("FIGHTER").size(11.0).color(INK_MUTED)));
                        ui.add_sized([155.0, 20.0], egui::Label::new(RichText::new("ELO").monospace().size(11.0).color(INK_MUTED)));
                        ui.add_sized([84.0, 20.0], egui::Label::new(RichText::new("W-L-D").monospace().size(11.0).color(INK_MUTED)));
                        ui.add_sized([48.0, 20.0], egui::Label::new(RichText::new("KO").monospace().size(11.0).color(INK_MUTED)));
                    });
                    ui.add_space(4.0);

                    for (rank, f) in self.leaderboard.data.fighters.iter().enumerate() {
                        let rank_col = match rank {
                            0 => ACCENT_GOLD,
                            1 => Color32::from_rgb(206, 212, 224),
                            2 => Color32::from_rgb(198, 138, 92),
                            _ => INK_MUTED,
                        };
                        ui.horizontal(|ui| {
                            ui.add_sized(
                                [28.0, 28.0],
                                egui::Label::new(RichText::new(format!("{}", rank + 1)).monospace().size(13.0).color(rank_col)),
                            );
                            ui.add_sized(
                                [165.0, 28.0],
                                egui::Label::new(RichText::new(&f.name).size(13.5).color(INK_PRIMARY)).truncate(),
                            );
                            let (bar_r, _) = ui.allocate_exact_size(Vec2::new(155.0, 28.0), Sense::hover());
                            let bp = ui.painter();
                            bp.text(
                                Pos2::new(bar_r.min.x, bar_r.center().y),
                                Align2::LEFT_CENTER,
                                &format!("{:.0}", f.elo),
                                FontId::monospace(13.5),
                                ACCENT_GOLD,
                            );
                            let track = Rect::from_min_size(Pos2::new(bar_r.min.x + 52.0, bar_r.center().y - 3.0), Vec2::new(92.0, 6.0));
                            bp.rect_filled(track, 3.0, rgba(255, 255, 255, 14));
                            let frac = ((f.elo - min_elo) / span).clamp(0.08, 1.0);
                            bp.rect_filled(
                                Rect::from_min_size(track.min, Vec2::new(track.width() * frac, 6.0)),
                                3.0,
                                if rank == 0 { ACCENT_GOLD } else { CORNER_A },
                            );

                            ui.add_sized(
                                [84.0, 28.0],
                                egui::Label::new(
                                    RichText::new(format!("{}-{}-{}", f.wins, f.losses, f.draws))
                                        .monospace()
                                        .size(12.5)
                                        .color(INK_SECONDARY),
                                ),
                            );
                            ui.add_sized(
                                [48.0, 28.0],
                                egui::Label::new(
                                    RichText::new(format!("{}", f.kos + f.ringouts))
                                        .monospace()
                                        .size(12.5)
                                        .color(INK_SECONDARY),
                                ),
                            );
                        });
                    }
                    });
                });

            ui.add_space(16.0);

            // Right: Recent Bouts
            egui::Frame::new()
                .fill(SURFACE_CARD)
                .corner_radius(CornerRadius::same(14))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    ui.vertical(|ui| {
                    ui.set_width(right_w - 36.0);
                    ui.label(RichText::new("RECENT BOUTS").size(11.5).color(INK_MUTED));
                    ui.add_space(10.0);
                    for m in self.leaderboard.data.recent.iter().take(12) {
                        let n0 = self.roster.rigs.iter().find(|r| r.id == m.fighter0).map(|r| r.name.as_str()).unwrap_or(&m.fighter0);
                        let n1 = self.roster.rigs.iter().find(|r| r.id == m.fighter1).map(|r| r.name.as_str()).unwrap_or(&m.fighter1);
                        let (title, tag) = match m.winner {
                            Some(0) => (format!("{n0} def. {n1}"), format!("{} · {:.1}s", m.reason, m.duration)),
                            Some(1) => (format!("{n1} def. {n0}"), format!("{} · {:.1}s", m.reason, m.duration)),
                            _ => (format!("{n0} vs {n1}"), format!("Draw · {:.1}s", m.duration)),
                        };
                        ui.label(RichText::new(title).size(12.5).color(INK_PRIMARY));
                        ui.label(RichText::new(tag).monospace().size(11.0).color(INK_MUTED));
                        ui.add_space(7.0);
                    }
                    });
                });
        });
    }

    // -------------------------------------------------------------------------
    // MODERN FIGHTING-GAME IN-ARENA HUD (2XKO / GUILTY GEAR STRIVE / SF6 STYLE)
    // -------------------------------------------------------------------------

    fn draw_modern_health_bar(
        painter: &egui::Painter,
        rect: Rect,
        actual_frac: f32,
        trail_frac: f32,
        fill_main: Color32,
        align_right: bool,
        pulse_t: f32,
    ) {
        let slant = 10.0;
        let poly = |x0: f32, x1: f32, y0: f32, y1: f32| -> Vec<Pos2> {
            if align_right {
                vec![
                    Pos2::new(x0 + slant, y0),
                    Pos2::new(x1, y0),
                    Pos2::new(x1 - slant, y1),
                    Pos2::new(x0, y1),
                ]
            } else {
                vec![
                    Pos2::new(x0, y0),
                    Pos2::new(x1 - slant, y0),
                    Pos2::new(x1, y1),
                    Pos2::new(x0 + slant, y1),
                ]
            }
        };

        // Clean flat dark matte track (NO glossy bevel plastic highlight!)
        let bg_pts = poly(rect.min.x, rect.max.x, rect.min.y, rect.max.y);
        painter.add(Shape::convex_polygon(bg_pts, rgba(10, 12, 17, 215), Stroke::NONE));

        let draw_fill = |frac: f32, col: Color32| {
            let f = frac.clamp(0.0, 1.0);
            let w = rect.width() * f;
            if w <= 2.0 {
                return;
            }
            let (x0, x1) = if align_right {
                (rect.max.x - w, rect.max.x)
            } else {
                (rect.min.x, rect.min.x + w)
            };
            let pts = poly(x0, x1, rect.min.y + 1.5, rect.max.y - 1.5);
            painter.add(Shape::convex_polygon(pts, col, Stroke::NONE));
        };

        // Crisp matte gold damage-drain trail
        draw_fill(trail_frac, rgba(242, 206, 134, 195));

        // Flat modern high-contrast fill (subtle pulse under 25% HP)
        let active_col = if actual_frac < 0.25 && actual_frac > 0.0 {
            let k = 0.5 + 0.5 * (pulse_t * 10.0).sin();
            Color32::from_rgb(
                (fill_main.r() as f32 + (255.0 - fill_main.r() as f32) * 0.28 * k) as u8,
                (fill_main.g() as f32 * (1.0 - 0.15 * k)) as u8,
                (fill_main.b() as f32 * (1.0 - 0.15 * k)) as u8,
            )
        } else {
            fill_main
        };
        draw_fill(actual_frac, active_col);

        // Razor-thin 25% / 50% / 75% architectural notches
        for k in 1..=3 {
            let t = k as f32 * 0.25;
            let x_top = rect.min.x + rect.width() * t;
            let dx = if align_right { -slant } else { slant };
            painter.line_segment(
                [Pos2::new(x_top, rect.min.y + 1.5), Pos2::new(x_top + dx * 0.5, rect.max.y - 1.5)],
                Stroke::new(1.5, rgba(10, 12, 17, 195)),
            );
        }
    }

    fn draw_kinetic_ko_slash(&self, painter: &egui::Painter, vp: Rect, reason: WinReason, winner_name: Option<&str>, prog: f32) {
        let enter = (prog * 7.5).min(1.0);
        let ease = 1.0 - (1.0 - enter).powi(3);
        let cy = vp.center().y - 18.0;
        let band_h = 84.0 * ease;
        let tilt = 18.0;

        // Angled full-width dark cinema slash ribbon (Guilty Gear / Tekken 8 impact style)
        let ribbon = vec![
            Pos2::new(vp.min.x, cy - band_h * 0.5 + tilt),
            Pos2::new(vp.max.x, cy - band_h * 0.5 - tilt),
            Pos2::new(vp.max.x, cy + band_h * 0.5 - tilt),
            Pos2::new(vp.min.x, cy + band_h * 0.5 + tilt),
        ];
        painter.add(Shape::convex_polygon(ribbon, rgba(9, 11, 16, 224), Stroke::NONE));

        // Crisp accent slash edges top & bottom
        let accent = match reason {
            WinReason::RingOut => CORNER_A,
            WinReason::Destruction => CORNER_B,
            _ => ACCENT_GOLD,
        };
        painter.line_segment(
            [Pos2::new(vp.min.x, cy - band_h * 0.5 + tilt), Pos2::new(vp.max.x, cy - band_h * 0.5 - tilt)],
            Stroke::new(2.5, accent),
        );
        painter.line_segment(
            [Pos2::new(vp.min.x, cy + band_h * 0.5 + tilt), Pos2::new(vp.max.x, cy + band_h * 0.5 - tilt)],
            Stroke::new(2.5, ACCENT_GOLD),
        );

        let title = match reason {
            WinReason::RingOut => "RING-OUT",
            WinReason::Destruction => "KNOCKOUT",
            WinReason::Draw => "DRAW",
            _ => "FINISH",
        };
        let scale_punch = 1.0 + (1.0 - ease) * 0.42;
        let font_sz = 54.0 * scale_punch;
        let title_pos = Pos2::new(vp.center().x, cy - 6.0);

        painter.text(
            title_pos + Vec2::new(4.0, 4.0),
            Align2::CENTER_CENTER,
            title,
            FontId::proportional(font_sz),
            rgba(0, 0, 0, 210),
        );
        painter.text(
            title_pos + Vec2::new(-2.0, 0.0),
            Align2::CENTER_CENTER,
            title,
            FontId::proportional(font_sz),
            accent,
        );
        painter.text(
            title_pos,
            Align2::CENTER_CENTER,
            title,
            FontId::proportional(font_sz),
            INK_PRIMARY,
        );

        if let Some(w_name) = winner_name {
            painter.text(
                Pos2::new(vp.center().x, cy + 30.0),
                Align2::CENTER_CENTER,
                &format!("{} WINS", w_name.to_uppercase()),
                FontId::monospace(14.0),
                ACCENT_GOLD,
            );
        }
    }

    fn draw_broadcast_hud(&self, ctx: &egui::Context, vp: Rect) {
        let snap = &self.snapshot;
        let t0 = &snap.telemetry[0];
        let t1 = &snap.telemetry[1];
        let rig0 = &self.roster.rigs[self.fighter_idx[0]];
        let rig1 = &self.roster.rigs[self.fighter_idx[1]];

        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("broadcast_hud"),
        ));

        // Soft top scrim
        let scrim_h = 92.0;
        for i in 0..6 {
            let f0 = i as f32 / 6.0;
            let f1 = (i + 1) as f32 / 6.0;
            let alpha = ((1.0 - f0).powi(2) * 145.0) as u8;
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(vp.min.x, vp.min.y + scrim_h * f0),
                    Pos2::new(vp.max.x, vp.min.y + scrim_h * f1),
                ),
                CornerRadius::ZERO,
                rgba(6, 8, 12, alpha),
            );
        }

        // Slow-Mo Final Hit Cutscene: Cinema letterbox + Full-Width Kinetic KO Slash!
        if self.ko_cutscene_timer > 0.0 {
            let prog = 1.0 - (self.ko_cutscene_timer / self.ko_cutscene_duration).clamp(0.0, 1.0);
            let bar_frac = (prog * 6.0).min(1.0) * (1.0 - ((prog - 0.85) / 0.15).clamp(0.0, 1.0));
            let bar_h = 58.0 * bar_frac.max(0.18);
            painter.rect_filled(
                Rect::from_min_max(vp.min, Pos2::new(vp.max.x, vp.min.y + bar_h)),
                CornerRadius::ZERO,
                Color32::from_rgb(5, 6, 9),
            );
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(vp.min.x, vp.max.y - bar_h), vp.max),
                CornerRadius::ZERO,
                Color32::from_rgb(5, 6, 9),
            );
            if self.ko_flash_alpha > 0.01 {
                painter.rect_filled(
                    vp,
                    CornerRadius::ZERO,
                    rgba(255, 244, 224, (self.ko_flash_alpha * 115.0) as u8),
                );
            }
            if let Some(res) = &snap.result {
                let w_name = res.winner.map(|w| res.telemetry[w].display_name.as_str());
                self.draw_kinetic_ko_slash(&painter, vp, res.reason, w_name, prog);
            }
            return;
        }

        let cx = vp.center().x;
        let bar_w = ((vp.width() - 200.0) * 0.37).clamp(210.0, 410.0);
        let bar_h = 12.0;
        let bar_y = vp.min.y + 46.0;
        let center_gap = 48.0;

        let left_bar = Rect::from_min_size(Pos2::new(cx - center_gap - bar_w, bar_y), Vec2::new(bar_w, bar_h));
        let right_bar = Rect::from_min_size(Pos2::new(cx + center_gap, bar_y), Vec2::new(bar_w, bar_h));

        let draw_txt = |pos: Pos2, align: Align2, text: &str, font: FontId, col: Color32| {
            painter.text(pos + Vec2::new(0.0, 1.5), align, text, font.clone(), rgba(0, 0, 0, 185));
            painter.text(pos, align, text, font, col);
        };

        // Tournament Round Label (when inside a tournament bout)
        if let Some((r_idx, m_idx)) = self.in_tournament_bout {
            let lbl = self.tournament.bout_label(r_idx, m_idx);
            draw_txt(
                Pos2::new(cx, vp.min.y + 15.0),
                Align2::CENTER_CENTER,
                &lbl,
                FontId::monospace(11.0),
                ACCENT_GOLD,
            );
        }

        // Left Fighter: ONLY bold Name + clean ELO pill (zero parts/type/dmg bloat!)
        draw_txt(
            Pos2::new(left_bar.min.x + 2.0, bar_y - 8.0),
            Align2::LEFT_BOTTOM,
            &t0.display_name.to_uppercase(),
            FontId::proportional(19.0),
            INK_PRIMARY,
        );
        if let Some(elo0) = self.leaderboard.elo_for(&rig0.id) {
            draw_txt(
                Pos2::new(left_bar.max.x - 6.0, bar_y - 8.0),
                Align2::RIGHT_BOTTOM,
                &format!("{:.0}", elo0),
                FontId::monospace(13.0),
                ACCENT_GOLD,
            );
        }
        Self::draw_modern_health_bar(
            &painter,
            left_bar,
            t0.core_hp / t0.max_core_hp,
            self.display_hp[0] / t0.max_core_hp,
            CORNER_A,
            false,
            self.app_time,
        );

        // Right Fighter: symmetric mirror — ONLY bold Name + clean ELO
        draw_txt(
            Pos2::new(right_bar.max.x - 2.0, bar_y - 8.0),
            Align2::RIGHT_BOTTOM,
            &t1.display_name.to_uppercase(),
            FontId::proportional(19.0),
            INK_PRIMARY,
        );
        if let Some(elo1) = self.leaderboard.elo_for(&rig1.id) {
            draw_txt(
                Pos2::new(right_bar.min.x + 6.0, bar_y - 8.0),
                Align2::LEFT_BOTTOM,
                &format!("{:.0}", elo1),
                FontId::monospace(13.0),
                ACCENT_GOLD,
            );
        }
        Self::draw_modern_health_bar(
            &painter,
            right_bar,
            t1.core_hp / t1.max_core_hp,
            self.display_hp[1] / t1.max_core_hp,
            CORNER_B,
            true,
            self.app_time,
        );

        // Clean Open Digital Timer (Guilty Gear Strive / 2XKO style — NO clunky circle!)
        let rem = (snap.max_duration_secs - snap.time_secs).max(0.0);
        let frac = (rem / snap.max_duration_secs.max(1.0)).clamp(0.0, 1.0);
        let timer_col = if rem < 8.0 || snap.sudden_death { ACCENT_GOLD } else { INK_PRIMARY };
        draw_txt(
            Pos2::new(cx, bar_y + 2.0),
            Align2::CENTER_CENTER,
            &format!("{:02}", rem.ceil() as u32),
            FontId::monospace(30.0),
            timer_col,
        );
        // Razor-thin timer progress bar underneath digits
        let u_w = 52.0;
        let u_y = bar_y + 21.0;
        painter.rect_filled(
            Rect::from_center_size(Pos2::new(cx, u_y), Vec2::new(u_w, 2.5)),
            1.5,
            rgba(255, 255, 255, 22),
        );
        painter.rect_filled(
            Rect::from_center_size(Pos2::new(cx, u_y), Vec2::new(u_w * frac, 2.5)),
            1.5,
            timer_col,
        );

        // 3D-projected floating damage & break popups
        for pop in &self.popups {
            if let Some(sp) = self.camera.project_to_screen(pop.world_pos, vp) {
                let fade = (1.0 - (pop.age / pop.max_age).powi(2)).clamp(0.0, 1.0);
                let a = (fade * 255.0) as u8;
                let col = rgba(pop.color.r(), pop.color.g(), pop.color.b(), a);
                let sh = rgba(0, 0, 0, (fade * 190.0) as u8);
                let font = FontId::proportional(pop.size);
                painter.text(sp + Vec2::new(0.0, 2.0), Align2::CENTER_CENTER, &pop.text, font.clone(), sh);
                painter.text(sp, Align2::CENTER_CENTER, &pop.text, font, col);
            }
        }
    }

    fn draw_floating_icon_controls(&mut self, ctx: &egui::Context) {
        if self.ko_cutscene_timer > 0.0 {
            return;
        }

        // Floating Hero Play/Pause centered at bottom, flanked symmetrically by crisp icon buttons!
        egui::Area::new(egui::Id::unique("floating_icon_dock"))
            .anchor(Align2::CENTER_BOTTOM, Vec2::new(0.0, -22.0))
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;

                    // Left flank: Back to Lobby/Bracket + Rematch
                    if circle_icon_button(
                        ui,
                        40.0,
                        IconKind::Back,
                        SURFACE_ELEVATED,
                        SURFACE_HOVER,
                        INK_PRIMARY,
                        Some(HAIRLINE),
                        true,
                        if self.in_tournament_bout.is_some() { "Back to Bracket" } else { "Back to Lobby" },
                    )
                    .clicked()
                    {
                        self.screen = AppScreen::Lobby;
                        self.lobby_tab = if self.in_tournament_bout.is_some() {
                            LobbyTab::Tournament
                        } else {
                            LobbyTab::QuickMatch
                        };
                    }

                    if circle_icon_button(
                        ui,
                        40.0,
                        IconKind::Rematch,
                        SURFACE_ELEVATED,
                        SURFACE_HOVER,
                        INK_PRIMARY,
                        Some(HAIRLINE),
                        true,
                        "Rematch (next seed)",
                    )
                    .clicked()
                    {
                        let s = self.match_seed.wrapping_add(1);
                        self.restart_match(Some(s));
                        audio::play_bell();
                    }

                    ui.add_space(4.0);

                    // Center Hero Floating Play/Pause Button (prominent circular accent!)
                    let play_icon = if self.paused { IconKind::Play } else { IconKind::Pause };
                    if circle_icon_button(
                        ui,
                        54.0,
                        play_icon,
                        ACCENT_GOLD,
                        Color32::from_rgb(246, 204, 122),
                        Color32::from_rgb(14, 16, 22),
                        None,
                        true,
                        if self.paused { "Resume" } else { "Pause" },
                    )
                    .clicked()
                    {
                        self.paused = !self.paused;
                    }

                    ui.add_space(4.0);

                    // Right flank: Finish (fast-forward) + Speed + SFX
                    if circle_icon_button(
                        ui,
                        40.0,
                        IconKind::Finish,
                        SURFACE_ELEVATED,
                        SURFACE_HOVER,
                        ACCENT_GOLD,
                        Some(HAIRLINE),
                        !self.sim.is_done(),
                        "Finish match instantly",
                    )
                    .clicked()
                    {
                        self.finish_match_now();
                    }

                    let spd_txt = if (self.sim_speed - 1.0).abs() < 0.05 {
                        "1×".to_string()
                    } else {
                        format!("{:.1}×", self.sim_speed)
                    };
                    let (s_rect, s_resp) = ui.allocate_exact_size(Vec2::splat(40.0), Sense::click());
                    let sp = ui.painter();
                    sp.circle_filled(s_rect.center() + Vec2::new(0.0, 2.5), 20.0, Color32::from_black_alpha(105));
                    sp.circle_filled(
                        s_rect.center(),
                        20.0,
                        if s_resp.hovered() { SURFACE_HOVER } else { SURFACE_ELEVATED },
                    );
                    sp.circle_stroke(s_rect.center(), 19.5, Stroke::new(1.0, HAIRLINE));
                    sp.text(s_rect.center(), Align2::CENTER_CENTER, &spd_txt, FontId::monospace(12.0), INK_PRIMARY);
                    if s_resp.on_hover_text("Playback speed").clicked() {
                        self.sim_speed = if self.sim_speed < 0.75 {
                            1.0
                        } else if self.sim_speed < 1.25 {
                            1.5
                        } else if self.sim_speed < 1.75 {
                            2.0
                        } else {
                            0.5
                        };
                        self.persist_settings();
                    }

                    if circle_icon_button(
                        ui,
                        40.0,
                        if self.muted { IconKind::SpeakerOff } else { IconKind::SpeakerOn },
                        SURFACE_ELEVATED,
                        SURFACE_HOVER,
                        if self.muted { INK_MUTED } else { INK_PRIMARY },
                        Some(HAIRLINE),
                        true,
                        if self.muted { "Unmute SFX" } else { "Mute SFX" },
                    )
                    .clicked()
                    {
                        self.muted = !self.muted;
                        audio::set_muted(self.muted);
                        self.persist_settings();
                    }
                });
            });
    }

    fn draw_victory_overlay(&mut self, ctx: &egui::Context, vp: Rect) {
        if self.ko_cutscene_timer > 0.0 {
            return;
        }
        let Some(res) = self.snapshot.result.clone() else {
            return;
        };

        // Persistent crisp kinetic banner right above the floating action icons
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::unique("victory_slash"),
        ));
        let w_name = res.winner.map(|w| res.telemetry[w].display_name.as_str());
        self.draw_kinetic_ko_slash(&painter, vp, res.reason, w_name, 1.0);

        if self.draw_rematch_timer > 0.0 {
            painter.text(
                Pos2::new(vp.center().x, vp.center().y + 56.0),
                Align2::CENTER_CENTER,
                "OVERTIME REMATCH...",
                FontId::monospace(13.0),
                ACCENT_GOLD,
            );
            return;
        }

        let mut go_lobby = false;
        let mut do_rematch = false;
        let mut go_next_bout = None;

        egui::Area::new(egui::Id::unique("victory_actions"))
            .anchor(Align2::CENTER_CENTER, Vec2::new(0.0, 68.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    if self.in_tournament_bout.is_some() {
                        if let Some((r, m, a, b)) = self.tournament.next_playable_bout() {
                            let next_btn = egui::Button::new(
                                RichText::new("NEXT BOUT")
                                    .size(14.0)
                                    .strong()
                                    .color(Color32::from_rgb(14, 16, 22)),
                            )
                            .fill(ACCENT_GOLD)
                            .min_size(Vec2::new(130.0, 38.0));
                            if ui.add(next_btn).clicked() {
                                go_next_bout = Some((r, m, a, b));
                            }
                        }
                        if ui
                            .add(egui::Button::new(RichText::new("BRACKET").size(13.5)).min_size(Vec2::new(112.0, 38.0)))
                            .clicked()
                        {
                            go_lobby = true;
                        }
                    } else {
                        let rematch_btn = egui::Button::new(
                            RichText::new("REMATCH")
                                .size(14.0)
                                .strong()
                                .color(Color32::from_rgb(14, 16, 22)),
                        )
                        .fill(ACCENT_GOLD)
                        .min_size(Vec2::new(124.0, 38.0));
                        if ui.add(rematch_btn).clicked() {
                            do_rematch = true;
                        }
                        if ui
                            .add(egui::Button::new(RichText::new("LOBBY").size(13.5)).min_size(Vec2::new(104.0, 38.0)))
                            .clicked()
                        {
                            go_lobby = true;
                        }
                    }
                });
            });

        if let Some((r, m, a, b)) = go_next_bout {
            let s = self.match_seed.wrapping_add(1);
            self.launch_match([a, b], Some((r, m)), Some(s));
        } else if do_rematch {
            let s = self.match_seed.wrapping_add(1);
            self.restart_match(Some(s));
            audio::play_bell();
        } else if go_lobby {
            self.screen = AppScreen::Lobby;
            self.lobby_tab = if self.in_tournament_bout.is_some() {
                LobbyTab::Tournament
            } else {
                LobbyTab::QuickMatch
            };
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn draw_trainer_contents(&mut self, ui: &mut egui::Ui) {
        let is_running = self.trainer_session.is_some();
        if let Some(sess) = &self.trainer_session {
            let dev = sess.shared.device_label.read().unwrap().clone();
            ui.label(RichText::new(dev).size(12.0).color(INK_SECONDARY));
        } else {
            ui.label(RichText::new("AMD RX 6800 XT · Vulkan ready").size(12.0).color(INK_MUTED));
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if !is_running {
                if ui.button("Start").clicked() {
                    let target = if self.train_target_idx == 0 {
                        None
                    } else {
                        Some(self.roster.rigs[self.train_target_idx - 1].id.clone())
                    };
                    let cfg = TrainingConfig {
                        num_envs: self.train_num_envs,
                        horizon: self.train_horizon,
                        seed: 2026,
                        target_fighter: target,
                        hyperparams: self.train_hp.clone(),
                        checkpoint_path: "assets/policies/universal_champion.json".into(),
                    };
                    self.trainer_session = Some(TrainingSession::start(cfg));
                }
            } else {
                let paused = self
                    .trainer_session
                    .as_ref()
                    .unwrap()
                    .shared
                    .paused
                    .load(std::sync::atomic::Ordering::Relaxed);
                if ui.button(if paused { "Resume" } else { "Pause" }).clicked() {
                    self.trainer_session.as_ref().unwrap().set_paused(!paused);
                }
                if ui.button("Save").clicked() {
                    let sess = self.trainer_session.as_ref().unwrap();
                    sess.save_checkpoint("assets/policies/universal_champion.json".into());
                    self.champion_policy = sess.shared.latest_policy.read().unwrap().clone();
                }
                if ui.button("Stop").clicked() {
                    if let Some(mut sess) = self.trainer_session.take() {
                        self.champion_policy = sess.shared.latest_policy.read().unwrap().clone();
                        sess.stop();
                    }
                }
            }
        });

        ui.checkbox(&mut self.auto_sync_live_policy, "Live preview in arena");
        ui.add_enabled_ui(!is_running, |ui| {
            ui.add(egui::Slider::new(&mut self.train_num_envs, 32..=256).text("Envs"));
            ui.add(egui::Slider::new(&mut self.train_horizon, 64..=256).text("Horizon"));
        });

        if let Some(sess) = &self.trainer_session {
            let hist = sess.shared.history.read().unwrap();
            if let Some(last) = hist.last() {
                ui.separator();
                ui.label(
                    RichText::new(format!(
                        "{:.0} sps · {} steps · {:.0}% KO",
                        last.steps_per_sec,
                        last.total_steps,
                        last.ko_rate * 100.0,
                    ))
                    .monospace()
                    .size(12.0)
                    .color(INK_SECONDARY),
                );
                let rew_pts: PlotPoints = hist
                    .iter()
                    .map(|m| [m.total_steps as f64 / 1000.0, m.mean_reward as f64])
                    .collect();
                Plot::new("reward_plot_v4")
                    .height(100.0)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .show(ui, |plot_ui| {
                        plot_ui.line(Line::new("Reward", rew_pts).color(CORNER_A));
                    });
            }
        }
    }
}

impl eframe::App for TableRoyaleApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);

        #[cfg(target_arch = "wasm32")]
        {
            self.process_web_commands();
            self.step_replay(dt);
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.step_simulation(dt);

        if self.screen == AppScreen::Lobby {
            #[cfg(target_arch = "wasm32")]
            {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE.fill(BG_DARK))
                    .show(ui, |_| {});
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
                return;
            }
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.draw_lobby_screen(ui, &ctx);
                ctx.request_repaint();
                return;
            }
        }

        let mut vp_rect = Rect::NOTHING;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let avail = ui.available_size();
                let (rect, response) =
                    ui.allocate_exact_size(avail.max(Vec2::splat(64.0)), egui::Sense::drag());
                vp_rect = rect;

                if self.ko_cutscene_timer <= 0.0 {
                    if let Some(mt) = ctx.input(|i| i.multi_touch()) {
                        self.camera.distance =
                            (self.camera.distance / mt.zoom_delta.clamp(0.85, 1.15)).clamp(4.2, 16.0);
                    } else if response.dragged() {
                        let delta = response.drag_delta();
                        self.camera.yaw -= delta.x * 0.007;
                        self.camera.pitch = (self.camera.pitch + delta.y * 0.006).clamp(0.18, 1.28);
                    }
                    if response.hovered() {
                        let scroll = ctx.input(|i| i.smooth_scroll_delta.y);
                        if scroll.abs() > 0.0 {
                            self.camera.distance = (self.camera.distance - scroll * 0.015).clamp(4.2, 16.0);
                        }
                    }
                }

                let ppp = ctx.pixels_per_point();
                let vp_px = [
                    (rect.width() * ppp).round().max(2.0) as u32,
                    (rect.height() * ppp).round().max(2.0) as u32,
                ];

                let ko_dim = if self.ko_cutscene_timer > 0.0 {
                    (self.ko_cutscene_timer / self.ko_cutscene_duration).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                #[cfg(not(target_arch = "wasm32"))]
                let interp_alpha = if self.paused || (self.sim.is_done() && self.ko_cutscene_timer <= 0.0) {
                    1.0
                } else {
                    (self.accumulator / PHYSICS_DT).clamp(0.0, 1.0)
                };
                #[cfg(target_arch = "wasm32")]
                let interp_alpha = if self.paused {
                    self.replay_interp_alpha
                } else {
                    self.replay_interp_alpha
                };

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    ArenaPaintCallback {
                        prev_snapshot: Arc::clone(&self.prev_snapshot),
                        snapshot: Arc::clone(&self.snapshot),
                        interp_alpha,
                        pending_glbs: std::mem::take(&mut self.pending_glbs),
                        pending_banners: std::mem::take(&mut self.pending_banners),
                        camera: self.camera.clone(),
                        sparks: self.sparks.clone(),
                        shockwaves: self.shockwaves.clone(),
                        dust: self.dust.clone(),
                        flashes: self.flashes.clone(),
                        shattered_slot: self.shattered_slot,
                        crowd_excitement: self.crowd_excitement,
                        ko_dim,
                        viewport_px: vp_px,
                        app_time: self.app_time,
                    },
                );
                ui.painter().add(cb);
            });

        #[cfg(target_arch = "wasm32")]
        if self.web_state_cd <= 0.0 || self.snapshot.result.is_some() {
            self.emit_web_frame_state(vp_rect);
            self.web_state_cd = 0.016;
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            self.draw_broadcast_hud(&ctx, vp_rect);
            self.draw_floating_icon_controls(&ctx);
            self.draw_victory_overlay(&ctx, vp_rect);
        }

        ctx.request_repaint();
    }
}
