# Table Royale

Full-Rust 3D reinforcement-learning furniture combat arena — deterministic `rapier3d` physics, `burn` GPU PPO self-play training on AMD Radeon (Vulkan / WGPU), live 3D training studio UI, and single-codebase WebAssembly playback.

## Architecture

- **`crates/arena-core`**: Zero-GPU, deterministic (`rapier3d` `enhanced-determinism`) combat engine shared identically across training, native desktop, and `wasm32`. Includes articulated furniture rigs, kinetic impulse-threshold damage, breakable joints (limbs snap into live colliding debris), octagonal arena with 4 open ring-out drop-offs + spinning hazard bar + Sudden Death, BattleBots judge scoring, fast scalar MLP policy runner, and betting-ready `MatchConfig` / `MatchResult` telemetry.
- **`crates/trainer`**: Hybrid zero-stall GPU RL trainer — `rayon` multi-threaded parallel `rapier3d` rollouts + `burn 0.22` (`wgpu` Vulkan on AMD RX 6800 XT) batched PPO + GAE + historical self-play league. Exposes both a background UI-controllable `TrainingSession` and a headless CLI binary.
- **`crates/viewer`**: Pure-Rust `eframe` + `wgpu` 3D PBR arena renderer and HUD (loading sliced CC0 glTF/GLB furniture parts + textures) compiling to both native Vulkan (with live GPU Training Studio + `egui_plot` curves + real-time 3D policy preview) and WebAssembly (`wasm32-unknown-unknown`).
- **`tools/`**:
  - `fetch_polyhaven.py`: Downloads CC0 photorealistic furniture models from Poly Haven's public API.
  - `slice_furniture.py`: Headless Blender script slicing furniture meshes into centered multi-part breakable GLBs + `rig.json` specs.
  - `build_wasm.sh`: Compiles the optimized WASM web bundle into `dist/`.

## Starter Roster (CC0 Poly Haven Assets)

1. **BÄNKEN RAM** (`wooden_table`) — Quadruped battering ram with 4 motorized hip-hinged legs.
2. **MONOBLOC FURY** (`monobloc_chair`) — Featherweight lawn chair with 4 scampering legs + whipping backrest.
3. **MALM-O-MATIC** (`drawer_cabinet`) — Heavy cabinet with 2 stomping feet + 4 hydraulic punching drawers.
4. **BARBER BLITZ** (`barber_chair`) — 360° motorized swivel turret chair with a floor-level footrest flipper.

## Quick Start

### 1. Run Native 3D Arena + Live GPU Training Studio
```bash
cargo run --release -p viewer
```
Switch to the **GPU Trainer** tab in the sidebar to start/pause/tune live RX 6800 XT training and preview evolving weights live in the 3D arena.

### 2. Run Headless GPU Training CLI
```bash
cargo run --release -p trainer -- \
  --steps 2000000 \
  --envs 128 \
  --horizon 128 \
  --out assets/policies/universal_champion.json
```

### 3. Build & Serve WASM Web App
```bash
bash tools/build_wasm.sh
python3 -m http.server 8080 --directory dist
```

### 4. Re-slice or Add New Furniture
```bash
python3 tools/fetch_polyhaven.py
blender --background --python tools/slice_furniture.py
```
