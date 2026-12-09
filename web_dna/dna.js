import initWasm, {
  tr_load_replay,
  tr_register_fighter_banner,
  tr_register_fighter_glb,
} from "./viewer.js";

const DNA_DIM = 8;
const SETTINGS_KEY = "table_royale_dna_settings_v1";
const ICONS = window.LUCIDE_ICONS || {};
const ico = (name) => ICONS[name] || "";
const $ = (id) => document.getElementById(id);

let settings = {
  muted: false,
  sim_speed: 1.0,
};
try {
  const raw = localStorage.getItem(SETTINGS_KEY);
  if (raw) Object.assign(settings, JSON.parse(raw));
} catch (_) {}

function persistSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch (_) {}
}

// ---------------------------------------------------------------------------
// Studio Sample-Based Arena Audio Engine (reused from Table Royale)
// ---------------------------------------------------------------------------
const SFX_NAMES = [
  "wood_l0", "wood_l1", "wood_m0", "wood_m1", "wood_h0", "wood_h1", "wood_plank",
  "metal_l0", "metal_m0", "metal_h0", "metal_h1", "metal_tin",
  "plastic_l0", "plastic_m0", "plastic_h0", "plastic_h1",
  "soft_m0", "soft_h0", "soft_h1",
  "floor_slam0", "floor_slam1", "floor_soft", "step0", "step1",
  "break_wood0", "break_wood1", "break_glass",
  "creak0", "creak1", "drawer0", "metal_creak",
  "bell",
  "crowd_bed0", "crowd_bed1",
  "cheer0", "cheer1", "cheer2", "cheer3", "cheer4", "cheer5",
  "roar0", "roar1", "roar2",
];

let audioCtx = null;
let masterOut = null;
let reverbSend = null;
let ambientBus = null;
const sfxRaw = Object.create(null);
const sfxBuf = Object.create(null);
let sfxFetching = false;
let wantCrowdAmbience = false;
const ambientNodes = Object.create(null);
let lastCreakTime = 0;
let lastCrowdTime = 0;
let lastFloorTime = 0;
let lastScrapeTime = 0;
let cheerBag = [];
let roarBag = [];

function drawFromBag(bag, items) {
  if (!bag.length) {
    bag.push(...items);
    for (let i = bag.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [bag[i], bag[j]] = [bag[j], bag[i]];
    }
  }
  return bag.pop();
}

const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

function prefetchSfx() {
  if (sfxFetching) return;
  sfxFetching = true;
  SFX_NAMES.forEach((name) => {
    fetch(`./sfx/${name}.mp3`)
      .then((r) => (r.ok ? r.arrayBuffer() : null))
      .then((ab) => {
        if (!ab) return;
        sfxRaw[name] = ab;
        if (audioCtx && !sfxBuf[name]) decodeOneSfx(name);
      })
      .catch(() => {});
  });
}

function decodeOneSfx(name) {
  if (!audioCtx || sfxBuf[name] || !sfxRaw[name]) return;
  const raw = sfxRaw[name];
  delete sfxRaw[name];
  audioCtx.decodeAudioData(raw.slice(0))
    .then((buf) => {
      sfxBuf[name] = buf;
      if ((name === "crowd_bed0" || name === "crowd_bed1") && wantCrowdAmbience && !settings.muted) {
        startAmbientCrowdLoop();
      }
    })
    .catch(() => {});
}

function ensureAudio() {
  prefetchSfx();
  if (settings.muted) return null;
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    audioCtx = new AC();
    const comp = audioCtx.createDynamicsCompressor();
    comp.threshold.value = -8;
    comp.knee.value = 10;
    comp.ratio.value = 4.5;
    comp.attack.value = 0.002;
    comp.release.value = 0.14;
    comp.connect(audioCtx.destination);
    masterOut = comp;

    const irLen = Math.floor(audioCtx.sampleRate * 0.55);
    const ir = audioCtx.createBuffer(2, irLen, audioCtx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const data = ir.getChannelData(ch);
      for (let i = 0; i < irLen; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / irLen, 3.0) * 0.42;
      }
    }
    const conv = audioCtx.createConvolver();
    conv.buffer = ir;
    const revGain = audioCtx.createGain();
    revGain.gain.value = 0.16;
    conv.connect(revGain).connect(masterOut);
    reverbSend = conv;

    ambientBus = audioCtx.createGain();
    ambientBus.gain.value = 0.0001;
    ambientBus.connect(audioCtx.destination);
  }
  if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
  SFX_NAMES.forEach((name) => {
    if (sfxRaw[name] && !sfxBuf[name]) decodeOneSfx(name);
  });
  return audioCtx;
}

function playSample(name, { gain = 0.7, rate = 1.0, rateJitter = 0.08, reverb = 0.5, offset = 0, delay = 0 } = {}) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const buf = sfxBuf[name];
  if (!buf) return;
  const now = c.currentTime + delay;
  const src = c.createBufferSource();
  src.buffer = buf;
  const jitter = (Math.random() * 2 - 1) * rateJitter;
  src.playbackRate.value = Math.max(0.55, Math.min(1.85, rate + jitter));
  const g = c.createGain();
  g.gain.setValueAtTime(Math.max(0.01, gain), now);
  src.connect(g);
  g.connect(masterOut);
  if (reverb > 0 && reverbSend) {
    const rg = c.createGain();
    rg.gain.value = reverb;
    g.connect(rg).connect(reverbSend);
  }
  src.start(now, Math.min(offset, Math.max(0, buf.duration - 0.05)));
}

function startAmbientCrowdLoop() {
  const c = audioCtx;
  if (!c || !ambientBus || settings.muted) return;
  [
    { name: "crowd_bed0", vol: 0.15, lfoHz: 0.11, lfoDepth: 0.03 },
    { name: "crowd_bed1", vol: 0.13, lfoHz: 0.07, lfoDepth: 0.035 },
  ].forEach(({ name, vol, lfoHz, lfoDepth }) => {
    const buf = sfxBuf[name];
    if (!buf || ambientNodes[name]) return;
    const src = c.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    src.loopStart = Math.min(0.08, buf.duration * 0.05);
    src.loopEnd = Math.max(src.loopStart + 1.0, buf.duration - 0.14);
    const g = c.createGain();
    g.gain.value = vol;
    const lfo = c.createOscillator();
    lfo.frequency.value = lfoHz;
    const lfoGain = c.createGain();
    lfoGain.gain.value = lfoDepth;
    lfo.connect(lfoGain).connect(g.gain);
    lfo.start();
    src.connect(g).connect(ambientBus);
    src.start(0, src.loopStart + Math.random() * Math.max(0.5, (src.loopEnd - src.loopStart) * 0.5));
    ambientNodes[name] = { src, lfo, g };
  });
  ambientBus.gain.cancelScheduledValues(c.currentTime);
  ambientBus.gain.setTargetAtTime(1.0, c.currentTime, 0.35);
}

function setArenaCrowdAmbience(active) {
  wantCrowdAmbience = !!active;
  if (!active || settings.muted) {
    if (ambientBus && audioCtx) {
      ambientBus.gain.cancelScheduledValues(audioCtx.currentTime);
      ambientBus.gain.setTargetAtTime(0.0001, audioCtx.currentTime, 0.18);
    }
    return;
  }
  const c = ensureAudio();
  if (!c) return;
  if (sfxBuf.crowd_bed0 || sfxBuf.crowd_bed1) startAmbientCrowdLoop();
}

function playImpact(intensity, material, isBreak, damage = 12) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const tier = (isBreak || damage >= 17) ? 2 : damage >= 9 ? 1 : 0;
  const vol = Math.min(1.05, Math.max(0.26, 0.38 + intensity * 0.42 + (damage / 28) * 0.30));
  if (material === 2) {
    const pool = tier === 2 ? ["metal_h0", "metal_h1"] : tier === 1 ? ["metal_m0", "metal_tin"] : ["metal_l0"];
    playSample(pick(pool), { gain: vol, rate: tier === 2 ? 0.94 : 1.04, rateJitter: 0.11, reverb: 0.65 });
  } else if (material === 1) {
    const pool = tier === 2 ? ["plastic_h0", "plastic_h1"] : tier === 1 ? ["plastic_m0"] : ["plastic_l0"];
    playSample(pick(pool), { gain: vol * 0.95, rate: 1.02, rateJitter: 0.12, reverb: 0.45 });
  } else if (material === 3) {
    const pool = tier >= 1 ? ["soft_h0", "soft_h1"] : ["soft_m0"];
    playSample(pick(pool), { gain: vol * 1.05, rate: 0.96, rateJitter: 0.09, reverb: 0.38 });
  } else {
    const pool = tier === 2 ? ["wood_h0", "wood_h1", "wood_plank"] : tier === 1 ? ["wood_m0", "wood_m1"] : ["wood_l0", "wood_l1"];
    playSample(pick(pool), { gain: vol, rate: tier === 2 ? 0.94 : 1.03, rateJitter: 0.11, reverb: 0.55 });
  }
  if (isBreak) {
    const brk = material === 2 ? "metal_h1" : material === 1 ? "break_glass" : pick(["break_wood0", "break_wood1"]);
    playSample(brk, { gain: 0.95, rate: 1.0, rateJitter: 0.10, reverb: 0.75, delay: 0.015 });
    playSample("wood_plank", { gain: 0.62, rate: 0.90, rateJitter: 0.08, reverb: 0.6, delay: 0.045 });
  }
  if (tier === 2) {
    const now = c.currentTime;
    const sub = c.createOscillator();
    const sg = c.createGain();
    sub.type = "sine";
    sub.frequency.setValueAtTime(102, now);
    sub.frequency.exponentialRampToValueAtTime(34, now + 0.18);
    sg.gain.setValueAtTime(0.36, now);
    sg.gain.exponentialRampToValueAtTime(0.001, now + 0.20);
    sub.connect(sg).connect(masterOut);
    sub.start(now);
    sub.stop(now + 0.22);
  }
}

function playFloorHit(intensity, material) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const now = c.currentTime;
  if (now - lastFloorTime < 0.065) return;
  lastFloorTime = now;
  const vol = Math.min(0.88, Math.max(0.22, intensity * 0.62));
  if (material === 3) {
    playSample("floor_soft", { gain: vol * 0.95, rate: 0.94, rateJitter: 0.10, reverb: 0.40 });
  } else {
    playSample(pick(["floor_slam0", "floor_slam1"]), { gain: vol * 0.85, rate: 0.96, rateJitter: 0.12, reverb: 0.45 });
    const matLayer = material === 2 ? "metal_l0" : material === 1 ? "plastic_l0" : pick(["wood_l0", "wood_l1"]);
    playSample(matLayer, { gain: vol * 0.58, rate: 0.92, rateJitter: 0.14, reverb: 0.35, delay: 0.008 });
  }
}

function playScrape(intensity, material) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const now = c.currentTime;
  if (now - lastScrapeTime < 0.20) return;
  lastScrapeTime = now;
  const vol = Math.min(0.36, Math.max(0.10, intensity * 0.28));
  const rate = material === 1 ? 1.24 : material === 2 ? 1.12 : material === 3 ? 0.76 : 0.96;
  playSample(pick(["step0", "step1"]), { gain: vol, rate, rateJitter: 0.14, reverb: 0.22 });
}

function playJointCreak(kind, intensity) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const now = c.currentTime;
  if (now - lastCreakTime < 0.28) return;
  lastCreakTime = now;
  const vol = Math.min(0.42, Math.max(0.14, intensity * 0.34));
  if (kind === 1) playSample("drawer0", { gain: vol, rate: 1.0, rateJitter: 0.12, reverb: 0.25 });
  else if (kind === 2) playSample("metal_creak", { gain: vol * 0.85, rate: 1.08, rateJitter: 0.12, reverb: 0.30 });
  else playSample(pick(["creak0", "creak1"]), { gain: vol * 0.9, rate: 1.0, rateJitter: 0.12, reverb: 0.28 });
}

function playCrowdReact(level) {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const now = c.currentTime;
  if (level < 0.92 && now - lastCrowdTime < 1.05) return;
  lastCrowdTime = now;
  if (level >= 0.92) {
    playSample(drawFromBag(roarBag, ["roar0", "roar1", "roar2"]), { gain: 0.86, rate: 0.98, rateJitter: 0.06, reverb: 0.22, offset: Math.random() * 0.25 });
    playSample(drawFromBag(cheerBag, ["cheer0", "cheer1", "cheer2", "cheer3", "cheer4", "cheer5"]), { gain: 0.46, rate: 1.02, rateJitter: 0.07, reverb: 0.20, delay: 0.14 });
  } else {
    playSample(drawFromBag(cheerBag, ["cheer0", "cheer1", "cheer2", "cheer3", "cheer4", "cheer5"]), {
      gain: level >= 0.75 ? 0.56 : 0.38,
      rate: 0.96 + level * 0.07,
      rateJitter: 0.08,
      reverb: 0.18,
      offset: Math.random() * 0.30,
    });
  }
}

const playBell = () => playSample("bell", { gain: 0.72, rate: 1.0, rateJitter: 0.02, reverb: 0.50 });

function playFinalHit() {
  const c = ensureAudio();
  if (!c || c.state !== "running") return;
  const now = c.currentTime;
  const sub = c.createOscillator();
  const sg = c.createGain();
  sub.type = "sine";
  sub.frequency.setValueAtTime(106, now);
  sub.frequency.exponentialRampToValueAtTime(24, now + 0.95);
  sg.gain.setValueAtTime(0.62, now);
  sg.gain.exponentialRampToValueAtTime(0.001, now + 1.15);
  sub.connect(sg).connect(masterOut);
  sub.start(now);
  sub.stop(now + 1.20);
  playSample("break_wood1", { gain: 0.95, rate: 0.86, rateJitter: 0.06, reverb: 0.75 });
  playSample("floor_slam1", { gain: 0.85, rate: 0.80, rateJitter: 0.06, reverb: 0.70, delay: 0.03 });
  playCrowdReact(1.0);
}

function playRingOut() {
  playSample("floor_slam0", { gain: 0.72, rate: 0.75, rateJitter: 0.05, reverb: 0.65 });
  playCrowdReact(1.0);
}

// ---------------------------------------------------------------------------
// DNA Lab State
// ---------------------------------------------------------------------------
let labState = {
  fighters: [],
  specimens: [],
  recent: [],
  policy_ready: false,
};

let subjectFighter = "gothic_cabinet";
let subjectDna = [0.85, -0.40, 0.25, 0.70, -0.60, 0.15, -0.80, 0.45];
let subjectSpecId = null;
let subjectLineage = { parent_a: null, parent_b: null, generation: 1 };

let oppFighter = "wheelchair";
let oppMode = "zero"; // "zero" | "random" | "mirror" | "specimen"
let oppSpecId = null;
let lockSeed = false;
let lockedSeed = 4242;

let hoverGene = -1;
let helixPulse = 0;

let screen = "lab"; // "lab" | "arena"
let activeFight = null;
let lastMatchRequest = null;
let arenaPaused = false;
let lastRenderedPaused = null;
let pendingCommands = [];
let wasmPromise = null;
let wasmReady = false;
const uploadedGlbs = new Set();
const uploadedBanners = new Set();

const portraitUrl = (fid) => `/api/assets/portrait/${encodeURIComponent(fid)}.webp`;
const speedLabel = (s) => (Math.abs(s - 1.0) < 0.05 ? "1×" : `${s.toFixed(1)}×`);
const nextSpeed = (s) => (s < 0.75 ? 1.0 : s < 1.25 ? 1.5 : s < 1.75 ? 2.0 : 0.5);

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
}

function clampVal(v) {
  return Math.round(Math.max(-1, Math.min(1, v)) * 100) / 100;
}

function fighterIds() {
  return labState.fighters.map((f) => f.id);
}

function encodeDnaCode(fid, dna) {
  const ids = fighterIds();
  const idx = Math.max(0, ids.indexOf(fid));
  const bytes = [idx, ...dna.map((v) => Math.round((Math.max(-1, Math.min(1, v)) + 1) * 127.5))];
  const hex = bytes.map((b) => b.toString(16).padStart(2, "0").toUpperCase()).join("");
  return `DNA-${hex.slice(0, 2)}-${hex.slice(2, 6)}-${hex.slice(6, 10)}-${hex.slice(10, 14)}-${hex.slice(14, 18)}`;
}

function decodeDnaCode(str) {
  const clean = String(str || "").trim().toUpperCase().replace(/^DNA-/, "").replace(/[^0-9A-F]/g, "");
  if (clean.length !== 18) return null;
  const bytes = [];
  for (let i = 0; i < 18; i += 2) {
    bytes.push(parseInt(clean.slice(i, i + 2), 16));
  }
  const ids = fighterIds();
  const fid = ids[bytes[0]] || ids[0];
  const dna = bytes.slice(1).map((b) => clampVal(b / 127.5 - 1));
  return { fighter_id: fid, dna };
}

function showToast(msg, ok = false) {
  const el = $("toast-bar");
  if (!msg) {
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.toggle("ok", ok);
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 4200);
}

async function apiGet(path) {
  const res = await fetch(path, { cache: "no-store" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiDelete(path) {
  const res = await fetch(path, { method: "DELETE" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function pushCmd(obj) {
  pendingCommands.push(obj);
}

function ensureWasmLoaded() {
  if (wasmReady) return Promise.resolve();
  if (!wasmPromise) {
    wasmPromise = initWasm().then(() => {
      wasmReady = true;
    });
  }
  return wasmPromise;
}

// ---------------------------------------------------------------------------
// 60fps Live Double-Helix Visualizer Driven Directly by subjectDna[0..8]
// ---------------------------------------------------------------------------
function startHelixLoop() {
  const canvas = $("helix-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let phase = 0;

  function draw() {
    if (screen === "lab") {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = canvas.clientWidth || 480;
      const ch = canvas.clientHeight || 152;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      const norm = Math.sqrt(subjectDna.reduce((a, v) => a + v * v, 0));
      phase += 0.022 + norm * 0.004;
      helixPulse *= 0.92;

      const padX = 44;
      const spanX = cw - padX * 2;
      const midY = ch * 0.54;
      const baseAmp = Math.min(44, ch * 0.30) + helixPulse * 8;

      const strandA = [];
      const strandB = [];
      const samples = 72;
      for (let i = 0; i <= samples; i++) {
        const t = i / samples;
        const x = padX + t * spanX;
        const gFloat = t * (DNA_DIM - 1);
        const gIdx = Math.min(DNA_DIM - 1, Math.floor(gFloat));
        const gNext = Math.min(DNA_DIM - 1, gIdx + 1);
        const frac = gFloat - gIdx;
        const gv = subjectDna[gIdx] * (1 - frac) + subjectDna[gNext] * frac;
        const angle = t * Math.PI * 3.2 + phase + gv * 0.7;
        const amp = baseAmp * (0.76 + Math.abs(gv) * 0.32);
        const yA = midY + Math.sin(angle) * amp;
        const yB = midY - Math.sin(angle) * amp;
        strandA.push({ x, y: yA, z: Math.cos(angle) });
        strandB.push({ x, y: yB, z: -Math.cos(angle) });
      }

      // Draw backbones
      const drawStrand = (pts, stroke) => {
        ctx.beginPath();
        pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 2.2;
        ctx.stroke();
      };
      drawStrand(strandA, "rgba(46, 230, 197, 0.58)");
      drawStrand(strandB, "rgba(242, 92, 115, 0.50)");

      // Draw 8 gene rungs (G1..G8)
      for (let i = 0; i < DNA_DIM; i++) {
        const t = i / (DNA_DIM - 1);
        const v = subjectDna[i];
        const absV = Math.abs(v);
        const x = padX + t * spanX;
        const angle = t * Math.PI * 3.2 + phase + v * 0.7;
        const amp = baseAmp * (0.76 + absV * 0.32);
        const yA = midY + Math.sin(angle) * amp;
        const yB = midY - Math.sin(angle) * amp;
        const isHot = hoverGene === i;
        const col = v > 0.03 ? [46, 230, 197] : v < -0.03 ? [242, 92, 115] : [139, 155, 180];
        const alpha = Math.min(1, 0.32 + absV * 0.68 + (isHot ? 0.25 : 0));

        ctx.beginPath();
        ctx.moveTo(x, yA);
        ctx.lineTo(x, yB);
        ctx.strokeStyle = `rgba(${col[0]}, ${col[1]}, ${col[2]}, ${alpha.toFixed(2)})`;
        ctx.lineWidth = 1.6 + absV * 3.2 + (isHot ? 1.8 : 0);
        ctx.stroke();

        const r = 3.2 + absV * 3.0 + (isHot ? 2.0 : 0);
        for (const yy of [yA, yB]) {
          ctx.beginPath();
          ctx.arc(x, yy, r, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${col[0]}, ${col[1]}, ${col[2]}, ${Math.min(1, alpha + 0.15).toFixed(2)})`;
          ctx.fill();
        }

        ctx.fillStyle = isHot ? "#ffffff" : "rgba(180, 198, 220, 0.62)";
        ctx.font = "600 10px ui-monospace, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`G${i + 1}`, x, ch - 8);
      }
    }
    requestAnimationFrame(draw);
  }
  requestAnimationFrame(draw);
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
function renderFighterGrid(containerId, selectedId, onPick) {
  const el = $(containerId);
  el.innerHTML = labState.fighters
    .map(
      (f) => `
      <button class="fighter-card ${f.id === selectedId ? "active" : ""}" data-fid="${escHtml(f.id)}" type="button">
        <img class="fighter-thumb" src="${portraitUrl(f.id)}" alt="${escHtml(f.name)}" />
        <div class="fighter-meta">
          <div class="fighter-name">${escHtml(f.name)}</div>
          <div class="fighter-tag">${escHtml(f.tag)}</div>
        </div>
      </button>
    `
    )
    .join("");
  el.querySelectorAll("[data-fid]").forEach((btn) => {
    btn.addEventListener("click", () => onPick(btn.dataset.fid));
  });
}

function renderGeneSliders() {
  const wrap = $("gene-sliders");
  if (!wrap.childElementCount) {
    wrap.innerHTML = Array.from({ length: DNA_DIM }, (_, i) => `
      <div class="gene-row" id="gene-row-${i}" data-gene="${i}">
        <span class="gene-id">G${i + 1}</span>
        <div class="gene-track-wrap">
          <div class="gene-track-bg">
            <div class="gene-fill" id="gene-fill-${i}"></div>
          </div>
          <div class="gene-zero-tick"></div>
          <input class="gene-range" id="gene-range-${i}" type="range" min="-1" max="1" step="0.01" value="0" aria-label="Gene ${i + 1}" />
        </div>
        <span class="gene-val" id="gene-val-${i}">0.00</span>
      </div>
    `).join("");

    for (let i = 0; i < DNA_DIM; i++) {
      const row = $(`gene-row-${i}`);
      const inp = $(`gene-range-${i}`);
      row.addEventListener("mouseenter", () => { hoverGene = i; });
      row.addEventListener("mouseleave", () => { if (hoverGene === i) hoverGene = -1; });
      inp.addEventListener("input", () => {
        subjectDna[i] = clampVal(parseFloat(inp.value));
        subjectSpecId = null;
        subjectLineage = { parent_a: null, parent_b: null, generation: 1 };
        syncSequencerReadouts();
      });
    }
  }
  syncSequencerReadouts();
}

function syncSequencerReadouts() {
  for (let i = 0; i < DNA_DIM; i++) {
    const v = subjectDna[i];
    const row = $(`gene-row-${i}`);
    const inp = $(`gene-range-${i}`);
    const val = $(`gene-val-${i}`);
    const fill = $(`gene-fill-${i}`);
    if (!row) continue;

    inp.value = v.toFixed(2);
    val.textContent = v > 0.005 ? `+${v.toFixed(2)}` : v.toFixed(2);
    row.classList.toggle("pos", v > 0.02);
    row.classList.toggle("neg", v < -0.02);

    fill.classList.toggle("pos", v >= 0);
    fill.classList.toggle("neg", v < 0);
    const pct = Math.abs(v) * 50;
    if (v >= 0) {
      fill.style.left = "50%";
      fill.style.width = `${pct.toFixed(1)}%`;
    } else {
      fill.style.left = `${(50 - pct).toFixed(1)}%`;
      fill.style.width = `${pct.toFixed(1)}%`;
    }
  }

  const norm = Math.sqrt(subjectDna.reduce((a, v) => a + v * v, 0));
  $("helix-norm").textContent = `‖z‖ ${norm.toFixed(2)}`;
  $("dna-code-input").value = encodeDnaCode(subjectFighter, subjectDna);

  const tag = $("lineage-tag");
  if (subjectLineage.parent_a && subjectLineage.parent_b) {
    tag.textContent = `GEN ${subjectLineage.generation} · ${subjectLineage.parent_a} × ${subjectLineage.parent_b}`;
    tag.classList.remove("hidden");
  } else {
    tag.classList.add("hidden");
  }
}

function renderBarcodeHtml(dna) {
  return `<div class="dna-barcode">${dna
    .map((v) => {
      const h = Math.max(20, Math.round(Math.abs(v) * 100));
      const color = v > 0.03 ? "#2ee6c5" : v < -0.03 ? "#f25c73" : "#53637a";
      return `<div class="bar-cell"><div class="bar-stem" style="height:${h}%;background:${color}"></div></div>`;
    })
    .join("")}</div>`;
}

function renderSpecimensAndSelectors() {
  const specs = labState.specimens;
  $("rack-count").textContent = `${specs.length} saved`;

  const optHtml = specs
    .map((s) => `<option value="${s.id}">${escHtml(s.name)} (${escHtml(s.fighter.name)} · ${Math.round(s.elo)})</option>`)
    .join("");

  const prevA = $("splice-a").value;
  const prevB = $("splice-b").value;
  const prevOpp = $("opp-spec-select").value;

  $("splice-a").innerHTML = optHtml;
  $("splice-b").innerHTML = optHtml;
  $("opp-spec-select").innerHTML = optHtml;

  if (specs.length) {
    $("splice-a").value = specs.some((s) => String(s.id) === prevA) ? prevA : String(specs[0].id);
    $("splice-b").value = specs.some((s) => String(s.id) === prevB)
      ? prevB
      : String(specs[Math.min(1, specs.length - 1)].id);
    const chosenOpp = specs.some((s) => String(s.id) === prevOpp)
      ? prevOpp
      : oppSpecId && specs.some((s) => s.id === oppSpecId)
      ? String(oppSpecId)
      : String(specs[0].id);
    $("opp-spec-select").value = chosenOpp;
    oppSpecId = Number(chosenOpp);
  }

  const rack = $("specimen-rack");
  rack.innerHTML = specs
    .map(
      (s) => `
      <div class="spec-card" data-spec-id="${s.id}">
        <div class="spec-top">
          <img class="spec-thumb" src="${portraitUrl(s.fighter_id)}" alt="${escHtml(s.fighter.name)}" />
          <div class="spec-info">
            <div class="spec-name-row">
              <span class="spec-name">${escHtml(s.name)}</span>
              <span class="spec-gen">G${s.generation}</span>
            </div>
            <div class="spec-sub">${escHtml(s.fighter.name)} · ${Math.round(s.elo)} ELO · ${s.wins}W-${s.losses}L</div>
          </div>
        </div>
        ${renderBarcodeHtml(s.dna)}
        <div class="spec-actions">
          <button class="chip-btn accent" data-spec-load="${s.id}" type="button">Load</button>
          <button class="chip-btn" data-spec-vs="${s.id}" type="button">Set Opp</button>
          <button class="chip-btn danger" data-spec-del="${s.id}" type="button" title="Delete">×</button>
        </div>
      </div>
    `
    )
    .join("");
}

function renderRecent() {
  const list = $("recent-list");
  if (!labState.recent.length) {
    list.innerHTML = `<div class="panel-hint">No bouts yet. Launch a 3D fight or 8× benchmark above!</div>`;
    return;
  }
  list.innerHTML = labState.recent
    .slice(0, 10)
    .map(
      (f) => `
      <div class="recent-row">
        <div class="recent-match">
          <span class="recent-name ${f.winner === 0 ? "win" : ""}">${escHtml(f.label0)}</span>
          <span class="recent-vs">vs</span>
          <span class="recent-name ${f.winner === 1 ? "win" : ""}">${escHtml(f.label1)}</span>
        </div>
        <span class="recent-meta">${escHtml(f.reason)} · ${f.duration.toFixed(1)}s</span>
        <button class="chip-btn accent" data-watch-fight="${f.id}" type="button">Watch</button>
      </div>
    `
    )
    .join("");
}

function renderOpponentUI() {
  document.querySelectorAll("[data-opp-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.oppMode === oppMode);
  });
  $("opp-spec-wrap").classList.toggle("hidden", oppMode !== "specimen");
  $("f1-grid").classList.toggle("hidden", oppMode === "specimen");
}

function renderPolicyStatus() {
  const pill = $("policy-pill");
  const txt = $("policy-pill-text");
  pill.classList.toggle("ready", !!labState.policy_ready);
  pill.classList.toggle("pending", !labState.policy_ready);
  txt.textContent = labState.policy_ready ? "DNA POLICY ONLINE" : "TRAINING POLICY...";
}

function syncControls() {
  const muteIco = settings.muted ? ico("volume-x") : ico("volume-2");
  $("lab-mute-btn").innerHTML = muteIco;
  $("lab-mute-btn").classList.toggle("muted", settings.muted);
  $("ctrl-mute").innerHTML = muteIco;
  $("ctrl-mute").classList.toggle("muted", settings.muted);
  $("ctrl-speed").textContent = speedLabel(settings.sim_speed);
}

// ---------------------------------------------------------------------------
// Fight Execution & 3D Replay Viewer
// ---------------------------------------------------------------------------
function resolveOpponentConfig() {
  if (oppMode === "specimen") {
    const spec = labState.specimens.find((s) => s.id === oppSpecId) || labState.specimens[0];
    if (spec) {
      return {
        fighter1: spec.fighter_id,
        dna1: spec.dna.slice(),
        label1: spec.name,
        specimen1_id: spec.id,
        opp_dna_mode: "fixed",
      };
    }
  }
  const fMeta = labState.fighters.find((f) => f.id === oppFighter) || { name: oppFighter };
  if (oppMode === "zero") {
    return {
      fighter1: oppFighter,
      dna1: new Array(DNA_DIM).fill(0),
      label1: `${fMeta.name} [0]`,
      specimen1_id: null,
      opp_dna_mode: "fixed",
    };
  }
  if (oppMode === "mirror") {
    return {
      fighter1: oppFighter,
      dna1: subjectDna.slice(),
      label1: `${fMeta.name} [Mirror]`,
      specimen1_id: null,
      opp_dna_mode: "fixed",
    };
  }
  const rnd = Array.from({ length: DNA_DIM }, () => clampVal(Math.random() * 2 - 1));
  return {
    fighter1: oppFighter,
    dna1: rnd,
    label1: `${fMeta.name} [Rnd]`,
    specimen1_id: null,
    opp_dna_mode: "random",
  };
}

function currentSubjectLabel() {
  const customName = $("spec-name-input").value.trim();
  if (customName) return customName;
  if (subjectSpecId) {
    const sp = labState.specimens.find((s) => s.id === subjectSpecId);
    if (sp) return sp.name;
  }
  const fMeta = labState.fighters.find((f) => f.id === subjectFighter);
  return fMeta ? fMeta.name : subjectFighter;
}

async function launchSingleFight(overrideReq = null) {
  if (!labState.policy_ready) {
    showToast("DNA policy is still training — wait a moment and try again.");
    return;
  }
  const opp = resolveOpponentConfig();
  const req = overrideReq || {
    fighter0: subjectFighter,
    dna0: subjectDna.slice(),
    label0: currentSubjectLabel(),
    specimen0_id: subjectSpecId,
    fighter1: opp.fighter1,
    dna1: opp.dna1,
    label1: opp.label1,
    specimen1_id: opp.specimen1_id,
    ...(lockSeed ? { seed: lockedSeed } : {}),
  };
  lastMatchRequest = { ...req };

  $("watch-loading-sub").textContent = "Running FiLM-DNA combat simulation on CPU...";
  $("watch-loading").classList.remove("hidden");
  try {
    const res = await apiPost("/api/dna/fight", req);
    if (res.fight && res.fight.seed && !lockSeed) {
      lockedSeed = res.fight.seed;
      $("seed-readout").textContent = `#${String(lockedSeed).slice(-6)}`;
    }
    await watchFightIn3D(res.fight);
    refreshState(false);
  } catch (err) {
    $("watch-loading").classList.add("hidden");
    showToast(err.message || "Fight simulation failed");
  }
}

async function runBenchmark() {
  if (!labState.policy_ready) {
    showToast("DNA policy is still training — wait a moment.");
    return;
  }
  const btn = $("btn-benchmark");
  btn.disabled = true;
  btn.textContent = "RUNNING ×8...";
  const opp = resolveOpponentConfig();
  try {
    const res = await apiPost("/api/dna/benchmark", {
      fighter0: subjectFighter,
      dna0: subjectDna.slice(),
      label0: currentSubjectLabel(),
      fighter1: opp.fighter1,
      dna1: opp.dna1,
      label1: opp.label1,
      opp_dna_mode: opp.opp_dna_mode,
      count: 8,
    });
    renderBenchmarkResults(res);
    refreshState(false);
  } catch (err) {
    showToast(err.message || "Benchmark failed");
  } finally {
    btn.disabled = false;
    btn.textContent = "BENCHMARK ×8";
  }
}

function renderBenchmarkResults(data) {
  const s = data.summary;
  const wrClass = s.win_rate >= 62 ? "" : s.win_rate >= 40 ? "mid" : "low";
  $("bench-stats").innerHTML = `
    <div class="bench-metric"><span class="bench-metric-val ${wrClass}">${s.win_rate.toFixed(0)}%</span><span class="bench-metric-lbl">Win Rate</span></div>
    <div class="bench-metric"><span class="bench-metric-val">${s.wins}-${s.losses}-${s.draws}</span><span class="bench-metric-lbl">W-L-D</span></div>
    <div class="bench-metric"><span class="bench-metric-val">${s.ko_wins} KO · ${s.ringout_wins} RO</span><span class="bench-metric-lbl">Finish Split</span></div>
    <div class="bench-metric"><span class="bench-metric-val">${s.avg_duration.toFixed(1)}s</span><span class="bench-metric-lbl">Avg Time</span></div>
    <div class="bench-metric"><span class="bench-metric-val">${s.avg_dmg.toFixed(0)}</span><span class="bench-metric-lbl">Avg Dmg</span></div>
    <div class="bench-metric"><span class="bench-metric-val">${s.avg_brk.toFixed(1)}</span><span class="bench-metric-lbl">Parts Broken</span></div>
  `;
  $("bench-pills").innerHTML = data.fights
    .map((f, idx) => {
      const cls = f.winner === 0 ? "win" : f.winner === 1 ? "loss" : "";
      const mark = f.winner === 0 ? "W" : f.winner === 1 ? "L" : "D";
      const tag = f.reason === "RING-OUT" ? "RO" : "KO";
      return `<button class="bout-pill ${cls}" data-bench-watch="${f.id}" type="button">#${idx + 1} ${mark} · ${tag} (${f.duration.toFixed(1)}s)</button>`;
    })
    .join("");
  $("bench-pills").querySelectorAll("[data-bench-watch]").forEach((b) => {
    const fObj = data.fights.find((x) => x.id === Number(b.dataset.benchWatch));
    b.addEventListener("click", () => {
      if (fObj) watchFightIn3D(fObj);
    });
  });
  $("bench-card").classList.remove("hidden");
}

async function watchFightIn3D(fight) {
  activeFight = fight;
  $("watch-loading-sub").textContent = "Loading 3D models & fight replay...";
  $("watch-loading").classList.remove("hidden");
  try {
    await ensureWasmLoaded();
    const needed = new Set([fight.fighter0.id, fight.fighter1.id]);
    const tasks = [
      fetch(`/api/dna/fights/${fight.id}/replay`).then((r) => {
        if (!r.ok) throw new Error(`Replay HTTP ${r.status}`);
        return r.arrayBuffer();
      }),
    ];
    for (const fid of needed) {
      if (!uploadedGlbs.has(fid)) {
        tasks.push(
          fetch(`/api/assets/fighter/${encodeURIComponent(fid)}.glb`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((ab) => {
              if (ab) {
                tr_register_fighter_glb(fid, new Uint8Array(ab));
                uploadedGlbs.add(fid);
              }
            })
        );
      }
      if (!uploadedBanners.has(fid)) {
        tasks.push(
          fetch(`/api/assets/banner/${encodeURIComponent(fid)}.jpg`)
            .then((r) => (r.ok ? r.arrayBuffer() : null))
            .then((ab) => {
              if (ab) {
                tr_register_fighter_banner(fid, new Uint8Array(ab));
                uploadedBanners.add(fid);
              }
            })
        );
      }
    }
    const [replayBuf] = await Promise.all(tasks);

    screen = "arena";
    arenaPaused = false;
    lastRenderedPaused = null;
    $("lab-shell").classList.add("hidden");
    $("arena-hud").classList.remove("hidden");
    $("ko-splash").classList.add("hidden");
    $("ko-actions").classList.add("hidden");
    $("letterbox-top").classList.remove("open");
    $("letterbox-bot").classList.remove("open");
    $("hud-top").classList.remove("dimmed");
    $("arena-controls").classList.remove("hidden-cutscene");

    $("hud-name-0").textContent = fight.label0 || fight.fighter0.name;
    $("hud-name-1").textContent = fight.label1 || fight.fighter1.name;
    $("hud-dna-0").textContent = fight.dna0_code || "";
    $("hud-dna-1").textContent = fight.dna1_code || "";
    $("hp-fill-0").style.width = "100%";
    $("hp-trail-0").style.width = "100%";
    $("hp-fill-1").style.width = "100%";
    $("hp-trail-1").style.width = "100%";
    $("hp-fill-0").classList.remove("low");
    $("hp-fill-1").classList.remove("low");

    syncControls();
    pushCmd({ cmd: "set_speed", speed: settings.sim_speed });
    pushCmd({ cmd: "set_muted", muted: settings.muted });
    tr_load_replay(new Uint8Array(replayBuf));
    setArenaCrowdAmbience(true);
  } catch (err) {
    showToast(err.message || "Unable to load 3D replay");
  } finally {
    $("watch-loading").classList.add("hidden");
  }
}

function exitArenaToLab() {
  screen = "lab";
  setArenaCrowdAmbience(false);
  pushCmd({ cmd: "back_to_lobby" });
  $("arena-hud").classList.add("hidden");
  $("lab-shell").classList.remove("hidden");
}

function onFrame(jsonStr) {
  if (screen !== "arena") return;
  let s;
  try { s = JSON.parse(jsonStr); } catch (_) { return; }

  const nextPaused = !!s.paused;
  if (nextPaused !== lastRenderedPaused) {
    arenaPaused = nextPaused;
    lastRenderedPaused = nextPaused;
    $("ctrl-play").innerHTML = arenaPaused ? ico("play") : ico("pause");
  }

  const p0 = Math.max(0, Math.min(100, (s.hp0 / Math.max(1, s.max_hp0)) * 100));
  const p1 = Math.max(0, Math.min(100, (s.hp1 / Math.max(1, s.max_hp1)) * 100));
  $("hp-fill-0").style.width = `${p0.toFixed(1)}%`;
  $("hp-trail-0").style.width = `${p0.toFixed(1)}%`;
  $("hp-fill-1").style.width = `${p1.toFixed(1)}%`;
  $("hp-trail-1").style.width = `${p1.toFixed(1)}%`;
  $("hp-fill-0").classList.toggle("low", p0 > 0 && p0 < 25);
  $("hp-fill-1").classList.toggle("low", p1 > 0 && p1 < 25);

  const rem = Math.max(0, s.max_dur - s.time);
  const frac = Math.max(0, Math.min(100, (rem / Math.max(1, s.max_dur)) * 100));
  const warn = rem < 8.0 || s.sudden_death;
  $("hud-timer").textContent = String(Math.ceil(rem)).padStart(2, "0");
  $("hud-timer").classList.toggle("warn", warn);
  $("hud-timer-bar").style.width = `${frac.toFixed(1)}%`;
  $("hud-timer-bar").classList.toggle("warn", warn);

  const inCutscene = s.ko_cutscene > 0.0;
  $("letterbox-top").classList.toggle("open", inCutscene);
  $("letterbox-bot").classList.toggle("open", inCutscene);
  $("hud-top").classList.toggle("dimmed", inCutscene);
  $("arena-controls").classList.toggle("hidden-cutscene", inCutscene);
  $("ko-flash").style.opacity = (s.ko_flash * 0.45).toFixed(3);

  const popLayer = $("popup-layer");
  if (s.popups && s.popups.length) {
    popLayer.innerHTML = s.popups
      .map((p) => `<div class="dmg-pop ${p.kind}" style="left:${(p.x * 100).toFixed(1)}%;top:${(p.y * 100).toFixed(1)}%;opacity:${p.alpha.toFixed(2)}">${p.text}</div>`)
      .join("");
  } else if (popLayer.childElementCount > 0) {
    popLayer.innerHTML = "";
  }

  if (s.result) {
    const res = s.result;
    const splash = $("ko-splash");
    if (inCutscene) {
      splash.classList.add("hidden");
      $("ko-actions").classList.add("hidden");
    } else {
      splash.classList.remove("hidden");
      splash.classList.toggle("ringout", res.reason === "RING-OUT");
      $("ko-title").textContent = res.reason;
      const pWrap = $("ko-portrait-wrap");
      if (res.winner === 0 || res.winner === 1) {
        const wId = res.winner === 0 ? s.fighter0_id : s.fighter1_id;
        const wName = res.winner === 0
          ? (activeFight?.label0 || s.fighter0_name)
          : (activeFight?.label1 || s.fighter1_name);
        $("ko-portrait").src = portraitUrl(wId);
        pWrap.classList.remove("hidden");
        $("ko-eyebrow").textContent = `${res.duration.toFixed(1)}s · WINNER`;
        $("ko-sub").textContent = wName.toUpperCase();
      } else {
        pWrap.classList.add("hidden");
        $("ko-eyebrow").textContent = `${res.duration.toFixed(1)}s`;
        $("ko-sub").textContent = "DRAW";
      }
      $("ko-actions").classList.remove("hidden");
    }
  }
}

// ---------------------------------------------------------------------------
// State Sync & Wiring
// ---------------------------------------------------------------------------
async function refreshState(renderGrids = true) {
  try {
    const data = await apiGet("/api/dna/state");
    labState = data;
    renderPolicyStatus();
    if (renderGrids) {
      selectSubjectFighter(subjectFighter);
      selectOppFighter(oppFighter);
      renderGeneSliders();
      renderOpponentUI();
    }
    renderSpecimensAndSelectors();
    renderRecent();
  } catch (err) {
    showToast(err.message || "Failed to connect to DNA Lab server");
  }
}

function selectSubjectFighter(fid) {
  subjectFighter = fid;
  renderFighterGrid("f0-grid", subjectFighter, (nextFid) => {
    subjectSpecId = null;
    selectSubjectFighter(nextFid);
  });
  syncSequencerReadouts();
}

function selectOppFighter(fid) {
  oppFighter = fid;
  renderFighterGrid("f1-grid", oppFighter, selectOppFighter);
}

function wireUI() {
  $("ctrl-back").innerHTML = ico("arrow-left");
  $("ctrl-replay").innerHTML = ico("rotate-ccw");
  $("ctrl-play").innerHTML = ico("pause");
  syncControls();

  const toggleMute = () => {
    settings.muted = !settings.muted;
    persistSettings();
    syncControls();
    setArenaCrowdAmbience(screen === "arena" && !settings.muted);
    pushCmd({ cmd: "set_muted", muted: settings.muted });
  };
  $("lab-mute-btn").addEventListener("click", toggleMute);
  $("ctrl-mute").addEventListener("click", toggleMute);

  $("btn-rand").addEventListener("click", () => {
    subjectDna = Array.from({ length: DNA_DIM }, () => clampVal(Math.random() * 2 - 1));
    subjectSpecId = null;
    subjectLineage = { parent_a: null, parent_b: null, generation: 1 };
    helixPulse = 1.0;
    syncSequencerReadouts();
  });

  $("btn-mutate").addEventListener("click", () => {
    subjectDna = subjectDna.map((v) => clampVal(v + (Math.random() * 2 - 1) * 0.25));
    subjectSpecId = null;
    helixPulse = 0.85;
    syncSequencerReadouts();
  });

  $("btn-invert").addEventListener("click", () => {
    subjectDna = subjectDna.map((v) => clampVal(-v));
    subjectSpecId = null;
    helixPulse = 0.9;
    syncSequencerReadouts();
  });

  $("btn-zero").addEventListener("click", () => {
    subjectDna = new Array(DNA_DIM).fill(0);
    subjectSpecId = null;
    subjectLineage = { parent_a: null, parent_b: null, generation: 1 };
    syncSequencerReadouts();
  });

  const applyCode = () => {
    const dec = decodeDnaCode($("dna-code-input").value);
    if (!dec) {
      showToast("Invalid DNA code format (expected DNA-XX-XXXX-XXXX-XXXX-XXXX)");
      return;
    }
    subjectDna = dec.dna;
    subjectSpecId = null;
    subjectLineage = { parent_a: null, parent_b: null, generation: 1 };
    selectSubjectFighter(dec.fighter_id);
    helixPulse = 1.0;
    showToast("DNA sequence decoded into sequencer.", true);
  };
  $("btn-apply-code").addEventListener("click", applyCode);
  $("dna-code-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      applyCode();
    }
  });

  $("btn-copy-code").addEventListener("click", async () => {
    const code = encodeDnaCode(subjectFighter, subjectDna);
    try {
      await navigator.clipboard.writeText(code);
      showToast(`Copied ${code}`, true);
    } catch (_) {
      $("dna-code-input").select();
      showToast("DNA code selected — press Ctrl+C to copy.", true);
    }
  });

  $("btn-save-spec").addEventListener("click", async () => {
    const name = $("spec-name-input").value.trim();
    try {
      const res = await apiPost("/api/dna/specimens", {
        name,
        fighter_id: subjectFighter,
        dna: subjectDna,
        parent_a: subjectLineage.parent_a,
        parent_b: subjectLineage.parent_b,
        generation: subjectLineage.generation,
      });
      subjectSpecId = res.specimen.id;
      $("spec-name-input").value = "";
      showToast(`Saved specimen "${res.specimen.name}"`, true);
      await refreshState(false);
    } catch (err) {
      showToast(err.message || "Could not save specimen");
    }
  });

  $("opp-mode-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-opp-mode]");
    if (!btn) return;
    oppMode = btn.dataset.oppMode;
    renderOpponentUI();
  });

  $("opp-spec-select").addEventListener("change", (e) => {
    oppSpecId = Number(e.target.value);
  });

  $("btn-fight-3d").addEventListener("click", () => launchSingleFight());
  $("btn-benchmark").addEventListener("click", runBenchmark);

  $("chk-lock-seed").addEventListener("change", (e) => {
    lockSeed = !!e.target.checked;
    $("seed-readout").textContent = `#${String(lockedSeed).slice(-6)}`;
  });
  $("btn-roll-seed").addEventListener("click", () => {
    lockedSeed = Math.floor(100000 + Math.random() * 899999);
    $("seed-readout").textContent = `#${lockedSeed}`;
  });

  $("btn-splice").addEventListener("click", () => {
    const idA = Number($("splice-a").value);
    const idB = Number($("splice-b").value);
    const mut = parseFloat($("splice-mut").value) || 0;
    const spA = labState.specimens.find((s) => s.id === idA);
    const spB = labState.specimens.find((s) => s.id === idB);
    if (!spA || !spB) return;

    const child = [];
    for (let i = 0; i < DNA_DIM; i++) {
      const pickParent = Math.random() < 0.5 ? spA.dna[i] : spB.dna[i];
      const blend = Math.random() < 0.35 ? (spA.dna[i] + spB.dna[i]) * 0.5 : pickParent;
      const noise = (Math.random() * 2 - 1) * mut;
      child.push(clampVal(blend + noise));
    }
    subjectDna = child;
    subjectSpecId = null;
    subjectLineage = {
      parent_a: spA.name,
      parent_b: spB.name,
      generation: Math.max(spA.generation, spB.generation) + 1,
    };
    selectSubjectFighter(Math.random() < 0.5 ? spA.fighter_id : spB.fighter_id);
    $("spec-name-input").value = `${spA.name.slice(0, 7)}×${spB.name.slice(0, 7)}`;
    helixPulse = 1.25;
    showToast(`Spliced Gen ${subjectLineage.generation} hybrid from ${spA.name} × ${spB.name}`, true);
  });

  $("specimen-rack").addEventListener("click", async (e) => {
    const loadBtn = e.target.closest("[data-spec-load]");
    if (loadBtn) {
      const sp = labState.specimens.find((s) => s.id === Number(loadBtn.dataset.specLoad));
      if (!sp) return;
      subjectDna = sp.dna.slice();
      subjectSpecId = sp.id;
      subjectLineage = { parent_a: sp.parent_a, parent_b: sp.parent_b, generation: sp.generation };
      $("spec-name-input").value = sp.name;
      selectSubjectFighter(sp.fighter_id);
      helixPulse = 0.9;
      return;
    }
    const vsBtn = e.target.closest("[data-spec-vs]");
    if (vsBtn) {
      oppSpecId = Number(vsBtn.dataset.specVs);
      oppMode = "specimen";
      $("opp-spec-select").value = String(oppSpecId);
      renderOpponentUI();
      return;
    }
    const delBtn = e.target.closest("[data-spec-del]");
    if (delBtn) {
      const id = Number(delBtn.dataset.specDel);
      try {
        await apiDelete(`/api/dna/specimens/${id}`);
        if (subjectSpecId === id) subjectSpecId = null;
        await refreshState(false);
      } catch (err) {
        showToast(err.message || "Delete failed");
      }
    }
  });

  $("recent-list").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-watch-fight]");
    if (!btn) return;
    const f = labState.recent.find((x) => x.id === Number(btn.dataset.watchFight));
    if (f) watchFightIn3D(f);
  });

  $("ctrl-back").addEventListener("click", exitArenaToLab);
  $("ko-back-btn").addEventListener("click", exitArenaToLab);

  const restartReplay = () => {
    $("ko-splash").classList.add("hidden");
    $("ko-actions").classList.add("hidden");
    arenaPaused = false;
    lastRenderedPaused = false;
    $("ctrl-play").innerHTML = ico("pause");
    pushCmd({ cmd: "replay_from_start" });
  };
  $("ctrl-replay").addEventListener("click", restartReplay);
  $("ko-replay-btn").addEventListener("click", restartReplay);

  $("ko-rematch-btn").addEventListener("click", () => {
    if (lastMatchRequest) {
      const nextReq = { ...lastMatchRequest };
      delete nextReq.seed;
      launchSingleFight(nextReq);
    } else {
      exitArenaToLab();
    }
  });

  const togglePause = () => {
    arenaPaused = !arenaPaused;
    lastRenderedPaused = arenaPaused;
    $("ctrl-play").innerHTML = arenaPaused ? ico("play") : ico("pause");
    pushCmd({ cmd: "set_paused", paused: arenaPaused });
  };
  $("ctrl-play").addEventListener("click", togglePause);
  window.addEventListener("keydown", (e) => {
    if (screen === "arena" && e.code === "Space" && e.target.tagName !== "INPUT") {
      e.preventDefault();
      togglePause();
    }
  });

  $("ctrl-speed").addEventListener("click", () => {
    settings.sim_speed = nextSpeed(settings.sim_speed);
    persistSettings();
    syncControls();
    pushCmd({ cmd: "set_speed", speed: settings.sim_speed });
  });

  const unlockAudio = () => {
    ensureAudio();
    if (screen === "arena") setArenaCrowdAmbience(true);
  };
  window.addEventListener("pointerdown", unlockAudio, { passive: true });
  window.addEventListener("keydown", unlockAudio, { passive: true });
}

window.TableRoyaleBridge = {
  onReady: () => {},
  drainCommands: () => {
    if (!pendingCommands.length) return "";
    const out = JSON.stringify(pendingCommands);
    pendingCommands = [];
    return out;
  },
  onFrame,
  playImpact,
  playFloorHit,
  playScrape,
  playJointCreak,
  playCrowdReact,
  playBell,
  playFinalHit,
  playRingOut,
  setMuted: (m) => {
    settings.muted = !!m;
    persistSettings();
    setArenaCrowdAmbience(!settings.muted && screen === "arena");
  },
  loadSettings: () => {
    try { return localStorage.getItem(SETTINGS_KEY) || ""; } catch (_) { return ""; }
  },
  saveSettings: (jsonStr) => {
    try { localStorage.setItem(SETTINGS_KEY, jsonStr); } catch (_) {}
  },
};

async function boot() {
  wireUI();
  await refreshState(true);
  selectSubjectFighter(subjectFighter);
  selectOppFighter(oppFighter);
  startHelixLoop();
  // Poll policy status gently while training is running
  setInterval(() => {
    if (!labState.policy_ready && screen === "lab") {
      refreshState(false);
    }
  }, 4000);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
