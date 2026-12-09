import initWasm, {
  tr_load_replay,
  tr_register_fighter_banner,
  tr_register_fighter_glb,
} from "./viewer.js";
import { enterLab, initLab, leaveLab, returnToLab } from "./lab.js";

const LAB_ONLY_MODE = true;
const SETTINGS_KEY = "table_royale_settings_v2";
const ICONS = window.LUCIDE_ICONS || {};
const ico = (name) => ICONS[name] || "";
const $ = (id) => document.getElementById(id);

let settings = {
  muted: false,
  sim_speed: 1.0,
  auto_orbit: false,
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
// Studio Sample-Based Arena Audio Engine (35+ Real CC0/PD Recordings)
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

function pick(arr) {
  return arr[Math.floor(Math.random() * arr.length)];
}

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
        const decay = Math.pow(1 - i / irLen, 3.0);
        data[i] = (Math.random() * 2 - 1) * decay * 0.42;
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
  const startOff = Math.min(offset, Math.max(0, buf.duration - 0.05));
  src.start(now, startOff);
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
    const roar = drawFromBag(roarBag, ["roar0", "roar1", "roar2"]);
    const cheer = drawFromBag(cheerBag, ["cheer0", "cheer1", "cheer2", "cheer3", "cheer4", "cheer5"]);
    playSample(roar, { gain: 0.86, rate: 0.98, rateJitter: 0.06, reverb: 0.22, offset: Math.random() * 0.25 });
    playSample(cheer, { gain: 0.46, rate: 1.02, rateJitter: 0.07, reverb: 0.20, delay: 0.14 });
  } else {
    const cheer = drawFromBag(cheerBag, ["cheer0", "cheer1", "cheer2", "cheer3", "cheer4", "cheer5"]);
    playSample(cheer, {
      gain: level >= 0.75 ? 0.56 : 0.38,
      rate: 0.96 + level * 0.07,
      rateJitter: 0.08,
      reverb: 0.18,
      offset: Math.random() * 0.30,
    });
  }
}

function playBell() {
  playSample("bell", { gain: 0.72, rate: 1.0, rateJitter: 0.02, reverb: 0.50 });
}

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
// Application State & Secure API Helpers
// ---------------------------------------------------------------------------
let authMode = "login";
let currentUser = null;
let authProviders = { metamask: true, google: false, github: false, telegram: false, telegram_bot_id: null };
let userIdentities = [];
let pendingOAuth = null;
let tgScriptPromise = null;
let appState = { upcoming: [], recent: [], catalog: [], server_now: 0 };
let serverClockDelta = 0; // server_now - local_epoch_sec
let knownFinishedIds = new Set();
let screen = "auth"; // "auth" | "lobby" | "arena"
let activeTab = "arena";
let arenaPaused = false;
let lastRenderedPaused = null;
let pendingCommands = [];
let wasmPromise = null;
let wasmReady = false;
const uploadedGlbs = new Set();
const uploadedBanners = new Set();
let pollTimer = null;
let countdownTimer = null;
let activeLabMatch = null;
let labMatchLaunching = false;

const portraitUrl = (fid) => `/api/assets/portrait/${encodeURIComponent(fid)}.webp`;
const speedLabel = (s) => (Math.abs(s - 1.0) < 0.05 ? "1×" : `${s.toFixed(1)}×`);
const nextSpeed = (s) => (s < 0.75 ? 1.0 : s < 1.25 ? 1.5 : s < 1.75 ? 2.0 : 0.5);

function pushCmd(obj) {
  pendingCommands.push(obj);
}

async function apiGet(path) {
  const res = await fetch(path, { credentials: "same-origin", cache: "no-store" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(path, body = {}) {
  const res = await fetch(path, {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-Requested-With": "TableRoyale",
    },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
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

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
}

function fmtCountdown(secsLeft) {
  const s = Math.max(0, Math.ceil(secsLeft));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function syncControls() {
  const muteIco = settings.muted ? ico("volume-x") : ico("volume-2");
  $("lobby-mute-btn").innerHTML = muteIco;
  $("lobby-mute-btn").classList.toggle("muted", settings.muted);
  $("ctrl-mute").innerHTML = muteIco;
  $("ctrl-mute").classList.toggle("muted", settings.muted);
  $("ctrl-speed").textContent = speedLabel(settings.sim_speed);
}

function updateUserHeader() {
  if (!currentUser) return;
  $("user-login").textContent = currentUser.login;
  $("user-elo").textContent = `${Math.round(currentUser.elo)} ELO`;
  $("user-admin-tag").classList.toggle("hidden", !currentUser.is_admin);
}

const PROVIDER_META = {
  metamask: { name: "MetaMask", ico: "metamask" },
  google: { name: "Google", ico: "google" },
  github: { name: "GitHub", ico: "github" },
  telegram: { name: "Telegram", ico: "telegram" },
};

function syncProviderButtons() {
  for (const key of ["metamask", "google", "github", "telegram"]) {
    const btn = $(`oauth-btn-${key}`);
    if (!btn) continue;
    const enabled = !!authProviders[key];
    btn.classList.toggle("unconfigured", !enabled);
    btn.title = enabled ? `Continue with ${PROVIDER_META[key].name}` : `${PROVIDER_META[key].name} is not configured on server yet`;
  }
}

function showAuthError(msg) {
  const el = $("auth-error");
  if (!msg) {
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function showPendingOAuth(pending) {
  pendingOAuth = pending;
  $("auth-main-wrap").classList.add("hidden");
  $("oauth-complete-wrap").classList.remove("hidden");
  const meta = PROVIDER_META[pending.provider] || { name: pending.provider, ico: "link-2" };
  $("oauth-pending-ico").innerHTML = ico(meta.ico);
  $("oauth-pending-provider").textContent = meta.name;
  $("oauth-pending-label").textContent = pending.provider_label || "";
  $("oauth-complete-login").value = pending.suggested_login || "";
  $("oauth-complete-error").classList.add("hidden");
  $("oauth-complete-login").focus();
}

function hidePendingOAuth() {
  pendingOAuth = null;
  $("oauth-complete-wrap").classList.add("hidden");
  $("auth-main-wrap").classList.remove("hidden");
}

function showAccountModalMessage(msg) {
  const el = $("account-modal-msg");
  if (!msg) {
    el.classList.add("hidden");
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function renderAccountModal() {
  const list = $("account-providers-list");
  if (!list) return;
  const byProv = new Map(userIdentities.map((x) => [x.provider, x]));
  list.innerHTML = ["metamask", "google", "github", "telegram"]
    .map((key) => {
      const meta = PROVIDER_META[key];
      const linked = byProv.get(key);
      const configured = !!authProviders[key];
      const sub = linked ? linked.label : configured ? "Not connected" : "Not configured on server";
      const btn = linked
        ? `<button class="account-action-btn unlink" type="button" data-account-unlink="${key}">Unlink</button>`
        : `<button class="account-action-btn" type="button" data-account-link="${key}" ${configured ? "" : "disabled"}>Connect</button>`;
      return `
        <div class="account-provider-row">
          <div class="account-provider-left">
            <span class="oauth-ico">${ico(meta.ico)}</span>
            <div>
              <div class="account-provider-name">${escHtml(meta.name)}</div>
              <div class="account-provider-sub">${escHtml(sub)}</div>
            </div>
          </div>
          ${btn}
        </div>
      `;
    })
    .join("");
}

function loadTelegramWidgetScript() {
  if (window.Telegram && window.Telegram.Login) return Promise.resolve();
  if (!tgScriptPromise) {
    tgScriptPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "https://telegram.org/js/telegram-widget.js?22";
      s.async = true;
      s.onload = () => {
        if (window.Telegram && window.Telegram.Login) resolve();
        else reject(new Error("Telegram Login script failed to initialize."));
      };
      s.onerror = () => reject(new Error("Could not load Telegram Login widget."));
      document.head.appendChild(s);
    });
  }
  return tgScriptPromise;
}

async function handleExternalAuthResponse(res, mode) {
  if (res.identities) userIdentities = res.identities;
  if (mode === "link") {
    renderAccountModal();
    showAccountModalMessage("");
    return;
  }
  if (res.authenticated && res.user) {
    currentUser = res.user;
    hidePendingOAuth();
    showLobbyScreen();
    return;
  }
  if (res.needs_login && res.pending_oauth) {
    showPendingOAuth(res.pending_oauth);
  }
}

async function startMetaMaskAuth(mode = "login") {
  const reportErr = (msg) => (mode === "link" ? showAccountModalMessage(msg) : showAuthError(msg));
  reportErr("");
  const eth = window.ethereum;
  if (!eth || typeof eth.request !== "function") {
    reportErr("MetaMask extension not detected in this browser.");
    return;
  }
  try {
    const accounts = await eth.request({ method: "eth_requestAccounts" });
    const address = Array.isArray(accounts) && accounts[0] ? String(accounts[0]) : "";
    if (!address) {
      reportErr("No Ethereum account selected.");
      return;
    }
    const ch = await apiPost("/api/auth/metamask/nonce", { address, mode });
    const signature = await eth.request({
      method: "personal_sign",
      params: [ch.message, address],
    });
    const res = await apiPost("/api/auth/metamask/verify", {
      nonce: ch.nonce,
      signature,
    });
    await handleExternalAuthResponse(res, mode);
  } catch (err) {
    if (err && err.code === 4001) {
      reportErr("Wallet signature request was cancelled.");
    } else {
      reportErr(err?.message || "MetaMask sign-in failed.");
    }
  }
}

async function startTelegramAuth(mode = "login") {
  const reportErr = (msg) => (mode === "link" ? showAccountModalMessage(msg) : showAuthError(msg));
  reportErr("");
  if (!authProviders.telegram || !authProviders.telegram_bot_id) {
    reportErr("Telegram OAuth is not configured on this server yet.");
    return;
  }
  try {
    await loadTelegramWidgetScript();
    window.Telegram.Login.auth(
      { bot_id: authProviders.telegram_bot_id, request_access: false },
      async (tgData) => {
        if (!tgData) {
          reportErr("Telegram sign-in was cancelled.");
          return;
        }
        try {
          const res = await apiPost("/api/auth/telegram/verify", { data: tgData, mode });
          await handleExternalAuthResponse(res, mode);
        } catch (err) {
          reportErr(err?.message || "Telegram verification failed.");
        }
      }
    );
  } catch (err) {
    reportErr(err?.message || "Telegram sign-in failed.");
  }
}

function startProviderAuth(provider, mode = "login") {
  const reportErr = (msg) => (mode === "link" ? showAccountModalMessage(msg) : showAuthError(msg));
  if (!authProviders[provider]) {
    reportErr(`${PROVIDER_META[provider]?.name || provider} is not configured on this server yet.`);
    return;
  }
  if (provider === "metamask") {
    startMetaMaskAuth(mode);
    return;
  }
  if (provider === "telegram") {
    startTelegramAuth(mode);
    return;
  }
  if (provider === "google" || provider === "github") {
    const q = mode === "link" ? "?mode=link" : "";
    window.location.assign(`/api/auth/${provider}/start${q}`);
  }
}

function showAuthScreen(errorMsg = "") {
  screen = "auth";
  currentUser = null;
  userIdentities = [];
  clearInterval(pollTimer);
  clearInterval(countdownTimer);
  setArenaCrowdAmbience(false);
  activeLabMatch = null;
  $("table_royale_canvas").classList.remove("active");
  leaveLab();
  $("account-modal").classList.add("hidden");
  $("lobby").classList.add("hidden");
  $("arena-hud").classList.add("hidden");
  $("auth-screen").classList.remove("hidden");
  syncProviderButtons();
  if (pendingOAuth) {
    showPendingOAuth(pendingOAuth);
  } else {
    hidePendingOAuth();
    showAuthError(errorMsg);
  }
}

function showLobbyScreen() {
  screen = "lobby";
  $("auth-screen").classList.add("hidden");
  $("arena-hud").classList.add("hidden");
  setArenaCrowdAmbience(false);
  updateUserHeader();
  clearInterval(pollTimer);
  clearInterval(countdownTimer);
  if (LAB_ONLY_MODE) {
    $("lobby").classList.add("hidden");
    enterLab();
    return;
  }
  $("lobby").classList.remove("hidden");
  refreshState(true);
  pollTimer = setInterval(() => {
    if (screen === "lobby" && currentUser) refreshState(false);
  }, 4000);
  countdownTimer = setInterval(tickCountdowns, 500);
}

// ---------------------------------------------------------------------------
// State Rendering (3 Upcoming Fight Slots + Completed Fights + Player Leaderboard)
// ---------------------------------------------------------------------------
async function refreshState(initial = false) {
  try {
    const data = await apiGet("/api/state");
    serverClockDelta = data.server_now - Date.now() / 1000;
    currentUser = data.user;
    if (data.identities) userIdentities = data.identities;
    if (data.providers) authProviders = data.providers;
    appState = data;
    updateUserHeader();

    if (initial) {
      knownFinishedIds = new Set(data.recent.map((f) => f.id));
    } else {
      const newlyFinished = data.recent.find((f) => !knownFinishedIds.has(f.id));
      data.recent.forEach((f) => knownFinishedIds.add(f.id));
      if (newlyFinished) {
        showFightReadyToast(newlyFinished);
      }
    }

    renderUpcoming();
    renderRecent();
    if (activeTab === "leaderboard") refreshLeaderboard();
  } catch (err) {
    if (String(err.message).includes("401") || String(err.message).includes("Authentication")) {
      showAuthScreen();
    }
  }
}

function showFightReadyToast(f) {
  const toast = $("banner-toast");
  const wName = f.winner === 0 ? f.fighter0.name : f.winner === 1 ? f.fighter1.name : "Draw";
  const deltaTxt =
    f.my_elo_delta != null
      ? ` (${f.my_elo_delta >= 0 ? "+" : ""}${f.my_elo_delta.toFixed(1)} ELO)`
      : "";
  toast.innerHTML = `
    <span>Fight finished: <strong>${escHtml(f.fighter0.name)}</strong> vs <strong>${escHtml(f.fighter1.name)}</strong> — ${escHtml(wName)} by ${escHtml(f.reason)}${escHtml(deltaTxt)}</span>
    <button class="primary-cta sm" data-watch-id="${f.id}">Watch 3D</button>
  `;
  toast.classList.remove("hidden");
}

function renderUpcoming() {
  const grid = $("upcoming-grid");
  const isAdmin = !!currentUser?.is_admin;
  const catalog = appState.catalog || [];

  grid.innerHTML = appState.upcoming
    .map((f) => {
      const isCountdown = f.status === "countdown" && f.executes_at;
      const isRunning = f.status === "running";
      const locked = f.my_bet !== null || isRunning;
      const secsLeft = isCountdown ? f.executes_at - (Date.now() / 1000 + serverClockDelta) : 0;

      let pillHtml = `<span class="status-pill">WAITING FOR BETS</span>`;
      if (isRunning) {
        pillHtml = `<span class="status-pill running">FIGHTING...</span>`;
      } else if (isCountdown) {
        pillHtml = `<span class="status-pill live" data-exec-at="${f.executes_at}">${ico("clock")}<span>${fmtCountdown(secsLeft)}</span></span>`;
      }

      const renderSide = (sideIdx, fighter, odds, count, colorCls) => {
        const picked = f.my_bet === sideIdx;
        const dimmed = f.my_bet !== null && !picked;
        const cta = picked ? "YOUR BET" : f.my_bet !== null ? "LOCKED" : `BET ${odds.toFixed(2)}×`;
        return `
          <button class="bet-side ${colorCls} ${picked ? "picked" : ""} ${dimmed ? "dimmed" : ""}"
                  data-bet-fight="${f.id}" data-bet-side="${sideIdx}" ${locked ? "disabled" : ""}>
            <div class="bet-art"><img src="${portraitUrl(fighter.id)}" alt="${escHtml(fighter.name)}" /></div>
            <div class="bet-name">${escHtml(fighter.name)}</div>
            <div class="bet-odds-row">
              <span class="bet-odds">${odds.toFixed(2)}×</span>
              <span class="bet-count">(${count})</span>
            </div>
            <div class="bet-cta">${cta}</div>
          </button>
        `;
      };

      let adminHtml = "";
      if (isAdmin && !isRunning && catalog.length) {
        const opts = (selId) =>
          catalog.map((c) => `<option value="${escHtml(c.id)}" ${c.id === selId ? "selected" : ""}>${escHtml(c.name)}</option>`).join("");
        adminHtml = `
          <div class="admin-bar" data-admin-fight="${f.id}">
            <div class="admin-selects">
              <select class="admin-select" data-admin-f0>${opts(f.fighter0.id)}</select>
              <select class="admin-select" data-admin-f1>${opts(f.fighter1.id)}</select>
            </div>
            <div class="admin-actions">
              <button class="pill-btn" type="button" data-admin-apply="${f.id}">Set Pair</button>
              <button class="pill-btn" type="button" data-admin-rand="${f.id}">Random</button>
            </div>
          </div>
        `;
      }

      return `
        <div class="fight-card ${isCountdown ? "countdown" : ""}">
          <div class="fight-head">
            <span class="slot-label">Ring ${f.slot + 1}</span>
            ${pillHtml}
          </div>
          <div class="matchup-sides">
            ${renderSide(0, f.fighter0, f.odds0, f.bets0, "blue")}
            <div class="vs-mid">VS</div>
            ${renderSide(1, f.fighter1, f.odds1, f.bets1, "red")}
          </div>
          ${adminHtml}
        </div>
      `;
    })
    .join("");
}

function tickCountdowns() {
  if (screen !== "lobby") return;
  let anyExpired = false;
  document.querySelectorAll("[data-exec-at]").forEach((el) => {
    const execAt = Number(el.dataset.execAt);
    const left = execAt - (Date.now() / 1000 + serverClockDelta);
    const span = el.querySelector("span");
    if (span) span.textContent = left <= 0 ? "00:00" : fmtCountdown(left);
    if (left <= 0) anyExpired = true;
  });
  if (anyExpired) refreshState(false);
}

function renderRecent() {
  const wrap = $("recent-fights");
  if (!appState.recent.length) {
    wrap.innerHTML = `<div class="recent-empty">No completed fights yet — place bets on both sides of any ring to start the 5-minute countdown!</div>`;
    return;
  }
  wrap.innerHTML = appState.recent
    .map((f) => {
      const w0 = f.winner === 0;
      const w1 = f.winner === 1;
      let deltaHtml = "";
      if (f.my_elo_delta != null) {
        const cls = f.my_elo_delta >= 0 ? "pos" : "neg";
        const sign = f.my_elo_delta >= 0 ? "+" : "";
        deltaHtml = `<span class="elo-delta ${cls}">${sign}${f.my_elo_delta.toFixed(1)} ELO</span>`;
      }
      return `
        <div class="recent-card">
          <div class="recent-left">
            <div class="recent-thumbs">
              <img class="${w0 ? "winner" : ""}" src="${portraitUrl(f.fighter0.id)}" alt="" />
              <img class="${w1 ? "winner" : ""}" src="${portraitUrl(f.fighter1.id)}" alt="" />
            </div>
            <div class="recent-meta">
              <div class="recent-title">
                <span class="${w0 ? "win-name" : ""}">${escHtml(f.fighter0.name)}</span>
                vs
                <span class="${w1 ? "win-name" : ""}">${escHtml(f.fighter1.name)}</span>
              </div>
              <div class="recent-sub">
                <span>${escHtml(f.reason || "FINISH")}</span>
                <span>${f.duration.toFixed(1)}s</span>
                <span>${f.bets0}v${f.bets1}</span>
                ${deltaHtml}
              </div>
            </div>
          </div>
          <button class="primary-cta sm" type="button" data-watch-id="${f.id}">Watch</button>
        </div>
      `;
    })
    .join("");
}

async function refreshLeaderboard() {
  try {
    const data = await apiGet("/api/leaderboard");
    const body = $("player-standings-body");
    if (!data.players.length) {
      body.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--ink-muted)">No players yet</td></tr>`;
      return;
    }
    body.innerHTML = data.players
      .map(
        (p) => `
          <tr class="${p.is_me ? "me" : ""}">
            <td class="col-rank">${p.rank}</td>
            <td><strong>${escHtml(p.login)}</strong></td>
            <td class="col-num elo-cell">${Math.round(p.elo)}</td>
            <td class="col-num">${p.wins}–${p.losses}</td>
            <td class="col-num">${p.win_rate.toFixed(0)}%</td>
          </tr>
        `
      )
      .join("");
  } catch (_) {}
}

// ---------------------------------------------------------------------------
// On-Demand Asset Fetch + 3D Server Replay Playback
// ---------------------------------------------------------------------------
async function loadReplayAndAssets(replayUrl, fighterIds) {
  await ensureWasmLoaded();
  const tasks = [
    fetch(replayUrl, { credentials: "same-origin" }).then((r) => {
      if (!r.ok) throw new Error("Failed to load replay");
      return r.arrayBuffer();
    }),
  ];

  for (const fid of new Set(fighterIds)) {
    if (!uploadedGlbs.has(fid)) {
      tasks.push(
        fetch(`/api/assets/fighter/${encodeURIComponent(fid)}.glb`, { credentials: "same-origin" })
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
        fetch(`/api/assets/banner/${encodeURIComponent(fid)}.jpg`, { credentials: "same-origin" })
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
  return replayBuf;
}

function enterArenaPlayback(name0, name1, replayBuf, primaryLabel, secondaryLabel) {
  screen = "arena";
  arenaPaused = false;
  lastRenderedPaused = null;
  $("lab-stage").classList.add("hidden");
  $("lobby").classList.add("hidden");
  $("table_royale_canvas").classList.add("active");
  $("arena-hud").classList.remove("hidden");
  $("ko-splash").classList.add("hidden");
  $("ko-actions").classList.add("hidden");
  $("ko-streak").classList.add("hidden");
  $("letterbox-top").classList.remove("open");
  $("letterbox-bot").classList.remove("open");
  $("hud-top").classList.remove("dimmed");
  $("arena-controls").classList.remove("hidden-cutscene");

  $("hud-name-0").textContent = name0;
  $("hud-name-1").textContent = name1;
  $("hp-fill-0").style.width = "100%";
  $("hp-trail-0").style.width = "100%";
  $("hp-fill-1").style.width = "100%";
  $("hp-trail-1").style.width = "100%";
  $("hp-fill-0").classList.remove("low");
  $("hp-fill-1").classList.remove("low");
  $("ko-primary-btn").textContent = primaryLabel;
  $("ko-secondary-btn").textContent = secondaryLabel;

  syncControls();
  pushCmd({ cmd: "set_speed", speed: settings.sim_speed });
  pushCmd({ cmd: "set_muted", muted: settings.muted });
  tr_load_replay(new Uint8Array(replayBuf));
  setArenaCrowdAmbience(true);
}

async function startLabMatch(unit, onUnitUpdated) {
  if (!unit || labMatchLaunching) return;
  labMatchLaunching = true;
  ensureAudio();
  $("watch-loading").classList.remove("hidden");
  $("watch-loading-sub").textContent = `${unit.name} · Finding opponent...`;

  try {
    const data = await apiPost(`/api/lab/units/${unit.id}/fight`, {});
    if (onUnitUpdated && data.unit) onUnitUpdated(data.unit);
    $("watch-loading-sub").textContent = `${data.unit.name} vs ${data.opponent.fighter.name}`;

    const replayBuf = await loadReplayAndAssets(data.replay_url, [
      data.unit.fighter_id,
      data.opponent.fighter_id,
    ]);
    activeLabMatch = { ...data, onUnitUpdated };
    enterArenaPlayback(
      data.unit.name,
      data.opponent.fighter.name,
      replayBuf,
      "Next Match",
      "Return to Lab"
    );
  } catch (err) {
    const toast = $("lab-toast");
    if (toast) {
      toast.textContent = err.message || "Unable to start fight";
      toast.classList.add("err");
      toast.classList.remove("hidden");
      setTimeout(() => toast.classList.add("hidden"), 2800);
    }
  } finally {
    $("watch-loading").classList.add("hidden");
    labMatchLaunching = false;
  }
}

async function watchCompletedFight(fightId) {
  const fight = appState.recent.find((f) => f.id === fightId);
  if (!fight) return;

  ensureAudio();
  $("watch-loading").classList.remove("hidden");
  $("watch-loading-sub").textContent = `Loading ${fight.fighter0.name} vs ${fight.fighter1.name}...`;

  try {
    const replayBuf = await loadReplayAndAssets(`/api/fights/${fightId}/replay`, [
      fight.fighter0.id,
      fight.fighter1.id,
    ]);
    activeLabMatch = null;
    enterArenaPlayback(
      fight.fighter0.name,
      fight.fighter1.name,
      replayBuf,
      "Replay",
      "Back to Fights"
    );
  } catch (err) {
    alert(err.message || "Unable to load fight replay");
  } finally {
    $("watch-loading").classList.add("hidden");
  }
}

function exitArenaToLobby() {
  screen = "lobby";
  setArenaCrowdAmbience(false);
  pushCmd({ cmd: "back_to_lobby" });
  $("arena-hud").classList.add("hidden");
  $("table_royale_canvas").classList.remove("active");
  if (LAB_ONLY_MODE || activeLabMatch) {
    activeLabMatch = null;
    returnToLab();
    return;
  }
  $("lobby").classList.remove("hidden");
  refreshState(false);
}

function onFrame(jsonStr) {
  if (screen !== "arena") return;
  let s;
  try {
    s = JSON.parse(jsonStr);
  } catch (_) {
    return;
  }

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
      .map(
        (p) =>
          `<div class="dmg-pop ${p.kind}" style="left:${(p.x * 100).toFixed(1)}%;top:${(p.y * 100).toFixed(1)}%;opacity:${p.alpha.toFixed(2)}">${p.text}</div>`
      )
      .join("");
  } else if (popLayer.childElementCount > 0) {
    popLayer.innerHTML = "";
  }

  // Keep KO splash hidden during the 2.55s slow-motion shatter explosion!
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
      const streakEl = $("ko-streak");
      const eyebrow = $("ko-eyebrow");
      if (activeLabMatch) {
        const m = activeLabMatch;
        const won = res.winner === 0;
        const lost = res.winner === 1;
        eyebrow.classList.toggle("win", won);
        eyebrow.classList.toggle("loss", lost);
        if (won || lost) {
          const wId = won ? m.unit.fighter_id : m.opponent.fighter_id;
          const wName = won ? m.unit.name : m.opponent.fighter.name;
          $("ko-portrait").src = portraitUrl(wId);
          pWrap.classList.remove("hidden");
          eyebrow.textContent = `${won ? "Victory" : "Defeat"} · ${res.duration.toFixed(1)}s`;
          $("ko-sub").textContent = wName;
        } else {
          pWrap.classList.add("hidden");
          eyebrow.textContent = `${res.duration.toFixed(1)}s`;
          $("ko-sub").textContent = "Draw";
        }
        const st = m.streak || { current: 0, best: 0, is_new_best: false };
        if (st.is_new_best) {
          streakEl.innerHTML = `${ico("trophy")}<span>New Best Streak · ${st.best}</span>`;
          streakEl.className = "ko-streak record";
        } else if (st.current > 0) {
          streakEl.innerHTML = `${ico("flame")}<span>Streak ${st.current}</span><span class="ko-streak-sep">·</span><span>Best ${st.best}</span>`;
          streakEl.className = "ko-streak";
        } else if (st.best > 0) {
          streakEl.innerHTML = `${ico("trophy")}<span>Best Streak · ${st.best}</span>`;
          streakEl.className = "ko-streak muted";
        } else {
          streakEl.classList.add("hidden");
        }
      } else {
        eyebrow.classList.remove("win", "loss");
        streakEl.classList.add("hidden");
        if (res.winner === 0 || res.winner === 1) {
          const wId = res.winner === 0 ? s.fighter0_id : s.fighter1_id;
          const wName = res.winner === 0 ? s.fighter0_name : s.fighter1_name;
          $("ko-portrait").src = portraitUrl(wId);
          pWrap.classList.remove("hidden");
          eyebrow.textContent = `${res.duration.toFixed(1)}s · WINNER`;
          $("ko-sub").textContent = wName;
        } else {
          pWrap.classList.add("hidden");
          eyebrow.textContent = `${res.duration.toFixed(1)}s`;
          $("ko-sub").textContent = "Draw";
        }
      }
      $("ko-actions").classList.remove("hidden");
    }
  }
}

// ---------------------------------------------------------------------------
// Wire UI Events & WASM Bridge
// ---------------------------------------------------------------------------
function wireUI() {
  $("btn-logout").innerHTML = `${ico("log-out")}<span>Sign Out</span>`;
  $("btn-ranks-refresh").innerHTML = ico("refresh-cw");
  $("ctrl-back").innerHTML = ico("arrow-left");
  $("ctrl-replay").innerHTML = ico("rotate-ccw");
  $("ctrl-play").innerHTML = ico("pause");
  $("user-link-ico").innerHTML = ico("link-2");
  $("account-modal-close").innerHTML = ico("x");
  initLab(ico, startLabMatch);
  document.querySelectorAll("[data-ico]").forEach((el) => {
    el.innerHTML = ico(el.dataset.ico);
  });
  syncControls();
  syncProviderButtons();

  document.querySelectorAll("[data-oauth-provider]").forEach((btn) => {
    btn.addEventListener("click", () => {
      startProviderAuth(btn.dataset.oauthProvider, "login");
    });
  });

  $("oauth-complete-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = $("oauth-complete-error");
    errEl.classList.add("hidden");
    const login = $("oauth-complete-login").value.trim();
    $("oauth-complete-submit").disabled = true;
    try {
      const res = await apiPost("/api/auth/oauth/complete", { login });
      currentUser = res.user;
      userIdentities = res.identities || [];
      hidePendingOAuth();
      showLobbyScreen();
    } catch (err) {
      errEl.textContent = err.message || "Could not create account.";
      errEl.classList.remove("hidden");
    } finally {
      $("oauth-complete-submit").disabled = false;
    }
  });

  $("oauth-complete-cancel").addEventListener("click", async () => {
    await apiPost("/api/auth/oauth/cancel").catch(() => {});
    hidePendingOAuth();
  });

  $("user-pill").addEventListener("click", () => {
    showAccountModalMessage("");
    renderAccountModal();
    $("account-modal").classList.remove("hidden");
  });
  $("account-modal-close").addEventListener("click", () => {
    $("account-modal").classList.add("hidden");
  });
  $("account-modal").addEventListener("click", (e) => {
    if (e.target === $("account-modal")) $("account-modal").classList.add("hidden");
  });
  $("account-providers-list").addEventListener("click", async (e) => {
    const linkBtn = e.target.closest("[data-account-link]");
    if (linkBtn && !linkBtn.disabled) {
      startProviderAuth(linkBtn.dataset.accountLink, "link");
      return;
    }
    const unlinkBtn = e.target.closest("[data-account-unlink]");
    if (unlinkBtn) {
      unlinkBtn.disabled = true;
      showAccountModalMessage("");
      try {
        const res = await apiPost("/api/auth/unlink", { provider: unlinkBtn.dataset.accountUnlink });
        userIdentities = res.identities || [];
        renderAccountModal();
      } catch (err) {
        showAccountModalMessage(err.message || "Could not unlink provider.");
        unlinkBtn.disabled = false;
      }
    }
  });

  const setAuthMode = (mode) => {
    authMode = mode;
    $("auth-tab-login").classList.toggle("active", mode === "login");
    $("auth-tab-register").classList.toggle("active", mode === "register");
    $("auth-repeat-wrap").classList.toggle("hidden", mode !== "register");
    $("auth-repeat").required = mode === "register";
    $("auth-password").autocomplete = mode === "register" ? "new-password" : "current-password";
    $("auth-submit").textContent = mode === "register" ? "Create Account" : "Sign In";
    $("auth-error").classList.add("hidden");
  };
  $("auth-tab-login").addEventListener("click", () => setAuthMode("login"));
  $("auth-tab-register").addEventListener("click", () => setAuthMode("register"));

  $("auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = $("auth-error");
    errEl.classList.add("hidden");
    const login = $("auth-login").value.trim();
    const password = $("auth-password").value;
    const password_repeat = $("auth-repeat").value;

    if (authMode === "register" && password !== password_repeat) {
      errEl.textContent = "Passwords do not match.";
      errEl.classList.remove("hidden");
      return;
    }

    $("auth-submit").disabled = true;
    try {
      const endpoint = authMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const payload = authMode === "register" ? { login, password, password_repeat } : { login, password };
      const res = await apiPost(endpoint, payload);
      currentUser = res.user;
      $("auth-password").value = "";
      $("auth-repeat").value = "";
      showLobbyScreen();
    } catch (err) {
      errEl.textContent = err.message || "Authentication failed.";
      errEl.classList.remove("hidden");
    } finally {
      $("auth-submit").disabled = false;
    }
  });

  $("btn-logout").addEventListener("click", async () => {
    await apiPost("/api/auth/logout").catch(() => {});
    showAuthScreen();
  });

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((el) => el.classList.toggle("active", el.dataset.tab === activeTab));
      document.querySelectorAll(".tab-panel").forEach((el) => el.classList.toggle("active", el.id === `tab-${activeTab}`));
      if (activeTab === "leaderboard") refreshLeaderboard();
    });
  });

  $("btn-ranks-refresh").addEventListener("click", refreshLeaderboard);

  const toggleMute = () => {
    settings.muted = !settings.muted;
    persistSettings();
    syncControls();
    setArenaCrowdAmbience(screen === "arena" && !settings.muted);
    pushCmd({ cmd: "set_muted", muted: settings.muted });
  };
  $("lobby-mute-btn").addEventListener("click", toggleMute);
  $("ctrl-mute").addEventListener("click", toggleMute);

  // Betting & Admin actions on the 3 upcoming cards
  $("upcoming-grid").addEventListener("click", async (e) => {
    const betBtn = e.target.closest("[data-bet-fight]");
    if (betBtn && !betBtn.disabled) {
      const fid = Number(betBtn.dataset.betFight);
      const side = Number(betBtn.dataset.betSide);
      betBtn.disabled = true;
      try {
        const data = await apiPost(`/api/fights/${fid}/bet`, { side });
        serverClockDelta = data.server_now - Date.now() / 1000;
        currentUser = data.user;
        appState = data;
        updateUserHeader();
        renderUpcoming();
        renderRecent();
      } catch (err) {
        alert(err.message || "Could not place bet");
        refreshState(false);
      }
      return;
    }

    const applyBtn = e.target.closest("[data-admin-apply]");
    if (applyBtn) {
      const fid = Number(applyBtn.dataset.adminApply);
      const bar = applyBtn.closest("[data-admin-fight]");
      const fighter0 = bar.querySelector("[data-admin-f0]").value;
      const fighter1 = bar.querySelector("[data-admin-f1]").value;
      try {
        const data = await apiPost(`/api/admin/fights/${fid}/pair`, { fighter0, fighter1 });
        serverClockDelta = data.server_now - Date.now() / 1000;
        appState = data;
        renderUpcoming();
      } catch (err) {
        alert(err.message || "Admin update failed");
      }
      return;
    }

    const randBtn = e.target.closest("[data-admin-rand]");
    if (randBtn) {
      const fid = Number(randBtn.dataset.adminRand);
      try {
        const data = await apiPost(`/api/admin/fights/${fid}/pair`, { randomize: true });
        serverClockDelta = data.server_now - Date.now() / 1000;
        appState = data;
        renderUpcoming();
      } catch (err) {
        alert(err.message || "Admin randomize failed");
      }
    }
  });

  // Watch buttons on recent fights & toast
  const onWatchClick = (e) => {
    const btn = e.target.closest("[data-watch-id]");
    if (!btn) return;
    $("banner-toast").classList.add("hidden");
    watchCompletedFight(Number(btn.dataset.watchId));
  };
  $("recent-fights").addEventListener("click", onWatchClick);
  $("banner-toast").addEventListener("click", onWatchClick);

  // In-Arena Replay controls
  $("ctrl-back").addEventListener("click", exitArenaToLobby);
  $("ko-secondary-btn").addEventListener("click", exitArenaToLobby);

  const restartReplay = () => {
    $("ko-splash").classList.add("hidden");
    $("ko-actions").classList.add("hidden");
    arenaPaused = false;
    lastRenderedPaused = false;
    $("ctrl-play").innerHTML = ico("pause");
    pushCmd({ cmd: "replay_from_start" });
  };
  $("ctrl-replay").addEventListener("click", restartReplay);
  $("ko-primary-btn").addEventListener("click", () => {
    if (activeLabMatch) {
      startLabMatch(activeLabMatch.unit, activeLabMatch.onUnitUpdated);
    } else {
      restartReplay();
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
  const params = new URLSearchParams(window.location.search);
  const authErr = params.get("auth_error") || "";
  const authNotice = params.get("auth_notice") || "";
  if (authErr || authNotice) {
    window.history.replaceState({}, "", window.location.pathname);
  }
  try {
    const me = await apiGet("/api/auth/me");
    if (me.providers) authProviders = me.providers;
    if (me.authenticated && me.user) {
      currentUser = me.user;
      userIdentities = me.identities || [];
      showLobbyScreen();
      if (authErr || authNotice) {
        renderAccountModal();
        showAccountModalMessage(authErr || authNotice);
        $("account-modal").classList.remove("hidden");
      }
      return;
    }
    if (me.pending_oauth) {
      pendingOAuth = me.pending_oauth;
    }
  } catch (_) {}
  showAuthScreen(authErr);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", boot);
} else {
  boot();
}
