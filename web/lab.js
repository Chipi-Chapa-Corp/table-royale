const DNA_DIM = 8;
const $ = (id) => document.getElementById(id);

let labCatalog = [];
let labUnits = [];
let labCounts = {};
let maxPerFighter = 3;
let activeUnitId = null;
let helixEditor = null;
let saveTimer = null;
let dirtyPending = false;
let toastTimer = null;

const portraitUrl = (fid) => `/api/assets/portrait/${encodeURIComponent(fid)}.webp`;

function escHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
}

function clampGene(v) {
  return Math.round(Math.max(-1, Math.min(1, v)) * 100) / 100;
}

function encodeDnaCode(fid, dna) {
  const ids = labCatalog.map((f) => f.id);
  const idx = Math.max(0, ids.indexOf(fid));
  const bytes = [idx, ...dna.map((v) => Math.round((Math.max(-1, Math.min(1, v)) + 1) * 127.5))];
  const hex = bytes.map((b) => b.toString(16).padStart(2, "0").toUpperCase()).join("");
  return `DNA-${hex.slice(0, 2)}-${hex.slice(2, 6)}-${hex.slice(6, 10)}-${hex.slice(10, 14)}-${hex.slice(14, 18)}`;
}

async function labReq(method, path, body = null) {
  const opts = {
    method,
    credentials: "same-origin",
    cache: "no-store",
    headers: { "X-Requested-With": "TableRoyale" },
  };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function showLabToast(msg, isErr = false) {
  const el = $("lab-toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("err", isErr);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 2800);
}

// ---------------------------------------------------------------------------
// 60fps Damped Magnetic 3D Cursor Tilt + Parallax + Specular Light
// ---------------------------------------------------------------------------
const magneticStates = new WeakMap();
const activeMagneticEls = new Set();
let magneticRaf = 0;

function tickMagnetic() {
  let keepGoing = false;
  for (const el of activeMagneticEls) {
    if (!el.isConnected) {
      activeMagneticEls.delete(el);
      continue;
    }
    const st = magneticStates.get(el);
    if (!st) continue;
    const ease = st.hover ? 0.14 : 0.10;
    st.rx += (st.trx - st.rx) * ease;
    st.ry += (st.try - st.ry) * ease;
    st.tx += (st.ttx - st.tx) * ease;
    st.ty += (st.tty - st.ty) * ease;
    st.sc += (st.tsc - st.sc) * ease;

    el.style.transform =
      `perspective(920px) translate3d(${st.tx.toFixed(2)}px, ${st.ty.toFixed(2)}px, 0) ` +
      `rotateX(${st.rx.toFixed(2)}deg) rotateY(${st.ry.toFixed(2)}deg) scale3d(${st.sc.toFixed(4)}, ${st.sc.toFixed(4)}, 1)`;
    el.style.setProperty("--sx", (st.ry / 10).toFixed(3));
    el.style.setProperty("--sy", (-st.rx / 10).toFixed(3));

    const settled =
      !st.hover &&
      Math.abs(st.rx) < 0.03 &&
      Math.abs(st.ry) < 0.03 &&
      Math.abs(st.tx) < 0.05 &&
      Math.abs(st.ty) < 0.05 &&
      Math.abs(st.sc - 1) < 0.0005;
    if (settled) {
      el.style.transform = "";
      activeMagneticEls.delete(el);
    } else {
      keepGoing = true;
    }
  }
  if (keepGoing) {
    magneticRaf = requestAnimationFrame(tickMagnetic);
  } else {
    magneticRaf = 0;
  }
}

function attachMagnetic3D(el, { maxTilt = 10.5, maxPull = 9, hoverScale = 1.028 } = {}) {
  if (magneticStates.has(el)) return;
  const st = { hover: false, rx: 0, ry: 0, tx: 0, ty: 0, sc: 1, trx: 0, try: 0, ttx: 0, tty: 0, tsc: 1 };
  magneticStates.set(el, st);

  const kick = () => {
    activeMagneticEls.add(el);
    if (!magneticRaf) magneticRaf = requestAnimationFrame(tickMagnetic);
  };

  el.addEventListener("pointerenter", () => {
    if (el.disabled || el.classList.contains("full")) return;
    st.hover = true;
    st.tsc = hoverScale;
    kick();
  });

  el.addEventListener("pointermove", (e) => {
    if (el.disabled || el.classList.contains("full")) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    const cx = Math.max(-1, Math.min(1, nx));
    const cy = Math.max(-1, Math.min(1, ny));

    st.hover = true;
    st.trx = -cy * maxTilt;
    st.try = cx * maxTilt;
    st.ttx = cx * maxPull;
    st.tty = cy * maxPull;
    st.tsc = hoverScale;

    el.style.setProperty("--mx", `${((cx + 1) * 50).toFixed(1)}%`);
    el.style.setProperty("--my", `${((cy + 1) * 50).toFixed(1)}%`);
    kick();
  });

  el.addEventListener("pointerleave", () => {
    st.hover = false;
    st.trx = 0;
    st.try = 0;
    st.ttx = 0;
    st.tty = 0;
    st.tsc = 1;
    kick();
  });
}

// ---------------------------------------------------------------------------
// Micro-DNA SVG Silhouette on Specimen Plates
// ---------------------------------------------------------------------------
function renderMicroStrandSvg(dna) {
  const w = 156;
  const h = 26;
  const mid = h / 2;
  const pad = 12;
  const step = (w - pad * 2) / (DNA_DIM - 1);
  const ptsA = [];
  const ptsB = [];
  const rungs = [];

  for (let i = 0; i < DNA_DIM; i++) {
    const x = pad + i * step;
    const v = dna[i] || 0;
    const yA = mid - v * 9.5;
    const yB = mid + v * 5.0;
    ptsA.push(`${x.toFixed(1)},${yA.toFixed(1)}`);
    ptsB.push(`${x.toFixed(1)},${yB.toFixed(1)}`);
    const col = v > 0.03 ? "#5ccca6" : v < -0.03 ? "#df7d65" : "rgba(238,242,240,0.28)";
    const r = 1.6 + Math.abs(v) * 1.4;
    rungs.push(`<line x1="${x.toFixed(1)}" y1="${yA.toFixed(1)}" x2="${x.toFixed(1)}" y2="${yB.toFixed(1)}" stroke="${col}" stroke-width="1" stroke-opacity="0.55" />`);
    rungs.push(`<circle cx="${x.toFixed(1)}" cy="${yA.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" />`);
  }

  return `<svg class="specimen-strand" viewBox="0 0 ${w} ${h}" fill="none" aria-hidden="true">
    <line x1="${pad}" y1="${mid}" x2="${w - pad}" y2="${mid}" stroke="rgba(238,242,240,0.08)" stroke-width="1" />
    <polyline points="${ptsB.join(" ")}" stroke="rgba(238,242,240,0.16)" stroke-width="1" fill="none" />
    <polyline points="${ptsA.join(" ")}" stroke="rgba(238,242,240,0.34)" stroke-width="1.2" fill="none" />
    ${rungs.join("")}
  </svg>`;
}

// ---------------------------------------------------------------------------
// Directly Sculptable 3D Double-Helix Canvas (ZERO Sliders!)
// ---------------------------------------------------------------------------
class HelixEditor {
  constructor(canvas, onChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.target = new Array(DNA_DIM).fill(0);
    this.disp = new Array(DNA_DIM).fill(0);
    this.vel = new Array(DNA_DIM).fill(0);
    this.hoverIdx = -1;
    this.dragIdx = -1;
    this.pointerDown = false;
    this.lastClickIdx = -1;
    this.lastClickAt = 0;
    this.phase = 0;
    this.running = false;
    this.layout = { padX: 56, spanX: 400, midY: 220, ampY: 140, w: 600, h: 440 };

    this._bindEvents();
  }

  setDna(dna, snap = false) {
    for (let i = 0; i < DNA_DIM; i++) {
      this.target[i] = clampGene(dna[i] || 0);
      if (snap) {
        this.disp[i] = this.target[i];
        this.vel[i] = 0;
      } else {
        this.vel[i] += (this.target[i] - this.disp[i]) * 0.12;
      }
    }
  }

  start() {
    if (this.running) return;
    this.running = true;
    const loop = () => {
      if (!this.running) return;
      this.draw();
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() {
    this.running = false;
  }

  _metrics() {
    const cw = this.canvas.clientWidth || 640;
    const ch = this.canvas.clientHeight || 440;
    const padX = Math.max(38, Math.min(72, cw * 0.085));
    const spanX = Math.max(120, cw - padX * 2);
    const midY = ch * 0.5;
    const ampY = Math.max(96, Math.min(162, ch * 0.34));
    this.layout = { padX, spanX, midY, ampY, w: cw, h: ch };
    return this.layout;
  }

  _nodePos(i) {
    const { padX, spanX, midY, ampY } = this.layout;
    const t = i / (DNA_DIM - 1);
    const x = padX + t * spanX;
    const y = midY - this.disp[i] * ampY;
    return { x, y, t };
  }

  _localCoords(e) {
    const rect = this.canvas.getBoundingClientRect();
    return { x: e.clientX - rect.left, y: e.clientY - rect.top };
  }

  _hitNode(x, y) {
    const { spanX } = this.layout;
    const colHalf = spanX / (DNA_DIM - 1) * 0.48;
    let best = -1;
    let bestD = Infinity;
    for (let i = 0; i < DNA_DIM; i++) {
      const p = this._nodePos(i);
      const dx = Math.abs(x - p.x);
      if (dx <= colHalf) {
        const d = Math.hypot(x - p.x, (y - p.y) * 0.45);
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      }
    }
    return best;
  }

  _applyY(idx, y) {
    if (idx < 0 || idx >= DNA_DIM) return;
    const { midY, ampY } = this.layout;
    let val = (midY - y) / ampY;
    if (Math.abs(val) < 0.035) val = 0;
    val = clampGene(val);
    if (val !== this.target[idx]) {
      this.target[idx] = val;
      this.onChange(this.target.slice());
    }
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      const { x, y } = this._localCoords(e);
      const idx = this._hitNode(x, y);
      if (idx < 0) return;

      const now = performance.now();
      if (idx === this.lastClickIdx && now - this.lastClickAt < 320) {
        this.target[idx] = 0;
        this.vel[idx] = 0;
        this.lastClickIdx = -1;
        this.onChange(this.target.slice());
        return;
      }
      this.lastClickIdx = idx;
      this.lastClickAt = now;

      this.pointerDown = true;
      this.dragIdx = idx;
      this.hoverIdx = idx;
      this.canvas.classList.add("dragging");
      try { this.canvas.setPointerCapture(e.pointerId); } catch (_) {}
      this._applyY(idx, y);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      const { x, y } = this._localCoords(e);
      if (this.pointerDown) {
        // Allow fluid horizontal sweeping across rungs while dragging
        const nearest = this._hitNode(x, y);
        const idx = nearest >= 0 ? nearest : this.dragIdx;
        this.dragIdx = idx;
        this.hoverIdx = idx;
        this._applyY(idx, y);
      } else {
        this.hoverIdx = this._hitNode(x, y);
      }
    });

    const release = (e) => {
      if (!this.pointerDown) return;
      this.pointerDown = false;
      this.dragIdx = -1;
      this.canvas.classList.remove("dragging");
      try { this.canvas.releasePointerCapture(e.pointerId); } catch (_) {}
    };
    this.canvas.addEventListener("pointerup", release);
    this.canvas.addEventListener("pointercancel", release);
    this.canvas.addEventListener("pointerleave", () => {
      if (!this.pointerDown) this.hoverIdx = -1;
    });

    this.canvas.addEventListener("wheel", (e) => {
      if (this.hoverIdx < 0) return;
      e.preventDefault();
      const step = e.deltaY < 0 ? 0.05 : -0.05;
      const next = clampGene(this.target[this.hoverIdx] + step);
      if (next !== this.target[this.hoverIdx]) {
        this.target[this.hoverIdx] = next;
        this.onChange(this.target.slice());
      }
    }, { passive: false });
  }

  _catmull(ctx, pts) {
    if (pts.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];
      const cp1x = p1.x + (p2.x - p0.x) / 6;
      const cp1y = p1.y + (p2.y - p0.y) / 6;
      const cp2x = p2.x - (p3.x - p1.x) / 6;
      const cp2y = p2.y - (p3.y - p1.y) / 6;
      ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
    }
    ctx.stroke();
  }

  draw() {
    const { padX, spanX, midY, ampY, w, h } = this._metrics();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (this.canvas.width !== pw || this.canvas.height !== ph) {
      this.canvas.width = pw;
      this.canvas.height = ph;
    }

    const ctx = this.ctx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Organic spring physics on all 8 base-pair nodes
    let normSq = 0;
    for (let i = 0; i < DNA_DIM; i++) {
      const force = (this.target[i] - this.disp[i]) * 0.24;
      this.vel[i] = (this.vel[i] + force) * 0.68;
      this.disp[i] += this.vel[i];
      if (Math.abs(this.target[i] - this.disp[i]) < 0.0008 && Math.abs(this.vel[i]) < 0.0008) {
        this.disp[i] = this.target[i];
        this.vel[i] = 0;
      }
      normSq += this.disp[i] * this.disp[i];
    }
    this.phase += 0.018 + Math.sqrt(normSq) * 0.003;

    // Subtle equilibrium baseline (0.00 axis) & outer ±1.00 reference marks
    const gradAxis = ctx.createLinearGradient(padX - 24, 0, padX + spanX + 24, 0);
    gradAxis.addColorStop(0, "rgba(238, 242, 240, 0)");
    gradAxis.addColorStop(0.12, "rgba(238, 242, 240, 0.11)");
    gradAxis.addColorStop(0.88, "rgba(238, 242, 240, 0.11)");
    gradAxis.addColorStop(1, "rgba(238, 242, 240, 0)");
    ctx.strokeStyle = gradAxis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX - 24, midY);
    ctx.lineTo(padX + spanX + 24, midY);
    ctx.stroke();

    // Sample continuous 3D double helix warped smoothly by the 8 sculpted genes
    const samples = 112;
    const strandA = [];
    const strandB = [];
    const evalGene = (t) => {
      const f = t * (DNA_DIM - 1);
      const i0 = Math.floor(f);
      const i1 = Math.min(DNA_DIM - 1, i0 + 1);
      const u = f - i0;
      // Smooth cosine interpolation between sculpted nodes
      const mu = (1 - Math.cos(u * Math.PI)) * 0.5;
      return this.disp[i0] * (1 - mu) + this.disp[i1] * mu;
    };

    for (let s = 0; s <= samples; s++) {
      const t = s / samples;
      const x = padX + t * spanX;
      const g = evalGene(t);
      const twist = t * Math.PI * 3.5 + this.phase;
      const breathe = Math.sin(twist) * (20 + Math.abs(g) * 14);
      const depth = Math.cos(twist);
      const centerShift = -g * ampY;
      // Primary sculpted strand follows user's exact node curve + subtle 3D helical breath
      const yA = midY + centerShift + breathe * 0.36;
      // Complementary anti-parallel DNA strand counter-balances organically
      const yB = midY - centerShift * 0.52 - breathe * 0.82;
      strandA.push({ x, y: yA, z: depth });
      strandB.push({ x, y: yB, z: -depth });
    }

    // Subtle secondary structural ticks between base pairs (organic helical texture)
    for (let s = 2; s < samples; s += 4) {
      const a = strandA[s];
      const b = strandB[s];
      ctx.strokeStyle = "rgba(238, 242, 240, 0.045)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }

    // Complementary backbone strand
    ctx.strokeStyle = "rgba(238, 242, 240, 0.18)";
    ctx.lineWidth = 1.6;
    this._catmull(ctx, strandB);

    // Primary backbone strand
    ctx.strokeStyle = "rgba(238, 242, 240, 0.44)";
    ctx.lineWidth = 2.2;
    this._catmull(ctx, strandA);

    // Draw the 8 interactive base-pair rungs & sculptable nodes
    for (let i = 0; i < DNA_DIM; i++) {
      const t = i / (DNA_DIM - 1);
      const x = padX + t * spanX;
      const g = this.disp[i];
      const absG = Math.abs(g);
      const twist = t * Math.PI * 3.5 + this.phase;
      const breathe = Math.sin(twist) * (20 + absG * 14);
      const yNode = midY - g * ampY;
      const yPair = midY + g * ampY * 0.52 - breathe * 0.82;

      const isActive = this.dragIdx === i;
      const isHover = this.hoverIdx === i;
      const rgb = g > 0.025 ? [92, 204, 166] : g < -0.025 ? [223, 125, 101] : [214, 224, 220];

      // Subtle vertical guide rail only on hovered/dragged rung
      if (isHover || isActive) {
        const railGrad = ctx.createLinearGradient(0, midY - ampY, 0, midY + ampY);
        railGrad.addColorStop(0, "rgba(238, 242, 240, 0)");
        railGrad.addColorStop(0.5, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.22)`);
        railGrad.addColorStop(1, "rgba(238, 242, 240, 0)");
        ctx.strokeStyle = railGrad;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, midY - ampY - 12);
        ctx.lineTo(x, midY + ampY + 12);
        ctx.stroke();
      }

      // Base-pair rung connecting primary sculpted node to complementary strand
      const rungGrad = ctx.createLinearGradient(x, yNode, x, yPair);
      rungGrad.addColorStop(0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(0.35 + absG * 0.6).toFixed(2)})`);
      rungGrad.addColorStop(1, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.14)`);
      ctx.strokeStyle = rungGrad;
      ctx.lineWidth = isActive ? 3.2 : isHover ? 2.5 : 1.5 + absG * 1.4;
      ctx.beginPath();
      ctx.moveTo(x, yNode);
      ctx.lineTo(x, yPair);
      ctx.stroke();

      // Complementary anchor dot
      ctx.beginPath();
      ctx.arc(x, yPair, 3.2 + absG * 1.6, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.36)`;
      ctx.fill();

      // Soft ambient halo around sculpted node
      const haloR = (isActive ? 34 : isHover ? 26 : 16) + absG * 10;
      const halo = ctx.createRadialGradient(x, yNode, 2, x, yNode, haloR);
      halo.addColorStop(0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(isActive ? 0.36 : isHover ? 0.24 : 0.10 + absG * 0.14).toFixed(2)})`);
      halo.addColorStop(1, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(x, yNode, haloR, 0, Math.PI * 2);
      ctx.fill();

      // Interactive base-pair node core
      const nodeR = isActive ? 9.5 : isHover ? 8.2 : 5.6 + absG * 2.2;
      ctx.beginPath();
      ctx.arc(x, yNode, nodeR, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
      ctx.fill();

      // Crisp inner highlight pin
      ctx.beginPath();
      ctx.arc(x, yNode, nodeR * 0.36, 0, Math.PI * 2);
      ctx.fillStyle = "#06090b";
      ctx.fill();

      // Floating signed numeric readout near node when active/hovered/non-zero
      if (isActive || isHover || absG > 0.02) {
        const val = this.target[i];
        const label = val > 0.005 ? `+${val.toFixed(2)}` : val.toFixed(2);
        const yText = g >= 0 ? yNode - nodeR - 12 : yNode + nodeR + 18;
        ctx.font = `${isActive || isHover ? 600 : 500} 11px ui-monospace, monospace`;
        ctx.textAlign = "center";
        ctx.fillStyle = isActive || isHover
          ? "#eef2f0"
          : `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0.82)`;
        ctx.fillText(label, x, yText);
      }

      // Clean index label along bottom floor
      ctx.font = "500 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = isActive || isHover ? "#eef2f0" : "rgba(154, 167, 163, 0.42)";
      ctx.fillText(`0${i + 1}`, x, h - 14);
    }
  }
}

// ---------------------------------------------------------------------------
// Gallery, Catalog Overlay & Genome Chamber
// ---------------------------------------------------------------------------
function renderLabGallery() {
  const grid = $("lab-specimen-grid");
  const totalLabel = $("lab-count-label");
  if (!grid) return;

  totalLabel.textContent = `${labUnits.length} ${labUnits.length === 1 ? "SPECIMEN" : "SPECIMENS"}`;

  const unitCards = labUnits
    .map(
      (u) => `
      <button class="specimen-plate" data-unit-id="${u.id}" type="button">
        <div class="specimen-light"></div>
        <div class="specimen-pool"></div>
        <div class="specimen-figure">
          <img class="specimen-img" src="${portraitUrl(u.fighter_id)}" alt="${escHtml(u.name)}" draggable="false" />
        </div>
        ${renderMicroStrandSvg(u.dna)}
        <div class="specimen-caption">
          <span class="specimen-name">${escHtml(u.name)}</span>
          <span class="specimen-sub">${escHtml(u.fighter.name)} · ${escHtml(u.dna_code.slice(4, 15))}</span>
        </div>
      </button>
    `
    )
    .join("");

  const hasCapacity = labCatalog.some((f) => (labCounts[f.id] || 0) < maxPerFighter);
  const addPlate = hasCapacity
    ? `
      <button class="specimen-plate add-plate" id="plate-add-unit" type="button">
        <div class="specimen-light"></div>
        <div class="add-crosshair"></div>
        <div class="specimen-caption">
          <span class="specimen-name">Add Specimen</span>
          <span class="specimen-sub">Zero DNA · Max ${maxPerFighter} / type</span>
        </div>
      </button>
    `
    : "";

  grid.innerHTML = unitCards + addPlate;

  grid.querySelectorAll(".specimen-plate").forEach((el) => {
    attachMagnetic3D(el, { maxTilt: 10.5, maxPull: 9, hoverScale: 1.03 });
  });

  grid.querySelectorAll("[data-unit-id]").forEach((btn) => {
    btn.addEventListener("click", () => openChamber(Number(btn.dataset.unitId)));
  });

  const addBtn = $("plate-add-unit");
  if (addBtn) {
    addBtn.addEventListener("click", openAddOverlay);
  }
}

function renderCatalogOverlay() {
  const grid = $("add-catalog-grid");
  if (!grid) return;

  grid.innerHTML = labCatalog
    .map((f) => {
      const cnt = labCounts[f.id] || 0;
      const full = cnt >= maxPerFighter;
      return `
        <button class="specimen-plate catalog-plate ${full ? "full" : ""}" data-add-fid="${escHtml(f.id)}" type="button" ${full ? "disabled" : ""}>
          <div class="specimen-light"></div>
          <div class="specimen-pool"></div>
          <div class="specimen-figure">
            <img class="specimen-img" src="${portraitUrl(f.id)}" alt="${escHtml(f.name)}" draggable="false" />
          </div>
          <div class="specimen-caption">
            <span class="specimen-name">${escHtml(f.name)}</span>
            <span class="specimen-sub">${escHtml(f.mass || "")}</span>
            <span class="catalog-cap">${cnt} / ${maxPerFighter}</span>
          </div>
        </button>
      `;
    })
    .join("");

  grid.querySelectorAll(".catalog-plate").forEach((el) => {
    attachMagnetic3D(el, { maxTilt: 11, maxPull: 8, hoverScale: 1.035 });
    el.addEventListener("click", async () => {
      const fid = el.dataset.addFid;
      if (!fid || el.disabled) return;
      el.disabled = true;
      try {
        const res = await labReq("POST", "/api/lab/units", { fighter_id: fid });
        labCounts = res.counts || labCounts;
        labUnits.unshift(res.unit);
        closeAddOverlay();
        renderLabGallery();
        openChamber(res.unit.id);
      } catch (err) {
        showLabToast(err.message || "Could not add specimen", true);
        el.disabled = false;
      }
    });
  });
}

function openAddOverlay() {
  renderCatalogOverlay();
  $("add-overlay").classList.remove("hidden");
}

function closeAddOverlay() {
  $("add-overlay").classList.add("hidden");
}

function activeUnit() {
  return labUnits.find((u) => u.id === activeUnitId) || null;
}

function setSaveState(txt) {
  const el = $("chamber-save-state");
  if (el) el.textContent = txt;
}

function scheduleUnitSave(immediate = false) {
  const u = activeUnit();
  if (!u) return;
  dirtyPending = true;
  setSaveState("SAVING...");
  clearTimeout(saveTimer);

  const commit = async () => {
    const cur = activeUnit();
    if (!cur) return;
    const payload = { name: cur.name, dna: cur.dna };
    dirtyPending = false;
    try {
      const res = await labReq("PATCH", `/api/lab/units/${cur.id}`, payload);
      Object.assign(cur, res.unit);
      if (activeUnitId === cur.id) {
        $("btn-chamber-code").textContent = cur.dna_code;
        setSaveState("SYNCED");
      }
    } catch (err) {
      setSaveState("ERROR");
      showLabToast(err.message || "Save failed", true);
    }
  };

  if (immediate) {
    commit();
  } else {
    saveTimer = setTimeout(commit, 320);
  }
}

function openChamber(unitId) {
  const u = labUnits.find((x) => x.id === unitId);
  if (!u) return;
  activeUnitId = u.id;
  $("lab-gallery-view").classList.add("hidden");
  $("dna-chamber").classList.remove("hidden");

  $("chamber-portrait").src = portraitUrl(u.fighter_id);
  $("chamber-portrait").alt = u.name;
  $("chamber-name-input").value = u.name;
  $("chamber-type-meta").textContent = `${u.fighter.name} · ${u.fighter.mass || ""}`;
  $("btn-chamber-code").textContent = u.dna_code;
  setSaveState("SYNCED");

  if (!helixEditor) {
    helixEditor = new HelixEditor($("helix-editor-canvas"), (nextDna) => {
      const cur = activeUnit();
      if (!cur) return;
      cur.dna = nextDna;
      cur.dna_code = encodeDnaCode(cur.fighter_id, cur.dna);
      $("btn-chamber-code").textContent = cur.dna_code;
      scheduleUnitSave(false);
    });
  }
  helixEditor.setDna(u.dna, true);
  helixEditor.start();
}

function closeChamber() {
  if (dirtyPending) {
    scheduleUnitSave(true);
  }
  activeUnitId = null;
  if (helixEditor) helixEditor.stop();
  $("dna-chamber").classList.add("hidden");
  $("lab-gallery-view").classList.remove("hidden");
  renderLabGallery();
}

export function initLab(icoFn) {
  $("chamber-back-ico").innerHTML = icoFn("arrow-left");
  $("btn-add-close").innerHTML = icoFn("x");

  attachMagnetic3D($("chamber-specimen-visual"), { maxTilt: 9, maxPull: 6, hoverScale: 1.02 });

  $("btn-open-add").addEventListener("click", openAddOverlay);
  $("btn-add-close").addEventListener("click", closeAddOverlay);
  $("add-overlay").addEventListener("click", (e) => {
    if (e.target === $("add-overlay")) closeAddOverlay();
  });

  $("btn-chamber-back").addEventListener("click", closeChamber);

  $("chamber-name-input").addEventListener("input", () => {
    const u = activeUnit();
    if (!u) return;
    const val = $("chamber-name-input").value.trim();
    if (val) {
      u.name = val.slice(0, 28);
      scheduleUnitSave(false);
    }
  });

  $("btn-chamber-code").addEventListener("click", async () => {
    const u = activeUnit();
    if (!u) return;
    try {
      await navigator.clipboard.writeText(u.dna_code);
      showLabToast(`Copied ${u.dna_code}`);
    } catch (_) {
      showLabToast(u.dna_code);
    }
  });

  $("btn-helix-random").addEventListener("click", () => {
    const u = activeUnit();
    if (!u || !helixEditor) return;
    const rnd = Array.from({ length: DNA_DIM }, () => clampGene(Math.random() * 2 - 1));
    u.dna = rnd;
    u.dna_code = encodeDnaCode(u.fighter_id, rnd);
    $("btn-chamber-code").textContent = u.dna_code;
    helixEditor.setDna(rnd, false);
    scheduleUnitSave(false);
  });

  $("btn-helix-mutate").addEventListener("click", () => {
    const u = activeUnit();
    if (!u || !helixEditor) return;
    const mut = u.dna.map((v) => clampGene(v + (Math.random() * 2 - 1) * 0.28));
    u.dna = mut;
    u.dna_code = encodeDnaCode(u.fighter_id, mut);
    $("btn-chamber-code").textContent = u.dna_code;
    helixEditor.setDna(mut, false);
    scheduleUnitSave(false);
  });

  $("btn-helix-zero").addEventListener("click", () => {
    const u = activeUnit();
    if (!u || !helixEditor) return;
    const z = new Array(DNA_DIM).fill(0);
    u.dna = z;
    u.dna_code = encodeDnaCode(u.fighter_id, z);
    $("btn-chamber-code").textContent = u.dna_code;
    helixEditor.setDna(z, false);
    scheduleUnitSave(false);
  });

  $("btn-chamber-delete").addEventListener("click", async () => {
    const u = activeUnit();
    if (!u) return;
    clearTimeout(saveTimer);
    dirtyPending = false;
    try {
      const res = await labReq("DELETE", `/api/lab/units/${u.id}`);
      labCounts = res.counts || labCounts;
      labUnits = labUnits.filter((x) => x.id !== u.id);
      activeUnitId = null;
      if (helixEditor) helixEditor.stop();
      $("dna-chamber").classList.add("hidden");
      $("lab-gallery-view").classList.remove("hidden");
      renderLabGallery();
      showLabToast("Specimen removed");
    } catch (err) {
      showLabToast(err.message || "Delete failed", true);
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!$("add-overlay").classList.contains("hidden")) {
      closeAddOverlay();
    } else if (!$("dna-chamber").classList.contains("hidden")) {
      closeChamber();
    }
  });
}

export async function enterLab() {
  $("lab-stage").classList.remove("hidden");
  $("dna-chamber").classList.add("hidden");
  $("add-overlay").classList.add("hidden");
  $("lab-gallery-view").classList.remove("hidden");
  activeUnitId = null;
  if (helixEditor) helixEditor.stop();

  try {
    const data = await labReq("GET", "/api/lab/state");
    labCatalog = data.catalog || [];
    labUnits = data.units || [];
    labCounts = data.counts || {};
    maxPerFighter = data.max_per_fighter || 3;
    renderLabGallery();
  } catch (err) {
    showLabToast(err.message || "Unable to load lab", true);
  }
}

export function leaveLab() {
  if (helixEditor) helixEditor.stop();
  activeUnitId = null;
  $("lab-stage").classList.add("hidden");
}
