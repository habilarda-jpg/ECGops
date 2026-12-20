// ECGops OMI decision support page: talks to the FastAPI service in src/ecgops/api.py.
// Plain JavaScript, no build step and no external libraries, so it works offline.
//
// The server returns P(OMI) and the decision for every configured weight (W4, W8) once.
// The "Standard / High sensitivity" toggle only switches which decision is shown; nothing is
// uploaded again. The 12-lead plot is drawn from the uploaded .med bytes in the browser.
"use strict";

const THEME_KEY = "ecgops-theme";
const MODE_KEY = "ecgops-mode";
const N_SAMPLES = 500;
const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];
const LAYOUT_WIDE = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]];
const LAYOUT_NARROW = [["I", "V1"], ["II", "V2"], ["III", "V3"], ["aVR", "V4"], ["aVL", "V5"], ["aVF", "V6"]];
const MODE_NAMES = { W4: "Standard", W8: "High sensitivity" };
const NARROW_PX = 600; // same breakpoint as the CSS phone layout
// Progress stages: [label, step number]. The step list under the bar mirrors these.
const STAGES = {
  read: ["Reading file", 1],
  upload: ["Uploading", 2],
  analyse: ["Analysing the 12 leads", 3],
};

const state = {
  weights: { W4: 0.2, W8: 1 / 9 }, // replaced by /health
  mode: "W4",
  result: null,     // last /predict response
  signal: null,     // Float32Array[12] in mV, for the plot
  busy: false,
  run: 0,           // bumped on every new analysis / clear; stale callbacks give up
  xhr: null,
  timer: null,
  stage: null,      // current progress stage, announced once per change
};

const $ = (id) => document.getElementById(id);
const pct = (p, digits = 1) => `${(100 * p).toFixed(digits)}%`;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/** Read a design token (CSS custom property) from the current theme. */
function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Turn an error response body into a readable message (FastAPI uses {"detail": ...}). */
function errorMessage(body, status) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("\n");
  return `Request failed (HTTP ${status}).`;
}

// ---------------------------------------------------------------- theme

function storedTheme() {
  try {
    const value = localStorage.getItem(THEME_KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch (_) {
    return "system"; // storage blocked: follow the OS
  }
}

function syncSegmented(fieldset, value) {
  for (const input of fieldset.querySelectorAll("input[type=radio]")) {
    input.checked = input.value === value;
    input.parentElement.classList.toggle("checked", input.checked);
  }
}

function applyTheme(choice, save) {
  const root = document.documentElement;
  if (choice === "light" || choice === "dark") root.setAttribute("data-theme", choice);
  else root.removeAttribute("data-theme");
  if (save) {
    try {
      if (choice === "system") localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, choice);
    } catch (_) { /* not remembered, but the page still switches */ }
  }
  syncSegmented($("theme-toggle"), choice);
  drawEcg();
}

function setupTheme() {
  applyTheme(storedTheme(), false);
  $("theme-toggle").addEventListener("change", (e) => {
    if (e.target.name === "theme") applyTheme(e.target.value, true);
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawEcg);
}

// ---------------------------------------------------------------- model status + examples

function setModelStatus(text, kind) {
  const pill = $("model-status");
  pill.dataset.state = kind;
  pill.querySelector(".status-text").textContent = text;
  pill.title = text; // full text when the pill is truncated
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const health = await response.json();
    state.weights = {};
    for (const w of health.weights) state.weights[w.weight] = w.threshold;
    if (!(state.mode in state.weights)) state.mode = health.default_weight;
    const ready = health.status === "ok";
    setModelStatus(
      ready ? `Model ready · ${health.members.length}-member ensemble` : "Model loading…",
      ready ? "ok" : "pending",
    );
    renderMode();
  } catch (err) {
    setModelStatus("Model unavailable", "bad");
  }
}

const EXAMPLE_ICON = '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d="M2 13h5l2-5 3.5 10 2.5-7 1.5 2H22"></path></svg>';

async function loadExamples() {
  const list = $("example-list");
  try {
    const response = await fetch("/samples");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const samples = await response.json();
    list.textContent = "";
    if (!samples.length) {
      list.innerHTML = '<p class="hint">No examples available.</p>';
      return;
    }
    for (const s of samples) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example";
      button.dataset.file = s.file;
      button.setAttribute("aria-pressed", "false");
      button.innerHTML = `<span class="example-icon">${EXAMPLE_ICON}</span>
        <span><span class="example-title"></span><br><span class="example-desc"></span></span>
        <span class="example-tag"></span>`;
      button.querySelector(".example-title").textContent = s.title;
      button.querySelector(".example-desc").textContent = s.description;
      button.querySelector(".example-tag").textContent = `Record ${s.record}`;
      button.addEventListener("click", () => analyseExample(s, button));
      list.appendChild(button);
    }
  } catch (err) {
    list.innerHTML = '<p class="hint">Examples could not be loaded.</p>';
  }
}

async function analyseExample(sample, button) {
  if (state.busy) return;
  markExample(button);
  try {
    const response = await fetch(`/samples/${encodeURIComponent(sample.file)}`);
    if (!response.ok) throw new Error(`Example not found (HTTP ${response.status}).`);
    await analyse(await response.blob(), sample.file);
  } catch (err) {
    showError(err.message);
  }
}

function markExample(button) {
  for (const b of document.querySelectorAll(".example")) {
    b.setAttribute("aria-pressed", b === button ? "true" : "false");
  }
}

// ---------------------------------------------------------------- progress

/**
 * Show progress for a stage ("read", "upload", "analyse" or "done").
 * The percentage updates often; the stage text and the screen-reader status change only
 * when the stage changes, so assistive technology is not flooded with announcements.
 */
function showProgress(stage, percent) {
  const value = Math.max(0, Math.min(100, Math.round(percent)));
  const done = stage === "done";
  const area = $("progress-area");
  area.hidden = false;
  area.classList.toggle("done", done);
  $("progress-percent").textContent = `${value}%`;
  $("progress-fill").style.transform = `scaleX(${value / 100})`;
  $("progress-bar").setAttribute("aria-valuenow", String(value));
  if (stage === state.stage) return;
  state.stage = stage;
  const step = done ? 4 : STAGES[stage][1];
  const text = done ? "Done" : `${STAGES[stage][0]}… (step ${step} of 3)`;
  $("progress-text").textContent = text;
  $("progress-bar").setAttribute("aria-valuetext", text);
  $("progress-status").textContent = done ? "Analysis complete." : text;
  for (const li of $("progress-steps").children) {
    const n = Number(li.dataset.step);
    li.dataset.state = n < step ? "done" : n === step ? "active" : "";
  }
}

function hideProgress() {
  $("progress-area").hidden = true;
  state.stage = null;
}

function stopTimer() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
}

/** While the server analyses, creep from `from` towards `to` (never reaching it). */
function creep(from, to, run) {
  stopTimer();
  let value = from;
  state.timer = setInterval(() => {
    if (run !== state.run) return stopTimer();
    value += (to - value) * 0.12;
    showProgress("analyse", value);
  }, 80);
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
}

function setBusy(busy) {
  state.busy = busy;
  $("result-card").setAttribute("aria-busy", busy ? "true" : "false");
  $("dropzone").setAttribute("aria-disabled", busy ? "true" : "false");
  for (const b of document.querySelectorAll(".example")) b.disabled = busy;
  $("clear").disabled = busy || (!state.result && !state.signal);
}

// ---------------------------------------------------------------- analysis

/** Parse .med bytes (int16 LE microvolts, samples x leads interleaved) -> 12 arrays in mV. */
function parseMed(buffer) {
  if (buffer.byteLength !== N_SAMPLES * LEADS.length * 2) return null;
  const view = new DataView(buffer);
  const leads = LEADS.map(() => new Float32Array(N_SAMPLES));
  for (let s = 0; s < N_SAMPLES; s++) {
    for (let l = 0; l < LEADS.length; l++) {
      const mv = view.getInt16((s * LEADS.length + l) * 2, true) / 1000;
      leads[l][s] = Math.max(-10, Math.min(10, mv));
    }
  }
  return leads;
}

function upload(blob, name, run) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", blob, name);
    const xhr = new XMLHttpRequest();
    state.xhr = xhr;
    xhr.open("POST", "/predict");
    xhr.responseType = "json";
    xhr.upload.onprogress = (event) => {
      if (run !== state.run || !event.lengthComputable) return;
      showProgress("upload", 10 + 40 * (event.loaded / event.total));
    };
    xhr.upload.onload = () => { if (run === state.run) creep(50, 95, run); };
    xhr.onload = () => {
      state.xhr = null;
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new Error(errorMessage(xhr.response, xhr.status)));
    };
    xhr.onerror = () => { state.xhr = null; reject(new Error("Network error: is the API running?")); };
    xhr.onabort = () => { state.xhr = null; reject(new DOMException("aborted", "AbortError")); };
    xhr.send(form);
  });
}

async function analyse(blob, name) {
  const run = ++state.run;
  showError("");
  setBusy(true);
  state.stage = null;
  showProgress("read", 2);
  try {
    const buffer = await blob.arrayBuffer();
    if (run !== state.run) return;
    showProgress("read", 10);
    const result = await upload(blob, name, run);
    if (run !== state.run) return;
    stopTimer();
    showProgress("done", 100);
    state.result = result;
    state.signal = parseMed(buffer);
    renderResult();
    drawEcg();
    renderLeadTable();
  } catch (err) {
    if (run !== state.run || err.name === "AbortError") return;
    stopTimer();
    hideProgress();
    // Cause first (from the API), then a way forward.
    showError(`${err.message}\nTry another .med file, or one of the examples above.`);
  } finally {
    if (run === state.run) setBusy(false);
  }
}

function clearAll() {
  state.run++;
  if (state.xhr) state.xhr.abort();
  stopTimer();
  state.result = null;
  state.signal = null;
  hideProgress();
  showError("");
  markExample(null);
  renderResult();
  drawEcg();
  renderLeadTable();
  setBusy(false);
}

// ---------------------------------------------------------------- result

function renderMode() {
  syncSegmented($("mode-toggle"), state.mode);
  const thr = state.weights[state.mode];
  $("mode-hint").textContent = state.mode === "W8"
    ? `Flags OMI when P(OMI) ≥ ${pct(thr)}: catches more occlusions, with more false alarms.`
    : `Flags OMI when P(OMI) ≥ ${pct(thr)}: the default balance of missed OMI and false alarms.`;
  renderResult();
}

function renderResult() {
  const r = state.result;
  $("result-empty").hidden = Boolean(r);
  $("result-body").hidden = !r;
  if (!r) {
    $("result-sub").textContent = "Load an ECG to see the assessment.";
    return;
  }
  const decision = r.decisions.find((d) => d.weight === state.mode) || r.decision;
  const other = r.decisions.find((d) => d.weight !== decision.weight);
  $("result-sub").textContent = `${MODE_NAMES[decision.weight] || decision.weight} mode (${decision.weight}).`;

  const box = $("decision");
  box.dataset.omi = String(decision.omi);
  $("decision-title").textContent = decision.omi
    ? "Findings suggest acute coronary occlusion (OMI)"
    : "No OMI pattern detected";
  $("decision-text").textContent = decision.omi
    ? "Consider urgent angiography."
    : "Continue standard evaluation.";

  $("prob-value").textContent = pct(r.p_omi);
  $("scale-fill").style.transform = `scaleX(${Math.max(0, Math.min(1, r.p_omi))})`;
  $("scale-mark").style.left = pct(decision.threshold, 2);
  $("scale-mark-label").textContent = `${decision.weight} ${pct(decision.threshold)}`;

  $("fact-threshold").textContent = `${pct(decision.threshold)} (${decision.weight})`;
  $("fact-other").textContent = other
    ? `${MODE_NAMES[other.weight] || other.weight}: ${other.omi ? "OMI" : "no OMI"}`
    : "–";
  $("fact-file").textContent = r.file;
  $("fact-latency").textContent = `${r.latency_ms.toFixed(1)} ms`;
}

function setupMode() {
  try {
    const saved = localStorage.getItem(MODE_KEY);
    if (saved === "W4" || saved === "W8") state.mode = saved;
  } catch (_) { /* default */ }
  $("mode-toggle").addEventListener("change", (e) => {
    if (e.target.name !== "mode") return;
    state.mode = e.target.value;
    try { localStorage.setItem(MODE_KEY, state.mode); } catch (_) { /* not remembered */ }
    renderMode();
  });
  renderMode();
}

// ---------------------------------------------------------------- 12-lead plot

function drawEcg() {
  const canvas = $("ecg-canvas");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const layout = width < NARROW_PX ? LAYOUT_NARROW : LAYOUT_WIDE;
  const rows = layout.length;
  const cols = layout[0].length;
  const pad = 10;
  const cellW = (width - pad * 2) / cols;
  const cellH = (height - pad * 2) / rows;

  // One amplitude scale for every lead: +-range mV, at least 1 mV, in 0.5 mV steps.
  let range = 1;
  if (state.signal) {
    let peak = 0;
    for (const lead of state.signal) for (const v of lead) peak = Math.max(peak, Math.abs(v));
    range = Math.max(1, Math.ceil(peak / 0.5) * 0.5);
  }
  const font = token("--font") || "system-ui, sans-serif";
  const colors = {
    minor: token("--ecg-minor"), major: token("--ecg-major"), base: token("--ecg-baseline"),
    trace: token("--trace"), label: token("--ecg-label"),
  };

  layout.forEach((row, r) => {
    row.forEach((leadName, c) => {
      const x0 = pad + c * cellW;
      const y0 = pad + r * cellH;
      const inner = { x: x0 + 4, y: y0 + 4, w: cellW - 8, h: cellH - 8 };
      const yOf = (mv) => inner.y + inner.h / 2 - (mv / range) * (inner.h / 2);
      const xOf = (s) => inner.x + (s / (N_SAMPLES - 1)) * inner.w;

      // grid: minor 0.1 mV / 10 samples (only when it is not too dense), major 0.5 mV / 50.
      ctx.lineWidth = 1;
      const minorPx = (0.1 / range) * (inner.h / 2);
      for (const [stepMv, stepS, color, show] of [
        [0.1, 10, colors.minor, minorPx >= 4],
        [0.5, 50, colors.major, true],
      ]) {
        if (!show) continue;
        ctx.strokeStyle = color;
        ctx.beginPath();
        for (let mv = -range; mv <= range + 1e-9; mv += stepMv) {
          const y = Math.round(yOf(mv)) + 0.5;
          ctx.moveTo(inner.x, y); ctx.lineTo(inner.x + inner.w, y);
        }
        for (let s = 0; s < N_SAMPLES; s += stepS) {
          const x = Math.round(xOf(s)) + 0.5;
          ctx.moveTo(x, inner.y); ctx.lineTo(x, inner.y + inner.h);
        }
        ctx.stroke();
      }
      ctx.strokeStyle = colors.base;
      ctx.beginPath();
      ctx.moveTo(inner.x, Math.round(yOf(0)) + 0.5);
      ctx.lineTo(inner.x + inner.w, Math.round(yOf(0)) + 0.5);
      ctx.stroke();

      ctx.fillStyle = colors.label;
      ctx.font = `600 12px ${font}`;
      ctx.textBaseline = "top";
      ctx.fillText(leadName, inner.x + 6, inner.y + 5);

      if (!state.signal) return;
      const values = state.signal[LEADS.indexOf(leadName)];
      ctx.strokeStyle = colors.trace;
      ctx.lineWidth = 1.4;
      ctx.lineJoin = "round";
      ctx.beginPath();
      for (let s = 0; s < N_SAMPLES; s++) {
        const x = xOf(s);
        const y = yOf(values[s]);
        if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
  });

  if (!state.signal) {
    ctx.fillStyle = colors.label;
    ctx.font = `14px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Load an ECG to draw its 12 leads", width / 2, height / 2);
    ctx.textAlign = "start";
  }
  canvas.setAttribute(
    "aria-label",
    state.signal
      ? `12-lead median beat of ${state.result ? state.result.file : "the loaded ECG"}, amplitude scale ±${range} mV.`
      : "12-lead median beat. No ECG loaded.",
  );
  $("ecg-sub").textContent = `Grid: 0.5 mV and 50 samples per major square; all leads on one scale (±${range} mV).`;
}

/** Fill the table alternative to the canvas: min, max and peak-to-peak per lead, in mV. */
function renderLeadTable() {
  const details = $("lead-table");
  const body = $("lead-table-body");
  body.textContent = "";
  details.hidden = !state.signal;
  if (!state.signal) {
    details.open = false;
    return;
  }
  const fmt = (v) => v.toFixed(2);
  LEADS.forEach((name, i) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of state.signal[i]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const row = document.createElement("tr");
    for (const [tag, text] of [["th", name], ["td", fmt(lo)], ["td", fmt(hi)], ["td", fmt(hi - lo)]]) {
      const cell = document.createElement(tag);
      if (tag === "th") cell.scope = "row";
      cell.textContent = text;
      row.appendChild(cell);
    }
    body.appendChild(row);
  });
}

// ---------------------------------------------------------------- drop zone

function setupDropzone() {
  const zone = $("dropzone");
  const input = $("file-input");
  const pick = (file) => {
    if (!file || state.busy) return;
    markExample(null);
    analyse(file, file.name);
  };
  zone.addEventListener("click", () => { if (!state.busy) input.click(); });
  zone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !state.busy) { e.preventDefault(); input.click(); }
  });
  input.addEventListener("change", () => { pick(input.files[0]); input.value = ""; });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    pick(e.dataTransfer.files[0]);
  });
}

// ---------------------------------------------------------------- start

let resizeFrame = 0;
new ResizeObserver(() => {
  cancelAnimationFrame(resizeFrame);
  resizeFrame = requestAnimationFrame(drawEcg);
}).observe($("ecg-canvas"));

if (reducedMotion.matches) document.documentElement.classList.add("reduced-motion");
// Keep the anchor offset for the sticky header in step with its real height.
new ResizeObserver(([entry]) => {
  document.documentElement.style.setProperty("--header-h", `${Math.round(entry.contentRect.height)}px`);
}).observe(document.querySelector(".topbar"));
setupTheme();
setupMode();
setupDropzone();
$("clear").addEventListener("click", clearAll);
loadHealth();
loadExamples();
drawEcg();
