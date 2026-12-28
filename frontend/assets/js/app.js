import { BioTwinScene3D } from "./scene3d.js?v=2";

const $ = (id) => document.getElementById(id);

const state = {
  streams: [],
  active: null,
  activeChannel: "heart_rate_bpm",
  stepIdx: 120,
  lastReport: null,
  playing: false,
  playTimer: null,
  scene3d: null,
  benchmarks: null,
};

function renderSparkCards() {
  const data = state.active;
  if (!data) return;
  const t = state.stepIdx;
  const grid = $("sparkGrid");
  grid.innerHTML = Object.entries(data.channels).map(([name, ch]) => {
    const sel = name === state.activeChannel ? "selected" : "";
    return `
      <div class="spark-card ${sel}" data-ch="${name}">
        <div class="s-name">${name.replace("_", " ")}</div>
        <div class="s-val">${ch.observed[t]} <span style="font-size:0.68rem;color:var(--muted)">${ch.unit}</span></div>
        <canvas id="sp_${name}" width="150" height="28"></canvas>
      </div>`;
  }).join("");

  grid.querySelectorAll(".spark-card").forEach((el) => {
    el.onclick = () => { state.activeChannel = el.dataset.ch; loadStream(state.active.stream.stream_id); };
  });

  Object.entries(data.channels).forEach(([name, ch]) => {
    const c = $(`sp_${name}`);
    if (!c) return;
    const ctx = c.getContext("2d");
    const arr = ch.observed, mn = Math.min(...arr), mx = Math.max(...arr), sp = Math.max(mx - mn, 1e-3);
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.strokeStyle = name === state.activeChannel ? "#c2410c" : "#3730a3";
    ctx.lineWidth = 1.5; ctx.beginPath();
    arr.forEach((v, i) => {
      const x = (i / (arr.length - 1)) * c.width;
      const y = c.height - 3 - ((v - mn) / sp) * (c.height - 6);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function drawChannelOverlay() {
  const data = state.active; if (!data) return;
  const ch = data.channels[state.activeChannel];
  const canvas = $("twinCanvas"), ctx = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height; ctx.clearRect(0, 0, w, h);
  const padL = 44, padR = 14, padT = 14, padB = 22, pw = w - padL - padR, ph = h - padT - padB;
  const all = [...ch.observed, ...ch.twin_expected];
  const mn = Math.min(...all), mx = Math.max(...all), pad = Math.max((mx - mn) * 0.12, 0.5);
  const lo = mn - pad, hi = mx + pad, n = ch.observed.length;
  const xOf = (i) => padL + (i / (n - 1)) * pw, yOf = (v) => padT + (1 - (v - lo) / (hi - lo)) * ph;

  ctx.strokeStyle = "#ede5d8"; ctx.fillStyle = "#6b6157"; ctx.font = "11px monospace";
  for (let i = 0; i <= 3; i++) {
    const v = lo + (i / 3) * (hi - lo), y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(v.toFixed(1), 4, y + 4);
  }
  data.stream.anomaly_mask.forEach((m, i) => {
    if (m === 1) { ctx.fillStyle = "rgba(185, 28, 28, 0.10)"; ctx.fillRect(xOf(i) - 2, padT, 5, ph); }
  });
  const line = (arr, col, width, dash = []) => {
    ctx.strokeStyle = col; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
    arr.forEach((v, i) => (i === 0 ? ctx.moveTo(xOf(i), yOf(v)) : ctx.lineTo(xOf(i), yOf(v))));
    ctx.stroke(); ctx.setLineDash([]);
  };
  line(ch.twin_expected, "#3730a3", 1.8, [5, 4]);
  line(ch.observed, "#c2410c", 2.3);
  const cx = xOf(state.stepIdx);
  ctx.strokeStyle = "#1e1915"; ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, h - padB); ctx.stroke();
}

function drawScoreAndDecomp() {
  const data = state.active; if (!data) return;
  const sc = data.scores.biotwin, th = data.thresholds.biotwin;
  const c1 = $("scoreCanvas"), x1 = c1.getContext("2d");
  x1.clearRect(0, 0, c1.width, c1.height);
  const padL = 44, padR = 14, padT = 10, padB = 18, pw = c1.width - padL - padR, ph = c1.height - padT - padB;
  const maxS = Math.max(...sc, th * 1.5, 4.0);
  const xOf = (i) => padL + (i / (sc.length - 1)) * pw, yOf = (v) => padT + (1 - Math.min(v / maxS, 1)) * ph;

  x1.strokeStyle = "#c2410c"; x1.setLineDash([5, 4]); x1.beginPath(); x1.moveTo(padL, yOf(th)); x1.lineTo(c1.width - padR, yOf(th)); x1.stroke(); x1.setLineDash([]);
  x1.strokeStyle = "#3730a3"; x1.lineWidth = 2.1; x1.beginPath();
  sc.forEach((v, i) => (i === 0 ? x1.moveTo(xOf(i), yOf(v)) : x1.lineTo(xOf(i), yOf(v))));
  x1.stroke();
  const cx = xOf(state.stepIdx);
  x1.strokeStyle = "#1e1915"; x1.beginPath(); x1.moveTo(cx, padT); x1.lineTo(cx, c1.height - padB); x1.stroke();

  const res = data.decomposition.residual;
  const c2 = $("decompCanvas"), x2 = c2.getContext("2d");
  x2.clearRect(0, 0, c2.width, c2.height);
  const maxR = Math.max(...res.map(Math.abs), 1.0);
  const ph2 = c2.height - 20;
  x2.strokeStyle = "#ede5d8"; x2.beginPath(); x2.moveTo(padL, c2.height / 2); x2.lineTo(c2.width - padR, c2.height / 2); x2.stroke();
  x2.strokeStyle = "#3f6212"; x2.lineWidth = 1.6; x2.beginPath();
  res.forEach((v, i) => {
    const px = padL + (i / (res.length - 1)) * pw, py = c2.height / 2 - (v / maxR) * (ph2 * 0.42);
    if (i === 0) x2.moveTo(px, py); else x2.lineTo(px, py);
  });
  x2.stroke();
}

function renderStatus() {
  const data = state.active; if (!data) return;
  const t = state.stepIdx, sc = data.scores.biotwin[t], th = data.thresholds.biotwin, div = sc / Math.max(th, 1e-3);
  $("stepBadge").textContent = `t = ${t} / ${data.stream.length - 1}`;
  $("stepSlider").max = data.stream.length - 1; $("stepSlider").value = t;
  $("healthNum").textContent = `${data.health_index}`;
  $("healthSub").textContent = div >= 1.0 ? "Residual Divergence Alert" : "Manifold Synchronized";
  $("hudHealth").textContent = `Twin Health ${data.health_index}/100`;
  $("hudScore").textContent = `Divergence ${div.toFixed(2)}x`;
  const pct = Math.min(100, data.health_index);
  $("gaugeArc").setAttribute("stroke-dasharray", `${(pct * 1.88).toFixed(1)} 200`);
  if (state.scene3d) state.scene3d.updateState({ channelsObj: data.channels, anomalyMask: data.stream.anomaly_mask, stepIdx: t, divergence: div });
}

async function generateSpotReport(scroll = false) {
  if (!state.active) return;
  try {
    const res = await fetch("/api/report", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stream_id: state.active.stream.stream_id, step: state.stepIdx }),
    });
    const rep = await res.json();
    state.lastReport = rep;
    $("reportTitle").textContent = `Diagnostic Memo · ${rep.stream_id} @ t=${rep.step_idx} (${rep.regime})`;
    $("memoSummary").innerHTML = `<strong>${rep.risk_summary.tier_label}</strong><br/><span style="font-size:0.78rem;color:var(--muted)">Score ${rep.risk_summary.anomaly_score} vs Cutoff ${rep.risk_summary.threshold} · Top Driver: <strong>${rep.risk_summary.top_driver}</strong></span><ul style="margin:8px 0 0;padding-left:16px;font-size:0.8rem;">${rep.recommendations.map(r => `<li>${r}</li>`).join("")}</ul>`;
    $("memoTableBody").innerHTML = rep.indicators.map((ind) => `<tr><td><strong>${ind.channel}</strong></td><td style="font-family:var(--mono)">${ind.observed} ${ind.unit}</td><td style="font-family:var(--mono)">${ind.twin_expected}</td><td style="font-family:var(--mono)">${ind.residual_z >= 0 ? "+" : ""}${ind.residual_z}σ</td><td><span class="status-pill status-${ind.status}">${ind.status}</span></td></tr>`).join("");
    if (scroll) $("spotReportCard").scrollIntoView({ behavior: "smooth" });
  } catch (e) { console.error(e); }
}

async function applyStreamData(data, addOpt = false) {
  state.active = data;
  state.stepIdx = data.default_step;
  if (addOpt) {
    const sel = $("streamSelect"), opt = document.createElement("option");
    opt.value = data.stream.stream_id; opt.textContent = `${data.stream.stream_id} · ${data.stream.regime}`;
    sel.prepend(opt); sel.value = opt.value;
  }
  renderSparkCards(); drawChannelOverlay(); drawScoreAndDecomp(); renderStatus();
  await generateSpotReport(false);
}

async function loadStream(sid) {
  const res = await fetch(`/api/streams/${sid}?channel=${encodeURIComponent(state.activeChannel)}`);
  await applyStreamData(await res.json(), false);
}

async function simulateRegime(regime) {
  const res = await fetch("/api/simulate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ regime, channel: state.activeChannel }) });
  await applyStreamData(await res.json(), true);
}

async function loadBenchmarks() {
  if (!state.benchmarks) state.benchmarks = await (await fetch("/api/benchmarks")).json();
  const b = state.benchmarks; if (!b.benchmarks) return;
  const ov = b.benchmarks.overall, reg = b.benchmarks.by_anomaly_regime;
  $("overallBenchWrap").innerHTML = `<table><thead><tr><th>Detector</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Nominal FPR</th></tr></thead><tbody>${[["BioTwin Forecaster + AE", ov.biotwin_forecaster_ae],["Isolation Forest", ov.isolation_forest],["Univariate EWMA Z", ov.univariate_ewma_z]].map(([n,m]) => `<tr><td><strong>${n}</strong></td><td>${m.roc_auc.toFixed(4)}</td><td>${m.pr_auc.toFixed(4)}</td><td>${m.f1_at_cal_thresh.toFixed(4)}</td><td>${m.false_positive_rate_pct}%</td></tr>`).join("")}</tbody></table>`;
  $("regimeBenchWrap").innerHTML = `<table><thead><tr><th>Regime</th><th>BioTwin ROC-AUC</th><th>IForest</th><th>Univariate-Z</th></tr></thead><tbody>${Object.entries(reg).map(([k,m]) => `<tr><td><strong>${k}</strong></td><td style="color:var(--copper)"><strong>${m.biotwin_roc_auc.toFixed(4)}</strong></td><td>${m.iforest_roc_auc.toFixed(4)}</td><td>${m.univariate_z_roc_auc.toFixed(4)}</td></tr>`).join("")}</tbody></table>`;
}

async function init() {
  try { state.scene3d = new BioTwinScene3D($("threeCanvasWrap")); } catch {}
  $("streamSelect").onchange = () => loadStream($("streamSelect").value);
  $("stepSlider").oninput = (e) => { state.stepIdx = parseInt(e.target.value, 10); renderSparkCards(); drawChannelOverlay(); drawScoreAndDecomp(); renderStatus(); };
  $("stepSlider").onchange = () => generateSpotReport(false);
  $("playBtn").onclick = async () => {
    state.playing = !state.playing; $("playBtn").textContent = state.playing ? "Pause" : "Play";
    if (state.playing) {
      state.playTimer = setInterval(() => {
        if (!state.active) return; state.stepIdx = (state.stepIdx + 2) % state.active.stream.length;
        renderSparkCards(); drawChannelOverlay(); drawScoreAndDecomp(); renderStatus();
      }, 180);
    } else { clearInterval(state.playTimer); await generateSpotReport(false); }
  };
  document.querySelectorAll(".simBtn").forEach((b) => { b.onclick = () => simulateRegime(b.dataset.reg); });
  $("genReportBtn").onclick = () => { $("tabTwin").click(); generateSpotReport(true); };
  $("copyReportBtn").onclick = async () => { if (!state.lastReport) await generateSpotReport(false); if (state.lastReport) { await navigator.clipboard.writeText(state.lastReport.report_markdown); $("copyReportBtn").textContent = "Copied!"; setTimeout(() => { $("copyReportBtn").textContent = "Copy .MD"; }, 1400); } };
  $("downloadReportBtn").onclick = () => {
    if (!state.active) return;
    const sid = encodeURIComponent(state.active.stream.stream_id);
    const a = document.createElement("a"); a.href = `/api/report/download?stream_id=${sid}&step=${state.stepIdx}`;
    a.download = `${state.active.stream.stream_id}_step${state.stepIdx}_twin_report.md`;
    document.body.appendChild(a); a.click(); setTimeout(() => a.remove(), 1000);
  };
  $("tabTwin").onclick = () => { $("tabTwin").classList.add("active"); $("tabBench").classList.remove("active"); $("viewTwin").classList.remove("hidden"); $("viewBench").classList.add("hidden"); };
  $("tabBench").onclick = () => { $("tabBench").classList.add("active"); $("tabTwin").classList.remove("active"); $("viewBench").classList.remove("hidden"); $("viewTwin").classList.add("hidden"); loadBenchmarks(); };

  const payload = await (await fetch("/api/streams")).json();
  state.streams = payload.streams || [];
  $("streamSelect").innerHTML = state.streams.map((s) => `<option value="${s.stream_id}">${s.stream_id} · ${s.regime}</option>`).join("");
  if (state.streams.length > 0) await loadStream(state.streams[0].stream_id);
}

init();
