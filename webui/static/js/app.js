const state = {
  sessions: [],
  currentSession: null,
  activeEngine: "sd_webui",
  engines: {},
  llm: {},
  selectedVersionId: null,
  compareMode: false,
  baseVersionId: null,
  referenceImageB64: null,
  activeRunId: null,
  eventSource: null,
  capsSignature: "",
  modelsSignature: "",
  preferredRefinerModel: "",
  selectedAdModels: new Set(["face_yolov8n.pt", "hand_yolov8n.pt"]),
  selectedLoras: {},
  prefsLoaded: false,
  streamingBubble: null,
  lastEscTime: 0,
  cmdTimer: null,
  cmdIdx: 0,
  lastVramFreeMb: 4138.39,
  runStartMs: 0,
  pendingClarify: null,
  lowPriority: false,
  statusRefreshing: false,
  openSessionSeq: 0,
  lastProgressPct: 0,
  lastStageLabel: "",
  activeMaxRounds: 1,
  hudOpen: true,
  scopeHistory: [],
  lastTelemetry: null,
  elapsedTimer: null,
  runClientStartMs: 0,
  lastItS: 0,
  lastEtaSec: 0,
};

const el = (id) => document.getElementById(id);

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await resp.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function setKaomoji(text) {
  el("kaomoji-status").textContent = text;
}

function updateResourceMeters(res) {
  if (!res) return;
  const ramTotal = res.ram_total_gb || 0;
  const ramAvail = res.ram_avail_gb || 0;
  const ramUsed = Math.max(0, ramTotal - ramAvail);
  const ramPct = res.ram_used_pct || 0;
  el("ram-bar").style.width = `${Math.min(100, ramPct)}%`;
  el("ram-text").textContent = `${ramUsed.toFixed(1)}/${ramTotal.toFixed(0)}G`;

  if (res.vram_total_mb) {
    const vPct = (res.vram_used_mb / res.vram_total_mb) * 100;
    state.lastVramFreeMb = Math.max(512, res.vram_total_mb - (res.vram_used_mb || 0));
    el("vram-bar").style.width = `${Math.min(100, vPct)}%`;
    el("vram-text").textContent = `${res.vram_used_mb}/${res.vram_total_mb}M`;

    state.scopeHistory.push({
      vramPct: Math.min(100, vPct),
      tempC: res.gpu_temp_c ?? 0,
      util: res.gpu_util_pct ?? 0,
    });
    if (state.scopeHistory.length > 60) state.scopeHistory.shift();
  } else {
    el("vram-bar").style.width = "0%";
    el("vram-text").textContent = "未偵測";
  }

  updateGpuHudCard(res);
  drawOscilloscope();
  renderHudLeds();
}

function fmtClockSec(secVal) {
  const s = Math.max(0, Math.floor(Number(secVal) || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

function updateGpuHudCard(res) {
  const utilEl = el("hud-gpu-util");
  const tempEl = el("hud-gpu-temp");
  const pwrEl = el("hud-gpu-power");
  const fanEl = el("hud-gpu-fan");
  const nameEl = el("hud-gpu-name");
  if (!utilEl) return;

  utilEl.textContent = res.gpu_util_pct != null ? `${res.gpu_util_pct}%` : "--%";
  if (res.gpu_temp_c != null) {
    tempEl.textContent = `🔥${res.gpu_temp_c}°C`;
    tempEl.classList.toggle("warn", res.gpu_temp_c >= 80);
  } else {
    tempEl.textContent = "🔥--°C";
    tempEl.classList.remove("warn");
  }
  if (res.gpu_power_w != null) {
    const lim = res.gpu_power_limit_w ? `/${Math.round(res.gpu_power_limit_w)}` : "";
    pwrEl.textContent = `⚡${Math.round(res.gpu_power_w)}${lim}W`;
  } else {
    pwrEl.textContent = "⚡--W";
  }
  fanEl.textContent = res.gpu_fan_pct != null ? `🌀${res.gpu_fan_pct}%` : "🌀--%";
  if (nameEl) {
    nameEl.textContent = res.gpu_name ? res.gpu_name.replace("NVIDIA GeForce ", "") : "等待 GPU 遙測…";
  }
}

function drawOscilloscope() {
  const canvas = el("hud-scope-canvas");
  if (!canvas || !state.hudOpen || document.hidden) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const isSumi = document.documentElement.getAttribute("data-theme") === "sumi";
  ctx.strokeStyle = isSumi ? "rgba(255,255,255,0.07)" : "rgba(0,0,0,0.06)";
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    ctx.beginPath();
    ctx.moveTo(0, h * frac);
    ctx.lineTo(w, h * frac);
    ctx.stroke();
  }

  const pts = state.scopeHistory;
  if (pts.length < 2) return;

  const plotLine = (getVal, color, fillColor = null) => {
    const step = w / 59;
    const offset = Math.max(0, 60 - pts.length);
    const coords = [];
    for (let i = 0; i < pts.length; i += 1) {
      const x = (offset + i) * step;
      const pct = Math.max(0, Math.min(100, Number(getVal(pts[i])) || 0));
      const y = h - 3 - (pct / 100) * (h - 6);
      coords.push({ x, y });
    }
    if (fillColor && coords.length >= 2) {
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, fillColor);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(coords[0].x, h);
      for (const c of coords) ctx.lineTo(c.x, c.y);
      ctx.lineTo(coords[coords.length - 1].x, h);
      ctx.closePath();
      ctx.fill();
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    coords.forEach((c, idx) => {
      if (idx === 0) ctx.moveTo(c.x, c.y);
      else ctx.lineTo(c.x, c.y);
    });
    ctx.stroke();
  };

  plotLine(
    (p) => p.vramPct,
    isSumi ? "#5ab08e" : "#2a6f55",
    isSumi ? "rgba(90,176,142,0.22)" : "rgba(42,111,85,0.18)",
  );
  plotLine((p) => p.tempC, isSumi ? "#e26d52" : "#c64b32");
}

function hasUnverifiedStructure(critique) {
  if (!critique || typeof critique !== "object") return false;
  if (critique.structure_unverified || String(critique.anatomy_status || "").toLowerCase() === "uncertain") {
    return true;
  }
  const reqs = Array.isArray(critique.required_results) ? critique.required_results : [];
  return reqs.some(
    (r) => r && r.id === "pose_structure" && String(r.status || "").toLowerCase() === "uncertain",
  );
}

function isReviewFailed(version) {
  if (!version || typeof version !== "object") return false;
  const c = version.critique;
  if (c && typeof c === "object") {
    if (c.passed === false) return true;
    if (String(c.anatomy_status || "").toLowerCase() === "mismatch") return true;
    if (hasUnverifiedStructure(c)) return true;
  }
  if (version.passed === false) return true;
  return false;
}

function isVersionBest(version) {
  return Boolean(version?.is_best) && !isReviewFailed(version);
}

function getReviewStatusLabel(version) {
  if (!version || !isReviewFailed(version)) return null;
  return hasUnverifiedStructure(version.critique) ? "待修 · 結構未核實" : "待修";
}

function renderScoreSparkline(versions) {
  const svg = el("hud-score-svg");
  const statEl = el("hud-session-stats");
  if (!svg || !statEl) return;

  const list = Array.isArray(versions) ? versions : [];
  const scored = list.filter((v) => typeof v.score === "number");
  const passedCount = scored.filter((v) => v.passed).length;
  const btCount = state.lastTelemetry?.backtracks ?? 0;
  statEl.textContent = `${list.length}版·過${passedCount}·退${btCount}`;

  svg.replaceChildren();
  const ns = "http://www.w3.org/2000/svg";
  const w = 180;
  const h = 38;

  // Target threshold dashed line (90/100)
  const targetRatio = (90 - 40) / 60;
  const targetY = h - 4 - targetRatio * (h - 8);
  const guide = document.createElementNS(ns, "line");
  guide.setAttribute("x1", "0");
  guide.setAttribute("x2", String(w));
  guide.setAttribute("y1", targetY.toFixed(1));
  guide.setAttribute("y2", targetY.toFixed(1));
  guide.setAttribute("stroke", "rgba(184, 64, 46, 0.35)");
  guide.setAttribute("stroke-dasharray", "3 3");
  guide.setAttribute("stroke-width", "1");
  svg.appendChild(guide);

  if (!scored.length) return;

  const pts = scored.slice(-24).map((v, idx, arr) => {
    const x = arr.length === 1 ? w * 0.5 : 6 + (idx / (arr.length - 1)) * (w - 12);
    const norm = Math.max(0, Math.min(1, (v.score - 40) / 60));
    const y = h - 4 - norm * (h - 8);
    return { x, y, v };
  });

  if (pts.length >= 2) {
    const poly = document.createElementNS(ns, "polyline");
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#2d6a4f");
    poly.setAttribute("stroke-width", "1.6");
    poly.setAttribute("points", pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "));
    svg.appendChild(poly);
  }

  for (const p of pts) {
    const dot = document.createElementNS(ns, "circle");
    dot.setAttribute("cx", p.x.toFixed(1));
    dot.setAttribute("cy", p.y.toFixed(1));
    dot.setAttribute("r", isVersionBest(p.v) ? "3.2" : "2.1");
    dot.setAttribute("fill", isVersionBest(p.v) ? "#d97706" : p.v.passed && !isReviewFailed(p.v) ? "#2d6a4f" : "#b8402e");
    svg.appendChild(dot);
  }
}

function renderHudTelemetry(tel) {
  if (tel) state.lastTelemetry = tel;
  const t = state.lastTelemetry;
  const elapsedSec = t?.elapsed_sec ?? (state.activeRunId && state.runClientStartMs ? (Date.now() - state.runClientStartMs) / 1000 : 0);
  const clk = fmtClockSec(elapsedSec);
  const topClk = el("marquee-elapsed");
  const hudTot = el("hud-total-time");
  if (topClk) topClk.textContent = `⏱ ${clk}`;
  if (hudTot) hudTot.textContent = clk;

  const dur = t?.stage_durations || {};
  const brkEl = el("hud-stage-breakdown");
  if (brkEl) {
    brkEl.textContent = `企${Math.round(dur.planning || 0)}s·畫${Math.round(dur.generating || 0)}s·驗${Math.round(dur.critiquing || 0)}s·精${Math.round(dur.refining || 0)}s`;
  }
  const spdEl = el("hud-speed-eta");
  if (spdEl) {
    const tokStr = t?.llm_tok_s ? `${t.llm_tok_s}t/s` : "--t/s";
    const itStr = state.lastItS > 0 ? `${state.lastItS.toFixed(1)}it/s` : "--it/s";
    const etaStr = state.activeRunId && state.lastEtaSec > 0 ? `${Math.round(state.lastEtaSec)}s` : "--s";
    spdEl.textContent = `${tokStr} · ${itStr} · ${etaStr}`;
  }
  renderScoreSparkline(state.currentSession?.versions || []);
  renderHudLeds();
}

function renderHudLeds() {
  const bar = el("hud-led-bar");
  if (!bar) return;
  const model = el("setting-model")?.value || "";
  const isXl = /xl|pony|illustrious|animagine|noobai|oneobsession|kuroneko|anima_pencil|\bwai\b/i.test(model);
  const archLabel = !model ? "MODEL:--" : isXl ? "SDXL" : "SD1.5";
  const vaeVal = el("setting-vae")?.value || "auto";
  const clipVal = el("setting-clip-skip")?.value || "0";
  const adOn = Boolean(el("setting-adetailer")?.checked);
  const coupleOn = Boolean(el("setting-ai-auto-tune")?.checked);
  const refVal = el("setting-refiner-model")?.value || "";
  const visOn = Boolean(state.llm?.vision_enabled);
  const swaps = state.lastTelemetry?.model_swaps ?? 0;

  const chips = [
    { text: archLabel, cls: model ? "on" : "off" },
    { text: `VAE:${vaeVal === "auto" ? "AUTO" : vaeVal === "none" ? "NONE" : "SET"}`, cls: vaeVal !== "none" ? "on" : "off" },
    { text: `CLIP:${clipVal === "0" ? "AUTO" : clipVal}`, cls: "on" },
    { text: `AD:${adOn ? "ON" : "OFF"}`, cls: adOn ? "on" : "off" },
    { text: `COUPLE:${coupleOn ? "ARMED" : "OFF"}`, cls: coupleOn ? "armed" : "off" },
    { text: `REF:${refVal ? "ARMED" : "OFF"}`, cls: refVal ? "armed" : "off" },
    { text: `VIS:${visOn ? "ON" : "OFF"}`, cls: visOn ? "on" : "off" },
    { text: `SWAPS:${swaps}`, cls: swaps > 0 ? "armed" : "off" },
    { text: state.lowPriority ? "CPU:ECO" : "CPU:MAX", cls: state.lowPriority ? "armed" : "on" },
  ];

  bar.replaceChildren();
  for (const c of chips) {
    const sp = document.createElement("span");
    sp.className = `hud-led ${c.cls}`;
    sp.textContent = c.text;
    bar.appendChild(sp);
  }
}

function toggleHudPanel(forceState = null) {
  const hud = el("cockpit-hud");
  const btn = el("btn-toggle-hud");
  if (!hud || !btn) return;
  const open = forceState !== null ? Boolean(forceState) : hud.classList.contains("hidden");
  state.hudOpen = open;
  hud.classList.toggle("hidden", !open);
  btn.setAttribute("aria-expanded", open ? "true" : "false");
  btn.textContent = open ? "🛰 駕駛艙 ▾" : "🛰 駕駛艙 ▸";
  try {
    localStorage.setItem("atelier_hud_open", open ? "1" : "0");
  } catch {
    // ignore storage quota errors
  }
  if (open) {
    drawOscilloscope();
    renderHudTelemetry();
  }
}

function updateLlmBanner(llm) {
  state.llm = llm || {};
  const dot = el("gemma-dot");
  const txt = el("gemma-state-text");
  const btn = el("btn-gemma-toggle");
  const visionTag = el("vision-tag");

  dot.classList.remove("online", "loading");
  visionTag.classList.remove("active");

  if (llm.online) {
    dot.classList.add("online");
    txt.textContent = `在線 (${(llm.device_mode || "cpu").toUpperCase()})`;
    btn.textContent = "停止";
    btn.classList.remove("primary");
    btn.classList.add("stop");
    if (llm.vision_enabled) {
      visionTag.classList.add("active");
      visionTag.textContent = "VISION ON";
    } else {
      visionTag.textContent = "TEXT ONLY";
    }
  } else if (llm.loading) {
    dot.classList.add("loading");
    txt.textContent = "模型載入中…";
    btn.textContent = "停止";
    btn.classList.remove("primary");
    btn.classList.add("stop");
    visionTag.textContent = "LOADING";
  } else {
    txt.textContent = llm.last_error ? "離線 / 錯誤" : "離線";
    btn.textContent = "啟動";
    btn.classList.add("primary");
    btn.classList.remove("stop");
    visionTag.textContent = llm.mmproj_available ? "VISION READY" : "NO MMPROJ";
  }
}

function updateEnginesUI(engines) {
  state.engines = engines || {};
  const sd = state.engines.sd_webui || {};
  const comfy = state.engines.comfyui || {};

  el("sd-dot").classList.toggle("online", Boolean(sd.online));
  el("comfy-dot").classList.toggle("online", Boolean(comfy.online));

  document.querySelectorAll(".engine-tab").forEach((tab) => {
    const active = tab.dataset.engine === state.activeEngine;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  });

  const cur = state.engines[state.activeEngine] || {};
  const launchBtn = el("btn-launch-engine");
  launchBtn.textContent = cur.online ? "已連線" : "啟動";
  launchBtn.disabled = Boolean(cur.online);

  populateModelsDropdown(cur.models || [], cur.active_model);
  populateCapabilitiesUI(cur.capabilities || {});
}

function populateModelsDropdown(models, activeModel) {
  const sig = JSON.stringify({ engine: state.activeEngine, models: models || [], active: activeModel || "" });
  if (sig === state.modelsSignature) return;
  state.modelsSignature = sig;

  const select = el("setting-model");
  const prev = select.value;
  select.replaceChildren();
  if (!models.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "（引擎未連線或尚無模型）";
    select.appendChild(opt);
  } else {
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      select.appendChild(opt);
    }
    if (prev && models.includes(prev)) {
      select.value = prev;
    } else if (activeModel && models.includes(activeModel)) {
      select.value = activeModel;
    }
  }

  const refSelect = el("setting-refiner-model");
  if (refSelect) {
    if (refSelect.value) state.preferredRefinerModel = refSelect.value;
    const prevRef = state.preferredRefinerModel || refSelect.value;
    refSelect.replaceChildren();
    const offOpt = document.createElement("option");
    offOpt.value = "";
    offOpt.textContent = "關閉（單模型直出）";
    refSelect.appendChild(offOpt);
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      refSelect.appendChild(opt);
    }
    if (prevRef && models.includes(prevRef)) {
      refSelect.value = prevRef;
    }
  }
}

function populateCapabilitiesUI(caps) {
  const sig = JSON.stringify({
    vaes: (caps.vaes || []).map((v) => v.name),
    schedulers: caps.schedulers || [],
    upscalers: caps.upscalers || [],
    loras: caps.loras || [],
    ad: caps.adetailer_models || [],
  });
  if (sig === state.capsSignature) return;
  state.capsSignature = sig;

  // VAE select
  const vaeSel = el("setting-vae");
  const prevVae = vaeSel.value || "auto";
  vaeSel.replaceChildren();
  [
    { value: "auto", label: "✨ 自動配對 VAE" },
    { value: "none", label: "跟隨內建 (None)" },
    ...(caps.vaes || []).map((v) => ({ value: v.name, label: v.name })),
  ].forEach((item) => {
    const opt = document.createElement("option");
    opt.value = item.value;
    opt.textContent = item.label;
    vaeSel.appendChild(opt);
  });
  vaeSel.value = [...vaeSel.options].some((o) => o.value === prevVae) ? prevVae : "auto";

  // Scheduler select
  if ((caps.schedulers || []).length) {
    const schSel = el("setting-scheduler");
    const prevSch = schSel.value || "Automatic";
    schSel.replaceChildren();
    for (const s of caps.schedulers) {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      schSel.appendChild(opt);
    }
    schSel.value = caps.schedulers.includes(prevSch) ? prevSch : caps.schedulers[0];
  }

  // Upscaler select
  if ((caps.upscalers || []).length) {
    const upSel = el("setting-hr-upscaler");
    const prevUp = upSel.value || "R-ESRGAN 4x+ Anime6B";
    upSel.replaceChildren();
    for (const u of caps.upscalers) {
      const opt = document.createElement("option");
      opt.value = u;
      opt.textContent = u;
      upSel.appendChild(opt);
    }
    upSel.value = caps.upscalers.includes(prevUp)
      ? prevUp
      : caps.upscalers.find((u) => u.toLowerCase().includes("anime")) || caps.upscalers[0];
  }

  // ADetailer models chips
  const adBox = el("ad-models-box");
  adBox.replaceChildren();
  const adChoices = (caps.adetailer_models || []).filter((m) =>
    ["face_yolov8n.pt", "face_yolov8s.pt", "hand_yolov8n.pt", "person_yolov8n-seg.pt"].includes(m)
  );
  const effectiveAd = adChoices.length ? adChoices : ["face_yolov8n.pt", "hand_yolov8n.pt", "person_yolov8n-seg.pt"];
  for (const m of effectiveAd) {
    const label = document.createElement("label");
    label.className = "ad-chip";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.selectedAdModels.has(m);
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedAdModels.add(m);
      else state.selectedAdModels.delete(m);
    });
    const sp = document.createElement("span");
    sp.textContent = m.replace(".pt", "");
    label.appendChild(cb);
    label.appendChild(sp);
    adBox.appendChild(label);
  }

  // Local LoRA list
  const loraBox = el("lora-list-box");
  loraBox.replaceChildren();
  const loras = caps.loras || [];
  if (!loras.length) {
    const empty = document.createElement("span");
    empty.className = "insp-empty";
    empty.textContent = "目前未偵測到本機 LoRA（或請切換至 SD WebUI）。";
    loraBox.appendChild(empty);
  } else {
    for (const name of loras) {
      const row = document.createElement("div");
      row.className = "lora-row";

      const label = document.createElement("label");
      label.className = "lora-label";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = Object.prototype.hasOwnProperty.call(state.selectedLoras, name);
      const sp = document.createElement("span");
      sp.textContent = name;
      sp.title = name;
      label.appendChild(cb);
      label.appendChild(sp);

      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = "0.1";
      slider.max = "1.2";
      slider.step = "0.05";
      slider.value = String(state.selectedLoras[name] ?? 0.7);

      const valSpan = document.createElement("span");
      valSpan.className = "lora-weight-num";
      valSpan.textContent = Number(slider.value).toFixed(2);

      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedLoras[name] = Number(slider.value);
        else delete state.selectedLoras[name];
      });
      slider.addEventListener("input", () => {
        valSpan.textContent = Number(slider.value).toFixed(2);
        if (cb.checked) state.selectedLoras[name] = Number(slider.value);
      });

      row.appendChild(label);
      row.appendChild(slider);
      row.appendChild(valSpan);
      loraBox.appendChild(row);
    }
  }
}

function applyPreferencesToUI(prefs) {
  el("pref-global-neg").value = prefs.global_negative || "";
  el("pref-global-pos").value = prefs.global_positive_prefix || "";
  el("pref-web-tags").checked = prefs.enable_web_tag_lookup !== false;
  syncTagChipGroup(".avoid-chip", "pref-global-neg");
  syncTagChipGroup(".style-chip", "pref-global-pos");
}

function syncTagChipGroup(chipSelector, inputId) {
  const inputEl = el(inputId);
  if (!inputEl) return;
  const tokens = new Set(
    inputEl.value
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean)
  );
  document.querySelectorAll(chipSelector).forEach((chip) => {
    const chipTags = (chip.dataset.tags || "")
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
    const active = chipTags.length > 0 && chipTags.every((t) => tokens.has(t));
    chip.classList.toggle("active", active);
  });
}

function bindTagChipGroup(chipSelector, inputId) {
  const inputEl = el(inputId);
  if (!inputEl) return;
  document.querySelectorAll(chipSelector).forEach((chip) => {
    chip.addEventListener("click", () => {
      const chipTags = (chip.dataset.tags || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const current = inputEl.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const curLower = new Set(current.map((s) => s.toLowerCase()));
      const allPresent = chipTags.every((t) => curLower.has(t.toLowerCase()));
      let next;
      if (allPresent) {
        const removeSet = new Set(chipTags.map((t) => t.toLowerCase()));
        next = current.filter((t) => !removeSet.has(t.toLowerCase()));
      } else {
        next = [...current];
        chipTags.forEach((t) => {
          if (!curLower.has(t.toLowerCase())) next.push(t);
        });
      }
      inputEl.value = next.join(", ");
      syncTagChipGroup(chipSelector, inputId);
    });
  });
  inputEl.addEventListener("input", () => syncTagChipGroup(chipSelector, inputId));
}

function loadReferenceFile(file) {
  if (!file || !String(file.type || "").startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = () => {
    state.referenceImageB64 = String(reader.result);
    el("ref-preview-img").src = state.referenceImageB64;
    el("ref-preview-bar").classList.remove("hidden");
    setKaomoji("📎 已載入參考圖！送出指令時會一起送給導演與引擎參考～");
  };
  reader.readAsDataURL(file);
}

function wireDropUpload(targetEl) {
  if (!targetEl) return;
  targetEl.addEventListener("dragover", (e) => {
    if (e.dataTransfer?.types?.includes("Files")) {
      e.preventDefault();
      targetEl.classList.add("drop-active");
    }
  });
  targetEl.addEventListener("dragleave", () => targetEl.classList.remove("drop-active"));
  targetEl.addEventListener("drop", (e) => {
    targetEl.classList.remove("drop-active");
    const file = e.dataTransfer?.files?.[0];
    if (file && String(file.type || "").startsWith("image/")) {
      e.preventDefault();
      loadReferenceFile(file);
    }
  });
}

async function runTagSearch() {
  const q = el("tag-search-input").value.trim();
  if (!q) return;
  const box = el("tag-search-results");
  box.replaceChildren();
  const loading = document.createElement("span");
  loading.className = "insp-empty";
  loading.textContent = "查詢 Danbooru 熱門標籤中…";
  box.appendChild(loading);
  try {
    const data = await apiJson(`/api/tags/search?q=${encodeURIComponent(q)}&limit=12`);
    box.replaceChildren();
    const tags = data.tags || [];
    if (!tags.length) {
      const none = document.createElement("span");
      none.className = "insp-empty";
      none.textContent = "沒有找到符合的標籤（或目前離線）。";
      box.appendChild(none);
      return;
    }
    for (const item of tags) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tag-chip";
      btn.title = "點擊加入本畫室角色鎖";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = item.name;
      const cnt = document.createElement("small");
      cnt.textContent = item.post_count >= 1000 ? `${Math.round(item.post_count / 1000)}k` : String(item.post_count);
      btn.appendChild(nameSpan);
      btn.appendChild(cnt);
      btn.addEventListener("click", () => {
        const cur = el("bible-tags").value.trim();
        el("bible-tags").value = cur ? `${cur}, ${item.name}` : item.name;
        el("bible-saved-note").textContent = `已加入「${item.name}」，別忘了按下方儲存角色鎖喔～`;
      });
      box.appendChild(btn);
    }
  } catch {
    box.replaceChildren();
    const err = document.createElement("span");
    err.className = "insp-empty";
    err.textContent = "查詢失敗，已自動切換純離線。";
    box.appendChild(err);
  }
}

function updatePriorityBtn(isLow) {
  state.lowPriority = Boolean(isLow);
  const btn = el("btn-low-priority");
  if (!btn) return;
  btn.textContent = state.lowPriority ? "🍃 省電" : "🚀 全速";
  btn.classList.toggle("pine-active", state.lowPriority);
}

async function refreshStatus() {
  if (state.statusRefreshing) return;
  state.statusRefreshing = true;
  try {
    const data = await apiJson("/api/status");
    updateResourceMeters(data.resources);
    updateLlmBanner(data.llm);
    updateEnginesUI(data.engines);
    updatePriorityBtn(data.low_priority);
    if (data.preferences && !state.prefsLoaded) {
      applyPreferencesToUI(data.preferences);
      state.prefsLoaded = true;
    }
    if (data.active_run) {
      state.activeRunId = data.active_run.run_id;
      if (data.active_run.telemetry) {
        renderHudTelemetry(data.active_run.telemetry);
      }
      setRunningState(
        true,
        data.active_run.stage,
        data.active_run.current_round,
        data.active_run.max_rounds,
        state.lastProgressPct,
        state.lastStageLabel,
      );
    } else if (state.activeRunId) {
      state.activeRunId = null;
      setRunningState(false);
    }
  } catch (err) {
    console.warn("status refresh failed:", err);
  } finally {
    state.statusRefreshing = false;
  }
}

function setRunningState(running, stage = "idle", round = 0, maxRounds = 0, pct = 0, label = "") {
  const deck = el("marquee-deck");
  deck.dataset.active = running ? "true" : "false";
  el("btn-send").disabled = running;
  el("btn-cancel-run").classList.toggle("hidden", !running);

  if (running) {
    state.activeMaxRounds = maxRounds || state.activeMaxRounds || 1;
    state.lastProgressPct = Math.max(0, Math.min(100, Number(pct) || state.lastProgressPct || 0));
    if (label) state.lastStageLabel = label;
    if (!state.runClientStartMs) {
      state.runClientStartMs = Date.now();
    }
    if (!state.elapsedTimer) {
      state.elapsedTimer = setInterval(() => {
        if (!document.hidden && state.activeRunId) {
          if (state.lastTelemetry) {
            state.lastTelemetry.elapsed_sec = Math.max(
              state.lastTelemetry.elapsed_sec || 0,
              (Date.now() - state.runClientStartMs) / 1000,
            );
          }
          renderHudTelemetry();
        }
      }, 1000);
    }
  } else {
    state.lastProgressPct = 0;
    state.lastStageLabel = "";
    state.activeMaxRounds = 1;
    state.runClientStartMs = 0;
    state.lastEtaSec = 0;
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  if (label) {
    el("marquee-text").textContent = label;
  } else if (!running) {
    el("marquee-text").textContent = "等待導演開鏡 · 支援多輪視覺驗收與最佳版本回溯";
  }

  el("marquee-round").textContent = running && round ? `ROUND ${round}/${maxRounds}` : running ? "WORKING" : "IDLE";
  const clamped = running ? Math.max(0, Math.min(100, Number(pct) || state.lastProgressPct || 0)) : 0;
  el("marquee-pct").textContent = `${Math.round(clamped)}%`;
  el("marquee-fill").style.width = `${running ? Math.max(8, clamped) : 0}%`;

  const order = ["planning", "generating", "critiquing", "deciding"];
  const mappedStage = stage === "refining" ? "deciding" : stage;
  const activeIdx = order.indexOf(mappedStage);
  document.querySelectorAll(".step-node").forEach((node) => {
    const idx = order.indexOf(node.dataset.step);
    node.classList.toggle("active", running && idx === activeIdx);
    node.classList.toggle("done", running && activeIdx > -1 && idx < activeIdx);
  });
}

async function loadSessions(selectId = null) {
  const data = await apiJson("/api/sessions");
  state.sessions = data.sessions || [];
  const select = el("session-select");
  select.replaceChildren();
  for (const s of state.sessions) {
    const opt = document.createElement("option");
    opt.value = s.session_id;
    opt.textContent = `${s.title} (${s.version_count}版)`;
    select.appendChild(opt);
  }
  const targetId = selectId || (state.currentSession && state.currentSession.session_id) || (state.sessions[0] && state.sessions[0].session_id);
  if (targetId) {
    select.value = targetId;
    await openSession(targetId);
  }
}

async function openSession(sessionId) {
  const seq = ++state.openSessionSeq;
  const session = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (seq !== state.openSessionSeq) return;
  state.currentSession = session;
  state.baseVersionId = null;
  state.streamingBubble = null;
  el("base-version-banner").classList.add("hidden");
  el("bible-title").value = session.title || "";
  el("bible-tags").value = session.character_bible || "";

  renderChatMessages(session.messages || []);
  const versions = session.versions || [];
  const defaultVerId = session.best_version_id || (versions.length ? versions[versions.length - 1].version_id : null);
  state.selectedVersionId = defaultVerId;
  renderFilmstrip(versions, defaultVerId);
  renderStage(defaultVerId);
  renderHudTelemetry();
  connectEvents(sessionId);
}

function connectEvents(sessionId) {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  const es = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
  state.eventSource = es;

  es.addEventListener("run_started", (e) => {
    const d = JSON.parse(e.data);
    state.activeRunId = d.run_id;
    state.runStartMs = Date.now();
    state.runClientStartMs = Date.now();
    state.lastItS = 0;
    state.lastEtaSec = 0;
    state.lastTelemetry = null;
    const freeMb = state.lastVramFreeMb;
    pushBossLog(`[Unload] Trying to free 1024.00 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${freeMb.toFixed(2)} MB ... Done.`);
    pushBossLog(`[Unload] Trying to free 1264.64 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${Math.max(256, freeMb - 0.85).toFixed(2)} MB ... Done.`);
    setBossLiveBar(formatTqdmBar(0, 0, 8, 0, 0));
    setRunningState(true, "planning", 0, d.max_rounds || 1, 8, "(｀・ω・´)ゞ 導演開始分析需求…");
    setKaomoji("(｀・ω・´)φ 正在拆解指令與規劃構圖…");
    renderHudTelemetry();
  });

  es.addEventListener("stage_changed", (e) => {
    const d = JSON.parse(e.data);
    const pctMap = { chatting: 45, planning: 15, generating: 35, critiquing: 80, refining: 90, deciding: 92 };
    if (d.telemetry) {
      renderHudTelemetry(d.telemetry);
    }
    const freeMb = state.lastVramFreeMb;
    const elapsed = state.runStartMs ? (Date.now() - state.runStartMs) / 1000 : 1.0;
    if (d.stage === "planning") {
      pushBossLog(`[Pipeline] Stage=tokenize_graph round=${d.round || 0}/${d.max_rounds || 1} | loading JointTextEncoder...`, "info");
    } else if (d.stage === "generating") {
      pushBossLog(
        `[Unload] Trying to free 4202.86 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${freeMb.toFixed(2)} MB ... Unload model JointTextEncoder Current free memory is ${(freeMb + 1768.06).toFixed(2)} MB ... Done.`,
      );
      setBossLiveBar(formatTqdmBar(5, 1, 20, elapsed, 18.0));
    } else if (d.stage === "critiquing") {
      pushBossLog("[Eval] Offloading UNet -> running VisionEncoder (mmproj) forward pass...", "info");
      setBossLiveBar(formatTqdmBar(100, 1, 1, elapsed, 0));
    } else if (d.stage === "deciding") {
      pushBossLog("[Eval] Computing artifact delta & stopping criterion...", "info");
    } else if (d.stage === "chatting") {
      pushBossLog("[TextGen] Streaming assistant sequence via 127.0.0.1:11436...", "info");
    }
    setRunningState(true, d.stage, d.round || 0, d.max_rounds || 1, pctMap[d.stage] || 20, d.label || "");
  });

  es.addEventListener("engine_progress", (e) => {
    const d = JSON.parse(e.data);
    const pct = d.progress || 30;
    const total = d.total_steps || 20;
    const cur = d.step || Math.max(0, Math.round((pct / 100) * total));
    const elapsed = state.runStartMs ? (Date.now() - state.runStartMs) / 1000 : 1.0;
    if (d.eta_relative > 0 && total > cur) {
      state.lastEtaSec = Number(d.eta_relative);
      state.lastItS = (total - cur) / state.lastEtaSec;
    } else if (d.eta_relative >= 0) {
      state.lastEtaSec = Number(d.eta_relative) || 0;
    }
    setBossLiveBar(formatTqdmBar(pct, cur, total, elapsed, d.eta_relative || 0));
    const jobStr = d.job_count > 1 ? ` · 任務 ${Math.min(d.job_no + 1, d.job_count)}/${d.job_count}` : "";
    const stepStr = d.total_steps ? ` · Step ${d.step}/${d.total_steps}` : "";
    setRunningState(
      true,
      "generating",
      d.round || 1,
      state.activeMaxRounds || Number(el("setting-max-iter").value) || 1,
      pct,
      `② 繪圖引擎運算中${jobStr}${stepStr}`
    );
    renderHudTelemetry();
  });

  es.addEventListener("plan_ready", (e) => {
    const d = JSON.parse(e.data);
    state.pendingClarify = null;
    if (d.message) appendMessageToDom(d.message);
  });

  es.addEventListener("chat_delta", (e) => {
    const d = JSON.parse(e.data);
    if (!d.delta) return;
    if (!state.streamingBubble) {
      const container = el("chat-messages");
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble assistant chat";
      const body = document.createElement("div");
      body.textContent = "";
      bubble.appendChild(body);
      container.appendChild(bubble);
      state.streamingBubble = { bubble, body };
    }
    state.streamingBubble.body.textContent += d.delta;
    const container = el("chat-messages");
    container.scrollTop = container.scrollHeight;
  });

  es.addEventListener("chat_reply", (e) => {
    const d = JSON.parse(e.data);
    if (state.streamingBubble) {
      state.streamingBubble.bubble.remove();
      state.streamingBubble = null;
    }
    if (d.message) appendMessageToDom(d.message);
  });

  es.addEventListener("version_created", (e) => {
    const d = JSON.parse(e.data);
    if (d.version && state.currentSession) {
      const elapsed = state.runStartMs ? (Date.now() - state.runStartMs) / 1000 : 14.6;
      pushBossLog(formatTqdmBar(100, 8, 8, elapsed, 0), "ok");
      pushBossLog(
        `[VAE] Decoded tensor (${d.version.width || 832}x${d.version.height || 1216}) seed=${d.version.seed ?? -1} round=${d.version.round_index ?? 0} -> saved.`,
      );
      setBossLiveBar("");
      state.currentSession.versions.push(d.version);
      if (d.version.is_best || !state.currentSession.best_version_id) {
        state.currentSession.best_version_id = d.version.version_id;
      }
      state.selectedVersionId = d.version.version_id;
      renderFilmstrip(state.currentSession.versions, state.selectedVersionId);
      renderStage(state.selectedVersionId);
    }
  });

  es.addEventListener("critique_ready", (e) => {
    const d = JSON.parse(e.data);
    if (!state.currentSession) return;
    pushBossLog(
      `[Eval] score=${d.critique?.overall_score ?? 0}/100 passed=${Boolean(d.critique?.passed)} best=${d.best_score ?? d.critique?.overall_score ?? 0}/100`,
      d.critique?.passed ? "ok" : "warn",
    );
    const target = state.currentSession.versions.find((v) => v.version_id === d.version_id);
    if (target) {
      target.critique = d.critique;
      target.score = d.critique.overall_score;
      target.passed = Boolean(d.critique.passed);
    }
    if (d.best_version_id) {
      state.currentSession.best_version_id = d.best_version_id;
      state.currentSession.versions.forEach((v) => {
        v.is_best = v.version_id === d.best_version_id;
      });
    }
    renderFilmstrip(state.currentSession.versions, state.selectedVersionId);
    renderStage(state.selectedVersionId);
    renderHudTelemetry(d.telemetry);
  });

  es.addEventListener("best_changed", (e) => {
    const d = JSON.parse(e.data);
    if (!state.currentSession) return;
    state.currentSession.best_version_id = d.version_id;
    state.currentSession.versions.forEach((v) => {
      v.is_best = v.version_id === d.version_id;
    });
    renderFilmstrip(state.currentSession.versions, state.selectedVersionId);
    renderStage(state.selectedVersionId);
    renderHudTelemetry(d.telemetry);
  });

  es.addEventListener("character_updated", (e) => {
    const d = JSON.parse(e.data);
    if (!state.currentSession || !d.character_bible) return;
    state.currentSession.character_bible = d.character_bible;
    el("bible-tags").value = d.character_bible;
    el("bible-saved-note").textContent = "🔒 已自動為本次連環故事鎖定主角外觀，避免跨幕變臉。";
  });

  es.addEventListener("loop_finished", (e) => {
    const d = JSON.parse(e.data);
    state.activeRunId = null;
    if (d.telemetry) {
      renderHudTelemetry(d.telemetry);
    }
    pushBossLog(
      `[Unload] Pipeline idle on cuda:0 | status=${d.status || "done"} best_score=${d.best_score ?? "-"} | Done.`,
      "info",
    );
    setBossLiveBar("");
    if (d.status === "awaiting_clarify") {
      setRunningState(false, "idle", 0, 0, 0, "等待主人點選畫前選擇題（或按「直接開畫」立即開始）");
      setKaomoji("❓ 導演整理了幾題選擇題，點一點回答我就能立刻開畫囉～");
      loadSessionsHeaderOnly();
      return;
    }
    state.pendingClarify = null;
    const targetVerId = d.best_version_id || state.selectedVersionId;
    const versions = state.currentSession?.versions || [];
    const targetVer = versions.find((v) => v.version_id === targetVerId) || versions[versions.length - 1] || null;
    const reviewStatus = getReviewStatusLabel(targetVer);
    const doneLabel = reviewStatus
      ? `出圖已停止 · ${reviewStatus}`
      : "完成！可點擊下方底片切換版本或繼續下達微調指令";
    setRunningState(false, "idle", 0, 0, 0, doneLabel);
    if (d.best_version_id) {
      state.selectedVersionId = d.best_version_id;
      renderFilmstrip(versions, d.best_version_id);
      renderStage(d.best_version_id);
    }
    setKaomoji(
      d.status === "error"
        ? "(＝_＝;) 剛剛好像出了點狀況，檢查一下訊息吧"
        : reviewStatus
          ? `(´・ω・\`)a ${doneLabel}，可切換底片檢查或針對缺陷精修～`
          : "ヾ(•ω•`)o 收工！主人看看這張合不合意～",
    );
    loadSessionsHeaderOnly();
  });
}

async function loadSessionsHeaderOnly() {
  try {
    const data = await apiJson("/api/sessions");
    state.sessions = data.sessions || [];
    const select = el("session-select");
    const curId = state.currentSession?.session_id;
    select.replaceChildren();
    for (const s of state.sessions) {
      const opt = document.createElement("option");
      opt.value = s.session_id;
      opt.textContent = `${s.title} (${s.version_count}版)`;
      select.appendChild(opt);
    }
    if (curId) select.value = curId;
  } catch {
    // ignore
  }
}

function renderChatMessages(messages) {
  state.pendingClarify = null;
  const container = el("chat-messages");
  container.replaceChildren();
  if (!messages.length) {
    const welcome = document.createElement("div");
    welcome.className = "msg-bubble assistant";
    welcome.textContent = "(｀・ω・´)ゞ 嗨主人！這裡是直連隔壁無審核 Gemma 4 的繪圖導演台。直接用中文跟我說想畫什麼，我會幫你補齊構圖、指揮生圖、看圖驗收，越修越歪時還會自動救回最佳版本喔！";
    container.appendChild(welcome);
    return;
  }
  const lastIdx = messages.length - 1;
  for (let i = 0; i < messages.length; i += 1) {
    const m = messages[i];
    appendMessageToDom(m, { isLatestClarify: i === lastIdx && m.kind === "clarify_questions" });
  }
}

function buildMessagePayload(message, overrides = {}) {
  const mode = overrides.mode || document.querySelector('input[name="run-mode"]:checked')?.value || "auto_loop";
  const [width, height] = el("setting-aspect").value.split("x").map(Number);
  const rawScenes = Number(el("setting-scene-count").value) || 4;
  const clampedScenes = Math.max(2, Math.min(24, Math.round(rawScenes)));
  const lorasPayload = Object.entries(state.selectedLoras).map(([name, weight]) => ({ name, weight }));

  const rawSeed = el("setting-seed").value.trim();
  const parsedSeed = rawSeed === "" ? -1 : Number(rawSeed);
  return {
    message,
    mode,
    engine_id: state.activeEngine,
    model: el("setting-model").value || "",
    width: width || 832,
    height: height || 1216,
    steps: Number(el("setting-steps").value) || 22,
    cfg_scale: Number(el("setting-cfg").value) || 5.5,
    sampler: el("setting-sampler").value || "Euler a",
    scheduler: el("setting-scheduler").value || "Automatic",
    vae: el("setting-vae").value || "auto",
    clip_skip: Number(el("setting-clip-skip").value) || 0,
    seed: Number.isFinite(parsedSeed) ? parsedSeed : -1,
    max_iterations: Number(el("setting-max-iter").value) || 4,
    target_score: Number(el("setting-target-score").value) || 90,
    scene_count: overrides.scene_count || clampedScenes,
    use_adetailer: el("setting-adetailer").checked,
    adetailer_models: [...state.selectedAdModels],
    hires_mode: el("setting-hires-mode").value || "final_only",
    hr_scale: Number(el("setting-hr-scale").value) || 1.5,
    hr_upscaler: el("setting-hr-upscaler").value || "R-ESRGAN 4x+ Anime6B",
    use_cfg_fix: el("setting-cfg-fix").checked,
    use_expert_council: Boolean(el("chk-expert-council")?.checked),
    ai_auto_tune: Boolean(el("setting-ai-auto-tune")?.checked),
    clarify_before_draw: Boolean(el("chk-clarify-before-draw")?.checked),
    skip_clarify: Boolean(overrides.skip_clarify),
    clarify_round: overrides.clarify_round ?? 0,
    original_request: overrides.original_request ?? null,
    clarify_answers: overrides.clarify_answers ?? [],
    loras: lorasPayload,
    base_version_id: overrides.base_version_id !== undefined ? overrides.base_version_id : state.baseVersionId,
    reference_image_b64: overrides.reference_image_b64 !== undefined ? overrides.reference_image_b64 : state.referenceImageB64,
    denoise: Number(el("setting-denoise").value) || 0.55,
    refiner_model: el("setting-refiner-model")?.value || "",
    refiner_denoise: Number(el("setting-refiner-denoise")?.value) || 0.40,
  };
}

function lockActiveClarifyCards() {
  document.querySelectorAll(".clarify-card:not(.submitted)").forEach((card) => {
    card.classList.add("submitted");
    card.querySelectorAll("button, input").forEach((node) => {
      node.disabled = true;
    });
  });
}

function renderClarifyCard(msg, opts = {}) {
  const meta = msg.meta || {};
  const questions = Array.isArray(meta.questions) ? meta.questions : [];
  if (!questions.length) return null;

  const isActive = opts.isLatestClarify !== false;
  if (isActive) {
    state.pendingClarify = {
      original_request: meta.original_request || "",
      clarify_answers: Array.isArray(meta.clarify_answers) ? [...meta.clarify_answers] : [],
      clarify_round: meta.clarify_round || 1,
      mode: meta.mode || "auto_loop",
      scene_count: meta.scene_count || 4,
    };
  }

  const card = document.createElement("div");
  card.className = isActive ? "clarify-card" : "clarify-card submitted";

  const selections = new Map();
  const customInputs = new Map();

  questions.forEach((q, qIdx) => {
    const qWrap = document.createElement("div");
    qWrap.className = "clarify-q";

    const title = document.createElement("div");
    title.className = "clarify-q-title";
    title.textContent = `${qIdx + 1}. ${q.question || "請選擇"}`;
    qWrap.appendChild(title);

    const optRow = document.createElement("div");
    optRow.className = "clarify-opts";
    const chosen = new Set();
    selections.set(q, chosen);

    (q.options || []).forEach((optText) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clarify-opt";
      btn.textContent = optText;
      btn.disabled = !isActive;
      btn.addEventListener("click", () => {
        if (card.classList.contains("submitted")) return;
        if (q.multi_select) {
          if (chosen.has(optText)) {
            chosen.delete(optText);
            btn.classList.remove("selected");
          } else {
            chosen.add(optText);
            btn.classList.add("selected");
          }
        } else {
          chosen.clear();
          optRow.querySelectorAll(".clarify-opt").forEach((b) => b.classList.remove("selected"));
          chosen.add(optText);
          btn.classList.add("selected");
        }
      });
      optRow.appendChild(btn);
    });
    qWrap.appendChild(optRow);

    const customInput = document.createElement("input");
    customInput.type = "text";
    customInput.className = "clarify-custom-input";
    customInput.placeholder = "或自己補充想法…";
    customInput.disabled = !isActive;
    customInputs.set(q, customInput);
    qWrap.appendChild(customInput);

    card.appendChild(qWrap);
  });

  const actionRow = document.createElement("div");
  actionRow.className = "clarify-actions";

  const btnSubmit = document.createElement("button");
  btnSubmit.type = "button";
  btnSubmit.className = "clarify-btn-submit";
  btnSubmit.textContent = "✓ 送出選擇";
  btnSubmit.disabled = !isActive;

  const btnSkip = document.createElement("button");
  btnSkip.type = "button";
  btnSkip.className = "clarify-btn-skip";
  btnSkip.textContent = "🚀 沒問題了，直接開畫！";
  btnSkip.disabled = !isActive;

  async function submitClarify(skipFlag) {
    if (!state.currentSession || card.classList.contains("submitted")) return;
    const newAnswers = [];
    const summaryParts = [];
    questions.forEach((q) => {
      const picked = [...(selections.get(q) || [])];
      const extra = (customInputs.get(q)?.value || "").trim();
      const combined = [...picked, ...(extra ? [extra] : [])].join(" / ");
      if (combined) {
        newAnswers.push({ question: q.question || "", answer: combined });
        summaryParts.push(`${q.question}：${combined}`);
      }
    });

    if (!skipFlag && !newAnswers.length) {
      setKaomoji("(´・ω・`)a 先點一個選項或填一點補充，或按「直接開畫」也可以喔～");
      return;
    }

    lockActiveClarifyCards();
    const prevAnswers = Array.isArray(meta.clarify_answers) ? meta.clarify_answers : [];
    const allAnswers = [...prevAnswers, ...newAnswers];
    const userDisplay = skipFlag
      ? (summaryParts.length ? `${summaryParts.join("；")}（直接開畫）` : "🚀 細節沒問題了，直接開畫！")
      : summaryParts.join("；");

    const payload = buildMessagePayload(userDisplay, {
      mode: meta.mode,
      scene_count: meta.scene_count,
      skip_clarify: skipFlag,
      clarify_round: meta.clarify_round || 1,
      original_request: meta.original_request || "",
      clarify_answers: allAnswers,
      base_version_id: null,
    });

    try {
      el("btn-send").disabled = true;
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/message`,
        { method: "POST", body: JSON.stringify(payload) }
      );
      state.activeRunId = res.run_id;
      appendMessageToDom({ role: "user", kind: meta.mode || "auto_loop", content: userDisplay });
    } catch (err) {
      el("btn-send").disabled = false;
      card.classList.remove("submitted");
      card.querySelectorAll("button, input").forEach((node) => {
        node.disabled = false;
      });
      alert(`無法送出確認回覆：${err.message}`);
    }
  }

  btnSubmit.addEventListener("click", () => submitClarify(false));
  btnSkip.addEventListener("click", () => submitClarify(true));

  actionRow.appendChild(btnSubmit);
  actionRow.appendChild(btnSkip);
  card.appendChild(actionRow);
  return card;
}

function appendCouncilRows(container, councilItems) {
  for (const item of councilItems) {
    const row = document.createElement("div");
    row.className = "council-row";
    const rSpan = document.createElement("span");
    rSpan.className = "council-role";
    rSpan.textContent = item.role || "專家";
    const cSpan = document.createElement("span");
    cSpan.textContent = item.comment || "";
    row.appendChild(rSpan);
    row.appendChild(cSpan);
    container.appendChild(row);
  }
}

function appendMessageToDom(msg, opts = {}) {
  const container = el("chat-messages");
  const bubble = document.createElement("div");
  bubble.className = `msg-bubble ${msg.role === "user" ? "user" : "assistant"} ${msg.kind || ""}`;

  const meta = msg.meta || {};
  const linkedVer = meta.version_id
    ? (state.currentSession?.versions || []).find((v) => v.version_id === meta.version_id)
    : null;
  const linkedStatus = getReviewStatusLabel(linkedVer);
  let content = msg.content || "";
  if (linkedStatus) {
    content = content.replace(/刷新最佳版本/g, linkedStatus);
  }

  const body = document.createElement("div");
  body.textContent = content;
  bubble.appendChild(body);
  if (Array.isArray(meta.council) && meta.council.length) {
    const councilBox = document.createElement("div");
    councilBox.className = "council-card";
    const cTitle = document.createElement("div");
    cTitle.className = "council-title";
    cTitle.textContent = msg.kind === "critique" ? "🏛 動態驗收專家團講評" : "🏛 動態創作專家會議紀錄";
    councilBox.appendChild(cTitle);
    appendCouncilRows(councilBox, meta.council);
    bubble.appendChild(councilBox);
  }

  if (msg.kind === "clarify_questions" && Array.isArray(meta.questions) && meta.questions.length) {
    const clarifyEl = renderClarifyCard(msg, opts);
    if (clarifyEl) bubble.appendChild(clarifyEl);
  }

  if (msg.kind === "director_plan" && meta.positive_prompt) {
    const details = document.createElement("details");
    details.className = "plan-details";
    const summary = document.createElement("summary");
    summary.textContent = `查看導演企劃與 Prompt（${(meta.checklist || []).length} 項驗收條件）`;
    const pre = document.createElement("pre");
    pre.className = "plan-prompt";
    const trendLine = (meta.trending_tags && meta.trending_tags.length)
      ? `\n\nTrending Refs:\n${meta.trending_tags.join(", ")}`
      : "";
    pre.textContent = `Positive:\n${meta.positive_prompt}\n\nChecklist:\n- ${(meta.checklist || []).join("\n- ")}${trendLine}`;
    details.appendChild(summary);
    details.appendChild(pre);
    bubble.appendChild(details);
  }

  if (meta.version_id) {
    const row = document.createElement("div");
    row.className = "msg-meta-row";
    const span = document.createElement("span");
    span.textContent = linkedStatus
      ? `⚠ ${linkedStatus}`
      : meta.promoted && (!linkedVer || isVersionBest(linkedVer))
        ? "★ 刷新最佳版本"
        : "已保留歷史比較";
    const jump = document.createElement("button");
    jump.type = "button";
    jump.className = "msg-jump-btn";
    jump.textContent = "檢視此圖";
    jump.addEventListener("click", () => {
      state.selectedVersionId = meta.version_id;
      renderFilmstrip(state.currentSession?.versions || [], meta.version_id);
      renderStage(meta.version_id);
    });
    row.appendChild(span);
    row.appendChild(jump);
    bubble.appendChild(row);
  }

  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
}

function renderFilmstrip(versions, activeId) {
  const strip = el("filmstrip");
  const list = Array.isArray(versions) ? versions : [];
  el("filmstrip-count").textContent = `${list.length} 個版本`;

  const existingById = new Map();
  strip.querySelectorAll(".thumb-card[data-version-id]").forEach((node) => {
    existingById.set(node.dataset.versionId, node);
  });

  if (!list.length) {
    strip.replaceChildren();
    return;
  }

  const orderedNodes = [];
  for (const v of list) {
    let btn = existingById.get(v.version_id);
    if (!btn) {
      btn = document.createElement("button");
      btn.type = "button";
      btn.className = "thumb-card";
      btn.dataset.versionId = v.version_id;

      const img = document.createElement("img");
      img.src = v.image_url;
      img.alt = `第 ${v.round_index} 輪版本`;
      img.loading = "lazy";
      img.decoding = "async";
      btn.appendChild(img);

      const badge = document.createElement("span");
      badge.className = "thumb-badge";
      btn.appendChild(badge);

      btn.addEventListener("click", () => {
        const vid = btn.dataset.versionId;
        const curVersions = state.currentSession?.versions || [];
        state.selectedVersionId = vid;
        renderFilmstrip(curVersions, vid);
        renderStage(vid);
      });
    }

    const markedBest = isVersionBest(v);
    const reviewStatus = getReviewStatusLabel(v);
    btn.classList.toggle("active", v.version_id === activeId);
    btn.classList.toggle("best", markedBest);
    btn.title = `第 ${v.round_index} 輪 · Seed ${v.seed}${reviewStatus ? ` · ${reviewStatus}` : ""}`;

    const badge = btn.querySelector(".thumb-badge");
    if (badge) {
      badge.textContent = v.score != null ? `R${v.round_index} · ${v.score}` : `R${v.round_index}`;
    }

    let crown = btn.querySelector(".thumb-crown");
    if (markedBest && !crown) {
      crown = document.createElement("span");
      crown.className = "thumb-crown";
      crown.textContent = "★";
      btn.appendChild(crown);
    } else if (!markedBest && crown) {
      crown.remove();
    }

    orderedNodes.push(btn);
  }

  // Reconcile children without detaching unchanged existing <img> nodes
  const currentChildren = Array.from(strip.children);
  const sameOrderPrefix =
    currentChildren.length <= orderedNodes.length &&
    currentChildren.every((node, i) => node === orderedNodes[i]);

  if (sameOrderPrefix) {
    for (let i = currentChildren.length; i < orderedNodes.length; i += 1) {
      strip.appendChild(orderedNodes[i]);
    }
  } else {
    const fragment = document.createDocumentFragment();
    orderedNodes.forEach((n) => fragment.appendChild(n));
    strip.replaceChildren(fragment);
  }
}

function renderStage(versionId) {
  const versions = state.currentSession?.versions || [];
  const ver = versions.find((v) => v.version_id === versionId);
  if (!ver) {
    el("canvas-empty").classList.remove("hidden");
    el("single-view").classList.add("hidden");
    el("compare-view").classList.add("hidden");
    el("canvas-toolbar").classList.add("hidden");
    renderCritique(null);
    return;
  }

  el("canvas-empty").classList.add("hidden");
  el("canvas-toolbar").classList.remove("hidden");

  const bestVer = versions.find((v) => isVersionBest(v)) || versions.find((v) => v.is_best) || versions[0];
  let compareLeftVer = bestVer && bestVer.version_id !== ver.version_id
    ? bestVer
    : versions.find((v) => v.version_id !== ver.version_id);
  const canCompare = state.compareMode && Boolean(compareLeftVer);

  if (canCompare) {
    el("single-view").classList.add("hidden");
    el("compare-view").classList.remove("hidden");
    el("compare-base-img").src = compareLeftVer.image_url;
    el("compare-curr-img").src = ver.image_url;
    el("compare-left-label").textContent = `${isVersionBest(compareLeftVer) ? "★ 最佳 " : ""}R${compareLeftVer.round_index} (${compareLeftVer.score ?? "-"})`;
    el("compare-right-label").textContent = `${isVersionBest(ver) ? "★ 最佳 " : "檢視 "}R${ver.round_index} (${ver.score ?? "-"})`;
  } else {
    el("compare-view").classList.add("hidden");
    el("single-view").classList.remove("hidden");
    el("stage-main-img").src = ver.image_url;
  }

  const verStatus = getReviewStatusLabel(ver);
  el("stage-ver-badge").textContent = isVersionBest(ver)
    ? `★ R${ver.round_index} BEST`
    : verStatus
      ? `R${ver.round_index} · ${verStatus}`
      : `R${ver.round_index}`;
  el("stage-ver-meta").textContent = `${ver.engine} · ${ver.model || "default"} · Seed ${ver.seed}`;
  el("btn-download-img").href = ver.image_url;
  el("btn-download-img").download = ver.filename || "atelier.png";
  el("btn-toggle-compare").textContent = state.compareMode ? "關閉對比" : "對比";

  renderCritique(ver);
  syncLightboxView();
}

function renderCritique(ver) {
  if (!ver) {
    el("critique-empty").classList.remove("hidden");
    el("critique-content").classList.add("hidden");
    return;
  }
  el("critique-empty").classList.add("hidden");
  el("critique-content").classList.remove("hidden");

  const c = ver.critique;
  el("version-prompt-box").textContent = ver.positive_prompt || "";

  const ring = el("score-ring-fg");
  const circumference = 314.16;

  const anatomyLabel = el("sub-anatomy-label");
  if (!c) {
    el("critique-score-num").textContent = "--";
    ring.style.strokeDashoffset = String(circumference);
    el("critique-pass-badge").textContent = "未跑視覺驗收";
    el("critique-pass-badge").classList.remove("ok");
    el("critique-summary-text").textContent = "此版本為單次出圖或尚未啟用自動視覺驗收，可由你手動檢視或點擊「以此圖微調」。";
    if (anatomyLabel) anatomyLabel.textContent = "結構手部";
    ["character", "composition", "anatomy", "aesthetics"].forEach((k) => {
      el(`sub-${k}`).style.width = "0%";
      el(`sub-${k}-val`).textContent = "-";
    });
    el("critique-council-section").classList.add("hidden");
    el("critique-council-box").replaceChildren();
    el("critique-checklist").replaceChildren();
    el("critique-defects").replaceChildren();
    return;
  }

  const councilSec = el("critique-council-section");
  const councilBox = el("critique-council-box");
  const councilItems = Array.isArray(c.council) ? c.council : [];
  councilBox.replaceChildren();
  if (councilItems.length) {
    councilSec.classList.remove("hidden");
    appendCouncilRows(councilBox, councilItems);
  } else {
    councilSec.classList.add("hidden");
  }

  const score = Math.max(0, Math.min(100, Number(c.overall_score) || 0));
  el("critique-score-num").textContent = String(score);
  ring.style.strokeDashoffset = String(circumference * (1 - score / 100));

  const passBadge = el("critique-pass-badge");
  const reviewStatus = getReviewStatusLabel(ver);
  const reviewOk = Boolean(c.passed) && !reviewStatus;
  passBadge.textContent = reviewOk ? "✓ 驗收通過" : reviewStatus ? `✕ ${reviewStatus}` : "✕ 需要修正";
  passBadge.classList.toggle("ok", reviewOk);
  el("critique-summary-text").textContent = c.summary_zh || "";

  const subs = c.subscores || {};
  const structureUnverified = hasUnverifiedStructure(c);
  if (anatomyLabel) anatomyLabel.textContent = structureUnverified ? "結構未核實" : "結構手部";
  ["character", "composition", "anatomy", "aesthetics"].forEach((k) => {
    const val = Number(subs[k]) || 0;
    const unverified = k === "anatomy" && structureUnverified;
    el(`sub-${k}`).style.width = unverified ? "0%" : `${Math.max(0, Math.min(100, val))}%`;
    el(`sub-${k}-val`).textContent = unverified ? "未核實" : String(val);
  });

  const cl = el("critique-checklist");
  cl.replaceChildren();
  for (const item of c.checklist_results || []) {
    const li = document.createElement("li");
    li.textContent = `${item.ok ? "✅" : "❌"} ${item.item}${item.note ? ` — ${item.note}` : ""}`;
    cl.appendChild(li);
  }

  const dl = el("critique-defects");
  dl.replaceChildren();
  const defects = c.defects || [];
  if (!defects.length) {
    const li = document.createElement("li");
    li.textContent = "✨ 本輪未檢出明顯重大缺陷";
    dl.appendChild(li);
  } else {
    for (const d of defects) {
      const li = document.createElement("li");
      li.textContent = `⚠ ${d}`;
      dl.appendChild(li);
    }
  }
}

function toggleMoreToolsMenu(forceState = null) {
  const menu = el("canvas-more-menu");
  const btn = el("btn-more-tools");
  if (!menu || !btn) return;
  const open = forceState !== null ? Boolean(forceState) : menu.classList.contains("hidden");
  menu.classList.toggle("hidden", !open);
  btn.setAttribute("aria-expanded", open ? "true" : "false");
}

function syncLightboxView() {
  const lb = el("lightbox");
  if (!lb || lb.classList.contains("hidden")) return;
  const versions = state.currentSession?.versions || [];
  const idx = versions.findIndex((v) => v.version_id === state.selectedVersionId);
  const ver = idx >= 0 ? versions[idx] : null;
  if (!ver) return;
  el("lightbox-img").src = ver.image_url;
  const cap = el("lightbox-caption");
  if (cap) {
    const scoreStr = ver.score != null ? ` · ${ver.score}分` : "";
    const bestTag = isVersionBest(ver) ? "★ " : "";
    cap.textContent = `${bestTag}R${ver.round_index}${scoreStr} · Seed ${ver.seed ?? "-"} · ${idx + 1} / ${versions.length}`;
  }
  const prevBtn = el("btn-lightbox-prev");
  const nextBtn = el("btn-lightbox-next");
  if (prevBtn) prevBtn.disabled = idx <= 0;
  if (nextBtn) nextBtn.disabled = idx < 0 || idx >= versions.length - 1;
}

function stepVersion(delta) {
  const versions = state.currentSession?.versions || [];
  if (!versions.length) return;
  const curIdx = versions.findIndex((v) => v.version_id === state.selectedVersionId);
  const baseIdx = curIdx >= 0 ? curIdx : versions.length - 1;
  const nextIdx = Math.max(0, Math.min(versions.length - 1, baseIdx + delta));
  if (nextIdx !== baseIdx) {
    const targetVer = versions[nextIdx];
    state.selectedVersionId = targetVer.version_id;
    renderFilmstrip(versions, targetVer.version_id);
    renderStage(targetVer.version_id);
  }
}

function applyTheme(theme) {
  const safe = theme === "sumi" ? "sumi" : "paper";
  document.documentElement.dataset.theme = safe;
  try {
    localStorage.setItem("atelier_theme", safe);
  } catch {
    // ignore storage errors
  }
  const btn = el("btn-theme-toggle");
  if (btn) btn.textContent = safe === "sumi" ? "☀ 暖白" : "🌓 炭墨";
}

function formatClockMmSs(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function formatTqdmBar(pct, cur, total, elapsedSec = 0, etaSec = 0) {
  const safeTotal = Math.max(1, total || 8);
  const safeCur = Math.min(safeTotal, Math.max(0, cur || 0));
  const clampedPct = Math.min(100, Math.max(0, Math.round(pct)));
  const width = 56;
  const filled = Math.round((clampedPct / 100) * width);
  const bar = `${"█".repeat(filled)}${" ".repeat(width - filled)}`;
  const rate = safeCur > 0 && elapsedSec > 0 ? `${(elapsedSec / safeCur).toFixed(2)}s/it` : "1.83s/it";
  return `${String(clampedPct).padStart(3, " ")}%|${bar}| ${safeCur}/${safeTotal} [${formatClockMmSs(elapsedSec)}<${formatClockMmSs(etaSec)},  ${rate}]`;
}

function pushBossLog(text, cls = "") {
  const box = el("cmd-log-lines");
  const body = el("cmd-body");
  if (!box || !body || !text) return;
  const line = document.createElement("div");
  line.className = `cmd-line ${cls}`.trim();
  line.textContent = text;
  box.appendChild(line);
  while (box.children.length > 80) {
    box.firstChild.remove();
  }
  const overlay = el("boss-overlay");
  if (overlay && !overlay.classList.contains("hidden")) {
    body.scrollTop = body.scrollHeight;
  }
}

function setBossLiveBar(text) {
  const bar = el("cmd-live-bar");
  const body = el("cmd-body");
  if (!bar) return;
  bar.textContent = text || "";
  const overlay = el("boss-overlay");
  if (body && overlay && !overlay.classList.contains("hidden")) {
    body.scrollTop = body.scrollHeight;
  }
}

function seedBossIdleLogs() {
  const freeMb = state.lastVramFreeMb || 4138.39;
  const lines = [
    { cls: "", text: `[Unload] Trying to free 1024.00 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${freeMb.toFixed(2)} MB ... Done.` },
    { cls: "", text: `[Unload] Trying to free 1264.64 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${Math.max(256, freeMb - 0.85).toFixed(2)} MB ... Done.` },
    { cls: "ok", text: formatTqdmBar(100, 8, 8, 14.64, 0) },
    { cls: "", text: `[Unload] Trying to free 4202.86 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${(freeMb + 8.26).toFixed(2)} MB ... Unload model JointTextEncoder Current free memory is ${(freeMb + 1776.32).toFixed(2)} MB ... Done.` },
  ];
  lines.forEach((item) => pushBossLog(item.text, item.cls));
}

function emitIdleVramHeartbeat() {
  if (state.activeRunId || document.hidden) return;
  const freeMb = state.lastVramFreeMb || 4146.65;
  const probes = [
    `[Unload] Trying to free 1024.00 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${freeMb.toFixed(2)} MB ... Done.`,
    `[Unload] Trying to free 4202.86 MB for cuda:0 with 1 models keep loaded ... Current free memory is ${freeMb.toFixed(2)} MB ... Unload model JointTextEncoder Current free memory is ${(freeMb + 1768.06).toFixed(2)} MB ... Done.`,
    `[cuda:0] Cache clean check: allocator reserved=${Math.max(512, Math.round(12288 - freeMb))} MB | Done.`,
  ];
  const msg = probes[state.cmdIdx % probes.length];
  state.cmdIdx += 1;
  pushBossLog(msg);
}

function toggleBossMode(forceState = null) {
  const overlay = el("boss-overlay");
  const show = forceState !== null ? forceState : overlay.classList.contains("hidden");
  overlay.classList.toggle("hidden", !show);
  if (show) {
    if (!el("cmd-log-lines").children.length) {
      seedBossIdleLogs();
    }
    const body = el("cmd-body");
    if (body) body.scrollTop = body.scrollHeight;
    if (!state.cmdTimer) {
      state.cmdTimer = setInterval(emitIdleVramHeartbeat, 3500);
    }
  } else if (state.cmdTimer) {
    clearInterval(state.cmdTimer);
    state.cmdTimer = null;
  }
}

const SLOT_ROLES = [
  "銀白長髮貓耳魔法少女",
  "戴圓眼鏡的微醺文青學姐",
  "穿藏青色水手服的開朗弓道部少女",
  "綁雙馬尾的賽博龐克機械師",
  "穿著白大褂的慵懶保健室老師",
  "黑長直和服巫女",
];
const SLOT_OUTFITS = [
  "寬鬆米色針織開衫與百褶短裙",
  "黑色哥德蕾絲洋裝搭配過膝長襪",
  "濕潤的白襯衫與學院領結",
  "機能風短版夾克與露腰背心",
  "傳統紅白袴與狐狸面具",
];
const SLOT_SCENES = [
  "在深夜微雨的木造咖啡廳窗邊看雨滴",
  "在夕陽灑落的無人教室走廊輕輕回頭",
  "在櫻花紛飛的石階神社鳥居前",
  "在霓虹閃爍的東京雨夜天台",
  "在陽光穿透樹蔭的夏日時光小路",
];
const SLOT_CAMERA = [
  "溫柔微笑看向鏡頭，淺景深電影光影",
  "回眸眼神微羞，髮絲隨微風飄動",
  "逆側暖光勾勒輪廓，手裡捧著熱紅茶",
  "充滿動感的向前邁步構圖，色彩清透柔和",
];

function spinInspirationSlot() {
  const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
  const prompt = `幫我畫${pick(SLOT_ROLES)}，穿著${pick(SLOT_OUTFITS)}，${pick(SLOT_SCENES)}，${pick(SLOT_CAMERA)}。`;
  el("chat-input").value = prompt;
  el("chat-input").focus();
  setKaomoji("🎲 叮咚！靈感拉霸機轉出一個新題目，不喜歡可以再轉一次喔～");
}

async function runPluginAdvisor() {
  const q = el("plugin-query-input").value.trim();
  const box = el("plugin-results-box");
  box.replaceChildren();
  const loading = document.createElement("span");
  loading.className = "insp-empty";
  loading.textContent = "檢查本機與搜尋高評價插件中…";
  box.appendChild(loading);
  try {
    const data = await apiJson(`/api/plugins/discover?q=${encodeURIComponent(q)}&limit=6`);
    box.replaceChildren();

    for (const h of (data.builtin_highlights || []).slice(0, 3)) {
      const card = document.createElement("div");
      card.className = "plugin-item";
      const title = document.createElement("strong");
      title.textContent = `✓ ${h.name} (${h.status})`;
      const desc = document.createElement("small");
      desc.textContent = h.desc;
      card.appendChild(title);
      card.appendChild(desc);
      box.appendChild(card);
    }

    for (const r of data.recommendations || []) {
      const card = document.createElement("div");
      card.className = "plugin-item";
      const link = document.createElement("a");
      link.href = r.url || "#";
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `${r.installed ? "✓ [已裝] " : "★ "}${r.name} (${r.stars}★)`;
      const desc = document.createElement("small");
      desc.textContent = r.summary || "";
      card.appendChild(link);
      card.appendChild(desc);
      box.appendChild(card);
    }
  } catch (err) {
    box.replaceChildren();
    const span = document.createElement("span");
    span.className = "insp-empty";
    span.textContent = `查詢插件失敗：${err.message}`;
    box.appendChild(span);
  }
}

function bindEvents() {
  // 模式切換
  document.querySelectorAll(".mode-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".mode-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      const radio = chip.querySelector("input");
      radio.checked = true;
      el("storyboard-count-bar").classList.toggle("hidden", radio.value !== "storyboard");
    });
  });

  el("btn-low-priority").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/system/priority", {
        method: "POST",
        body: JSON.stringify({ low_priority: !state.lowPriority }),
      });
      updatePriorityBtn(res.low_priority);
      setKaomoji(
        res.low_priority
          ? "🍃 已切到背景低優先度（Below Normal），主人用電腦完全不卡頓！"
          : "🚀 已切回全速優先度，睡覺掛機衝刺開畫！",
      );
    } catch (err) {
      alert(`切換優先度失敗：${err.message}`);
    }
  });

  el("btn-theme-toggle").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme || "paper";
    applyTheme(cur === "paper" ? "sumi" : "paper");
    drawOscilloscope();
  });

  el("btn-toggle-hud")?.addEventListener("click", () => toggleHudPanel());

  [
    "setting-model",
    "setting-vae",
    "setting-clip-skip",
    "setting-refiner-model",
    "setting-adetailer",
    "setting-ai-auto-tune",
  ].forEach((sid) => {
    el(sid)?.addEventListener("change", renderHudLeds);
  });

  el("btn-boss-key").addEventListener("click", () => toggleBossMode(true));
  el("btn-exit-boss").addEventListener("click", () => toggleBossMode(false));

  el("btn-more-tools")?.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleMoreToolsMenu();
  });
  document.querySelectorAll("#canvas-more-menu .menu-tool-btn").forEach((btn) => {
    btn.addEventListener("click", () => toggleMoreToolsMenu(false));
  });
  document.addEventListener("click", (e) => {
    const wrap = el("btn-more-tools")?.closest(".more-tools-wrap");
    if (wrap && !wrap.contains(e.target)) {
      toggleMoreToolsMenu(false);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      const lb = el("lightbox");
      if (lb && !lb.classList.contains("hidden")) {
        lb.classList.add("hidden");
        state.lastEscTime = 0;
        return;
      }
      const moreMenu = el("canvas-more-menu");
      if (moreMenu && !moreMenu.classList.contains("hidden")) {
        toggleMoreToolsMenu(false);
        state.lastEscTime = 0;
        return;
      }
      const now = Date.now();
      if (now - state.lastEscTime < 450) {
        toggleBossMode();
        state.lastEscTime = 0;
      } else {
        state.lastEscTime = now;
      }
      return;
    }
    const activeTag = document.activeElement?.tagName;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(activeTag)) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      stepVersion(e.key === "ArrowLeft" ? -1 : 1);
    }
  });

  el("btn-slot-machine").addEventListener("click", spinInspirationSlot);
  el("btn-plugin-search").addEventListener("click", runPluginAdvisor);
  el("plugin-query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runPluginAdvisor();
    }
  });

  // 右側分頁切換
  document.querySelectorAll(".insp-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".insp-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".insp-body").forEach((b) => b.classList.remove("active"));
      tab.classList.add("active");
      el(tab.dataset.tab).classList.add("active");
    });
  });

  // 雙引擎切換
  document.querySelectorAll(".engine-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.activeEngine = tab.dataset.engine;
      updateEnginesUI(state.engines);
    });
  });

  el("btn-refresh-status").addEventListener("click", refreshStatus);
  el("btn-refresh-models").addEventListener("click", refreshStatus);

  el("btn-gemma-toggle").addEventListener("click", async () => {
    const btn = el("btn-gemma-toggle");
    btn.disabled = true;
    try {
      if (state.llm.online || state.llm.loading) {
        const res = await apiJson("/api/llm/stop", { method: "POST" });
        updateLlmBanner(res);
      } else {
        const deviceMode = el("gemma-device-select").value;
        const res = await apiJson("/api/llm/start", {
          method: "POST",
          body: JSON.stringify({ device_mode: deviceMode, enable_vision: true, wait_ready: false }),
        });
        updateLlmBanner(res);
        setKaomoji("(｀・ω・´)ゞ 正在喚醒隔壁 Gemma 4 E4B（約需數十秒），稍等一下喔～");
      }
    } catch (err) {
      alert(`Gemma 控制失敗：${err.message}`);
    } finally {
      btn.disabled = false;
    }
  });

  el("btn-launch-engine").addEventListener("click", async () => {
    try {
      const res = await apiJson(`/api/engines/${state.activeEngine}/launch`, { method: "POST" });
      setKaomoji(`ヾ(•ω•\`)o ${res.message}`);
    } catch (err) {
      alert(`啟動引擎失敗：${err.message}`);
    }
  });

  el("session-select").addEventListener("change", (e) => {
    openSession(e.target.value);
  });

  el("setting-refiner-model")?.addEventListener("change", (e) => {
    state.preferredRefinerModel = e.target.value || "";
  });

  el("btn-new-session").addEventListener("click", async () => {
    try {
      const created = await apiJson("/api/sessions", {
        method: "POST",
        body: JSON.stringify({ title: "新繪圖工作坊", character_bible: "" }),
      });
      await loadSessions(created.session_id);
    } catch (err) {
      alert(`建立畫室失敗：${err.message}`);
    }
  });

  el("btn-delete-session").addEventListener("click", async () => {
    if (!state.currentSession) return;
    if (!confirm(`確定要刪除畫室「${state.currentSession.title}」與它的全部版本嗎？`)) return;
    try {
      await apiJson(`/api/sessions/${encodeURIComponent(state.currentSession.session_id)}`, { method: "DELETE" });
      if (state.eventSource) {
        state.eventSource.close();
        state.eventSource = null;
      }
      state.currentSession = null;
      await loadSessions();
    } catch (err) {
      alert(`刪除畫室失敗：${err.message}`);
    }
  });

  el("btn-save-bible").addEventListener("click", async () => {
    if (!state.currentSession) return;
    try {
      const updated = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/character`,
        {
          method: "PATCH",
          body: JSON.stringify({
            title: el("bible-title").value,
            character_bible: el("bible-tags").value,
          }),
        }
      );
      state.currentSession = updated;
      el("bible-saved-note").textContent = "✓ 已鎖定角色設定！之後每輪都會自動保留。";
      await loadSessionsHeaderOnly();
    } catch (err) {
      alert(`儲存角色鎖失敗：${err.message}`);
    }
  });

  bindTagChipGroup(".avoid-chip", "pref-global-neg");
  bindTagChipGroup(".style-chip", "pref-global-pos");

  el("btn-save-prefs").addEventListener("click", async () => {
    try {
      const updated = await apiJson("/api/preferences", {
        method: "PUT",
        body: JSON.stringify({
          global_negative: el("pref-global-neg").value,
          global_positive_prefix: el("pref-global-pos").value,
          enable_web_tag_lookup: el("pref-web-tags").checked,
        }),
      });
      applyPreferencesToUI(updated);
      el("prefs-saved-note").textContent = "✓ 全域避雷與偏好已儲存！對所有畫室永久生效。";
      setKaomoji("🛡 全域避雷反向提詞已鎖上，畫圖時會自動幫主人過濾地雷！");
    } catch (err) {
      alert(`儲存偏好失敗：${err.message}`);
    }
  });

  el("btn-tag-search").addEventListener("click", runTagSearch);
  el("tag-search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runTagSearch();
    }
  });

  el("setting-denoise").addEventListener("input", (e) => {
    el("denoise-val").textContent = Number(e.target.value).toFixed(2);
  });

  el("setting-refiner-denoise")?.addEventListener("input", (e) => {
    const label = el("refiner-denoise-val");
    if (label) label.textContent = Number(e.target.value).toFixed(2);
  });

  el("ref-file-input").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) loadReferenceFile(file);
  });

  wireDropUpload(el("chat-form"));
  wireDropUpload(el("canvas-stage"));

  el("btn-clear-ref").addEventListener("click", () => {
    state.referenceImageB64 = null;
    el("ref-file-input").value = "";
    el("ref-preview-bar").classList.add("hidden");
  });

  el("btn-clear-base").addEventListener("click", () => {
    state.baseVersionId = null;
    el("base-version-banner").classList.add("hidden");
  });

  el("btn-toggle-compare").addEventListener("click", () => {
    state.compareMode = !state.compareMode;
    renderStage(state.selectedVersionId);
  });

  el("compare-slider").addEventListener("input", (e) => {
    const pct = Number(e.target.value);
    el("compare-overlay").style.clipPath = `inset(0 0 0 ${pct}%)`;
    el("compare-divider").style.left = `${pct}%`;
  });

  el("btn-set-best").addEventListener("click", async () => {
    if (!state.currentSession || !state.selectedVersionId) return;
    try {
      await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/versions/${encodeURIComponent(state.selectedVersionId)}/select-best`,
        { method: "POST" }
      );
      setKaomoji("★ 已將這個版本鎖定為最佳基準，可以隨時以此為起點繼續微調！");
    } catch (err) {
      alert(`設定最佳版本失敗：${err.message}`);
    }
  });

  el("btn-refine-from").addEventListener("click", () => {
    if (!state.selectedVersionId) return;
    state.baseVersionId = state.selectedVersionId;
    const ver = state.currentSession?.versions?.find((v) => v.version_id === state.selectedVersionId);
    el("base-version-label").textContent = `將以 R${ver?.round_index ?? "?"} 作為 img2img 微調基底`;
    el("base-version-banner").classList.remove("hidden");
    el("chat-input").focus();
  });

  el("btn-repair-details").addEventListener("click", async () => {
    if (!state.currentSession || !state.selectedVersionId) return;
    const btn = el("btn-repair-details");
    btn.disabled = true;
    setKaomoji("🩹 正在低重繪保留原構圖並執行 ADetailer 修手修臉…");
    try {
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/versions/${encodeURIComponent(state.selectedVersionId)}/repair-details`,
        {
          method: "POST",
          body: JSON.stringify({ engine_id: state.activeEngine, target: "hand_face" }),
        }
      );
      if (res.version?.version_id) {
        state.selectedVersionId = res.version.version_id;
      }
      setKaomoji("🩹 手部與五官精修完成！快對比看看成果吧～");
    } catch (err) {
      alert(`細節修復失敗：${err.message}`);
      setKaomoji("(＝_＝;) 修手修臉失敗了，請確認繪圖引擎狀態");
    } finally {
      btn.disabled = false;
    }
  });

  el("btn-reuse-params").addEventListener("click", () => {
    const ver = state.currentSession?.versions?.find((v) => v.version_id === state.selectedVersionId);
    if (!ver) return;
    if (ver.seed !== undefined && ver.seed !== null) {
      el("setting-seed").value = String(ver.seed);
    }
    if (ver.steps) el("setting-steps").value = String(ver.steps);
    if (ver.cfg_scale) el("setting-cfg").value = String(ver.cfg_scale);
    if (ver.width && ver.height) {
      const wh = `${ver.width}x${ver.height}`;
      const opt = Array.from(el("setting-aspect").options).find((o) => o.value === wh);
      if (opt) el("setting-aspect").value = wh;
    }
    setKaomoji(`🔁 已將 R${ver.round_index ?? "?"} 的 Seed / 步數 / CFG 套用到右側參數欄！`);
  });

  el("btn-open-folder").addEventListener("click", async () => {
    if (!state.currentSession) return;
    try {
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/open-folder`,
        {
          method: "POST",
          body: JSON.stringify({ version_id: state.selectedVersionId || null }),
        }
      );
      setKaomoji(`📂 已在檔案總管開啟：${res.path}`);
    } catch (err) {
      alert(`開啟資料夾失敗：${err.message}`);
    }
  });

  async function triggerUpscale(mode) {
    if (!state.currentSession || !state.selectedVersionId) return;
    const btnExtras = el("btn-upscale-extras");
    const btnSd = el("btn-upscale-sd");
    btnExtras.disabled = true;
    btnSd.disabled = true;
    setKaomoji(mode === "sd_upscale" ? "(｀・ω・´)φ 正在執行 SD 重繪放大，細節滿滿中…" : "(｀・ω・´)ﾉ 正在 2x 超解析高清放大…");
    try {
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/versions/${encodeURIComponent(state.selectedVersionId)}/upscale`,
        {
          method: "POST",
          body: JSON.stringify({
            engine_id: state.activeEngine,
            mode,
            upscaler: el("setting-hr-upscaler").value || "R-ESRGAN 4x+ Anime6B",
            scale: Number(el("setting-hr-scale").value) || 1.5,
            denoise: 0.35,
          }),
        }
      );
      if (res.version?.version_id) {
        state.selectedVersionId = res.version.version_id;
      }
      setKaomoji("✨ 高清放大完成！快看看畫布成果～");
    } catch (err) {
      alert(`放大失敗：${err.message}`);
      setKaomoji("(＝_＝;) 放大失敗了，看看錯誤訊息吧");
    } finally {
      btnExtras.disabled = false;
      btnSd.disabled = false;
    }
  }

  el("btn-upscale-extras").addEventListener("click", () => triggerUpscale("extras"));
  el("btn-upscale-sd").addEventListener("click", () => triggerUpscale("sd_upscale"));

  el("btn-contact-sheet").addEventListener("click", () => {
    if (!state.currentSession) return;
    const url = `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/contact-sheet`;
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.currentSession.session_id}_contact_sheet.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setKaomoji("🎞 正在為主人合成並下載本畫室的接觸表拼圖！");
  });

  el("btn-export-lora").addEventListener("click", async () => {
    if (!state.currentSession) return;
    try {
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/export-lora-dataset`,
        { method: "POST" }
      );
      appendMessageToDom({ role: "assistant", kind: "summary", content: `🎭 ${res.note}` });
      setKaomoji("🎭 LoRA 訓練資料集已打包整理完成！");
    } catch (err) {
      alert(`匯出 LoRA 資料集失敗：${err.message}`);
    }
  });

  el("btn-copy-prompt").addEventListener("click", async () => {
    const ver = state.currentSession?.versions?.find((v) => v.version_id === state.selectedVersionId);
    if (!ver?.positive_prompt) return;
    try {
      await navigator.clipboard.writeText(ver.positive_prompt);
      setKaomoji("(｀・ω・´)b Prompt 已複製到剪貼簿！");
    } catch {
      alert(ver.positive_prompt);
    }
  });

  el("stage-main-img").addEventListener("click", () => {
    const src = el("stage-main-img").src;
    if (!src) return;
    el("lightbox").classList.remove("hidden");
    syncLightboxView();
  });

  el("btn-lightbox-prev")?.addEventListener("click", (e) => {
    e.stopPropagation();
    stepVersion(-1);
  });
  el("btn-lightbox-next")?.addEventListener("click", (e) => {
    e.stopPropagation();
    stepVersion(1);
  });
  el("btn-close-lightbox").addEventListener("click", () => el("lightbox").classList.add("hidden"));
  el("lightbox").addEventListener("click", (e) => {
    if (e.target === el("lightbox")) el("lightbox").classList.add("hidden");
  });

  el("btn-cancel-run").addEventListener("click", async () => {
    if (!state.activeRunId) return;
    try {
      await apiJson(`/api/runs/${encodeURIComponent(state.activeRunId)}/cancel`, { method: "POST" });
      setKaomoji("⏹ 正在中止當前繪圖任務…");
    } catch (err) {
      alert(`中止任務失敗：${err.message}`);
    }
  });

  el("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el("chat-form").requestSubmit();
    }
  });

  el("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentSession || el("btn-send").disabled) return;
    const message = el("chat-input").value.trim();
    if (!message) return;

    const overrides = {};
    let lockedClarify = false;
    if (state.pendingClarify) {
      overrides.original_request = state.pendingClarify.original_request;
      overrides.clarify_round = state.pendingClarify.clarify_round;
      overrides.mode = state.pendingClarify.mode;
      overrides.scene_count = state.pendingClarify.scene_count;
      overrides.clarify_answers = [
        ...(state.pendingClarify.clarify_answers || []),
        { question: "補充說明", answer: message },
      ];
      lockActiveClarifyCards();
      lockedClarify = true;
    }
    const payload = buildMessagePayload(message, overrides);

    try {
      el("btn-send").disabled = true;
      const res = await apiJson(
        `/api/sessions/${encodeURIComponent(state.currentSession.session_id)}/message`,
        { method: "POST", body: JSON.stringify(payload) }
      );
      appendMessageToDom({ role: "user", kind: payload.mode, content: message });
      el("chat-input").value = "";
      state.activeRunId = res.run_id;
      state.baseVersionId = null;
      el("base-version-banner").classList.add("hidden");
      state.referenceImageB64 = null;
      el("ref-file-input").value = "";
      el("ref-preview-bar").classList.add("hidden");
    } catch (err) {
      el("btn-send").disabled = false;
      if (lockedClarify) {
        document.querySelectorAll(".clarify-card.submitted").forEach((c) => {
          c.classList.remove("submitted");
          c.querySelectorAll("button, input").forEach((n) => {
            n.disabled = false;
          });
        });
      }
      alert(`無法送出指令：${err.message}`);
    }
  });
}

async function init() {
  try {
    const savedTheme = localStorage.getItem("atelier_theme");
    applyTheme(savedTheme || "paper");
  } catch {
    applyTheme("paper");
  }
  try {
    const savedHud = localStorage.getItem("atelier_hud_open");
    toggleHudPanel(savedHud !== "0");
  } catch {
    toggleHudPanel(true);
  }
  bindEvents();
  await refreshStatus();
  await loadSessions();
  renderHudTelemetry();
  setInterval(() => {
    if (!document.hidden) refreshStatus();
  }, 4000);
  document.addEventListener("visibilitychange", async () => {
    if (document.hidden) return;
    await refreshStatus();
    if (state.currentSession && (!state.eventSource || state.eventSource.readyState === EventSource.CLOSED)) {
      await openSession(state.currentSession.session_id);
    }
  });
}

init();
