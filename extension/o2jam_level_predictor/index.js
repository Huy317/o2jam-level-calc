/**
 * O2Jam 7K Level Predictor (v3) - Tosu Static Overlay
 * Minimalist sharp-edged serif badge with optional difficulty graph and debug timing.
 */

import { notesToEvents, parseOsuText } from "./events.js";

// ── Default Settings ────────────────────────────────────────────────────────
const settings = {
  showSongTitle: true,
  showDecimal: false,
  graphMode: "behind", // "off" | "behind" | "below"
  showDebug: false,
  hideNon7K: false,
  overlayScale: 1.0,
  overlayOpacity: 0.95,
};

// ── Runtime State ───────────────────────────────────────────────────────────
let ortSession = null;
let lastProcessedKey = null;
let isPredicting = false;
let pendingRequest = null;
let currentRateInfo = { rate: 1.0, label: "", type: "" };
let currentRawLevel = null;
let currentStrainCurve = null;
let currentSongTitle = "";
let currentDebugText = "connecting to tosu...";
let isCurrentMap7K = true;
let liveProgress = null; // 0..1 across song select, editor, and gameplay
let lastGraphDraw = 0;
let commandsSocket = null;

// ── DOM Elements ────────────────────────────────────────────────────────────
const overlayContainer = document.getElementById("overlay-container");
const titleBar = document.getElementById("title-bar");
const titleTrack = document.getElementById("title-track");
const songTitleA = document.getElementById("song-title-a");
const songTitleB = document.getElementById("song-title-b");
const levelDisplay = document.getElementById("level-display");
const rateBadge = document.getElementById("rate-badge");
const debugRow = document.getElementById("debug-row");
const graphBehind = document.getElementById("graph-behind");
const graphBelowWrap = document.getElementById("graph-below-wrap");
const graphBelow = document.getElementById("graph-below");

// ── Helpers ─────────────────────────────────────────────────────────────────
function getHost() {
  return window.location.host || "127.0.0.1:24050";
}

function getCounterFolderName() {
  if (typeof window.COUNTER_PATH === "string" && window.COUNTER_PATH.trim()) {
    return window.COUNTER_PATH.trim();
  }
  let path = (window.location.pathname || "").replace(/^\/+|\/+$/g, "");
  if (path.endsWith("index.html")) {
    path = path.slice(0, -10).replace(/\/+$/, "");
  }
  const segments = path.split("/").filter(Boolean);
  return segments[0] || "o2jam_level_predictor";
}

function parseBoolean(val, fallback) {
  if (typeof val === "boolean") return val;
  if (typeof val === "number") return val !== 0;
  if (typeof val === "string") {
    const s = val.trim().toLowerCase();
    if (s === "true" || s === "1") return true;
    if (s === "false" || s === "0") return false;
  }
  return fallback;
}

function normalizeGraphMode(val, fallback) {
  const s = String(val ?? "").trim().toLowerCase();
  if (s === "off" || s === "none" || s === "false") return "off";
  if (s === "behind" || s === "behind level" || s === "background") return "behind";
  if (s === "below" || s === "bottom" || s === "separate") return "below";
  return fallback;
}

function formatLevel(level) {
  if (typeof level !== "number" || !Number.isFinite(level)) return "Lv.--";
  return settings.showDecimal ? `Lv.${level.toFixed(1)}` : `Lv.${Math.round(level)}`;
}

function setDebugText(text) {
  currentDebugText = text;
  if (debugRow) debugRow.textContent = text;
}

function updateRateBadge(rateInfo) {
  if (!rateBadge) return;
  if (rateInfo && Math.abs(rateInfo.rate - 1.0) > 0.01 && rateInfo.label) {
    rateBadge.textContent = rateInfo.label;
    rateBadge.className = `rate-badge visible ${rateInfo.type}`.trim();
  } else {
    rateBadge.textContent = "";
    rateBadge.className = "rate-badge";
  }
}

function updateTitleMarquee() {
  if (!titleBar || !titleTrack || !songTitleA || !songTitleB) return;
  const visible = settings.showSongTitle && Boolean(currentSongTitle);
  titleBar.style.display = visible ? "block" : "none";
  if (!visible) {
    titleBar.classList.remove("scrolling");
    return;
  }

  songTitleA.textContent = currentSongTitle;
  songTitleB.textContent = currentSongTitle;
  titleBar.classList.remove("scrolling");

  requestAnimationFrame(() => {
    const barW = titleBar.clientWidth;
    const textW = songTitleA.scrollWidth;
    if (barW > 0 && textW > barW + 2) {
      const travelPx = textW + 32;
      const durationSec = Math.max(6, travelPx / 34);
      titleTrack.style.setProperty("--marquee-duration", `${durationSec.toFixed(1)}s`);
      titleBar.classList.add("scrolling");
    }
  });
}

// ── Difficulty Graph Rendering ──────────────────────────────────────────────
function drawStrainCanvas(canvas, curve, isBehind) {
  if (!canvas) return;
  const cssW = canvas.clientWidth || 0;
  const cssH = canvas.clientHeight || 0;
  if (cssW <= 0 || cssH <= 0) return;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(cssW * dpr);
  const targetH = Math.round(cssH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  if (!curve || curve.length < 2) return;

  let maxVal = 10;
  for (let i = 0; i < curve.length; i++) {
    if (curve[i] > maxVal) maxVal = curve[i];
  }
  const topPad = isBehind ? 6 : 3;
  const usableH = Math.max(1, cssH - topPad - 1);
  const denom = Math.max(1, curve.length - 1);

  const tracePath = () => {
    ctx.beginPath();
    ctx.moveTo(0, cssH);
    for (let i = 0; i < curve.length; i++) {
      const x = (i / denom) * cssW;
      const y = cssH - Math.min(1, Math.max(0, curve[i] / maxVal)) * usableH;
      ctx.lineTo(x, y);
    }
    ctx.lineTo(cssW, cssH);
    ctx.closePath();
  };

  // Base curve fill
  tracePath();
  ctx.fillStyle = isBehind ? "rgba(255, 255, 255, 0.11)" : "rgba(255, 255, 255, 0.16)";
  ctx.fill();

  // Optional live playhead fill
  if (liveProgress !== null && liveProgress > 0.005 && liveProgress <= 1.0) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, cssW * liveProgress, cssH);
    ctx.clip();
    tracePath();
    ctx.fillStyle = isBehind ? "rgba(255, 255, 255, 0.16)" : "rgba(255, 255, 255, 0.28)";
    ctx.fill();
    ctx.restore();
  }

  // Crisp top line
  ctx.beginPath();
  for (let i = 0; i < curve.length; i++) {
    const x = (i / denom) * cssW;
    const y = cssH - Math.min(1, Math.max(0, curve[i] / maxVal)) * usableH;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.strokeStyle = isBehind ? "rgba(255, 255, 255, 0.30)" : "rgba(255, 255, 255, 0.78)";
  ctx.lineWidth = isBehind ? 1.0 : 1.25;
  ctx.stroke();

  // Live playhead: vertical dotted line + small dot on the curve (always active when timestamp exists)
  if (liveProgress !== null && liveProgress >= 0 && liveProgress <= 1) {
    const px = Math.min(Math.max(liveProgress * cssW, 0.5), cssW - 0.5);
    const fIdx = liveProgress * denom;
    const i0 = Math.floor(fIdx);
    const i1 = Math.min(denom, i0 + 1);
    const frac = fIdx - i0;
    const val = curve[i0] * (1 - frac) + curve[i1] * frac;
    const py = cssH - Math.min(1, Math.max(0, val / maxVal)) * usableH;

    ctx.save();
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, cssH);
    ctx.strokeStyle = isBehind ? "rgba(255, 255, 255, 0.35)" : "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(px, py, isBehind ? 2.5 : 3.0, 0, Math.PI * 2);
    ctx.fillStyle = isBehind ? "rgba(255, 255, 255, 0.85)" : "#ffffff";
    ctx.fill();
  }
}

function updateGraph() {
  const showBehind = settings.graphMode === "behind";
  const showBelow = settings.graphMode === "below";

  if (graphBehind) graphBehind.style.display = showBehind ? "block" : "none";
  if (graphBelowWrap) graphBelowWrap.style.display = showBelow ? "block" : "none";

  if (showBehind) drawStrainCanvas(graphBehind, currentStrainCurve, true);
  if (showBelow) drawStrainCanvas(graphBelow, currentStrainCurve, false);
}

// ── 1. Settings Synchronization ─────────────────────────────────────────────
function applySettings(newSettings) {
  if (!newSettings) return;

  const raw = {};
  if (Array.isArray(newSettings)) {
    for (const item of newSettings) {
      if (item && item.uniqueID) raw[item.uniqueID] = item.value;
    }
  } else if (typeof newSettings === "object") {
    const target = newSettings.settings || newSettings.message || newSettings;
    if (Array.isArray(target)) {
      for (const item of target) {
        if (item && item.uniqueID) raw[item.uniqueID] = item.value;
      }
    } else if (typeof target === "object") {
      Object.assign(raw, target);
    }
  }

  if ("showSongTitle" in raw) settings.showSongTitle = parseBoolean(raw.showSongTitle, settings.showSongTitle);
  if ("showDecimal" in raw) settings.showDecimal = parseBoolean(raw.showDecimal, settings.showDecimal);
  if ("graphMode" in raw) settings.graphMode = normalizeGraphMode(raw.graphMode, settings.graphMode);
  if ("showDebug" in raw) settings.showDebug = parseBoolean(raw.showDebug, settings.showDebug);
  if ("hideNon7K" in raw) settings.hideNon7K = parseBoolean(raw.hideNon7K, settings.hideNon7K);
  if ("overlayScale" in raw) {
    const num = Number(raw.overlayScale);
    if (Number.isFinite(num) && num > 0) settings.overlayScale = num;
  }
  if ("overlayOpacity" in raw) {
    const num = Number(raw.overlayOpacity);
    if (Number.isFinite(num) && num >= 0 && num <= 1) settings.overlayOpacity = num;
  }

  const root = document.documentElement.style;
  root.setProperty("--bg-opacity", settings.overlayOpacity);
  root.setProperty("--overlay-scale", settings.overlayScale);

  if (debugRow) {
    debugRow.style.display = settings.showDebug ? "block" : "none";
    debugRow.textContent = currentDebugText;
  }

  if (levelDisplay) {
    levelDisplay.textContent = isCurrentMap7K ? formatLevel(currentRawLevel) : "Lv.--";
  }

  if (overlayContainer) {
    overlayContainer.style.display = settings.hideNon7K && !isCurrentMap7K ? "none" : "flex";
  }

  updateTitleMarquee();
  updateGraph();
}

async function loadInitialDefaults() {
  try {
    const resp = await fetch("./settings.json", { cache: "no-store" });
    if (resp.ok) {
      applySettings(await resp.json());
    }
  } catch (err) {
    console.warn("[O2Jam Predictor] Could not load local settings.json:", err);
  }
}

function requestSettings() {
  if (commandsSocket && commandsSocket.readyState === WebSocket.OPEN) {
    commandsSocket.send(`getSettings:${encodeURI(getCounterFolderName())}`);
  }
}

function connectCommandsSocket() {
  const url = `ws://${getHost()}/websocket/commands?l=${encodeURI(getCounterFolderName())}`;
  try {
    commandsSocket = new WebSocket(url);
    commandsSocket.onopen = () => requestSettings();
    commandsSocket.onmessage = (event) => {
      try {
        const raw = event.data;
        if (typeof raw !== "string") return;
        let packet;
        if (raw.startsWith("getSettings:") || raw.startsWith("setSettings:")) {
          const idx = raw.indexOf(":");
          packet = { command: raw.slice(0, idx), message: JSON.parse(raw.slice(idx + 1)) };
        } else {
          packet = JSON.parse(raw);
        }
        if (Array.isArray(packet)) applySettings(packet);
        else if (packet && typeof packet === "object") {
          if (packet.message) applySettings(packet.message);
          else if (!packet.command && !packet.error) applySettings(packet);
        }
      } catch (err) {
        console.error("[O2Jam Predictor] Error parsing commands message:", err);
      }
    };
    commandsSocket.onclose = () => setTimeout(connectCommandsSocket, 2500);
    commandsSocket.onerror = () => commandsSocket.close();
  } catch {
    setTimeout(connectCommandsSocket, 2500);
  }
}

// ── 2. ONNX Runtime Initialization ──────────────────────────────────────────
async function initONNX() {
  setDebugText("loading model...");
  try {
    if (typeof ort !== "undefined") {
      ort.env.wasm.wasmPaths = "./";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
    }
    ortSession = await ort.InferenceSession.create("./model.onnx", {
      executionProviders: ["wasm"],
    });
    setDebugText("ready");
  } catch (err) {
    console.error("[O2Jam Predictor] Failed to load ONNX model:", err);
    setDebugText("model load error");
  }
}

// ── 3. Fetch Active Beatmap & Run v3 Inference ──────────────────────────────
async function fetchActiveBeatmap() {
  const endpoint = `http://${getHost()}/files/beatmap/file?_=${Date.now()}`;
  const resp = await fetch(endpoint, { cache: "no-store" });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return await resp.text();
}

async function runPrediction(ev) {
  if (!ortSession) return null;
  const evFeatTensor = new ort.Tensor("float32", ev.evFeat, [1, ev.nEv, 82]);
  const evBinTensor = new ort.Tensor("int64", ev.evBinIdx, [1, ev.nEv]);
  const nBinsTensor = new ort.Tensor("int64", BigInt64Array.from([BigInt(ev.nBins)]), [1]);

  const t0 = performance.now();
  const results = await ortSession.run({
    ev_feat: evFeatTensor,
    ev_bin_idx: evBinTensor,
    n_bins: nBinsTensor,
  });
  const modelMs = performance.now() - t0;

  return {
    level: Number(results.predicted_level.data[0]),
    strainCurve: results.strain_curve ? Float32Array.from(results.strain_curve.data) : null,
    modelMs,
  };
}

// ── 4. Rate & Mod Extraction ────────────────────────────────────────────────
function extractRateAndMods(data) {
  const isPlaying = Number(data?.state?.number ?? data?.status?.number ?? 0) === 2;

  const rateCandidate = Number(data?.gameplay?.playbackRate);
  if (isPlaying && Number.isFinite(rateCandidate) && rateCandidate > 0 && Math.abs(rateCandidate - 1.0) > 0.01) {
    const formatted = rateCandidate.toFixed(2).replace(/\.?0+$/, "");
    return { rate: rateCandidate, label: `${formatted}x`, type: "rate" };
  }

  const mods = isPlaying
    ? (data?.play?.mods || data?.gameplay?.mods || data?.menu?.mods)
    : (data?.menu?.mods || data?.play?.mods || data?.gameplay?.mods);

  const name = typeof mods?.name === "string" ? mods.name.toUpperCase() : "";
  const num = Number(mods?.number ?? mods?.num ?? 0);

  if (name.includes("NC") || (num & 512) !== 0) return { rate: 1.5, label: "NC", type: "dt" };
  if (name.includes("DT") || (num & 64) !== 0) return { rate: 1.5, label: "DT", type: "dt" };
  if (name.includes("DC")) return { rate: 0.75, label: "DC", type: "ht" };
  if (name.includes("HT") || (num & 256) !== 0) return { rate: 0.75, label: "HT", type: "ht" };

  const modArray = Array.isArray(mods?.array) ? mods.array : (Array.isArray(mods) ? mods : []);
  for (const m of modArray) {
    const acronym = String(m?.acronym || m || "").toUpperCase();
    const speedChange = Number(m?.settings?.speed_change);
    if (acronym === "NC") return { rate: 1.5, label: "NC", type: "dt" };
    if (acronym === "DT") return { rate: 1.5, label: "DT", type: "dt" };
    if (acronym === "DC") return { rate: 0.75, label: "DC", type: "ht" };
    if (acronym === "HT") return { rate: 0.75, label: "HT", type: "ht" };
    if (Number.isFinite(speedChange) && speedChange > 0 && Math.abs(speedChange - 1.0) > 0.01) {
      return { rate: speedChange, label: `${speedChange.toFixed(2).replace(/\.?0+$/, "")}x`, type: "rate" };
    }
  }

  return { rate: 1.0, label: "", type: "" };
}

// ── 5. Queued Beatmap Processing ────────────────────────────────────────────
function scheduleBeatmap(rateInfo) {
  pendingRequest = rateInfo;
  if (!isPredicting) drainQueue();
}

async function drainQueue() {
  isPredicting = true;
  try {
    while (pendingRequest) {
      const req = pendingRequest;
      pendingRequest = null;
      currentRateInfo = req;
      await processCurrentBeatmap();
    }
  } finally {
    isPredicting = false;
  }
}

async function processCurrentBeatmap() {
  if (!ortSession) {
    setDebugText("model not ready");
    return;
  }

  try {
    const tFetch0 = performance.now();
    const osuText = await fetchActiveBeatmap();
    const fetchMs = performance.now() - tFetch0;

    const tParse0 = performance.now();
    const parsed = parseOsuText(osuText, { minNotes: 5 });

    if (!parsed.is7KMania) {
      isCurrentMap7K = false;
      currentRawLevel = null;
      currentStrainCurve = null;
      if (levelDisplay) levelDisplay.textContent = "Lv.--";
      updateRateBadge({ rate: 1.0, label: "", type: "" });
      updateGraph();
      setDebugText(`non-7K (${parsed.circleSize}K)`);
      if (settings.hideNon7K && overlayContainer) overlayContainer.style.display = "none";
      return;
    }

    isCurrentMap7K = true;
    if (overlayContainer) overlayContainer.style.display = "flex";

    if (parsed.error) {
      currentRawLevel = null;
      currentStrainCurve = null;
      if (levelDisplay) levelDisplay.textContent = "Lv.--";
      updateRateBadge({ rate: 1.0, label: "", type: "" });
      updateGraph();
      setDebugText(parsed.error.toLowerCase());
      return;
    }

    const ev = notesToEvents(parsed.starts, parsed.ends, parsed.cols, currentRateInfo.rate);
    const parseMs = performance.now() - tParse0;

    updateRateBadge(currentRateInfo);
    const pred = await runPrediction(ev);
    if (!pred) return;

    currentRawLevel = pred.level;
    currentStrainCurve = pred.strainCurve;
    if (levelDisplay) levelDisplay.textContent = formatLevel(currentRawLevel);
    updateGraph();

    const readMs = fetchMs + parseMs;
    setDebugText(`read ${readMs.toFixed(1)}ms | model ${pred.modelMs.toFixed(1)}ms | ${ev.nEv.toLocaleString()} events`);
  } catch (err) {
    console.error("[O2Jam Predictor] Error processing beatmap:", err);
    setDebugText("error reading map");
  }
}

// ── 6. Tosu WebSocket Stream (V2) ──────────────────────────────────────────
function connectToTosu() {
  const ws = new WebSocket(`ws://${getHost()}/websocket/v2?l=${encodeURI(getCounterFolderName())}`);

  ws.onopen = () => {
    setDebugText(ortSession ? "connected" : "loading model...");
  };

  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      if (data?.error || data?.message?.error) return;

      const bm = data?.beatmap;
      if (!bm) return;

      // Update live playhead progress across song select, editor, and gameplay (~60ms throttle)
      const rawLive = bm?.time?.live;
      const liveMs = rawLive === null || rawLive === undefined ? NaN : Number(rawLive);
      const firstObjMs = Number(bm?.time?.firstObject ?? 0);
      const lastObjMs = Number(bm?.time?.lastObject ?? 0);
      const spanMs = lastObjMs - firstObjMs;
      const nextProgress = Number.isFinite(liveMs) && spanMs > 0
        ? Math.min(1, Math.max(0, (liveMs - firstObjMs) / spanMs))
        : null;
      const changed =
        (nextProgress === null) !== (liveProgress === null) ||
        (nextProgress !== null && liveProgress !== null && Math.abs(nextProgress - liveProgress) > 0.001);
      if (changed) {
        liveProgress = nextProgress;
        const now = performance.now();
        if (settings.graphMode !== "off" && (nextProgress === null || now - lastGraphDraw >= 60)) {
          lastGraphDraw = now;
          updateGraph();
        }
      }

      // Update scrolling title if changed
      const title = bm?.title || "";
      const version = bm?.version || "";
      const nextTitle = version ? `${title} [${version}]` : title;
      if (nextTitle !== currentSongTitle) {
        currentSongTitle = nextTitle;
        updateTitleMarquee();
      }

      // Check map / rate change
      const md5 = (bm?.checksum || bm?.md5 || "").toLowerCase();
      const id = bm?.id || 0;
      const rateInfo = extractRateAndMods(data);
      const key = `${md5 || id}:${title}:${version}@${rateInfo.rate.toFixed(2)}`;
      if (key !== lastProcessedKey) {
        lastProcessedKey = key;
        scheduleBeatmap(rateInfo);
      }
    } catch (err) {
      console.error("[O2Jam Predictor] Error handling WS message:", err);
    }
  };

  ws.onclose = () => {
    setDebugText("tosu disconnected");
    setTimeout(connectToTosu, 1500);
  };

  ws.onerror = () => ws.close();
}

// ── 7. Bootstrap ───────────────────────────────────────────────────────────
async function main() {
  await loadInitialDefaults();
  connectCommandsSocket();
  await initONNX();
  connectToTosu();
  window.addEventListener("focus", () => requestSettings());
}

main();
