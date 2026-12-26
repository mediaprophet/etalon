#!/usr/bin/env python3
"""Etalon WESL & WebGPU Live Debug Studio Server (with Rust Prism Hot-Reload)."""

from __future__ import annotations

import argparse
import http.server
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_JSON = REPO_ROOT / "target" / "wesl_linked" / "studio_bundle.json"
EXPORTER_BIN = REPO_ROOT / "target" / "debug" / "examples" / "export_wesl_studio_bundle"


def rebuild_wesl_bundle() -> dict:
    if not EXPORTER_BIN.exists():
        cmd = [
            "cargo",
            "build",
            "--manifest-path",
            str(REPO_ROOT / "Cargo.toml"),
            "-p",
            "etalon-wgsl-forge",
            "--example",
            "export_wesl_studio_bundle",
        ]
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
    proc = subprocess.run(
        [str(EXPORTER_BIN)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr or proc.stdout}
    data = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
    return {"ok": True, "count": len(data), "shaders": data}


STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover" />
<title>Etalon WESL, WebGPU &amp; Mobile WebGL2 Shader Studio</title>
<style>
  :root {
    --bg: #070a11;
    --panel: rgba(11, 16, 27, 0.86);
    --border: rgba(88, 166, 255, 0.24);
    --accent: #38bdf8;
    --ok: #22c55e;
    --err: #ef4444;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    overflow: hidden;
    width: 100vw;
    height: 100vh;
    overscroll-behavior: none;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  #stage-wrap {
    position: relative;
    width: 100vw;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  canvas#gpu-canvas {
    width: 100vw;
    height: 100vh;
    display: block;
    cursor: grab;
    touch-action: none;
    -webkit-user-select: none;
    user-select: none;
  }
  canvas#gpu-canvas:active { cursor: grabbing; }
  .hud-bar {
    position: fixed;
    top: 14px;
    left: 16px;
    right: 332px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    z-index: 10;
    transition: opacity 0.2s ease;
  }
  .shader-pill {
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 7px 12px;
    border-radius: 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
    backdrop-filter: blur(12px);
    transition: all 0.15s ease;
  }
  .shader-pill:hover { border-color: var(--accent); }
  .shader-pill.active {
    background: rgba(56, 189, 248, 0.20);
    border-color: var(--accent);
    color: #fff;
    box-shadow: 0 0 16px rgba(56, 189, 248, 0.25);
  }
  .telemetry-badge {
    position: fixed;
    bottom: 14px;
    left: 16px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    backdrop-filter: blur(12px);
    z-index: 10;
    transition: opacity 0.2s ease;
  }
  .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ok);
    margin-right: 6px;
  }
  .dot.err { background: var(--err); }
  .debug-panel {
    position: fixed;
    top: 14px;
    right: 16px;
    width: 302px;
    max-height: calc(100vh - 28px);
    overflow-y: auto;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    backdrop-filter: blur(14px);
    z-index: 10;
    transition: opacity 0.2s ease;
  }
  .panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  }
  .panel-title { font-size: 12px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase; color: var(--accent); }
  .ctrl-row { margin-bottom: 9px; }
  .ctrl-label {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 3px;
  }
  .ctrl-val { color: var(--text); font-family: ui-monospace, monospace; }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  select, button.act-btn {
    width: 100%;
    background: rgba(15, 23, 42, 0.9);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 12px;
    cursor: pointer;
  }
  .btn-row { display: flex; gap: 6px; margin-top: 10px; }
  button.act-btn:hover { border-color: var(--accent); background: rgba(56, 189, 248, 0.14); }
  @media (max-width: 820px) {
    .hud-bar {
      top: 10px;
      left: 10px;
      right: 10px;
      flex-wrap: nowrap;
      overflow-x: auto;
      padding-bottom: 2px;
      scrollbar-width: none;
      -ms-overflow-style: none;
      -webkit-overflow-scrolling: touch;
    }
    .hud-bar::-webkit-scrollbar,
    .debug-panel::-webkit-scrollbar { display: none; }
    .shader-pill { font-size: 11px; padding: 6px 10px; }
    .debug-panel {
      top: auto;
      bottom: 68px;
      left: 10px;
      right: 10px;
      width: auto;
      max-height: 24vh;
      padding: 10px 12px;
      scrollbar-width: none;
      -ms-overflow-style: none;
    }
    .telemetry-badge {
      bottom: 8px;
      left: 10px;
      right: 10px;
      font-size: 10px;
      padding: 6px 10px;
      gap: 6px 10px;
      justify-content: space-between;
    }
  }
  body.clean-hud .hud-bar,
  body.clean-hud .debug-panel,
  body.clean-hud .telemetry-badge {
    opacity: 0;
    pointer-events: none;
  }
</style>
</head>
<body>
<div id="stage-wrap">
  <canvas id="gpu-canvas" width="960" height="540"></canvas>
</div>

<div class="hud-bar" id="shader-tabs"></div>

<div class="telemetry-badge" id="telemetry-bar">
  <span><span class="dot" id="val-dot"></span><span id="backend-txt">Initializing...</span></span>
  <span>Errors: <strong id="err-count">0</strong></span>
  <span>GPU Pass: <strong id="gpu-ms">--</strong> ms</span>
  <span>Eq.FPS: <strong id="fps-val">--</strong></span>
  <span>Reloads: <strong id="reload-count">0</strong></span>
  <span>Hash: <strong id="hash-short">wesl</strong></span>
  <span>Domain: <strong id="domain-txt">--</strong></span>
</div>

<div class="debug-panel">
  <div class="panel-header">
    <span class="panel-title">Artistic &amp; Anvil Uniforms</span>
    <span id="render-state-txt" style="font-size:10px;color:var(--ok);font-family:monospace;">READY</span>
  </div>

  <div class="ctrl-row">
    <div class="ctrl-label"><span>Tone Mapping Curve</span></div>
    <select id="u-tonemap">
      <option value="0" selected>AgX Punchy (Sobotka)</option>
      <option value="1">ACES Filmic (Stephen Hill)</option>
      <option value="2">Khronos PBR Neutral</option>
    </select>
  </div>

  <div class="ctrl-row">
    <div class="ctrl-label"><span>EMF Observer Standpoint</span></div>
    <select id="u-lens">
      <option value="0" selected>0: Photopic CIE 1931 (380-780nm)</option>
      <option value="1">1: Mesopic Purkinje Rod Shift (507nm)</option>
      <option value="2">2: Pollinator / Avian UV (350-540nm)</option>
      <option value="3">3: Multispectral NDVI + SWIR (1610nm)</option>
      <option value="4">4: LWIR Thermal Bolometer (8-14um)</option>
      <option value="5">5: Maxwell-Stokes Polarimeter (DoLP/AoLP)</option>
      <option value="6">6: Synth 4-Up Previs Conditioning AOVs</option>
      <option value="7">7: Schema 134 Epistemic Honesty Audit</option>
    </select>
  </div>

  <div class="ctrl-row">
    <div class="ctrl-label"><span>Exposure (EV)</span><span class="ctrl-val" id="v-exp">0.15</span></div>
    <input type="range" id="u-exp" min="-2.5" max="2.5" step="0.05" value="0.15" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>Oklab Contrast</span><span class="ctrl-val" id="v-con">1.08</span></div>
    <input type="range" id="u-con" min="0.70" max="1.45" step="0.02" value="1.08" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>Oklab Chroma</span><span class="ctrl-val" id="v-chr">1.12</span></div>
    <input type="range" id="u-chr" min="0.40" max="1.60" step="0.02" value="1.12" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>Sun / Key Elevation</span><span class="ctrl-val" id="v-sun">0.26</span></div>
    <input type="range" id="u-sun" min="0.04" max="1.20" step="0.02" value="0.26" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>Microfacet Roughness</span><span class="ctrl-val" id="v-rgh">0.22</span></div>
    <input type="range" id="u-rgh" min="0.05" max="0.85" step="0.01" value="0.22" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>SSS / Kerr Spin / Thermal</span><span class="ctrl-val" id="v-sss">0.78</span></div>
    <input type="range" id="u-sss" min="0.00" max="1.10" step="0.02" value="0.78" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>fBM Domain Warp</span><span class="ctrl-val" id="v-wrp">1.55</span></div>
    <input type="range" id="u-wrp" min="0.30" max="2.60" step="0.05" value="1.55" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>SDFB Section Cutaway</span><span class="ctrl-val" id="v-cut">0.15</span></div>
    <input type="range" id="u-cut" min="-0.90" max="0.90" step="0.02" value="0.15" />
  </div>
  <div class="ctrl-row">
    <div class="ctrl-label"><span>Triangular IGN Dither</span><span class="ctrl-val" id="v-dth">0.90</span></div>
    <input type="range" id="u-dth" min="0.00" max="2.00" step="0.05" value="0.90" />
  </div>

  <div class="btn-row">
    <button class="act-btn" id="btn-reload">Hot-Reload WESL</button>
    <button class="act-btn" id="btn-hud">Clean View (H)</button>
  </div>
  <div class="btn-row" style="margin-top:6px;">
    <button class="act-btn" id="btn-play">Live Animate: OFF</button>
  </div>
</div>

<script>
const PRESETS = {
  biosphere_ocean_sky:      { exp: 0.18, con: 1.08, chr: 1.14, sun: 0.22, az: 0.68, rgh: 0.18, sss: 0.85, wrp: 1.55, cut: 0.00, yaw: 0.12, pitch: 0.06, zoom: 1.0 },
  living_organic_pbr_sss:   { exp: 0.22, con: 1.10, chr: 1.16, sun: 0.52, az: 0.75, rgh: 0.20, sss: 0.88, wrp: 1.25, cut: 0.00, yaw: 0.45, pitch: 0.24, zoom: 1.05 },
  relativistic_kerr_cosmos: { exp: 0.28, con: 1.12, chr: 1.15, sun: 0.40, az: 0.50, rgh: 0.22, sss: 0.88, wrp: 1.45, cut: 0.00, yaw: 0.32, pitch: 0.22, zoom: 1.08 },
  quantum_holo_orbital:     { exp: 0.25, con: 1.10, chr: 1.18, sun: 0.45, az: 0.50, rgh: 0.16, sss: 0.75, wrp: 0.82, cut: 0.00, yaw: 0.55, pitch: 0.22, zoom: 1.05 },
  synth_story_previs_cad:   { exp: 0.20, con: 1.08, chr: 1.10, sun: 0.48, az: 0.70, rgh: 0.22, sss: 0.65, wrp: 1.00, cut: 0.18, yaw: 0.38, pitch: 0.20, zoom: 1.05 },
  studio_vector_grade_qc:   { exp: 0.08, con: 1.04, chr: 1.06, sun: 0.45, az: 0.50, rgh: 0.22, sss: 0.50, wrp: 1.00, cut: 0.00, yaw: 0.00, pitch: 0.00, zoom: 1.00 }
};

const urlParams = new URLSearchParams(window.location.search);
const isMobileProfile = urlParams.get('mobile') === '1'
  || window.innerWidth <= 820
  || /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent || '');
const forceWebGL2 = urlParams.get('webgl2') === '1' || isMobileProfile;

const metrics = {
  ready: false,
  backend: 'none',
  adapterInfo: '',
  mobileProfile: isMobileProfile,
  webgl2Caps: null,
  timestampQuerySupported: false,
  activeShader: '',
  shaderHash: '',
  validationErrors: 0,
  lastError: null,
  gpuFrameMs: 0.0,
  cpuFrameMs: 0.0,
  fps: 0.0,
  framesRendered: 0,
  hotReloadCount: 0
};
window.__ETALON_STUDIO_METRICS__ = metrics;

const state = {
  shaders: [],
  currentIndex: 0,
  yaw: 0.12,
  pitch: 0.06,
  zoom: 1.0,
  targetYaw: 0.12,
  targetPitch: 0.06,
  targetZoom: 1.0,
  velYaw: 0.0,
  velPitch: 0.0,
  velZoom: 0.0,
  sunAz: 0.68,
  fixedTime: urlParams.has('time') ? parseFloat(urlParams.get('time')) : 4.2,
  livePlay: urlParams.get('live') === '1',
  springSweep: urlParams.get('spring_sweep') === '1',
  temporalSampleIdx: 0,
  pendingFrames: 4,
  loopScheduled: false,
  startTime: performance.now()
};

function stepSpring1D(pos, vel, goal, omega, dt) {
  const w = Math.max(omega, 0.1);
  const dx = pos - goal;
  const c2 = vel + w * dx;
  const e = Math.exp(-w * Math.max(dt, 0.0));
  return {
    pos: goal + (dx + c2 * dt) * e,
    vel: (vel - c2 * w * dt) * e
  };
}

const canvas = document.getElementById('gpu-canvas');
function syncMobileCanvasSize() {
  if (urlParams.has('res')) return;
  if (!isMobileProfile) return;
  const rawDpr = window.devicePixelRatio || 1.0;
  const minDpr = window.innerWidth <= 500 ? 1.35 : 1.0;
  const dpr = Math.min(Math.max(rawDpr, minDpr), 1.45);
  const w = Math.max(320, Math.round(window.innerWidth * dpr));
  const h = Math.max(320, Math.round(window.innerHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}
if (urlParams.has('res')) {
  const parts = urlParams.get('res').split('x').map(Number);
  if (parts.length === 2 && parts[0] >= 240 && parts[1] >= 180) {
    canvas.width = parts[0];
    canvas.height = parts[1];
  }
} else if (isMobileProfile) {
  syncMobileCanvasSize();
  window.addEventListener('resize', () => { syncMobileCanvasSize(); scheduleRender(4); });
}

function scheduleRender(count = 4) {
  state.temporalSampleIdx = 0;
  state.pendingFrames = Math.max(state.pendingFrames, count);
  if (!state.loopScheduled && metrics.ready) {
    state.loopScheduled = true;
    document.getElementById('render-state-txt').textContent = 'RENDERING';
    requestAnimationFrame(renderLoop);
  }
}

const activePointers = new Map();
let lastPinchDist = 0;
canvas.addEventListener('pointerdown', (e) => {
  canvas.setPointerCapture(e.pointerId);
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
  }
});
function releasePointer(e) {
  activePointers.delete(e.pointerId);
  if (activePointers.size < 2) lastPinchDist = 0;
}
window.addEventListener('pointerup', releasePointer);
window.addEventListener('pointercancel', releasePointer);
window.addEventListener('pointermove', (e) => {
  if (!activePointers.has(e.pointerId)) return;
  const prev = activePointers.get(e.pointerId);
  const dx = e.clientX - prev.x;
  const dy = e.clientY - prev.y;
  activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (activePointers.size === 1) {
    state.targetYaw += dx * 0.007;
    state.targetPitch = Math.max(-0.85, Math.min(0.85, state.targetPitch + dy * 0.006));
    scheduleRender(4);
  } else if (activePointers.size === 2) {
    const pts = Array.from(activePointers.values());
    const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
    if (lastPinchDist > 4 && dist > 4) {
      const ratio = dist / lastPinchDist;
      state.targetZoom = Math.max(0.45, Math.min(2.60, state.targetZoom * ratio));
      scheduleRender(4);
    }
    lastPinchDist = dist;
  }
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  const factor = e.deltaY > 0 ? 0.94 : 1.06;
  state.targetZoom = Math.max(0.45, Math.min(2.60, state.targetZoom * factor));
  scheduleRender(4);
}, { passive: false });

function syncSliderLabels() {
  const map = [['u-exp','v-exp'],['u-con','v-con'],['u-chr','v-chr'],['u-sun','v-sun'],['u-rgh','v-rgh'],['u-sss','v-sss'],['u-wrp','v-wrp'],['u-cut','v-cut'],['u-dth','v-dth']];
  for (const [uid, vid] of map) {
    document.getElementById(vid).textContent = Number(document.getElementById(uid).value).toFixed(2);
  }
}
document.querySelectorAll('input[type=range]').forEach(el => {
  el.addEventListener('input', () => { syncSliderLabels(); scheduleRender(4); });
  el.addEventListener('change', () => { syncSliderLabels(); scheduleRender(4); });
});
document.getElementById('u-tonemap').addEventListener('change', () => scheduleRender(4));
document.getElementById('u-lens').addEventListener('change', () => scheduleRender(4));

function applyPreset(slug, overrides) {
  const p = Object.assign({}, PRESETS[slug] || {}, overrides || {});
  if (p.exp !== undefined) document.getElementById('u-exp').value = p.exp;
  if (p.con !== undefined) document.getElementById('u-con').value = p.con;
  if (p.chr !== undefined) document.getElementById('u-chr').value = p.chr;
  if (p.sun !== undefined) document.getElementById('u-sun').value = p.sun;
  if (p.rgh !== undefined) document.getElementById('u-rgh').value = p.rgh;
  if (p.sss !== undefined) document.getElementById('u-sss').value = p.sss;
  if (p.wrp !== undefined) document.getElementById('u-wrp').value = p.wrp;
  if (p.cut !== undefined) document.getElementById('u-cut').value = p.cut;
  if (p.tonemap !== undefined) document.getElementById('u-tonemap').value = String(p.tonemap);
  if (p.lens !== undefined) document.getElementById('u-lens').value = String(p.lens);
  if (p.yaw !== undefined) {
    state.targetYaw = p.yaw;
    state.yaw = state.springSweep ? (p.yaw - 0.28) : p.yaw;
    state.velYaw = 0.0;
  }
  if (p.pitch !== undefined) {
    state.targetPitch = p.pitch;
    state.pitch = state.springSweep ? (p.pitch + 0.14) : p.pitch;
    state.velPitch = 0.0;
  }
  if (p.zoom !== undefined) {
    state.targetZoom = p.zoom;
    state.zoom = state.springSweep ? (p.zoom * 1.18) : p.zoom;
    state.velZoom = 0.0;
  }
  if (p.az !== undefined) state.sunAz = p.az;
  if (p.fixedTime !== undefined) state.fixedTime = p.fixedTime;
  syncSliderLabels();
}

function packUniformBuffer(buf96, nowSec, dtSec) {
  const f32 = new Float32Array(buf96);
  const u32 = new Uint32Array(buf96);
  f32[0] = canvas.width;
  f32[1] = canvas.height;
  f32[2] = (!state.livePlay && state.fixedTime !== null) ? state.fixedTime : nowSec;
  f32[3] = dtSec;
  f32[4] = state.yaw;
  f32[5] = state.pitch;
  f32[6] = state.zoom;
  f32[7] = 0.0;
  f32[8] = parseFloat(document.getElementById('u-exp').value);
  f32[9] = parseFloat(document.getElementById('u-con').value);
  f32[10] = parseFloat(document.getElementById('u-chr').value);
  f32[11] = parseFloat(document.getElementById('u-dth').value);
  f32[12] = parseFloat(document.getElementById('u-sun').value);
  f32[13] = state.sunAz;
  f32[14] = parseFloat(document.getElementById('u-rgh').value);
  f32[15] = parseFloat(document.getElementById('u-sss').value);
  f32[16] = parseFloat(document.getElementById('u-wrp').value);
  f32[17] = 15.0;
  f32[18] = parseFloat(document.getElementById('u-cut').value);
  f32[19] = 0.0;
  u32[20] = parseInt(document.getElementById('u-tonemap').value, 10) || 0;
  u32[21] = parseInt(document.getElementById('u-lens').value, 10) || 0;
  u32[22] = state.temporalSampleIdx;
  u32[23] = 0;
}

let gpuCtx = null;
let glCtx = null;

async function initWebGPU() {
  if (forceWebGL2 || !navigator.gpu) return false;
  let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  let isFallback = false;
  if (!adapter) {
    adapter = await navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
    isFallback = true;
  }
  if (!adapter) return false;

  const hasTS = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({
    requiredFeatures: hasTS ? ['timestamp-query'] : []
  });

  device.addEventListener('uncapturederror', (ev) => {
    metrics.validationErrors += 1;
    metrics.lastError = ev.error ? ev.error.message : String(ev);
    console.error('GPUValidationError:', metrics.lastError);
  });

  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque' });

  const uniformBuffer = device.createBuffer({
    size: 96,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
  });

  const bgl = device.createBindGroupLayout({
    entries: [{
      binding: 0,
      visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
      buffer: { type: 'uniform' }
    }]
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const bindGroup = device.createBindGroup({
    layout: bgl,
    entries: [{ binding: 0, resource: { buffer: uniformBuffer } }]
  });

  let querySet = null, resolveBuf = null, readBuf = null;
  if (hasTS) {
    querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    resolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    readBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  const info = adapter.info || {};
  metrics.backend = isFallback ? 'WebGPU (Fallback Vulkan/SwiftShader)' : 'WebGPU (Hardware)';
  metrics.adapterInfo = [info.vendor, info.architecture, info.device].filter(Boolean).join(' ') || 'WebGPU Adapter';
  metrics.timestampQuerySupported = hasTS;

  gpuCtx = { device, context, format, uniformBuffer, pipelineLayout, bindGroup, pipelines: new Map(), querySet, resolveBuf, readBuf, queryPending: false };
  return true;
}

async function compileAllWebGPUPipelines() {
  if (!gpuCtx) return;
  gpuCtx.pipelines.clear();
  for (const s of state.shaders) {
    gpuCtx.device.pushErrorScope('validation');
    const wgslSrc = (isMobileProfile && s.mobile_wgsl) ? s.mobile_wgsl : s.wgsl;
    const mod = gpuCtx.device.createShaderModule({ label: s.slug, code: wgslSrc });
    const info = await mod.getCompilationInfo();
    for (const msg of info.messages) {
      if (msg.type === 'error') {
        metrics.validationErrors += 1;
        metrics.lastError = `${s.slug}: ${msg.message}`;
      }
    }
    const pipeline = await gpuCtx.device.createRenderPipelineAsync({
      label: `pipe_${s.slug}`,
      layout: gpuCtx.pipelineLayout,
      vertex: { module: mod, entryPoint: 'vs_main' },
      fragment: { module: mod, entryPoint: 'fs_main', targets: [{ format: gpuCtx.format }] },
      primitive: { topology: 'triangle-list' }
    });
    const scopeErr = await gpuCtx.device.popErrorScope();
    if (scopeErr) {
      metrics.validationErrors += 1;
      metrics.lastError = `${s.slug}: ${scopeErr.message}`;
      console.error('GPUValidationError:', metrics.lastError);
    }
    gpuCtx.pipelines.set(s.slug, pipeline);
  }
}

function initWebGL2Fallback() {
  const gl = canvas.getContext('webgl2', {
    antialias: false,
    preserveDrawingBuffer: true,
    powerPreference: isMobileProfile ? 'default' : 'high-performance'
  });
  if (!gl) return false;
  const extHalfFloat = !!gl.getExtension('EXT_color_buffer_half_float');
  const extFloat = !!gl.getExtension('EXT_color_buffer_float');
  const extFloatLinear = !!gl.getExtension('OES_texture_float_linear');
  const maxTexUnits = gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) || 16;
  const maxUboBytes = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) || 16384;
  const highpFmt = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT);
  const sink0Mode = (extFloat || extHalfFloat) ? 'FloatFBO' : 'RGBA8+IGN';
  const sink1Mode = (extFloat || extHalfFloat) ? 'RGBA16F_FBO' : 'Log2_RGBA8_FBO';
  metrics.webgl2Caps = {
    extColorBufferHalfFloat: extHalfFloat,
    extColorBufferFloat: extFloat,
    oesTextureFloatLinear: extFloatLinear,
    maxCombinedTextureUnits: maxTexUnits,
    maxUniformBlockSize: maxUboBytes,
    highpFloatBits: highpFmt ? highpFmt.precision : 23,
    sink0Mode,
    sink1Mode
  };
  metrics.adapterInfo = gl.getParameter(gl.RENDERER) || 'WebGL2 ES 3.00';
  const ubo = gl.createBuffer();
  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
  gl.bufferData(gl.UNIFORM_BUFFER, 96, gl.DYNAMIC_DRAW);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
  const vao = gl.createVertexArray();
  metrics.backend = isMobileProfile
    ? `WebGL2 Mobile ES 3.00 [${sink0Mode}]`
    : `WebGL2 (Prism GLSL ES 3.00 [${sink0Mode}])`;
  glCtx = { gl, ubo, vao, programs: new Map() };
  return true;
}

function compileAllWebGL2Programs() {
  if (!glCtx) return;
  const { gl } = glCtx;
  glCtx.programs.clear();
  for (const s of state.shaders) {
    const vs = gl.createShader(gl.VERTEX_SHADER);
    const vsSrc = s.glsl_es300_vs.replace('vec2(-gl_Position.y,', 'vec2(gl_Position.y,');
    gl.shaderSource(vs, vsSrc);
    gl.compileShader(vs);
    if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
      metrics.validationErrors += 1;
      metrics.lastError = `${s.slug} VS: ${gl.getShaderInfoLog(vs)}`;
    }
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    const fsSrc = (isMobileProfile && s.glsl_es300_mobile_fs)
      ? s.glsl_es300_mobile_fs
      : s.glsl_es300_fs;
    gl.shaderSource(fs, fsSrc);
    gl.compileShader(fs);
    if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
      metrics.validationErrors += 1;
      metrics.lastError = `${s.slug} FS: ${gl.getShaderInfoLog(fs)}`;
    }
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      metrics.validationErrors += 1;
      metrics.lastError = `${s.slug} Link: ${gl.getProgramInfoLog(prog)}`;
    }
    const numBlocks = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS) >= 0
      ? gl.getProgramParameter(prog, gl.ACTIVE_UNIFORM_BLOCKS) : 0;
    for (let b = 0; b < numBlocks; b++) {
      gl.uniformBlockBinding(prog, b, 0);
    }
    glCtx.programs.set(s.slug, prog);
  }
}

function buildTabs() {
  const bar = document.getElementById('shader-tabs');
  bar.innerHTML = '';
  let activeBtn = null;
  state.shaders.forEach((s, idx) => {
    const btn = document.createElement('button');
    btn.id = `tab-${s.slug}`;
    btn.className = 'shader-pill' + (idx === state.currentIndex ? ' active' : '');
    btn.textContent = `${idx + 1}. ${s.title}`;
    btn.onclick = () => window.etalonSelectShader(s.slug);
    bar.appendChild(btn);
    if (idx === state.currentIndex) activeBtn = btn;
  });
  if (isMobileProfile && activeBtn && activeBtn.scrollIntoView) {
    activeBtn.scrollIntoView({ block: 'nearest', inline: 'center' });
  }
}

window.etalonSelectShader = function(slugOrIdx, overrides) {
  let idx = typeof slugOrIdx === 'number'
    ? slugOrIdx
    : state.shaders.findIndex(s => s.slug === slugOrIdx || String(state.shaders.indexOf(s)) === String(slugOrIdx));
  if (idx < 0 || idx >= state.shaders.length) idx = 0;
  state.currentIndex = idx;
  const active = state.shaders[idx];
  metrics.activeShader = active.slug;
  metrics.shaderHash = active.source_hash.slice(0, 12);
  emaGpuPass = 0.0;
  document.getElementById('domain-txt').textContent = active.domain_ids;
  document.getElementById('hash-short').textContent = metrics.shaderHash;
  document.getElementById('u-lens').value = '0';
  applyPreset(active.slug, overrides);
  buildTabs();
  scheduleRender(2);
  return active.slug;
};

window.etalonSetHudVisible = function(visible) {
  document.body.classList.toggle('clean-hud', !visible);
  return !document.body.classList.contains('clean-hud');
};

window.etalonHotReload = async function() {
  document.getElementById('render-state-txt').textContent = 'RECOMPILING...';
  const res = await fetch('/api/reload', { method: 'POST' });
  const payload = await res.json();
  if (!payload.ok) {
    metrics.validationErrors += 1;
    metrics.lastError = payload.error;
    document.getElementById('render-state-txt').textContent = 'ERROR';
    return payload;
  }
  state.shaders = payload.shaders;
  if (gpuCtx) await compileAllWebGPUPipelines();
  if (glCtx) compileAllWebGL2Programs();
  metrics.hotReloadCount += 1;
  document.getElementById('reload-count').textContent = String(metrics.hotReloadCount);
  const currSlug = state.shaders[state.currentIndex]?.slug || state.shaders[0].slug;
  metrics.shaderHash = state.shaders[state.currentIndex]?.source_hash.slice(0, 12) || '';
  document.getElementById('hash-short').textContent = metrics.shaderHash;
  scheduleRender(2);
  return { ok: true, count: state.shaders.length, activeShader: currSlug, validationErrors: metrics.validationErrors };
};

document.getElementById('btn-reload').onclick = () => window.etalonHotReload();
document.getElementById('btn-hud').onclick = () => window.etalonSetHudVisible(document.body.classList.contains('clean-hud'));
document.getElementById('btn-play').onclick = () => {
  state.livePlay = !state.livePlay;
  document.getElementById('btn-play').textContent = state.livePlay ? 'Live Animate: ON' : 'Live Animate: OFF';
  if (state.livePlay) scheduleRender(2);
};
window.addEventListener('keydown', (e) => {
  if (e.key === 'h' || e.key === 'H') window.etalonSetHudVisible(document.body.classList.contains('clean-hud'));
  if (e.key === 'r' || e.key === 'R') window.etalonHotReload();
});

const rawUniforms = new ArrayBuffer(96);
let prevFrameT = performance.now();
let emaGpuPass = 0.0;

async function renderLoop(nowMs) {
  state.loopScheduled = false;
  const dtMs = Math.max(nowMs - prevFrameT, 0.1);
  prevFrameT = nowMs;
  const dtSpring = Math.min(Math.max(dtMs * 0.001, 0.016), 0.06);

  const sy = stepSpring1D(state.yaw, state.velYaw, state.targetYaw, 15.0, dtSpring);
  const sp = stepSpring1D(state.pitch, state.velPitch, state.targetPitch, 15.0, dtSpring);
  const sz = stepSpring1D(state.zoom, state.velZoom, state.targetZoom, 15.0, dtSpring);
  state.yaw = sy.pos; state.velYaw = sy.vel;
  state.pitch = sp.pos; state.velPitch = sp.vel;
  state.zoom = sz.pos; state.velZoom = sz.vel;
  const springMoving = Math.abs(state.yaw - state.targetYaw) > 4e-4
    || Math.abs(state.pitch - state.targetPitch) > 4e-4
    || Math.abs(state.zoom - state.targetZoom) > 4e-4;
  if (springMoving) {
    state.temporalSampleIdx = 0;
    state.pendingFrames = Math.max(state.pendingFrames, 4);
  }

  const active = state.shaders[state.currentIndex];
  if (active) {
    const sampleK = state.temporalSampleIdx;
    packUniformBuffer(rawUniforms, (nowMs - state.startTime) * 0.001, dtMs * 0.001);

    if (gpuCtx) {
      const pipe = gpuCtx.pipelines.get(active.slug);
      if (pipe) {
        const t0 = performance.now();
        gpuCtx.device.queue.writeBuffer(gpuCtx.uniformBuffer, 0, rawUniforms);
        const enc = gpuCtx.device.createCommandEncoder();
        const passDesc = {
          colorAttachments: [{
            view: gpuCtx.context.getCurrentTexture().createView(),
            clearValue: { r: 0.02, g: 0.03, b: 0.05, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store'
          }]
        };
        if (gpuCtx.querySet && !gpuCtx.queryPending) {
          passDesc.timestampWrites = {
            querySet: gpuCtx.querySet,
            beginningOfPassWriteIndex: 0,
            endOfPassWriteIndex: 1
          };
        }
        const pass = enc.beginRenderPass(passDesc);
        pass.setPipeline(pipe);
        pass.setBindGroup(0, gpuCtx.bindGroup);
        pass.draw(3, 1, 0, 0);
        pass.end();

        let doReadTS = false;
        if (gpuCtx.querySet && !gpuCtx.queryPending) {
          enc.resolveQuerySet(gpuCtx.querySet, 0, 2, gpuCtx.resolveBuf, 0);
          enc.copyBufferToBuffer(gpuCtx.resolveBuf, 0, gpuCtx.readBuf, 0, 16);
          gpuCtx.queryPending = true;
          doReadTS = true;
        }
        gpuCtx.device.queue.submit([enc.finish()]);
        const encodeMs = performance.now() - t0;

        if (doReadTS) {
          gpuCtx.readBuf.mapAsync(GPUMapMode.READ).then(() => {
            const ticks = new BigUint64Array(gpuCtx.readBuf.getMappedRange());
            const ns = Number(ticks[1] - ticks[0]);
            gpuCtx.readBuf.unmap();
            gpuCtx.queryPending = false;
            if (ns > 0 && ns < 5e8) {
              emaGpuPass = emaGpuPass === 0 ? (ns / 1e6) : (emaGpuPass * 0.7 + (ns / 1e6) * 0.3);
              metrics.gpuFrameMs = Number(emaGpuPass.toFixed(3));
              metrics.fps = Number((1000.0 / Math.max(metrics.gpuFrameMs, 0.2)).toFixed(1));
              document.getElementById('gpu-ms').textContent = metrics.gpuFrameMs.toFixed(2);
              document.getElementById('fps-val').textContent = metrics.fps.toFixed(0);
            }
          }).catch(() => { gpuCtx.queryPending = false; });
        } else if (!gpuCtx.querySet) {
          emaGpuPass = emaGpuPass === 0 ? encodeMs : (emaGpuPass * 0.7 + encodeMs * 0.3);
          metrics.gpuFrameMs = Number(emaGpuPass.toFixed(3));
          metrics.fps = Number((1000.0 / Math.max(metrics.gpuFrameMs, 0.2)).toFixed(1));
        }
      }
    } else if (glCtx) {
      const { gl } = glCtx;
      const prog = glCtx.programs.get(active.slug);
      if (prog) {
        const t0 = performance.now();
        gl.viewport(0, 0, canvas.width, canvas.height);
        if (!springMoving && !state.livePlay && sampleK > 0) {
          const alphaW = 1.0 / (sampleK + 1.0);
          gl.enable(gl.BLEND);
          gl.blendColor(alphaW, alphaW, alphaW, 1.0);
          gl.blendFunc(gl.CONSTANT_COLOR, gl.ONE_MINUS_CONSTANT_COLOR);
        } else {
          gl.disable(gl.BLEND);
        }
        gl.useProgram(prog);
        gl.bindBuffer(gl.UNIFORM_BUFFER, glCtx.ubo);
        gl.bufferSubData(gl.UNIFORM_BUFFER, 0, rawUniforms);
        gl.bindVertexArray(glCtx.vao);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.disable(gl.BLEND);
        gl.flush();
        const err = gl.getError();
        if (err !== gl.NO_ERROR) {
          metrics.validationErrors += 1;
          metrics.lastError = `WebGL2 error 0x${err.toString(16)}`;
        }
        const dt = performance.now() - t0;
        emaGpuPass = emaGpuPass === 0 ? dt : (emaGpuPass * 0.7 + dt * 0.3);
        metrics.gpuFrameMs = Number(emaGpuPass.toFixed(3));
        metrics.fps = Number((1000.0 / Math.max(metrics.gpuFrameMs, 0.2)).toFixed(1));
      }
    }
    if (!springMoving) {
      state.temporalSampleIdx = Math.min(sampleK + 1, 16);
    }
    metrics.temporalSamplesConverged = state.temporalSampleIdx;
    metrics.framesRendered += 1;
  }

  document.getElementById('backend-txt').textContent = metrics.backend;
  document.getElementById('err-count').textContent = String(metrics.validationErrors);
  document.getElementById('val-dot').classList.toggle('err', metrics.validationErrors > 0);
  document.getElementById('gpu-ms').textContent = metrics.gpuFrameMs.toFixed(2);
  document.getElementById('fps-val').textContent = metrics.fps.toFixed(0);

  if (!springMoving && state.pendingFrames > 0) state.pendingFrames -= 1;
  if (state.livePlay || springMoving || state.pendingFrames > 0) {
    state.loopScheduled = true;
    requestAnimationFrame(renderLoop);
  } else {
    document.getElementById('render-state-txt').textContent = 'SETTLED';
  }
}

(async function boot() {
  const res = await fetch('/api/bundle');
  const bundle = await res.json();
  state.shaders = bundle.shaders || [];
  const okGpu = await initWebGPU();
  if (okGpu) {
    await compileAllWebGPUPipelines();
  } else {
    initWebGL2Fallback();
    compileAllWebGL2Programs();
  }

  const initOverrides = {};
  if (urlParams.has('lens')) initOverrides.lens = parseInt(urlParams.get('lens'), 10);
  if (urlParams.has('tonemap')) initOverrides.tonemap = parseInt(urlParams.get('tonemap'), 10);
  if (urlParams.has('exp')) initOverrides.exp = parseFloat(urlParams.get('exp'));
  if (urlParams.has('cut')) initOverrides.cut = parseFloat(urlParams.get('cut'));
  if (urlParams.has('time')) initOverrides.fixedTime = parseFloat(urlParams.get('time'));
  if (urlParams.get('hud') === '0') window.etalonSetHudVisible(false);

  metrics.ready = true;
  window.etalonSelectShader(urlParams.get('shader') || 0, initOverrides);
})();
</script>
</body>
</html>
"""


class StudioHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, status: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.startswith("/api/webgl2-bundle"):
            if not BUNDLE_JSON.exists():
                res = rebuild_wesl_bundle()
                if not res["ok"]:
                    self._send_json(500, res)
                    return
            data = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
            webgl2_only = [
                {
                    "slug": s["slug"],
                    "title": s["title"],
                    "domain": s["domain"],
                    "source_hash": s.get("source_hash", ""),
                    "glsl_es300_vs": s["glsl_es300_vs"],
                    "glsl_es300_fs": s["glsl_es300_fs"],
                    "glsl_es300_mobile_fs": s.get("glsl_es300_mobile_fs", s["glsl_es300_fs"]),
                }
                for s in data
            ]
            self._send_json(
                200,
                {
                    "ok": True,
                    "profile": "WebGL2_GLSL_ES_300_Mobile_Ready",
                    "count": len(webgl2_only),
                    "shaders": webgl2_only,
                },
            )
            return

        if self.path.startswith("/api/bundle"):
            if not BUNDLE_JSON.exists():
                res = rebuild_wesl_bundle()
                self._send_json(200 if res["ok"] else 500, res)
                return
            data = json.loads(BUNDLE_JSON.read_text(encoding="utf-8"))
            self._send_json(200, {"ok": True, "count": len(data), "shaders": data})
            return

        raw = STUDIO_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        if self.path.startswith("/api/reload"):
            res = rebuild_wesl_bundle()
            self._send_json(200 if res["ok"] else 500, res)
            return
        self._send_json(404, {"ok": False, "error": "not found"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    init = rebuild_wesl_bundle()
    if not init["ok"]:
        raise SystemExit(f"Initial WESL build failed:\n{init['error']}")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler)
    print(f"Etalon WESL WebGPU Studio listening on http://localhost:{args.port} ({init['count']} shaders)")
    server.serve_forever()


if __name__ == "__main__":
    main()
