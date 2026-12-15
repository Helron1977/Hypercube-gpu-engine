import { DirectiveScanner } from '../src/compiler/DirectiveScanner.js';
import { HypercubeParameter } from '../src/infrastructure/types.js';

export interface ParamSliderMeta {
    value: number;
    min: number;
    max: number;
    step: number;
}

export interface StandaloneHtmlOptions {
    title: string;
    wgsl: string;
    face: string;
    colormap?: string;
    stepsPerFrame?: number;
    disclaimer?: string;
    coreBundleCode?: string;
    coreImportUrl?: string;
    initialParams?: Record<string, number>;
}

function escapeHtml(s: string): string {
    return s
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function safeInlineScript(js: string): string {
    return js.replace(/<\/script/gi, '<\\/script');
}

export function extractParamsMeta(
    rawParams: Record<string, HypercubeParameter>,
    currentValues?: Record<string, number>
): Record<string, ParamSliderMeta> {
    const out: Record<string, ParamSliderMeta> = {};
    for (const [k, raw] of Object.entries(rawParams || {})) {
        const isObj = typeof raw === 'object' && raw !== null && 'value' in raw;
        const baseVal = currentValues && currentValues[k] !== undefined
            ? currentValues[k]
            : (isObj ? raw.value : Number(raw));
        const val = Number.isFinite(baseVal) ? baseVal : 0;
        const absRef = Math.max(Math.abs(val), 1e-3);
        const min = isObj && raw.min !== undefined ? raw.min : (val >= 0 ? 0 : val * 2);
        const max = isObj && raw.max !== undefined ? raw.max : (val > 0 ? val * 2 : (val === 0 ? 1 : 0));
        const span = Math.max(max - min, absRef);
        const step = isObj && raw.step !== undefined ? raw.step : Number((span / 100).toPrecision(2));
        out[k] = { value: val, min, max, step: step > 0 ? step : 0.01 };
    }
    return out;
}

export function generateStandaloneHtml(options: StandaloneHtmlOptions): string {
    const report = new DirectiveScanner().scan(options.wgsl);
    const paramsMeta = extractParamsMeta(report.directives.params, options.initialParams);
    const faceNames = report.directives.faces.map(f => f.name);
    const primaryFace = options.face || faceNames[0] || 'u';
    const hasInit = report.directives.rules.some(r => r.name.toLowerCase() === 'init');
    const colormap = options.colormap || report.directives.colormap || 'default';
    const stepsPerFrame = Math.max(1, Math.trunc(options.stepsPerFrame ?? 2));
    const nz = report.directives.grid?.z || 1;

    const sliderHtml = Object.entries(paramsMeta).map(([name, m]) => `
        <label class="ctrl-row">
            <span class="ctrl-name">${escapeHtml(name)}</span>
            <input type="range" data-param="${escapeHtml(name)}" min="${m.min}" max="${m.max}" step="${m.step}" value="${m.value}">
            <span class="ctrl-val" data-val="${escapeHtml(name)}">${m.value}</span>
        </label>`).join('');

    const faceOpts = (faceNames.length > 0 ? faceNames : [primaryFace])
        .map(f => `<option value="${escapeHtml(f)}"${f === primaryFace ? ' selected' : ''}>${escapeHtml(f)}</option>`)
        .join('');

    const disclaimerBanner = options.disclaimer
        ? `<div class="disclaimer">${escapeHtml(options.disclaimer)}</div>`
        : '';

    const coreLoader = options.coreBundleCode
        ? `<script>${safeInlineScript(options.coreBundleCode)}</script>`
        : '';

    const coreImportLine = options.coreBundleCode
        ? `const { GpuCoreFactory } = window.HypercubeGpuCore;`
        : `const { GpuCoreFactory } = await import(${JSON.stringify(options.coreImportUrl || './dist/hypercube-gpu-core.js')});`;

    const configJson = safeInlineScript(JSON.stringify({
        title: options.title,
        wgsl: options.wgsl,
        face: primaryFace,
        colormap,
        stepsPerFrame,
        hasInit,
        nz,
        paramsMeta
    }));

    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>${escapeHtml(options.title)} — Hypercube WebGPU</title>
<style>
  :root { color-scheme: dark; --bg: #0f1117; --panel: #171b24; --border: #2a3142; --text: #e6edf3; --muted: #8b949e; --accent: #3b82f6; --ok: #22c55e; --bad: #ef4444; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); display: grid; grid-template-columns: 1fr 290px; min-height: 100vh; }
  main { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 16px; gap: 10px; }
  canvas { max-width: 100%; max-height: 78vh; width: auto; height: auto; border: 1px solid var(--border); border-radius: 6px; image-rendering: pixelated; background: #000; }
  aside { background: var(--panel); border-left: 1px solid var(--border); padding: 14px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .bar { display: flex; flex-wrap: wrap; gap: 6px; }
  button, select { background: #212634; color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .ctrl-row { display: grid; grid-template-columns: 76px 1fr 56px; align-items: center; gap: 6px; font-size: 12px; }
  .ctrl-name { color: var(--muted); overflow: hidden; text-overflow: ellipsis; }
  .ctrl-val { text-align: right; font-family: ui-monospace, monospace; font-size: 11px; }
  .status { font-family: ui-monospace, monospace; font-size: 11px; background: #0c0f16; border: 1px solid var(--border); border-radius: 5px; padding: 8px; white-space: pre-wrap; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #263044; }
  .badge.ok { background: rgba(34,197,94,0.18); color: var(--ok); }
  .badge.bad { background: rgba(239,68,68,0.18); color: var(--bad); }
  .disclaimer { font-size: 11px; color: #f59e0b; background: rgba(245,158,11,0.1); border: 1px solid rgba(245,158,11,0.35); border-radius: 5px; padding: 6px 8px; }
  @media (max-width: 760px) { body { grid-template-columns: 1fr; } aside { border-left: 0; border-top: 1px solid var(--border); } }
</style>
</head>
<body>
<main>
  <canvas id="cv"></canvas>
  <div id="hud" class="status">Initializing WebGPU...</div>
</main>
<aside>
  <h1>${escapeHtml(options.title)}</h1>
  ${disclaimerBanner}
  <div class="bar">
    <button id="btnPlay" class="primary">Pause</button>
    <button id="btnStep">+1</button>
    <button id="btnReset">Reset</button>
    <button id="btnVerify">Verify</button>
  </div>
  <div class="bar">
    <select id="selFace" title="Face">${faceOpts}</select>
    <select id="selSpf" title="Steps/frame">
      <option value="1">1 step/f</option>
      <option value="2"${stepsPerFrame === 2 ? ' selected' : ''}>2 steps/f</option>
      <option value="5"${stepsPerFrame === 5 ? ' selected' : ''}>5 steps/f</option>
      <option value="10"${stepsPerFrame === 10 ? ' selected' : ''}>10 steps/f</option>
    </select>
  </div>
  ${nz > 1 ? `<label class="ctrl-row"><span class="ctrl-name">sliceZ</span><input id="slZ" type="range" min="0" max="${nz - 1}" step="1" value="${Math.floor(nz / 2)}"><span class="ctrl-val" id="valZ">${Math.floor(nz / 2)}</span></label>` : ''}
  <div id="params">${sliderHtml || '<div style="font-size:12px;color:var(--muted)">No @param directives</div>'}</div>
  <div><span id="vBadge" class="badge">UNVERIFIED</span></div>
  <div id="vOut" class="status">Click Verify to check stability and conservation.</div>
</aside>
${coreLoader}
<script type="module">
const CFG = ${configJson};
const cv = document.getElementById('cv');
const hud = document.getElementById('hud');
const vBadge = document.getElementById('vBadge');
const vOut = document.getElementById('vOut');
const btnPlay = document.getElementById('btnPlay');
const selFace = document.getElementById('selFace');
const selSpf = document.getElementById('selSpf');
const slZ = document.getElementById('slZ');
const valZ = document.getElementById('valZ');

if (!navigator.gpu) {
  hud.textContent = 'WebGPU is not supported in this browser.';
  throw new Error('WebGPU unsupported');
}

${coreImportLine}
const initParams = {};
for (const [k, m] of Object.entries(CFG.paramsMeta)) initParams[k] = m.value;
const engine = await GpuCoreFactory.build(CFG.title.replace(/[^a-zA-Z0-9_]/g, '_') || 'HypercubeSim', CFG.wgsl, { params: initParams });
const dims = engine.vGrid.dimensions;
cv.width = dims.nx;
cv.height = dims.ny;
if (CFG.hasInit) await engine.initialize('init');

let running = true;
let activeFace = CFG.face;
let stepsPerFrame = Number(selSpf.value) || CFG.stepsPerFrame;
let sliceZ = slZ ? Number(slZ.value) : 0;
let busy = false;
let lastT = performance.now();
let fps = 0;

btnPlay.onclick = () => { running = !running; btnPlay.textContent = running ? 'Pause' : 'Play'; };
document.getElementById('btnStep').onclick = async () => { if (busy) return; busy = true; await engine.step(1); await draw(); busy = false; };
document.getElementById('btnReset').onclick = async () => {
  if (busy) return; busy = true;
  if (CFG.hasInit) await engine.initialize('init');
  await draw(); busy = false;
};
document.getElementById('btnVerify').onclick = async () => {
  if (busy) return; busy = true;
  try {
    const res = await engine.verify({ face: activeFace, steps: 20, checkEvery: 5 });
    vBadge.textContent = res.stable ? 'STABLE' : res.reason.toUpperCase();
    vBadge.className = 'badge ' + (res.stable ? 'ok' : 'bad');
    vOut.textContent = JSON.stringify({ stable: res.stable, reason: res.reason, explodedAtTick: res.explodedAtTick, stats: res.stats, conservation: res.conservation }, null, 2);
  } catch (e) {
    vBadge.textContent = 'ERROR';
    vBadge.className = 'badge bad';
    vOut.textContent = e.message || String(e);
  }
  busy = false;
};
selFace.onchange = () => { activeFace = selFace.value; };
selSpf.onchange = () => { stepsPerFrame = Math.max(1, Number(selSpf.value)); };
if (slZ) slZ.oninput = () => { sliceZ = Number(slZ.value); valZ.textContent = String(sliceZ); };

for (const input of document.querySelectorAll('input[data-param]')) {
  input.addEventListener('input', () => {
    const name = input.getAttribute('data-param');
    const v = Number(input.value);
    engine.params.set(name, v);
    const out = document.querySelector('[data-val="' + name + '"]');
    if (out) out.textContent = String(v);
  });
}

async function draw() {
  const enc = engine.dispatcher.device.createCommandEncoder();
  await engine.dispatcher.rasterize(activeFace, enc, { sliceZ });
  await engine.dispatcher.render(cv, enc);
  engine.dispatcher.device.queue.submit([enc.finish()]);
}

async function frame(now) {
  if (running && !busy) {
    busy = true;
    const dt = Math.max(0.1, now - lastT);
    lastT = now;
    fps = fps ? fps * 0.85 + (1000 / dt) * 0.15 : 1000 / dt;
    await engine.step(stepsPerFrame);
    await draw();
    hud.textContent = 'grid ' + dims.nx + 'x' + dims.ny + (dims.nz > 1 ? 'x' + dims.nz : '') + ' | tick ' + engine.parityManager.currentTick + ' | ' + fps.toFixed(1) + ' FPS | batched=' + engine.canBatch;
    busy = false;
  }
  requestAnimationFrame(frame);
}
await draw();
requestAnimationFrame(frame);
</script>
</body>
</html>`;
}
