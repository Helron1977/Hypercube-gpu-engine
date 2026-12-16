import * as esbuild from 'esbuild';
import * as fs from 'node:fs';
import * as path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const distDir = path.join(root, 'dist');
fs.mkdirSync(distDir, { recursive: true });

// 1. Bundle MCP App Viewer (mcp/viewer_app.ts + @modelcontextprotocol/ext-apps) into a single self-contained CSP-safe HTML
const viewerBuild = await esbuild.build({
    entryPoints: [path.join(root, 'mcp', 'viewer_app.ts')],
    bundle: true,
    platform: 'browser',
    format: 'iife',
    minify: true,
    write: false
});
const viewerJs = viewerBuild.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');

const viewerHtml = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hypercube GPU Viewer</title>
<style>
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 10px;
    background: var(--color-background-primary, #0f1117);
    color: var(--color-text-primary, #e6edf3);
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    font-size: 12px;
  }
  .shell { display: grid; grid-template-columns: minmax(220px, 1fr) 230px; gap: 10px; align-items: start; }
  .stage { display: flex; flex-direction: column; gap: 6px; align-items: center; }
  canvas { width: 100%; max-height: 480px; object-fit: contain; image-rendering: pixelated; border: 1px solid var(--color-border-primary, #2a3142); border-radius: 6px; background: #000; }
  .panel { background: var(--color-background-secondary, #171b24); border: 1px solid var(--color-border-primary, #2a3142); border-radius: 6px; padding: 10px; display: flex; flex-direction: column; gap: 8px; }
  .row { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
  button, select {
    background: var(--color-background-tertiary, #212634);
    color: var(--color-text-primary, #e6edf3);
    border: 1px solid var(--color-border-primary, #2a3142);
    border-radius: 4px; padding: 4px 8px; font-size: 11px; cursor: pointer;
  }
  button.primary { background: #3b82f6; border-color: #3b82f6; color: #fff; }
  .ctrl-row { display: grid; grid-template-columns: 64px 1fr 48px; align-items: center; gap: 5px; font-size: 11px; }
  .ctrl-name { color: var(--color-text-secondary, #8b949e); overflow: hidden; text-overflow: ellipsis; }
  .ctrl-val { text-align: right; font-family: ui-monospace, monospace; font-size: 11px; }
  .mono { font-family: ui-monospace, monospace; font-size: 11px; color: var(--color-text-secondary, #9ba3b4); width: 100%; display: flex; justify-content: space-between; gap: 8px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 600; background: #263044; }
  .badge.ok { background: rgba(34,197,94,0.18); color: #22c55e; }
  .badge.bad { background: rgba(239,68,68,0.18); color: #ef4444; }
  #emptyBox { padding: 18px; text-align: center; color: var(--color-text-secondary, #8b949e); border: 1px dashed var(--color-border-primary, #2a3142); border-radius: 6px; width: 100%; }
  @media (max-width: 580px) { .shell { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="shell">
  <div class="stage">
    <div id="emptyBox" style="display:none"></div>
    <canvas id="cv"></canvas>
    <div class="mono"><span id="metaLine">Waiting for data...</span><span id="probeLine"></span></div>
  </div>
  <div class="panel">
    <div class="row">
      <button id="btnPlay" class="primary">Play</button>
      <button id="btnStep1">+1</button>
      <button id="btnStep10">+10</button>
      <button id="btnReset">Reset</button>
      <button id="btnVerify">Verify</button>
    </div>
    <div class="row">
      <select id="selFace" title="Face"></select>
      <select id="selMap" title="Colormap">
        <option value="default">default</option>
        <option value="heatmap">heatmap</option>
        <option value="grayscale">grayscale</option>
        <option value="binary">binary</option>
      </select>
      <select id="selSteps" title="Steps per frame">
        <option value="1">1/f</option>
        <option value="4" selected>4/f</option>
        <option value="10">10/f</option>
        <option value="25">25/f</option>
      </select>
    </div>
    <label class="row" style="font-size:11px;color:var(--color-text-secondary,#8b949e)">
      <input id="chkAuto" type="checkbox" checked> Auto min/max
      <span id="badge" class="badge" style="margin-left:auto">READY</span>
    </label>
    <label id="zWrap" class="ctrl-row" style="display:none">
      <span class="ctrl-name">sliceZ</span>
      <input id="slZ" type="range" min="0" max="0" step="1" value="0">
      <span id="valZ" class="ctrl-val">0</span>
    </label>
    <div id="paramsBox"></div>
  </div>
</div>
<script>${viewerJs}</script>
</body>
</html>`;

// 2. Bundle MCP Server (mcp/mcp_server.ts) with embedded viewer HTML (no duplicate dist/viewer.html file)
const oldViewer = path.join(distDir, 'viewer.html');
if (fs.existsSync(oldViewer)) fs.unlinkSync(oldViewer);

const mcpOutfile = path.join(distDir, 'mcp_bundle.min.mjs');
await esbuild.build({
    entryPoints: [path.join(root, 'mcp', 'mcp_server.ts')],
    bundle: true,
    platform: 'node',
    format: 'esm',
    outfile: mcpOutfile,
    banner: { js: '#!/usr/bin/env node' },
    external: ['@webgpu/types', 'webgpu'],
    define: {
        'process.env.NODE_ENV': '"production"',
        '__HYPERCUBE_VIEWER_HTML__': JSON.stringify(viewerHtml)
    },
    minifyWhitespace: true,
    minifySyntax: true
});
try { fs.chmodSync(mcpOutfile, 0o755); } catch { /* Windows ignores POSIX mode bits */ }

console.log(`Built dist/mcp_bundle.min.mjs (embedded MCP App viewer HTML: ${(Buffer.byteLength(viewerHtml) / 1024).toFixed(1)} kB)`);
