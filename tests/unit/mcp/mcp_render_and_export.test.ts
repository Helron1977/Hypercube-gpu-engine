import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { SessionManager } from '../../../mcp/SessionManager';
import { generateStandaloneHtml } from '../../../mcp/render_html';

const HEAT_SHADER = `
// @grid 16x16
// @ghosts 0
// @boundary all periodic
// @face u scalar pingpong
// @param alpha 0.2 [0.01, 0.24, 0.01]
// @param gain 1.0 0.5..2.0
// @rule init fn init_fn
// @rule step fn step_fn
@compute @workgroup_size(8, 8, 1)
fn init_fn(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    write_u(id.x, id.y, 1.0);
}
@compute @workgroup_size(8, 8, 1)
fn step_fn(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    write_u(id.x, id.y, read_u(id.x, id.y));
}
`;

describe('MCP Rendering: renderFrame (MCP App UI) & Standalone HTML Export (TDD)', () => {
    const sessions = new SessionManager();
    const tmpFiles: string[] = [];

    afterEach(() => {
        sessions.destroyAll();
        for (const f of tmpFiles.splice(0)) {
            try { fs.unlinkSync(f); } catch { /* ignore */ }
        }
    });

    it('generateStandaloneHtml produces self-contained HTML with sliders, verifier, disclaimer, and safe </script> escaping', () => {
        const html = generateStandaloneHtml({
            title: 'Thermal Bridge 2D',
            wgsl: HEAT_SHADER,
            face: 'u',
            colormap: 'heatmap',
            disclaimer: 'Modèle illustratif — non prédictif.',
            coreBundleCode: 'window.HypercubeGpuCore = { test: "</script>" };'
        });

        expect(html).toContain('<!DOCTYPE html>');
        expect(html).toContain('<canvas');
        expect(html).toContain('Thermal Bridge 2D');
        expect(html).toContain('Modèle illustratif — non prédictif.');
        expect(html).toContain('engine.verify');
        expect(html).toContain('data-param="alpha"');
        expect(html).toContain('data-param="gain"');
        // Must escape </script inside embedded bundle so HTML parser never breaks
        expect(html).not.toContain('test: "</script>"');
        expect(html).toContain('<\\/script>');
    });

    it('generateStandaloneHtml supports lightweight CDN/module URL mode without inlining the core bundle', () => {
        const html = generateStandaloneHtml({
            title: 'Light Heat',
            wgsl: HEAT_SHADER,
            face: 'u',
            coreImportUrl: './dist/hypercube-gpu-core.js'
        });
        expect(html).toContain('./dist/hypercube-gpu-core.js');
        expect(html.length).toBeLessThan(12_000);
    });

    it('SessionManager.renderFrame handles empty state ({} entrypoint), auto-selects latest session, downsamples large grids, and extracts 3D sliceZ', async () => {
        // Empty state (entrypoint launch with {})
        const empty = await sessions.renderFrame();
        expect(empty.empty).toBe(true);
        expect(empty.sessions).toEqual([]);

        // Active 3D session: auto-selects without engineId and extracts exact sliceZ
        const shader3D = `
            // @grid 8x6x4
            // @face u scalar pingpong
            // @param k 0.5 [0, 1, 0.1]
            // @rule step fn main
            @compute @workgroup_size(4, 4, 2)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x >= uniforms.nx || id.y >= uniforms.ny || id.z >= uniforms.nz) { return; }
                write_u(id.x, id.y, id.z, read_u(id.x, id.y, id.z));
            }
        `;
        const session = await sessions.spawn(shader3D);
        const vol = new Float32Array(8 * 6 * 4);
        for (let z = 0; z < 4; z++) {
            for (let y = 0; y < 6; y++) {
                for (let x = 0; x < 8; x++) {
                    vol[z * 48 + y * 8 + x] = z * 100 + y * 10 + x;
                }
            }
        }
        await sessions.writeFace(session.id, 'u', { values: Array.from(vol) });

        const frame = await sessions.renderFrame(undefined, { sliceZ: 2, colormap: 'heatmap' });
        expect(frame.empty).toBe(false);
        expect(frame.engineId).toBe(session.id);
        expect(frame.face).toBe('u');
        expect(frame.width).toBe(8);
        expect(frame.height).toBe(6);
        expect(frame.sliceZ).toBe(2);
        expect(frame.colormap).toBe('heatmap');
        expect(frame.paramsMeta.k).toEqual({ value: 0.5, min: 0, max: 1, step: 0.1 });

        const buf = Buffer.from(frame.data!, 'base64');
        const slice = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
        expect(slice.length).toBe(48);
        expect(slice[0]).toBe(200);   // (0, 0, z=2)
        expect(slice[47]).toBe(257);  // (7, 5, z=2)

        // Downsampling bound check on a larger grid (300x300 -> <= 128x128 when maxDim=128)
        const big = await sessions.spawn(HEAT_SHADER, { nx: 300, ny: 300, nz: 1 });
        const ds = await sessions.renderFrame(big.id, { maxDim: 128 });
        expect(ds.width).toBeLessThanOrEqual(128);
        expect(ds.height).toBeLessThanOrEqual(128);
        expect(Buffer.from(ds.data!, 'base64').byteLength).toBeLessThanOrEqual(128 * 128 * 4);
    });

    it('SessionManager.exportHtml writes standalone file to outputPath and returns compact metadata (or lightweight HTML without outputPath)', async () => {
        const session = await sessions.spawn(HEAT_SHADER);
        const outPath = path.join(os.tmpdir(), `hypercube_export_${Date.now()}.html`);
        tmpFiles.push(outPath);

        const resFile = await sessions.exportHtml(session.id, {
            title: 'Export Test',
            faceName: 'u',
            outputPath: outPath,
            disclaimer: 'Illustratif uniquement.'
        });
        expect(resFile.path).toBe(path.resolve(outPath));
        expect(resFile.standalone).toBe(true);
        expect(resFile.html).toBeUndefined();
        expect(fs.existsSync(outPath)).toBe(true);
        const written = fs.readFileSync(outPath, 'utf8');
        expect(written).toContain('Export Test');
        expect(written).toContain('Illustratif uniquement.');
        expect(written).toContain('HypercubeGpuCore');

        const resInline = await sessions.exportHtml(session.id, { title: 'Inline Light', faceName: 'u' });
        expect(resInline.standalone).toBe(false);
        expect(resInline.html).toBeDefined();
        expect(resInline.html!.length).toBeLessThan(12_000);
    });
});
