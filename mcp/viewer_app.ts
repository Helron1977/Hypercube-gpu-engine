import {
    App,
    applyDocumentTheme,
    applyHostStyleVariables
} from '@modelcontextprotocol/ext-apps/app-with-deps';

interface ParamSliderMeta {
    value: number;
    min: number;
    max: number;
    step: number;
}

interface RenderFramePayload {
    empty?: boolean;
    engineId?: string;
    face?: string;
    faces?: string[];
    component?: number;
    sliceZ?: number;
    dimensions?: { nx: number; ny: number; nz: number };
    width?: number;
    height?: number;
    stride?: number;
    tick?: number;
    batched?: boolean;
    storageMode?: string;
    colormap?: string;
    stats?: { min: number; max: number; avg: number; maxAbs: number; hasNaN: boolean; hasInf: boolean; count: number };
    params?: Record<string, number>;
    paramsMeta?: Record<string, ParamSliderMeta>;
    hasInit?: boolean;
    data?: string;
    sessions?: Array<{ id: string; name: string; tick: number }>;
    verify?: { stable: boolean; reason: string; explodedAtTick?: number; conservation?: { relDrift: number } };
}

const app = new App({ name: 'Hypercube Viewer', version: '8.0.0' }, {});

let state: RenderFramePayload = { empty: true, sessions: [] };
let decodedField: Float32Array | null = null;
let playing = false;
let inFlight = false;
let autoRange = true;
let stepsPerTick = 4;

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function decodeBase64F32(b64: string): Float32Array {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
}

function colorize(t: number, map: string): [number, number, number] {
    const v = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
    if (map === 'heatmap' || map === 'inferno') {
        return [
            Math.round(Math.min(1, v * 2.0) * 255),
            Math.round(Math.max(0, Math.min(1, v * 2.0 - 0.5)) * 255),
            Math.round(Math.max(0, Math.min(1, v * 2.0 - 1.2)) * 255)
        ];
    }
    if (map === 'binary' || map === 'threshold') {
        return v > 0.1 ? [0, 255, 102] : [5, 13, 26];
    }
    if (map === 'grayscale' || map === 'mono') {
        const g = Math.round(v * 255);
        return [g, g, g];
    }
    // default cyan/viridis-like high-contrast ramp
    const r = Math.round(Math.min(1, Math.max(0, 1.5 * v - 0.45)) * 255);
    const g = Math.round(Math.sin(v * Math.PI * 0.9) * 230);
    const b = Math.round((0.18 + 0.82 * Math.sin((1 - v * 0.7) * Math.PI * 0.5)) * 255);
    return [r, g, b];
}

function drawCanvas(): void {
    const cv = $<HTMLCanvasElement>('cv');
    const emptyBox = $('emptyBox');
    if (state.empty || !state.data || !state.width || !state.height) {
        cv.style.display = 'none';
        emptyBox.style.display = 'block';
        const list = state.sessions || [];
        emptyBox.innerHTML = list.length === 0
            ? 'No active Hypercube session. Run <code>hypercube_spawn</code> to start a simulation.'
            : 'Select a session: ' + list.map(s => `<button class="sess-btn" data-id="${s.id}">${s.name} (tick ${s.tick})</button>`).join(' ');
        emptyBox.querySelectorAll('.sess-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const id = btn.getAttribute('data-id');
                if (id) void requestFrame({ engineId: id });
            });
        });
        return;
    }

    emptyBox.style.display = 'none';
    cv.style.display = 'block';
    const w = state.width, h = state.height;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    const ctx = cv.getContext('2d');
    if (!ctx) return;

    decodedField = decodeBase64F32(state.data);
    const img = ctx.createImageData(w, h);
    const px = img.data;
    const min = autoRange ? (state.stats?.min ?? 0) : 0;
    const max = autoRange ? (state.stats?.max ?? 1) : 1;
    const inv = max > min ? 1 / (max - min) : 0;
    const cmap = state.colormap || 'default';

    for (let i = 0; i < w * h; i++) {
        const v = decodedField[i];
        const o = i * 4;
        if (!Number.isFinite(v)) {
            px[o] = 255; px[o + 1] = 0; px[o + 2] = 255; px[o + 3] = 255;
            continue;
        }
        const t = inv > 0 ? (v - min) * inv : 0.5;
        const [r, g, b] = colorize(t, cmap);
        px[o] = r; px[o + 1] = g; px[o + 2] = b; px[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
}

function renderControls(): void {
    const meta = $('metaLine');
    if (state.empty) {
        meta.textContent = 'Idle';
        return;
    }
    const d = state.dimensions!;
    const st = state.stats!;
    const dimTxt = `${d.nx}x${d.ny}${d.nz > 1 ? `x${d.nz}` : ''}`;
    meta.textContent = `${dimTxt} | tick ${state.tick} | min=${st.min.toPrecision(4)} max=${st.max.toPrecision(4)} avg=${st.avg.toPrecision(4)}${st.hasNaN ? ' | NaN!' : ''}`;

    const badge = $('badge');
    if (st.hasNaN || st.hasInf) {
        badge.textContent = st.hasNaN ? 'NaN' : 'INF';
        badge.className = 'badge bad';
    } else if (state.verify) {
        badge.textContent = state.verify.stable
            ? `OK (drift=${state.verify.conservation ? state.verify.conservation.relDrift.toExponential(1) : 'n/a'})`
            : `${state.verify.reason.toUpperCase()} @t=${state.verify.explodedAtTick ?? '?'}`;
        badge.className = 'badge ' + (state.verify.stable ? 'ok' : 'bad');
    } else {
        badge.textContent = state.batched ? 'BATCHED' : 'TICK';
        badge.className = 'badge ok';
    }

    // Face selector
    const selFace = $<HTMLSelectElement>('selFace');
    const faces = state.faces || [];
    if (selFace.options.length !== faces.length) {
        selFace.innerHTML = faces.map(f => `<option value="${f}">${f}</option>`).join('');
    }
    if (state.face) selFace.value = state.face;

    const selMap = $<HTMLSelectElement>('selMap');
    if (state.colormap) selMap.value = state.colormap;

    // 3D sliceZ control
    const zWrap = $('zWrap');
    if ((d.nz || 1) > 1) {
        zWrap.style.display = 'grid';
        const slZ = $<HTMLInputElement>('slZ');
        slZ.max = String(d.nz - 1);
        slZ.value = String(state.sliceZ ?? 0);
        $('valZ').textContent = slZ.value;
    } else {
        zWrap.style.display = 'none';
    }

    // Dynamic @param sliders (only rebuild if keys changed)
    const pWrap = $('paramsBox');
    const pMeta = state.paramsMeta || {};
    const keys = Object.keys(pMeta);
    const sig = keys.join(',');
    if (pWrap.getAttribute('data-keys') !== sig) {
        pWrap.setAttribute('data-keys', sig);
        pWrap.innerHTML = keys.map(k => {
            const m = pMeta[k];
            return `<label class="ctrl-row"><span class="ctrl-name">${k}</span><input type="range" data-param="${k}" min="${m.min}" max="${m.max}" step="${m.step}" value="${m.value}"><span class="ctrl-val" data-val="${k}">${m.value}</span></label>`;
        }).join('');
        pWrap.querySelectorAll<HTMLInputElement>('input[data-param]').forEach(inp => {
            inp.addEventListener('change', () => {
                const name = inp.getAttribute('data-param')!;
                const v = Number(inp.value);
                const out = pWrap.querySelector(`[data-val="${name}"]`);
                if (out) out.textContent = String(v);
                void requestFrame({ params: { [name]: v } });
            });
            inp.addEventListener('input', () => {
                const name = inp.getAttribute('data-param')!;
                const out = pWrap.querySelector(`[data-val="${name}"]`);
                if (out) out.textContent = inp.value;
            });
        });
    } else {
        for (const k of keys) {
            const cur = state.params?.[k];
            if (cur === undefined) continue;
            const out = pWrap.querySelector(`[data-val="${k}"]`);
            if (out) out.textContent = String(Number(cur.toPrecision(4)));
        }
    }
}

function applyPayload(payload: RenderFramePayload | undefined): void {
    if (!payload) return;
    state = payload;
    drawCanvas();
    renderControls();
}

async function requestFrame(extra: Record<string, unknown> = {}): Promise<void> {
    if (inFlight) return;
    inFlight = true;
    try {
        const args: Record<string, unknown> = {
            engineId: (extra.engineId as string | undefined) ?? state.engineId,
            faceName: (extra.faceName as string | undefined) ?? state.face,
            colormap: (extra.colormap as string | undefined) ?? state.colormap,
            sliceZ: (extra.sliceZ as number | undefined) ?? state.sliceZ,
            ...extra
        };
        const res: any = await app.callServerTool({ name: 'hypercube_render_frame', arguments: args });
        if (res?.structuredContent) {
            applyPayload(res.structuredContent as RenderFramePayload);
        }
    } catch (e: any) {
        playing = false;
        $('btnPlay').textContent = 'Play';
        $('metaLine').textContent = `Error: ${e?.message || String(e)}`;
    } finally {
        inFlight = false;
    }
}

async function playLoop(): Promise<void> {
    while (playing) {
        await requestFrame({ steps: stepsPerTick });
        if (state.stats?.hasNaN || state.stats?.hasInf) {
            playing = false;
            $('btnPlay').textContent = 'Play';
            break;
        }
        await new Promise(r => setTimeout(r, 40));
    }
}

function bindEvents(): void {
    $('btnPlay').addEventListener('click', () => {
        playing = !playing;
        $('btnPlay').textContent = playing ? 'Pause' : 'Play';
        if (playing) void playLoop();
    });
    $('btnStep1').addEventListener('click', () => void requestFrame({ steps: 1 }));
    $('btnStep10').addEventListener('click', () => void requestFrame({ steps: 10 }));
    $('btnReset').addEventListener('click', () => void requestFrame({ initRule: 'init' }));
    $('btnVerify').addEventListener('click', () => void requestFrame({ verify: true }));
    $('selFace').addEventListener('change', (e) => void requestFrame({ faceName: (e.target as HTMLSelectElement).value }));
    $('selMap').addEventListener('change', (e) => {
        state.colormap = (e.target as HTMLSelectElement).value;
        drawCanvas();
    });
    $('selSteps').addEventListener('change', (e) => {
        stepsPerTick = Math.max(1, Number((e.target as HTMLSelectElement).value));
    });
    $('chkAuto').addEventListener('change', (e) => {
        autoRange = (e.target as HTMLInputElement).checked;
        drawCanvas();
    });
    $('slZ').addEventListener('change', (e) => {
        const z = Number((e.target as HTMLInputElement).value);
        $('valZ').textContent = String(z);
        void requestFrame({ sliceZ: z });
    });

    const cv = $<HTMLCanvasElement>('cv');
    cv.addEventListener('mousemove', (e) => {
        if (!decodedField || !state.width || !state.height) return;
        const rect = cv.getBoundingClientRect();
        const px = Math.max(0, Math.min(state.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * state.width)));
        const py = Math.max(0, Math.min(state.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * state.height)));
        const val = decodedField[py * state.width + px];
        const s = state.stride || 1;
        $('probeLine').textContent = `(${px * s}, ${py * s}${state.dimensions && state.dimensions.nz > 1 ? `, ${state.sliceZ ?? 0}` : ''}) = ${Number.isFinite(val) ? val.toPrecision(5) : String(val)}`;
    });
}

// Register MCP App handlers BEFORE connect()
app.ontoolinput = () => {
    $('metaLine').textContent = 'Loading simulation frame...';
};
app.ontoolresult = (result: any) => {
    if (result?.structuredContent) {
        applyPayload(result.structuredContent as RenderFramePayload);
    }
};
app.onhostcontextchanged = (ctx: any) => {
    if (ctx?.theme) applyDocumentTheme(ctx.theme);
    if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

bindEvents();
void app.connect().then(() => {
    const ctx: any = app.getHostContext();
    if (ctx?.theme) applyDocumentTheme(ctx.theme);
    if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
});
