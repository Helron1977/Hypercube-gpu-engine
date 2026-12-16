import { EngineFace, EngineGlobal, HypercubeParameter } from '../infrastructure/types';

export interface TileDirective { face: string; halo: number; }

export interface ShaderReport {
    usesAtomics: boolean;
    usesGlobals: boolean;
    usedFaces: Set<string>;
    usedGlobals: Set<string>;
    usedVec4Faces: Set<string>;
    usedInlineBcFaces: Set<string>;
    usedParityFaces: Set<string>;
    directives: {
        faces: EngineFace[];
        globals: EngineGlobal[];
        params: Record<string, HypercubeParameter>;
        grid: { x: number; y: number; z: number };
        chunks: { x: number; y: number; z: number };
        boundaries: any;
        ghosts: number;
        rules: { name: string; entryPoint: string }[];
        tiles: TileDirective[];
        colormap?: string;
    };
    errors: string[];
}

const FACE_MODS = new Set(['sync', 'synced', 'pingpong', 'triple']);
const FACE_TYPES: Record<string, string> = {
    scalar: 'scalar', f16: 'f16x2', f16x2: 'f16x2', f16x4: 'f16x4',
    vec2: 'vec2', vec3: 'vec3', vec4: 'vec4', vector: 'vector',
    tensor: 'tensor', tensor3d: 'tensor3D', field: 'field',
    atomic_i32: 'atomic_i32', atomic_f32: 'atomic_f32', f32: 'f32', i32: 'i32', u32: 'u32'
};
const VALID_SIDES = new Set(['all', 'left', 'right', 'top', 'bottom', 'front', 'back']);
const VALID_ROLES = new Set(['joint', 'wall', 'periodic', 'absorbing', 'clamped', 'dirichlet', 'neumann', 'symmetry', 'inflow', 'outflow', 'moving_wall']);
const NUM_RE = '[+-]?\\d*\\.?\\d+(?:[eE][+-]?\\d+)?';

export class DirectiveScanner {
    public scan(source: string): ShaderReport {
        const report: ShaderReport = {
            usesAtomics: false, usesGlobals: false,
            usedFaces: new Set(), usedGlobals: new Set(),
            usedVec4Faces: new Set(), usedInlineBcFaces: new Set(), usedParityFaces: new Set(),
            directives: { faces: [], globals: [], params: {}, grid: { x: 1, y: 1, z: 1 }, chunks: { x: 1, y: 1, z: 1 }, boundaries: {}, ghosts: 0, rules: [], tiles: [] },
            errors: []
        };
        if (!source || !source.trim()) return report;

        const masked = this.maskBlockCommentsAndStrings(source);
        for (const line of masked.split('\n')) {
            const m = line.match(/^\s*\/\/\s*@(.*)$/);
            if (!m) continue;
            const content = m[1].trim();
            if (!content) continue;
            const parts = content.split(/\s+/);
            const cmd = parts[0].toLowerCase();

            if (cmd === 'face' && parts.length >= 2) {
                let type = 'scalar', modIdx = 2;
                const cand = parts[2]?.toLowerCase();
                if (parts.length >= 3 && !FACE_MODS.has(cand) && !/^(?:slots|comp)=\d+$/.test(cand)) {
                    type = FACE_TYPES[cand] || cand;
                    modIdx = 3;
                }
                const mods = parts.slice(modIdx).map(s => s.toLowerCase());
                let numSlots: number | undefined;
                let numComponents: number | undefined;
                if (mods.includes('triple')) numSlots = 3;
                for (const mod of mods) {
                    const sm = mod.match(/^slots=(\d+)$/);
                    if (sm) numSlots = Math.max(1, parseInt(sm[1], 10));
                    const cm = mod.match(/^comp=(\d+)$/);
                    if (cm) numComponents = Math.max(1, parseInt(cm[1], 10));
                }
                const isPP = mods.includes('pingpong') || mods.includes('sync') || mods.includes('synced') || (numSlots !== undefined && numSlots > 1);
                report.directives.faces.push({
                    name: parts[1], type: type as any, isSynchronized: isPP, isPingPong: isPP,
                    ...(numSlots ? { numSlots } : {}),
                    ...(numComponents ? { numComponents } : {})
                });
            } else if (cmd === 'global' && parts.length >= 3) {
                const count = parts[3] ? parseInt(parts[3], 10) : 1;
                report.directives.globals.push({ name: parts[1], type: parts[2].toLowerCase() as any, count: Number.isNaN(count) ? 1 : count });
            } else if (cmd === 'param') {
                this.parseParam(content, report);
            } else if (cmd === 'colormap') {
                report.directives.colormap = parts[1] || 'default';
            } else if (cmd === 'grid' || cmd === 'chunks') {
                const gm = content.match(/(\d+)\s*x\s*(\d+)(?:\s*x\s*(\d+))?/i);
                if (gm) report.directives[cmd] = { x: +gm[1], y: +gm[2], z: +(gm[3] || 1) };
                else report.errors.push(`Invalid @${cmd} directive '${line.trim()}'. Expected '// @${cmd} NxM' or '// @${cmd} NxMxP'.`);
            } else if (cmd === 'rule') {
                if (parts.length >= 4 && parts[2].toLowerCase() === 'fn') {
                    report.directives.rules.push({ name: parts[1], entryPoint: parts[3] });
                } else {
                    report.errors.push(`Invalid @rule directive '${line.trim()}'. Expected '// @rule <name> fn <entryPoint>'.`);
                }
            } else if (cmd === 'tile' && parts.length >= 2) {
                const h = parts[2] ? parseInt(parts[2], 10) : 1;
                report.directives.tiles.push({ face: parts[1], halo: Number.isNaN(h) || h < 1 ? 1 : h });
            } else if (cmd === 'boundary') {
                this.parseBoundary(content, report);
            } else if (cmd === 'ghosts') {
                const g = parseInt(parts[1], 10);
                if (!Number.isNaN(g)) report.directives.ghosts = g;
            }
        }

        const codeOnly = masked.replace(/\/\/[^\n]*/g, '');
        if (codeOnly.trim().length > 0) this.scanDependencies(codeOnly, report);
        return report;
    }

    private maskBlockCommentsAndStrings(src: string): string {
        let out = '', i = 0, len = src.length;
        while (i < len) {
            const c = src[i], n = src[i + 1];
            if (c === '/' && n === '/') { while (i < len && src[i] !== '\n') out += src[i++]; continue; }
            if (c === '/' && n === '*') {
                i += 2;
                while (i < len && !(src[i] === '*' && src[i + 1] === '/')) { out += src[i] === '\n' ? '\n' : ' '; i++; }
                if (i < len) i += 2;
                continue;
            }
            if (c === '"' || c === "'") {
                const q = c; out += ' '; i++;
                while (i < len && src[i] !== q) {
                    if (src[i] === '\\' && i + 1 < len) { i += 2; out += '  '; }
                    else { out += src[i] === '\n' ? '\n' : ' '; i++; }
                }
                if (i < len) { out += ' '; i++; }
                continue;
            }
            out += c; i++;
        }
        return out;
    }

    private scanDependencies(code: string, report: ShaderReport): void {
        const re = /\b[a-zA-Z_]\w*\b/g;
        let m: RegExpExecArray | null;
        while ((m = re.exec(code)) !== null) {
            const name = m[0];
            if (name === 'sync_pipe' || name.includes('atomic')) report.usesAtomics = true;
            if (name === 'control_pipe' || /^(?:read|write|atomicAdd)_global_(?:i32_)?/.test(name)) {
                report.usesGlobals = true;
                const gm = name.match(/^(?:read|write|atomicAdd)_global_(?:i32_)?(.+)$/);
                if (gm?.[1]) report.usedGlobals.add(gm[1]);
            }
            const vec4m = name.match(/^(?:read4|write4)_(.+)$/);
            if (vec4m?.[1]) report.usedVec4Faces.add(vec4m[1]);
            const bcm = name.match(/^read_bc_(.+)$/);
            if (bcm?.[1]) report.usedInlineBcFaces.add(bcm[1]);
            const parM = name.match(/^(?:read|write|atomicAdd)_(.+)_(?:Now|Next|Old)$/);
            if (parM?.[1]) report.usedParityFaces.add(parM[1]);

            if (/^(?:read|write|read4|write4|atomicAdd)_/.test(name) && !name.includes('_global_') && !name.startsWith('read_tile_') && !name.startsWith('read_bc_')) {
                const fm = name.match(/^(?:read|write|read4|write4|atomicAdd)_([a-zA-Z0-9]+)(?:_.*)?$/);
                if (fm?.[1]) report.usedFaces.add(fm[1]);
            }
        }
    }

    private parseBoundary(content: string, report: ShaderReport): void {
        // Supports both:
        //   // @boundary <side> <role> [args...]
        //   // @boundary <faceName> <side> <role> [args...]
        const tokens = content.split(/\s+/);
        if (tokens.length < 3) {
            report.errors.push(`Invalid @boundary directive '// @${content}'. Expected '// @boundary [face] all|left|right|top|bottom|front|back periodic|neumann|symmetry|wall|dirichlet|outflow|clamped|absorbing [value]'.`);
            return;
        }
        let faceName: string | undefined;
        let sideIdx = 1;
        if (!VALID_SIDES.has(tokens[1].toLowerCase()) && tokens.length >= 4 && VALID_SIDES.has(tokens[2].toLowerCase())) {
            faceName = tokens[1];
            sideIdx = 2;
        }
        const side = tokens[sideIdx].toLowerCase();
        const role = tokens[sideIdx + 1]?.toLowerCase();
        if (!VALID_SIDES.has(side) || !role || !VALID_ROLES.has(role)) {
            report.errors.push(`Invalid @boundary directive '// @${content}'. Side must be all|left|right|top|bottom|front|back and role must be periodic|neumann|symmetry|wall|dirichlet|outflow|clamped|absorbing.`);
            return;
        }

        const entry: any = { role };
        const nums: number[] = [];
        const rest = tokens.slice(sideIdx + 2).join(' ').split(/[\s,]+/).filter(Boolean);
        for (const tok of rest) {
            const kv = tok.match(/^(factor|value)=(.+)$/i);
            if (kv) { const v = parseFloat(kv[2]); if (!Number.isNaN(v)) entry[kv[1].toLowerCase()] = v; }
            else { const v = parseFloat(tok); if (!Number.isNaN(v)) nums.push(v); }
        }
        if (nums.length > 0) {
            if ((role === 'absorbing' || role === 'wall') && nums.length === 1 && entry.factor === undefined) entry.factor = nums[0];
            else entry.value = nums.length === 1 ? nums[0] : nums;
        }

        if (faceName) {
            report.directives.boundaries.faces ||= {};
            report.directives.boundaries.faces[faceName] ||= {};
            report.directives.boundaries.faces[faceName][side] = entry;
        } else {
            report.directives.boundaries[side] = entry;
        }
    }

    private parseParam(content: string, report: ShaderReport): void {
        const bm = content.match(new RegExp(`^param\\s+([a-zA-Z_]\\w*)\\s+(${NUM_RE})(.*)$`, 'i'));
        if (!bm) return;
        const name = bm[1], value = parseFloat(bm[2]), rest = bm[3] || '';
        const br = rest.match(new RegExp(`^\\s*\\[\\s*(${NUM_RE})\\s*,\\s*(${NUM_RE})(?:\\s*,\\s*(${NUM_RE}))?\\s*\\]`));
        if (br) {
            report.directives.params[name] = { value, min: parseFloat(br[1]), max: parseFloat(br[2]), step: br[3] !== undefined ? parseFloat(br[3]) : undefined };
            return;
        }
        const rg = rest.match(new RegExp(`^\\s*(${NUM_RE})\\.\\.(${NUM_RE})`));
        report.directives.params[name] = rg ? { value, min: parseFloat(rg[1]), max: parseFloat(rg[2]) } : value;
    }
}
