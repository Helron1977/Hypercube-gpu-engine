import { EngineFace, EngineGlobal, HypercubeParameter } from '../infrastructure/types';

export interface TileDirective {
    face: string;
    halo: number;
}

export interface ShaderReport {
    usesAtomics: boolean;
    usesGlobals: boolean;
    usedFaces: Set<string>;
    usedGlobals: Set<string>;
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

const KNOWN_FACE_MODIFIERS = new Set(['sync', 'synced', 'pingpong']);
const FACE_TYPE_NORMALIZATION: Record<string, string> = {
    scalar: 'scalar',
    f16: 'f16x2',
    f16x2: 'f16x2',
    f16x4: 'f16x4',
    vec2: 'vec2',
    vec3: 'vec3',
    vec4: 'vec4',
    vector: 'vector',
    tensor: 'tensor',
    tensor3d: 'tensor3D',
    field: 'field',
    atomic_i32: 'atomic_i32',
    atomic_f32: 'atomic_f32',
    f32: 'f32',
    i32: 'i32',
    u32: 'u32'
};

/**
 * Zero-dependency WGSL directive parser and lexical dependency scanner.
 */
export class DirectiveScanner {
    public scan(source: string): ShaderReport {
        const report = this.createEmptyReport();
        if (!source || source.trim() === '') return report;

        // 1. Lexical isolation: mask block comments and string literals before directive scanning
        const withoutBlockCommentsAndStrings = this.stripBlockCommentsAndStrings(source);
        const lines = withoutBlockCommentsAndStrings.split('\n');

        for (const line of lines) {
            const match = line.match(/^\s*\/\/\s*@(.*)$/);
            if (!match) continue;

            const content = match[1].trim();
            if (!content) continue;

            const parts = content.split(/\s+/);
            const cmd = parts[0].toLowerCase();

            switch (cmd) {
                case 'face':
                    this.parseFaceDirective(parts, report);
                    break;
                case 'global':
                    this.parseGlobalDirective(parts, report);
                    break;
                case 'param':
                    this.parseParamDirective(content, report);
                    break;
                case 'colormap':
                    report.directives.colormap = parts[1] || 'default';
                    break;
                case 'grid':
                case 'chunks':
                    this.parseGridDirective(content, cmd, report);
                    break;
                case 'rule':
                    this.parseRuleDirective(parts, report);
                    break;
                case 'tile':
                    this.parseTileDirective(parts, report);
                    break;
                case 'boundary':
                    this.parseBoundaryDirective(content, report);
                    break;
                case 'ghosts': {
                    const parsed = parseInt(parts[1], 10);
                    if (!Number.isNaN(parsed)) report.directives.ghosts = parsed;
                    break;
                }
            }
        }

        // 2. Fast lexical dependency analysis on comment-free, string-free WGSL code
        const codeOnly = this.stripAllComments(source);
        if (codeOnly.trim().length > 0) {
            this.scanDependencies(codeOnly, report);
        }

        return report;
    }

    /**
     * Strips block comments (preserving line count) and string literals so directives
     * embedded in comments or strings cannot leak. Line comments (// ...) are kept intact.
     */
    private stripBlockCommentsAndStrings(source: string): string {
        let out = '';
        let i = 0;
        const len = source.length;

        while (i < len) {
            const ch = source[i];
            const next = source[i + 1];

            if (ch === '/' && next === '/') {
                while (i < len && source[i] !== '\n') {
                    out += source[i++];
                }
                continue;
            }

            if (ch === '/' && next === '*') {
                i += 2;
                while (i < len && !(source[i] === '*' && source[i + 1] === '/')) {
                    out += source[i] === '\n' ? '\n' : ' ';
                    i++;
                }
                if (i < len) i += 2;
                continue;
            }

            if (ch === '"' || ch === "'") {
                const quote = ch;
                out += ' ';
                i++;
                while (i < len && source[i] !== quote) {
                    if (source[i] === '\\' && i + 1 < len) {
                        i += 2;
                        out += '  ';
                    } else {
                        out += source[i] === '\n' ? '\n' : ' ';
                        i++;
                    }
                }
                if (i < len) {
                    out += ' ';
                    i++;
                }
                continue;
            }

            out += ch;
            i++;
        }

        return out;
    }

    private stripAllComments(source: string): string {
        return this.stripBlockCommentsAndStrings(source).replace(/\/\/[^\n]*/g, '');
    }

    private scanDependencies(codeOnly: string, report: ShaderReport): void {
        const tokenRegex = /\b[a-zA-Z_]\w*\b/g;
        let match: RegExpExecArray | null;

        while ((match = tokenRegex.exec(codeOnly)) !== null) {
            const name = match[0];

            if (name === 'sync_pipe' || name.startsWith('atomic') || name.includes('atomic')) {
                report.usesAtomics = true;
            }

            if (
                name === 'control_pipe' ||
                name.startsWith('read_global_') ||
                name.startsWith('write_global_') ||
                name.startsWith('atomicAdd_global_')
            ) {
                report.usesGlobals = true;
                const globalMatch = name.match(/^(?:read|write|atomicAdd)_global_(.+)$/);
                if (globalMatch && globalMatch[1]) {
                    report.usedGlobals.add(globalMatch[1]);
                }
            }

            if (
                (name.startsWith('read_') ||
                    name.startsWith('write_') ||
                    name.startsWith('read4_') ||
                    name.startsWith('write4_') ||
                    name.startsWith('atomicAdd_')) &&
                !name.includes('_global_') &&
                !name.startsWith('read_tile_')
            ) {
                const faceMatch = name.match(/^(?:read|write|read4|write4|atomicAdd)_([a-zA-Z0-9]+)(?:_.*)?$/);
                if (faceMatch && faceMatch[1]) {
                    report.usedFaces.add(faceMatch[1]);
                }
            }
        }
    }

    private createEmptyReport(): ShaderReport {
        return {
            usesAtomics: false,
            usesGlobals: false,
            usedFaces: new Set(),
            usedGlobals: new Set(),
            directives: {
                faces: [],
                globals: [],
                params: {},
                grid: { x: 1, y: 1, z: 1 },
                chunks: { x: 1, y: 1, z: 1 },
                boundaries: {},
                ghosts: 0,
                rules: [],
                tiles: []
            },
            errors: []
        };
    }

    private parseFaceDirective(parts: string[], report: ShaderReport): void {
        if (parts.length < 2) return;
        const name = parts[1];
        let type = 'scalar';
        let modStartIndex = 2;

        if (parts.length >= 3) {
            const candidate = parts[2].toLowerCase();
            if (!KNOWN_FACE_MODIFIERS.has(candidate)) {
                type = FACE_TYPE_NORMALIZATION[candidate] || candidate;
                modStartIndex = 3;
            }
        }

        const modifiers = parts.slice(modStartIndex).map(m => m.toLowerCase());
        const hasSync = modifiers.includes('sync') || modifiers.includes('synced');
        const hasPP = modifiers.includes('pingpong');
        const isPP = hasPP || hasSync;

        report.directives.faces.push({
            name,
            type: type as any,
            isSynchronized: isPP,
            isPingPong: isPP
        });
    }

    private parseGlobalDirective(parts: string[], report: ShaderReport): void {
        if (parts.length < 3) return;
        const name = parts[1];
        const type = parts[2].toLowerCase();
        const count = parts[3] ? parseInt(parts[3], 10) : 1;
        report.directives.globals.push({
            name,
            type: type as any,
            count: Number.isNaN(count) ? 1 : count
        });
    }

    private parseGridDirective(args: string, cmd: string, report: ShaderReport): void {
        const match = args.match(/(\d+)\s*x\s*(\d+)(?:\s*x\s*(\d+))?/i);
        if (match) {
            const dims = {
                x: parseInt(match[1], 10),
                y: parseInt(match[2], 10),
                z: parseInt(match[3] || '1', 10)
            };
            if (cmd === 'grid') report.directives.grid = dims;
            else report.directives.chunks = dims;
        }
    }

    private parseRuleDirective(parts: string[], report: ShaderReport): void {
        if (parts.length >= 4 && parts[2].toLowerCase() === 'fn') {
            report.directives.rules.push({ name: parts[1], entryPoint: parts[3] });
        }
    }

    private parseTileDirective(parts: string[], report: ShaderReport): void {
        if (parts.length < 2) return;
        const face = parts[1];
        const parsedHalo = parts[2] ? parseInt(parts[2], 10) : 1;
        const halo = Number.isNaN(parsedHalo) || parsedHalo < 1 ? 1 : parsedHalo;
        report.directives.tiles.push({ face, halo });
    }

    private parseBoundaryDirective(content: string, report: ShaderReport): void {
        // Syntax: // @boundary <all|left|right|top|bottom|front|back> <role> [val1, val2 | factor=x | value=y]
        const validSides = new Set(['all', 'left', 'right', 'top', 'bottom', 'front', 'back']);
        const validRoles = new Set([
            'joint', 'wall', 'periodic', 'absorbing', 'clamped',
            'dirichlet', 'neumann', 'symmetry', 'inflow', 'outflow', 'moving_wall'
        ]);
        const match = content.match(/^boundary\s+(\w+)\s+(\w+)(.*)$/i);
        if (!match) return;

        const side = match[1].toLowerCase();
        const role = match[2].toLowerCase();
        if (!validSides.has(side) || !validRoles.has(role)) return;

        const entry: any = { role };
        const rest = (match[3] || '').trim();
        if (rest.length > 0) {
            const tokens = rest.split(/[\s,]+/).filter(Boolean);
            const numericValues: number[] = [];

            for (const tok of tokens) {
                const kv = tok.match(/^(factor|value)=(.+)$/i);
                if (kv) {
                    const key = kv[1].toLowerCase();
                    const parsed = parseFloat(kv[2]);
                    if (!Number.isNaN(parsed)) entry[key] = parsed;
                } else {
                    const parsed = parseFloat(tok);
                    if (!Number.isNaN(parsed)) numericValues.push(parsed);
                }
            }

            if (numericValues.length > 0) {
                if ((role === 'absorbing' || role === 'wall') && numericValues.length === 1 && entry.factor === undefined) {
                    entry.factor = numericValues[0];
                } else {
                    entry.value = numericValues.length === 1 ? numericValues[0] : numericValues;
                }
            }
        }

        report.directives.boundaries[side] = entry;
    }

    private parseParamDirective(content: string, report: ShaderReport): void {
        const num = '[+-]?\\d*\\.?\\d+(?:[eE][+-]?\\d+)?';
        const baseMatch = content.match(new RegExp(`^param\\s+([a-zA-Z_]\\w*)\\s+(${num})(.*)$`, 'i'));
        if (!baseMatch) return;

        const name = baseMatch[1];
        const value = parseFloat(baseMatch[2]);
        const rest = baseMatch[3] || '';

        const bracketMatch = rest.match(new RegExp(`^\\s*\\[\\s*(${num})\\s*,\\s*(${num})(?:\\s*,\\s*(${num}))?\\s*\\]`));
        if (bracketMatch) {
            report.directives.params[name] = {
                value,
                min: parseFloat(bracketMatch[1]),
                max: parseFloat(bracketMatch[2]),
                step: bracketMatch[3] !== undefined ? parseFloat(bracketMatch[3]) : undefined
            };
            return;
        }

        const rangeMatch = rest.match(new RegExp(`^\\s*(${num})\\.\\.(${num})`));
        if (rangeMatch) {
            report.directives.params[name] = {
                value,
                min: parseFloat(rangeMatch[1]),
                max: parseFloat(rangeMatch[2])
            };
            return;
        }

        report.directives.params[name] = value;
    }
}
