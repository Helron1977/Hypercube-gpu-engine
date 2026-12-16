import { HypercubeConfig, EngineDescriptor, HypercubeParams, IGpuContext } from '../infrastructure/types';
import { VirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuEngine } from './GpuEngine';
import { HypercubeGPUContext } from '../gpu/HypercubeGPUContext';
import { UniformRing } from '../binding/UniformRing';
import { DataContract } from '../infrastructure/DataContract';
import { DirectiveScanner } from '../compiler/DirectiveScanner';
import { SimulationVerifier } from './SimulationVerifier';

export class GpuCoreFactory {
    public static async build<TParams extends HypercubeParams = any, TFaces = any>(
        ruleName: string,
        source: string,
        configOverrides: Partial<HypercubeConfig<TParams>> = {},
        debug: boolean = false,
        externalContext?: IGpuContext
    ): Promise<GpuEngine<TParams, TFaces>> {
        const context = externalContext || new HypercubeGPUContext();
        if (!context.isInitialized) await context.initialize(undefined, debug);

        const report = new DirectiveScanner().scan(source);
        if (report.errors.length > 0) {
            throw new Error(`[Hypercube Directives] ${report.errors.join(' ')}`);
        }
        const autoGrid = report.directives.grid || { x: 1, y: 1, z: 1 };
        const dimensions = {
            nx: configOverrides.dimensions?.nx || autoGrid.x,
            ny: configOverrides.dimensions?.ny || autoGrid.y,
            nz: configOverrides.dimensions?.nz || autoGrid.z
        };
        const hasDirBounds = report.directives.boundaries && Object.keys(report.directives.boundaries).length > 0;
        const boundaries = configOverrides.boundaries
            ? { ...(hasDirBounds ? report.directives.boundaries : {}), ...configOverrides.boundaries }
            : (hasDirBounds ? report.directives.boundaries : { all: { role: 'wall' } });

        const config: HypercubeConfig<any> = {
            dimensions,
            chunks: configOverrides.chunks || report.directives.chunks || { x: 1, y: 1, z: 1 },
            boundaries,
            params: {},
            engine: ruleName,
            storageMode: configOverrides.storageMode,
            ...(configOverrides.workgroupSize ? { workgroupSize: configOverrides.workgroupSize } : {})
        };

        const unwrap = (v: any) => (typeof v === 'object' && v !== null && 'value' in v) ? v.value : v;
        for (const [k, p] of Object.entries(report.directives.params)) config.params[k] = unwrap(p);
        if (configOverrides.params) {
            for (const [k, p] of Object.entries(configOverrides.params)) if (p !== undefined) config.params[k] = unwrap(p);
        }

        const engineFaces: any[] = report.directives.faces.map(f => {
            const numSlots = f.numSlots || ((f.isPingPong || f.isSynchronized) ? 2 : 1);
            const isPP = !!(f.isPingPong || f.isSynchronized || numSlots > 1);
            return {
                name: f.name, type: f.type || 'scalar', isSynchronized: isPP, isPingPong: isPP, numSlots,
                ...(f.numComponents !== undefined ? { numComponents: f.numComponents } : {})
            };
        });

        const rules: any[] = [];
        const workflow: any[] = [];
        const detected = report.directives.rules.length > 0 ? report.directives.rules : [{ name: ruleName, entryPoint: 'main' }];
        for (const r of detected) {
            rules.push({ type: r.name, entryPoint: r.entryPoint, source, faces: [], params: {} });
            if (!r.name.toLowerCase().match(/init|seed|reset/)) {
                workflow.push({ type: 'compute', name: `step_${r.name}`, kernel: r.name });
                if (report.directives.ghosts > 0) workflow.push({ type: 'sync', name: 'sync_halo' });
            }
        }

        const engineDesc: EngineDescriptor = {
            name: ruleName, version: '8.0', faces: engineFaces,
            globals: report.directives.globals, colormap: report.directives.colormap,
            rules, workflow,
            requirements: { ghostCells: report.directives.ghosts || 0, pingPong: engineFaces.some(f => f.isPingPong), is3D: dimensions.nz > 1 }
        };

        const engine = await GpuCoreFactory.assemble<TParams, TFaces>(context, config, engineDesc);
        const sources: Record<string, string> = {};
        if (rules.length === 0) sources['main'] = source;
        else for (const r of rules) sources[r.type] = source;
        await engine.use(sources);
        engine.sourceReport = report;
        return engine;
    }

    public async build<TParams extends HypercubeParams = any, TFaces = any>(
        configOrRule: HypercubeConfig<TParams> | string,
        descriptorOrSource: EngineDescriptor<TParams> | string,
        contextOrOverrides?: IGpuContext | Partial<HypercubeConfig<TParams>>
    ): Promise<GpuEngine<TParams, TFaces>> {
        if (typeof configOrRule === 'string') {
            return GpuCoreFactory.build(configOrRule, descriptorOrSource as string, contextOrOverrides as any);
        }
        const context = (contextOrOverrides as IGpuContext) || new HypercubeGPUContext();
        if (!context.isInitialized && typeof (context as any).initialize === 'function') await context.initialize();
        return GpuCoreFactory.assemble(context, configOrRule, descriptorOrSource as EngineDescriptor<TParams>);
    }

    public async loadManifest(url: string): Promise<any> { return GpuCoreFactory.loadManifest(url); }
    public static async loadManifest(url: string): Promise<any> {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`Could not load manifest from ${url}: ${res.statusText}`);
        return res.json();
    }

    private static async assemble<TParams extends HypercubeParams = any, TFaces = any>(
        context: IGpuContext,
        config: HypercubeConfig<TParams>,
        descriptor: EngineDescriptor<TParams>
    ): Promise<GpuEngine<TParams, TFaces>> {
        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parityManager = new ParityManager(contract);
        const buffer = new MasterBuffer(vGrid, parityManager, context);
        parityManager.refresh();
        const uniforms = new UniformRing(vGrid, buffer, parityManager, context.device);
        const dispatcher = new GpuDispatcher(vGrid, buffer, uniforms, parityManager, context);
        return new GpuEngine<TParams, TFaces>(vGrid, buffer, dispatcher, parityManager, context);
    }
}

export class Hypercube {
    private static globalContext: IGpuContext | null = null;

    public static async init(debug: boolean = false): Promise<void> {
        if (!this.globalContext) {
            this.globalContext = new HypercubeGPUContext();
            await this.globalContext.initialize(undefined, debug);
        }
    }

    public static async spawn<TParams extends HypercubeParams = any>(
        source: string,
        config: { id?: string; resolution: [number, number] | [number, number, number]; params?: Partial<TParams>; debug?: boolean }
    ): Promise<GpuEngine<TParams>> {
        await this.init(config.debug);
        const [nx, ny, nz] = config.resolution.length === 2 ? [...config.resolution, 1] : config.resolution;
        return GpuCoreFactory.build<TParams>(
            config.id || 'spawned-sim', source,
            { dimensions: { nx, ny, nz }, params: (config.params || {}) as TParams },
            false, this.globalContext!
        );
    }

    public static terminate(): void { this.globalContext = null; }
}

SimulationVerifier.registerFineBuilder((name, src, overrides, ctx) => GpuCoreFactory.build(name, src, overrides, false, ctx));
