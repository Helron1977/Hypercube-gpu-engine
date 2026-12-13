import { HypercubeConfig, EngineDescriptor, HypercubeParams } from '../infrastructure/types';
import { VirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer, MemoryAllocationOptions } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuEngine } from './GpuEngine';
import { HypercubeGPUContext } from '../gpu/HypercubeGPUContext';
import { IGpuContext } from '../gpu/IGpuContext';

// BRIDGE IMPLEMENTATIONS
import { UniformStaging } from '../binding/UniformStaging';
import { TopologicalMapper } from '../binding/TopologicalMapper';
import { DataContract } from '../infrastructure/DataContract';
import { DirectiveScanner } from '../compiler/DirectiveScanner';

export class GpuCoreFactory {
    /**
     * Unified build entry point.
     * Orchestrates the entire simulation lifecycle from WGSL source.
     */
    public static async build<TParams extends HypercubeParams = any, TFaces = any>(
        ruleName: string,
        source: string,
        configOverrides: Partial<HypercubeConfig<TParams>> = {},
        debug: boolean = false,
        externalContext?: IGpuContext
    ): Promise<GpuEngine<TParams, TFaces>> {

        // 1. Initialize Context
        const context = externalContext || new HypercubeGPUContext();
        if (!context.isInitialized) {
            await context.initialize(undefined, debug);
        }

        // 2. Infer metadata from source (Directives)
        const scanner = new DirectiveScanner();
        const report = scanner.scan(source);

        // 3. Map inferred directives to standard config
        const autoGrid = report.directives.grid || { x: 1, y: 1, z: 1 };
        const dimensions = {
            nx: configOverrides.dimensions?.nx || autoGrid.x,
            ny: configOverrides.dimensions?.ny || autoGrid.y,
            nz: configOverrides.dimensions?.nz || autoGrid.z
        };
        const hasDirectiveBoundaries = report.directives.boundaries && Object.keys(report.directives.boundaries).length > 0;
        const boundaries = configOverrides.boundaries
            ? { ...(hasDirectiveBoundaries ? report.directives.boundaries : {}), ...configOverrides.boundaries }
            : (hasDirectiveBoundaries ? report.directives.boundaries : { all: { role: 'wall' } });

        const config: HypercubeConfig<any> = {
            dimensions,
            chunks: configOverrides.chunks || report.directives.chunks || { x: 1, y: 1, z: 1 },
            boundaries,
            params: {},
            engine: ruleName,
            storageMode: configOverrides.storageMode
        };

        // Populate initial parameter values from directives, then apply overrides
        for (const [key, p] of Object.entries(report.directives.params)) {
            config.params[key] = (typeof p === 'object' && p !== null && 'value' in p)
                ? (p as { value: number }).value
                : p as number;
        }
        if (configOverrides.params) {
            for (const [key, p] of Object.entries(configOverrides.params)) {
                if (p !== undefined) {
                    config.params[key] = (typeof p === 'object' && p !== null && 'value' in p)
                        ? (p as { value: number }).value
                        : p;
                }
            }
        }

        // 4. Map inferred faces to EngineFace descriptors (preserve declared types)
        const engineFaces: any[] = report.directives.faces.map((f) => {
            const isPP = !!(f.isPingPong || f.isSynchronized);
            return {
                name: f.name,
                type: f.type || 'scalar',
                isSynchronized: isPP,
                isPingPong: isPP,
                numSlots: isPP ? 2 : 1
            };
        });

        const rules: any[] = [];
        const workflow: any[] = [];
        const detectedRules = report.directives.rules && report.directives.rules.length > 0 ? report.directives.rules : [{ name: ruleName, entryPoint: 'main' }];

        for (const r of detectedRules) {
            rules.push({ type: r.name, entryPoint: r.entryPoint, source: source, faces: [], params: {} });
            if (!r.name.toLowerCase().match(/init|seed|reset/)) {
                workflow.push({ type: 'compute', name: `step_${r.name}`, kernel: r.name });
                // If the simulation uses ghosts, we MUST sync them after each compute step
                if (report.directives.ghosts > 0) {
                    workflow.push({ type: 'sync', name: 'sync_halo' });
                }
            }
        }

        const engineDesc: EngineDescriptor = {
            name: ruleName,
            version: '7.0',
            faces: engineFaces,
            globals: report.directives.globals,
            colormap: report.directives.colormap,
            rules,
            workflow,
            requirements: {
                ghostCells: report.directives.ghosts || 0,
                pingPong: engineFaces.some(f => f.isPingPong),
                is3D: dimensions.nz > 1
            }
        };

        const engine = await GpuCoreFactory.assemble(context, config, engineDesc);

        // Register the rule source
        const sources: Record<string, string> = {};
        if (rules.length === 0) sources['main'] = source;
        else for (const r of rules) { sources[r.type] = source; }

        await engine.use(sources);
        engine.sourceReport = report;
        return engine;
    }

    /**
     * Unified build method.
     * Supports both direct WGSL builds (ruleName, source) and descriptor-style instantiation.
     */
    public async build<TParams extends HypercubeParams = any, TFaces = any>(
        configOrRule: HypercubeConfig<TParams> | string,
        descriptorOrSource: EngineDescriptor<TParams> | string,
        contextOrOverrides?: IGpuContext | Partial<HypercubeConfig<TParams>>
    ): Promise<GpuEngine<TParams, TFaces>> {
        if (typeof configOrRule === 'string') {
            return GpuCoreFactory.build(configOrRule, descriptorOrSource as string, contextOrOverrides as any);
        }

        // Legacy / Explicit Descriptor Build
        const config = configOrRule as HypercubeConfig<TParams>;
        const descriptor = descriptorOrSource as EngineDescriptor<TParams>;
        const context = (contextOrOverrides as IGpuContext) || new HypercubeGPUContext();

        if (!context.isInitialized && typeof (context as any).initialize === 'function') {
            await context.initialize();
        }

        return GpuCoreFactory.assemble(context, config, descriptor);
    }

    /**
     * Reintroduces loadManifest to the factory API.
     */
    public async loadManifest(url: string): Promise<any> {
        return GpuCoreFactory.loadManifest(url);
    }

    /**
     * Static manifest loader.
     */
    public static async loadManifest(url: string): Promise<any> {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Could not load manifest from ${url}: ${response.statusText}`);
        return response.json();
    }

    /**
     * Internal assembly logic (Shared between V6 and V7 modes).
     */
    private static async assemble<TParams extends HypercubeParams = any, TFaces = any>(
        context: IGpuContext,
        config: HypercubeConfig<TParams>,
        descriptor: EngineDescriptor<TParams>
    ): Promise<GpuEngine<TParams, TFaces>> {
        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid(config, descriptor, contract);
        const parityManager = new ParityManager(contract);

        const buffer = new MasterBuffer(vGrid, parityManager as any, context as any);
        parityManager.refresh();

        const staging = new UniformStaging(vGrid, buffer as any, parityManager as any);
        const mapper = new TopologicalMapper(context.device, buffer as any, staging);

        const dispatcher = new GpuDispatcher(vGrid, buffer as any, mapper, parityManager as any, context as any);
        const engine = new GpuEngine(vGrid, buffer as any, dispatcher, parityManager as any, context as any);

        return engine as any;
    }
}
