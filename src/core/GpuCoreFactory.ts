import { HypercubeConfig, EngineDescriptor } from '../infrastructure/types';
import { VirtualGrid } from '../topology/VirtualGrid';
import { MasterBuffer, MemoryAllocationOptions } from '../memory/MasterBuffer';
import { GpuDispatcher } from './GpuDispatcher';
import { ParityManager } from '../infrastructure/ParityManager';
import { GpuEngine } from './GpuEngine';
import { HypercubeGPUContext } from '../gpu/HypercubeGPUContext';
import { IGpuContext } from '../gpu/IGpuContext';
import { ManifestValidator } from '../infrastructure/builders/ManifestValidator';

// BRIDGE IMPLEMENTATIONS
import { UniformStaging } from '../binding/UniformStaging';
import { TopologicalMapper } from '../binding/TopologicalMapper';

export class GpuCoreFactory {
    public async build<TParams extends Record<string, number> = any, TFaces = any>(
        config: HypercubeConfig<TParams>, 
        engine: EngineDescriptor<TFaces>, 
        debug: boolean = false,
        externalContext?: IGpuContext,
        sharedOptions?: MemoryAllocationOptions,
        basePhysicalOffset: number = 0
    ): Promise<GpuEngine<TParams, TFaces>> {
        
        const audit = ManifestValidator.audit(config);
        if (!audit.valid) {
            const msg = `[FATAL] Manifest Audit failed for '${config.engine || 'unknown'}':\n - ${audit.errors.join('\n - ')}`;
            console.error(msg);
            throw new Error(msg);
        }

        const context = externalContext || new HypercubeGPUContext();
        
        if (!context.isInitialized) {
            await context.initialize(undefined, debug);
        }


        const vGrid = new VirtualGrid(config, engine);
        const parityManager = new ParityManager(vGrid.dataContract);

        const buffer = new MasterBuffer(
            vGrid, 
            parityManager, 
            context,
            sharedOptions,
            basePhysicalOffset
        );

        // ASSEMBLY: Prepare physical mapping bridge
        const staging = new UniformStaging(vGrid, buffer, parityManager, context);
        const mapper = new TopologicalMapper(context.device, buffer, staging);

        const dispatcher = new GpuDispatcher(vGrid, buffer, mapper, parityManager, context);

        return new GpuEngine(vGrid, buffer, dispatcher, parityManager, context);
    }

    public async loadManifest(url: string): Promise<any> {
        const res = await fetch(url);
        return res.json();
    }
}
