import { GpuCoreFactory } from './GpuCoreFactory';
import { GpuEngine } from './GpuEngine';
import { HypercubeConfig, HypercubeParams } from '../infrastructure/types';
import { HypercubeGPUContext } from '../gpu/HypercubeGPUContext';
import { IGpuContext } from '../gpu/IGpuContext';

/**
 * UNIFIED API [V9]
 * High-level façade for the Hypercube Engine.
 * Hides internal plumbing (dispatchers, buffers, parity) behind semantic intentions.
 */
export class Hypercube {
    private static globalContext: IGpuContext | null = null;
    private static factory = new GpuCoreFactory();

    /**
     * Initializes the global GPU context.
     */
    public static async init(debug: boolean = false): Promise<void> {
        if (!this.globalContext) {
            this.globalContext = new HypercubeGPUContext();
            await this.globalContext.initialize(undefined, debug);
        }
    }

    /**
     * Spawns a new simulation from WGSL source.
     * Uses the unified Sovereign Factory.
     */
    public static async spawn<TParams extends HypercubeParams = any>(
        source: string,
        config: {
            id?: string,
            resolution: [number, number] | [number, number, number],
            params?: Partial<TParams>,
            debug?: boolean
        }
    ): Promise<GpuEngine<TParams>> {
        await this.init(config.debug);

        const [nx, ny, nz] = config.resolution.length === 2 ? [...config.resolution, 1] : config.resolution;

        const configOverrides: Partial<HypercubeConfig<TParams>> = {
            dimensions: { nx, ny, nz },
            params: (config.params || {}) as TParams
        };

        return GpuCoreFactory.build<TParams>(config.id || 'spawned-sim', source, configOverrides, false, this.globalContext!);
    }

    /**
     * Context-aware cleanup.
     */
    public static terminate(): void {
        this.globalContext = null;
    }
}
