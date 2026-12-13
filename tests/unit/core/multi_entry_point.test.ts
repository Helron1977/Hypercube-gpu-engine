import { describe, it, expect, beforeEach } from 'vitest';
import { GpuCoreFactory } from '../../../src/core/GpuCoreFactory';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';

describe('Multi-Entry Point TDD', () => {
    let factory: GpuCoreFactory;

    beforeEach(() => {
        factory = new GpuCoreFactory();
    });

    it('should correctly route different rules to different WGSL entry points via directives', async () => {
        const source = `
            // @face state scalar pingpong
            // @rule init fn kernel_init
            // @rule step fn kernel_step
            
            @compute @workgroup_size(8,8,1)
            fn kernel_init(@builtin(global_invocation_id) id: vec3<u32>) {
                write_state(id.x, id.y, 1.0);
            }

            @compute @workgroup_size(8,8,1)
            fn kernel_step(@builtin(global_invocation_id) id: vec3<u32>) {
                write_state(id.x, id.y, 2.0);
            }
        `;

        // 1. Build Sovereign Engine
        const engine = await factory.build('multi-test', source);

        // 2. The engine should have registered pipelines based on @rule directives
        // Check finding specific rule entry point in the compiled results
        const initEntry = engine.sourceReport.directives.rules.find((r: any) => r.name === 'init')?.entryPoint;
        const stepEntry = engine.sourceReport.directives.rules.find((r: any) => r.name === 'step')?.entryPoint;

        expect(initEntry).toBe('kernel_init');
        expect(stepEntry).toBe('kernel_step');
    });
});
