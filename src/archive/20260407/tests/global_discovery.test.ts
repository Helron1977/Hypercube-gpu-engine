import { describe, it, expect } from 'vitest';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';
import { UniformLayoutValues } from '../../src/dispatchers/UniformLayout';

/**
 * QA-TDD: FRAMEWORK_GLOBAL_DETECTION_FAILURE
 * Objective: Verify that global macros are correctly detected and that header generation
 * does not skip global bindings when macros are used.
 */
describe('QA-TDD: Global Resource Detection', () => {

    describe('WgslHeaderGenerator.detectRequirements', () => {

        it('[QA-BUG-01] should detect globals when using read_global_ macro', () => {
            const source = "fn main() { let val = read_global_velocity(0u); }";
            const reqs = WgslHeaderGenerator.detectRequirements(source);
            expect(reqs.usesGlobals).toBe(true);
        });

        it('[QA-BUG-02] should detect globals when using write_global_ macro', () => {
            const source = "fn main() { write_global_density(0u, 1.0); }";
            const reqs = WgslHeaderGenerator.detectRequirements(source);
            expect(reqs.usesGlobals).toBe(true);
        });

        it('[QA-BUG-03] should detect globals when using atomicAdd_global macro', () => {
            const source = "fn main() { atomicAdd_global_count(0u, 1u); }";
            const reqs = WgslHeaderGenerator.detectRequirements(source);
            expect(reqs.usesGlobals).toBe(true);
        });

        it('[QA-COMPLIANCE] should NOT detect globals if only global_invocation_id is present', () => {
            const source = "@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id: vec3<u32>) { }";
            const reqs = WgslHeaderGenerator.detectRequirements(source);
            expect(reqs.usesGlobals).toBe(false);
        });
    });

    describe('WgslHeaderGenerator.getHeader logic', () => {
        const mockGlobals = [{ name: 'props', type: 'f32', count: 10, byteOffset: 0 }];
        const mockFaces: any[] = [];

        it('[QA-BUG-04] should include globals if they exist even if detection failed (Manual Override Collision)', () => {
            // Forced UniformLayoutValues to maintain API consistency
            const header = WgslHeaderGenerator.getHeader("Rule", mockFaces, UniformLayoutValues, mockGlobals, undefined, undefined);

            expect(header.usesGlobals).toBe(true);
            expect(header.code).toContain('var<storage, read_write> control_pipe');
        });
    });

    describe('GpuEngine getGlobal method', () => {
        it('[QA-BUG-05] should throw error when passing unknown global name', async () => {
            // we dynamically import to test
            const { GpuEngine } = await import('../../src/GpuEngine');
            const engine = new GpuEngine(
                { config: { params: {} }, dataContract: { getFaceMappings: () => [], getGlobalMappings: () => [] }, chunks: [] } as any,
                {
                    rawGlobalBuffer: new ArrayBuffer(16),
                    readGlobalData: vi.fn().mockRejectedValue(new Error("getGlobal mapping not implemented for: unknown_global")),
                    layout: { getMappingContext: vi.fn() }
                } as any,
                { getRequiredParamNames: () => [] } as any,
                {} as any,
                { isInitialized: true } as any
            );
            await expect(engine.io.readGlobal('unknown_global')).rejects.toThrowError("getGlobal mapping not implemented for: unknown_global");
        });
    });
});
