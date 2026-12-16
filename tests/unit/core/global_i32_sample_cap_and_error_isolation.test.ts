import { describe, it, expect, vi } from 'vitest';
import { WgslGlobalBlock } from '../../../src/infrastructure/wgsl/WgslBlocks';
import { DirectiveScanner } from '../../../src/compiler/DirectiveScanner';
import { MasterBuffer, MAX_SAMPLE_POINTS } from '../../../src/memory/MasterBuffer';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { MAX_MCP_SAMPLE_POINTS } from '../../../mcp/SessionManager';

describe('Core audit: exact i32 global accessors, samplePoints cap, uncapturederror isolation', () => {
    it('WgslGlobalBlock emits exact i32 accessors for i32 and atomic_i32 globals without f32 conversion', () => {
        const atomicBlock = new WgslGlobalBlock([
            { name: 'pop', type: 'atomic_i32', pointerOffset: 0, numSlots: 1, count: 1 },
            { name: 'flag', type: 'i32', pointerOffset: 0, numSlots: 1, count: 1 },
            { name: 'energy', type: 'f32', pointerOffset: 0, numSlots: 1, count: 1 }
        ]);

        expect(atomicBlock.code).toContain('fn read_global_i32_pop(d: u32) -> i32 { return atomicLoad(&control_pipe[0u + d]); }');
        expect(atomicBlock.code).toContain('fn write_global_i32_pop(d: u32, val: i32) { atomicStore(&control_pipe[0u + d], val); }');
        expect(atomicBlock.code).toContain('fn atomicAdd_global_i32_pop(d: u32, val: i32) -> i32 { return atomicAdd(&control_pipe[0u + d], val); }');
        expect(atomicBlock.code).toContain('fn read_global_i32_flag(d: u32) -> i32 { return atomicLoad(&control_pipe[1u + d]); }');
        expect(atomicBlock.code).toContain('fn write_global_i32_flag(d: u32, val: i32) { atomicStore(&control_pipe[1u + d], val); }');
        expect(atomicBlock.code).not.toContain('read_global_i32_energy');

        const plainIntBlock = new WgslGlobalBlock([
            { name: 'counter', type: 'i32', pointerOffset: 0, numSlots: 1, count: 2 }
        ]);
        expect(plainIntBlock.code).toContain('fn read_global_i32_counter(d: u32) -> i32 { return bitcast<i32>(control_pipe[0u + d]); }');
        expect(plainIntBlock.code).toContain('fn write_global_i32_counter(d: u32, val: i32) { control_pipe[0u + d] = bitcast<f32>(val); }');
    });

    it('DirectiveScanner detects read/write/atomicAdd_global_i32_<name> as global dependencies', () => {
        const wgsl = `
// @grid 16x16
// @face u scalar
// @global pop atomic_i32 1
// @global tag i32 1
// @rule step fn main
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= uniforms.nx || id.y >= uniforms.ny) { return; }
    let prev = atomicAdd_global_i32_pop(0u, 1);
    if (read_global_i32_pop(0u) > 16777216) {
        write_global_i32_tag(0u, prev);
    }
}
`;
        const report = new DirectiveScanner().scan(wgsl);
        expect(report.usesGlobals).toBe(true);
        expect(report.usedGlobals.has('pop')).toBe(true);
        expect(report.usedGlobals.has('tag')).toBe(true);
        expect(report.usedFaces.size).toBe(0);
    });

    it('MasterBuffer.sampleFacePoints enforces MAX_SAMPLE_POINTS in core and aligns with MCP cap', async () => {
        expect(MAX_SAMPLE_POINTS).toBe(256);
        expect(MAX_MCP_SAMPLE_POINTS).toBe(MAX_SAMPLE_POINTS);

        const descriptor = {
            name: 'SampleCapTest',
            version: '8.0',
            faces: [{ name: 'u', type: 'scalar' as const, isSynchronized: false, isPingPong: false, numSlots: 1 }],
            rules: [],
            requirements: { ghostCells: 0, pingPong: false }
        };
        const contract = new DataContract(descriptor);
        const vGrid = new VirtualGrid({
            dimensions: { nx: 32, ny: 32, nz: 1 },
            chunks: { x: 1, y: 1, z: 1 },
            boundaries: {},
            engine: 'SampleCapTest',
            params: {}
        }, descriptor, contract);
        const mockDevice: any = {
            limits: { minUniformBufferOffsetAlignment: 256, maxStorageBufferBindingSize: 1e9, maxBufferSize: 1e9 },
            createBuffer: vi.fn(() => ({ destroy: vi.fn(), mapAsync: vi.fn(), getMappedRange: vi.fn(), unmap: vi.fn() })),
            createCommandEncoder: vi.fn()
        };
        const ctx = new HypercubeGPUContext();
        await ctx.initialize(mockDevice);
        const mb = new MasterBuffer(vGrid, new ParityManager(contract), ctx);

        const tooMany = Array.from({ length: MAX_SAMPLE_POINTS + 1 }, (_, i) => ({ x: i % 32, y: Math.floor(i / 32) }));
        await expect(mb.sampleFacePoints('u', 0, tooMany, 0)).rejects.toThrow(/MAX_SAMPLE_POINTS|256/);
        expect(mockDevice.createCommandEncoder).not.toHaveBeenCalled();
    });

    it('uncapturederror records lastError without polluting lostMessage when device is not lost', async () => {
        let onUncaptured: ((ev: any) => void) | undefined;
        let triggerLost!: (info: { reason: string; message: string }) => void;
        const lostPromise = new Promise<{ reason: string; message: string }>((r) => {
            triggerLost = r;
        });

        const mockDevice: any = {
            lost: lostPromise,
            limits: { minUniformBufferOffsetAlignment: 256, maxStorageBufferBindingSize: 1e9, maxBufferSize: 1e9 },
            addEventListener: vi.fn((name: string, cb: (ev: any) => void) => {
                if (name === 'uncapturederror') onUncaptured = cb;
            }),
            destroy: vi.fn()
        };

        const ctx = new HypercubeGPUContext();
        await ctx.initialize(mockDevice);

        expect(ctx.isLost).toBe(false);
        expect(ctx.lostMessage).toBeNull();
        expect(ctx.lastError).toBeNull();

        onUncaptured?.({ error: { message: 'Validation error: binding size mismatch' } });

        expect(ctx.isLost).toBe(false);
        expect(ctx.lostMessage).toBeNull();
        expect(ctx.lastError).toContain('Validation error: binding size mismatch');

        triggerLost({ reason: 'unknown', message: 'Device removed' });
        await ctx.lostPromise;

        expect(ctx.isLost).toBe(true);
        expect(ctx.lostMessage).toBe('unknown: Device removed');
    });
});
