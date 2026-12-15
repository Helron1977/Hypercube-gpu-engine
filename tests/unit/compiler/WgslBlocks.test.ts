import { describe, it, expect } from 'vitest';
import {
    WgslConstantsBlock,
    WgslResourceBlock,
    WgslAccessorBlock,
    WgslAtomicBlock,
    WgslGlobalBlock,
    WgslReductionBlock,
    WgslComposer
} from '../../../src/infrastructure/wgsl/WgslBlocks';

describe('WgslBlocks Certification (Canonical 4-Pipe)', () => {

    describe('WgslConstantsBlock', () => {
        it('should emit workgroup size constants matching arguments', () => {
            const block = new WgslConstantsBlock(16, 8, 4);
            expect(block.code).toContain('const HYPERCUBE_WG_X: u32 = 16u;');
            expect(block.code).toContain('const HYPERCUBE_WG_Y: u32 = 8u;');
            expect(block.code).toContain('const HYPERCUBE_WG_Z: u32 = 4u;');
        });
    });

    describe('WgslResourceBlock (4-Pipe Standard)', () => {
        it('should emit main_pipe (B0) and uniforms (B4) by default', () => {
            const block = new WgslResourceBlock(false, false);
            expect(block.code).toContain('@group(0) @binding(0) var<storage, read_write> main_pipe: array<f32>;');
            expect(block.code).toContain('@group(0) @binding(4) var<uniform> uniforms: Uniforms;');
            expect(block.code).not.toContain('sync_pipe');
            expect(block.code).not.toContain('control_pipe');
        });

        it('should add sync_pipe (B1) when usesAtomics is true', () => {
            const block = new WgslResourceBlock(true, false);
            expect(block.code).toContain('@group(0) @binding(1) var<storage, read_write> sync_pipe: array<atomic<i32>>;');
        });

        it('should add control_pipe (B3) with f32 or atomic<i32> when usesGlobals is true', () => {
            const f32Block = new WgslResourceBlock(false, true, true, false);
            expect(f32Block.code).toContain('@group(0) @binding(3) var<storage, read_write> control_pipe: array<f32>;');

            const atomicBlock = new WgslResourceBlock(false, true, true, true);
            expect(atomicBlock.code).toContain('@group(0) @binding(3) var<storage, read_write> control_pipe: array<atomic<i32>>;');
        });
    });

    describe('WgslAccessorBlock', () => {
        it('should generate T0 and suffix-less accessors for 1-slot faces', () => {
            const faces = [{ name: 'u', type: 'f32', pointerOffset: 10, numSlots: 1 }];
            const block = new WgslAccessorBlock(faces, false);
            expect(block.code).toContain('fn read_u_T0(x: u32, y: u32) -> f32');
            expect(block.code).toContain('fn write_u_T0(x: u32, y: u32, val: f32)');
            expect(block.code).toContain('fn read_u(x: u32, y: u32) -> f32');
            expect(block.code).toContain('fn write_u(x: u32, y: u32, val: f32)');
            expect(block.code).toContain('main_pipe[uniforms.faces[2u][2u]');
        });

        it('should generate Now/Next and suffix-less ping-pong accessors for 2-slot faces', () => {
            const faces = [{ name: 'v', type: 'f32', pointerOffset: 20, numSlots: 2 }];
            const block = new WgslAccessorBlock(faces, false);
            expect(block.code).toContain('fn read_v_Now(x: u32, y: u32) -> f32');
            expect(block.code).toContain('fn write_v_Next(x: u32, y: u32, val: f32)');
            expect(block.code).toContain('fn read_v(x: u32, y: u32) -> f32 { return main_pipe[uniforms.faces[5u][0u] * uniforms.strideFace + getIndex(x, y)]; }');
            expect(block.code).toContain('fn write_v(x: u32, y: u32, val: f32) { main_pipe[uniforms.faces[5u][1u] * uniforms.strideFace + getIndex(x, y)] = val; }');
        });

        it('should support 3D vector and atomic_f32/atomic_i32 accessors', () => {
            const faces = [
                { name: 'vel', type: 'vector', pointerOffset: 0, numSlots: 1, numComponents: 3 },
                { name: 'hits', type: 'atomic_i32', pointerOffset: 1, numSlots: 1 },
                { name: 'mass', type: 'atomic_f32', pointerOffset: 2, numSlots: 1 }
            ];
            const block = new WgslAccessorBlock(faces, true);
            expect(block.code).toContain('fn read_vel(x: u32, y: u32, z: u32, d: u32) -> f32');
            expect(block.code).toContain('atomicAdd(&sync_pipe[');
            expect(block.code).toContain('_hypercube_atomicAddF32(');
        });
    });

    describe('WgslAtomicBlock & WgslGlobalBlock & WgslComposer', () => {
        it('should emit CAS loops for f32 atomics', () => {
            const block = new WgslAtomicBlock(true, true);
            expect(block.code).toContain('fn _hypercube_atomicAddF32(idx: u32, val: f32)');
            expect(block.code).toContain('fn _hypercube_atomicAddF32_global(idx: u32, val: f32)');
            expect(block.code).toContain('atomicCompareExchangeWeak');
        });

        it('should generate global accessors on control_pipe with cumulative offsets (atomic-safe when mixed)', () => {
            const globals = [
                { name: 'g1', type: 'f32', pointerOffset: 0, numSlots: 1, count: 1 },
                { name: 'g2', type: 'atomic_f32', pointerOffset: 0, numSlots: 1, count: 4 }
            ];
            const block = new WgslGlobalBlock(globals);
            // When any global is atomic, control_pipe is array<atomic<i32>>, so BOTH g1 and g2 use atomicLoad/atomicStore
            expect(block.code).toContain('fn read_global_g1(d: u32) -> f32 { return bitcast<f32>(atomicLoad(&control_pipe[0u + d])); }');
            expect(block.code).toContain('fn write_global_g1(d: u32, val: f32) { atomicStore(&control_pipe[0u + d], bitcast<i32>(val)); }');
            expect(block.code).toContain('fn write_global_g2(d: u32, val: f32) { atomicStore(&control_pipe[1u + d], bitcast<i32>(val)); }');
            expect(block.code).toContain('fn atomicAdd_global_g2(d: u32, val: f32) { _hypercube_atomicAddF32_global(1u + d, val); }');

            const plainOnly = new WgslGlobalBlock([{ name: 'p1', type: 'f32', pointerOffset: 0, numSlots: 1, count: 1 }]);
            expect(plainOnly.code).toContain('fn read_global_p1(d: u32) -> f32 { return control_pipe[0u + d]; }');
            expect(plainOnly.code).toContain('fn write_global_p1(d: u32, val: f32) { control_pipe[0u + d] = val; }');
        });

        it('should compose blocks in order without duplicates', () => {
            const composer = new WgslComposer();
            composer.add(new WgslConstantsBlock(8, 8, 1));
            composer.add(new WgslReductionBlock());
            const rendered = composer.render();
            expect(rendered).toContain('const HYPERCUBE_WG_X: u32 = 8u;');
            expect(rendered).toContain('fn atomicAdd_reduction');
        });
    });
});
