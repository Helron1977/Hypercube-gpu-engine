import { describe, it, expect, vi } from 'vitest';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';

describe('MasterBuffer: Synchronization Precision Verification', () => {
    const mockDevice = {
        createBuffer: vi.fn((desc: any) => ({
            destroy: vi.fn(),
            size: desc.size,
            label: desc.label,
            usage: desc.usage,
            mapAsync: vi.fn(() => Promise.resolve()),
            getMappedRange: vi.fn(() => new ArrayBuffer(desc.size)),
            unmap: vi.fn()
        })),
        queue: { 
            writeBuffer: vi.fn(), 
            submit: vi.fn(),
            onSubmittedWorkDone: vi.fn(() => Promise.resolve())
        },
        createCommandEncoder: vi.fn(() => ({
            copyBufferToBuffer: vi.fn(),
            finish: vi.fn(() => ({ label: 'mock-finish' }))
        })),
        limits: { minUniformBufferOffsetAlignment: 256 }
    };

    it('should split rawBuffer into two GPU writeBuffer calls (Standard & Atomic)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const descriptor = {
            faces: [
                { name: 'S1', type: 'scalar' },
                { name: 'A1', type: 'atomic_u32' }
            ],
            requirements: { ghostCells: 0, pingPong: false }
        };
        const config = { dimensions: { nx: 8, ny: 8 }, chunks: { x: 1, y: 1 }, engine: 'sync-test', params: {} };
        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);

        const mb = new MasterBuffer(vGrid, parity, context);

        // Verification of stride/alignment for nx=8
        expect(mb.layout.standardByteLength).toBe(512);
        expect(mb.layout.atomicByteLength).toBe(512);

        // Fill buffers with pattern
        new Float32Array(mb.rawBuffer).fill(1.0);
        new Uint32Array(mb.rawAtomicBuffer).fill(1234);

        mb.syncToDevice();

        expect(mockDevice.queue.writeBuffer).toHaveBeenCalledTimes(2);

        // Standard buffer sync verification
        const call1 = mockDevice.queue.writeBuffer.mock.calls[0];
        expect(call1[0].label).toBe('hypercube_master_buffer');
        expect(call1[1]).toBe(0);
        expect(call1[2].byteLength).toBe(512);
        const data1 = new Float32Array(call1[2].buffer, call1[2].byteOffset, 128);
        expect(data1[0]).toBe(1.0);

        // Atomic buffer sync verification
        const call2 = mockDevice.queue.writeBuffer.mock.calls[1];
        expect(call2[0].label).toBe('hypercube_atomic_buffer');
        expect(call2[1]).toBe(0);
        expect(call2[2].byteLength).toBe(512);
        const data2 = new Uint32Array(call2[2].buffer, call2[2].byteOffset, 128);
        expect(data2[0]).toBe(1234);
    });

    it('should correctly map individual faces to their respective GPU sources in syncFacesToHost', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any);

        const descriptor = {
            faces: [
                { name: 'S1', type: 'scalar' },
                { name: 'A1', type: 'atomic_u32' }
            ],
            requirements: { ghostCells: 0, pingPong: false }
        };
        const config = { dimensions: { nx: 8, ny: 8 }, chunks: { x: 1, y: 1 }, engine: 't', params: {} };
        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);
        const mb = new MasterBuffer(vGrid, parity, context);

        // Command encoder capture
        const encoder = { copyBufferToBuffer: vi.fn(), finish: vi.fn(() => ({ label: 'mock-finish' })) };
        mockDevice.createCommandEncoder.mockReturnValue(encoder as any);

        await mb.syncFacesToHost(['S1', 'A1']);

        expect(encoder.copyBufferToBuffer).toHaveBeenCalledTimes(2);

        const copy1 = encoder.copyBufferToBuffer.mock.calls[0];
        expect(copy1[0].label).toBe('hypercube_master_buffer');

        const copy2 = encoder.copyBufferToBuffer.mock.calls[1];
        expect(copy2[0].label).toBe('hypercube_atomic_buffer');
    });
});
