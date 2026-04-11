import { describe, it, expect, vi } from 'vitest';
import { GpuBoundarySynchronizer } from '../../../src/topology/GpuBoundarySynchronizer';
import { VirtualGrid } from '../../../src/topology/VirtualGrid';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { HypercubeGPUContext } from '../../../src/gpu/HypercubeGPUContext';
import { IVirtualGrid } from '../../../src/topology/GridAbstractions';
import { HypercubeConfig, EngineDescriptor } from '../../../src/infrastructure/types';

describe('GpuBoundarySynchronizer: Multi-Chunk Synchronization Verification', () => {
    const mockDevice = {
        createShaderModule: () => ({ label: 'mock-shader' }),
        createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }), 
        createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: 'mock-pipeline' }),
        createBuffer: () => ({ destroy: () => {}, size: 256 }),
        queue: { writeBuffer: () => {}, submit: () => {} },
        limits: { minUniformBufferOffsetAlignment: 256 },
        createCommandEncoder: () => ({
            beginComputePass: () => ({
                setPipeline: () => {},
                setBindGroup: () => {},
                dispatchWorkgroups: () => {},
                end: () => {}
            }),
            finish: () => ({ label: 'mock-command-buffer' })
        })
    } as unknown as GPUDevice;

    it('should generate sync tasks for faces and diagonals', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);

        const config = {
            dimensions: { nx: 32, ny: 32, nz: 1 },
            chunks: { x: 2, y: 2, z: 1 },
            boundaries: { all: { role: 'periodic' } }
        };

        const descriptor = {
            name: 'test',
            requirements: { ghostCells: 1, pingPong: true },
            faces: [{ name: 'rho', type: 'scalar', isSynchronized: true }],
            rules: []
        };

        const vGrid = new VirtualGrid(config as unknown as HypercubeConfig, descriptor as unknown as EngineDescriptor);
        const buffer = {
            gpuBuffer: {} as GPUBuffer,
            totalSlotsPerChunk: 2,
            strideFace: (16 + 2) * (16 + 2) // Local size + ghost
        } as unknown as MasterBuffer;
        const parity = new ParityManager(vGrid.dataContract);
        const sync = new GpuBoundarySynchronizer(context);

        // Internal task inspection
        let capturedTasks: { count: number }[] = [];
        (sync as any).dispatchBatch = (_buf: unknown, tasks: { count: number }[]) => {
            capturedTasks = tasks;
        };

        sync.syncAll(vGrid, buffer, parity, 'read');

        // Task count verification
        expect(capturedTasks.length).toBeGreaterThanOrEqual(32);

        // Verify a diagonal task (top-left)
        const tlTask = capturedTasks.find(t => t.count === 1); // Corners have count 1
        expect(tlTask).toBeDefined();
        
        // Face task verification
        const faceTask = capturedTasks.find(t => t.count > 1);
        expect(faceTask).toBeDefined();
    });

    it('should generate 3D sync tasks for all 26 directions', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice);

        const config = {
            dimensions: { nx: 32, ny: 32, nz: 32 },
            chunks: { x: 2, y: 2, z: 2 },
            boundaries: { all: { role: 'periodic' } }
        };

        const descriptor = {
            name: 'test3d',
            requirements: { ghostCells: 1, pingPong: false },
            faces: [{ name: 'f', type: 'scalar', isSynchronized: true }],
            rules: []
        };

        const vGrid = new VirtualGrid(config as any, descriptor as any);
        const buffer = {
            gpuBuffer: {},
            totalSlotsPerChunk: 1,
            strideFace: 18 * 18 * 18
        } as any;
        const parity = new ParityManager(vGrid.dataContract);
        const sync = new GpuBoundarySynchronizer(context);

        let tasks: any[] = [];
        (sync as any).dispatchBatch = (buf: any, tsk: any[]) => { tasks = tsk; };

        sync.syncAll(vGrid, buffer, parity, 'read');

        // 3D neighbor verification
        expect(vGrid.chunks.length).toBe(8);
        expect(vGrid.chunks[0].joints.length).toBe(26);
        expect(tasks.length).toBe(1288);
    });
});
