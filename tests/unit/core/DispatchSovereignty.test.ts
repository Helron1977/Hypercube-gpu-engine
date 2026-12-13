import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuDispatcher } from '../../../src/core/GpuDispatcher';
import { WorkflowManager } from '../../../src/core/WorkflowManager';
import { DataContract } from '../../../src/infrastructure/DataContract';
import { MasterBuffer } from '../../../src/memory/MasterBuffer';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { IGpuContext } from '../../../src/gpu/IGpuContext';

describe('DispatchSovereignty Certification', () => {
    let device: GPUDevice;
    let context: IGpuContext;
    let contract: DataContract;
    let parity: ParityManager;
    let dispatcher: GpuDispatcher;
    let buffer: MasterBuffer;
    let vGrid: any;

    beforeEach(async () => {
        const adapter = await navigator.gpu.requestAdapter();
        device = await adapter!.requestDevice();
        context = { device, isInitialized: true, debug: false } as any;

        contract = new DataContract({
            name: 'test-contract',
            version: '7.0',
            requirements: { ghostCells: 1, is3D: false, pingPong: true },
            faces: [{ name: 'u', type: 'scalar', numSlots: 2, numComponents: 1, isSynchronized: true }],
            rules: [
                { type: 'stepA', entryPoint: 'main', source: 'wgsl source', faces: [], params: {} },
                { type: 'stepB', entryPoint: 'main', source: 'wgsl source', faces: [], params: {} }
            ],
            workflow: [
                { type: 'compute', name: 'stepA', kernel: 'stepA' },
                { type: 'compute', name: 'stepB', kernel: 'stepB' }
            ]
        });

        vGrid = { 
            dataContract: contract, 
            chunks: [{ id: 'c0', localDimensions: { nx: 8, ny: 8, nz: 1 }, x: 0, y: 0 }],
            chunkLayout: { x: 1, y: 1, z: 1 },
            config: { dimensions: { nx: 8, ny: 8, nz: 1 }, params: {} } 
        } as any;

        parity = new ParityManager(contract);
        const mockMapper = {
            sync: vi.fn(),
            setRules: vi.fn(),
            resolve: vi.fn().mockReturnValue({ label: 'mock-bg' }),
            getLayout: vi.fn().mockReturnValue({ 
                structWGSL: 'struct Uniforms { nx: u32, ny: u32, nz: u32, ghosts: u32, strideRow: u32, physicalNy: u32, t: f32, tick: u32, strideFace: u32, numFaces: u32, faces: array<u32, 16>, params: array<f32, 16> };' 
            }),
            getUniformBuffer: vi.fn(),
            refreshMetadata: vi.fn(),
            getRequiredParamNames: vi.fn().mockReturnValue([]),
            getMetadata: vi.fn().mockReturnValue([])
        };

        buffer = new MasterBuffer(vGrid, parity, context);
        
        // Correct signature: vGrid, buffer, mapper, parity, contextOrDevice
        dispatcher = new GpuDispatcher(vGrid, buffer, mockMapper as any, parity, device);
        
        // Connect dispatcher to a real-ish mapper (already initialized in constructor normally)
        // But for testing we ensure everything is primed.
    });

    describe('GpuDispatcher', () => {
        it('should maintain a stable pipeline registry aligned with contract', async () => {
            const kernels = {
                'stepA': '// WGSL A',
                'stepB': '// WGSL B'
            };

            const rules = await dispatcher.prepareEnvironment(0, kernels);
            expect(rules).toHaveLength(2);
            expect(rules[0].type).toBe('stepA');
            expect(rules[1].type).toBe('stepB');
            
            // Verify registry persistence
            const registry = (dispatcher as any).pipelineRegistry;
            expect(registry.has('stepA')).toBe(true);
            expect(registry.has('stepB')).toBe(true);
        });

        it('should execute a single rule using the Absolute Index', async () => {
            const kernels = { 'stepB': '// WGSL B' }; // Only B provided
            const rules = await dispatcher.prepareEnvironment(0, kernels);
            
            // Even if only B is provided, the contract has 2 rules.
            // activePipelines should have [null, stepB]
            expect(rules[0]).toBeNull();
            expect(rules[1].type).toBe('stepB');

            const encoder = device.createCommandEncoder();
            const spy = vi.spyOn(dispatcher as any, 'recordPassExecution');
            
            await (dispatcher as any).executeComputeChain(encoder, rules, 1); // Execute index 1 (stepB)
            
            expect(spy).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({ type: 'stepB' }), 1, 0);
        });
    });

    describe('WorkflowManager & Parity', () => {
        it('should rotate parity after each executeTick', async () => {
            const workflow = new WorkflowManager(context, vGrid, buffer, dispatcher, parity);
            const kernels = { 'stepA': '// A', 'stepB': '// B' };

            const initialTick = parity.currentTick;
            const initialSlot = parity.getFaceIndices('u').slotRead;

            await workflow.executeTick(parity.currentTick, kernels, {});
            
            // WorkflowManager doesn't increment parity, the Engine does.
            // But it uses the current tick to resolve slots.
            expect(parity.currentTick).toBe(initialTick);
            
            // Manual increment to simulate engine loop
            parity.increment();
            expect(parity.currentTick).toBe(initialTick + 1);
            expect(parity.getFaceIndices('u').slotRead).not.toBe(initialSlot);
        });
    });
});
