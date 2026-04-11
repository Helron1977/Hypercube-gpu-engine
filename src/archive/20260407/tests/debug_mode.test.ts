import { describe, it, expect, vi } from 'vitest';
import { WgslHeaderGenerator } from '../../src/dispatchers/WgslHeaderGenerator';
import { HypercubeGPUContext } from '../../src/gpu/HypercubeGPUContext';
import { GpuDispatcher } from '../../src/dispatchers/GpuDispatcher';
import { VirtualGrid } from '../../src/topology/VirtualGrid';
import { ParityManager } from '../../src/ParityManager';
import { MasterBuffer } from '../../src/memory/MasterBuffer';
import { WgslAudit } from '../../src/infrastructure/wgsl/WgslAudit';
import { UniformLayoutValues } from '../../src/dispatchers/UniformLayout';

describe('GpuCore: Debug Mode & Audit Guardrails', () => {

    const mockDevice = {
        limits: { minUniformBufferOffsetAlignment: 256 },
        createBuffer: vi.fn((desc) => ({ size: desc.size, destroy: () => { } })),
        createBindGroup: vi.fn(),
        createComputePipeline: vi.fn(),
        createShaderModule: vi.fn(),
        queue: { writeBuffer: vi.fn(), submit: vi.fn() }
    };

    it('should bypass header audit when debug is false (Test de Bruit)', () => {
        // Entête volontairement invalide (syntaxe WGSL cassée)
        const invalidFaces = [{ name: '!!!invalid!!!', type: 'scalar', pointerOffset: 0, numSlots: 1 }];

        // getHeader doit être appelé avec UniformLayoutValues au lieu de undefined
        const result = WgslHeaderGenerator.getHeader('Update', invalidFaces as any, UniformLayoutValues, [], false, false);

        expect(result.code).toBeDefined();
        expect(result.code).toContain('!!!invalid!!!');
    });

    it('should throw [WGSL Header Error] when debug is true (Test de Diagnostic)', () => {
        const invalidFaces = [{ name: 'bad;name', type: 'scalar', pointerOffset: 0, numSlots: 1 }];

        // Doit lever une erreur préfixée par [WGSL Header Error]
        expect(() => {
            WgslHeaderGenerator.getHeader('Update', invalidFaces as any, UniformLayoutValues, [], false, false, [], { x: 8, y: 8, z: 1 }, false, true);
        }).toThrow(/\[WGSL Header Error\]/);
    });

    it('should maintain immutable debug state after initialization (Test d\'État Global)', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any, true);

        expect(context.debug).toBe(true);

        // Vérification de la propriété readonly (TypeScript check via type casting pour le runtime test)
        expect(() => {
            (context as any).debug = false;
        }).toThrow();
    });

    it('should propagate debug flag from context to dispatcher', async () => {
        const context = new HypercubeGPUContext();
        await context.initialize(mockDevice as any, true);

        const descriptor = {
            faces: [{ name: 'rho', type: 'scalar' }],
            requirements: { ghostCells: 0 }
        };
        const vGrid = new VirtualGrid({ dimensions: { nx: 8, ny: 8 }, chunks: { x: 1, y: 1 }, engine: 't', params: {} } as any, descriptor as any);
        const parity = new ParityManager(vGrid.dataContract);
        const mb = new MasterBuffer(vGrid, parity, context);

        const dispatcher = new GpuDispatcher(vGrid, mb, parity, context);

        // On vérifie que le dispatcher a bien récupéré le flag debug du contexte
        expect((dispatcher as any).debug).toBe(true);
    });

    it('should detect binding collisions in debug mode (Structural Audit)', () => {
        // Simuler un code avec collision de binding (deux storage sur 0,1)
        const collidingCode = `
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
struct Uniforms { nx: u32, ny: u32, ghosts: u32, strideRow: u32, strideFace: u32, faces: array<u32, 64> };
@group(0) @binding(4) var<storage, read> uniforms: Uniforms;
fn getIndex(x: u32, y: u32) -> u32 { return 0u; }
`;

        expect(() => {
            const result = WgslAudit.audit(collidingCode);
            if (!result.valid) throw new Error(`[WGSL Header Error] ${result.errors.join('\n')}`);
        }).toThrow(/Binding collision/);
    });

    it('should detect missing mandatory structs in debug mode (Structural Audit)', () => {
        const missingStructCode = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
fn test() { }
`;
        expect(() => {
            const result = WgslAudit.audit(missingStructCode);
            if (!result.valid) throw new Error(`[WGSL Header Error] ${result.errors.join('\n')}`);
        }).toThrow(/Missing 'Uniforms' struct/);
    });
});
