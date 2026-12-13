import { describe, it, expect } from 'vitest';
import { WgslReflect } from 'wgsl_reflect';
import {
    createUniformLayout,
    KernelCompiler,
    GpuCoreFactory
} from '../../../src/index';

describe('Lot V8.4 — Hardware Constant-Cache var<uniform> (vec4-packed) & Decoupled Objects (TDD)', () => {
    it('should generate 16-byte-aligned vec4 arrays in Uniforms and omit GpuObject when objectsCount === 0', () => {
        const layoutNoObj = createUniformLayout(8, 16, 0);
        expect(layoutNoObj.structWGSL).toContain('params: array<vec4<f32>, 2>');
        expect(layoutNoObj.structWGSL).toContain('faces: array<vec4<u32>, 4>');
        expect(layoutNoObj.structWGSL).not.toContain('struct GpuObject');
        expect(layoutNoObj.structWGSL).not.toContain('objects:');

        // Verify WGSL offsets match TS layout indices
        const reflect = new WgslReflect(layoutNoObj.structWGSL);
        const uStruct = reflect.structs.find(s => s.name === 'Uniforms')!;
        const offsetOf = (name: string) => uStruct.members.find(m => m.name === name)!.offset / 4;
        expect(layoutNoObj.PARAMS_START).toBe(offsetOf('params'));
        expect(layoutNoObj.FACES_START).toBe(offsetOf('faces'));
        expect(layoutNoObj.LEFT_ROLE).toBe(offsetOf('leftRole'));
        expect(layoutNoObj.SLICE_SIZE).toBe(offsetOf('sliceSize'));
        // Every array & struct size must be 16-byte aligned for var<uniform>
        expect(uStruct.size % 16).toBe(0);

        // With objectsCount > 0, GpuObject and objects are included
        const layoutWithObj = createUniformLayout(8, 16, 2);
        expect(layoutWithObj.structWGSL).toContain('struct GpuObject');
        expect(layoutWithObj.structWGSL).toContain('objects: array<GpuObject, 2>');
    });

    it('should bind uniforms as var<uniform> and transparently lower legacy uniforms.params[i] / uniforms.faces[i]', () => {
        const compiler = new KernelCompiler();
        const layout = createUniformLayout(8, 16, 0);
        const faces: any[] = [{ name: 'u', type: 'scalar', isPingPong: true, requiresSync: true, pointerOffset: 0, numSlots: 2, numComponents: 1 }];
        const src = `
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let rate = uniforms.params[0u];
                let slot = uniforms.faces[0u];
                write_u(id.x, id.y, read_u(id.x, id.y) + rate + f32(slot));
            }
        `;
        const res = compiler.compile('UniformCache', src, faces, layout, [], ['rate']);
        expect(res.code).toContain('@group(0) @binding(4) var<uniform> uniforms: Uniforms;');
        expect(res.code).not.toContain('var<storage, read> uniforms');
        expect(res.code).toContain('_hc_param(0u)');
        expect(res.code).toContain('_hc_face(0u)');
        expect(() => new WgslReflect(res.code)).not.toThrow();
    });

    it('should allocate zero object slots in UniformStaging when no objects are configured', async () => {
        const source = `
            // @grid 16x16
            // @face u scalar pingpong sync
            // @param alpha 0.25
            // @rule main fn main
            @compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                let p = get_params();
                write_u(id.x, id.y, read_u(id.x, id.y) * p.alpha);
            }
        `;
        const engine = await GpuCoreFactory.build('UniformNoObjects', source);
        const layout = engine.dispatcher.mapper.getLayout();
        expect(layout.OBJECTS_COUNT).toBe(0);
        expect(layout.structWGSL).not.toContain('objects:');
        engine.destroy();
    });
});
