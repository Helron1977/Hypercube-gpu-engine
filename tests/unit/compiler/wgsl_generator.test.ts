import { describe, it, expect } from 'vitest';
import { WgslGenerator } from '../../../src/compiler/WgslGenerator';
import { createUniformLayout } from '../../../src/binding/UniformLayout';
import { FaceMapping } from '../../../src/infrastructure/DataContract';

describe('Compiler Domain: WgslGenerator Verification', () => {

    it('should generate valid WGSL constants using the new domain logic', () => {
        const faces: FaceMapping[] = [
            { 
                name: "u", 
                type: "field", 
                pointerOffset: 0, 
                numSlots: 2,
                faceIndex: 0,
                requiresSync: true,
                isPingPong: true,
                numComponents: 1,
                physicalOffset: 0
            }
        ];

        const layout = createUniformLayout(8, 16, 4);

        const result = WgslGenerator.getHeader("Step", faces, layout, [], false, false, [], { x: 8, y: 8, z: 1 }, false);
        
        expect(result.code).toContain("override HYPERCUBE_WG_X: u32 = 8u;");
        expect(result.code).toContain("struct Uniforms");
    });
});
