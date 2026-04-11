import { describe, it, expect } from 'vitest';
import { WgslHasher } from '../../../src/gpu/WgslHasher';

describe('WgslHasher: Structural Signature Verification', () => {

    it('should generate identical signatures for sources with different spacing', () => {
        const source1 = `fn main() {   let x = 1.0;   }`;
        const source2 = `fn main() {\n   let x = 1.0;\n}`;
        
        const sig1 = WgslHasher.getStructuralSignature(source1);
        const sig2 = WgslHasher.getStructuralSignature(source2);
        
        expect(sig1).toBe(sig2);
        expect(WgslHasher.computeHash(sig1)).toBe(WgslHasher.computeHash(sig2));
    });

    it('should ignore single-line and multi-line comments', () => {
        const source1 = `
            // Logic start
            fn main() { 
                /* Multiline 
                   info */
                let x = 1.0; 
            }
        `;
        const source2 = `fn main() { let x = 1.0; }`;
        
        const sig1 = WgslHasher.getStructuralSignature(source1);
        const sig2 = WgslHasher.getStructuralSignature(source2);
        
        expect(sig1).toBe(sig2);
    });

    it('should detect a change in the actual code body', () => {
        const source1 = `fn main() { let x = 1.0; }`;
        const source2 = `fn main() { let x = 2.0; }`; // Value change
        
        const sig1 = WgslHasher.getStructuralSignature(source1);
        const sig2 = WgslHasher.getStructuralSignature(source2);
        
        expect(sig1).not.toBe(sig2);
        expect(WgslHasher.computeHash(sig1)).not.toBe(WgslHasher.computeHash(sig2));
    });
});
