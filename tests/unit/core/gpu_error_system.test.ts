import { describe, it, expect, vi, beforeEach } from 'vitest';
import { GpuEngine } from '../../../src/core/GpuEngine';
import { GpuErrorMapper } from '../../../src/gpu/GpuErrorMapper';

describe('GpuErrorSystem: Diagnostic Verification', () => {

    it('should format WGSL compilation errors with line references', async () => {
        const mockSource = `
            fn main() {
                let x = undefined_variable;
            }
        `;

        const mockInfo: GPUCompilationInfo = {
            messages: [{
                type: 'error',
                message: 'Unknown identifier',
                lineNum: 3,
                linePos: 25,
                offset: 0,
                length: 0
            }]
        } as any;

        const report = GpuErrorMapper.formatShaderError('TestRule', mockSource, mockInfo);

        expect(report).toContain('[Shader Diagnostic]');
        expect(report).toContain('Error at line 3');
        expect(report).toContain('undefined_variable');
    });

    it('should map alignment validation errors to binding mismatch warnings', () => {
        const mockError = {
            message: 'Binding offset 255 is not a multiple of 256'
        } as GPUValidationError;

        const diagnostic = GpuErrorMapper.mapValidationError(mockError);
        expect(diagnostic).toContain('[Binding Error]');
        expect(diagnostic).toContain('Unaligned buffer offset');
    });

    it('should map out of bounds errors correctly', () => {
        const mockError = {
            message: 'Buffer range [0, 1024) is out of bounds'
        } as GPUValidationError;

        const diagnostic = GpuErrorMapper.mapValidationError(mockError);
        expect(diagnostic).toContain('[Memory Violation]');
    });
});
