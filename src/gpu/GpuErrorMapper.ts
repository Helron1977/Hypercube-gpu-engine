/**
 * Utility for mapping WebGPU validation and compilation errors.
 */
export class GpuErrorMapper {
    
    /**
     * Translates a GPUDevice validation error into a structured diagnostic.
     */
    public static mapValidationError(err: GPUValidationError): string {
        const msg = err.message;
        
        if (msg.includes('multiple of')) {
            return `[Binding Error] Unaligned buffer offset: multiples of ${this.extractAlignment(msg)} required.`;
        }
        
        if (msg.includes('out of bounds')) {
            return `[Memory Violation] Buffer access out of bounds relative to MasterBuffer.`;
        }

        if (msg.includes('destroyed')) {
            return `[Resource Error] Attempted use of destroyed GPU resource.`;
        }

        return `[GPU Validation Error] ${msg}`;
    }

    /**
     * Formats WGSL compilation messages with source context.
     */
    public static formatShaderError(ruleType: string, source: string, info: GPUCompilationInfo): string {
        const errors = info.messages.filter(m => m.type === 'error');
        if (errors.length === 0) return "";

        const lines = source.split('\n');
        let report = `[Shader Diagnostic] Validation failed for kernel: ${ruleType}\n`;

        for (const err of errors) {
            const lineIdx = err.lineNum - 1;
            const snippet = lines[lineIdx] ? `\n> ${err.lineNum} | ${lines[lineIdx].trim()}` : "";
            report += `\nError at line ${err.lineNum}, pos ${err.linePos}: ${err.message}${snippet}\n`;
        }

        return report;
    }

    private static extractAlignment(msg: string): string {
        const match = msg.match(/multiple of (\d+)/);
        return match ? match[1] : "hardware limit";
    }
}
