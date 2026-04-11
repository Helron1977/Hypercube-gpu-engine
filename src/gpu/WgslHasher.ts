/**
 * Structural hashing for WGSL source code.
 */
export class WgslHasher {
    
    /**
     * Cleans WGSL source to generate a structural signature.
     * Removes comments, normalizes whitespace and trims.
     */
    public static getStructuralSignature(wgsl: string): string {
        return wgsl
            // Remove block comments
            .replace(/\/\*[\s\S]*?\*\//gm, '')
            // Remove line comments (avoiding protocol strings)
            .replace(/([^\\:]|^)\/\/.*$/gm, '$1')
            // Collapse all whitespace to a single space
            .replace(/\s+/g, ' ')
            .trim();
    }

    /**
     * Computes a 32-bit integer hash from a string.
     */
    public static computeHash(str: string): number {
        let hash = 0;
        for (let i = 0; i < str.length; i++) {
            const char = str.charCodeAt(i);
            hash = ((hash << 5) - hash) + char;
            hash |= 0; // Convert to 32bit integer
        }
        return hash;
    }
}
