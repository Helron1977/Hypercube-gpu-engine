/**
 * Utility for managing Chunk Identifiers in the Hypercube topology.
 * Centralizes the naming convention: chunk_[x]_[y]_[z]
 */
export class ChunkId {
    /**
     * The default identifier for the first chunk (0,0,0).
     */
    public static readonly FIRST = 'chunk_0_0_0';

    /**
     * Generate a semantic chunk ID from coordinates.
     */
    public static from(x: number, y: number, z: number = 0): string {
        return `chunk_${x}_${y}_${z}`;
    }

    /**
     * Predicate to check if a string follows the chunk ID convention.
     */
    public static isValid(id: string): boolean {
        return /^chunk_\d+_\d+_\d+$/.test(id);
    }

    /**
     * Extract coordinates from a chunk ID.
     */
    public static parse(id: string): { x: number; y: number; z: number } | null {
        const match = id.match(/^chunk_(\d+)_(\d+)_(\d+)$/);
        if (!match) return null;
        return {
            x: parseInt(match[1], 10),
            y: parseInt(match[2], 10),
            z: parseInt(match[3], 10)
        };
    }
}
