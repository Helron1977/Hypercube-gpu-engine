/**
 * Atomic unit of code within a WGSL header.
 */
export interface WgslBlock {
    readonly id: string;
    readonly code: string;
}

/**
 * Building WGSL headers from structured blocks.
 */
export class WgslComposer {
    private blocks: WgslBlock[] = [];

    /**
     * Appends or replaces a code block in the current composition queue.
     */
    public add(block: WgslBlock): this {
        const idx = this.blocks.findIndex(b => b.id === block.id);
        if (idx >= 0) this.blocks[idx] = block;
        else this.blocks.push(block);
        return this;
    }

    /**
     * Renders the complete WGSL source header.
     */
    public render(): string {
        return this.blocks
            .map(b => b.code)
            .join('\n\n')
            .trim();
    }
}
