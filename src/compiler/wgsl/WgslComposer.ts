/**
 * COMPILER: WgslComposer
 * Orchestrates the composition of a WGSL header from structured blocks.
 */
export interface WgslBlock {
    readonly id: string;
    readonly code: string;
}

export class WgslComposer {
    private blocks: WgslBlock[] = [];

    public add(block: WgslBlock): this {
        const idx = this.blocks.findIndex(b => b.id === block.id);
        if (idx >= 0) this.blocks[idx] = block;
        else this.blocks.push(block);
        return this;
    }

    public addAll(blocks: WgslBlock[]): this {
        blocks.forEach(b => this.add(b));
        return this;
    }

    public render(): string {
        return this.blocks
            .map(b => b.code)
            .join('\n\n')
            .trim();
    }
}
