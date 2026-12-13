import { DataContract } from './DataContract';

export interface FaceIndices {
    base: number;
    read: number;
    write: number;
    old: number;
    slotRead: number;
    slotWrite: number;
    slotOld: number;
}

/**
 * Temporal state rotation for simulation faces.
 */
export class ParityManager {
    public currentTick: number = 0;
    private faceIndexCache: Map<string, FaceIndices> = new Map();
    private history: { tick: number, faces: Record<string, FaceIndices> }[] = [];
    private maxHistory: number = 100;

    constructor(private dataContract: DataContract) {
        this.updateCache();
        this.trace();
    }
    
    /**
     * Refreshes the internal cache of face indices.
     * Useful when the DataContract has been updated with physical offsets.
     */
    public refresh(): void {
        this.updateCache();
    }

    public increment(): void {
        this.currentTick++;
        this.updateCache();
        this.trace();
    }

    private trace(): void {
        const entry = {
            tick: this.currentTick,
            faces: Object.fromEntries(this.faceIndexCache.entries())
        };
        this.history.push(entry);
        if (this.history.length > this.maxHistory) {
            this.history.shift();
        }
    }

    public getHistory(): { tick: number, faces: Record<string, FaceIndices> }[] {
        return this.history;
    }

    public getFaceIndices(faceName: string): FaceIndices {
        const indices = this.faceIndexCache.get(faceName);
        if (!indices) {
            throw new Error(`ParityManager: Face '${faceName}' not found.`);
        }
        return indices;
    }

    private updateCache(): void {
        const mappings = this.dataContract.getFaceMappings();

        for (const m of mappings) {
            const numSlots = m.numSlots || 1;
            
            if (numSlots > 1) {
                // Determine physical slots via tick rotation
                const tick = this.currentTick % numSlots;
                const nowSlot = tick;
                const nextSlot = (tick + 1) % numSlots;
                const oldSlot = (tick - 1 + numSlots) % numSlots;

                const comp = m.numComponents || 1;

                this.faceIndexCache.set(m.name, {
                    base: m.physicalOffset,
                    read: m.physicalOffset + nowSlot * comp,
                    write: m.physicalOffset + nextSlot * comp,
                    old: m.physicalOffset + oldSlot * comp,
                    slotRead: nowSlot,
                    slotWrite: nextSlot,
                    slotOld: oldSlot
                });
            } else {
                // Static/Single-slot face
                this.faceIndexCache.set(m.name, {
                    base: m.physicalOffset,
                    read: m.physicalOffset,
                    write: m.physicalOffset,
                    old: m.physicalOffset,
                    slotRead: 0,
                    slotWrite: 0,
                    slotOld: 0
                });
            }
        }
    }
}
