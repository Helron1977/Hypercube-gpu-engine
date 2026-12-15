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

export class ParityManager {
    public currentTick: number = 0;
    private faceIndexCache: Map<string, FaceIndices> = new Map();

    constructor(private dataContract: DataContract) {
        this.refresh();
    }

    public refresh(): void {
        for (const m of this.dataContract.getFaceMappings()) {
            const numSlots = m.numSlots || 1;
            const comp = m.numComponents || 1;
            if (numSlots > 1) {
                const now = this.currentTick % numSlots;
                const next = (now + 1) % numSlots;
                const old = (now - 1 + numSlots) % numSlots;
                this.faceIndexCache.set(m.name, {
                    base: m.physicalOffset,
                    read: m.physicalOffset + now * comp,
                    write: m.physicalOffset + next * comp,
                    old: m.physicalOffset + old * comp,
                    slotRead: now, slotWrite: next, slotOld: old
                });
            } else {
                this.faceIndexCache.set(m.name, {
                    base: m.physicalOffset, read: m.physicalOffset, write: m.physicalOffset, old: m.physicalOffset,
                    slotRead: 0, slotWrite: 0, slotOld: 0
                });
            }
        }
    }

    public increment(): void {
        this.currentTick++;
        this.refresh();
    }

    public setTick(tick: number): void {
        this.currentTick = Math.max(0, Math.trunc(tick));
        this.refresh();
    }

    public getFaceIndices(faceName: string): FaceIndices {
        const idx = this.faceIndexCache.get(faceName);
        if (!idx) throw new Error(`ParityManager: Face '${faceName}' not found.`);
        return idx;
    }
}
