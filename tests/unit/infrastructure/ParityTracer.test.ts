import { describe, it, expect, beforeEach } from 'vitest';
import { ParityManager } from '../../../src/infrastructure/ParityManager';
import { DataContract } from '../../../src/infrastructure/DataContract';

describe('ParityTracer: Temporal Audit Trail', () => {
    let manager: ParityManager;
    const mockDescriptor: any = {
        name: "TestEngine",
        faces: [
            { name: "u", type: "field", isPingPong: true, numSlots: 2, numComponents: 1 }
        ],
        requirements: { is3D: false, ghostCells: 0 }
    };

    beforeEach(() => {
        const contract = new DataContract(mockDescriptor);
        manager = new ParityManager(contract);
    });

    it('should capture initial state in history', () => {
        const history = manager.getHistory();
        expect(history).toHaveLength(1);
        expect(history[0].tick).toBe(0);
        expect(history[0].faces['u']).toBeDefined();
        expect(history[0].faces['u'].slotRead).toBe(0);
    });

    it('should track temporal rotation across ticks', () => {
        manager.increment(); // Tick 1
        manager.increment(); // Tick 2
        
        const history = manager.getHistory();
        expect(history).toHaveLength(3);
        
        // Tick 0: Read 0, Write 1
        expect(history[0].faces['u'].slotRead).toBe(0);
        expect(history[0].faces['u'].slotWrite).toBe(1);
        
        // Tick 1: Read 1, Write 0 (Ping-pong)
        expect(history[1].tick).toBe(1);
        expect(history[1].faces['u'].slotRead).toBe(1);
        expect(history[1].faces['u'].slotWrite).toBe(0);
        
        // Tick 2: Read 0, Write 1
        expect(history[2].tick).toBe(2);
        expect(history[2].faces['u'].slotRead).toBe(0);
    });

    it('should respect maxHistory limit', () => {
        // Default maxHistory is 100
        for (let i = 0; i < 150; i++) {
            manager.increment();
        }
        
        const history = manager.getHistory();
        expect(history.length).toBeLessThanOrEqual(100);
        expect(history[history.length - 1].tick).toBe(150);
    });
});
