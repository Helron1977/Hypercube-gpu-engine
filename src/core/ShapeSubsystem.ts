import { IGpuContext } from '../infrastructure/types';
import { MasterBuffer } from '../memory/MasterBuffer';

/**
 * SOVEREIGN SHAPE [V12]
 * 64 bytes per shape.
 */
export interface GpuShape {
    id: string;
    type: 'circle' | 'rect' | 'polygon';
    position: { x: number; y: number };
    velocity: { x: number; y: number };
    dimensions: { w: number; h: number }; // w = radius for circle
    points: { x: number; y: number }[]; // Max 8 for polygons
    propertyValue: number;
    isEnabled: boolean;
}

/**
 * ShapeSubsystem
 * Manages the VRAM Shape Bank and orchestrates GPU-native rasterization.
 */
export class ShapeSubsystem {
    private shapeBuffer: GPUBuffer;
    private maxShapes = 1024;
    private shapeSize = 128; // 32 * 4 bytes to accommodate 8 points (vec2f) + headers
    
    private shapes: GpuShape[] = [];
    private needsUpload = false;

    constructor(
        private device: GPUDevice,
        private context: IGpuContext
    ) {
        this.shapeBuffer = device.createBuffer({
            size: this.maxShapes * this.shapeSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            label: 'sovereign_shape_buffer'
        });
    }

    public add(shape: Partial<GpuShape>): void {
        const fullShape: GpuShape = {
            id: shape.id || `shape_${this.shapes.length}`,
            type: shape.type || 'circle',
            position: shape.position || { x: 0, y: 0 },
            velocity: shape.velocity || { x: 0, y: 0 },
            dimensions: shape.dimensions || { w: 10, h: 10 },
            points: shape.points || [],
            propertyValue: shape.propertyValue || 1.0,
            isEnabled: true
        };
        this.shapes.push(fullShape);
        this.needsUpload = true;
    }

    public update(): void {
        // Force upload for real-time animation support
        const data = new ArrayBuffer(this.maxShapes * this.shapeSize);
        const view = new DataView(data);

        this.shapes.forEach((s, i) => {
            if (i >= this.maxShapes) return;
            const offset = i * this.shapeSize;

            // Header (24 bytes)
            view.setFloat32(offset + 0, s.position.x, true);
            view.setFloat32(offset + 4, s.position.y, true);
            view.setFloat32(offset + 8, s.velocity.x, true);
            view.setFloat32(offset + 12, s.velocity.y, true);
            view.setFloat32(offset + 16, s.dimensions.w, true);
            view.setFloat32(offset + 20, s.dimensions.h, true);

            // Metadata (12 bytes)
            view.setFloat32(offset + 24, s.propertyValue, true);
            const typeCode = s.type === 'circle' ? 0 : (s.type === 'rect' ? 1 : 2);
            view.setUint32(offset + 28, typeCode, true);
            view.setUint32(offset + 32, s.points.length, true);
            view.setUint32(offset + 36, s.isEnabled ? 1 : 0, true);

            // Points (64 bytes: 8 * vec2f)
            for (let p = 0; p < 8; p++) {
                const pt = s.points[p] || { x: 0, y: 0 };
                view.setFloat32(offset + 40 + (p * 8), pt.x, true);
                view.setFloat32(offset + 44 + (p * 8), pt.y, true);
            }
        });

        this.device.queue.writeBuffer(this.shapeBuffer, 0, data);
        this.needsUpload = false;
    }

    public get gpuBuffer(): GPUBuffer {
        return this.shapeBuffer;
    }

    public get count(): number {
        return this.shapes.length;
    }

    public destroy(): void {
        this.shapeBuffer.destroy();
    }
}
