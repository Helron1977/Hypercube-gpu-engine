import { IVirtualGrid, VirtualChunk, IMapConstructor } from './GridAbstractions';
import { DataContract } from '../infrastructure/DataContract';
import { EngineDescriptor, HypercubeConfig, VirtualObject, Dimension3D } from '../infrastructure/types';
import { MapConstructor } from './MapConstructor';

/**
 * Orchestrates the virtual arrangement of chunks and their memory requirements.
 */
export class VirtualGrid implements IVirtualGrid {
    public readonly chunks: VirtualChunk[];
    public readonly dataContract: DataContract;

    constructor(
        public readonly config: HypercubeConfig,
        descriptor: EngineDescriptor,
        basePhysicalOffsetOrContract: number | DataContract = 0,
        mapConstructor: IMapConstructor = new MapConstructor()
    ) {
        if (basePhysicalOffsetOrContract instanceof DataContract) {
            this.dataContract = basePhysicalOffsetOrContract;
        } else {
            this.dataContract = new DataContract(descriptor, basePhysicalOffsetOrContract);
        }
        
        const chunksConfig = config.chunks || { x: 1, y: 1, z: 1 };
        this.chunks = mapConstructor.buildMap(
            config.dimensions,
            chunksConfig,
            config.boundaries
        );
    }

    get params(): any {
        return this.config.params;
    }

    get dimensions(): Dimension3D {
        return this.config.dimensions;
    }

    get chunkLayout(): { x: number; y: number; z: number } {
        const c = this.config.chunks || { x: 1, y: 1, z: 1 };
        return {
            x: c.x,
            y: c.y,
            z: c.z || 1
        };
    }

    findChunkAt(x: number, y: number, z: number = 0): VirtualChunk | undefined {
        let qx = x, qy = y, qz = z;
        return this.chunks.find(c => c.x === qx && c.y === qy && c.z === qz);
    }

    getChunkOrigin(chunk: VirtualChunk): { x: number; y: number; z: number } {
        if (chunk.origin) return chunk.origin;

        let x = 0, y = 0, z = 0;
        for (const c of this.chunks) {
            if (c.y === chunk.y && c.z === chunk.z && c.x < chunk.x) x += c.localDimensions.nx;
            if (c.x === chunk.x && c.z === chunk.z && c.y < chunk.y) y += c.localDimensions.ny;
            if (c.x === chunk.x && c.y === chunk.y && c.z < chunk.z) z += (c.localDimensions.nz || 1);
        }
        return { x, y, z };
    }

    getObjectsInChunk(chunk: VirtualChunk, t: number = 0): VirtualObject[] {
        if (!this.config.objects) return [];

        const { x: chunkX0, y: chunkY0, z: chunkZ0 } = this.getChunkOrigin(chunk);

        const chunkX1 = chunkX0 + chunk.localDimensions.nx;
        const chunkY1 = chunkY0 + chunk.localDimensions.ny;
        const chunkZ1 = chunkZ0 + (chunk.localDimensions.nz || 1);

        return this.config.objects.filter(obj => {
            let posX = obj.position.x;
            let posY = obj.position.y;
            let posZ = obj.position.z || 0;

            if (obj.animation?.velocity) {
                posX += obj.animation.velocity.x * t;
                posY += obj.animation.velocity.y * t;
                posZ += (obj.animation.velocity.z || 0) * t;
            }

            const radius = obj.influence?.radius || 0;
            const objX0 = posX - radius;
            const objX1 = posX + obj.dimensions.w + radius;
            const objY0 = posY - radius;
            const objY1 = posY + obj.dimensions.h + radius;
            const objZ0 = posZ - radius;
            const objZ1 = posZ + (obj.dimensions.d || 0) + radius;

            // AABB 3D Overlap check
            return !(objX1 < chunkX0 || objX0 > chunkX1 || 
                     objY1 < chunkY0 || objY0 > chunkY1 || 
                     objZ1 < chunkZ0 || objZ0 > chunkZ1);
        });
    }
}
