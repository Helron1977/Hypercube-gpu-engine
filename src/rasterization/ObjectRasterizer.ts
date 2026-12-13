import { IRasterizer, IVirtualGrid, VirtualChunk } from '../topology/GridAbstractions';
import { MasterBuffer } from '../memory/MasterBuffer';
import { VirtualObject } from '../infrastructure/types';
import { ParityManager } from '../infrastructure/ParityManager';

/**
 * CPU Rasterizer for baking VirtualObjects into the compute grid.
 * UPGRADED: 3D Support for Sphere and Box primitives.
 */
export class ObjectRasterizer implements IRasterizer {
    constructor(private parityManager?: ParityManager) { }

    rasterizeChunk(vChunk: VirtualChunk, vGrid: IVirtualGrid, buffer: MasterBuffer, t: number, target: 'read' | 'write' = 'write'): void {
        const config = vGrid.config;
        const dataContract = vGrid.dataContract;
        const faceMappings = dataContract.getFaceMappings();

        const chunkObjects: VirtualObject[] = vGrid.getObjectsInChunk(vChunk, t);
        if (chunkObjects.length === 0) return;

        const views = buffer.getChunkViews(vChunk.id).faces;
        const { nx, ny, nz } = vChunk.localDimensions;
        const padding = dataContract.ghostCells;

        const { x: chunkX0, y: chunkY0, z: chunkZ0 } = vGrid.getChunkOrigin(vChunk);

        const pNx = nx + 2 * padding;
        const pNy = ny + 2 * padding;
        const strideRow = Math.ceil(pNx / 16) * 16;
        const stridePlane = strideRow * pNy;

        for (const obj of chunkObjects) {
            if (obj.isBaked === false) continue;

            let objX = obj.position.x;
            let objY = obj.position.y;
            let objZ = obj.position.z || 0;

            if (obj.animation?.velocity) {
                objX += obj.animation.velocity.x * t;
                objY += obj.animation.velocity.y * t;
                objZ += (obj.animation.velocity.z || 0) * t;
            }

            for (const [propName, propValue] of Object.entries(obj.properties)) {
                const faceIdx = faceMappings.findIndex(f => f.name === propName);
                if (faceIdx === -1) continue;

                let bufferIdx: number;
                if (this.parityManager) {
                    const indices = this.parityManager.getFaceIndices(propName);
                    bufferIdx = target === 'read' ? indices.read : indices.write;
                } else {
                    let bIdx = 0;
                    for (let i = 0; i < faceIdx; i++) bIdx += faceMappings[i].isPingPong ? 2 : 1;
                    bufferIdx = bIdx;
                }

                const view = views[bufferIdx];
                if (!view) {
                    console.error(`[Rasterizer Error] View at ${bufferIdx} is undefined!`);
                    continue;
                }
                
                this.rasterizeShape(obj, objX, objY, objZ, propValue as number, view, chunkX0, chunkY0, chunkZ0, nx, ny, nz || 1, strideRow, stridePlane, padding);
            }
        }
    }

    public rasterizeShape(
        obj: VirtualObject, 
        objX: number, objY: number, objZ: number, 
        value: number, 
        view: Float32Array, 
        cX0: number, cY0: number, cZ0: number, 
        nx: number, ny: number, nz: number, 
        strideRow: number, stridePlane: number, 
        padding: number
    ) {
        const is3D = nz > 1;
        const dimW = obj.dimensions.w;
        const dimH = obj.dimensions.h;
        const dimD = obj.dimensions.d || 0;

        // Bounding Box Calculation
        const influence = obj.influence?.radius || 0;
        const bX0 = Math.floor(objX - influence);
        const bX1 = Math.ceil(objX + dimW + influence);
        const bY0 = Math.floor(objY - influence);
        const bY1 = Math.ceil(objY + dimH + influence);
        const bZ0 = is3D ? Math.floor(objZ - influence) : 0;
        const bZ1 = is3D ? Math.ceil(objZ + dimD + influence) : 1;

        // Iterate within chunk bounds intersect object bounds
        const sX = Math.max(padding, bX0 - cX0 + padding);
        const eX = Math.min(nx + padding, bX1 - cX0 + padding);
        const sY = Math.max(padding, bY0 - cY0 + padding);
        const eY = Math.min(ny + padding, bY1 - cY0 + padding);
        const sZ = Math.max(is3D ? padding : 0, bZ0 - cZ0 + (is3D ? padding : 0));
        const eZ = Math.min(nz + (is3D ? padding : 0), bZ1 - cZ0 + (is3D ? padding : 0));

        for (let pz = sZ; pz < eZ; pz++) {
            for (let py = sY; py < eY; py++) {
                for (let px = sX; px < eX; px++) {
                    const wX = cX0 + (px - padding);
                    const wY = cY0 + (py - padding);
                    const wZ = cZ0 + (is3D ? (pz - padding) : 0);
                    let factor = 0;

                    if (obj.type === 'circle' || obj.type === 'stencil' || (obj.type as string) === 'sphere') {
                        const r = dimW / 2;
                        const dx = wX - (objX + r);
                        const dy = wY - (objY + r);
                        const dz = is3D ? (wZ - (objZ + r)) : 0;
                        const distSq = dx*dx + dy*dy + dz*dz;
                        factor = distSq <= r * r ? 1.0 : 0;
                    } else if (obj.type === 'rect' || (obj.type as string) === 'box') {
                        if (wX >= objX && wX < objX + dimW && 
                            wY >= objY && wY < objY + dimH && 
                            (!is3D || (wZ >= objZ && wZ < objZ + dimD))) {
                            factor = 1.0;
                        }
                    }

                    if (factor > 0) {
                        const idx = pz * stridePlane + py * strideRow + px;
                        const v = value * factor;
                        switch (obj.rasterMode) {
                            case 'add': view[idx] += v; break;
                            case 'multiply': view[idx] *= v; break;
                            case 'replace':
                            default: view[idx] = v; break;
                        }
                    }
                }
            }
        }
    }
}
