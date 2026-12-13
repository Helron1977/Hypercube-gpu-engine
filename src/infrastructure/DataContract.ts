import { EngineDescriptor, WorkflowStep } from './types';

/**
 * Coordinator for GPU memory mapping and topology.
 */
export interface FaceMapping {
    faceIndex: number;
    name: string;
    type: string;
    requiresSync: boolean;
    isPingPong: boolean;
    numSlots: number;
    numComponents: number;
    pointerOffset: number;    // Index in uniforms.faces array
    physicalOffset: number;   // Starting slot index in the data buffer
}

export interface GlobalMapping {
    name: string;
    type: string;
    count: number;
    byteOffset: number;
}

export class DataContract {
    private readonly faceMappings: FaceMapping[];
    private readonly globalMappings: GlobalMapping[];
    private readonly is3D: boolean;
    private readonly ghosts: number;

    constructor(
        private readonly descriptor: EngineDescriptor,
        private readonly _basePhysicalOffset: number = 0
    ) {
        if (this._basePhysicalOffset < 0) {
            throw new Error(`[DataContract] basePhysicalOffset must be non-negative. Got: ${this._basePhysicalOffset}`);
        }
        
        const requirements = this.descriptor.requirements;
        this.is3D = !!requirements?.is3D;
        this.ghosts = requirements?.ghostCells || 0;
        this.faceMappings = this.computeFaceMappings();
        this.globalMappings = this.computeGlobalMappings();
    }

    /**
     * Physical slot offset in the shared buffer.
     */
    public get basePhysicalOffset(): number {
        return this._basePhysicalOffset;
    }

    public get name(): string {
        return this.descriptor.name;
    }
    
    public get colormap(): string | undefined {
        return this.descriptor.colormap;
    }

    public get ghostCells(): number {
        return this.ghosts;
    }

    public getFaceMappings(): FaceMapping[] {
        return this.faceMappings;
    }

    public getGlobalMappings(): GlobalMapping[] {
        return this.globalMappings;
    }

    public getFace(name: string): FaceMapping | undefined {
        return this.faceMappings.find(f => f.name === name);
    }

    public getGlobal(name: string): GlobalMapping | undefined {
        return this.globalMappings.find(g => g.name === name);
    }

    public calculateGlobalBytes(): number {
        if (this.globalMappings.length === 0) return 0;
        const last = this.globalMappings[this.globalMappings.length - 1];
        return last.byteOffset + last.count * 4;
    }

    public calculateChunkBytes(nx: number, ny: number, nz: number, padding: number): number {
        const floatSize = 4;
        const pNx = nx + padding * 2;
        const pNy = ny + padding * 2;
        const pNz = nz > 1 ? nz + padding * 2 : 1;

        // Alignment logic (must match MemoryLayout)
        const strideRow = Math.ceil(pNx / 16) * 16;
        const cellsPerFaceRaw = strideRow * pNy * pNz;
        const strideFace = Math.ceil(cellsPerFaceRaw / 4) * 4;

        let totalSlots = 0;
        for (const f of this.faceMappings) {
            totalSlots += f.numComponents * f.numSlots;
        }
        return strideFace * floatSize * totalSlots;
    }

    private computeFaceMappings(): FaceMapping[] {
        const facesSource = this.descriptor.faces || [];
        let logicalOffset = 0;
        let standardPhysicalOffset = this.basePhysicalOffset;
        let atomicPhysicalOffset = 0;

        return facesSource.map((face, index) => {
            const isSync = !!face.isSynchronized;
            const isPP = !!face.isPingPong;
            const needsRotation = isSync || isPP;
            const isAtomic = (face.type || 'scalar').startsWith('atomic');

            const numComponents = face.numComponents !== undefined
                ? face.numComponents
                : (face.type === 'scalar' || face.type === 'f32' || face.type === 'u32' || face.type === 'i32' || face.type === 'f16' || face.type === 'f16x2' ? 1
                    : (face.type === 'vec2' || face.type === 'f16x4') ? 2
                        : (face.type === 'vec3' || face.type === 'vector') ? 3
                            : face.type === 'vec4' ? 4
                                : face.type === 'tensor' ? (this.is3D ? 27 : 9)
                                    : face.type === 'tensor3D' ? 27 : 1);

            const numSlots = face.numSlots || (needsRotation ? 2 : 1);
            const physicalOffset = isAtomic ? atomicPhysicalOffset : standardPhysicalOffset;

            const mapping: FaceMapping = {
                faceIndex: index,
                name: face.name,
                type: face.type,
                requiresSync: isSync,
                isPingPong: needsRotation,
                numSlots,
                numComponents,
                pointerOffset: logicalOffset,
                physicalOffset
            };

            logicalOffset += numSlots;
            if (isAtomic) {
                atomicPhysicalOffset += numSlots * numComponents;
            } else {
                standardPhysicalOffset += numSlots * numComponents;
            }
            return mapping;
        });
    }

    private computeGlobalMappings(): GlobalMapping[] {
        const globals = this.descriptor.globals || [];
        let offset = 0;

        return globals.map(g => {
            const mapping: GlobalMapping = {
                name: g.name,
                type: g.type,
                count: g.count,
                byteOffset: offset
            };
            offset += g.count * 4;
            return mapping;
        });
    }

    public get requirements() {
        return {
            is3D: this.is3D,
            ghosts: this.ghosts
        };
    }

    public get rules(): any[] {
        return this.descriptor.rules || [];
    }

    public get workflow(): WorkflowStep[] {
        return this.descriptor.workflow || [];
    }
}
