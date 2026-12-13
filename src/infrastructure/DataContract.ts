import { EngineDescriptor, WorkflowStep } from './types';

export interface FaceMapping {
    faceIndex: number;
    name: string;
    type: string;
    requiresSync: boolean;
    isPingPong: boolean;
    numSlots: number;
    numComponents: number;
    pointerOffset: number;
    physicalOffset: number;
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

    constructor(private readonly descriptor: EngineDescriptor, private readonly _basePhysicalOffset: number = 0) {
        if (_basePhysicalOffset < 0) throw new Error(`[DataContract] basePhysicalOffset must be non-negative. Got: ${_basePhysicalOffset}`);
        this.is3D = !!descriptor.requirements?.is3D;
        this.ghosts = descriptor.requirements?.ghostCells || 0;
        this.faceMappings = this.computeFaceMappings();
        this.globalMappings = this.computeGlobalMappings();
    }

    public get basePhysicalOffset(): number { return this._basePhysicalOffset; }
    public get name(): string { return this.descriptor.name; }
    public get colormap(): string | undefined { return this.descriptor.colormap; }
    public get ghostCells(): number { return this.ghosts; }
    public get requirements() { return { is3D: this.is3D, ghosts: this.ghosts }; }
    public get rules(): any[] { return this.descriptor.rules || []; }
    public get workflow(): WorkflowStep[] { return this.descriptor.workflow || []; }
    public getFaceMappings(): FaceMapping[] { return this.faceMappings; }
    public getGlobalMappings(): GlobalMapping[] { return this.globalMappings; }
    public getFace(name: string): FaceMapping | undefined { return this.faceMappings.find(f => f.name === name); }
    public getGlobal(name: string): GlobalMapping | undefined { return this.globalMappings.find(g => g.name === name); }

    public calculateGlobalBytes(): number {
        const last = this.globalMappings[this.globalMappings.length - 1];
        return last ? last.byteOffset + last.count * 4 : 0;
    }

    public calculateChunkBytes(nx: number, ny: number, nz: number, padding: number): number {
        const pNx = nx + padding * 2, pNy = ny + padding * 2, pNz = nz > 1 ? nz + padding * 2 : 1;
        const strideFace = Math.ceil((Math.ceil(pNx / 16) * 16 * pNy * pNz) / 4) * 4;
        const totalSlots = this.faceMappings.reduce((acc, f) => acc + f.numComponents * f.numSlots, 0);
        return strideFace * 4 * totalSlots;
    }

    private computeFaceMappings(): FaceMapping[] {
        let logOff = 0, stdOff = this._basePhysicalOffset, atomOff = 0;
        return (this.descriptor.faces || []).map((face, faceIndex) => {
            const isSync = !!face.isSynchronized;
            const needsRot = isSync || !!face.isPingPong;
            const isAtomic = (face.type || 'scalar').startsWith('atomic');
            const numComponents = face.numComponents !== undefined ? face.numComponents
                : (face.type === 'vec2' || face.type === 'f16x4') ? 2
                : (face.type === 'vec3' || face.type === 'vector') ? 3
                : face.type === 'vec4' ? 4
                : face.type === 'tensor' ? (this.is3D ? 27 : 9)
                : face.type === 'tensor3D' ? 27 : 1;
            const numSlots = face.numSlots || (needsRot ? 2 : 1);
            const physicalOffset = isAtomic ? atomOff : stdOff;
            const m: FaceMapping = { faceIndex, name: face.name, type: face.type, requiresSync: isSync, isPingPong: needsRot, numSlots, numComponents, pointerOffset: logOff, physicalOffset };
            logOff += numSlots;
            if (isAtomic) atomOff += numSlots * numComponents;
            else stdOff += numSlots * numComponents;
            return m;
        });
    }

    private computeGlobalMappings(): GlobalMapping[] {
        let byteOffset = 0;
        return (this.descriptor.globals || []).map(g => {
            const m: GlobalMapping = { name: g.name, type: g.type, count: g.count, byteOffset };
            byteOffset += g.count * 4;
            return m;
        });
    }
}
