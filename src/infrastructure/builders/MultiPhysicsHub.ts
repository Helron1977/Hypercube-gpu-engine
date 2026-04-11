import { EngineDescriptor, EngineFace, NumericalScheme, EngineGlobal } from '../types';

/**
 * Utility for merging multiple physics descriptors into a unified engine.
 */
export class MultiPhysicsHub {
    private _faces: EngineFace[] = [];
    private _rules: NumericalScheme[] = [];
    private _globals: EngineGlobal[] = [];
    private _requirements = { ghostCells: 0, pingPong: false };

    constructor(public readonly name: string = 'MultiPhysicsHub') {}

    /**
     * Adds a complete physics model to the hub.
     */
    public addModel(descriptor: EngineDescriptor): this {
        // Merge faces ensuring uniqueness
        for (const face of descriptor.faces) {
            if (this._faces.some(f => f.name === face.name)) {
                console.error(`MultiPhysicsHub: Face '${face.name}' already exists. Skipping.`);
                continue;
            }
            this._faces.push(face);
        }

        // Merge rules
        if (descriptor.rules) {
            this._rules.push(...descriptor.rules);
        }

        // Merge globals
        if (descriptor.globals) {
            for (const glob of descriptor.globals) {
                if (this._globals.some(g => g.name === glob.name)) {
                    continue;
                }
                this._globals.push(glob);
            }
        }

        // Update requirements taking strictest constraints
        this._requirements.ghostCells = Math.max(this._requirements.ghostCells, descriptor.requirements.ghostCells);
        this._requirements.pingPong = this._requirements.pingPong || descriptor.requirements.pingPong;

        return this;
    }

    /**
     * Builds the unified EngineDescriptor.
     */
    public build(): EngineDescriptor {
        return {
            name: this.name,
            version: '1.0.0',
            faces: this._faces,
            rules: this._rules,
            globals: this._globals,
            requirements: this._requirements
        };
    }
}
