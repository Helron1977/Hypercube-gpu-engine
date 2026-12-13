import { SimulationModel } from './SimulationModel';
import { HypercubeParams } from '../infrastructure/types';
import { GpuDispatcher } from './GpuDispatcher';
import { DataContract } from '../infrastructure/DataContract';

/**
 * GpuParamSubsystem
 * Handles simulation parameter management, validation via SimulationModel,
 * and provide a reactive Proxy for developer ergonomics.
 */
export class GpuParamSubsystem<TParams extends HypercubeParams = any> {
    private model: SimulationModel;
    private persistentOverrides: Partial<TParams> = {};
    public readonly proxy: TParams & { set: (name: keyof TParams, value: number) => TParams & { set: any } };

    constructor(
        dataContract: DataContract,
        private dispatcher: GpuDispatcher,
        initialValues: Partial<TParams> = {}
    ) {
        this.model = new SimulationModel(dataContract);
        this.initialize(initialValues);

        // Parameters proxy setup
        this.proxy = new Proxy(this.persistentOverrides, {
            get: (target, prop) => {
                if (prop === 'set') {
                    return (name: keyof TParams, value: number) => {
                        this.set(name, value);
                        return this.proxy;
                    };
                }
                return (target as any)[prop];
            },
            set: (target, prop, value) => {
                this.set(prop as any, value);
                return true;
            }
        }) as any;
    }

    private initialize(initialValues: Partial<TParams>): void {
        const paramNames = this.dispatcher.getRequiredParamNames();

        paramNames.forEach((name: string) => {
            const rawVal = (initialValues as any)[name] ?? 0;

            // Unpack object if present
            if (typeof rawVal === 'object' && rawVal !== null && 'value' in rawVal) {
                this.model.registerParam({
                    name,
                    value: rawVal.value,
                    min: rawVal.min,
                    max: rawVal.max,
                    isDirty: true
                });
                this.persistentOverrides[name as keyof TParams] = rawVal.value as any;
            } else {
                this.model.registerParam({ name, value: rawVal, isDirty: true });
                this.persistentOverrides[name as keyof TParams] = rawVal as any;
            }
        });
    }

    /**
     * Updates a parameter in both the semantic model and the flat override storage.
     */
    public set(name: keyof TParams, value: number): void {
        const nameStr = name as string;
        const changed = this.model.setParam(nameStr, value);

        if (changed) {
            const p = this.model.getParam(nameStr);
            if (p) {
                this.persistentOverrides[name] = p.value as any;
            }
        }
    }

    /**
     * Returns the raw parameter object for GPU dispatching.
     */
    public getValues(): TParams {
        return this.persistentOverrides as TParams;
    }

    /**
     * Access to the semantic model for UI or auditing.
     */
    public get semanticModel(): SimulationModel {
        return this.model;
    }

    /**
     * Manually synchronizes current parameters to the GPU storage.
     */
    public async sync(overrides: Partial<TParams> = {}): Promise<void> {
        const values = { ...this.getValues(), ...overrides } as TParams;
        await this.dispatcher.dispatch(0, {}, values);
    }
}
