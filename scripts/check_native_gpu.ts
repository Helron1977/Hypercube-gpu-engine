import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);

async function checkNativeWebGPU() {
    console.log("Checking for native WebGPU...");
    try {
        const webgpu = require('webgpu');
        const gpu = webgpu.create([]);
        if (!gpu) {
            console.error("Failed to create WebGPU interface.");
            return;
        }
        const adapter = await gpu.requestAdapter();
        if (!adapter) {
            console.error("No hardware adapter found.");
            return;
        }
        console.log(`Adapter found: ${adapter.name || 'Generic'}`);
        console.log("Limits:", JSON.stringify(adapter.limits, null, 2));
        
        const device = await adapter.requestDevice();
        console.log("Device created successfully!");
        device.destroy();
    } catch (e) {
        console.log("Native WebGPU failure:", (e as any).message);
    }
}

checkNativeWebGPU();
