import { HypercubeGPUContext } from '../src/gpu/HypercubeGPUContext.js';

async function test() {
    console.log("Initializing context...");
    const ctx = new HypercubeGPUContext();
    await ctx.initialize();
    console.log("Context initialized. Native:", ctx.isNative);
    console.log("Device label:", ctx.device.label);
    
    // Explicitly destroy or let GC handle it?
    // ctx.destroy();
    console.log("Done.");
}

test().catch(e => console.error(e));
