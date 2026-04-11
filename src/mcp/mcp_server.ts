import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { SessionManager } from "./SessionManager.js";
import { ChunkId } from "../topology/ChunkId.js";

const noop = () => {};
console.log = noop;
console.info = noop;
console.debug = noop;
console.warn = noop;

// STDOUT PROTECTION
const originalStdoutWrite = process.stdout.write;
(process.stdout as any).write = function (chunk: any, encoding?: any, callback?: any) {
    const str = typeof chunk === 'string' ? chunk : chunk.toString();
    if (str.trim().startsWith('{')) {
        return originalStdoutWrite.call(process.stdout, chunk, encoding, callback);
    }
    return process.stderr.write(chunk, encoding, callback);
};

const server = new Server(
    { name: "hypercube-v2", version: "2.0.0" },
    { capabilities: { tools: {} } }
);

const sessions = new SessionManager();

server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [
        { name: "ping", description: "Vérifie la connectivité.", inputSchema: { type: "object", properties: {} } },
        { 
            name: "hypercube_create", 
            description: "Crée une nouvelle simulation via manifest JSON complet.",
            inputSchema: {
                type: "object",
                properties: { manifest: { type: "object", description: "Manifest JSON complet (config + engine)." } },
                required: ["manifest"]
            }
        },
        { name: "hypercube_list", description: "Liste les simulations actives.", inputSchema: { type: "object", properties: {} } },
        { 
            name: "hypercube_destroy", 
            description: "Détruit une simulation et libère la VRAM.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_step", 
            description: "Exécute N pas de simulation.",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    steps: { type: "number" },
                    params: { type: "object", description: "Surcharges de paramètres." } 
                },
                required: ["engineId", "steps"]
            }
        },
        { 
            name: "hypercube_read_face", 
            description: "Lit une face physique (Base64 + Stats).",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    faceName: { type: "string" },
                    innerOnly: { type: "boolean", default: true } 
                },
                required: ["engineId", "faceName"]
            }
        },
        { 
            name: "hypercube_get_stats", 
            description: "Récupère les statistiques détaillées d'une face.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" }, faceName: { type: "string" } },
                required: ["engineId", "faceName"]
            }
        },
        { 
            name: "hypercube_inject", 
            description: "Injecte des données dans une face via Point/Region/Mask.",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    faceName: { type: "string" },
                    data: { type: "object", description: "{x, y, z, value}" },
                    mode: { type: "string", enum: ["point", "region", "mask"], default: "point" }
                },
                required: ["engineId", "faceName", "data"]
            }
        },
        { 
            name: "hypercube_query", 
            description: "Debug: lit une valeur à une coordonnée (Lent).",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" }, x: { type: "number" }, y: { type: "number" }, z: { type: "number", default: 0 } },
                required: ["engineId", "x", "y"]
            }
        },
        { 
            name: "hypercube_info", 
            description: "Découverte: Détails complets d'une instance.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_list_kernels", 
            description: "Liste les kernels enregistrés.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_register_kernel", 
            description: "Enregistre un nouveau kernel WGSL.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" }, name: { type: "string" }, wgsl: { type: "string" } },
                required: ["engineId", "name", "wgsl"]
            }
        }
    ]
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args = {} } = request.params;
    const { engineId, faceName, steps, params, manifest, x, y, z = 0, data, mode, wgsl } = args as any;

    try {
        if (name === "ping") return { content: [{ type: "text", text: "PONG" }] };
        
        if (name === "hypercube_create") {
            const session = await sessions.create(manifest);
            return { content: [{ type: "text", text: `Engine Created: ${session.id} | Mode: ${session.engine.isNative ? "Hardware" : "Mock"}` }] };
        }

        if (name === "hypercube_list") {
            return { content: [{ type: "text", text: JSON.stringify(sessions.list(), null, 2) }] };
        }

        const session = engineId ? sessions.get(engineId) : null;
        if (!session && name !== "hypercube_create" && name !== "hypercube_list") {
            throw new Error(`Engine not found: ${engineId}`);
        }

        if (name === "hypercube_destroy") {
            sessions.destroy(engineId);
            return { content: [{ type: "text", text: `Engine ${engineId} destroyed.` }] };
        }

        if (name === "hypercube_step") {
            const runParams = { ...session!.manifest.config.params, ...params };
            await session!.engine.step(steps, runParams);
            return { content: [{ type: "text", text: `Executed ${steps} steps.` }] };
        }

        if (name === "hypercube_read_face") {
            await session!.engine.io.syncToHost();
            const raw = session!.engine.io.readInnerFace(ChunkId.FIRST, faceName);
            const stats = await session!.engine.io.getFieldStats(faceName);
            const base64 = Buffer.from(raw.buffer).toString('base64');
            return {
                content: [{ 
                    type: "text", 
                    text: JSON.stringify({ 
                        face: faceName, 
                        dimensions: session!.manifest.config.dimensions, 
                        data: base64, 
                        stats 
                    }) 
                }]
            };
        }

        if (name === "hypercube_get_stats") {
            const stats = await session!.engine.io.getFieldStats(faceName);
            return { content: [{ type: "text", text: JSON.stringify(stats, null, 2) }] };
        }

        if (name === "hypercube_inject") {
            if (mode === "point") {
                const { nx, ny } = session!.manifest.config.dimensions;
                const idx = z * (nx * ny) + y * nx + x;
                await session!.engine.io.syncToHost();
                const current = session!.engine.io.readInnerFace(ChunkId.FIRST, faceName);
                const copy = new Float32Array(current);
                copy[idx] = data.value;
                session!.engine.io.writeInnerFace(ChunkId.FIRST, faceName, copy, 0);
                session!.engine.io.writeInnerFace(ChunkId.FIRST, faceName, copy, 1);
                await session!.engine.io.syncToDevice();
                return { content: [{ type: "text", text: `Injected ${data.value} at (${x}, ${y}, ${z}).` }] };
            }
            throw new Error(`Mode ${mode} not yet optimized.`);
        }

        if (name === "hypercube_query") {
            const { nx, ny } = session!.manifest.config.dimensions;
            const idx = z * (nx * ny) + y * nx + x;
            await session!.engine.io.syncToHost();
            const current = session!.engine.io.readInnerFace(ChunkId.FIRST, faceName || session!.manifest.engine.faces[0].name);
            return { content: [{ type: "text", text: `Value: ${current[idx]}` }] };
        }

        if (name === "hypercube_info") {
            return { content: [{ type: "text", text: JSON.stringify({
                manifest: session!.manifest,
                isNative: session!.engine.isNative,
                createdAt: session!.createdAt
            }, null, 2) }] };
        }

        if (name === "hypercube_register_kernel") {
            const kernels: Record<string, string> = { ...session!.kernels, [args.name]: wgsl };
            await session!.engine.use(kernels);
            session!.kernels = kernels;
            return { content: [{ type: "text", text: `Kernel ${args.name} registered and compiled.` }] };
        }

        throw new Error(`Tool ${name} not implemented or unknown.`);
    } catch (e: any) {
        return { content: [{ type: "text", text: `Error: ${e.message}` }], isError: true };
    }
});

const transport = new StdioServerTransport();
server.connect(transport).catch(e => console.error(e));
