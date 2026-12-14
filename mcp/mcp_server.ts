import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { SessionManager } from "./SessionManager.js";

/**
 * MCP SERVER [v8.0-core]
 * Hypercube AI Interface. Purely WGSL-driven.
 */

const noop = () => {};
console.log = noop;
console.info = noop;
console.debug = noop;
console.warn = noop;

// STDOUT PROTECTION for MCP Protocol
const originalStdoutWrite = process.stdout.write;
(process.stdout as any).write = function (chunk: any, _encoding?: any, _callback?: any) {
    const str = typeof chunk === 'string' ? chunk : chunk.toString();
    if (str.trim().startsWith('{')) {
        return originalStdoutWrite.call(process.stdout, chunk, _encoding, _callback);
    }
    return process.stderr.write(chunk, _encoding, _callback);
};

const server = new Server(
    { name: "hypercube-gpu-core", version: "8.0.0" },
    { capabilities: { tools: {} } }
);

const sessions = new SessionManager();

server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [
        { name: "ping", description: "Vérifie la connectivité.", inputSchema: { type: "object", properties: {} } },
        { name: "hypercube_list", description: "Liste les simulations actives.", inputSchema: { type: "object", properties: {} } },
        { 
            name: "hypercube_spawn", 
            description: "Crée une simulation complète à partir d'un shader WGSL avec directives //@grid, //@face, etc.",
            inputSchema: {
                type: "object",
                properties: { 
                    shader: { type: "string", description: "Source WGSL avec directives souveraines." },
                    topology: { type: "object", description: "Surcharges optionnelles {nx, ny, nz}" }
                },
                required: ["shader"]
            }
        },
        { 
            name: "hypercube_destroy", 
            description: "Libère les ressources GPU d'une simulation.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_step", 
            description: "Avance la simulation de N pas.",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    steps: { type: "number", default: 1 },
                    params: { type: "object", description: "Surcharges de paramètres." } 
                },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_read_face", 
            description: "Lit les données d'une face (Base64 + Stats).",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    faceName: { type: "string" }
                },
                required: ["engineId", "faceName"]
            }
        },
        { 
            name: "hypercube_info", 
            description: "Détails techniques (directivess, topologie, faces).",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        }
    ]
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name, arguments: args = {} } = request.params;
    const { engineId, faceName, steps = 1, params, shader, topology } = args as any;

    try {
        if (name === "ping") return { content: [{ type: "text", text: "PONG" }] };
        
        if (name === "hypercube_spawn") {
            const session = await sessions.spawn(shader, topology);
            return { content: [{ type: "text", text: `Simulation Spawned: ${session.id}` }] };
        }

        if (name === "hypercube_list") {
            return { content: [{ type: "text", text: JSON.stringify(sessions.list(), null, 2) }] };
        }

        const session = engineId ? sessions.get(engineId) : null;
        if (!session) {
            throw new Error(`Engine not found: ${engineId}`);
        }

        if (name === "hypercube_destroy") {
            sessions.destroy(engineId);
            return { content: [{ type: "text", text: `Engine ${engineId} destroyed.` }] };
        }

        if (name === "hypercube_step") {
            await sessions.step(engineId, steps, params);
            return { content: [{ type: "text", text: `Executed ${steps} steps.` }] };
        }

        if (name === "hypercube_read_face") {
            const raw = await session.engine.readFace(faceName);
            let min = Infinity, max = -Infinity, sum = 0, hasNaN = false;
            for (let i = 0; i < raw.length; i++) {
                const v = raw[i];
                if (Number.isNaN(v)) { hasNaN = true; continue; }
                if (v < min) min = v;
                if (v > max) max = v;
                sum += v;
            }
            const stats = { min: min === Infinity ? 0 : min, max: max === -Infinity ? 0 : max, avg: raw.length > 0 ? sum / raw.length : 0, hasNaN };
            const base64 = Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength).toString('base64');
            return {
                content: [{ 
                    type: "text", 
                    text: JSON.stringify({ 
                        face: faceName, 
                        dimensions: session.engine.vGrid.config.dimensions, 
                        data: base64, 
                        stats 
                    }) 
                }]
            };
        }

        if (name === "hypercube_info") {
            return { content: [{ type: "text", text: JSON.stringify({
                id: session.id,
                report: session.engine.sourceReport,
                topology: session.engine.vGrid.config.dimensions,
                createdAt: session.createdAt
            }, null, 2) }] };
        }

        throw new Error(`Tool ${name} unknown.`);
    } catch (e: any) {
        return { content: [{ type: "text", text: `Error: ${e.message}` }], isError: true };
    }
});

const transport = new StdioServerTransport();
server.connect(transport).catch(noop);
