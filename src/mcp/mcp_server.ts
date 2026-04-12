import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { SessionManager } from "./SessionManager.js";
import { ChunkId } from "../topology/ChunkId.js";
import { performance } from "node:perf_hooks";
import { WgslAudit } from "../infrastructure/wgsl/WgslAudit.js";

console.log = console.error;
console.info = console.error;
console.debug = console.error;
console.warn = console.error;

process.on('uncaughtException', (e) => process.stderr.write(`[MCP-FATAL] Uncaught: ${e.message}\n${e.stack}\n`));
process.on('unhandledRejection', (e) => process.stderr.write(`[MCP-FATAL] Unhandled: ${e}\n`));

const shutdown = () => {
    process.stderr.write("[MCP-SERVER] Shutdown sequence initiated...\n");
    sessions.destroyAll();
    process.stderr.write("[MCP-SERVER] All sessions destroyed. Exiting.\n");
    process.exit(0);
};

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

const server = new Server(
    { name: "hypercube-v2.2-pro", version: "2.2.0" },
    { capabilities: { tools: {} } }
);

const sessions = new SessionManager();

const SUCCESS = (data: any) => ({ content: [{ type: "text", text: JSON.stringify({ success: true, ...data }) }] });
const FAILURE = (error: string, code: string) => ({ content: [{ type: "text", text: JSON.stringify({ success: false, error, code }) }], isError: true });

server.setRequestHandler(ListToolsRequestSchema, async () => ({
    tools: [
        { name: "ping", description: "Vérifie la connectivité.", inputSchema: { type: "object", properties: {} } },
        { 
            name: "hypercube_create", 
            description: "Crée une nouvelle simulation via manifest JSON complet.",
            inputSchema: {
                type: "object",
                properties: { 
                    manifest: { type: "object", description: "Manifest JSON complet." },
                    name: { type: "string", description: "Label personnalisé pour la session." },
                    autoStart: { type: "boolean", description: "Exécuter un premier step immédiatement.", default: false }
                },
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
            description: "Exécute N pas de simulation avec stats de perf.",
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
            name: "hypercube_set_params", 
            description: "Met à jour les paramètres sans faire de step.",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    params: { type: "object", description: "Nouveaux paramètres." } 
                },
                required: ["engineId", "params"]
            }
        },
        { 
            name: "hypercube_read_face", 
            description: "Lit une face physique (Format Pro + Base64).",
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
            name: "hypercube_export_globals", 
            description: "Exporte toutes les variables globales de la simulation.",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" } },
                required: ["engineId"]
            }
        },
        { 
            name: "hypercube_inject", 
            description: "Injecte des données via Point/Region/Mask.",
            inputSchema: {
                type: "object",
                properties: { 
                    engineId: { type: "string" }, 
                    faceName: { type: "string" },
                    data: { description: "Données selon le mode (Object pour region/point, String pour mask)." },
                    mode: { type: "string", enum: ["point", "region", "mask"], default: "point" },
                    x: { type: "number" }, y: { type: "number" }, z: { type: "number", default: 0 }
                },
                required: ["engineId", "faceName", "data"]
            }
        },
        { 
            name: "hypercube_info", 
            description: "Découverte: Détails complets d'une instance (Léger).",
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
            description: "Enregistre un nouveau kernel WGSL (JIT compatible).",
            inputSchema: {
                type: "object",
                properties: { engineId: { type: "string" }, name: { type: "string" }, wgsl: { type: "string" } },
                required: ["engineId", "name", "wgsl"]
            }
        }
    ]
}));

server.setRequestHandler(CallToolRequestSchema, async (request) => {
    const { name: toolName, arguments: args = {} } = request.params;
    const { engineId, faceName, steps, params, manifest, name, x, y, z = 0, data, mode, wgsl, innerOnly = true, autoStart = false } = args as any;

    try {
        if (toolName === "ping") return SUCCESS({ pong: true });
        
        if (toolName === "hypercube_create") {
            const session = await sessions.create(manifest, name);
            if (autoStart) {
                try {
                    await session.engine.step(1, session.manifest.config.params);
                    session.tick += 1;
                } catch (e: any) {
                    process.stderr.write(`[MCP] AutoStart warning: ${e.message}\n`);
                }
            }
            return SUCCESS({ 
                engineId: session.id, 
                mode: session.engine.isNative ? "Hardware" : "Mock",
                label: session.customLabel || session.manifest.engine.label,
                tick: session.tick
            });
        }

        if (toolName === "hypercube_list") {
            return SUCCESS({ sessions: sessions.list() });
        }

        const session = sessions.get(engineId);
        if (!session) {
            return FAILURE(`Engine not found: ${engineId}`, "ENGINE_NOT_FOUND");
        }

        if (toolName === "hypercube_destroy") {
            sessions.destroy(engineId);
            return SUCCESS({ engineId, destroyed: true });
        }

        if (toolName === "hypercube_set_params") {
            Object.assign(session.engine.params, params);
            return SUCCESS({ engineId, params: session.engine.params });
        }

        if (toolName === "hypercube_step") {
            const runParams = { ...session.manifest.config.params, ...params };
            const startTime = performance.now();
            await session.engine.step(steps, runParams);
            const durationMs = performance.now() - startTime;
            
            session.tick += steps;
            const { nx, ny, nz = 1 } = session.manifest.config.dimensions;
            const mlups = (steps * nx * ny * nz) / (durationMs * 1000);
            
            return SUCCESS({ engineId, tick: session.tick, durationMs, mlups });
        }

        if (toolName === "hypercube_read_face") {
            await session.engine.io.syncToHost();
            const raw = innerOnly 
                ? session.engine.io.readInnerFace(ChunkId.FIRST, faceName)
                : session.engine.io.readFaceRaw(ChunkId.FIRST, faceName);
            
            const stats = await session.engine.io.getFieldStats(faceName);
            const base64 = Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength).toString('base64');
            
            return SUCCESS({
                engineId,
                face: faceName,
                innerOnly,
                dimensions: session.manifest.config.dimensions,
                data: base64,
                stats,
                byteLength: raw.byteLength
            });
        }

        if (toolName === "hypercube_get_stats") {
            const stats = await session.engine.io.getFieldStats(faceName);
            return SUCCESS({ engineId, face: faceName, stats });
        }

        if (toolName === "hypercube_export_globals") {
            const globals: Record<string, any> = {};
            const globalNames = session.manifest.engine.globals?.map((g: any) => g.name) || [];
            
            for (const gName of globalNames) {
                const val = await session.engine.io.readGlobal(gName);
                globals[gName] = val[0]; // Assume scalar for standard monitor
            }
            
            return SUCCESS({ engineId, globals, tick: session.tick });
        }

        if (toolName === "hypercube_inject") {
            const { nx, ny, nz = 1 } = session.manifest.config.dimensions;
            await session.engine.io.syncToHost();
            const current = session.engine.io.readInnerFace(ChunkId.FIRST, faceName);
            const copy = new Float32Array(current);

            if (mode === "point") {
                const idx = z * (nx * ny) + y * nx + x;
                copy[idx] = data.value;
            } else if (mode === "region") {
                const { bounds, value: rVal } = data;
                for (let iz = bounds.z?.[0] ?? 0; iz <= (bounds.z?.[1] ?? 0); iz++) {
                    for (let iy = bounds.y[0]; iy <= bounds.y[1]; iy++) {
                        for (let ix = bounds.x[0]; ix <= bounds.x[1]; ix++) {
                            const idx = iz * (nx * ny) + iy * nx + ix;
                            if (idx >= 0 && idx < copy.length) copy[idx] = rVal;
                        }
                    }
                }
            } else if (mode === "mask") {
                const bufferData = Buffer.from(data, 'base64');
                const maskArray = new Float32Array(bufferData.buffer, bufferData.byteOffset, bufferData.byteLength / 4);
                if (maskArray.length !== copy.length) throw new Error(`Mask size mismatch`);
                copy.set(maskArray);
            }

            session.engine.io.writeInnerFace(ChunkId.FIRST, faceName, copy, 0);
            session.engine.io.writeInnerFace(ChunkId.FIRST, faceName, copy, 1);
            session.engine.io.syncToDevice();
            return SUCCESS({ engineId, mode, face: faceName });
        }

        if (toolName === "hypercube_info") {
            const manifest = session.manifest;
            const faces = manifest.engine.faces || [];
            const globals = manifest.engine.globals || [];
            
            const result = {
                engineId: session.id,
                label: session.customLabel || manifest.engine.label || "Unnamed",
                tick: Number(session.tick),
                dimensions: manifest.config.dimensions,
                availableFaces: faces.map((f: any) => f.name),
                availableGlobals: globals.map((g: any) => g.name),
                isNative: !!session.engine.isNative,
                createdAt: new Date(session.createdAt).toISOString()
            };
            
            return SUCCESS(result);
        }

        if (toolName === "hypercube_list_kernels") {
            return SUCCESS({ engineId, kernels: Object.keys(session.kernels) });
        }

        if (toolName === "hypercube_register_kernel") {
            const kName = args.name as string;
            const audit = WgslAudit.audit(wgsl);
            if (!audit.valid) {
                return FAILURE(`WGSL Audit failed: ${audit.errors.join(' | ')}`, "INVALID_WGSL_ERROR");
            }
            const kernels: Record<string, string> = { ...session.kernels, [kName]: wgsl };
            await session.engine.use(kernels);
            session.kernels = kernels;
            return SUCCESS({ engineId, kernel: kName, status: "Compiled" });
        }

        return FAILURE(`Tool ${toolName} not implemented or unknown.`, "TOOL_NOT_FOUND");
    } catch (e: any) {
        return FAILURE(e.message, "INTERNAL_ERROR");
    }
});

const transport = new StdioServerTransport();
server.connect(transport).catch(e => console.error(e));
