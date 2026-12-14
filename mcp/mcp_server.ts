import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { SessionManager, DEFAULT_MCP_READ_MAX_BYTES, HARD_MCP_READ_MAX_BYTES, MAX_MCP_SAMPLE_POINTS, MAX_MCP_SWEEP_RUNS, MAX_MCP_WRITE_BYTES } from "./SessionManager.js";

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
            description: "Crée une simulation à partir d'un shader WGSL avec directives //@grid, //@face, //@rule. Exécute automatiquement //@rule init au spawn sauf si autoInit=false.",
            inputSchema: {
                type: "object",
                properties: {
                    shader: { type: "string", description: "Source WGSL avec directives souveraines." },
                    topology: { type: "object", description: "Surcharges optionnelles {nx, ny, nz}" },
                    autoInit: { type: "boolean", default: true, description: "Exécuter automatiquement @rule init au spawn." }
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
            name: "hypercube_init",
            description: "Exécute une règle d'initialisation (@rule init ou nom personnalisé) une fois sur le GPU sans casser le batching.",
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    ruleName: { type: "string", default: "init", description: "Nom de la règle à exécuter (défaut: 'init')." },
                    params: { type: "object", description: "Surcharges de paramètres optionnelles." }
                },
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
            name: "hypercube_write_face",
            description: `Injecte des données f32 dans une face depuis Base64 ('data') ou un tableau JSON ('values'). Plafond ${MAX_MCP_WRITE_BYTES} octets.`,
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    faceName: { type: "string" },
                    data: { type: "string", description: "Float32Array encodé en Base64." },
                    values: { type: "array", items: { type: "number" }, description: "Tableau de flottants (taille = nx*ny*nz)." },
                    component: { type: "number", default: 0 },
                    fillAllSlots: { type: "boolean", default: true }
                },
                required: ["engineId", "faceName"]
            }
        },
        {
            name: "hypercube_read_face",
            description: `Lit les statistiques d'une face (includeData=false par défaut). Supporte region, stride et maxBytes (défaut ${DEFAULT_MCP_READ_MAX_BYTES}, max ${HARD_MCP_READ_MAX_BYTES}) lorsque includeData=true.`,
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    faceName: { type: "string" },
                    component: { type: "number", default: 0 },
                    includeData: { type: "boolean", default: false, description: "Si true, inclut le payload Base64 f32 (plafonné par maxBytes)." },
                    region: {
                        type: "object",
                        description: "Sous-région {x, y, z, nx, ny, nz}.",
                        properties: {
                            x: { type: "number" }, y: { type: "number" }, z: { type: "number" },
                            nx: { type: "number" }, ny: { type: "number" }, nz: { type: "number" }
                        }
                    },
                    stride: { description: "Pas de sous-échantillonnage entier ou {x, y, z} (>= 1)." },
                    maxBytes: { type: "number", default: DEFAULT_MCP_READ_MAX_BYTES }
                },
                required: ["engineId", "faceName"]
            }
        },
        {
            name: "hypercube_read_global",
            description: "Lit une variable globale GPU déclarée via //@global.",
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    globalName: { type: "string" }
                },
                required: ["engineId", "globalName"]
            }
        },
        {
            name: "hypercube_sample",
            description: `Échantillonne directement 1 à ${MAX_MCP_SAMPLE_POINTS} cellules (x, y, z) d'une face en VRAM sans transférer la grille complète.`,
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    faceName: { type: "string" },
                    component: { type: "number", default: 0 },
                    points: {
                        type: "array",
                        items: {
                            type: "object",
                            properties: { x: { type: "number" }, y: { type: "number" }, z: { type: "number" } },
                            required: ["x", "y"]
                        }
                    }
                },
                required: ["engineId", "faceName", "points"]
            }
        },
        {
            name: "hypercube_verify",
            description: "Vérifie stabilité (NaN/Inf/divergence + pas exact d'explosion), dérive de quantité conservée (masse/énergie) et optionnellement convergence à deux résolutions.",
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    face: { type: "string", description: "Nom de la face à vérifier." },
                    steps: { type: "number", description: "Nombre de pas à exécuter et vérifier." },
                    component: { type: "number", default: 0 },
                    checkEvery: { type: "number", description: "Fréquence de contrôle en pas (1 = détection au tick exact)." },
                    maxAbs: { type: "number", default: 1e6, description: "Seuil de divergence absolue." },
                    checkConservation: { type: "boolean", default: true },
                    conservedFace: { type: "string", description: "Face pour le bilan de conservation (défaut: face)." },
                    conservedGlobal: { type: "string", description: "Global scalaire pour le bilan de conservation (optionnel)." },
                    conservationTol: { type: "number", description: "Tolérance relative optionnelle sur la dérive." },
                    compareResolution: {
                        type: "object",
                        description: "Test de convergence à résolution fine {factor, stepsMultiplier, sampleGrid, initRule, params}.",
                        properties: {
                            factor: { type: "number", default: 2 },
                            stepsMultiplier: { type: "number", default: 4 },
                            sampleGrid: { type: "number", default: 4 },
                            initRule: { type: "string" },
                            params: { type: "object" }
                        }
                    }
                },
                required: ["engineId", "face", "steps"]
            }
        },
        {
            name: "hypercube_sweep",
            description: `Balayage paramétrique (jusqu'à ${MAX_MCP_SWEEP_RUNS} configurations) retournant uniquement un tableau de métriques scalaires (zéro champ transféré).`,
            inputSchema: {
                type: "object",
                properties: {
                    engineId: { type: "string" },
                    runs: { type: "array", items: { type: "object" }, description: "Liste explicite de dictionnaires de paramètres." },
                    grid: { type: "object", description: "Grille cartésienne { paramName: [v1, v2, ...] }." },
                    steps: { type: "number", description: "Nombre de pas par configuration." },
                    initRule: { type: "string", description: "Règle d'initialisation GPU entre runs (défaut: 'init', sinon snapshot initial)." },
                    metrics: {
                        type: "object",
                        description: "Métriques scalaires à collecter : {faces, sums, globals, samples, maxAbs}.",
                        properties: {
                            faces: { type: "array", items: { type: "string" } },
                            sums: { type: "array", items: { type: "string" } },
                            globals: { type: "array", items: { type: "string" } },
                            samples: { type: "array", items: { type: "object" } },
                            maxAbs: { type: "number" }
                        }
                    }
                },
                required: ["engineId", "steps", "metrics"]
            }
        },
        {
            name: "hypercube_info",
            description: "Détails techniques (tick, batched, storageMode, topologie, faces, globals, rules, directives).",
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
    const a = args as any;

    try {
        if (name === "ping") return { content: [{ type: "text", text: "PONG" }] };

        if (name === "hypercube_spawn") {
            const session = await sessions.spawn(a.shader, a.topology, { autoInit: a.autoInit });
            const info = sessions.info(session.id);
            return {
                content: [{
                    type: "text",
                    text: JSON.stringify({
                        id: session.id,
                        tick: info.tick,
                        batched: info.batched,
                        storageMode: info.storageMode,
                        topology: info.topology,
                        rules: info.rules
                    })
                }]
            };
        }

        if (name === "hypercube_list") {
            return { content: [{ type: "text", text: JSON.stringify(sessions.list(), null, 2) }] };
        }

        const engineId = a.engineId;
        if (!engineId || !sessions.get(engineId)) {
            throw new Error(`Engine not found: ${engineId}`);
        }

        if (name === "hypercube_destroy") {
            sessions.destroy(engineId);
            return { content: [{ type: "text", text: `Engine ${engineId} destroyed.` }] };
        }

        if (name === "hypercube_init") {
            const ruleName = a.ruleName || "init";
            await sessions.init(engineId, ruleName, a.params);
            return { content: [{ type: "text", text: JSON.stringify({ initialized: ruleName, tick: sessions.info(engineId).tick }) }] };
        }

        if (name === "hypercube_step") {
            const steps = a.steps ?? 1;
            await sessions.step(engineId, steps, a.params);
            return { content: [{ type: "text", text: JSON.stringify({ executed: steps, tick: sessions.info(engineId).tick }) }] };
        }

        if (name === "hypercube_write_face") {
            const res = await sessions.writeFace(engineId, a.faceName, {
                data: a.data,
                values: a.values,
                component: a.component,
                fillAllSlots: a.fillAllSlots
            });
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_read_face") {
            const res = await sessions.readFace(engineId, a.faceName, {
                includeData: a.includeData,
                component: a.component,
                region: a.region,
                stride: a.stride,
                maxBytes: a.maxBytes
            });
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_read_global") {
            const res = await sessions.readGlobal(engineId, a.globalName);
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_sample") {
            const res = await sessions.sample(engineId, a.faceName, a.points, a.component ?? 0);
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_verify") {
            const res = await sessions.verify(engineId, {
                face: a.face,
                steps: a.steps,
                component: a.component,
                checkEvery: a.checkEvery,
                maxAbs: a.maxAbs,
                checkConservation: a.checkConservation,
                conservedFace: a.conservedFace,
                conservedGlobal: a.conservedGlobal,
                conservationTol: a.conservationTol,
                compareResolution: a.compareResolution
            });
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_sweep") {
            const res = await sessions.sweep(engineId, {
                runs: a.runs,
                grid: a.grid,
                steps: a.steps,
                initRule: a.initRule,
                metrics: a.metrics || {}
            });
            return { content: [{ type: "text", text: JSON.stringify(res) }] };
        }

        if (name === "hypercube_info") {
            return { content: [{ type: "text", text: JSON.stringify(sessions.info(engineId), null, 2) }] };
        }

        throw new Error(`Tool ${name} unknown.`);
    } catch (e: any) {
        const payload: any = { error: e?.message || String(e) };
        if (Array.isArray(e?.wgslDiagnostics) && e.wgslDiagnostics.length > 0) {
            payload.diagnostics = e.wgslDiagnostics;
        }
        return { content: [{ type: "text", text: JSON.stringify(payload) }], isError: true };
    }
});

const transport = new StdioServerTransport();
server.connect(transport).catch(noop);
