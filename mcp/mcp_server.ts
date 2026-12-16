import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
    CallToolRequestSchema,
    ListResourcesRequestSchema,
    ListToolsRequestSchema,
    ReadResourceRequestSchema
} from "@modelcontextprotocol/sdk/types.js";

declare const __HYPERCUBE_VIEWER_HTML__: string | undefined;

const VIEWER_URI = "ui://hypercube/viewer.html";
const VIEWER_MIME = "text/html;profile=mcp-app";

function loadViewerHtml(): string {
    if (process.env.HYPERCUBE_VIEWER_HTML && fs.existsSync(process.env.HYPERCUBE_VIEWER_HTML)) {
        return fs.readFileSync(process.env.HYPERCUBE_VIEWER_HTML, "utf8");
    }
    if (typeof __HYPERCUBE_VIEWER_HTML__ === "string" && __HYPERCUBE_VIEWER_HTML__.length > 0) {
        return __HYPERCUBE_VIEWER_HTML__;
    }
    const here = path.dirname(fileURLToPath(import.meta.url));
    const fallback = [path.resolve(here, "viewer.html"), path.resolve(here, "../dist/viewer.html")].find(p => fs.existsSync(p));
    if (fallback) return fs.readFileSync(fallback, "utf8");
    return "<!DOCTYPE html><html><body><p>Run npm run build:mcp to build the Hypercube Viewer UI.</p></body></html>";
}
import {
    SessionManager,
    DEFAULT_MCP_READ_MAX_BYTES,
    HARD_MCP_READ_MAX_BYTES,
    MAX_MCP_SAMPLE_POINTS,
    MAX_MCP_SWEEP_RUNS,
    MAX_MCP_WRITE_BYTES,
    MAX_MCP_STEPS,
    MAX_MCP_CALL_TIME_MS,
    MAX_MCP_SWEEP_SNAPSHOT_BYTES,
    MAX_MCP_RECORD_SAMPLES
} from "./SessionManager.js";

/**
 * MCP SERVER [v8.0-core]
 * Process-isolated stdio transport: native C++ Dawn logs (fd 1) are routed to stderr (fd 2),
 * while JSON-RPC frames travel exclusively over dedicated fd 3 -> parent stdout.
 */
if (process.env.HYPERCUBE_MCP_WORKER !== "1") {
    const child = spawn(process.execPath, process.argv.slice(1), {
        stdio: ["pipe", 2, 2, "pipe"],
        env: { ...process.env, HYPERCUBE_MCP_WORKER: "1" },
        windowsHide: true
    });

    process.stdin.pipe(child.stdin!);
    const rpcFromChild = child.stdio[3] as NodeJS.ReadableStream | null;
    if (rpcFromChild) {
        rpcFromChild.pipe(process.stdout);
    }

    child.on("close", (code, signal) => {
        if (signal) process.kill(process.pid, signal);
        else process.exit(code ?? 0);
    });
    child.on("error", (err) => {
        process.stderr.write(`[hypercube-mcp] Failed to launch isolated worker: ${err.message}\n`);
        process.exit(1);
    });
    process.on("SIGINT", () => child.kill("SIGINT"));
    process.on("SIGTERM", () => child.kill("SIGTERM"));
} else {
    startWorker();
}

const HELP_SECTIONS: Record<string, string> = {
    directives: [
        "## Directives WGSL (strictement en commentaires `// @...`, jamais en attributs WGSL)",
        "- `// @grid NxM` ou `// @grid NxMxP` (ex: `// @grid 80x48`)",
        "- `// @chunks CxCy[xCz]` (optionnel, défaut 1x1)",
        "- `// @ghosts 0` (inline `read_bc_*`) ou `1` (halo GPU)",
        "- `// @face <name> scalar|vec2|vec4|f16x2|f16x4|u32|i32|atomic_f32 [pingpong|triple]`",
        "- `// @param <name> <default> [min, max, step]`",
        "- `// @global <name> f32|i32|atomic_f32 [count]`",
        "- `// @rule init fn <entryInit>` (exécuté au spawn et via `hypercube_init`, exclu de `step()`, préserve le batching)",
        "- `// @rule <name> fn <entryStep>` (règles exécutées dans l'ordre à chaque `step()`)"
    ].join("\n"),
    boundaries: [
        "## Conditions aux limites (`// @boundary`)",
        "- Syntaxe: `// @boundary [face] all|left|right|top|bottom|front|back <role> [value]`",
        "- Rôles: `periodic`, `neumann`, `symmetry`, `wall`, `dirichlet`, `outflow`, `clamped`, `absorbing`.",
        "- ATTENTION: `wall` effectue une réflexion antisymétrique (`-inner`, vitesses no-slip). Pour un scalaire à flux nul (densité, température, pression), utiliser `neumann 0` ou `symmetry`."
    ].join("\n"),
    accessors: [
        "## Accesseurs WGSL générés (2D: `(x, y)`, 3D: `(x, y, z)`, coordonnées `u32`, `read_bc_*` en `i32`)",
        "- Scalaires: `read_<f>(x, y)` / `write_<f>(x, y, val)` / `read_bc_<f>(ix, iy)`",
        "- `vec2` / `vec4`: `read_vec_<f>(x, y)` / `write_vec_<f>(x, y, vec)` OU indexé par composante `read_<f>(x, y, comp)` / `write_<f>(x, y, comp, val)`",
        "- Paramètres: `get_params().<name>` (ne pas indexer `uniforms.params` manuellement)",
        "- Globaux: `read_global_<g>(idx)` / `write_global_<g>(idx, val)` / `atomicAdd_global_<g>(idx, val)` (`idx: u32`, `val: f32`). Pour `i32`/`atomic_i32` sans perte de précision au-delà de 2^24, utiliser `read_global_i32_<g>(idx) -> i32`, `write_global_i32_<g>(idx, val: i32)`, `atomicAdd_global_i32_<g>(idx, val: i32) -> i32`. Les globaux `f32`/`i32` persistent entre les pas ; `atomic_f32`/`atomic_i32` sont remis à 0 en début de chaque pas.",
        "- Multi-règles: les faces `pingpong` basculent une fois en fin de step; les faces sans `pingpong` sont immédiatement visibles par la règle suivante du même step.",
        "- Workgroup: `@workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, 1)` (ou `HYPERCUBE_WG_Z` en 3D); bornes: `uniforms.nx`, `uniforms.ny`, `uniforms.nz`; compteur: `uniforms.tick` (ne pas tester `uniforms.tick == 0u` dans une règle step — utiliser `@rule init`)."
    ].join("\n"),
    verify: [
        "## Vérification (`hypercube_verify`)",
        "- Détecte NaN, Inf, divergence (`maxAbs`) avec tick exact d'explosion (`checkEvery=1`), dérive de conservation (`conservationTol`), et régime (`steadyState.regime`: `steady` sur variation L2 <= `steadyStateTol` [défaut `1e-4`] sans croissance des fluctuations ; `periodic` exige >= 6 points, >= 4 passages par la moyenne [~2 périodes] sur sonde spatiale `probePoint`, enveloppe d'écart-type des fluctuations stable <= `periodicTol` [défaut `0.05`], non-monotonie, `growingFluctuations=false` ET pic d'autocorrélation `maxAutocorrPeak >= 0.5` ; `stationary` si statistiques d'ordre 2 stationnaires sans cohérence périodique [bruit/turbulence] ; sinon `transient`).",
        "- ATTENTION `clamp(...)` : un `clamp(x, lo, hi)` dans le noyau WGSL borne `maxAbs` et masque les divergences numériques/CFL vis-à-vis de `verify`. Pour valider la stabilité numérique, tester sans `clamp` artificiel ou compter les saturations dans un `@global`.",
        "- `compareResolution`: par défaut `factor=2, stepsMultiplier=4` (diffusion parabolique dt ~ dx^2). Pour advection/ondes hyperboliques CFL, passer `stepsMultiplier: 2` et `params: { dt: dt / 2 }`."
    ].join("\n"),
    sweep: [
        "## Balayage paramétrique (`hypercube_sweep`)",
        "- Paramètres: `runs: [{ param: val }]` OU `grid: { param: [v1, v2] }` (<= " + MAX_MCP_SWEEP_RUNS + " configs), `steps` (<= " + MAX_MCP_STEPS + "), `initRule?` (défaut `'init'`), `timeoutMs?` (défaut " + MAX_MCP_CALL_TIME_MS + " ms), `steadyStateTol?` (défaut `1e-4`), `paramUncertainties?` (hypothèses utilisateur d'incertitude relative `delta_p/p`, ex: `{ feed: 0.5, kill: 0.01 }`), snapshot max " + Math.round(MAX_MCP_SWEEP_SNAPSHOT_BYTES / (1024 * 1024)) + " MiB.",
        "- `metrics` (obligatoire, clés strictes): `{ faces?: [\"u\"], sums?: [\"u\"], globals?: [\"g\"], samples?: [{ face: \"u\", points: [{ x: 4, y: 4 }], component?: 0 }], maxAbs?: 1e6 }`.",
        "- Calcule automatiquement `sensitivity` (`elasticityType: 'secant'`) : fourchette `[min, max]` et classe les hypothèses par élasticité sécante ceteris-paribus (`|elasticity|`), ou par impact pondéré `|elasticity| * relUncertainty` si `paramUncertainties` est fourni (`uncertaintySource: 'user_assumption'`, avec `extrapolatesBeyondTestedRange` / `uncertaintyWarning` dès que `delta_p/p` dépasse la demi-plage testée).",
        "- Attention : l'élasticité calculée est une élasticité sécante sur l'intervalle testé (pas une dérivée locale) ; sur une réponse non linéaire, sa valeur dépend de la plage choisie. `regimeSummary` vérifie la queue de chaque run (`tailSteps` = 10 % des pas, <= 256) et signale si les runs sont encore `transient`.",
        "- Réinitialise entre chaque run (`initRule` ou snapshot) et restaure intégralement faces, paramètres, tick/parité et globales d'origine en fin de balayage.",
        "- Note: les résultats de modèles simplifiés (foule, incendie, inondation) sont illustratifs et non prédictifs pour la sécurité."
    ].join("\n"),
    protocol: [
        "## Protocole de validation (restitution scientifique rigoureuse)",
        "1. Régime : ne jamais annoncer `steady`, `periodic`, `stationary`, `laminaire` ou `chaotique` sans l'avoir vérifié par `hypercube_verify` (ou `hypercube_record` pour une période).",
        "2. Références : pour toute valeur de référence physique ou numérique (ex. $C_d$, $St$, $Re_c$), citer explicitement la source (auteur, année, géométrie) ; sinon écrire explicitement « non sourcé ».",
        "3. Stabilité vs précision : distinguer explicitement la stabilité numérique (`stable: true`, absence de NaN/Inf/divergence) de la précision physique (erreur de schéma, blocage de canal, compressibilité $Ma$, convergence `compareResolution`).",
        "4. Séries temporelles : pour toute période, fréquence ou moyenne temporelle, préférer `hypercube_record` en un appel et indiquer systématiquement la fréquence d'échantillonnage (`every`), la durée de la fenêtre (`windowSteps`) et le nombre de cycles observés (`cyclesObserved`).",
        "5. Masquage et extrapolation : signaler tout `clamp(...)` dans le noyau (masque les divergences CFL vis-à-vis de `verify`), distinguer les incertitudes fournies par l'utilisateur (`user_assumption`) des résultats mesurés, et signaler toute extrapolation au-delà de la plage testée.",
        "6. Transitoires : si `sweep.regimeSummary.allSteady` est `false`, indiquer explicitement que les élasticités sécantes décrivent un transitoire et non un régime établi."
    ].join("\n")
};

function getHelpText(topic?: string): string {
    const key = (topic || "all").toLowerCase().trim();
    if (key === "wgsl") {
        return [HELP_SECTIONS.directives, HELP_SECTIONS.boundaries, HELP_SECTIONS.accessors].join("\n\n");
    }
    if (key in HELP_SECTIONS) return HELP_SECTIONS[key];
    return Object.values(HELP_SECTIONS).join("\n\n");
}

function startWorker(): void {
    const noop = () => {};
    console.log = noop;
    console.info = noop;
    console.debug = noop;
    console.warn = noop;

    const server = new Server(
        { name: "hypercube-gpu-core", version: "8.0.0" },
        { capabilities: { tools: {}, resources: {} } }
    );

    const sessions = new SessionManager();
    const rpcOut = fs.createWriteStream("", { fd: 3, autoClose: false });

    let inFlight = 0;
    let stdinEnded = false;
    let shutdownTimer: ReturnType<typeof setTimeout> | null = null;
    let shuttingDown = false;
    let toolQueue: Promise<void> = Promise.resolve();

    const enqueueTool = <T>(fn: () => Promise<T>): Promise<T> => {
        const next = toolQueue.then(fn, fn);
        toolQueue = next.then(() => undefined, () => undefined);
        return next;
    };

    const scheduleShutdownIfIdle = () => {
        if (!stdinEnded || inFlight > 0 || shuttingDown) return;
        if (shutdownTimer) clearTimeout(shutdownTimer);
        shutdownTimer = setTimeout(() => {
            if (!stdinEnded || inFlight > 0 || shuttingDown) return;
            shuttingDown = true;
            sessions.shutdown();
            rpcOut.end(() => process.exit(0));
            setTimeout(() => process.exit(0), 250).unref();
        }, 30);
    };

    const enterRequest = () => {
        inFlight++;
        if (shutdownTimer) {
            clearTimeout(shutdownTimer);
            shutdownTimer = null;
        }
    };
    const leaveRequest = () => {
        inFlight = Math.max(0, inFlight - 1);
        scheduleShutdownIfIdle();
    };

    process.stdin.on("end", () => {
        stdinEnded = true;
        scheduleShutdownIfIdle();
    });

    server.setRequestHandler(ListResourcesRequestSchema, async () => {
        enterRequest();
        try {
            return {
                resources: [
                    {
                        uri: VIEWER_URI,
                        name: "Hypercube GPU Viewer",
                        description: "Interactive simulation viewer with live canvas, colormaps, 3D sliceZ, @param sliders, and verify.",
                        mimeType: VIEWER_MIME,
                        _meta: { ui: { prefersBorder: false } }
                    }
                ]
            };
        } finally {
            leaveRequest();
        }
    });

    server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
        enterRequest();
        try {
            if (request.params.uri !== VIEWER_URI) {
                throw new Error(`Unknown resource URI: ${request.params.uri}`);
            }
            return {
                contents: [
                    {
                        uri: VIEWER_URI,
                        mimeType: VIEWER_MIME,
                        text: loadViewerHtml(),
                        _meta: { ui: { prefersBorder: false } }
                    }
                ]
            };
        } finally {
            leaveRequest();
        }
    });

    server.setRequestHandler(ListToolsRequestSchema, async () => {
        enterRequest();
        try {
            return {
        tools: [
            { name: "ping", description: "Vérifie la connectivité.", inputSchema: { type: "object", properties: {} } },
            {
                name: "hypercube_help",
                description: "Référence WGSL des directives `// @...`, accesseurs, CL, verify, sweep et protocole de validation.",
                inputSchema: {
                    type: "object",
                    properties: {
                        topic: {
                            type: "string",
                            enum: ["all", "wgsl", "directives", "boundaries", "accessors", "verify", "sweep", "protocol"],
                            default: "wgsl"
                        }
                    }
                }
            },
            { name: "hypercube_list", description: "Liste les simulations actives.", inputSchema: { type: "object", properties: {} } },
            {
                name: "hypercube_spawn",
                description: "Crée une simulation GPU depuis WGSL à directives `// @...` (appeler `hypercube_help('wgsl')` si besoin). Exécute `// @rule init` au spawn sauf si autoInit=false.",
                inputSchema: {
                    type: "object",
                    properties: {
                        shader: { type: "string", description: "Source WGSL avec directives `// @...`." },
                        topology: { type: "object", description: "Surcharges {nx, ny, nz}." },
                        autoInit: { type: "boolean", default: true }
                    },
                    required: ["shader"]
                }
            },
            {
                name: "hypercube_destroy",
                description: "Libère les ressources GPU d'une simulation.",
                inputSchema: { type: "object", properties: { engineId: { type: "string" } }, required: ["engineId"] }
            },
            {
                name: "hypercube_init",
                description: "Exécute `// @rule init fn <entry>` (ou règle nommée) une fois sans casser le batching.",
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        ruleName: { type: "string", default: "init" },
                        params: { type: "object" }
                    },
                    required: ["engineId"]
                }
            },
            {
                name: "hypercube_step",
                description: `Avance de N pas (1..${MAX_MCP_STEPS}, découpé anti-TDR, budget temps ${MAX_MCP_CALL_TIME_MS} ms).`,
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        steps: { type: "number", default: 1 },
                        params: { type: "object" },
                        timeoutMs: { type: "number" }
                    },
                    required: ["engineId"]
                }
            },
            {
                name: "hypercube_write_face",
                description: `Injecte des f32 dans une face ('data' Base64 ou 'values' number[], max ${MAX_MCP_WRITE_BYTES} o).`,
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        faceName: { type: "string" },
                        data: { type: "string" },
                        values: { type: "array", items: { type: "number" } },
                        component: { type: "number", default: 0 },
                        fillAllSlots: { type: "boolean", default: true }
                    },
                    required: ["engineId", "faceName"]
                }
            },
            {
                name: "hypercube_read_face",
                description: `Lit les stats d'une face (includeData=false par défaut; si true: region/stride/maxBytes <= ${HARD_MCP_READ_MAX_BYTES}).`,
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        faceName: { type: "string" },
                        component: { type: "number", default: 0 },
                        includeData: { type: "boolean", default: false },
                        region: { type: "object" },
                        stride: {},
                        maxBytes: { type: "number", default: DEFAULT_MCP_READ_MAX_BYTES }
                    },
                    required: ["engineId", "faceName"]
                }
            },
            {
                name: "hypercube_read_global",
                description: "Lit une variable globale GPU déclarée via `// @global`.",
                inputSchema: {
                    type: "object",
                    properties: { engineId: { type: "string" }, globalName: { type: "string" } },
                    required: ["engineId", "globalName"]
                }
            },
            {
                name: "hypercube_sample",
                description: `Échantillonne 1..${MAX_MCP_SAMPLE_POINTS} cellules {x,y,z?} en VRAM sans transférer la grille.`,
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
                description: "Vérifie stabilité (NaN/Inf/divergence), conservation et convergence 2 résolutions (voir `hypercube_help('verify')`).",
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        face: { type: "string" },
                        steps: { type: "number" },
                        component: { type: "number", default: 0 },
                        checkEvery: { type: "number" },
                        maxAbs: { type: "number", default: 1e6 },
                        steadyStateTol: { type: "number", default: 1e-4 },
                        periodicTol: { type: "number", default: 0.05 },
                        probePoint: { type: "object", description: "Sonde spatiale {x, y, z?} pour vérifier les oscillations en régime périodique." },
                        checkConservation: { type: "boolean", default: true },
                        conservedFace: { type: "string" },
                        conservedGlobal: { type: "string" },
                        conservationTol: { type: "number" },
                        compareResolution: { type: "object" }
                    },
                    required: ["engineId", "face", "steps"]
                }
            },
            {
                name: "hypercube_sweep",
                description: `Balayage paramétrique (<= ${MAX_MCP_SWEEP_RUNS} runs) retournant des métriques scalaires (restaure l'état d'origine). Restitue une fourchette et classe les hypothèses par impact.`,
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        runs: { type: "array", items: { type: "object" }, description: "Liste de dicts { param: valeur }" },
                        grid: { type: "object", description: "Produit cartésien { param: [v1, v2] }" },
                        steps: { type: "number" },
                        initRule: { type: "string" },
                        timeoutMs: { type: "number" },
                        steadyStateTol: { type: "number", default: 1e-4 },
                        paramUncertainties: { type: "object", description: "Incertitudes relatives delta_p/p par paramètre (ex: { feed: 0.5, kill: 0.01 }) pour pondérer le classement." },
                        metrics: {
                            type: "object",
                            description: "{ faces?: string[], sums?: string[], globals?: string[], samples?: [{ face, points: [{x,y,z?}], component? }], maxAbs?: number }"
                        }
                    },
                    required: ["engineId", "steps", "metrics"]
                }
            },
            {
                name: "hypercube_record",
                description: `Enregistre une série temporelle (<= ${MAX_MCP_RECORD_SAMPLES} points) en un appel et renvoie période, amplitude et autocorrélation.`,
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        samples: { type: "number" },
                        every: { type: "number" },
                        sample: { type: "object" },
                        global: { type: "object" },
                        sum: { type: "string" },
                        faceAvg: { type: "string" },
                        params: { type: "object" },
                        timeoutMs: { type: "number" }
                    },
                    required: ["engineId", "samples", "every"]
                }
            },
            {
                name: "hypercube_render",
                description: "Ouvre/met à jour le viewer interactif MCP App (canvas temps réel, sliders @param, sliceZ 3D, Verify).",
                _meta: {
                    ui: { resourceUri: VIEWER_URI },
                    "com.google.antigravity/ui": {
                        entrypoints: [{ type: "aux_pane", title: "Hypercube Viewer", hideFloatingComposer: true }]
                    }
                },
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        faceName: { type: "string" },
                        colormap: { type: "string" },
                        sliceZ: { type: "number" },
                        component: { type: "number" },
                        steps: { type: "number" },
                        maxDim: { type: "number" }
                    }
                }
            },
            {
                name: "hypercube_render_frame",
                description: "App-only frame driver for Hypercube Viewer.",
                _meta: { ui: { visibility: ["app"] } },
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        faceName: { type: "string" },
                        colormap: { type: "string" },
                        sliceZ: { type: "number" },
                        component: { type: "number" },
                        steps: { type: "number" },
                        initRule: { type: "string" },
                        params: { type: "object" },
                        verify: { type: "boolean" },
                        maxDim: { type: "number" }
                    }
                }
            },
            {
                name: "hypercube_export_html",
                description: "Exporte une page HTML WebGPU autonome (canvas + sliders @param + Verify). Fournir outputPath pour embarquer le core sur disque.",
                inputSchema: {
                    type: "object",
                    properties: {
                        engineId: { type: "string" },
                        faceName: { type: "string" },
                        title: { type: "string" },
                        colormap: { type: "string" },
                        stepsPerFrame: { type: "number" },
                        disclaimer: { type: "string" },
                        outputPath: { type: "string" },
                        mode: { type: "string", enum: ["standalone", "cdn"] }
                    },
                    required: ["engineId"]
                }
            },
            {
                name: "hypercube_info",
                description: "Détails techniques (tick, batched, storageMode, topologie, faces, globals, rules, directives).",
                inputSchema: { type: "object", properties: { engineId: { type: "string" } }, required: ["engineId"] }
            }
        ]
            };
        } finally {
            leaveRequest();
        }
    });

    server.setRequestHandler(CallToolRequestSchema, (request) => enqueueTool(async () => {
        enterRequest();
        const { name, arguments: args = {} } = request.params;
        const a = args as any;

        try {
            if (name === "ping") return { content: [{ type: "text", text: "PONG" }] };
            if (name === "hypercube_help") return { content: [{ type: "text", text: getHelpText(a.topic) }] };

            if (name === "hypercube_spawn") {
                const session = await sessions.spawn(a.shader, a.topology, { autoInit: a.autoInit });
                const info = sessions.info(session.id);
                const directiveWarnings = info.report?.errors || [];
                return {
                    content: [{
                        type: "text",
                        text: JSON.stringify({
                            engineId: session.id,
                            id: session.id,
                            tick: info.tick,
                            batched: info.batched,
                            storageMode: info.storageMode,
                            topology: info.topology,
                            rules: info.rules,
                            ...(directiveWarnings.length > 0 ? { directiveWarnings } : {})
                        })
                    }]
                };
            }

            if (name === "hypercube_list") {
                return { content: [{ type: "text", text: JSON.stringify(sessions.list(), null, 2) }] };
            }

            if (name === "hypercube_render" || name === "hypercube_render_frame") {
                const frame = await sessions.renderFrame(a.engineId, {
                    faceName: a.faceName,
                    component: a.component,
                    sliceZ: a.sliceZ,
                    steps: a.steps,
                    initRule: a.initRule,
                    params: a.params,
                    colormap: a.colormap,
                    maxDim: a.maxDim,
                    verify: a.verify
                });
                const summary = frame.empty
                    ? { empty: true, sessions: frame.sessions }
                    : {
                        engineId: frame.engineId,
                        face: frame.face,
                        dimensions: frame.dimensions,
                        viewSize: `${frame.width}x${frame.height}`,
                        sliceZ: frame.sliceZ,
                        tick: frame.tick,
                        colormap: frame.colormap,
                        stats: frame.stats,
                        ...(frame.verify ? { verify: frame.verify } : {})
                    };
                return {
                    content: [{ type: "text", text: JSON.stringify(summary) }],
                    structuredContent: frame as unknown as Record<string, unknown>
                };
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
                await sessions.step(engineId, steps, a.params, a.timeoutMs);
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
                    steadyStateTol: a.steadyStateTol,
                    periodicTol: a.periodicTol,
                    probePoint: a.probePoint,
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
                    timeoutMs: a.timeoutMs,
                    steadyStateTol: a.steadyStateTol,
                    paramUncertainties: a.paramUncertainties,
                    metrics: a.metrics || {}
                });
                return { content: [{ type: "text", text: JSON.stringify(res) }] };
            }

            if (name === "hypercube_record") {
                const res = await sessions.record(engineId, {
                    samples: a.samples,
                    every: a.every,
                    sample: a.sample,
                    global: a.global,
                    sum: a.sum,
                    faceAvg: a.faceAvg,
                    params: a.params,
                    timeoutMs: a.timeoutMs
                });
                return { content: [{ type: "text", text: JSON.stringify(res) }] };
            }

            if (name === "hypercube_export_html") {
                const res = await sessions.exportHtml(engineId, {
                    faceName: a.faceName,
                    title: a.title,
                    colormap: a.colormap,
                    stepsPerFrame: a.stepsPerFrame,
                    disclaimer: a.disclaimer,
                    outputPath: a.outputPath,
                    mode: a.mode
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
        } finally {
            leaveRequest();
        }
    }));

    const transport = new StdioServerTransport(process.stdin, rpcOut);
    server.connect(transport).catch(noop);
}
