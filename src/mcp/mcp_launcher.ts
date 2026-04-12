/**
 * MCP Launcher — Stdio isolation wrapper.
 * 
 * Spawns the MCP server as a child process with stdout piped.
 * Filters out native Dawn/WebGPU diagnostic output that would
 * otherwise corrupt the JSON-RPC stream.
 * 
 * stdin:  inherited (client → child directly)
 * stdout: piped + filtered (child → filter → client)
 * stderr: inherited (logs + Dawn noise → client stderr)
 */
import { spawn } from 'node:child_process';
import { dirname, join } from 'node:path';

// Resolve server path relative to the launcher's own location.
// process.argv[1] is always the absolute path to the running script.
const launcherDir = dirname(process.argv[1]);
const serverScript = join(launcherDir, 'mcp_server.min.js');

const child = spawn(process.execPath, [serverScript], {
    stdio: ['inherit', 'pipe', 'inherit'],
    env: { ...process.env },
    cwd: join(launcherDir, '..')
});

let buffer = '';

child.stdout.on('data', (chunk: Buffer) => {
    const data = chunk.toString();
    buffer += data;

    // MCP JSON-RPC messages typically start with { or use Content-Length framing.
    // If the buffer contains a complete JSON object or framing header, we attempt to pass it.
    // However, native noise can be interleaved. We prioritize valid JSON-RPC detection.
    
    let lastProcessedIndex = 0;
    
    // Check for Content-Length framing (Standard MCP/LSP)
    const clMatch = buffer.match(/Content-Length: (\d+)\r\n\r\n/);
    if (clMatch) {
        const length = parseInt(clMatch[1], 10);
        const headerEnd = buffer.indexOf('\r\n\r\n') + 4;
        if (buffer.length >= headerEnd + length) {
            const message = buffer.slice(0, headerEnd + length);
            process.stdout.write(message);
            buffer = buffer.slice(headerEnd + length);
            return;
        }
    }

    // Check for simple JSON object framing
    const trimBuf = buffer.trim();
    if (trimBuf.startsWith('{') && trimBuf.endsWith('}')) {
        try {
            JSON.parse(trimBuf); // Validate it's complete JSON
            process.stdout.write(buffer);
            buffer = '';
            return;
        } catch (e) {
            // Incomplete JSON, wait for more data
        }
    }

    // If the buffer doesn't look like JSON/framing and is growing, 
    // it's likely native noise. Flush non-JSON lines to stderr.
    const lines = buffer.split('\n');
    if (lines.length > 1) {
        for (let i = 0; i < lines.length - 1; i++) {
            const line = lines[i];
            if (!line.trim().startsWith('{') && !line.includes('Content-Length')) {
                process.stderr.write(`[NATIVE-LOG] ${line}\n`);
                buffer = buffer.slice(line.length + 1);
            }
        }
    }
});

child.on('exit', (code) => {
    // Final flush of remaining buffer to stderr if not valid JSON
    if (buffer.trim()) {
        process.stderr.write(`[LAUNCHER-FINAL-LOG] ${buffer}\n`);
    }
    process.stderr.write(`[MCP-LAUNCHER] Server process exited with code ${code}\n`);
    process.exit(code ?? 1);
});

// Forward signals
process.on('SIGINT', () => child.kill('SIGINT'));
process.on('SIGTERM', () => child.kill('SIGTERM'));
