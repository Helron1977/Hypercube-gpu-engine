/**
 * Integration test: validates that the launcher wrapper
 * correctly filters Dawn noise and forwards MCP messages.
 */
import { spawn } from 'child_process';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const launcherPath = join(__dirname, '..', 'dist', 'mcp_launcher.min.js');

console.log(`Testing launcher: ${launcherPath}`);

const child = spawn(process.execPath, [launcherPath], {
    stdio: ['pipe', 'pipe', 'pipe']
});

let stdout = '';
let stderr = '';

child.stdout.on('data', (chunk) => {
    stdout += chunk.toString();
    console.log(`[STDOUT] ${chunk.toString().trim()}`);
});

child.stderr.on('data', (chunk) => {
    stderr += chunk.toString();
    // Only log significant stderr (skip Dawn noise)
    const msg = chunk.toString().trim();
    if (msg && !msg.includes('[dawn]')) {
        console.error(`[STDERR] ${msg}`);
    }
});

// Send a tools/list request (no GPU init required)
setTimeout(() => {
    const req = JSON.stringify({
        jsonrpc: '2.0',
        id: 1,
        method: 'tools/list',
        params: {}
    });
    console.log('>>> Sending tools/list...');
    child.stdin.write(req + '\n');
}, 1500);

// Send a ping (tool call, still no GPU init)
setTimeout(() => {
    const req = JSON.stringify({
        jsonrpc: '2.0',
        id: 2,
        method: 'tools/call',
        params: { name: 'ping', arguments: {} }
    });
    console.log('>>> Sending ping...');
    child.stdin.write(req + '\n');
}, 2500);

// Send a create (triggers GPU init → Dawn noise on stdout)
setTimeout(() => {
    const req = JSON.stringify({
        jsonrpc: '2.0',
        id: 3,
        method: 'tools/call',
        params: {
            name: 'hypercube_create',
            arguments: {
                manifest: {
                    config: { engine: 'launcher-test', dimensions: { nx: 8, ny: 8 } },
                    engine: { label: 'test', rules: [], faces: [{ name: 'u', type: 'scalar' }] }
                },
                name: 'LAUNCHER-TEST'
            }
        }
    });
    console.log('>>> Sending hypercube_create (triggers Dawn init)...');
    child.stdin.write(req + '\n');
}, 3500);

// Evaluate results
setTimeout(() => {
    console.log('\n=== RESULTS ===');
    console.log(`Stdout length: ${stdout.length}`);
    console.log(`Stderr length: ${stderr.length}`);

    // Check that stdout only contains valid JSON
    const lines = stdout.trim().split('\n').filter(l => l.trim());
    let allValid = true;
    for (const line of lines) {
        try {
            JSON.parse(line);
        } catch {
            console.error(`INVALID JSON on stdout: ${line.slice(0, 100)}`);
            allValid = false;
        }
    }
    
    if (allValid && lines.length >= 2) {
        console.log(`PASS: ${lines.length} valid JSON messages on stdout`);
    } else {
        console.log(`FAIL: stdout contaminated or missing responses`);
    }

    child.kill();
    process.exit(allValid ? 0 : 1);
}, 6000);
