import { spawn } from 'node:child_process';
import { join } from 'node:path';
import * as fs from 'node:fs';

const serverScript = 'dist/mcp_server.min.js';
const logFile = 'scratch/mcp_stderr.log';
const logStream = fs.createWriteStream(logFile);

const child = spawn('node', [serverScript], {
    stdio: ['pipe', 'pipe', 'pipe']
});

child.stdout.pipe(process.stdout);
child.stderr.pipe(logStream);
child.stderr.pipe(process.stderr);

process.stdin.pipe(child.stdin);

child.on('exit', (code) => {
    console.log(`[DEBUG] Server exited with code ${code}`);
    process.exit(code);
});
