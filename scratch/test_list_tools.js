import { spawn } from 'child_process';

const server = spawn('node', ['./dist/mcp_bundle.min.js'], {
    stdio: ['pipe', 'pipe', 'pipe']
});

server.stderr.on('data', (data) => console.error(`[STDERR]: ${data.toString()}`));
server.stdout.on('data', (data) => console.log(`[STDOUT]: ${data.toString()}`));

const req = {
    jsonrpc: '2.0',
    id: 1,
    method: 'tools/list',
    params: {}
};

setTimeout(() => {
    console.log('Sending tools/list...');
    server.stdin.write(JSON.stringify(req) + '\n');
}, 1000);

setTimeout(() => {
    console.log('Terminating...');
    server.kill();
}, 3000);
