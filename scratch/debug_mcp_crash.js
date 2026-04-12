import { spawn } from 'child_process';

const manifest = {
    config: { engine: 'debug', dimensions: { nx: 16, ny: 16 } },
    engine: { label: 'DEBUG-INFO', rules: [], faces: [{ name: 'u', type: 'scalar' }], globals: [{ name: 'g', type: 'scalar', count: 1 }] }
};

const server = spawn('node', ['./dist/mcp_bundle.min.js'], {
    stdio: ['pipe', 'pipe', 'pipe']
});

server.stderr.on('data', (data) => {
    console.error(`[STDERR]: ${data.toString()}`);
});

server.stdout.on('data', (data) => {
    console.log(`[STDOUT]: ${data.toString()}`);
});

function send(method, params = {}) {
    const req = {
        jsonrpc: '2.0',
        id: Math.random(),
        method: method,
        params: params
    };
    server.stdin.write(JSON.stringify(req) + '\n');
}

// Sequence
setTimeout(() => {
    console.log('--- CALLING hypercube_create ---');
    send('tools/call', { name: 'hypercube_create', arguments: { manifest, autoStart: true, name: 'DEBUG-SESSION' } });

    setTimeout(() => {
        console.log('--- CALLING hypercube_info ---');
        // We'll need the ID from stdout here, but for debug we can just see if it crashes
        send('tools/call', { name: 'hypercube_info', arguments: { engineId: 'some-placeholder' } });
    }, 1000);
}, 500);
