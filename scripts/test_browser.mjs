import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';

const MIME = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json; charset=utf-8'
};

function findBrowser() {
    if (process.env.CHROME_PATH && fs.existsSync(process.env.CHROME_PATH)) return process.env.CHROME_PATH;
    const candidates = process.platform === 'win32'
        ? [
            'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
            'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
            'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
            'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe'
        ]
        : process.platform === 'darwin'
            ? ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Chromium.app/Contents/MacOS/Chromium']
            : ['/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser'];
    return candidates.find(p => fs.existsSync(p));
}

function startStaticServer(rootDir) {
    return new Promise((resolve, reject) => {
        const server = http.createServer((req, res) => {
            const urlPath = (req.url || '/').split('?')[0];
            const filePath = path.join(rootDir, urlPath);
            if (!filePath.startsWith(rootDir) || !fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
                res.writeHead(404); res.end('Not found'); return;
            }
            res.writeHead(200, { 'Content-Type': MIME[path.extname(filePath)] || 'application/octet-stream' });
            fs.createReadStream(filePath).pipe(res);
        });
        server.on('error', reject);
        server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
    });
}

async function waitForDevToolsWs(port, timeoutMs = 15000) {
    const start = Date.now();
    while (Date.now() - start < timeoutMs) {
        try {
            const res = await fetch(`http://127.0.0.1:${port}/json/list`);
            if (res.ok) {
                const targets = await res.json();
                const page = targets.find(t => t.type === 'page' && t.webSocketDebuggerUrl);
                if (page) return page.webSocketDebuggerUrl;
            }
        } catch {}
        await new Promise(r => setTimeout(r, 150));
    }
    throw new Error(`Timed out waiting for Chrome DevTools on port ${port}`);
}

async function runCdp(wsUrl, targetUrl) {
    return new Promise((resolve, reject) => {
        const ws = new WebSocket(wsUrl);
        let msgId = 0;
        const pending = new Map();
        const consoleErrors = [];
        const send = (method, params = {}) => new Promise((res, rej) => {
            const id = ++msgId;
            pending.set(id, { res, rej });
            ws.send(JSON.stringify({ id, method, params }));
        });

        ws.addEventListener('message', (ev) => {
            const msg = JSON.parse(ev.data.toString());
            if (msg.id && pending.has(msg.id)) {
                const { res, rej } = pending.get(msg.id);
                pending.delete(msg.id);
                if (msg.error) rej(new Error(msg.error.message));
                else res(msg.result);
            } else if (msg.method === 'Runtime.exceptionThrown') {
                consoleErrors.push(msg.params?.exceptionDetails?.text || 'Uncaught exception');
            } else if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
                consoleErrors.push((msg.params.args || []).map(a => a.value ?? a.description).join(' '));
            }
        });
        ws.addEventListener('error', (e) => reject(new Error(`CDP WebSocket error: ${e.message || e}`)));
        ws.addEventListener('open', async () => {
            try {
                await send('Page.enable');
                await send('Runtime.enable');
                await send('Page.navigate', { url: targetUrl });

                const start = Date.now();
                let status = 'RUNNING...', logText = '';
                while (Date.now() - start < 25000) {
                    const evalRes = await send('Runtime.evaluate', {
                        expression: `JSON.stringify({ status: document.getElementById('status')?.textContent || '', log: document.getElementById('log')?.textContent || '' })`,
                        returnByValue: true
                    });
                    if (evalRes?.result?.value) {
                        const parsed = JSON.parse(evalRes.result.value);
                        status = parsed.status;
                        logText = parsed.log;
                        if (status && status !== 'RUNNING...') break;
                    }
                    await new Promise(r => setTimeout(r, 150));
                }
                ws.close();
                resolve({ status, logText, consoleErrors });
            } catch (err) {
                ws.close();
                reject(err);
            }
        });
    });
}

async function main() {
    const rootDir = process.cwd();
    if (!fs.existsSync(path.join(rootDir, 'dist', 'hypercube-gpu-core.js'))) {
        console.error('[test:browser] dist/hypercube-gpu-core.js missing. Run `npm run build` first.');
        process.exit(1);
    }
    const browserBin = findBrowser();
    if (!browserBin) {
        console.error('[test:browser] No Chrome/Chromium/Edge binary found. Set CHROME_PATH.');
        process.exit(1);
    }

    const { server, port } = await startStaticServer(rootDir);
    const debugPort = 9222 + Math.floor(Math.random() * 1000);
    const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hc-browser-smoke-'));
    const args = [
        '--headless=new',
        '--enable-unsafe-webgpu',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-gpu-sandbox',
        `--remote-debugging-port=${debugPort}`,
        `--user-data-dir=${userDataDir}`,
        'about:blank'
    ];
    if (process.env.WEBGPU_FORCE_SOFTWARE === '1') {
        args.push('--use-angle=swiftshader', '--enable-unsafe-swiftshader');
    }

    const child = spawn(browserBin, args, { stdio: 'ignore' });
    try {
        const wsUrl = await waitForDevToolsWs(debugPort);
        const url = `http://127.0.0.1:${port}/tests/gpu/browser_smoke.html`;
        const { status, logText, consoleErrors } = await runCdp(wsUrl, url);
        console.log(status);
        console.log(logText.trim());
        if (consoleErrors.length > 0) {
            console.error('[test:browser] Console errors:', consoleErrors);
            process.exitCode = 1;
        } else if (!status.startsWith('STATUS: PASS')) {
            process.exitCode = 1;
        }
    } finally {
        child.kill('SIGKILL');
        server.close();
        try { fs.rmSync(userDataDir, { recursive: true, force: true }); } catch {}
    }
}

main().catch((err) => {
    console.error('[test:browser] Fatal:', err);
    process.exit(1);
});
