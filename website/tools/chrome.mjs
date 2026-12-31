// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Open pages of this folder in a separate headless Chrome, for the checks that need WebGL.

import { spawn } from 'child_process';
import fs from 'fs';
import http from 'http';
import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';
import { gzipSync } from 'zlib';

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CHROME = process.env.CHROME ?? { darwin: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', win32: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe' }[process.platform] ?? 'google-chrome';
const KIND = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.avif': 'image/avif' };
const SQUEEZED = new Set(['.html', '.js', '.json', '.css', '.svg']); // sent compressed, as GitHub Pages does

export async function serve(extra = {}) { // the website folder, and other folders under the given names
  const server = http.createServer((q, r) => {
    const parts = decodeURIComponent(new URL(q.url, 'http://x').pathname).split('/').filter(Boolean), root = extra[parts[0]] ? path.resolve(extra[parts.shift()]) : SITE;
    const file = path.join(root, ...parts.length ? parts : ['index.html']);
    if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { r.writeHead(404).end(); return; }
    const kind = path.extname(file), squeeze = SQUEEZED.has(kind) && /\bgzip\b/.test(q.headers['accept-encoding'] ?? ''), body = fs.readFileSync(file);
    r.writeHead(200, { 'content-type': KIND[kind] ?? 'application/octet-stream', ...squeeze && { 'content-encoding': 'gzip' } }).end(squeeze ? gzipSync(body) : body);
  });
  await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
  return { url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
}

export async function chrome({ width = 1280, height = 900 } = {}) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'teloscope-chrome-'));
  const p = spawn(CHROME, ['--headless=new', '--enable-gpu', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run', `--window-size=${width},${height}`, 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  const gone = new Promise((ok) => p.once('exit', ok));
  const port = await new Promise((ok, no) => { let b = ''; p.stderr.on('data', (d) => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(new URL(m[0]).port); }); p.once('error', no); setTimeout(() => no(new Error(`Chrome did not start: ${b}`)), 20000).unref(); });
  const open = async (url) => {
    const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(), socket = new WebSocket(tab.webSocketDebuggerUrl), waiting = new Map(), errors = []; let id = 0;
    await new Promise((ok) => { socket.onopen = ok; });
    socket.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.id) waiting.get(d.id)(d.result ?? d.error);
      else if (d.method === 'Runtime.exceptionThrown') errors.push(d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text);
      else if (d.method === 'Runtime.consoleAPICalled' && d.params.type === 'error') errors.push(d.params.args.map((a) => a.value ?? a.description).join(' '));
    };
    const send = (method, params = {}) => new Promise((ok) => { waiting.set(++id, ok); socket.send(JSON.stringify({ id, method, params })); });
    await send('Runtime.enable'); await send('Page.enable'); await send('Page.navigate', { url });
    return { send, errors,
      evaluate: async (expression) => { const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; },
      shot: async (file, full = false) => fs.writeFileSync(file, Buffer.from((await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: full })).data, 'base64')) };
  };
  return { open, close: async () => { p.kill(); await gone; fs.rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } };
}
export const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
