// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Compare the browser's drawing with the simulator's renderer on the same frame of each rollout in Figures 4A and 3C.
//
//     node website/tools/check_frames.mjs FRAMES [IMAGE.png]     (FRAMES from looks.py)

import fs from 'fs';
import { chrome, serve } from './chrome.mjs';

// Mean difference allowed, in levels of 255, and percentage of clearly different pixels. The edges of cells are
// smoothed here and not in the renderer, so tasks with many large cells differ most.
const LARGEST = 1.5, SHARE = 2;
const survey = JSON.parse(fs.readFileSync(new URL('../survey.json', import.meta.url))), server = await serve({ frames: process.argv[2] }), browser = await chrome({ width: 1240, height: 1240 });
let failed = 0;
try {
  const page = await browser.open(server.url + '/tools/blank.html');
  await page.evaluate(`(async () => {
    const { Painter } = await import('/engine/draw.js'), canvas = document.createElement('canvas');
    const painter = new Painter(canvas), sheet = document.body.appendChild(document.createElement('canvas')), ink = sheet.getContext('2d'); document.body.style.margin = 0;
    sheet.width = 6 * 2 * 100 + 40; sheet.height = 4 * 210; let at = 0;
    const pixels = (source) => { const w = source.width / 2, h = source.height / 2, c = new OffscreenCanvas(w, h), g = c.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(source, 0, 0, w, h); return g.getImageData(0, 0, w, h).data; };
    window.compare = async (look) => {
      const pack = await (await fetch('/tasks/' + look.task + '.json')).json(), frame = await (await fetch('/frames/' + look.task + '.json')).json();
      const picture = await createImageBitmap(await (await fetch('/frames/' + look.task + '.png')).blob());
      canvas.width = picture.width; canvas.height = picture.height;
      const levels = new Float32Array(Uint8Array.from(atob(frame.levels), (c) => c.charCodeAt(0)).buffer), discs = [], radius = Object.fromEntries(pack.types.map((t) => [t.name, t.radius]));
      for (const t of pack.types) for (const part of [0, 1]) for (const [y, x, type, glow] of frame.living) if (type === t.name)
        discs.push([y, x, radius[type] * (part ? 0.52 : 1), (0.8 + 0.2 * glow) * look.body / 0.8, ...look.cells[type].map((c) => c / (1 + part))]);
      const view = { sim: { H: pack.grid[0], W: pack.grid[1], size: pack.size, wrap: pack.boundary === 'wrap' }, look, levels, discs: [...discs, ...frame.dying], center: frame.center };
      painter.draw(view, [0, 0, canvas.width, canvas.height]);
      const a = pixels(canvas), b = pixels(picture); let total = 0, far = 0;
      for (let i = 0; i < a.length; i += 4) { let m = 0; for (let c = 0; c < 3; c++) { const d = Math.abs(a[i + c] - b[i + c]); total += d; m = Math.max(m, d); } if (m > 25) far++; }
      const x = (at % 6) * 208, y = Math.floor(at / 6) * 210; at++; ink.drawImage(picture, x, y, 100, 100); ink.drawImage(canvas, x + 101, y, 100, 100);
      return { mean: total / (a.length * 0.75), far: 100 * far / (a.length / 4) };
    };
  })()`);
  for (const look of [...survey.tasks, ...survey.others]) {
    const { mean, far } = await page.evaluate(`compare(${JSON.stringify(look)})`), bad = !(mean <= LARGEST && far <= SHARE); failed += bad;
    console.log(`${bad ? 'FAIL' : 'pass'}  ${look.task.padEnd(28)} mean difference ${mean.toFixed(2)} of 255, ${far.toFixed(1)}% of pixels differ by more than 25`);
  }
  if (process.argv[3]) await page.shot(process.argv[3]);
  if (page.errors.length) { failed++; console.log(page.errors.join('\n')); }
} finally { await browser.close(); server.close(); }
process.exitCode = failed ? 1 : 0;
