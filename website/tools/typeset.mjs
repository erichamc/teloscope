// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Typesets formulas for build_mechanisms.py with the copy of KaTeX that sets the Supplementary Information. Reads a JSON
// list of [source, displayed] from standard input and writes a JSON list of HTML. A formula that fails stops the build.
//
//     node typeset.mjs KATEX_SCRIPT < formulas.json

import fs from 'node:fs';

const module = { exports: {} };
new Function('module', 'exports', fs.readFileSync(process.argv[2], 'utf8'))(module, module.exports);
const formulas = JSON.parse(fs.readFileSync(0, 'utf8')); // the MathML part is what screen readers speak, and needs no TeX source
process.stdout.write(JSON.stringify(formulas.map(([tex, displayMode]) => module.exports.renderToString(tex, { displayMode, throwOnError: true, strict: false })
  .replace(/<annotation[^>]*>[\s\S]*?<\/annotation>/g, '').replace(/<\/?semantics>/g, ''))));
