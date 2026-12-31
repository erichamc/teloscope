# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Embed both fate experiments in the standalone mechanism guide."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASES = {"sheet": "Starting sheet", "outgrowth": "Initial outgrowth",
          "extension": "Continued extension", "shape": "Later tissue"}
CHANGES = {
    "double_A": ("Double the short-signal level", "Division requests dip in every window. Death is already rare in the starting sheet. Later, the same change spares many more cells."),
    "half_A": ("Halve the short-signal level", "More cells try to divide. More also die, particularly after the broad field has built up. A stronger tendency to divide can coexist with a shrinking patch."),
    "double_D": ("Double the long-signal level", "Early cells tolerate this increase. Once buds form it sharply raises the chance of death. The change in division requests is smaller."),
    "half_D": ("Halve the long-signal level", "More cells ask to divide in each window. Deaths can rise or fall. The effect of the long-signal level depends on the surrounding field."),
    "half_grad_D": ("Halve the long-signal slope", "A flatter long signal reduces division requests. At first there are few deaths either way. Later, flattening the slope while keeping the amount fixed costs many cells their lives."),
    "half_grad_A": ("Halve the short-signal slope", "A flatter short signal increases division requests in each window. Its effect on death depends on the other readings that cell already has."),
}


def build():
    probes = json.loads((HERE / "evidence/phase-fates.json").read_text())
    founders = json.loads((HERE / "evidence/founder-fates.json").read_text())
    data = {}
    totals = {}
    for phase in PHASES:
        rows = [s[phase] for key, s in probes["seeds"].items() if key != "3"]
        n = sum(row["live"] for row in rows)
        totals[phase] = n
        rates = 100 * np.sum([row["requests"] for row in rows], axis=0) / n
        data[phase] = dict(zip(probes["scales"], np.round(rates, 4).tolist()))

    def decision_row(phase):
        start, stop = probes["windows"][phase]
        before = data[phase]["native"]
        after = data[phase]["double_A"]
        return (f'<tr data-stage="{phase}"><th scope="row">{PHASES[phase]}<small>{start}–{stop-1} h</small></th>'
                f'<td>{before[0]:.1f} → {after[0]:.1f}</td><td>{before[1]:.2f} → {after[1]:.2f}</td></tr>')

    founder_rows = []
    # Resample paired runs. Retain cell weighting inside each replicate.
    draws = np.random.default_rng(11).integers(len(founders), size=(10000, len(founders)))
    effects = {}
    for phase in PHASES:
        hour = probes["windows"][phase][0]
        rows = [r[str(hour)] for r in founders.values()]
        n = sum(r["native"]["founders"] for r in rows)
        probs = [100 * sum(r[name]["divided"] for r in rows) / n
                 for name in ("native", "boost_A_division", "boost_A_fate")]
        delta = np.array([r["boost_A_fate"]["divided"] - r["native"]["divided"] for r in rows])
        counts = np.array([r["native"]["founders"] for r in rows])
        lo, hi = np.percentile(100 * delta[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
        label = f'{100 * delta.sum()/n:+.1f} points ({lo:+.1f} to {hi:+.1f})'
        effects[hour] = label.replace("-", "−")
        founder_rows.append(f'<tr><th scope="row">{hour} h<small>{n:,} cells</small></th>'
                            + ''.join(f'<td>{p:.1f}%</td>' for p in probs) + '</tr>')
    options = ''.join(f'<option value="{k}">{v[0]}</option>' for k, v in CHANGES.items())
    section = f'''<section class="investigation" id="phase-fates"><h3>When does keeping a cell alive help it make a daughter?</h3>
<p>First take one hour in the learned tissue. Give each cell a second reading of one signal, keeping its neighbors, its other readings and its random draws fixed. Count the decisions the cell makes in both cases. The tissue continues on its ordinary course.</p>
<figure class="panel width-experiment"><div class="experiment-control"><label for="fate-change">Change one reading</label><select id="fate-change">{options}</select></div>
<div class="scroll-table fate-table"><table><caption>Decisions per 100 growing-cell hours. Each pair shows the usual reading → the changed reading.</caption><thead><tr><th scope="col">Time window</th><th scope="col">Requests to divide</th><th scope="col">Deaths</th></tr></thead><tbody>{''.join(decision_row(k) for k in PHASES)}</tbody></table></div>
<figcaption id="fate-reading" aria-live="polite">{CHANGES["double_A"][1]}</figcaption></figure>
<h4>Follow each starting cell until it divides, dies or finishes the next 22 hours</h4>
<p>In a fresh set of runs, mark every growing cell alive at the indicated hour. Give the whole tissue twice the short-signal reading for just one decision. This time the tissue lives with the consequences. Count how many marked cells produce a daughter before they die.</p>
<div class="scroll-table fate-table"><table><caption>Share of marked cells that divided at least once within 22 hours</caption><thead><tr><th scope="col">Marked at</th><th scope="col">Usual readings</th><th scope="col">Doubled for<br>division only</th><th scope="col">Doubled for<br>survival only</th></tr></thead><tbody>{''.join(founder_rows)}</tbody></table></div>
<p>At the start, almost every marked cell already lives to divide. At hour 48, saving cells lets more of them finish their wait. At hour 144, saving cells throughout the tissue brings it up against the simulation’s <b>128 growing-cell limit</b>. Of the marked cells, 67% now had a ready division request denied at least once, up from 14% with usual sensing. By the end of the 22 hours, 58% were alive and still waiting for a first daughter, up from 7%.</p>
<p>This is why the extent of protection matters. Saving cells on one side can widen that part of a bud. Saving cells everywhere can leave an individual parent with fewer opportunities to add a daughter.</p>
<details><summary>Which cells and seeds are represented?</summary><p>The first comparison pools all living growing cells across 32 replay seeds (1024–1055). The four windows contain {', '.join(f'{n:,}' for n in totals.values())} cell-hours, respectively. They sample the tissue at common times. Buds develop at different times across seeds. The tip and side rates in the shape cards use only hours when an attached branch reaches 3.5 units, in 26 of these seeds.</p>
<p>The second comparison uses 32 different seeds (1088–1119), with the same cells and history at the start of each comparison. Its percentages give each marked cell equal weight. Across whole-seed paired bootstraps, doubling the survival reading changed the share that divided by {effects[48]} at hour 48, {effects[88]} at hour 88 and {effects[144]} at hour 144. Parentheses give 95% intervals in percentage points. The last effect occurred in 29 of 32 seeds. <a href="evidence/phase-fates.json">One-hour counts</a> · <a href="evidence/founder-fates.json">Individual follow-up counts by seed</a></p></details>
<script>(() => {{
  const rates = {json.dumps(data, separators=(',', ':'))};
  const readings = {json.dumps({k: v[1] for k, v in CHANGES.items()})};
  const select = document.getElementById('fate-change');
  select.addEventListener('change', () => {{
    for (const row of document.querySelectorAll('#phase-fates tr[data-stage]')) {{
      const phase = rates[row.dataset.stage];
      for (const [i, digits] of [1, 2].entries()) {{
        row.cells[i+1].textContent = phase.native[i].toFixed(digits) + ' → ' + phase[select.value][i].toFixed(digits);
      }}
    }}
    document.getElementById('fate-reading').textContent = readings[select.value];
  }});
}})();</script></section>'''
    page = HERE / "mechanism-guide.html"
    html = page.read_text()
    left = '<!-- phase fate evidence -->'
    right = '<!-- end phase fate evidence -->'
    start = html.index(left)
    end = html.index(right, start)
    page.write_text(html[:start] + left + '\n' + section + '\n' + html[end:])


if __name__ == "__main__":
    build()
