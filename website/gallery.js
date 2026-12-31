// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// The survey gallery: the 18 tasks in the families of Figure 4A.

import { control, drawable, element, sheet, stats, survey } from './live.js';

// Families follow one another so that they fill rows of six, and tasks keep their order in the figure.
const ORDER = ['cued_aggregation', 'group_sizing', 'partner_sorting', 'core_shell_assembly', 'noisy_migration', 'immune_surveillance', 'axis_selection', 'spot_spacing', 'organizer_election',
  'scale_invariant_morphogen', 'scale_dependent_gradient', 'positional_domains', 'stem_proportioning', 'population_control', 'developmental_zonation', 'synchronized_oscillation', 'traveling_waves', 'signal_relay'];

export async function gallery(root, { key, button }) {
  if (key) key.hidden = true; // each family is named above its tasks
  const instead = () => {
    const picture = element('img', root, 'instead'); picture.src = new URL('./figures/survey.webp', import.meta.url); picture.alt = 'Early and late frames of the 18 survey tasks, from Fig. 4A.';
    root.classList.add('built'); if (button) button.hidden = true;
    return { stats, tiles: [] };
  };
  if (!drawable()) return instead();
  let data; try { data = await survey(); } catch { return instead(); }
  const { families, tasks } = data, color = Object.fromEntries(families.map((f) => [f.name, f.color])), list = ORDER.map((name) => tasks.find((t) => t.task === name)), grid = element('div', root, 'tiles');
  const tiles = list.map((look, i) => {
    const link = element('a', grid, 'tile'), first = look.family !== list[i - 1]?.family; link.href = `#${look.task}`; link.dataset.task = look.task; link.style.setProperty('--family', color[look.family]);
    if (look.family !== list[i + 1]?.family) link.classList.add('last');
    const family = element('span', link, 'family', first ? look.family : ''); if (!first) family.setAttribute('aria-hidden', 'true');
    element('span', link, 'name', look.label);
    const box = element('span', link, 'picture'), clock = element('span', link, 'clock', '\u00a0'); clock.setAttribute('aria-hidden', 'true');
    return { look, box, clock, link };
  });
  root.classList.add('built'); sheet(grid, tiles); if (button) control(button);
  return { stats, tiles };
}
