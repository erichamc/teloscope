# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Check that the browser engine of the website reproduces the simulator, one step at a time."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "website"
PACKS = {path.stem: json.loads(path.read_text()) for path in sorted((SITE / "tasks").glob("*.json"))}


def script(name, task, arguments):
    """Run one of the website's Python tools with the framework version that belongs to the exported run."""
    run = ROOT / "tasks" / task / "runs" / PACKS[task]["run"]
    command = [sys.executable, "-m", "biomarl.release_runtime", "script", run, SITE / "tools" / name, *arguments(run)]
    subprocess.run([str(c) for c in command], cwd=ROOT, check=True, env=os.environ | {"JAX_PLATFORMS": "cpu"})


def test_page_shows_every_exported_task():
    survey, about = (json.loads((SITE / name).read_text()) for name in ("survey.json", "about.json"))
    families, looks = {family["name"] for family in survey["families"]}, survey["tasks"] + survey["others"]
    assert sorted(look["task"] for look in looks) == sorted(PACKS) == sorted(about) and len(survey["tasks"]) == 18
    assert {look["family"] for look in survey["tasks"]} == families
    for look in looks:
        pack = PACKS[look["task"]]
        assert look["label"] == about[look["task"]]["label"]
        assert look["fields"] and sorted(field["name"] for field in look["fields"] + look.get("more", [])) == sorted(field["name"] for field in pack["fields"])
        assert set(look["cells"]) == {cell_type["name"] for cell_type in pack["types"]}
        assert look["window"][1] <= pack["horizon"]


def test_page_is_built_from_the_manuscript():
    for tool in ("build_page.py", "build_mechanisms.py", "build_howto.py"):
        subprocess.run([sys.executable, SITE / "tools" / tool, "--check"], cwd=ROOT, check=True)


def test_howto_page_uses_files_and_tasks_that_exist():
    page, survey = (SITE / "howto.html").read_text(), json.loads((SITE / "survey.json").read_text())
    figures = [dict(re.findall(r'data-(\w+)="([^"]*)"', tag)) for tag in re.findall(r'<figure class="live"[^>]*>', page)]
    assert any("pack" in figure for figure in figures) and any("blind" in figure for figure in figures)
    for figure in figures:
        trained = PACKS[figure["task"]]
        if "pack" in figure:
            other = json.loads((SITE / figure["pack"]).read_text())
            assert isinstance(other.pop("untrained"), int)
            bare = [re.sub(r'"weights": "[^"]*"', "", json.dumps(pack, sort_keys=True)) for pack in (other, trained)]
            assert bare[0] == bare[1] and other != trained
        if "blind" in figure:
            assert any(figure["blind"] in cell_type["secreted"] for cell_type in trained["types"])
    for link in re.findall(r'\b(?:href|src)="([^"]*)"', page):
        path, _, name = link.partition("#")
        assert link.startswith("http") or (SITE / path).exists(), link
        assert path != "./" or not name or name in {look["task"] for look in survey["tasks"] + survey["others"]}, link


def test_every_survey_task_has_its_mechanism():
    tasks, folder = {look["task"] for look in json.loads((SITE / "survey.json").read_text())["tasks"]}, SITE / "mechanisms"
    assert {path.stem for path in folder.glob("*.html")} == tasks
    shown = {task: set(re.findall(r'src="(mechanisms/[^"]+)"', (folder / f"{task}.html").read_text())) for task in tasks}
    assert all(shown.values())
    assert set().union(*shown.values()) == {str(path.relative_to(SITE)) for path in folder.glob("*/*")}


@pytest.mark.parametrize("task", ["organizer_election", "signal_relay"])
def test_exported_task_matches_its_run(task, tmp_path):
    script("export.py", task, lambda run: [run, tmp_path / "pack.json"])
    assert json.loads((tmp_path / "pack.json").read_text()) == PACKS[task]


# Together these use every event the engine implements: movement, adhesion, division, death, killing, sudden changes
# in number, both kinds of differentiation, external fields and noise. Protuberance formation runs in the taller world
# in which the page and Figure 3C show it, where its reward is not compared. The reward of Synchronized oscillation depends
# on earlier hours, and is compared with the one that training computes from the whole rollout.
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("task", ["noisy_migration", "spot_spacing", "immune_surveillance", "stem_proportioning", "protuberance_formation", "synchronized_oscillation"])
def test_engine_matches_simulator(task, tmp_path):
    taller = task == "protuberance_formation"
    script("record.py", task, lambda run: ["steps", run, tmp_path / "reference", 1, *(["--height", "30"] if taller else [])])
    assert ("0/reward" in json.loads((tmp_path / "reference.json").read_text())["arrays"]) != taller
    result = subprocess.run(["node", SITE / "tools/check_steps.mjs", SITE / f"tasks/{task}.json", tmp_path / "reference"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# Every other cell loses one ligand. Its inputs from that ligand must read zero, and all other inputs stay as they were.
# Cells born later must have lost what their parents had lost, and restored cells must go on as if nothing had happened.
KNOCKOUT = """
import assert from 'assert';
import fs from 'fs';
const [site, task] = process.argv.slice(1), { Sim } = await import(`${site}/engine/sim.js`), pack = JSON.parse(fs.readFileSync(`${site}/tasks/${task}.json`));
const ahead = (steps, sim = new Sim(pack, 1)) => { for (let k = 0; k < steps; k++) sim.step(); return sim; };
const living = (sim) => sim.types.filter((t) => t.net).flatMap((t) => Array.from(t.order.subarray(0, t.count), (i) => [i, t]));
const inputs = (sim) => { sim.sense(); return new Map(living(sim).map(([i, t]) => [i, Array.from(sim.observe(i, t))])); };
const sources = ({ scalars, vectors, obs, cfg }) => { // the ligands behind each input
  const pairs = (vectors ?? []).flatMap((a, k) => vectors.slice(k + 1).map((b) => [a.bit, b.bit]));
  return [...(scalars ? [...scalars, ...vectors].map((o) => [o.bit]).concat(pairs, pairs) : obs.map((o) => [o.bit])), ...cfg.tf.map(() => [])];
};
const sim = ahead(40), before = inputs(sim); let zeroed = 0, born = 0;
assert(sim.ligands.length);
for (const { bit, types } of sim.ligands) for (const all of [false, true]) {
  living(sim).forEach(([i], k) => { sim.blind[i] = !all && k % 2 ? 1 << bit : 0; }); sim.blindAll = all ? 1 << bit : 0;
  const after = inputs(sim);
  living(sim).forEach(([i, t], k) => {
    const lost = all || k % 2, from = sources(t); assert.equal(from.length, after.get(i).length); assert.equal(from.flat().includes(bit), types.includes(t.name));
    after.get(i).forEach((v, j) => { const gone = lost && from[j].includes(bit); assert.equal(v, gone ? 0 : before.get(i)[j]); zeroed += gone && before.get(i)[j] !== 0; });
  });
}
sim.blind.fill(0); sim.blindAll = 0;
assert.deepEqual(ahead(20, sim).pos, ahead(60).pos);
living(sim).forEach(([i], k) => { sim.blind[i] = k % 2 << sim.ligands[0].bit; });
for (let k = 0; k < 60; k++) {
  const was = sim.blind.slice(), alive = sim.alive.slice(), t = sim.t; sim.step();
  for (let i = 0; i < sim.N; i++) if (sim.alive[i] && sim.made[i] === t && alive[sim.from[i]]) { assert.equal(sim.blind[i], was[sim.from[i]]); born += was[sim.from[i]] > 0; }
}
assert(zeroed > 0 && born > 0, `${zeroed} inputs zeroed, ${born} cells born to cells without the ligand`);
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("task", ["spot_spacing", "developmental_zonation"])
def test_cells_can_lose_sensing_of_a_ligand(task):
    result = subprocess.run(["node", "--input-type=module", "-e", KNOCKOUT, SITE, task], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
