# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Named paper configurations and retraining settings must match the published runs."""
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys

import pytest
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from retrain import saved_settings, with_changes, write  # noqa: E402

from biomarl.config.experiments import load_experiment  # noqa: E402
from biomarl.config.runner_validation import validate_runner_config  # noqa: E402
from biomarl.train.mappo import MAPPOConfig  # noqa: E402

# The run analyzed for each task and the experiment name that selects its configuration.
PAPER = {
    "population_size": ("naive", "population_size"),
    "population_ratio": ("clean", "population_ratio"),
    "protuberance_formation": ("two-signal", "protuberance_formation_paper"),
    "cued_aggregation": ("seed2", "cued_aggregation"),
    "group_sizing": ("seed1", "group_sizing"),
    "partner_sorting": ("seed2", "partner_sorting"),
    "core_shell_assembly": ("seed1", "core_shell_assembly"),
    "noisy_migration": ("seed1", "noisy_migration"),
    "axis_selection": ("seed0", "axis_selection_paper"),
    "organizer_election": ("seed1", "organizer_election_paper"),
    "spot_spacing": ("seed1", "spot_spacing_paper"),
    "positional_domains": ("seed1", "positional_domains_paper"),
    "scale_invariant_morphogen": ("seed1", "scale_invariant_morphogen_paper"),
    "scale_dependent_gradient": ("seed2", "scale_dependent_gradient"),
    "stem_proportioning": ("seed0", "stem_proportioning_paper"),
    "population_control": ("seed1", "population_control"),
    "developmental_zonation": ("seed0", "developmental_zonation"),
    "synchronized_oscillation": ("seed1", "synchronized_oscillation_paper"),
    "traveling_waves": ("seed1", "traveling_waves"),
    "signal_relay": ("seed2", "signal_relay_paper"),
    "immune_surveillance": ("seed2", "immune_surveillance_paper"),
}
CURRENT = [path.parent for path in sorted(ROOT.glob("tasks/*/runs/*/run.yaml"))
           if not yaml.safe_load(path.read_text()).get("runtime")]


def settings(config):
    """Compare what a configuration sets, ignoring empty values and provider fingerprints."""
    def flat(value, key=()):
        if isinstance(value, dict) and value:
            for name, item in value.items():
                yield from flat(item, (*key, name))
        elif value not in (None, {}, [], ()) and key[:2] != ("rewards", "providers"):
            yield key, json.dumps(value, sort_keys=True) if isinstance(value, (list, tuple, dict)) else value
    return dict(flat(asdict(config)))


def test_every_task_has_a_paper_configuration():
    assert set(PAPER) == {path.parent.name for path in ROOT.glob("tasks/*/task.yaml")}


@pytest.mark.parametrize("task", PAPER)
def test_named_configuration_is_the_published_one(task, tmp_path):
    run, name = PAPER[task]
    source = ROOT / f"tasks/{task}/src/teloscope_{task}/conf/experiment/teloscope/{name}.yaml"
    published = tmp_path / "experiment.yaml"
    published.write_text(yaml.safe_dump(saved_settings(ROOT / f"tasks/{task}/runs/{run}")["experiment"]))
    assert settings(load_experiment(source).config) == settings(load_experiment(published).config)
    assert f"teloscope/{name}" in yaml.safe_load((ROOT / f"tasks/{task}/task.yaml").read_text())["package"]["hydra_choices"]


def test_saved_settings_restore_the_recorded_training_configuration(tmp_path):
    """Changed framework defaults must not silently change how a published run is retrained."""
    known = {field.name for field in fields(MAPPOConfig)}
    ignored = {"seed", "wandb_config", "init_params_base_dir"}
    for number, run in enumerate(CURRENT):
        runner = write(run, OmegaConf.create(saved_settings(run)), tmp_path / str(number))
        result = validate_runner_config(OmegaConf.load(runner))
        recorded = json.loads((run / "configs/training.json").read_text())
        assert result.run.seed == yaml.safe_load((run / "run.yaml").read_text())["training_seed"], run
        rebuilt = json.loads(json.dumps(asdict(result.training), default=str))
        differing = {key: (value, rebuilt[key]) for key, value in recorded.items()
                     if key in known - ignored and not key.startswith(("log_", "wandb_"))
                     and rebuilt[key] != value}
        for key, (then, now) in list(differing.items()):
            if isinstance(then, dict) and {k: v for k, v in then.items() if v is not None} == {
                    k: v for k, v in now.items() if v is not None}:
                del differing[key]
        assert not differing, f"{run}: {differing}"


def test_changes_are_applied_and_checked():
    saved = saved_settings(ROOT / "tasks/axis_selection/runs/seed0")
    changed = with_changes(saved, ["run.seed=5", "experiment.world.size=[12,12]"])
    assert changed.run.seed == 5 and list(changed.experiment.world.size) == [12, 12]
    assert changed.training == saved["training"]
    with pytest.raises(ValueError, match="section.key=value"):
        with_changes(saved, ["logging=off"])
