# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Train a published run again from its saved settings.

    uv run --locked python scripts/retrain.py tasks/axis_selection/runs/seed0

The task, network, learning algorithm, seed and number of updates come from the run's
configs/experiment.json and configs/training.json. The run uses the current framework, or its archived
version where runtimes/index.json names one.
Settings are changed with key=value arguments, for example

    run.seed=5 run.steps=1 compute.device=cpu experiment.types.A.max_agents=32

The settings and the new policy are written under runs/retrain/.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path

from omegaconf import OmegaConf

from biomarl.release_runtime import in_runtime, is_release_run

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("experiment", "run", "policy", "training", "compute")
# Locations and identifiers of the original job, which a new run must not reuse.
JOB_KEYS = ("artifact_root", "instance_id", "resume", "resume_allow_code_change", "metadata")


def saved_settings(run):
    """Return a published run's settings as one runner configuration, without its cluster settings."""
    run = Path(run)
    saved = json.loads((run / "configs/training.json").read_text())
    recorded = saved["wandb_config"]
    experiment = json.loads((run / "configs/experiment.json").read_text())
    for cell in experiment["types"].values():
        physics = cell.get("physics") or {}
        if "dt" in physics and physics["dt"] is None:  # The experiment reader rejects an empty time step.
            del physics["dt"]
    training = {k: v for k, v in recorded["training"].items() if k != "seed"}
    if "value_norm_algorithm" not in saved and "value_norm_beta" in saved:
        # Early runs predate the setting and used this form of value normalization.
        training["value_norm_algorithm"] = "raw_moments"
    return {
        "experiment": experiment,
        "run": {k: v for k, v in recorded["run"].items() if k not in JOB_KEYS},
        "policy": recorded["policy"],
        "training": training,
        "compute": {k: recorded["compute"][k] for k in ("device", "num_envs")},
    }


def with_changes(settings, changes):
    """Apply key=value changes to the saved settings."""
    config = OmegaConf.create(settings)
    for change in changes:
        key, equals, _ = change.partition("=")
        if not equals or key.split(".")[0] not in SECTIONS or "." not in key:
            raise ValueError(f"Expected section.key=value with a section in {', '.join(SECTIONS)}: {change}")
        config = OmegaConf.merge(config, OmegaConf.from_dotlist([change]))
    return config


def write(run, config, folder):
    """Write the experiment and runner files that the training command reads."""
    folder.mkdir(parents=True)
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    task = run.parents[1].name
    OmegaConf.save(config.pop("experiment"), folder / "experiment.yaml")
    config.experiment_file = str(folder / "experiment.yaml")
    config.experiment_choice = f"teloscope/{task}"
    config.run.artifact_root = str(folder / "artifacts")
    config.logging = {"wandb": {"enabled": False, "mode": "disabled"}, "tensorboard": {"enabled": False}}
    OmegaConf.save(config, folder / "runner.yaml")
    return folder / "runner.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a published run, such as tasks/axis_selection/runs/seed0")
    parser.add_argument("changes", nargs="*", help="section.key=value")
    parser.add_argument("--write-only", action="store_true", help="write the settings without training")
    args = parser.parse_args()
    run = args.run.resolve()
    if not is_release_run(run):
        parser.error(f"{args.run} is not a published run. Choose a folder in tasks/<task>/runs/.")
    try:
        config = with_changes(saved_settings(run), args.changes)
    except ValueError as error:
        parser.error(str(error))
    folder = ROOT / "runs/retrain" / run.parents[1].name / f"{run.name}-{datetime.now():%Y%m%d-%H%M%S}"
    runner = write(run, config, folder)
    print(f"Settings: {runner}", flush=True)
    if args.write_only:
        print(f"Train with: uv run --locked biomarl-runtime train {run.relative_to(ROOT)} "
              f"runner_config_file={runner}")
        return 0
    job = folder / "job"
    job.mkdir()
    return in_runtime(run, [f"runner_config_file={runner}"], action="biomarl.submit", cwd=job,
                      environment={"HYDRA_RUN_DIR": str(job)}).returncode


if __name__ == "__main__":
    raise SystemExit(main())
