# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Checks that make a newcomer's first training run fail early and speak plainly."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from biomarl import runner
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train import loggers
from biomarl.utils.trajectory import load_experiment_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]


def _metrics(step, *, global_reward=0.5, reward=0.25, alive=8.0):
    return {
        "_step": np.asarray(step),
        "global_reward": np.full((4, 1), global_reward),
        "reward": np.full((4, 1), reward),
        "alive_agents": np.full((4, 1), alive),
    }


def test_progress_reports_reward_cells_pace_and_time_left():
    ticks = iter([0.0, 12.0, 30.0, 48.0])
    lines = []
    progress = loggers.ConsoleProgress(100, emit=lines.append, clock=lambda: next(ticks))

    progress(_metrics(1))
    progress(_metrics(10))
    progress(_metrics(100))

    assert lines[0] == (
        "[train] update   1/100 | reward: global 0.500, individual 0.250 | "
        "8.0 living cells | first update after 12 s (includes compilation)"
    )
    # 18 s for 9 updates is 2 s per update; 90 remain.
    assert lines[1].endswith("| 2.00 s/update | about 3 min left")
    assert lines[2].endswith("s/update")
    assert "left" not in lines[2]


def test_progress_skips_metrics_that_are_absent_or_not_finite():
    lines = []
    progress = loggers.ConsoleProgress(5, emit=lines.append)

    progress({"_step": np.asarray(1), "reward": np.array([np.nan, np.nan])})

    assert lines[0].startswith("[train] update 1/5 | first update after")


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.4, "0 s"), (89.0, "89 s"), (90.0, "2 min"), (2400.0, "40 min"), (5400.0, "1 h 30 min")],
)
def test_durations_read_naturally(seconds, expected):
    assert loggers.format_duration(seconds) == expected


def test_chained_callbacks_run_in_order_and_empty_chains_are_none():
    calls = []
    first = lambda metrics: calls.append(("first", metrics["_step"]))
    second = lambda metrics: calls.append(("second", metrics["_step"]))

    assert loggers.chain_log_callbacks(None, None) is None
    assert loggers.chain_log_callbacks(None, first) is first
    loggers.chain_log_callbacks(first, None, second)({"_step": 3})

    assert calls == [("first", 3), ("second", 3)]


@pytest.mark.parametrize(
    ("mode", "env", "api_key", "expected"),
    [
        (None, {}, None, True),  # online by default, nobody logged in
        ("online", {}, "", True),
        (None, {}, "saved-login", False),
        (None, {"WANDB_API_KEY": "from-environment"}, None, False),
        ("offline", {}, None, False),  # offline and disabled runs need no login
        ("disabled", {}, None, False),
        (None, {"WANDB_MODE": "disabled"}, None, False),
    ],
)
def test_wandb_login_is_needed_only_for_online_runs_without_credentials(
    monkeypatch, mode, env, api_key, expected
):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    fake_wandb = SimpleNamespace(api=SimpleNamespace(api_key=api_key))

    assert loggers.wandb_needs_login(fake_wandb, mode) is expected


def test_wandb_login_check_defers_to_wandb_when_credentials_cannot_be_read(monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)

    class Unreadable:
        @property
        def api_key(self):
            raise OSError("credential store unavailable")

    assert loggers.wandb_needs_login(SimpleNamespace(api=Unreadable()), None) is False


def _context(source):
    return SimpleNamespace(experiment_source=source, experiment_choice=None)


def test_task_with_nothing_to_learn_stops_before_training():
    source = REPO_ROOT / "configs" / "experiment" / "core_0d_minimal.yaml"
    experiment = load_experiment_cfg(source)

    with pytest.raises(ValueError, match="Nothing to train"):
        runner._require_trainable_task(BioMAREnv(experiment), experiment, _context(source))


def test_task_without_reward_terms_trains_with_a_notice(capsys):
    source = REPO_ROOT / "configs" / "experiment" / "core_0d_minimal.yaml"
    experiment = load_experiment_cfg(source)
    experiment.types["cell"].actions.proliferation.enabled = True

    runner._require_trainable_task(BioMAREnv(experiment), experiment, _context(source))

    assert "defines no reward terms" in capsys.readouterr().out


def test_trainable_task_with_rewards_passes_silently(capsys):
    source = REPO_ROOT / "examples" / "find_the_source" / "find_the_source.yaml"
    experiment = load_experiment_cfg(source)

    runner._require_trainable_task(BioMAREnv(experiment), experiment, _context(source))

    assert capsys.readouterr().out == ""


def test_stray_task_yaml_is_reported_before_training(tmp_path, monkeypatch):
    monkeypatch.delenv("BIOMARL_TASK_ROOT", raising=False)
    folder = tmp_path / "my_project"
    folder.mkdir()
    (folder / "task.yaml").write_text("world: {dim: 0}\n", encoding="utf-8")
    experiment_file = folder / "variant.yaml"
    experiment_file.write_text("world: {dim: 0}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="is not a task-package manifest"):
        runner._require_readable_task_manifest(_context(experiment_file))


def test_experiment_file_outside_any_task_package_needs_no_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv("BIOMARL_TASK_ROOT", raising=False)
    experiment_file = tmp_path / "variant.yaml"
    experiment_file.write_text("world: {dim: 0}\n", encoding="utf-8")

    runner._require_readable_task_manifest(_context(experiment_file))
    runner._require_readable_task_manifest(_context(None))
