# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import shlex

import pytest

from biomarl import example_cli


@pytest.fixture()
def recorded_runs(monkeypatch):
    """Record the commands a subcommand would run, without running them."""
    runs = []

    def fake_run(command, *, shown):
        runs.append({"command": [str(part) for part in command], "shown": [str(part) for part in shown]})

    monkeypatch.setattr(example_cli, "_run", fake_run)
    return runs


def test_every_example_is_complete():
    examples = example_cli.load_examples()

    assert [example.name for example in examples][:2] == ["population_size", "find_the_source"]
    for example in examples:
        assert example.task_file.is_file(), example.name
        # A file named task.yaml would be read as a task-package manifest.
        assert example.task_file.name != "task.yaml"
        assert (example.root / "README.md").is_file(), example.name
        assert example.quick_updates <= example.train_updates


@pytest.mark.parametrize("name", [example.name for example in example_cli.load_examples()])
def test_example_task_validates_with_its_training_settings(name, capsys):
    assert example_cli.main(["check", name]) == 0

    output = capsys.readouterr().out
    assert "is a valid task" in output
    assert "Reward (what training tries to raise):" in output
    assert "learns its behavior" in output


def test_check_names_the_problem_without_a_traceback(tmp_path, capsys):
    source = example_cli.get_example("find_the_source").task_file.read_text(encoding="utf-8")
    broken = tmp_path / "broken.yaml"
    broken.write_text(source.replace("field:source_cue:mean", "field:no_such_signal:mean"), encoding="utf-8")

    assert example_cli.main(["check", str(broken)]) == 1

    captured = capsys.readouterr()
    assert "Problem in" in captured.err
    assert "no_such_signal" in captured.err
    assert "Traceback" not in captured.err


def test_check_leaves_fixed_rate_channels_out_of_what_a_cell_controls(capsys):
    assert example_cli.main(["check", "population_size"]) == 0

    controls = next(
        line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("controls:")
    )
    # rec1 is listed as an action channel but held at a fixed rate in the task file.
    assert "rec1" not in controls
    assert "division (at least 16 hours apart)" in controls and "death" in controls


def test_check_reports_disturbances_and_the_unscored_start(capsys):
    assert example_cli.main(["check", "population_size"]) == 0

    output = capsys.readouterr().out
    assert "disturbance: every 200 steps the number of cells changes by -10 to 10" in output
    assert "starts between 4 and 16" in output
    assert "the first 50 steps of a run are not scored" in output


def test_unknown_example_lists_the_available_names(capsys):
    assert example_cli.main(["watch", "no_such_example"]) == 1

    assert "population_size" in capsys.readouterr().err


def test_train_builds_the_biomarl_train_command(recorded_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert example_cli.main(["train", "find_the_source", "--quick", "training.learning_rate=0.001"]) == 0

    example = example_cli.get_example("find_the_source")
    shown = recorded_runs[0]["shown"]
    assert shown[0] == "biomarl-train"
    command = recorded_runs[0]["command"]
    assert f"experiment_file={example.task_file}" in command
    assert "logging=off" in command
    assert f"run.steps={example.quick_updates}" in command
    assert "run.artifact_prefix=find_the_source" in command
    for override in example.train_overrides:
        assert override in command
    assert command[-1] == "training.learning_rate=0.001"
    assert "compute.device=gpu" not in command
    # Routine start-up and checkpoint messages are hidden unless --verbose is given.
    for override in example_cli._QUIET_LOGGING:
        assert override in command


@pytest.mark.parametrize(
    ("options", "mode"),
    [
        ([], None),
        (["--gpu"], None),
        (["logging=wandb", "logging.wandb.mode=offline"], "offline"),
        (["logging=wandb", "logging.wandb.project=teloscope-tour"], "online"),
    ],
)
def test_tracking_requires_an_explicit_choice(options, mode, recorded_runs, tmp_path, monkeypatch):
    from biomarl.config.runner_validation import compose_and_validate_runner_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WANDB_API_KEY", "test-only")
    assert example_cli.main(["train", "population_size", "--updates", "128", *options]) == 0
    overrides = recorded_runs[0]["shown"][1:]
    assert [arg for arg in overrides if arg.startswith("logging=")] == [
        "logging=off" if mode is None else "logging=wandb"
    ]
    settings = compose_and_validate_runner_config(overrides)
    assert settings.run.steps == 128
    logging = settings.logging
    assert logging.progress
    assert logging.wandb.enabled is (mode is not None)
    assert logging.wandb.mode == mode
    if mode == "online":
        assert logging.wandb.project == "teloscope-tour"


def test_train_replays_only_the_newly_reported_policy(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    old = Path("runs/artifacts/find_the_source-old")
    new = Path("wandb/offline-run/files/artifacts/find_the_source-new")
    for directory in (old, new):
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text("{}")
    summary = Path("runner_summary.json")
    summary.write_text(json.dumps({"artifact_dir": str(old.resolve())}))

    def finish_run(command, *, shown):
        summary.write_text(json.dumps({"artifact_dir": str(new.resolve())}))

    monkeypatch.setattr(example_cli, "_run", finish_run)
    args = ["train", "find_the_source", "logging=wandb", "logging.wandb.mode=offline"]
    assert example_cli.main(args) == 0
    output = capsys.readouterr().out
    assert f"biomarl-animate {shlex.quote(str(new))} --steps" in output
    assert str(old) not in output

    # A command which produces no new artifact must not replay the previous run.
    assert example_cli.main([*args, "--cfg", "job"]) == 0
    assert "biomarl-animate" not in capsys.readouterr().out


def test_train_verbose_keeps_the_full_log(recorded_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert example_cli.main(["train", "find_the_source", "--quick", "--verbose"]) == 0

    for override in example_cli._QUIET_LOGGING:
        assert override not in recorded_runs[0]["command"]


def test_quick_run_of_an_edited_copy_points_to_the_full_run_of_that_copy(
    recorded_runs, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert example_cli.main(["copy", "find_the_source", "my_migration.yaml"]) == 0

    assert example_cli.main(
        ["train", "find_the_source", "--task-file", "my_migration.yaml", "--quick"]
    ) == 0

    assert "train find_the_source --task-file my_migration.yaml`" in capsys.readouterr().out


def test_printed_commands_say_uv_run_when_started_through_uv(monkeypatch, capsys):
    monkeypatch.setenv("UV_RUN_RECURSION_DEPTH", "1")

    assert example_cli.main(["list"]) == 0

    assert "uv run biomarl-example watch" in capsys.readouterr().out


def test_check_reports_the_settings_a_newcomer_changes(tmp_path, capsys):
    source = example_cli.get_example("find_the_source").task_file.read_text(encoding="utf-8")
    edited = tmp_path / "slow.yaml"
    assert "vmax: 0.15" in source
    edited.write_text(source.replace("vmax: 0.15", "vmax: 0.03"), encoding="utf-8")

    assert example_cli.main(["check", str(edited)]) == 0

    output = capsys.readouterr().out
    assert "top speed vmax 0.03" in output
    assert "which way source_cue rises (grad:source_cue:x, grad:source_cue:y)" in output
    assert "starts 3.5 to 4 units from [5, 5]" in output
    assert "closeness of the cells to the nearest cell of the target type" in output


def test_train_can_use_an_edited_copy_and_require_a_gpu(recorded_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert example_cli.main(["copy", "find_the_source", "my_migration.yaml"]) == 0
    copied = tmp_path / "my_migration.yaml"

    assert example_cli.main(
        ["train", "find_the_source", "--task-file", str(copied), "--updates", "5", "--gpu"]
    ) == 0

    command = recorded_runs[0]["command"]
    assert f"experiment_file={copied.resolve()}" in command
    assert "run.steps=5" in command
    assert "run.artifact_prefix=my_migration" in command
    assert "compute.device=gpu" in command


def test_copy_refuses_reserved_names_and_existing_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    assert example_cli.main(["copy", "population_size", "task.yaml"]) == 1
    assert "task.yaml" in capsys.readouterr().err
    assert not (tmp_path / "task.yaml").exists()

    assert example_cli.main(["copy", "population_size", "mine"]) == 0
    # The next steps include a baseline preview and a preview of the copy at the same length.
    hints = capsys.readouterr().out
    assert "preview population_size\n" in hints
    assert f"preview mine.yaml --steps {example_cli.get_example('population_size').watch_steps}" in hints
    assert (tmp_path / "mine.yaml").read_text(encoding="utf-8") == example_cli.get_example(
        "population_size"
    ).task_file.read_text(encoding="utf-8")
    assert example_cli.main(["copy", "population_size", "mine.yaml"]) == 1
    assert "already exists" in capsys.readouterr().err


def test_watch_uses_the_included_policy(recorded_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    example = example_cli.get_example("population_size")
    if not example_cli._has_trained(example):
        pytest.skip("no trained policy is included with this example")

    assert example_cli.main(["watch", "population_size", "--untrained"]) == 0

    command = recorded_runs[0]["command"]
    assert str(example.trained_dir) in command
    assert "--random-policy" in command
    assert command[command.index("--steps") + 1] == str(example.watch_steps)
    # A well-mixed task is drawn as a plot, so no movie size is requested.
    assert Path(command[command.index("--output") + 1]).name == "untrained.png"
    assert "--pixels" not in command


def test_watch_asks_for_a_watchable_movie_size(recorded_runs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    assert example_cli.main(["watch", "find_the_source"]) == 0

    command = recorded_runs[0]["command"]
    assert Path(command[command.index("--output") + 1]).name == "trained.mp4"
    assert command[command.index("--pixels") + 1] == str(example_cli._MOVIE_PIXELS)


def test_missing_examples_folder_is_explained(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("BIOMARL_EXAMPLES_DIR", str(tmp_path / "absent"))

    assert example_cli.main(["list"]) == 1

    assert "No examples folder" in capsys.readouterr().err
