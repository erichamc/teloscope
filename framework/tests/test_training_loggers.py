# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The logger set-up shared by ``mappo.train`` and the runner's checkpointed path."""

from pathlib import Path

import jax
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader

from biomarl.train import loggers
from biomarl.train.mappo import MAPPOConfig

TYPES = ("prey", "predator")


@pytest.fixture
def calls(monkeypatch):
    """Replace both backends with stand-ins that record what happens to them, in order."""
    record = []

    class FakeWandb:
        run_dir = "wandb/offline-run-test/files"

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            record.append(("wandb", "created"))

        def ensure_series_metrics(self, *_args, **_kwargs):
            pass

        def log_scalars(self, step, scalars):
            record.append(("wandb", "log", int(step), dict(scalars)))

        def close(self):
            record.append(("wandb", "closed"))

    class FakeTensorBoard:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            record.append(("tensorboard", "created"))

        def log_scalars(self, step, scalars):
            record.append(("tensorboard", "log", int(step), dict(scalars)))

        def flush(self):
            pass

        def close(self):
            record.append(("tensorboard", "closed"))

    monkeypatch.setattr(loggers, "WandbLogger", FakeWandb)
    monkeypatch.setattr(loggers, "TensorBoardLogger", FakeTensorBoard)
    return record


def _logged(record, backend):
    return [entry[2:] for entry in record if entry[:2] == (backend, "log")]


def test_no_logging_opens_nothing(calls):
    run_loggers = loggers.TrainingLoggers.open(MAPPOConfig(), type_names=TYPES)

    assert calls == []
    assert run_loggers.tensorboard is None and run_loggers.wandb is None
    assert run_loggers.buffer is None and run_loggers.callback is None
    assert run_loggers.log_dir is None and run_loggers.wandb_run_dir is None
    assert run_loggers.log_seed is None

    run_loggers.flush()
    run_loggers.log_performance(step=3, updates=3, elapsed=1.5)
    run_loggers.close()
    assert calls == []


def test_wandb_starts_before_the_tensorboard_writer(calls, tmp_path):
    # W&B registers a TensorBoard folder only for writers created while its run is active.
    config = MAPPOConfig(
        log_to_wandb=True, wandb_sync_tensorboard=True, log_dir=str(tmp_path), seed=11,
        wandb_project="unit-test", wandb_mode="offline",
    )
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)

    assert calls == [("wandb", "created"), ("tensorboard", "created")]
    assert run_loggers.log_dir == tmp_path
    assert run_loggers.tensorboard.log_dir == tmp_path
    assert run_loggers.wandb.kwargs["tensorboard_log_dir"] == tmp_path
    assert run_loggers.wandb.kwargs["sync_tensorboard"] is True
    assert run_loggers.wandb.kwargs["project"] == "unit-test"
    assert run_loggers.wandb.kwargs["mode"] == "offline"
    assert run_loggers.wandb.kwargs["seed"] == 11
    assert run_loggers.wandb_run_dir == "wandb/offline-run-test/files"


def test_synced_wandb_reads_tensorboard_and_is_sent_nothing_directly(calls, tmp_path):
    config = MAPPOConfig(log_to_wandb=True, wandb_sync_tensorboard=True, log_dir=str(tmp_path))
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)

    assert run_loggers.direct_wandb is None
    run_loggers.callback({"_step": np.asarray(2), "reward": np.asarray([1.0, 3.0])})
    run_loggers.log_performance(step=4, updates=4, elapsed=2.0)

    assert _logged(calls, "wandb") == []
    assert [step for step, _ in _logged(calls, "tensorboard")] == [2, 4]


def test_wandb_alone_is_sent_metrics_directly(calls):
    run_loggers = loggers.TrainingLoggers.open(MAPPOConfig(log_to_wandb=True), type_names=TYPES)

    assert calls == [("wandb", "created")]
    assert run_loggers.tensorboard is None and run_loggers.log_dir is None
    assert run_loggers.direct_wandb is run_loggers.wandb

    run_loggers.callback({"_step": np.asarray(2), "reward": np.asarray([1.0, 3.0])})
    run_loggers.log_performance(step=4, updates=4, elapsed=2.0)

    assert _logged(calls, "wandb") == [
        (2, {"reward/prey": 1.0, "reward/predator": 3.0, "reward/mean": 2.0, "global_step": 2.0}),
        (4, {"performance/steps_per_second": 2.0, "performance/seconds_per_step": 0.5}),
    ]


def test_both_backends_without_sync_each_get_the_metrics(calls, tmp_path):
    config = MAPPOConfig(log_to_wandb=True, log_to_tensorboard=True, log_dir=str(tmp_path))
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)

    run_loggers.callback({"_step": np.asarray(1), "reward": np.asarray([0.5, 0.5])})

    assert run_loggers.direct_wandb is run_loggers.wandb
    assert _logged(calls, "wandb") == _logged(calls, "tensorboard")
    assert [step for step, _ in _logged(calls, "wandb")] == [1]


@pytest.mark.parametrize("updates, elapsed", [(0, 1.0), (3, 0.0)])
def test_performance_needs_updates_and_elapsed_time(calls, tmp_path, updates, elapsed):
    config = MAPPOConfig(log_to_tensorboard=True, log_dir=str(tmp_path))
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)

    run_loggers.log_performance(step=3, updates=updates, elapsed=elapsed)

    assert _logged(calls, "tensorboard") == []


def test_close_flushes_held_metrics_then_closes_tensorboard_then_wandb(calls, tmp_path):
    config = MAPPOConfig(log_to_wandb=True, log_to_tensorboard=True, log_dir=str(tmp_path))
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)
    # Hold one update back, as a larger flush interval would.
    run_loggers.buffer._flush_interval = 2
    run_loggers.callback({"_step": np.asarray(1), "reward": np.asarray([0.5, 0.5])})
    assert _logged(calls, "tensorboard") == []

    run_loggers.close()

    kinds = [entry[:2] for entry in calls]
    assert kinds == [
        ("wandb", "created"), ("tensorboard", "created"),
        ("tensorboard", "log"), ("wandb", "log"),
        ("tensorboard", "closed"), ("wandb", "closed"),
    ]


def test_tensorboard_folder_defaults_under_runs(calls):
    run_loggers = loggers.TrainingLoggers.open(
        MAPPOConfig(log_to_tensorboard=True), type_names=TYPES
    )

    assert run_loggers.log_dir.parts[:2] == ("runs", "mappo")
    assert len(run_loggers.log_dir.parts) == 3
    assert run_loggers.tensorboard.log_dir == run_loggers.log_dir


def test_a_folder_without_a_logger_is_reported_and_nothing_is_written(calls, tmp_path):
    run_loggers = loggers.TrainingLoggers.open(
        MAPPOConfig(log_dir=str(tmp_path / "logs")), type_names=TYPES
    )

    assert calls == []
    assert run_loggers.log_dir == tmp_path / "logs"
    assert run_loggers.callback is None
    assert not (tmp_path / "logs").exists()


def test_seed_labels_come_from_the_settings_or_the_random_key(calls):
    key = jax.random.PRNGKey(5)
    key_word = int(np.asarray(jax.random.key_data(key)[1]).astype(np.uint32).item())

    from_settings = loggers.TrainingLoggers.open(
        MAPPOConfig(log_to_wandb=True, seed=7), type_names=TYPES
    )
    assert from_settings.wandb.kwargs["seed"] == 7
    assert int(from_settings.log_seed) == 7 and from_settings.log_seed.dtype == np.int32

    from_key = loggers.TrainingLoggers.open(
        MAPPOConfig(log_to_wandb=True), type_names=TYPES, rng_key=key
    )
    assert from_key.wandb.kwargs["seed"] == key_word
    assert int(from_key.log_seed) == np.asarray(key_word, dtype=np.uint32).astype(np.int32)

    # With both, W&B is tagged with the configured seed and metrics carry the key's label.
    both = loggers.TrainingLoggers.open(
        MAPPOConfig(log_to_wandb=True, seed=7), type_names=TYPES, rng_key=key
    )
    assert both.wandb.kwargs["seed"] == 7
    assert int(both.log_seed) == int(from_key.log_seed)


def test_tensorboard_file_holds_the_logged_scalars(tmp_path):
    config = MAPPOConfig(log_to_tensorboard=True, log_dir=str(tmp_path))
    run_loggers = loggers.TrainingLoggers.open(config, type_names=TYPES)
    run_loggers.callback({
        "_step": np.asarray(2),
        "_seed": np.asarray(5),
        "reward": np.asarray([1.0, 3.0]),
        "per_env": np.zeros((4, 2)),  # not one value per type: left out
    })
    run_loggers.log_performance(step=4, updates=4, elapsed=2.0)
    run_loggers.close()

    (event_file,) = Path(tmp_path).glob("events.out.tfevents*")
    # The loader hands scalars back in tensor form.
    scalars = {
        (int(event.step), value.tag): float(value.tensor.float_val[0])
        for event in EventFileLoader(str(event_file)).Load()
        for value in event.summary.value
    }
    assert scalars == {
        (2, "reward/prey"): 1.0,
        (2, "reward/predator"): 3.0,
        (2, "reward/mean"): 2.0,
        (2, "global_step"): 2.0,
        (4, "performance/steps_per_second"): 2.0,
        (4, "performance/seconds_per_step"): 0.5,
    }
