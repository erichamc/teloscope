# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Logging for training runs: TensorBoard, Weights & Biases and the console.

The trainer (``biomarl.train.mappo``) and the runner (``biomarl.runner``) build
these objects and hand the trainer one host callback. Everything here runs on
the host and only reads the metrics it is given, so nothing in this module
changes the training computation.

- ``TensorBoardLogger`` and ``WandbLogger`` write scalars to their backends.
- ``StreamingMetricLogger`` turns the per-type metric arrays the trainer logs
  into named scalars and forwards them to those two.
- ``metric_log_callback`` wraps a ``StreamingMetricLogger`` as the host
  callback the trainer calls at its logging cadence.
- ``TrainingLoggers.open`` starts the loggers a run's settings ask for and
  returns them with that callback; ``flush``, ``log_performance`` and ``close``
  cover the rest of a run.
- ``ConsoleProgress`` prints one progress line per logged update.
- ``chain_log_callbacks`` combines several host callbacks into one.
"""

from __future__ import annotations

import os
import threading
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

import jax
import jax.numpy as jnp
import numpy as np


class TensorBoardLogger:
    """Minimal TensorBoard logger that writes scalar summaries."""

    def __init__(self, log_dir: Path):
        self._writer = None
        self._event_pb = None
        self._summary_pb = None
        self._log_dir = log_dir
        try:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from tensorboard.compat.proto import event_pb2, summary_pb2
        except Exception as exc:  # pragma: no cover - import path issues
            warnings.warn(f"TensorBoard logging disabled: {exc}", stacklevel=2)
            return

        log_dir.mkdir(parents=True, exist_ok=True)
        self._event_pb = event_pb2
        self._summary_pb = summary_pb2
        self._writer = EventFileWriter(str(log_dir))

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if self._writer is None:
            return

        values = []
        for tag, value in scalars.items():
            if not np.isfinite(value):
                continue
            values.append(self._summary_pb.Summary.Value(tag=tag, simple_value=float(value)))

        if not values:
            return

        event = self._event_pb.Event(
            wall_time=time.time(),
            step=int(step),
            summary=self._summary_pb.Summary(value=values),
        )
        self._writer.add_event(event)

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def wandb_needs_login(wandb_module: Any, mode: Optional[str]) -> bool:
    """Return True when an online W&B run is requested and no login exists."""
    effective = str(mode or os.environ.get("WANDB_MODE") or "online").strip().lower()
    if effective not in {"online", "run"}:
        return False
    if os.environ.get("WANDB_API_KEY"):
        return False
    try:
        return not bool(wandb_module.api.api_key)
    except Exception:
        # An unreadable credential store is W&B's to report, not ours to guess.
        return False


class WandbLogger:
    """Thin wrapper around wandb logging with graceful degradation."""

    def __init__(
        self,
        *,
        project: Optional[str],
        entity: Optional[str],
        run_name: Optional[str],
        notes: Optional[str],
        tags: Optional[Tuple[str, ...]],
        mode: Optional[str],
        config: Optional[Dict[str, Any]],
        seed: Optional[int] = None,
        sync_tensorboard: bool,
        tensorboard_log_dir: Optional[Path],
    ):
        self._wandb = None
        self._run = None
        self._run_dir: Optional[str] = None
        try:
            import wandb  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            warnings.warn(f"W&B logging disabled: {exc}", stacklevel=2)
            return

        if wandb_needs_login(wandb, mode):
            # An online run without a login stops at an interactive prompt.
            print(
                "W&B logging skipped: no Weights & Biases login was found on this "
                "machine. Training continues and results are saved locally. Run "
                "`wandb login` to enable it, or pass logging=off to silence this notice.",
                flush=True,
            )
            return

        init_kwargs: Dict[str, Any] = {}
        if project:
            init_kwargs["project"] = project
        if entity:
            init_kwargs["entity"] = entity
        if run_name:
            init_kwargs["name"] = run_name
        if notes:
            init_kwargs["notes"] = notes
        resolved_tags: List[str] = []
        if tags:
            resolved_tags.extend([str(t) for t in tags if t is not None])
        if seed is not None:
            seed_tag = f"seed={int(seed)}"
            if seed_tag not in resolved_tags:
                resolved_tags.append(seed_tag)
        if resolved_tags:
            init_kwargs["tags"] = resolved_tags
        if mode:
            init_kwargs["mode"] = mode
        if config:
            init_config: Dict[str, Any] = dict(config)
        else:
            init_config = {}
        if seed is not None:
            run_cfg = init_config.get("run")
            if run_cfg is None or isinstance(run_cfg, dict):
                run_cfg = dict(run_cfg) if isinstance(run_cfg, dict) else {}
                run_cfg.setdefault("seed", int(seed))
                init_config["run"] = run_cfg
            else:
                init_config.setdefault("run_seed", int(seed))
        if init_config:
            init_kwargs["config"] = init_config
        sync_tb = bool(sync_tensorboard and tensorboard_log_dir is not None)
        if sync_tb:
            assert tensorboard_log_dir is not None  # mypy guard
            try:
                wandb.tensorboard.patch(root_logdir=str(tensorboard_log_dir))
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B TensorBoard sync disabled: {exc}", stacklevel=2)
                sync_tb = False

        if sync_tb:
            init_kwargs["sync_tensorboard"] = True

        try:
            self._run = wandb.init(**init_kwargs)
            self._wandb = wandb
            self._prefix_to_step: Dict[str, str] = {}
            self._defined_metrics: Set[str] = set()
            self._defined_step_metrics: Set[str] = set()
            run_dir = getattr(self._run, "dir", None)
            if not run_dir:
                settings = getattr(self._run, "settings", None)
                if settings is not None:
                    run_dir = getattr(settings, "files_dir", None) or getattr(settings, "run_dir", None)
            if run_dir:
                try:
                    self._run_dir = str(Path(run_dir))
                except TypeError:
                    self._run_dir = str(run_dir)
        except Exception as exc:  # pragma: no cover - runtime init failure
            warnings.warn(f"W&B logging disabled: {exc}", stacklevel=2)
            self._run = None
            self._wandb = None
            self._prefix_to_step = {}
            self._defined_metrics = set()
            self._defined_step_metrics = set()
            self._run_dir = None

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if self._wandb is None:
            return
        filtered = {k: float(v) for k, v in scalars.items() if np.isfinite(v)}
        if not filtered:
            return
        self._wandb.log(filtered, step=int(step))

    def ensure_step_metric(self, prefix: str, step_key: str) -> None:
        if self._run is None:
            return
        previous = self._prefix_to_step.get(prefix)
        if previous == step_key:
            return
        if previous is not None and previous != step_key:
            warnings.warn(
                f"W&B metric prefix '{prefix}' already registered with step '{previous}', skipping remap to '{step_key}'.",
                stacklevel=2,
            )
            return
        if step_key not in self._defined_step_metrics:
            try:
                self._run.define_metric(step_key, summary="last")
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B step metric definition failed for '{step_key}': {exc}", stacklevel=2)
            finally:
                self._defined_step_metrics.add(step_key)
        self._prefix_to_step[prefix] = step_key

    def ensure_series_metrics(self, prefix: str, step_key: str, metric_names: Iterable[str]) -> None:
        if self._run is None:
            return
        self.ensure_step_metric(prefix, step_key)
        for name in metric_names:
            if name == step_key or name == "global_step":
                continue
            if prefix and not name.startswith(prefix):
                continue
            if name in self._defined_metrics:
                continue
            try:
                self._run.define_metric(name, step_metric=step_key)
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B metric definition failed for '{name}': {exc}", stacklevel=2)
            finally:
                self._defined_metrics.add(name)

    def close(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            finally:
                self._run = None
                self._wandb = None

    @property
    def run_dir(self) -> Optional[str]:
        return self._run_dir


class StreamingMetricLogger:
    """Buffers per-step scalars and forwards to configured loggers (thread-safe)."""

    def __init__(
        self,
        *,
        tb_logger: Optional[TensorBoardLogger],
        wandb_logger: Optional[WandbLogger],
        type_names: Tuple[str, ...],
        flush_interval: int,
        initial_step: int = 0,
    ):
        self._tb_logger = tb_logger
        self._wandb_logger = wandb_logger
        self._type_names = type_names
        self._flush_interval = max(1, int(flush_interval) if flush_interval else 1)
        self._lock = threading.Lock()
        self._pending: Dict[int, List[Tuple[int, Dict[str, float]]]] = defaultdict(list)
        self._step_offsets: Dict[int, int] = defaultdict(int)
        self._default_seed_key = -1
        if initial_step:
            self._step_offsets[self._default_seed_key] = int(initial_step)

    def on_step(self, seed_label: Optional[int], step: int, metrics_by_type: Dict[str, Any]) -> None:
        scalars = self._format_scalars(metrics_by_type)
        if not scalars:
            return

        seed_key = self._default_seed_key if seed_label is None else int(seed_label)
        to_flush: Optional[List[Tuple[int, Dict[str, float]]]] = None
        with self._lock:
            bucket = self._pending[seed_key]
            bucket.append((step, scalars))
            if len(bucket) >= self._flush_interval:
                to_flush = list(bucket)
                bucket.clear()
        if to_flush:
            self._emit(seed_key, to_flush)

    def _format_scalars(self, metrics_by_type: Dict[str, Any]) -> Dict[str, float]:
        scalars: Dict[str, float] = {}
        for metric_name, values in metrics_by_type.items():
            arr = np.asarray(values)
            if arr.ndim != 1:
                continue
            count_types = min(arr.shape[0], len(self._type_names))
            for idx in range(count_types):
                val = arr[idx]
                if np.isfinite(val):
                    scalars[f"{metric_name}/{self._type_names[idx]}"] = float(val)
            finite = arr[np.isfinite(arr)]
            if finite.size:
                scalars[f"{metric_name}/mean"] = float(finite.mean())
        return scalars

    def flush(self) -> None:
        with self._lock:
            pending_copy = {
                seed_key: list(items)
                for seed_key, items in self._pending.items()
                if items
            }
            for bucket in self._pending.values():
                bucket.clear()
        for seed_key, items in pending_copy.items():
            self._emit(seed_key, items)

    def close(self) -> None:
        self.flush()

    def set_step_offset(self, offset: int, seed_label: Optional[int] = None) -> None:
        seed_key = self._default_seed_key if seed_label is None else int(seed_label)
        with self._lock:
            self._step_offsets[seed_key] = int(offset)

    def _emit(self, seed_key: int, items: List[Tuple[int, Dict[str, float]]]) -> None:
        if not items:
            return
        items.sort(key=lambda x: x[0])
        offset = self._step_offsets.get(seed_key, 0)
        for step, scalars in items:
            eff_step = int(step + offset)
            scalars = dict(scalars)
            scalars.setdefault("global_step", float(eff_step))
            if self._wandb_logger is not None:
                self._wandb_logger.ensure_series_metrics("", "global_step", tuple(scalars.keys()))
            if self._tb_logger is not None:
                self._tb_logger.log_scalars(eff_step, scalars)
            if self._wandb_logger is not None:
                self._wandb_logger.log_scalars(eff_step, scalars)
        if self._tb_logger is not None:
            self._tb_logger.flush()


def metric_log_callback(
    buffer: StreamingMetricLogger,
) -> Callable[[Dict[str, jnp.ndarray]], None]:
    """Return the host callback that feeds the trainer's logged metrics to ``buffer``.

    The trainer adds ``_step`` (the update number) and, when it knows the seed,
    ``_seed`` to the metrics it logs; both are removed before the scalars are
    formatted.
    """

    def _host_log_callback(metrics: Dict[str, jnp.ndarray]) -> None:
        numpy_metrics = {k: np.asarray(v) for k, v in metrics.items()}
        step_arr = numpy_metrics.pop("_step", None)
        if step_arr is None:
            raise ValueError("Streaming metric callback missing '_step' value.")
        step = int(np.asarray(step_arr).item())
        seed_arr = numpy_metrics.pop("_seed", None)
        seed_label: Optional[int] = None
        if seed_arr is not None:
            seed_val = int(np.asarray(seed_arr).item())
            if seed_val >= 0:
                seed_label = seed_val
        buffer.on_step(seed_label, step, numpy_metrics)

    return _host_log_callback


def should_log_direct_wandb_metrics(
    wandb_logger: Optional[WandbLogger],
    tb_logger: Optional[TensorBoardLogger],
    *,
    sync_tensorboard: bool,
) -> bool:
    """Avoid duplicate W&B metric streams when TensorBoard sync is active."""
    return wandb_logger is not None and not (bool(sync_tensorboard) and tb_logger is not None)


@dataclass
class TrainingLoggers:
    """The loggers of one training run and the host callback that feeds them.

    ``TrainingLoggers.open`` builds them from the trainer's settings; the trainer
    (``biomarl.train.mappo.train``) and the runner's checkpointed path both use
    it, so a run logs the same way through either.

    Attributes:
        log_dir: Folder of the TensorBoard files, or None when nothing is written.
        tensorboard: The TensorBoard logger, or None.
        wandb: The Weights & Biases logger, or None.
        direct_wandb: ``wandb`` when it is sent metrics directly, None when it
            reads them from the TensorBoard files (``wandb_sync_tensorboard``).
        buffer: Turns the trainer's logged metrics into scalars for the loggers.
        callback: Host callback to hand to the trainer, or None with no logger.
        log_seed: Seed label the trainer attaches to the metrics it logs.
    """

    log_dir: Optional[Path] = None
    tensorboard: Optional[TensorBoardLogger] = None
    wandb: Optional[WandbLogger] = None
    direct_wandb: Optional[WandbLogger] = None
    buffer: Optional[StreamingMetricLogger] = None
    callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None
    log_seed: Optional[jax.Array] = None

    @classmethod
    def open(
        cls,
        config: Any,
        *,
        type_names: Tuple[str, ...],
        rng_key: Optional[jax.Array] = None,
    ) -> "TrainingLoggers":
        """Start the loggers that ``config`` asks for.

        ``config`` is the trainer's settings (``MAPPOConfig``); this reads
        ``log_dir``, ``log_to_tensorboard``, ``log_to_wandb``, ``seed`` and the
        ``wandb_*`` fields. ``type_names`` are the trainable cell types, in the
        order of the last axis of the metrics the trainer logs.

        The W&B run starts before the TensorBoard writer is created. With
        ``wandb_sync_tensorboard`` on, W&B learns of a TensorBoard folder only
        from a writer created while its run is active, so the other order would
        sync nothing.
        """
        needs_tensorboard = (
            config.log_to_tensorboard
            or (config.log_to_wandb and config.wandb_sync_tensorboard)
        )

        log_dir: Optional[Path] = None
        if config.log_dir is not None:
            log_dir = Path(config.log_dir)
        elif needs_tensorboard:
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            log_dir = Path("runs") / "mappo" / timestamp

        seed_for_wandb: Optional[int] = None
        if config.seed is not None:
            seed_for_wandb = int(config.seed)
        elif rng_key is not None:
            try:
                key_data = jax.random.key_data(rng_key)
                seed_for_wandb = int(np.asarray(key_data[1]).astype(np.uint32).item())
            except Exception:
                seed_for_wandb = None

        wandb_logger: Optional[WandbLogger] = None
        if config.log_to_wandb:
            wandb_logger = WandbLogger(
                project=config.wandb_project,
                entity=config.wandb_entity,
                run_name=config.wandb_run_name,
                notes=config.wandb_notes,
                tags=config.wandb_tags,
                mode=config.wandb_mode,
                config=config.wandb_config,
                seed=seed_for_wandb,
                sync_tensorboard=config.wandb_sync_tensorboard,
                tensorboard_log_dir=log_dir,
            )

        log_seed: Optional[jax.Array] = None
        if rng_key is not None:
            key_data = jax.random.key_data(rng_key)
            log_seed = key_data[1].astype(jnp.int32)
        elif config.seed is not None:
            log_seed = jnp.asarray(config.seed, dtype=jnp.int32)

        tensorboard_logger: Optional[TensorBoardLogger] = None
        if needs_tensorboard and log_dir is not None:
            tensorboard_logger = TensorBoardLogger(log_dir)

        direct_wandb_logger = (
            wandb_logger
            if should_log_direct_wandb_metrics(
                wandb_logger,
                tensorboard_logger,
                sync_tensorboard=config.wandb_sync_tensorboard,
            )
            else None
        )

        buffer: Optional[StreamingMetricLogger] = None
        callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None
        if tensorboard_logger is not None or wandb_logger is not None:
            # Callback cadence already throttles logs; flush immediately to avoid squaring the interval.
            buffer = StreamingMetricLogger(
                tb_logger=tensorboard_logger,
                wandb_logger=direct_wandb_logger,
                type_names=type_names,
                flush_interval=1,
            )
            callback = metric_log_callback(buffer)

        return cls(
            log_dir=log_dir,
            tensorboard=tensorboard_logger,
            wandb=wandb_logger,
            direct_wandb=direct_wandb_logger,
            buffer=buffer,
            callback=callback,
            log_seed=log_seed,
        )

    @property
    def wandb_run_dir(self) -> Optional[str]:
        """Folder of the W&B run, or None without W&B (or when its start failed)."""
        return self.wandb.run_dir if self.wandb is not None else None

    def flush(self) -> None:
        """Send any metrics still held in the buffer to the loggers."""
        if self.buffer is not None:
            self.buffer.flush()

    def log_performance(self, *, step: int, updates: int, elapsed: float) -> None:
        """Log the pace of ``updates`` training updates that took ``elapsed`` seconds."""
        if updates <= 0 or elapsed <= 0.0:
            return
        scalars = {
            "performance/steps_per_second": float(updates / elapsed),
            "performance/seconds_per_step": float(elapsed / updates),
        }
        if self.tensorboard is not None:
            self.tensorboard.log_scalars(step, scalars)
        if self.direct_wandb is not None:
            self.direct_wandb.log_scalars(step, scalars)

    def close(self) -> None:
        """Flush the buffer, then close TensorBoard and finish the W&B run."""
        if self.buffer is not None:
            self.buffer.close()
        if self.tensorboard is not None:
            self.tensorboard.close()
        if self.wandb is not None:
            self.wandb.close()


def format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 90.0:
        return f"{seconds:.0f} s"
    minutes = seconds / 60.0
    if minutes < 90.0:
        return f"{minutes:.0f} min"
    hours, rest = divmod(round(minutes), 60)
    return f"{hours} h {rest} min"


class ConsoleProgress:
    """Print reward, pace and time remaining for each logged training update.

    The trainer calls this on the host at its logging cadence (the first update
    and then every ``log_flush_interval`` updates). It reads the metrics it is
    given and changes nothing in the training computation.
    """

    def __init__(
        self,
        total_updates: int,
        *,
        emit: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self._total = int(total_updates)
        self._emit = emit or (lambda line: print(line, flush=True))
        self._clock = clock
        self._created = clock()
        self._first: Optional[Tuple[int, float]] = None

    @staticmethod
    def _mean(metrics: Mapping[str, Any], name: str) -> Optional[float]:
        if name not in metrics:
            return None
        values = np.asarray(metrics[name], dtype=np.float64)
        if values.size == 0 or not np.isfinite(values).any():
            return None
        return float(np.nanmean(values))

    def __call__(self, metrics: Mapping[str, Any]) -> None:
        now = self._clock()
        step = int(np.asarray(metrics["_step"]).item())
        parts = [f"update {step:>{len(str(self._total))}d}/{self._total}"]
        rewards = [
            f"{label} {value:.3f}"
            for label, value in (
                ("global", self._mean(metrics, "global_reward")),
                ("individual", self._mean(metrics, "reward")),
            )
            if value is not None
        ]
        if rewards:
            parts.append("reward: " + ", ".join(rewards))
        cells = self._mean(metrics, "alive_agents")
        if cells is not None:
            parts.append(f"{cells:.1f} living cells")
        if self._first is None:
            self._first = (step, now)
            parts.append(
                f"first update after {format_duration(now - self._created)} "
                "(includes compilation)"
            )
        elif step > self._first[0]:
            pace = (now - self._first[1]) / (step - self._first[0])
            parts.append(f"{pace:.2f} s/update")
            remaining = self._total - step
            if remaining > 0:
                parts.append(f"about {format_duration(pace * remaining)} left")
        self._emit("[train] " + " | ".join(parts))


def chain_log_callbacks(
    *callbacks: Optional[Callable[[Dict[str, jnp.ndarray]], None]],
) -> Optional[Callable[[Dict[str, jnp.ndarray]], None]]:
    """Combine host log callbacks; None when there is nothing to call."""
    active = tuple(callback for callback in callbacks if callback is not None)
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def _chained(metrics: Dict[str, jnp.ndarray]) -> None:
        for callback in active:
            callback(metrics)

    return _chained


def log_training_metrics(
    metrics_time_env: Dict[str, Any],
    type_names: Tuple[str, ...],
    *,
    tb_logger: Optional[TensorBoardLogger],
    wandb_logger: Optional[WandbLogger],
    step_offset: int = 0,
) -> None:
    """Emit per-step scalar metrics to configured loggers (mean over envs)."""
    if tb_logger is None and wandb_logger is None:
        return

    # Host-side copy (dict[str, np.ndarray] with shape [steps, envs, n_types])
    metrics_host = jax.device_get(metrics_time_env)
    if not metrics_host:
        return

    sample = next(iter(metrics_host.values()))
    if sample.size == 0:
        return

    num_steps = sample.shape[0]
    for step_idx in range(num_steps):
        scalars: Dict[str, float] = {}
        for metric_name, values in metrics_host.items():
            if values.ndim == 3:
                row = np.mean(values, axis=1)[step_idx]
            elif values.ndim == 2:
                row = values[step_idx]
            else:
                continue
            for type_idx, tname in enumerate(type_names):
                if type_idx >= row.shape[0]:
                    continue
                val = row[type_idx]
                if np.isfinite(val):
                    scalars[f"{metric_name}/{tname}"] = float(val)
            finite = row[np.isfinite(row)]
            if finite.size:
                scalars[f"{metric_name}/mean"] = float(finite.mean())

        global_step = step_offset + step_idx + 1
        if tb_logger is not None and scalars:
            tb_logger.log_scalars(global_step, scalars)
        if wandb_logger is not None and scalars:
            wandb_logger.log_scalars(global_step, scalars)

    if tb_logger is not None:
        tb_logger.flush()
