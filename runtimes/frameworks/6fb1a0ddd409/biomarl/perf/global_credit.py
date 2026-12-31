# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Focused performance probes for MAPPO global-credit estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
import time
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    RewardsTermCfg,
    TypePerturbationsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import (
    MAPPOConfig,
    build_agent_conditioned_global_targets,
    build_runner,
    compute_gae_global,
    compute_gae_individual,
    compute_life_safe_agent_gae,
)


GLOBAL_CREDIT_LIFECYCLES = frozenset(
    {"no_death", "moderate_death", "same_step_reuse"}
)


@dataclass(frozen=True)
class GlobalCreditBenchmarkConfig:
    time_steps: int
    num_envs: int
    slots: int
    lifecycle: str = "moderate_death"
    warmup_calls: int = 2
    measure_calls: int = 7
    seed: int = 0
    individual_gamma: float = 0.95
    global_gamma: float = 0.95
    lam: float = 0.95

    def __post_init__(self):
        if self.time_steps <= 0 or self.num_envs <= 0 or self.slots <= 0:
            raise ValueError("time_steps, num_envs, and slots must be positive.")
        if self.lifecycle not in GLOBAL_CREDIT_LIFECYCLES:
            raise ValueError(
                f"Unsupported lifecycle={self.lifecycle!r}; expected one of "
                f"{sorted(GLOBAL_CREDIT_LIFECYCLES)}."
            )
        if self.warmup_calls < 0 or self.measure_calls <= 0:
            raise ValueError(
                "warmup_calls must be non-negative and measure_calls positive."
            )


@dataclass(frozen=True)
class GlobalCreditTrainingBenchmarkConfig:
    horizon: int = 32
    num_envs: int = 16
    num_types: int = 1
    slots_per_type: int = 8
    hidden_dim: int = 32
    minibatch_size: int = 1024
    epochs: int = 1
    warmup_updates: int = 2
    measure_updates: int = 7
    seed: int = 0
    individual_gamma: float = 0.95
    global_gamma: float = 0.95
    lam: float = 0.95
    wG: float = 0.5
    modes: tuple[str, ...] = (
        "env_shared",
        "agent_conditioned",
        "agent_life_gae",
    )

    def __post_init__(self):
        for name in (
            "horizon",
            "num_envs",
            "num_types",
            "slots_per_type",
            "hidden_dim",
            "minibatch_size",
            "epochs",
            "measure_updates",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.warmup_updates < 0:
            raise ValueError("warmup_updates must be non-negative.")
        for name in ("individual_gamma", "global_gamma", "lam", "wG"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1].")
        unknown = set(self.modes) - {
            "env_shared",
            "agent_conditioned",
            "agent_life_gae",
        }
        if unknown:
            raise ValueError(f"Unsupported global-credit modes: {sorted(unknown)}")


def estimate_global_credit_tensor_bytes(
    time_steps: int,
    num_envs: int,
    slots: int,
) -> Mapping[str, int]:
    """Name persistent payloads and conservative compiler transients."""
    t, e, n = int(time_steps), int(num_envs), int(slots)
    if t <= 0 or e <= 0 or n <= 0:
        raise ValueError("time_steps, num_envs, and slots must be positive.")
    slot_f32 = t * e * n * 4
    slot_i32 = t * e * n * 4
    slot_bool = t * e * n
    env_f32 = t * e * 4
    env_bool = t * e
    bootstrap_slot_f32 = e * n * 4
    bootstrap_slot_i32 = e * n * 4
    bootstrap_slot_bool = e * n
    bootstrap_env_f32 = e * 4
    return {
        "agent_global_values": slot_f32,
        "agent_global_value_last": bootstrap_slot_f32,
        "alive": slot_bool,
        "alive_last": bootstrap_slot_bool,
        "life_id": slot_i32,
        "life_id_last": bootstrap_slot_i32,
        "environment_rewards": env_f32,
        "environment_values": env_f32,
        "environment_advantages_raw": env_f32,
        "environment_done": env_bool,
        "environment_value_last": bootstrap_env_f32,
        "individual_advantages_and_returns": 2 * slot_f32,
        "agent_global_advantages_and_returns": 2 * slot_f32,
        "agent_life_gae_increment_over_agent_conditioned": bootstrap_slot_f32,
        "continuity_mask_transient": slot_bool,
        "affine_scan_inputs_transient_upper_bound": 4 * slot_f32,
        "life_scan_carry_upper_bound": 2 * bootstrap_slot_f32,
    }


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _lifecycle_arrays(config: GlobalCreditBenchmarkConfig):
    t, e, n = config.time_steps, config.num_envs, config.slots
    base_ids = np.arange(e * n, dtype=np.int32).reshape(e, n) + 1
    if config.lifecycle == "no_death":
        alive = np.ones((t, e, n), dtype=bool)
        life_ids = np.broadcast_to(base_ids[None, ...], alive.shape).copy()
        alive_last = np.ones((e, n), dtype=bool)
        life_id_last = base_ids.copy()
    elif config.lifecycle == "moderate_death":
        rng = np.random.default_rng(config.seed + 11)
        death_time = rng.integers(max(t // 3, 1), t + 1, size=(e, n))
        rows = np.arange(t, dtype=np.int32)[:, None, None]
        alive = rows < death_time[None, ...]
        life_ids = np.broadcast_to(base_ids[None, ...], alive.shape).copy()
        alive_last = death_time > t
        life_id_last = base_ids.copy()
    else:
        alive = np.ones((t, e, n), dtype=bool)
        generation = np.arange(t, dtype=np.int32)[:, None, None]
        life_ids = base_ids[None, ...] + generation * np.int32(e * n + 1)
        alive_last = np.ones((e, n), dtype=bool)
        life_id_last = base_ids + np.int32(t * (e * n + 1))
    return tuple(
        jnp.asarray(value)
        for value in (alive, alive_last, life_ids, life_id_last)
    )


def _synthetic_inputs(config: GlobalCreditBenchmarkConfig) -> Mapping[str, Any]:
    t, e, n = config.time_steps, config.num_envs, config.slots
    key = jax.random.PRNGKey(config.seed)
    keys = jax.random.split(key, 8)
    alive, alive_last, life_ids, life_id_last = _lifecycle_arrays(config)
    done_env = jnp.zeros((t, e), dtype=jnp.bool_).at[-1].set(True)
    global_rewards = jax.random.normal(keys[0], (t, e), dtype=jnp.float32)
    environment_values = jax.random.normal(keys[1], (t, e), dtype=jnp.float32)
    environment_value_last = jax.random.normal(keys[2], (e,), dtype=jnp.float32)
    environment_advantages, environment_returns = compute_gae_global(
        global_rewards,
        environment_values,
        environment_value_last,
        done_env,
        config.global_gamma,
        config.lam,
    )
    return {
        "individual_rewards": jax.random.normal(
            keys[3], (t, e, n), dtype=jnp.float32
        ),
        "individual_values": jax.random.normal(
            keys[4], (t, e, n), dtype=jnp.float32
        ),
        "individual_value_last": jax.random.normal(
            keys[5], (e, n), dtype=jnp.float32
        ),
        "alive": alive,
        "alive_last": alive_last,
        "life_ids": life_ids,
        "life_id_last": life_id_last,
        "global_rewards": global_rewards,
        "global_agent_values": jax.random.normal(
            keys[6], (t, e, n), dtype=jnp.float32
        ),
        "global_agent_value_last": jax.random.normal(
            keys[7], (e, n), dtype=jnp.float32
        ),
        "environment_values": environment_values,
        "environment_value_last": environment_value_last,
        "environment_advantages_raw": environment_advantages,
        "environment_returns": environment_returns,
        "done_env": done_env,
    }


def _timings(call, *, warmup_calls: int, measure_calls: int):
    start = time.perf_counter()
    first = call()
    _block_tree(first)
    compile_plus_first = time.perf_counter() - start
    for _ in range(warmup_calls):
        result = call()
        _block_tree(result)
    samples = []
    for _ in range(measure_calls):
        start = time.perf_counter()
        result = call()
        _block_tree(result)
        samples.append(time.perf_counter() - start)
    return {
        "compile_plus_first_s": float(compile_plus_first),
        "steady_median_s": float(statistics.median(samples)),
        "steady_mean_s": float(statistics.fmean(samples)),
        "steady_stdev_s": (
            float(statistics.stdev(samples)) if len(samples) > 1 else 0.0
        ),
        "steady_samples_s": [float(value) for value in samples],
    }


def _paired_timings(
    reference_call,
    candidate_call,
    *,
    warmup_pairs: int,
    measure_pairs: int,
):
    """Measure alternating synchronized calls to limit order/frequency bias."""

    def _elapsed(call):
        start = time.perf_counter()
        result = call()
        _block_tree(result)
        return time.perf_counter() - start

    for pair_index in range(warmup_pairs):
        calls = (
            (reference_call, candidate_call)
            if pair_index % 2 == 0
            else (candidate_call, reference_call)
        )
        for call in calls:
            _elapsed(call)

    reference_samples = []
    candidate_samples = []
    for pair_index in range(measure_pairs):
        if pair_index % 2 == 0:
            reference_elapsed = _elapsed(reference_call)
            candidate_elapsed = _elapsed(candidate_call)
        else:
            candidate_elapsed = _elapsed(candidate_call)
            reference_elapsed = _elapsed(reference_call)
        reference_samples.append(reference_elapsed)
        candidate_samples.append(candidate_elapsed)
    ratio_samples = [
        candidate / max(reference, 1e-12)
        for reference, candidate in zip(
            reference_samples, candidate_samples
        )
    ]
    return {
        "reference_samples_s": [float(value) for value in reference_samples],
        "candidate_samples_s": [float(value) for value in candidate_samples],
        "ratio_samples": [float(value) for value in ratio_samples],
        "reference_median_s": float(statistics.median(reference_samples)),
        "candidate_median_s": float(statistics.median(candidate_samples)),
        "ratio_median": float(statistics.median(ratio_samples)),
        "ratio_mean": float(statistics.fmean(ratio_samples)),
        "ratio_stdev": (
            float(statistics.stdev(ratio_samples))
            if len(ratio_samples) > 1
            else 0.0
        ),
    }


def benchmark_global_credit_estimators(
    config: GlobalCreditBenchmarkConfig,
) -> Mapping[str, Any]:
    """Benchmark legacy target construction and the fused life-safe scan."""
    inputs = _synthetic_inputs(config)
    individual_args = (
        inputs["individual_rewards"],
        inputs["individual_values"],
        inputs["individual_value_last"],
        inputs["alive"],
        inputs["alive_last"],
        inputs["life_ids"],
        inputs["life_id_last"],
        inputs["done_env"],
    )

    def _individual_outputs(
        rewards,
        values,
        value_last,
        alive,
        alive_last,
        life_ids,
        life_id_last,
        done_env,
    ):
        return compute_gae_individual(
            rewards,
            values,
            value_last,
            alive,
            alive_last,
            life_ids,
            life_id_last,
            done_env,
            config.individual_gamma,
            config.lam,
        )

    individual_compiled = jax.jit(_individual_outputs)

    def individual():
        return individual_compiled(*individual_args)

    agent_conditioned_args = (
        inputs["environment_returns"],
        inputs["global_agent_values"],
        inputs["alive"],
    )
    agent_conditioned_compiled = jax.jit(
        build_agent_conditioned_global_targets
    )

    def agent_conditioned():
        return agent_conditioned_compiled(*agent_conditioned_args)

    life_safe_args = (
        inputs["individual_rewards"],
        inputs["individual_values"],
        inputs["individual_value_last"],
        inputs["alive"],
        inputs["alive_last"],
        inputs["life_ids"],
        inputs["life_id_last"],
        inputs["global_rewards"],
        inputs["global_agent_values"],
        inputs["global_agent_value_last"],
        inputs["environment_values"],
        inputs["environment_value_last"],
        inputs["environment_advantages_raw"],
        inputs["done_env"],
    )

    def _life_safe_outputs(*runtime_inputs):
        return compute_life_safe_agent_gae(
            *runtime_inputs,
            config.individual_gamma,
            config.global_gamma,
            config.lam,
        )

    def _life_safe_target_outputs(*runtime_inputs):
        return _life_safe_outputs(*runtime_inputs)[:4]

    life_safe_targets_compiled = jax.jit(_life_safe_target_outputs)
    life_safe_compiled = jax.jit(_life_safe_outputs)

    def life_safe_targets():
        return life_safe_targets_compiled(*life_safe_args)

    def life_safe():
        return life_safe_compiled(*life_safe_args)

    timings = {
        "individual_gae": _timings(
            individual,
            warmup_calls=config.warmup_calls,
            measure_calls=config.measure_calls,
        ),
        "agent_conditioned_targets": _timings(
            agent_conditioned,
            warmup_calls=config.warmup_calls,
            measure_calls=config.measure_calls,
        ),
        "agent_life_gae_fused_targets": _timings(
            life_safe_targets,
            warmup_calls=config.warmup_calls,
            measure_calls=config.measure_calls,
        ),
        "agent_life_gae_fused": _timings(
            life_safe,
            warmup_calls=config.warmup_calls,
            measure_calls=config.measure_calls,
        ),
    }
    paired_timings = {
        "agent_life_gae_fused_targets_over_individual_gae": _paired_timings(
            individual,
            life_safe_targets,
            warmup_pairs=config.warmup_calls,
            measure_pairs=config.measure_calls,
        ),
        "agent_life_gae_fused_over_individual_gae": _paired_timings(
            individual,
            life_safe,
            warmup_pairs=config.warmup_calls,
            measure_pairs=config.measure_calls,
        ),
    }
    individual_median = timings["individual_gae"]["steady_median_s"]
    life_targets_median = timings["agent_life_gae_fused_targets"][
        "steady_median_s"
    ]
    life_median = timings["agent_life_gae_fused"]["steady_median_s"]
    return {
        "config": asdict(config),
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "timings": timings,
        "paired_timings": paired_timings,
        "ratios": {
            "life_fused_targets_over_individual_gae": (
                paired_timings[
                    "agent_life_gae_fused_targets_over_individual_gae"
                ]["ratio_median"]
            ),
            "life_fused_over_individual_gae": (
                paired_timings["agent_life_gae_fused_over_individual_gae"][
                    "ratio_median"
                ]
            ),
            "life_fused_targets_over_individual_gae_block_medians": (
                life_targets_median / max(individual_median, 1e-12)
            ),
            "life_fused_over_individual_gae_block_medians": (
                life_median / max(individual_median, 1e-12)
            ),
        },
        "tensor_bytes": dict(
            estimate_global_credit_tensor_bytes(
                config.time_steps,
                config.num_envs,
                config.slots,
            )
        ),
        "complexity": {
            "outputs": "O(T*E*N)",
            "scan_carry": "O(E*N)",
            "historical_life_axis": False,
        },
    }


def _training_benchmark_experiment(config: GlobalCreditTrainingBenchmarkConfig):
    types = {}
    targets = {}
    initial_count = max(1, config.slots_per_type // 2)
    for index in range(config.num_types):
        name = f"type{index}"
        targets[name] = float(initial_count)
        types[name] = AgentTypeCfg(
            name=name,
            max_agents=config.slots_per_type,
            init_count=initial_count,
            physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
            biochem=BiochemChannelsCfg(
                surface=[],
                secreted=[],
                receptors=[],
                tf_dim=max(config.num_types, 1),
            ),
            contact=ContactCfg(
                radius=1.0,
                neighbor_limit=max(config.slots_per_type, 1),
                reducers=["mean"],
            ),
            observables=ObservablesCfg(features=[]),
            actions=ActionsCfg(
                velocity=False,
                surface_prod_channels=[],
                surface_decay_channels=[],
                secreted_prod_channels=[],
                secreted_decay_channels=[],
                secreted_release_channels=[],
                field_endocytosis_channels=[],
                receptor_prod_channels=[],
                receptor_decay_channels=[],
                proliferation=True,
                death=True,
            ),
            perturbations=TypePerturbationsCfg(
                death_prob=0.0,
                proliferation_prob=0.0,
            ),
        )
    experiment = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types=types,
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(
                    weight=0.1,
                    types=list(types),
                    scope="individual",
                ),
                "proliferation": RewardsTermCfg(
                    weight=1.0,
                    target=targets,
                    scope="global",
                ),
            }
        ),
    )
    return BioMAREnv(experiment), experiment


def _training_policy_ctor(hidden_dim: int):
    def _ctor(env: BioMAREnv, type_name: str):
        type_static = env.type_static[type_name]
        dims = dict(type_static.action_dims)
        return GenericPolicy(
            dims=dims,
            tf_dim=type_static.tf_dim,
            rec_dim=type_static.R,
            move_dim=dims.get("vel", 0),
            spatial_dim=type_static.D,
            vmax=float(type_static.vmax),
            tf_update_alpha=float(getattr(type_static, "tf_update_alpha", 0.0)),
            policy_hidden=(hidden_dim, hidden_dim),
            value_hidden=(hidden_dim, hidden_dim),
        )

    return _ctor


def _tree_nbytes(tree: Any) -> int:
    return int(
        sum(
            int(np.prod(leaf.shape)) * int(leaf.dtype.itemsize)
            for leaf in jax.tree_util.tree_leaves(tree)
            if hasattr(leaf, "shape") and hasattr(leaf, "dtype")
        )
    )


def _device_memory_stats() -> Mapping[str, int] | None:
    devices = jax.devices()
    if not devices:
        return None
    stats_method = getattr(devices[0], "memory_stats", None)
    if not callable(stats_method):
        return None
    stats = stats_method()
    if not isinstance(stats, Mapping):
        return None
    return {
        str(name): int(value)
        for name, value in stats.items()
        if isinstance(value, (int, np.integer))
    }


def benchmark_global_credit_training(
    config: GlobalCreditTrainingBenchmarkConfig,
) -> Mapping[str, Any]:
    """Benchmark warmed one-update MAPPO calls for all requested modes."""
    results = []
    for mode in config.modes:
        env, experiment = _training_benchmark_experiment(config)
        training_config = MAPPOConfig(
            gamma=config.individual_gamma,
            global_return_gamma=config.global_gamma,
            lam=config.lam,
            horizon=config.horizon,
            num_envs=config.num_envs,
            minibatch_size=config.minibatch_size,
            epochs=config.epochs,
            entropy_coef=0.0,
            use_two_stream_rewards=True,
            wG=config.wG,
            actor_advantage_mode="split_loss",
            global_credit_mode=mode,
            global_critic_hidden=(config.hidden_dim, config.hidden_dim),
            agent_global_critic_hidden=(config.hidden_dim, config.hidden_dim),
            policy_ctor=_training_policy_ctor(config.hidden_dim),
            donate_env_state=False,
            donate_trainstate=False,
            log_to_tensorboard=False,
            log_to_wandb=False,
        )
        compile_start = time.perf_counter()
        runner = build_runner(
            env,
            experiment,
            steps=(
                1 + config.warmup_updates + config.measure_updates
            ),
            config=training_config,
            rng_key=jax.random.PRNGKey(config.seed),
        )
        runner_state, first_metrics, _ = runner.run_steps(
            runner.initial_state, 1
        )
        _block_tree(first_metrics)
        compile_plus_first = time.perf_counter() - compile_start
        for _ in range(config.warmup_updates):
            runner_state, metrics, _ = runner.run_steps(runner_state, 1)
            _block_tree(metrics)
        samples = []
        living_decisions = []
        diagnostic_names = (
            "global_reward",
            "heldout_global_agent_mc_mse",
            "advantage_global_agent_actor_std",
            "grad_norm",
            "global_same_life_fraction",
            "global_env_fallback_fraction",
            "global_slot_reuse_fraction",
        )
        diagnostic_samples = {name: [] for name in diagnostic_names}
        for _ in range(config.measure_updates):
            start = time.perf_counter()
            runner_state, metrics, _ = runner.run_steps(runner_state, 1)
            _block_tree(metrics)
            elapsed = time.perf_counter() - start
            samples.append(elapsed)
            alive_mean = np.asarray(metrics["alive_agents"])[0]
            living_decisions.append(float(np.sum(alive_mean) * config.horizon))
            for name in diagnostic_names:
                if name in metrics:
                    diagnostic_samples[name].append(
                        float(np.mean(np.asarray(metrics[name], dtype=np.float64)))
                    )
        median = float(statistics.median(samples))
        parameter_bytes = _tree_nbytes(runner_state[0]) + _tree_nbytes(
            runner_state[4]
        )
        results.append(
            {
                "mode": mode,
                "compile_plus_first_update_s": float(compile_plus_first),
                "steady_update_median_s": median,
                "steady_update_mean_s": float(statistics.fmean(samples)),
                "steady_update_stdev_s": (
                    float(statistics.stdev(samples)) if len(samples) > 1 else 0.0
                ),
                "steady_update_samples_s": [float(value) for value in samples],
                "environment_steps_per_second": (
                    config.horizon * config.num_envs / max(median, 1e-12)
                ),
                "living_decisions_per_second": (
                    statistics.median(living_decisions) / max(median, 1e-12)
                ),
                "parameter_and_optimizer_bytes": parameter_bytes,
                "device_memory_stats": _device_memory_stats(),
                "measured_training_metrics": {
                    name: {
                        "mean": float(statistics.fmean(values)),
                        "samples": [float(value) for value in values],
                    }
                    for name, values in diagnostic_samples.items()
                    if values
                },
            }
        )
    by_mode = {entry["mode"]: entry for entry in results}
    ratios = {}
    if "agent_conditioned" in by_mode and "agent_life_gae" in by_mode:
        conditioned = by_mode["agent_conditioned"]
        life = by_mode["agent_life_gae"]
        ratios = {
            "life_over_agent_conditioned_steady_update": (
                life["steady_update_median_s"]
                / max(conditioned["steady_update_median_s"], 1e-12)
            ),
            "life_over_agent_conditioned_compile_plus_first": (
                life["compile_plus_first_update_s"]
                / max(conditioned["compile_plus_first_update_s"], 1e-12)
            ),
            "life_over_agent_conditioned_parameter_and_optimizer_bytes": (
                life["parameter_and_optimizer_bytes"]
                / max(conditioned["parameter_and_optimizer_bytes"], 1)
            ),
            "life_minus_agent_conditioned_global_reward_mean": (
                life["measured_training_metrics"]["global_reward"]["mean"]
                - conditioned["measured_training_metrics"]["global_reward"][
                    "mean"
                ]
            ),
            "life_minus_agent_conditioned_heldout_agent_mc_mse_mean": (
                life["measured_training_metrics"][
                    "heldout_global_agent_mc_mse"
                ]["mean"]
                - conditioned["measured_training_metrics"][
                    "heldout_global_agent_mc_mse"
                ]["mean"]
            ),
        }
    return {
        "config": asdict(config),
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "process_isolated_modes": False,
        "results": results,
        "ratios": ratios,
        "estimator_tensor_bytes_per_type": dict(
            estimate_global_credit_tensor_bytes(
                config.horizon,
                config.num_envs,
                config.slots_per_type,
            )
        ),
    }


__all__ = [
    "GLOBAL_CREDIT_LIFECYCLES",
    "GlobalCreditBenchmarkConfig",
    "GlobalCreditTrainingBenchmarkConfig",
    "benchmark_global_credit_estimators",
    "benchmark_global_credit_training",
    "estimate_global_credit_tensor_bytes",
]
