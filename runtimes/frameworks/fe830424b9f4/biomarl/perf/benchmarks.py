# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    ExperimentCfg,
    PhysicsCfg,
    RewardsCfg,
    RewardsTermCfg,
    WorldCfg,
    WorldFieldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import MAPPOConfig, build_runner
from biomarl.agents.policies.biopolicy import BioPolicy
from biomarl.utils.validate import validate_experiment


@dataclass(frozen=True)
class EnvBenchmarkConfig:
    agents_per_type: int
    num_types: int
    measure_steps: int = 5
    warmup_steps: int = 1
    seed: int = 0


@dataclass
class EnvBenchmarkResult:
    config: EnvBenchmarkConfig
    mean_step_time_s: float
    std_step_time_s: float
    per_step_times_s: List[float]

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self.config)
        return {
            "config": data,
            "mean_step_time_s": self.mean_step_time_s,
            "std_step_time_s": self.std_step_time_s,
            "per_step_times_s": list(self.per_step_times_s),
        }


@dataclass(frozen=True)
class TrainingBenchmarkConfig:
    num_envs: int
    steps: int
    agents_per_type: int
    num_types: int
    policy_hidden_dim: int
    policy_hidden_dim_sweep: Tuple[int, ...] = ()
    warmup_steps: int = 1
    horizon: int = 16
    minibatch_size: int = 32
    epochs: int = 1
    label: str = "default"
    seed: int = 0
    step_multipliers: Tuple[int, ...] = (1, 2)


@dataclass
class TrainingBenchmarkResult:
    config: TrainingBenchmarkConfig
    total_time_s: float
    per_step_time_s: float
    policy_param_counts: Dict[str, int]
    final_metrics: Dict[str, List[float]]
    timings_by_steps: Dict[int, float]

    def total_params(self) -> int:
        return int(sum(self.policy_param_counts.values()))

    def to_dict(self) -> Dict[str, object]:
        cfg_dict = asdict(self.config)
        return {
            "config": cfg_dict,
            "total_time_s": self.total_time_s,
            "per_step_time_s": self.per_step_time_s,
            "policy_param_counts": dict(self.policy_param_counts),
            "final_metrics": {k: list(v) for k, v in self.final_metrics.items()},
            "timings_by_steps": {int(k): float(v) for k, v in self.timings_by_steps.items()},
        }


def _block_until_ready(tree) -> None:
    leaves = jax.tree_util.tree_leaves(tree)
    for leaf in leaves:
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _make_world(num_types: int) -> WorldCfg:
    field_names = [f"sec{i}" for i in range(max(1, num_types))]
    fields = {name: WorldFieldCfg(diffusion=0.1, decay=0.01, init="zero") for name in field_names}
    return WorldCfg(dim=2, size=[64.0, 64.0], grid=[64, 64], fields=fields)


def _make_agent_type(idx: int, agents_per_type: int, tf_dim: int) -> AgentTypeCfg:
    field_name = f"sec{idx}"
    ligand = f"lig{idx}"
    receptor = f"rec{idx}"
    biochem = BiochemChannelsCfg(
        surface=[ligand],
        secreted=[field_name],
        receptors=[receptor],
        tf_dim=tf_dim,
    )
    actions = ActionsCfg(
        velocity=True,
        surface_prod_channels=[ligand],
        surface_decay_channels=[ligand],
        secreted_prod_channels=[field_name],
        secreted_decay_channels=[field_name],
        secreted_release_channels=[field_name],
        receptor_prod_channels=[receptor],
        receptor_decay_channels=[receptor],
    )
    observables = [
        f"field:{field_name}:mean",
        f"grad:{field_name}:x",
        f"grad:{field_name}:y",
        f"contact:{ligand}:mean",
        f"contactdir:{ligand}:x",
        f"contactdir:{ligand}:y",
    ]
    contact_limit = max(agents_per_type, 8)
    initial_agents = max(1, agents_per_type)
    return AgentTypeCfg(
        name=f"type{idx}",
        max_agents=agents_per_type,
        min_initial=initial_agents,
        max_initial=initial_agents,
        physics=PhysicsCfg(stationary=False, vmax=5.0, drag=0.05, dt=1.0),
        biochem=biochem,
        contact=dict(radius=12.0, neighbor_limit=contact_limit, reducers=["mean", "count"]),
        observables=dict(features=observables),
        actions=actions,
    )


def _build_experiment_cfg(num_types: int, agents_per_type: int) -> ExperimentCfg:
    tf_dim = max(4, num_types)
    world = _make_world(num_types)
    types = {f"type{i}": _make_agent_type(i, agents_per_type, tf_dim) for i in range(num_types)}
    rewards = RewardsCfg(
        terms={"survival": RewardsTermCfg(weight=0.0, scope="individual")}
    )
    cfg = ExperimentCfg(world=world, types=types, rewards=rewards)
    return validate_experiment(cfg)


def _zero_actions(env: BioMAREnv) -> Dict[str, jnp.ndarray]:
    actions = {}
    for t, ts in env.type_static.items():
        width = int(sum(ts.action_dims.values()))
        actions[t] = jnp.zeros((ts.N, width), dtype=jnp.float32)
    return actions


def run_env_benchmarks(configs: Sequence[EnvBenchmarkConfig]) -> List[EnvBenchmarkResult]:
    results: List[EnvBenchmarkResult] = []
    for cfg in configs:
        if cfg.agents_per_type <= 0:
            raise ValueError("agents_per_type must be positive")
        if cfg.num_types <= 0:
            raise ValueError("num_types must be positive")
        exp_cfg = _build_experiment_cfg(cfg.num_types, cfg.agents_per_type)
        env = BioMAREnv(exp_cfg)
        key = jax.random.PRNGKey(cfg.seed)
        _, state = env.reset(key)
        actions = _zero_actions(env)
        step_fn = jax.jit(lambda s, a: env.step_core_trusted(s, a))

        for _ in range(cfg.warmup_steps):
            state = step_fn(state, actions)
            _block_until_ready(state)

        times: List[float] = []
        for _ in range(cfg.measure_steps):
            start = time.perf_counter()
            state = step_fn(state, actions)
            _block_until_ready(state.step_idx)
            times.append(time.perf_counter() - start)

        mean_time = float(np.mean(times)) if times else 0.0
        std_time = float(np.std(times)) if len(times) > 1 else 0.0
        results.append(
            EnvBenchmarkResult(
                config=cfg,
                mean_step_time_s=mean_time,
                std_step_time_s=std_time,
                per_step_times_s=list(times),
            )
        )
    return results


def _policy_ctor_factory(hidden_dim: int):
    def _ctor(env: BioMAREnv, type_name: str) -> BioPolicy:
        ts = env.type_static[type_name]
        dims = dict(ts.action_dims)
        move_dim = dims.get("vel", 0)
        return BioPolicy(
            dims=dims,
            tf_dim=ts.tf_dim,
            rec_dim=ts.R,
            move_dim=move_dim,
            spatial_dim=ts.D,
            vmax=float(ts.vmax),
            pop_feat_dim=getattr(env, "population_feature_dim", 0),
            differentiate_child_types=tuple(getattr(ts, "differentiate_child_types", ())),
            n1_hidden=(hidden_dim, hidden_dim),
            n2_hidden=(hidden_dim, hidden_dim),
            n3_hidden=(hidden_dim, hidden_dim),
            n4_hidden=(hidden_dim, hidden_dim),
            value_hidden=(hidden_dim * 2, hidden_dim * 2),
        )

    return _ctor


def _count_params(tree) -> int:
    total = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        total += int(np.prod(np.shape(leaf)))
    return total


def run_training_benchmarks(configs: Sequence[TrainingBenchmarkConfig]) -> List[TrainingBenchmarkResult]:
    results: List[TrainingBenchmarkResult] = []
    for cfg in configs:
        if cfg.agents_per_type <= 0:
            raise ValueError("agents_per_type must be positive")
        if cfg.num_types <= 0:
            raise ValueError("num_types must be positive")
        if cfg.steps <= 0:
            raise ValueError("steps must be positive")

        hidden_dims = cfg.policy_hidden_dim_sweep or (cfg.policy_hidden_dim,)
        for hidden_dim in hidden_dims:
            if hidden_dim <= 0:
                raise ValueError("policy_hidden_dim must be positive")

            cfg_variant = replace(cfg, policy_hidden_dim=hidden_dim, policy_hidden_dim_sweep=())

            exp_cfg = _build_experiment_cfg(
                cfg_variant.num_types,
                cfg_variant.agents_per_type,
            )
            mappo_cfg = MAPPOConfig(
                gamma=0.95,
                lam=0.9,
                clip_eps=0.2,
                entropy_coef=0.0,
                value_coef=0.5,
                learning_rate=3e-4,
                max_grad_norm=0.5,
                horizon=cfg_variant.horizon,
                minibatch_size=cfg_variant.minibatch_size,
                epochs=cfg_variant.epochs,
                normalize_advantages=True,
                num_envs=cfg_variant.num_envs,
                policy_compute_dtype="fp16",
                policy_dot_precision="default",
                donate_env_state=False,
                donate_trainstate=False,
                policy_ctor=_policy_ctor_factory(cfg_variant.policy_hidden_dim),
            )

            if not cfg_variant.step_multipliers:
                raise ValueError("step_multipliers must contain at least one entry")

            step_candidates = []
            for mult in cfg_variant.step_multipliers:
                if mult <= 0:
                    raise ValueError("step_multipliers entries must be positive")
                step_val = int(cfg_variant.steps * mult)
                step_val = max(step_val, 1)
                step_candidates.append(step_val)

            step_candidates = tuple(sorted(set(step_candidates)))

            timings: Dict[int, float] = {}
            metrics_by_steps: Dict[int, Dict[str, List[float]]] = {}
            params_by_steps: Dict[int, Dict[str, int]] = {}

            for idx, steps_eval in enumerate(step_candidates):
                compile_seed = cfg_variant.seed + idx * 2 + 10_000
                measure_seed = cfg_variant.seed + idx * 2 + 1

                runner_env = BioMAREnv(exp_cfg)
                runner = build_runner(
                    runner_env,
                    exp_cfg,
                    steps=steps_eval,
                    config=mappo_cfg,
                    rng_key=jax.random.PRNGKey(compile_seed),
                )
                runner_state = runner.initial_state

                if cfg_variant.warmup_steps > 0:
                    runner_state, warm_metrics_env, _ = runner.run_steps(
                        runner_state,
                        int(cfg_variant.warmup_steps),
                    )
                    _block_until_ready(warm_metrics_env)

                runner_state, prime_metrics_env, _ = runner.run_steps(
                    runner_state,
                    steps_eval,
                )
                _block_until_ready(prime_metrics_env)

                (
                    states_dict,
                    env_state_batched,
                    last_obs_pack,
                    _,
                    global_state,
                    update_count,
                ) = runner_state
                runner_state = (
                    states_dict,
                    env_state_batched,
                    last_obs_pack,
                    jax.random.PRNGKey(measure_seed),
                    global_state,
                    update_count,
                )

                start = time.perf_counter()
                runner_state, metrics_time_env, params_eval = runner.run_steps(
                    runner_state,
                    steps_eval,
                )
                _block_until_ready(metrics_time_env)
                duration = time.perf_counter() - start

                param_counts_eval = {t: _count_params(tree) for t, tree in params_eval.items()}
                params_by_steps[steps_eval] = param_counts_eval

                metrics_eval: Dict[str, List[float]] = {}
                for name, values in metrics_time_env.items():
                    arr = np.array(values)
                    if arr.ndim == 3:
                        metrics_eval[name] = arr.mean(axis=1)[-1].tolist()
                    elif arr.ndim == 2:
                        metrics_eval[name] = arr[-1].tolist()
                    else:
                        metrics_eval[name] = arr.reshape(-1).tolist()
                metrics_by_steps[steps_eval] = metrics_eval

                timings[steps_eval] = float(duration)

            step_array = np.asarray(step_candidates, dtype=np.float64)
            time_array = np.asarray([timings[s] for s in step_candidates], dtype=np.float64)

            if len(step_array) == 1:
                per_step = time_array[0] / max(step_array[0], 1.0)
            else:
                A = np.vstack([step_array, np.ones_like(step_array)]).T
                slope, _intercept = np.linalg.lstsq(A, time_array, rcond=None)[0]
                if slope <= 0.0:
                    per_step = float(time_array[-1] / max(step_array[-1], 1.0))
                else:
                    per_step = float(slope)

            max_steps = int(step_candidates[-1])
            total_time = timings[max_steps]
            metrics = metrics_by_steps[max_steps]
            param_counts = params_by_steps[max_steps]

            cfg_measured = replace(cfg_variant, steps=max_steps)

            results.append(
                TrainingBenchmarkResult(
                    config=cfg_measured,
                    total_time_s=float(total_time),
                    per_step_time_s=float(per_step),
                    policy_param_counts=param_counts,
                    final_metrics=metrics,
                    timings_by_steps=timings,
                )
            )
    return results


def fit_env_scaling(results: Sequence[EnvBenchmarkResult]):
    if not results:
        raise ValueError("Need at least one result to fit scaling model")
    X = []
    y = []
    for res in results:
        cfg = res.config
        X.append([1.0, cfg.agents_per_type, cfg.num_types, cfg.agents_per_type * cfg.num_types])
        y.append(res.mean_step_time_s)
    coeffs, _, _, _ = np.linalg.lstsq(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), rcond=None)

    prediction_floor = float(np.min(y))

    def predict(agents_per_type: int, num_types: int) -> float:
        features = np.array([1.0, agents_per_type, num_types, agents_per_type * num_types], dtype=np.float64)
        return max(float(features @ coeffs), prediction_floor)

    return coeffs, predict


def fit_training_scaling(results: Sequence[TrainingBenchmarkResult]):
    if not results:
        raise ValueError("Need at least one result to fit scaling model")
    X = []
    y = []
    for res in results:
        cfg = res.config
        total_params = res.total_params()
        X.append([
            1.0,
            cfg.num_envs,
            cfg.steps,
            cfg.agents_per_type,
            cfg.num_types,
            total_params,
            cfg.policy_hidden_dim,
            cfg.num_envs * cfg.steps,
            cfg.agents_per_type * cfg.num_types,
            cfg.policy_hidden_dim * cfg.num_types,
        ])
        y.append(res.total_time_s)
    coeffs, _, _, _ = np.linalg.lstsq(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), rcond=None)

    prediction_floor = float(np.min(y))

    def predict(num_envs: int, steps: int, agents_per_type: int, num_types: int, total_params: int, policy_hidden_dim: int) -> float:
        features = np.array([
            1.0,
            num_envs,
            steps,
            agents_per_type,
            num_types,
            total_params,
            policy_hidden_dim,
            num_envs * steps,
            agents_per_type * num_types,
            policy_hidden_dim * num_types,
        ], dtype=np.float64)
        return max(float(features @ coeffs), prediction_floor)

    return coeffs, predict
