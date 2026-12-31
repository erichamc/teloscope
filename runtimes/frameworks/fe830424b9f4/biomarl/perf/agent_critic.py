# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Performance and predictive probes for compact agent-global critic inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import statistics
import time
from typing import Any, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import optax

from biomarl.agents.policies import blocks as policy_blocks
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    BiophysicsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    RewardsTermCfg,
    TypePerturbationsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.critic_features import (
    build_agent_critic_feature_packer,
    build_agent_critic_feature_spec,
    estimate_agent_critic_resources,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import (
    MAPPOConfig,
    build_runner,
    compute_fixed_horizon_global_returns,
    compute_gae_global,
)


@dataclass(frozen=True)
class AgentCriticBenchmarkConfig:
    horizon: int = 16
    num_envs: int = 4
    slots: int = 8
    hidden_dim: int = 32
    minibatch_size: int = 128
    epochs: int = 1
    warmup_updates: int = 1
    measure_updates: int = 5
    microbenchmark_warmup: int = 3
    microbenchmark_calls: int = 20
    predictive_train_envs: int = 4
    predictive_heldout_envs: int = 4
    predictive_steps: int = 200
    predictive_repeats: int = 3
    predictive_learning_rate: float = 3e-3
    predictive_gamma: float = 0.99
    predictive_lam: float = 0.95
    seed: int = 0

    def __post_init__(self):
        for name in (
            "horizon",
            "num_envs",
            "slots",
            "hidden_dim",
            "minibatch_size",
            "epochs",
            "measure_updates",
            "microbenchmark_calls",
            "predictive_train_envs",
            "predictive_heldout_envs",
            "predictive_steps",
            "predictive_repeats",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.warmup_updates < 0 or self.microbenchmark_warmup < 0:
            raise ValueError("warmup counts must be non-negative.")
        if not np.isfinite(self.predictive_learning_rate) or (
            self.predictive_learning_rate <= 0.0
        ):
            raise ValueError("predictive_learning_rate must be finite and positive.")
        for name in ("predictive_gamma", "predictive_lam"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1].")


def _benchmark_actions(*, dynamic: bool) -> ActionsCfg:
    return ActionsCfg(
        velocity=dynamic,
        surface_prod_channels=["signal"] if dynamic else [],
        surface_decay_channels=[],
        secreted_prod_channels=[],
        secreted_decay_channels=[],
        secreted_release_channels=[],
        field_endocytosis_channels=[],
        receptor_prod_channels=[],
        receptor_decay_channels=[],
        proliferation=(
            {
                "enabled": True,
                "min_division_time": 2.0,
                "min_division_time_unit": "hour",
            }
            if dynamic
            else False
        ),
        death=(
            {
                "enabled": True,
                "min_death_time": 2.0,
                "min_death_time_unit": "hour",
            }
            if dynamic
            else False
        ),
    )


def build_agent_critic_benchmark_experiment(
    config: AgentCriticBenchmarkConfig,
) -> ExperimentCfg:
    """Return a compact spatial task with internal, mutation, and contact state."""

    initial = max(2, int(config.slots) // 2)
    focal = AgentTypeCfg(
        name="focal",
        max_agents=int(config.slots),
        init_count=initial,
        physics=PhysicsCfg(
            stationary=False,
            vmax=2.0,
            dt=1.0,
            cell_radius=1.0,
        ),
        biochem=BiochemChannelsCfg(
            surface=["signal", "marker"],
            secreted=[],
            receptors=["sensor"],
            tf_dim=2,
        ),
        contact=ContactCfg(
            radius=2.0,
            neighbor_limit=int(config.slots),
            reducers=["mean"],
        ),
        observables=ObservablesCfg(features=["population:count"]),
        actions=_benchmark_actions(dynamic=True),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations={
                "surface": {
                    "channels": ["marker"],
                    "per_agent_prob": 0.5,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
                "observations": {
                    "feature_scales": {"population:count": 1.0},
                    "per_agent_prob": 0.5,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
                "policy_mutation": {
                    "per_agent_prob": 0.5,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.1,
                    "scale_max": 0.2,
                },
                "lifecycle": {
                    "per_agent_prob": 0.5,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "p_birth": 0.25,
                    "p_die": 0.75,
                },
                "action_scale": {
                    "targets": {"surface_prod": ["signal"]},
                    "std": 0.5,
                    "per_agent_prob": 0.5,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            },
        ),
    )
    context_slots = max(2, int(config.slots) // 2)
    context = AgentTypeCfg(
        name="context",
        max_agents=context_slots,
        init_count=max(1, context_slots // 2),
        trainable=False,
        physics=PhysicsCfg(
            stationary=True,
            vmax=0.0,
            dt=1.0,
            cell_radius=1.0,
        ),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
        ),
        contact=ContactCfg(
            radius=2.0,
            neighbor_limit=context_slots,
            reducers=["mean"],
        ),
        observables=ObservablesCfg(features=[]),
        actions=_benchmark_actions(dynamic=False),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
        ),
    )
    return ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[32.0, 32.0],
            grid=[16, 16],
            boundary="wrap",
            fields={},
        ),
        biophysics=BiophysicsCfg(
            adhesion_pad=0.0,
            k_repulsion=0.0,
            k_adhesion=0.0,
        ),
        types={"focal": focal, "context": context},
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(
                    weight=0.1,
                    types=["focal"],
                    scope="individual",
                ),
                "proliferation": RewardsTermCfg(
                    weight=1.0,
                    target={"focal": float(initial), "context": float(max(1, context_slots // 2))},
                    scope="global",
                ),
            }
        ),
    )


def _policy_ctor(hidden_dim: int):
    def construct(env: BioMAREnv, type_name: str) -> GenericPolicy:
        ts = env.type_static[type_name]
        return GenericPolicy(
            dims=dict(ts.action_dims),
            tf_dim=ts.tf_dim,
            rec_dim=ts.R,
            move_dim=ts.action_dims.get("vel", 0),
            spatial_dim=ts.D,
            vmax=float(ts.vmax),
            tf_update_alpha=float(ts.tf_update_alpha),
            policy_hidden=(hidden_dim, hidden_dim),
            value_hidden=(hidden_dim, hidden_dim),
        )

    return construct


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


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
    method = getattr(devices[0], "memory_stats", None)
    if not callable(method):
        return None
    stats = method()
    if not isinstance(stats, Mapping):
        return None
    return {
        str(name): int(value)
        for name, value in stats.items()
        if isinstance(value, (int, np.integer))
    }


def _executable_size(compiled: Any) -> int | None:
    try:
        executable = compiled.runtime_executable()
    except Exception:
        return None
    method = getattr(executable, "size_of_generated_code_in_bytes", None)
    if not callable(method):
        return None
    try:
        size = int(method())
        return size if size > 0 else None
    except Exception:
        return None


def _median_timing(call, *, warmup: int, measure: int) -> tuple[float, list[float]]:
    for _ in range(int(warmup)):
        result = call()
        _block_tree(result)
    samples = []
    for _ in range(int(measure)):
        start = time.perf_counter()
        result = call()
        _block_tree(result)
        samples.append(time.perf_counter() - start)
    return float(statistics.median(samples)), [float(value) for value in samples]


def benchmark_agent_critic_preflight(
    config: AgentCriticBenchmarkConfig,
) -> Mapping[str, Any]:
    """Measure the packer and matched first-layer widening in isolation."""

    experiment = build_agent_critic_benchmark_experiment(config)
    env = BioMAREnv(experiment)
    env.enable_agent_critic_contact_geometry(("focal",))
    _, state = env.reset(jax.random.PRNGKey(config.seed))
    spec = build_agent_critic_feature_spec(env, "focal")
    packer = jax.jit(
        build_agent_critic_feature_packer(env, spec, jnp.float32)
    )
    packed = packer(state)
    _block_tree(packed)
    packer_median, packer_samples = _median_timing(
        lambda: packer(state),
        warmup=config.microbenchmark_warmup,
        measure=config.microbenchmark_calls,
    )

    ts = env.type_static["focal"]
    existing_width = (
        int(ts.obs_dim)
        + int(ts.tf_dim)
        + int(env.population_feature_dim)
        + (1 if bool(ts.has_policy_mutation) else 0)
    )
    compact_width = existing_width + int(ts.R) + spec.width + 1
    batch = int(config.num_envs) * int(config.slots)
    existing_input = jnp.zeros((batch, existing_width), dtype=jnp.float32)
    compact_input = jnp.zeros((batch, compact_width), dtype=jnp.float32)

    def make_head(width: int, key: jax.Array):
        module = policy_blocks.ValueFn(
            hidden=(config.hidden_dim, config.hidden_dim),
            compute_dtype=jnp.float32,
        )
        params = module.init(key, jnp.zeros((1, width), dtype=jnp.float32))["params"]
        apply = jax.jit(module.apply)
        return params, apply

    existing_params, existing_apply = make_head(
        existing_width,
        jax.random.PRNGKey(config.seed + 1),
    )
    compact_params, compact_apply = make_head(
        compact_width,
        jax.random.PRNGKey(config.seed + 1),
    )
    existing_median, existing_samples = _median_timing(
        lambda: existing_apply({"params": existing_params}, existing_input),
        warmup=config.microbenchmark_warmup,
        measure=config.microbenchmark_calls,
    )
    compact_median, compact_samples = _median_timing(
        lambda: compact_apply({"params": compact_params}, compact_input),
        warmup=config.microbenchmark_warmup,
        measure=config.microbenchmark_calls,
    )
    estimate = estimate_agent_critic_resources(
        spec,
        horizon=config.horizon,
        num_envs=config.num_envs,
        num_agents=config.slots,
        storage_dtype=jnp.float32,
        receptor_dim=ts.R,
        first_hidden_width=config.hidden_dim,
        geometry_cache_delta_bytes=int(
            getattr(env, "_agent_critic_geometry_cache_delta_bytes", 0)
        ),
    )
    return {
        "config": asdict(config),
        "feature_spec": spec.to_metadata(),
        "resource_estimate": estimate,
        "packer": {
            "output_shape": list(packed.shape),
            "median_s": packer_median,
            "samples_s": packer_samples,
        },
        "global_head": {
            "existing_input_width": existing_width,
            "compact_input_width": compact_width,
            "existing_median_s": existing_median,
            "compact_median_s": compact_median,
            "compact_over_existing": compact_median / max(existing_median, 1e-12),
            "existing_samples_s": existing_samples,
            "compact_samples_s": compact_samples,
        },
    }


def _fixed_trajectory_digest(*arrays: jax.Array) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(np.asarray(value))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(tuple(array.shape)).encode("utf-8"))
        digest.update(array.tobytes())
    return f"sha256:{digest.hexdigest()}"


def _predictive_inputs(trajectory: Any) -> Mapping[str, jax.Array]:
    """Reconstruct the two reviewed global-head inputs from one trajectory."""

    if trajectory.critic_extras is None:
        raise ValueError("Predictive ablation requires a compact-state trajectory.")
    horizon, num_envs, num_agents = trajectory.alive.shape
    population = jnp.broadcast_to(
        trajectory.pop[:, :, None, :],
        (horizon, num_envs, num_agents, trajectory.pop.shape[-1]),
    )
    mutation_active = trajectory.policy_mutation.active.astype(jnp.bool_)
    mutation_scale = jnp.where(
        mutation_active,
        trajectory.policy_mutation.scale,
        jnp.zeros_like(trajectory.policy_mutation.scale),
    )[..., None]
    existing = jnp.concatenate(
        (
            trajectory.obs,
            trajectory.tf,
            population,
            mutation_scale,
        ),
        axis=-1,
    ).astype(jnp.float32)
    alive = trajectory.alive[..., None]
    time_values = (
        (
            jnp.asarray(horizon, dtype=jnp.float32)
            - jnp.arange(horizon, dtype=jnp.float32)
        )
        / jnp.asarray(horizon, dtype=jnp.float32)
    )[:, None, None, None]
    time_to_go = jnp.where(
        alive,
        jnp.broadcast_to(
            time_values,
            (horizon, num_envs, num_agents, 1),
        ),
        jnp.zeros((horizon, num_envs, num_agents, 1), dtype=jnp.float32),
    )
    receptor = jnp.where(
        alive,
        trajectory.rec.astype(jnp.float32),
        jnp.zeros_like(trajectory.rec, dtype=jnp.float32),
    )
    extras = jnp.where(
        alive,
        trajectory.critic_extras.astype(jnp.float32),
        jnp.zeros_like(trajectory.critic_extras, dtype=jnp.float32),
    )
    return {
        "existing": existing,
        "compact_state": jnp.concatenate(
            (existing, receptor, extras, time_to_go),
            axis=-1,
        ).astype(jnp.float32),
    }


def _masked_environment_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
) -> Mapping[str, Any]:
    """Measure complete held-out environment axes without pooling samples."""

    per_environment = {
        "mse": [],
        "explained_variance": [],
        "residual_variance": [],
    }
    for env_index in range(predictions.shape[1]):
        selected = np.asarray(mask[:, env_index], dtype=bool)
        prediction = np.asarray(predictions[:, env_index])[selected]
        target = np.asarray(targets[:, env_index])[selected]
        if target.size == 0:
            mse = explained_variance = residual_variance = 0.0
        else:
            residual = target - prediction
            mse = float(np.mean(np.square(residual), dtype=np.float64))
            target_variance = float(np.var(target, dtype=np.float64))
            residual_variance = float(np.var(residual, dtype=np.float64))
            explained_variance = (
                1.0 - residual_variance / max(target_variance, 1e-12)
                if target_variance > 1e-12
                else 0.0
            )
        per_environment["mse"].append(mse)
        per_environment["explained_variance"].append(explained_variance)
        per_environment["residual_variance"].append(residual_variance)
    return {
        name: float(statistics.fmean(values))
        for name, values in per_environment.items()
    } | {
        "per_environment": {
            name: [float(value) for value in values]
            for name, values in per_environment.items()
        }
    }


def _fit_predictive_head(
    *,
    features: jax.Array,
    td_targets: jax.Array,
    mc_targets: jax.Array,
    alive: jax.Array,
    train_envs: int,
    hidden_dim: int,
    steps: int,
    repeats: int,
    learning_rate: float,
    seed: int,
) -> Mapping[str, Any]:
    """Fit one matched-width value head and score complete held-out seeds."""

    module = policy_blocks.ValueFn(
        hidden=(hidden_dim, hidden_dim),
        compute_dtype=jnp.float32,
    )
    train_features = features[:, :train_envs].reshape(
        (-1, features.shape[-1])
    )
    train_targets = td_targets[:, :train_envs].reshape((-1,))
    train_mask = alive[:, :train_envs].reshape((-1,)).astype(jnp.float32)
    heldout_features = features[:, train_envs:]
    heldout_targets_td = td_targets[:, train_envs:]
    heldout_targets_mc = mc_targets[:, train_envs:]
    heldout_mask = alive[:, train_envs:]
    optimizer = optax.adam(learning_rate)

    @jax.jit
    def train_step(params, optimizer_state, batch_features, targets, mask):
        def loss_fn(candidate_params):
            predictions = module.apply(
                {"params": candidate_params},
                batch_features,
            ).astype(jnp.float32)
            denominator = jnp.maximum(jnp.sum(mask), 1.0)
            return jnp.sum(mask * jnp.square(predictions - targets)) / denominator

        loss, gradients = jax.value_and_grad(loss_fn)(params)
        updates, optimizer_state = optimizer.update(
            gradients,
            optimizer_state,
            params,
        )
        return (
            optax.apply_updates(params, updates),
            optimizer_state,
            loss,
        )

    @jax.jit
    def predict(params, values):
        shape = values.shape[:-1]
        flat = values.reshape((-1, values.shape[-1]))
        return module.apply({"params": params}, flat).reshape(shape)

    repeat_results = []
    for repeat in range(repeats):
        params = module.init(
            jax.random.PRNGKey(seed + repeat),
            jnp.zeros((1, features.shape[-1]), dtype=jnp.float32),
        )["params"]
        optimizer_state = optimizer.init(params)
        start = time.perf_counter()
        loss = jnp.asarray(jnp.nan, dtype=jnp.float32)
        for _ in range(steps):
            params, optimizer_state, loss = train_step(
                params,
                optimizer_state,
                train_features,
                train_targets,
                train_mask,
            )
        loss.block_until_ready()
        fit_time = time.perf_counter() - start
        heldout_predictions = predict(params, heldout_features)
        heldout_predictions.block_until_ready()
        predictions_np = np.asarray(heldout_predictions, dtype=np.float32)
        mask_np = np.asarray(heldout_mask, dtype=bool)
        td_metrics = _masked_environment_metrics(
            predictions_np,
            np.asarray(heldout_targets_td, dtype=np.float32),
            mask_np,
        )
        mc_metrics = _masked_environment_metrics(
            predictions_np,
            np.asarray(heldout_targets_mc, dtype=np.float32),
            mask_np,
        )
        repeat_results.append(
            {
                "repeat": repeat,
                "fit_s": float(fit_time),
                "final_train_td_mse": float(np.asarray(loss)),
                "parameter_bytes": _tree_nbytes(params),
                "heldout_td": td_metrics,
                "heldout_mc": mc_metrics,
                "heldout_raw_global_advantage_variance": td_metrics[
                    "residual_variance"
                ],
            }
        )

    aggregate_paths = {
        "final_train_td_mse": lambda item: item["final_train_td_mse"],
        "heldout_td_mse": lambda item: item["heldout_td"]["mse"],
        "heldout_td_explained_variance": (
            lambda item: item["heldout_td"]["explained_variance"]
        ),
        "heldout_mc_mse": lambda item: item["heldout_mc"]["mse"],
        "heldout_mc_explained_variance": (
            lambda item: item["heldout_mc"]["explained_variance"]
        ),
        "heldout_raw_global_advantage_variance": (
            lambda item: item["heldout_raw_global_advantage_variance"]
        ),
        "fit_s": lambda item: item["fit_s"],
    }
    aggregate = {}
    for name, getter in aggregate_paths.items():
        values = [float(getter(item)) for item in repeat_results]
        aggregate[name] = {
            "mean": float(statistics.fmean(values)),
            "stdev": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        }
    return {
        "input_width": int(features.shape[-1]),
        "hidden_widths": [int(hidden_dim), int(hidden_dim)],
        "training_examples_alive": int(np.asarray(jnp.sum(train_mask))),
        "heldout_examples_alive": int(np.asarray(jnp.sum(heldout_mask))),
        "training_steps_per_repeat": int(steps),
        "repeats": repeat_results,
        "aggregate": aggregate,
    }


def benchmark_agent_critic_predictive_ablation(
    config: AgentCriticBenchmarkConfig,
) -> Mapping[str, Any]:
    """Compare inputs on one shared fixed-policy, complete-episode seed split."""

    total_envs = config.predictive_train_envs + config.predictive_heldout_envs
    experiment = build_agent_critic_benchmark_experiment(config)
    env = BioMAREnv(experiment)
    max_minibatch = config.horizon * total_envs * config.slots
    train_config = MAPPOConfig(
        horizon=config.horizon,
        num_envs=total_envs,
        minibatch_size=min(config.minibatch_size, max_minibatch),
        epochs=1,
        policy_ctor=_policy_ctor(config.hidden_dim),
        donate_env_state=False,
        donate_trainstate=False,
        use_two_stream_rewards=True,
        global_credit_mode="agent_conditioned",
        agent_global_critic_input_profile="compact_state",
        global_return_gamma=config.predictive_gamma,
        lam=config.predictive_lam,
        global_critic_hidden=(config.hidden_dim, config.hidden_dim),
        agent_global_critic_hidden=(config.hidden_dim, config.hidden_dim),
        entropy_coef=0.0,
        log_to_tensorboard=False,
        log_to_wandb=False,
    )
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=train_config,
        rng_key=jax.random.PRNGKey(config.seed),
    )
    trajectories, global_trajectory = runner.collect_diagnostic_rollout(
        runner.initial_state
    )
    _block_tree((trajectories, global_trajectory))
    trajectory = trajectories["focal"]
    done = np.asarray(global_trajectory.done_env, dtype=bool)
    if not np.all(done[-1]) or np.any(done[:-1]):
        raise AssertionError(
            "Predictive ablation requires one complete fixed-horizon episode "
            "per environment seed."
        )
    _, td_returns_environment = compute_gae_global(
        global_trajectory.rewards,
        global_trajectory.values,
        global_trajectory.value_last,
        global_trajectory.done_env,
        config.predictive_gamma,
        config.predictive_lam,
    )
    mc_returns_environment = compute_fixed_horizon_global_returns(
        global_trajectory.rewards,
        global_trajectory.done_env,
        config.predictive_gamma,
    )
    td_targets = jnp.broadcast_to(
        td_returns_environment[:, :, None], trajectory.alive.shape
    )
    mc_targets = jnp.broadcast_to(
        mc_returns_environment[:, :, None], trajectory.alive.shape
    )
    inputs = _predictive_inputs(trajectory)
    feature_metadata = runner.trainer_metadata["global_credit"][
        "agent_global_critic_features"
    ]["focal"]
    alive_float = trajectory.alive.astype(jnp.float32)
    alive_count = jnp.maximum(jnp.sum(alive_float), 1.0)
    block_nonzero_fraction = {}
    block_offset = 0
    for block in feature_metadata["blocks"]:
        block_width = int(block["width"])
        block_values = trajectory.critic_extras[
            ..., block_offset : block_offset + block_width
        ]
        nonzero = jnp.any(jnp.abs(block_values) > 1e-8, axis=-1)
        block_nonzero_fraction[str(block["name"])] = float(
            np.asarray(
                jnp.sum(nonzero.astype(jnp.float32) * alive_float)
                / alive_count
            )
        )
        block_offset += block_width
    profiles = []
    for profile in ("existing", "compact_state"):
        result = _fit_predictive_head(
            features=inputs[profile],
            td_targets=td_targets,
            mc_targets=mc_targets,
            alive=trajectory.alive,
            train_envs=config.predictive_train_envs,
            hidden_dim=config.hidden_dim,
            steps=config.predictive_steps,
            repeats=config.predictive_repeats,
            learning_rate=config.predictive_learning_rate,
            seed=config.seed + 10_000,
        )
        profiles.append({"profile": profile, **result})

    by_profile = {item["profile"]: item for item in profiles}
    existing = by_profile["existing"]["aggregate"]
    compact = by_profile["compact_state"]["aggregate"]

    def relative_improvement(metric: str) -> float:
        reference = existing[metric]["mean"]
        candidate = compact[metric]["mean"]
        return float((reference - candidate) / max(abs(reference), 1e-12))

    return {
        "config": asdict(config),
        "split": {
            "unit": "complete fixed-horizon environment episode/reset-key axis",
            "train_environment_indices": list(
                range(config.predictive_train_envs)
            ),
            "heldout_environment_indices": list(
                range(config.predictive_train_envs, total_envs)
            ),
            "root_seed": int(config.seed),
            "actor_and_trajectory_shared_across_profiles": True,
            "trajectory_digest": _fixed_trajectory_digest(
                trajectory.actions,
                trajectory.alive,
                global_trajectory.rewards,
                global_trajectory.done_env,
            ),
        },
        "target_contract": {
            "training": "environment-global TD(lambda) return broadcast to living focal slots",
            "secondary": "fixed-horizon Monte Carlo global return",
            "gamma": float(config.predictive_gamma),
            "lambda": float(config.predictive_lam),
        },
        "trajectory_feature_coverage": {
            "compact_block_nonzero_alive_fraction": block_nonzero_fraction,
            "policy_mutation_active_alive_fraction": float(
                np.asarray(
                    jnp.sum(
                        trajectory.policy_mutation.active.astype(jnp.float32)
                        * alive_float
                    )
                    / alive_count
                )
            ),
            "receptor_nonzero_alive_fraction": float(
                np.asarray(
                    jnp.sum(
                        jnp.any(jnp.abs(trajectory.rec) > 1e-8, axis=-1).astype(
                            jnp.float32
                        )
                        * alive_float
                    )
                    / alive_count
                )
            ),
        },
        "capacity_and_exposure": {
            "matched_hidden_widths": [config.hidden_dim, config.hidden_dim],
            "matched_training_steps": int(config.predictive_steps),
            "matched_optimizer": "optax.adam",
            "matched_learning_rate": float(config.predictive_learning_rate),
            "model_initialization_repeats": int(config.predictive_repeats),
        },
        "profiles": profiles,
        "comparison": {
            "compact_relative_td_mse_improvement": relative_improvement(
                "heldout_td_mse"
            ),
            "compact_relative_mc_mse_improvement": relative_improvement(
                "heldout_mc_mse"
            ),
            "compact_minus_existing_td_explained_variance": float(
                compact["heldout_td_explained_variance"]["mean"]
                - existing["heldout_td_explained_variance"]["mean"]
            ),
            "compact_minus_existing_mc_explained_variance": float(
                compact["heldout_mc_explained_variance"]["mean"]
                - existing["heldout_mc_explained_variance"]["mean"]
            ),
            "compact_over_existing_raw_advantage_variance": float(
                compact["heldout_raw_global_advantage_variance"]["mean"]
                / max(
                    existing["heldout_raw_global_advantage_variance"]["mean"],
                    1e-12,
                )
            ),
        },
        "limitations": (
            "This is a controlled predictive ablation on one representative "
            "task and root seed; learning claims still require multi-seed task runs."
        ),
    }


def benchmark_agent_critic_training_profiles(
    config: AgentCriticBenchmarkConfig,
) -> Mapping[str, Any]:
    """Compare fresh matched ``existing`` and ``compact_state`` runners."""

    results = []
    for profile in ("existing", "compact_state"):
        experiment = build_agent_critic_benchmark_experiment(config)
        env = BioMAREnv(experiment)
        train_config = MAPPOConfig(
            horizon=config.horizon,
            num_envs=config.num_envs,
            minibatch_size=config.minibatch_size,
            epochs=config.epochs,
            policy_ctor=_policy_ctor(config.hidden_dim),
            donate_env_state=False,
            donate_trainstate=False,
            use_two_stream_rewards=True,
            global_credit_mode="agent_conditioned",
            agent_global_critic_input_profile=profile,
            global_critic_hidden=(config.hidden_dim, config.hidden_dim),
            agent_global_critic_hidden=(config.hidden_dim, config.hidden_dim),
            entropy_coef=0.0,
            log_to_tensorboard=False,
            log_to_wandb=False,
        )
        build_start = time.perf_counter()
        runner = build_runner(
            env,
            experiment,
            steps=(1 + config.warmup_updates + config.measure_updates),
            config=train_config,
            rng_key=jax.random.PRNGKey(config.seed),
        )
        build_time = time.perf_counter() - build_start
        compile_start = time.perf_counter()
        compiled = runner.run_steps.lower(runner.initial_state, 1).compile()
        compile_time = time.perf_counter() - compile_start
        first_start = time.perf_counter()
        runner_state, first_metrics, _ = runner.run_steps(runner.initial_state, 1)
        _block_tree(first_metrics)
        first_execution = time.perf_counter() - first_start
        for _ in range(config.warmup_updates):
            runner_state, metrics, _ = runner.run_steps(runner_state, 1)
            _block_tree(metrics)

        samples = []
        metric_names = (
            "value_loss_global_agent",
            "heldout_global_agent_td_mse",
            "heldout_global_agent_mc_mse",
            "advantage_global_agent_raw_std",
            "approx_kl",
            "clip_frac",
            "global_reward",
        )
        metric_samples = {name: [] for name in metric_names}
        for _ in range(config.measure_updates):
            start = time.perf_counter()
            runner_state, metrics, _ = runner.run_steps(runner_state, 1)
            _block_tree(metrics)
            samples.append(time.perf_counter() - start)
            for name in metric_names:
                if name in metrics:
                    metric_samples[name].append(
                        float(np.mean(np.asarray(metrics[name], dtype=np.float64)))
                    )

        global_credit = runner.trainer_metadata["global_credit"]
        feature_meta = global_credit.get("agent_global_critic_features", {})
        rollout_bytes = int(
            sum(
                int(item["resource_estimate"]["rollout_extras_bytes"])
                for item in feature_meta.values()
            )
        )
        results.append(
            {
                "profile": profile,
                "build_s": float(build_time),
                "compile_s": float(compile_time),
                "first_execution_s": float(first_execution),
                "warmed_update_median_s": float(statistics.median(samples)),
                "warmed_update_mean_s": float(statistics.fmean(samples)),
                "warmed_update_samples_s": [float(value) for value in samples],
                "executable_size_bytes": _executable_size(compiled),
                "device_memory_stats": _device_memory_stats(),
                "parameter_and_optimizer_bytes": (
                    _tree_nbytes(runner_state[0]) + _tree_nbytes(runner_state[4])
                ),
                "rollout_extras_bytes": rollout_bytes,
                "geometry_cache_delta_bytes": int(
                    global_credit.get("geometry_cache_delta_bytes", 0)
                ),
                "feature_widths": {
                    name: int(item["width"])
                    for name, item in feature_meta.items()
                },
                "measured_training_metrics": {
                    name: {
                        "mean": float(statistics.fmean(values)),
                        "samples": [float(value) for value in values],
                    }
                    for name, values in metric_samples.items()
                    if values
                },
            }
        )

    by_profile = {item["profile"]: item for item in results}
    existing = by_profile["existing"]
    compact = by_profile["compact_state"]
    runtime_ratio = compact["warmed_update_median_s"] / max(
        existing["warmed_update_median_s"], 1e-12
    )
    return {
        "config": asdict(config),
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "process_isolated_profiles": False,
        "profiles": results,
        "comparison": {
            "compact_over_existing_warmed_update": runtime_ratio,
            "promotion_runtime_gate_max": 1.10,
            "passes_runtime_gate": bool(runtime_ratio <= 1.10),
            "compact_minus_existing_rollout_bytes": (
                compact["rollout_extras_bytes"] - existing["rollout_extras_bytes"]
            ),
            "compact_minus_existing_geometry_cache_bytes": (
                compact["geometry_cache_delta_bytes"]
                - existing["geometry_cache_delta_bytes"]
            ),
            "peak_device_memory_limitation": (
                "device memory_stats are backend-dependent and may be unavailable; "
                "reported snapshots are process-cumulative when present"
            ),
        },
    }


def benchmark_agent_critic_profiles(
    config: AgentCriticBenchmarkConfig,
) -> Mapping[str, Any]:
    preflight = benchmark_agent_critic_preflight(config)
    training = benchmark_agent_critic_training_profiles(config)
    predictive = benchmark_agent_critic_predictive_ablation(config)
    predictive_comparison = predictive["comparison"]
    prediction_improved = bool(
        predictive_comparison["compact_relative_td_mse_improvement"] > 0.0
        and predictive_comparison["compact_relative_mc_mse_improvement"] > 0.0
    )
    passes_runtime_gate = training["comparison"]["passes_runtime_gate"]
    return {
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
        "preflight": preflight,
        "training": training,
        "predictive_ablation": predictive,
        "promotion_evidence": {
            "passes_runtime_gate": passes_runtime_gate,
            "heldout_td_and_mc_mse_both_improve": prediction_improved,
            "has_plan_allowed_compensating_evidence": bool(
                (not passes_runtime_gate) and prediction_improved
            ),
            "candidate_gate_satisfied": bool(
                passes_runtime_gate or prediction_improved
            ),
            "default_promotion_recommended": False,
            "decision_scope": (
                "A representative probe can qualify the candidate for further "
                "evaluation but cannot promote a default; compact_state remains "
                "opt-in pending task-level multi-seed evidence."
            ),
        },
    }


__all__ = [
    "AgentCriticBenchmarkConfig",
    "benchmark_agent_critic_preflight",
    "benchmark_agent_critic_predictive_ablation",
    "benchmark_agent_critic_profiles",
    "benchmark_agent_critic_training_profiles",
    "build_agent_critic_benchmark_experiment",
]
