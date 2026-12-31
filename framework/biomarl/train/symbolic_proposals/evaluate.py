# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Batched symbolic-policy rollout evaluation and host-side publication."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
from pathlib import Path, PurePosixPath
import shutil
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from omegaconf import DictConfig, OmegaConf

from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
from biomarl.config.experiments import load_experiment, loaded_experiment_from_config
from biomarl.config.schemas import ExperimentCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.rewards.registry import resolve_reward_scope
from biomarl.utils.trajectory import (
    Trajectory,
    TrajectoryRewards,
    collect_snapshot,
    save_trajectory,
)

from .artifacts import (
    ProposalRun,
    atomic_write_json,
    atomic_write_text,
    create_empty_staging,
    digest_path,
    digest_value,
    ensure_beneath,
    generate_id,
    load_candidate_seal,
    load_json,
    publish_staging,
    validate_artifact_id,
)
from .config import EvaluationConfig
from .context import build_runtime_policy_interface
from .policy_api import build_symbolic_sampler, load_policy_module, validate_policy_module
from .protocol import (
    SandboxCapture,
    SandboxEnvironment,
    SandboxLaunchSpecV1,
    SandboxMount,
    SandboxResources,
    SymbolicWorkerRequestV1,
    SymbolicWorkerResultV1,
    WorkerCandidate,
    WorkerEvaluation,
    WorkerOutputs,
    WorkerVariant,
)
from .sandbox import SandboxBackend, validate_launch_spec


class RuntimePolicyValidationError(ValueError):
    symbolic_policy_invalid = True


@struct.dataclass
class _EvaluationTypeBuffer:
    # Scientific trajectory fields shared with trainer episode hooks. Symbolic
    # policies have no learned critic or likelihood estimates.
    obs: jax.Array
    tf: jax.Array
    rec: jax.Array
    pop: jax.Array
    actions: jax.Array
    critic_extras: jax.Array
    rewards: jax.Array
    reward_terms: jax.Array
    alive: jax.Array
    alive_count: jax.Array
    terminals: jax.Array
    life_id: jax.Array
    alive_last: jax.Array
    life_id_last: jax.Array


@struct.dataclass
class _EvaluationGlobalBuffer:
    pop: jax.Array
    done_env: jax.Array
    alive_any: jax.Array
    rewards: jax.Array
    reward_terms: jax.Array
    field_means: jax.Array
    field_means_last: jax.Array
    episode_diagnostics: Mapping[str, jax.Array] = struct.field(default_factory=dict)


def _resolved_mapping(node: Any) -> dict[str, Any]:
    value = OmegaConf.to_container(node, resolve=True, enum_to_str=True)
    if not isinstance(value, Mapping):
        raise ValueError("Expected a resolved mapping")
    return dict(value)


def _resolve_evaluation_config(config: EvaluationConfig, runner: Path) -> EvaluationConfig:
    if config.horizon is not None:
        return config
    horizon = OmegaConf.select(OmegaConf.load(runner), "training.horizon")
    if horizon is None:
        raise ValueError("evaluation horizon requires training.horizon or an explicit override")
    return replace(config, horizon=int(horizon))


def _load_environment(resolved_runner: Path, task_root: Path) -> tuple[Any, BioMAREnv]:
    cfg = OmegaConf.load(resolved_runner)
    if not isinstance(cfg, DictConfig):
        raise ValueError("resolved runner must contain a mapping")
    experiment_file = cfg.get("experiment_file")
    if experiment_file:
        path = Path(str(experiment_file))
        if not path.is_absolute():
            path = task_root / path
        loaded = load_experiment(path, asset_root=task_root)
    else:
        experiment = ExperimentCfg(**_resolved_mapping(cfg.experiment))
        loaded = loaded_experiment_from_config(
            experiment,
            source_uri=resolved_runner.as_uri(),
            base_dir=task_root,
            task_name=str(cfg.get("experiment_choice") or resolved_runner.parent.name),
        )
    policy_params = {}
    if "policy" in cfg and cfg.policy is not None and "params" in cfg.policy:
        policy_params = _resolved_mapping(cfg.policy.params)
    env = BioMAREnv(
        loaded.config,
        policy_params=policy_params,
        reward_registry=loaded.reward_registry,
    )
    return loaded, env


def _policy_keys(
    seeds: jax.Array,
    *,
    step_index: jax.Array,
    type_index: int,
) -> jax.Array:
    return jax.vmap(
        lambda seed: jax.random.fold_in(
            jax.random.fold_in(jax.random.PRNGKey(seed), step_index.astype(jnp.uint32)),
            jnp.uint32(type_index),
        )
    )(seeds)


def _summary_statistics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {}
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    ci_half = 1.96 * std / math.sqrt(values.size) if values.size > 1 else 0.0
    return {
        "count": int(values.size),
        "mean": mean,
        "standard_deviation": std,
        "median": float(np.median(values)),
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
        "confidence_interval_95_low": mean - ci_half,
        "confidence_interval_95_high": mean + ci_half,
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def _action_metrics(
    actions: Mapping[str, np.ndarray],
    action_alive: Mapping[str, np.ndarray],
    interface: Mapping[str, Any],
) -> dict[str, Any]:
    metrics = {}
    controlled = {str(item) for item in interface.get("controlled_types", ())}
    for type_name, packed in actions.items():
        if type_name not in controlled:
            continue
        type_interface = interface["types"][type_name]
        alive = np.asarray(action_alive[type_name], dtype=bool)
        for head in type_interface["actions"]["heads"]:
            start, stop = (int(item) for item in head["slice"])
            values = np.asarray(packed[..., start:stop], dtype=np.float64)[alive]
            bounds = head.get("bounds", {})
            low, high = bounds.get("minimum"), bounds.get("maximum")
            tolerance = 1e-6
            at_low = float(np.mean(values <= float(low) + tolerance)) if low is not None and values.size else None
            at_high = float(np.mean(values >= float(high) - tolerance)) if high is not None and values.size else None
            metrics[f"{type_name}:{head['name']}"] = {
                **_summary_statistics(values.reshape(-1)),
                "fraction_at_lower_bound": at_low,
                "fraction_at_upper_bound": at_high,
                "fraction_below_lower_bound": (
                    float(np.mean(values < float(low) - tolerance))
                    if low is not None and values.size
                    else None
                ),
                "fraction_above_upper_bound": (
                    float(np.mean(values > float(high) + tolerance))
                    if high is not None and values.size
                    else None
                ),
                "measurement_point": (
                    "policy-emitted packed action for alive slots, before environment "
                    "static overrides and clipping"
                ),
            }
    return metrics


def evaluate_policy_in_process(
    *,
    resolved_runner: str | Path,
    task_root: str | Path,
    policy_path: str | Path | None,
    candidate_kind: str,
    candidate_id: str,
    context_digest: str,
    config: EvaluationConfig,
    artifact_directory: str | Path,
) -> dict[str, Any]:
    """Worker-only evaluator. Host proposal code must not call this function."""

    resolved_runner_path = Path(resolved_runner).expanduser().resolve()
    task_root_path = Path(task_root).expanduser().resolve()
    artifacts = Path(artifact_directory).expanduser().resolve()
    artifacts.mkdir(parents=True, exist_ok=True)
    config = _resolve_evaluation_config(config, resolved_runner_path)
    loaded, env = _load_environment(resolved_runner_path, task_root_path)
    interface = build_runtime_policy_interface(env)
    controlled_types = tuple(str(item) for item in interface["controlled_types"])
    if not controlled_types:
        raise ValueError("Variant has no policy-controlled cell types")
    module = None
    validation = {"status": "valid", "diagnostics": []}
    if candidate_kind == "generated":
        if policy_path is None:
            raise ValueError("generated evaluation requires a policy path")
        module = load_policy_module(policy_path, module_tag=candidate_id)
        validation_result = validate_policy_module(
            module,
            interface,
            context_digest=context_digest,
            probe_batch_sizes=(1,),
            require_jit=True,
        )
        validation = validation_result.to_dict()
        if validation_result.status != "valid":
            raise RuntimePolicyValidationError(
                "sealed candidate failed runtime structural revalidation"
            )
    elif candidate_kind not in {"noop", "random_valid"}:
        raise ValueError(f"unknown candidate kind: {candidate_kind}")

    all_types = tuple(env.types)
    action_dims = {
        name: int(sum(env.type_static[name].action_dims.values())) for name in all_types
    }
    samplers = {
        name: build_symbolic_sampler(module, interface, name, kind=candidate_kind)
        for name in controlled_types
    }
    params_by_type = {name: None for name in controlled_types}
    ops = build_rollout_ops(env, all_types=all_types, sampled_types=controlled_types)
    reward_packs = jax.jit(
        jax.vmap(
            lambda state: env._compute_reward_stream_packs(
                state,
                schedule_step_idx=jnp.asarray(
                    config.reward_schedule_step, dtype=jnp.int32
                ),
            ),
        )
    )
    reset_batched = jax.jit(jax.vmap(lambda key: env.reset(key)[1]))
    population_batched = ops.population_pack_with_field_means_batched
    alive_batched = {
        name: jax.jit(jax.vmap(lambda state, _name=name: state.pops[_name].alive))
        for name in all_types
    }
    life_id_batched = {
        name: jax.jit(jax.vmap(lambda state, _name=name: state.pops[_name].life_id))
        for name in all_types
    }

    term_items = sorted(loaded.config.rewards.terms.items())
    global_term_names = tuple(
        name
        for name, term in term_items
        if resolve_reward_scope(
            name,
            term,
            context=f"reward term {name}",
            reward_registry=loaded.reward_registry,
        )
        == "global"
    )
    individual_term_names = tuple(name for name, _ in term_items if name not in global_term_names)
    episode_reward_fn = build_episode_reward_fn(
        loaded.config, reward_registry=loaded.reward_registry
    )
    if episode_reward_fn is not None:
        episode_reward_fn = jax.tree_util.Partial(episode_reward_fn)

    num_envs = int(config.num_envs)
    horizon = int(config.horizon)
    capture_policy_inputs = config.retain_trajectories != "none"
    hook_packers = {}
    if episode_reward_fn is not None:
        env.enable_agent_critic_contact_geometry(all_types)
        hook_packers = {
            name: jax.jit(jax.vmap(env.agent_critic_feature_packer(name)))
            for name in all_types
        }
    retained_count = (
        0
        if config.retain_trajectories == "none"
        else config.episodes
        if config.retain_trajectories == "full"
        else min(config.sampled_trajectory_count, config.episodes)
    )

    def _stack_global_terms(values: Mapping[str, jax.Array]) -> jax.Array:
        if not global_term_names:
            first = next(iter(values.values()), None)
            batch = int(first.shape[0]) if first is not None else num_envs
            return jnp.zeros((batch, 0), dtype=jnp.float32)
        return jnp.stack([values[name] for name in global_term_names], axis=-1).astype(jnp.float32)

    def _rollout_batch(
        reset_seeds: jax.Array,
        policy_seeds: jax.Array,
        *,
        capture_full_state: bool,
    ) -> tuple[Any, ...]:
        reset_keys = jax.vmap(jax.random.PRNGKey)(reset_seeds)
        initial_state = reset_batched(reset_keys)
        initial_alive_count = {
            name: jnp.sum(alive_batched[name](initial_state).astype(jnp.float32), axis=1)
            for name in all_types
        }

        def _step(state: Any, step_index: jax.Array):
            keys_by_type = {
                name: _policy_keys(policy_seeds, step_index=step_index, type_index=index)
                for index, name in enumerate(controlled_types)
            }
            rollout = execute_batched_policy_step(
                state,
                ops=ops,
                types_all=all_types,
                sampled_types=controlled_types,
                action_dims=action_dims,
                samplers=samplers,
                params_by_type=params_by_type,
                keys_by_type=keys_by_type,
                dtype=jnp.float32,
            )
            next_state = rollout["next_state"]
            individual, individual_terms, global_reward, global_terms = reward_packs(next_state)
            alive_next = {name: ops.get_alive_all[name](next_state) for name in all_types}
            life_id_now = {name: life_id_batched[name](state) for name in all_types}
            life_id_next = {name: life_id_batched[name](next_state) for name in all_types}
            alive_count = {
                name: jnp.sum(alive_next[name].astype(jnp.float32), axis=1)
                for name in all_types
            }
            replaced = {
                name: rollout["alive_now_all"][name]
                & alive_next[name]
                & (life_id_now[name] != life_id_next[name])
                for name in all_types
            }
            birth_count = {
                name: jnp.sum(
                    ((~rollout["alive_now_all"][name] & alive_next[name]) | replaced[name]).astype(jnp.float32),
                    axis=1,
                )
                for name in all_types
            }
            death_count = {
                name: jnp.sum(
                    ((rollout["alive_now_all"][name] & ~alive_next[name]) | replaced[name]).astype(jnp.float32),
                    axis=1,
                )
                for name in all_types
            }
            observation_history = {
                name: (
                    rollout["sampled"][name]["obs"]
                    if capture_policy_inputs
                    else jnp.zeros(
                        rollout["sampled"][name]["obs"].shape[:-1] + (0,),
                        dtype=rollout["sampled"][name]["obs"].dtype,
                    )
                )
                for name in controlled_types
            }
            tf_history = {
                name: (
                    rollout["sampled"][name]["tf"]
                    if capture_policy_inputs
                    else jnp.zeros(
                        rollout["sampled"][name]["tf"].shape[:-1] + (0,),
                        dtype=rollout["sampled"][name]["tf"].dtype,
                    )
                )
                for name in controlled_types
            }
            step_outputs = (
                global_reward.astype(jnp.float32),
                _stack_global_terms(global_terms),
                individual,
                individual_terms,
                alive_count,
                rollout["actions_pack"],
                rollout["alive_now_all"],
                rollout["field_means_env"].astype(jnp.float32),
                birth_count,
                death_count,
                observation_history,
                tf_history,
            )
            hook_inputs = {}
            if episode_reward_fn is not None:
                hook_inputs = {
                    "pop": rollout["pop_vec_env"],
                    "types": {
                        name: {
                            "obs": jnp.where(rollout["alive_now_all"][name][..., None],
                                             rollout["obs_pack"][name], 0),
                            "tf": jnp.where(rollout["alive_now_all"][name][..., None], state.pops[name].biochem.tf, 0),
                            "rec": jnp.where(rollout["alive_now_all"][name][..., None], state.pops[name].biochem.rec, 0),
                            "critic_extras": jnp.where(
                                rollout["alive_now_all"][name][..., None], hook_packers[name](state), 0),
                            "life_id": life_id_now[name],
                        } for name in all_types
                    },
                }
            step_outputs = (*step_outputs, hook_inputs)
            if capture_full_state:
                step_outputs = (*step_outputs, next_state)
            return next_state, step_outputs

        final_state, steps = jax.lax.scan(
            _step,
            initial_state,
            jnp.arange(horizon, dtype=jnp.int32),
            length=horizon,
        )
        base_steps = steps[:12]
        (
            global_rewards,
            global_terms,
            individual_rewards,
            individual_terms,
            alive_counts,
            actions,
            action_alive,
            field_means,
            birth_counts,
            death_counts,
            observations,
            tf_values,
        ) = base_steps
        if population_batched is not None:
            _, field_means_last = population_batched(final_state)
        else:
            field_means_last = jnp.zeros((num_envs, 0), dtype=jnp.float32)
        episode_diagnostics = {}
        if episode_reward_fn is not None:
            type_buffers = {
                name: _EvaluationTypeBuffer(
                    **steps[12]["types"][name], pop=steps[12]["pop"],
                    actions=actions[name], rewards=individual_rewards[name],
                    reward_terms=individual_terms[name], alive=action_alive[name],
                    alive_count=alive_counts[name],
                    terminals=action_alive[name] & (jnp.arange(horizon)[:, None, None] == horizon - 1),
                    alive_last=alive_batched[name](final_state),
                    life_id_last=life_id_batched[name](final_state),
                )
                for name in all_types
            }
            global_buffer = _EvaluationGlobalBuffer(
                pop=steps[12]["pop"],
                done_env=jnp.broadcast_to(jnp.arange(horizon)[:, None] == horizon - 1, global_rewards.shape),
                alive_any=jnp.any(jnp.stack([jnp.any(action_alive[name], axis=-1) for name in all_types]), axis=0),
                rewards=global_rewards,
                reward_terms=global_terms,
                field_means=field_means,
                field_means_last=field_means_last,
            )
            type_buffers, global_buffer = episode_reward_fn(type_buffers, global_buffer, final_state)
            episode_diagnostics = global_buffer.episode_diagnostics
            global_rewards = global_buffer.rewards
            global_terms = global_buffer.reward_terms
            individual_rewards = {name: type_buffers[name].rewards for name in all_types}
            individual_terms = {name: type_buffers[name].reward_terms for name in all_types}
        masked_reward_totals = {
            name: jnp.sum(individual_rewards[name] * action_alive[name], axis=2)
            for name in all_types
        }
        individual_rewards = {name: jnp.sum(value, axis=2) for name, value in individual_rewards.items()}
        individual_terms = {name: jnp.sum(value, axis=2) for name, value in individual_terms.items()}
        output = (
            global_rewards,
            global_terms,
            individual_rewards,
            individual_terms,
            alive_counts,
            actions,
            action_alive,
            initial_alive_count,
            birth_counts,
            death_counts,
            observations,
            tf_values,
            masked_reward_totals,
            episode_diagnostics,
        )
        if capture_full_state:
            output = (*output, initial_state, steps[13])
        return output

    rollout_batch = jax.jit(_rollout_batch, static_argnames=("capture_full_state",))
    reset_seeds_all = config.resolved_reset_seeds()
    policy_seeds_all = config.resolved_policy_seeds()
    batches = []
    renderer_capture_batches: list[tuple[int, int, Any, Any]] = []
    for start in range(0, config.episodes, num_envs):
        count = min(num_envs, config.episodes - start)
        reset_chunk = list(reset_seeds_all[start : start + count])
        policy_chunk = list(policy_seeds_all[start : start + count])
        while len(reset_chunk) < num_envs:
            reset_chunk.append((reset_chunk[-1] + 10_000_000 + len(reset_chunk)) % 2**32)
            policy_chunk.append((policy_chunk[-1] + 10_000_000 + len(policy_chunk)) % 2**32)
        capture_full_state = capture_policy_inputs and start < retained_count
        output = rollout_batch(
            jnp.asarray(reset_chunk, dtype=jnp.uint32),
            jnp.asarray(policy_chunk, dtype=jnp.uint32),
            capture_full_state=capture_full_state,
        )
        host_output = jax.device_get(output)
        if capture_full_state:
            renderer_capture_batches.append(
                (start, count, host_output[14], host_output[15])
            )
            host_output = host_output[:14]
        batches.append((count, host_output))

    def _concat(index: int, key: str | None = None) -> np.ndarray:
        values = []
        for count, output in batches:
            item = output[index] if key is None else output[index][key]
            # Rollout tensors are time-major; episodes occupy axis 1.
            values.append(np.asarray(item)[:, :count])
        return np.concatenate(values, axis=1)

    global_rewards = _concat(0)
    global_terms = _concat(1)
    individual_rewards = {name: _concat(2, name) for name in all_types}
    individual_terms = {name: _concat(3, name) for name in all_types}
    alive_counts = {name: _concat(4, name) for name in all_types}
    actions = {name: _concat(5, name) for name in all_types}
    action_alive = {name: _concat(6, name) for name in all_types}
    initial_alive_counts = {
        name: np.concatenate(
            [np.asarray(output[7][name])[:count] for count, output in batches],
            axis=0,
        )
        for name in all_types
    }
    birth_counts = {name: _concat(8, name) for name in all_types}
    death_counts = {name: _concat(9, name) for name in all_types}
    observations = {name: _concat(10, name) for name in controlled_types}
    tf_values = {name: _concat(11, name) for name in controlled_types}
    episode_diagnostics = {
        name: np.concatenate([
            np.asarray(output[13][name])[:count] for count, output in batches
        ])
        for name in batches[0][1][13]
    }

    discount = np.power(float(config.discount), np.arange(horizon, dtype=np.float64))[:, None]
    global_undiscounted = np.sum(global_rewards, axis=0)
    global_discounted = np.sum(global_rewards * discount, axis=0)
    excluded = set(config.excluded_reward_terms)
    unknown = excluded - set(global_term_names) - set(individual_term_names)
    if unknown:
        raise ValueError(f"excluded reward terms are not configured: {sorted(unknown)}")
    selection_global = global_rewards.copy()
    selection_individual = {name: values.copy() for name, values in individual_rewards.items()}
    for index, name in enumerate(global_term_names):
        if name in excluded:
            selection_global -= global_terms[..., index]
    for index, name in enumerate(individual_term_names):
        if name in excluded:
            for type_name in all_types:
                selection_individual[type_name] -= individual_terms[type_name][..., index]
    stream = config.primary_stream
    if stream == "global":
        primary = np.sum(selection_global * (discount if config.primary_reducer == "discounted_episode_sum" else 1), axis=0)
    elif stream.startswith("type:"):
        type_name = stream.split(":", 1)[1]
        if type_name not in individual_rewards:
            raise ValueError(f"primary score refers to unknown type {type_name!r}")
        undiscounted = np.sum(selection_individual[type_name], axis=0)
        discounted = np.sum(selection_individual[type_name] * discount, axis=0)
        primary = discounted if config.primary_reducer == "discounted_episode_sum" else undiscounted
    else:
        raise ValueError("primary_stream must be 'global' or 'type:<name>'")

    if not all(np.all(np.isfinite(values)) for values in (primary, global_rewards, *individual_rewards.values())):
        raise ValueError("evaluation produced nonfinite rewards or selection scores")
    episode_records = []
    for episode in range(config.episodes):
        populations = {
            name: [float(initial_alive_counts[name][episode])]
            + alive_counts[name][:, episode].astype(float).tolist()
            for name in all_types
        }
        all_alive = np.sum(
            np.stack([alive_counts[name][:, episode] for name in all_types], axis=0),
            axis=0,
        )
        dead_steps = np.nonzero(all_alive <= 0)[0]
        episode_records.append(
            {
                "episode": episode,
                "reset_seed": int(reset_seeds_all[episode]),
                "policy_seed": int(policy_seeds_all[episode]),
                "primary_return": float(primary[episode]),
                "global_return": float(global_undiscounted[episode]),
                "discounted_global_return": float(global_discounted[episode]),
                "episode_diagnostics": {
                    name: float(values[episode]) if np.isfinite(values[episode]) else None
                    for name, values in episode_diagnostics.items()
                },
                "termination": (
                    {"cause": "all_dead", "step": int(dead_steps[0]) + 1}
                    if dead_steps.size
                    else {"cause": "horizon", "step": horizon}
                ),
                "population_trajectories": populations,
            }
        )

    episodes_path = artifacts / "episodes.jsonl"
    atomic_write_text(
        episodes_path,
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in episode_records),
    )
    trajectories_path = artifacts / "trajectories.jsonl"
    trajectory_schema_path = artifacts / "trajectory_schema.json"
    atomic_write_json(
        trajectory_schema_path,
        {
            "schema_version": 1,
            "trajectory_record_schema_version": 2,
            "semantics": {
                "observations": (
                    "masked pre-action observation vectors passed to the policy; "
                    "dead slots are zero"
                ),
                "tf": (
                    "masked pre-action TF vectors passed to the policy; dead slots "
                    "are zero"
                ),
                "alive_at_action": (
                    "boolean mask identifying live cell slots for observations, TF, "
                    "and actions at each step"
                ),
                "actions": "packed per-cell actions emitted for the same step",
            },
            "axes": {
                "observations": ["step", "cell_slot", "observation_feature"],
                "tf": ["step", "cell_slot", "tf_feature"],
                "alive_at_action": ["step", "cell_slot"],
                "actions": ["step", "cell_slot", "packed_action_feature"],
                "global_rewards": ["step"],
            },
            "controlled_types": controlled_types,
            "action_types": all_types,
            "types": {
                name: {
                    "actions": interface["types"][name]["actions"],
                    **(
                        {
                            "observation": interface["types"][name]["observation"],
                            "tf": interface["types"][name]["tf"],
                        }
                        if name in controlled_types
                        else {}
                    ),
                }
                for name in all_types
            },
        },
    )
    trajectory_lines = []
    for episode in range(retained_count):
        trajectory_lines.append(
            json.dumps(
                {
                    "schema_version": 2,
                    **episode_records[episode],
                    "global_rewards": global_rewards[:, episode].astype(float).tolist(),
                    "actions": {
                        name: actions[name][:, episode].astype(float).tolist()
                        for name in all_types
                    },
                    "alive_at_action": {
                        name: action_alive[name][:, episode].astype(bool).tolist()
                        for name in controlled_types
                    },
                    "observations": {
                        name: observations[name][:, episode].astype(float).tolist()
                        for name in controlled_types
                    },
                    "tf": {
                        name: tf_values[name][:, episode].astype(float).tolist()
                        for name in controlled_types
                    },
                },
                sort_keys=True,
            )
            + "\n"
        )
    atomic_write_text(trajectories_path, "".join(trajectory_lines))

    renderer_trajectory_root = artifacts / "renderer_trajectories"
    renderer_trajectory_root.mkdir(parents=False, exist_ok=False)
    renderer_trajectory_records: list[dict[str, Any]] = []

    def _episode_state(tree: Any, *, episode_axis: int, episode_index: int) -> Any:
        return jax.tree_util.tree_map(
            lambda value: np.asarray(value).take(episode_index, axis=episode_axis),
            tree,
        )

    capture_by_episode: dict[int, tuple[Any, Any]] = {}
    for start, count, initial_states, state_histories in renderer_capture_batches:
        available = min(count, retained_count - start)
        for local_episode in range(max(available, 0)):
            capture_by_episode[start + local_episode] = (
                _episode_state(
                    initial_states,
                    episode_axis=0,
                    episode_index=local_episode,
                ),
                _episode_state(
                    state_histories,
                    episode_axis=1,
                    episode_index=local_episode,
                ),
            )

    for episode in range(retained_count):
        initial_state, state_history = capture_by_episode[episode]
        snapshots = [collect_snapshot(env, initial_state)]
        for step in range(horizon):
            step_state = jax.tree_util.tree_map(
                lambda value, _step=step: np.asarray(value)[_step],
                state_history,
            )
            snapshots.append(
                collect_snapshot(
                    env,
                    step_state,
                    rewards=TrajectoryRewards(
                        per_type={
                            name: float(individual_rewards[name][step, episode])
                            for name in all_types
                        },
                        total=float(global_rewards[step, episode]),
                        alive_counts={
                            name: float(alive_counts[name][step, episode])
                            for name in all_types
                        },
                    ),
                )
            )
        action_history = [
            {
                name: np.asarray(actions[name][step, episode])
                for name in all_types
            }
            for step in range(horizon)
        ]
        archive_name = f"episode-{episode:06d}.trajectory.pkl"
        archive_path = renderer_trajectory_root / archive_name
        save_trajectory(
            Trajectory(
                snapshots=snapshots,
                actions=action_history,
                metadata={
                    "schema_version": 1,
                    "source": "symbolic_policy_evaluation",
                    "candidate_id": candidate_id,
                    "candidate_kind": candidate_kind,
                    "episode": episode,
                    "reset_seed": int(reset_seeds_all[episode]),
                    "policy_seed": int(policy_seeds_all[episode]),
                    "horizon": horizon,
                    "snapshot_semantics": "initial state followed by one post-step state per action",
                    "reward_semantics": (
                        "post-step individual type totals and published global reward; "
                        "the initial snapshot has no reward"
                    ),
                },
            ),
            archive_path,
        )
        renderer_trajectory_records.append(
            {
                "episode": episode,
                "path": f"renderer_trajectories/{archive_name}",
                "digest": digest_path(archive_path),
                "bytes": archive_path.stat().st_size,
                "snapshots": horizon + 1,
                "actions": horizon,
            }
        )

    renderer_trajectory_index_path = artifacts / "renderer_trajectory_index.json"
    atomic_write_json(
        renderer_trajectory_index_path,
        {
            "schema_version": 1,
            "archive_format": "biomarl.utils.trajectory.save_trajectory",
            "loader": "biomarl.utils.trajectory.load_trajectory",
            "retention": config.retain_trajectories,
            "retained_episode_count": retained_count,
            "snapshot_order": "initial state followed by post-step states",
            "files": renderer_trajectory_records,
        },
    )

    global_term_returns = {
        name: np.sum(global_terms[:, :, index], axis=0).astype(float).tolist()
        for index, name in enumerate(global_term_names)
    }
    discounted_global_term_returns = {
        name: np.sum(global_terms[:, :, index] * discount, axis=0).astype(float).tolist()
        for index, name in enumerate(global_term_names)
    }
    type_returns = {
        name: np.sum(individual_rewards[name], axis=0).astype(float).tolist()
        for name in all_types
    }
    discounted_type_returns = {
        name: np.sum(individual_rewards[name] * discount, axis=0).astype(float).tolist()
        for name in all_types
    }
    type_term_returns = {
        name: {
            term_name: np.sum(individual_terms[name][:, :, index], axis=0).astype(float).tolist()
            for index, term_name in enumerate(individual_term_names)
        }
        for name in all_types
    }
    discounted_type_term_returns = {
        name: {
            term_name: np.sum(
                individual_terms[name][:, :, index] * discount,
                axis=0,
            ).astype(float).tolist()
            for index, term_name in enumerate(individual_term_names)
        }
        for name in all_types
    }
    lifecycle = {}
    for name in all_types:
        lifecycle[name] = {
            "observed_birth_or_replacement_events": np.sum(birth_counts[name], axis=0).astype(float).tolist(),
            "observed_death_or_replacement_events": np.sum(death_counts[name], axis=0).astype(float).tolist(),
            "definition": (
                "Counts alive-slot transitions plus live-to-live life_id replacements; "
                "includes policy, perturbation, differentiation, and exogenous causes."
            ),
        }
    result = {
        "candidate_id": candidate_id,
        "candidate_kind": candidate_kind,
        "evaluation_config": config.to_dict(),
        "training_reward_means": {
            "global": np.mean(global_rewards, axis=0).astype(float).tolist(),
            "per_type": {
                name: (np.sum(_concat(12, name), axis=0) /
                       np.maximum(np.sum(action_alive[name], axis=(0, 2)), 1)).astype(float).tolist()
                for name in all_types
            },
            "semantics": "per-environment mean over time (global) or pre-action alive cell-time (individual), before shaping exclusions",
        },
        "selection_excluded_reward_terms": sorted(excluded),
        "primary_returns": np.asarray(primary, dtype=float).tolist(),
        "primary_statistics": _summary_statistics(primary),
        "episode_diagnostics": {
            name: {
                "values": [float(value) if np.isfinite(value) else None for value in values],
                "statistics": _summary_statistics(values[np.isfinite(values)]),
                "missing_count": int(np.sum(~np.isfinite(values))),
            }
            for name, values in episode_diagnostics.items()
        },
        "success_rate": (
            float(np.mean(primary >= float(config.success_threshold)))
            if config.success_threshold is not None
            else None
        ),
        "global_returns": global_undiscounted.astype(float).tolist(),
        "discounted_global_returns": global_discounted.astype(float).tolist(),
        "global_term_returns": global_term_returns,
        "discounted_global_term_returns": discounted_global_term_returns,
        "per_type_returns": type_returns,
        "discounted_per_type_returns": discounted_type_returns,
        "per_type_term_returns": type_term_returns,
        "discounted_per_type_term_returns": discounted_type_term_returns,
        "population_statistics": {
            name: {
                "initial": _summary_statistics(initial_alive_counts[name]),
                "after_first_step": _summary_statistics(alive_counts[name][0]),
                "final": _summary_statistics(alive_counts[name][-1]),
            }
            for name in all_types
        },
        "action_metrics": _action_metrics(actions, action_alive, interface),
        "lifecycle_metrics": lifecycle,
        "validation": validation,
        "runtime": {
            "jax_backend": jax.default_backend(),
            "jax_version": jax.__version__,
            "jit": True,
            "symbolic_internal_state_semantics": interface[
                "framework_owned_internal_state"
            ],
        },
        "episode_records": "artifacts/episodes.jsonl",
        "trajectory_records": "artifacts/trajectories.jsonl",
        "trajectory_schema": "artifacts/trajectory_schema.json",
        "renderer_trajectory_index": "artifacts/renderer_trajectory_index.json",
        "artifacts": [
            {
                "path": "artifacts/episodes.jsonl",
                "digest": digest_path(episodes_path),
                "bytes": episodes_path.stat().st_size,
            },
            {
                "path": "artifacts/trajectories.jsonl",
                "digest": digest_path(trajectories_path),
                "bytes": trajectories_path.stat().st_size,
            },
            {
                "path": "artifacts/trajectory_schema.json",
                "digest": digest_path(trajectory_schema_path),
                "bytes": trajectory_schema_path.stat().st_size,
            },
            {
                "path": "artifacts/renderer_trajectory_index.json",
                "digest": digest_path(renderer_trajectory_index_path),
                "bytes": renderer_trajectory_index_path.stat().st_size,
            },
            *[
                {
                    "path": f"artifacts/{item['path']}",
                    "digest": item["digest"],
                    "bytes": item["bytes"],
                }
                for item in renderer_trajectory_records
            ],
        ],
    }
    return result


def _stage_task_inputs(run: ProposalRun, evaluation_root: Path) -> Path:
    destination = evaluation_root / "inputs" / "task"
    inventory = run.binding.variant_record.get("execution_bundle", {}).get("inventory", ())
    if not isinstance(inventory, list):
        inventory = []
    paths = {"task.yaml", "pyproject.toml"}
    for item in inventory:
        if isinstance(item, Mapping) and item.get("path"):
            paths.add(str(item["path"]))
    paths.update(
        {
            f"variants/{run.binding.variant_id}/variant.json",
            f"variants/{run.binding.variant_id}/resolved_runner.yaml",
        }
    )
    destination.mkdir(parents=True, exist_ok=False)
    for relative_text in sorted(paths):
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid task execution input path: {relative}")
        source = ensure_beneath(run.binding.task_root / relative, run.binding.task_root, label="task input")
        if (run.binding.task_root / relative).is_symlink():
            raise ValueError(f"task execution input may not be a symlink: {relative}")
        if not source.is_file():
            raise FileNotFoundError(source)
        expected = next(
            (
                item.get("digest")
                for item in inventory
                if isinstance(item, Mapping) and str(item.get("path")) == relative.as_posix()
            ),
            None,
        )
        if expected and digest_path(source) != str(expected):
            raise ValueError(f"task execution input digest mismatch: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return destination


@dataclass(frozen=True)
class EvaluationPublication:
    evaluation_id: str
    root: Path
    comparison: Mapping[str, Any]


def _verify_evaluation_worker_result(
    result: SymbolicWorkerResultV1,
    *,
    request: SymbolicWorkerRequestV1,
    request_path: Path,
    output_root: Path,
) -> None:
    if result.request_id != request.request_id or result.operation != "evaluate":
        raise ValueError("evaluation worker result identity mismatch")
    if result.request_digest != digest_path(request_path):
        raise ValueError("evaluation worker result request digest mismatch")
    if result.candidate_digest != request.candidate.policy_digest:
        raise ValueError("evaluation worker result candidate digest mismatch")
    assert request.variant is not None
    if str(result.runtime.get("framework_digest")) != request.variant.expected_digests["framework"]:
        raise ValueError("evaluation worker framework identity mismatch")
    if str(result.runtime.get("environment_id")) != request.variant.expected_digests["environment"]:
        raise ValueError("evaluation worker environment identity mismatch")
    for artifact in result.artifacts:
        if set(artifact) != {"path", "digest", "bytes"}:
            raise ValueError("evaluation artifact records require exactly path, digest, and bytes")
        relative = PurePosixPath(str(artifact["path"]))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"invalid evaluation artifact path: {relative}")
        if relative.parts[0] != "artifacts":
            raise ValueError(f"evaluation artifact must be beneath artifacts/: {relative}")
        path = ensure_beneath(output_root / Path(*relative.parts), output_root / "artifacts", label="evaluation artifact")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"evaluation artifact is missing or is a symlink: {relative}")
        if path.stat().st_size != int(artifact["bytes"]):
            raise ValueError(f"evaluation artifact size mismatch: {relative}")
        if digest_path(path) != str(artifact["digest"]):
            raise ValueError(f"evaluation artifact digest mismatch: {relative}")


def evaluate_sealed_proposals(
    proposal_run: ProposalRun,
    candidate_ids: Sequence[str],
    config: EvaluationConfig,
    sandbox_backend: SandboxBackend,
    *,
    allow_nonisolated: bool = False,
    resume: bool = False,
) -> EvaluationPublication:
    """Launch an evaluation worker per sealed candidate and baseline.

    This API has no proposal-backend parameter by design and cannot itself
    trigger a model call. The opt-in refinement controller may export a
    completed publication into a later, separately launched proposal call.
    """

    if not sandbox_backend.isolation and not allow_nonisolated:
        raise ValueError(
            "production evaluation requires an isolating sandbox backend; "
            "local-process evaluation requires explicit allow_nonisolated=True"
        )
    config = _resolve_evaluation_config(config, proposal_run.binding.resolved_runner)
    evaluation_id = validate_artifact_id(
        config.evaluation_id or generate_id("evaluation"), field="evaluation_id"
    )
    final_root = proposal_run.evaluations_root / evaluation_id
    if final_root.exists():
        if not resume:
            raise FileExistsError(final_root)
        if load_json(final_root / "evaluation_config.json") != config.to_dict():
            raise ValueError("evaluation resume configuration mismatch")
        comparison = load_json(final_root / "comparison.json")
        targets = set(candidate_ids) | {f"baseline-{name}" for name in config.baselines}
        if targets != set(comparison["candidates"]) | set(comparison["failures"]):
            raise ValueError("evaluation resume candidate set mismatch")
        for target_id, summary in comparison["candidates"].items():
            output_root = final_root / "candidates" / target_id
            request_path = final_root / "requests" / f"{target_id}.json"
            request = SymbolicWorkerRequestV1.from_dict(load_json(request_path))
            result = SymbolicWorkerResultV1.from_dict(load_json(output_root / "result.json"))
            if request.candidate.kind == "generated":
                seal = load_candidate_seal(proposal_run.candidate_root(target_id))
                if seal["policy_digest"] != request.candidate.policy_digest:
                    raise ValueError("evaluation resume policy digest mismatch")
            _verify_evaluation_worker_result(result, request=request, request_path=request_path, output_root=output_root)
            if result.evaluation["summary"] != summary:
                raise ValueError("evaluation resume summary mismatch")
        return EvaluationPublication(evaluation_id, final_root, comparison)
    staging_root = create_empty_staging(proposal_run.evaluations_root, prefix=evaluation_id)
    task_inputs = _stage_task_inputs(proposal_run, staging_root)
    atomic_write_json(staging_root / "evaluation_config.json", config.to_dict())
    requests_root = staging_root / "requests"
    requests_root.mkdir()
    candidate_parent = staging_root / "candidates"
    candidate_parent.mkdir()

    targets: list[tuple[str, str, Path | None, Mapping[str, Any] | None]] = []
    for candidate_id in candidate_ids:
        candidate_root = proposal_run.candidate_root(candidate_id)
        seal = load_candidate_seal(candidate_root)
        targets.append((candidate_id, "generated", candidate_root, seal))
    for baseline in config.baselines:
        targets.append((f"baseline-{baseline}", baseline, None, None))

    summaries: dict[str, Any] = {}
    failures: dict[str, Any] = {}
    for target_id, kind, candidate_root, seal in targets:
        output_root = candidate_parent / target_id
        output_root.mkdir(parents=False, exist_ok=False)
        request_path = requests_root / f"{target_id}.json"
        context_digest = (
            str(seal["context_digest"])
            if seal is not None
            else str(load_json(proposal_run.context_root / "context.json")["context_digest"])
        )
        candidate = WorkerCandidate(
            candidate_id=target_id,
            kind=kind,  # type: ignore[arg-type]
            seal="/inputs/candidate/seal.json" if candidate_root else None,
            policy="/inputs/candidate/policy.py" if candidate_root else None,
            policy_digest=str(seal["policy_digest"]) if seal else None,
            context_digest=context_digest,
        )
        request = SymbolicWorkerRequestV1(
            request_id=generate_id("worker"),
            operation="evaluate",
            candidate=candidate,
            variant=WorkerVariant(
                variant_id=proposal_run.binding.variant_id,
                variant_manifest=f"/inputs/task/variants/{proposal_run.binding.variant_id}/variant.json",
                resolved_runner=f"/inputs/task/variants/{proposal_run.binding.variant_id}/resolved_runner.yaml",
                expected_digests={
                    "variant_manifest": proposal_run.binding.variant_digest,
                    "resolved_runner": proposal_run.binding.resolved_runner_digest,
                    "framework": proposal_run.binding.framework_digest,
                    "environment": proposal_run.binding.environment_id,
                },
            ),
            evaluation=WorkerEvaluation(
                evaluation_id=evaluation_id,
                episodes=config.episodes,
                num_envs=config.num_envs,
                horizon=config.horizon,
                discount=config.discount,
                reward_schedule_step=config.reward_schedule_step,
                reset_seeds=config.resolved_reset_seeds(),
                policy_seeds=config.resolved_policy_seeds(),
                primary_score={"stream": config.primary_stream, "reducer": config.primary_reducer},
                excluded_reward_terms=config.excluded_reward_terms,
                success_threshold=config.success_threshold,
                retain_trajectories=config.retain_trajectories,
                sampled_trajectory_count=config.sampled_trajectory_count,
            ),
            outputs=WorkerOutputs(
                result="/outputs/result.json",
                events="/outputs/events.jsonl",
                artifacts="/outputs/artifacts",
            ),
        )
        atomic_write_json(request_path, request.to_dict())
        mounts = [
            SandboxMount("worker_request", str(request_path), "/inputs/worker_request.json", "ro", digest_path(request_path)),
            SandboxMount("task_inputs", str(task_inputs), "/inputs/task", "ro", digest_path(task_inputs)),
            SandboxMount("result_staging", str(output_root), "/outputs", "rw"),
        ]
        if candidate_root is not None:
            mounts.append(
                SandboxMount(
                    "sealed_candidate",
                    str(candidate_root),
                    "/inputs/candidate",
                    "ro",
                    digest_path(candidate_root),
                )
            )
        spec = SandboxLaunchSpecV1(
            launch_id=generate_id("evaluate"),
            profile="policy_evaluate",
            argv=(
                "/runtime/bin/python",
                "-m",
                "biomarl.train.symbolic_proposals.worker",
                "--request",
                "/inputs/worker_request.json",
            ),
            working_directory="/outputs",
            mounts=tuple(mounts),
            environment=SandboxEnvironment(
                inherit=(),
                set={
                    "HOME": "/scratch/home",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONUNBUFFERED": "1",
                },
                secret_refs=(),
            ),
            network="none",
            resources=SandboxResources(
                wall_timeout_seconds=config.wall_timeout_seconds,
                cpu_count=4.0,
                memory_bytes=8 * 1024**3,
                pids=64,
                tmpfs_bytes=1024**3,
            ),
            capture=SandboxCapture(),
        )
        validate_launch_spec(spec, proposal_run_root=proposal_run.root)
        try:
            process = sandbox_backend.launch(spec)
        except Exception as exc:
            shutil.copy2(request_path, output_root / "worker_request.json")
            failure = {
                "classification": "sandbox_launch_failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures[target_id] = failure
            atomic_write_json(
                output_root / "launch.json",
                {"spec": spec.portable_dict(), **failure},
            )
            continue
        shutil.copy2(request_path, output_root / "worker_request.json")
        atomic_write_json(
            output_root / "launch.json",
            {"spec": spec.portable_dict(), "process": process.to_dict()},
        )
        result_path = output_root / "result.json"
        output_paths = list(output_root.rglob("*"))
        output_size = sum(
            path.stat().st_size
            for path in output_paths
            if path.is_file() and not path.is_symlink()
        )
        if any(path.is_symlink() for path in output_paths):
            failures[target_id] = {
                "classification": "untrusted_worker_result",
                "error": "worker output contains a symlink",
            }
            continue
        if output_size > spec.resources.output_bytes:
            failures[target_id] = {
                "classification": "output_limit_exceeded",
                "bytes": output_size,
                "limit": spec.resources.output_bytes,
            }
            continue
        if (
            process.classification != "completed"
            or process.exit_code != 0
            or not result_path.is_file()
        ):
            failures[target_id] = {
                "classification": process.classification,
                "exit_code": process.exit_code,
                "stderr": process.stderr,
            }
            continue
        try:
            result = SymbolicWorkerResultV1.from_dict(load_json(result_path))
            _verify_evaluation_worker_result(
                result,
                request=request,
                request_path=request_path,
                output_root=output_root,
            )
        except Exception as exc:
            failures[target_id] = {
                "classification": "untrusted_worker_result",
                "error": f"{type(exc).__name__}: {exc}",
            }
            continue
        if result.status != "completed" or result.evaluation is None:
            failures[target_id] = result.to_dict()
            continue
        summaries[target_id] = result.evaluation["summary"]

    comparison = {
        "schema_version": 1,
        "evaluation_id": evaluation_id,
        "primary_score": {"stream": config.primary_stream, "reducer": config.primary_reducer,
                          "excluded_reward_terms": list(config.excluded_reward_terms)},
        "execution": {
            "backend": sandbox_backend.name,
            "isolation": sandbox_backend.isolation,
        },
        "paired_reset_seeds": list(config.resolved_reset_seeds()),
        "candidates": summaries,
        "failures": failures,
        "ranking": sorted(
            (
                {
                    "candidate_id": candidate_id,
                    "mean": float(summary["primary_statistics"]["mean"]),
                }
                for candidate_id, summary in summaries.items()
            ),
            key=lambda item: item["mean"],
            reverse=True,
        ),
        "no_model_callback": True,
    }
    atomic_write_json(staging_root / "comparison.json", comparison)
    publish_staging(staging_root, final_root)
    return EvaluationPublication(evaluation_id=evaluation_id, root=final_root, comparison=comparison)


__all__ = [
    "EvaluationPublication",
    "RuntimePolicyValidationError",
    "evaluate_policy_in_process",
    "evaluate_sealed_proposals",
]
