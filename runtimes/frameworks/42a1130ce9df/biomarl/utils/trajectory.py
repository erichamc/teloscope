# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Utilities for collecting and replaying BioMARL trajectories.

This module centralizes the helpers that were previously sprinkled across
unit tests so that rollouts can be reused for rendering and summary plots.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax.errors import ScopeParamShapeError

from biomarl.agents.policies.biopolicy import (
    PARAM_DTYPE,
    POLICY_DTYPE,
    GenericPolicy,
    _bernoulli_entropy_from_logits,
    _bernoulli_logp_sum,
    _dirichlet_alpha,
    _dirichlet_entropy,
    _dirichlet_log_prob,
    _dirichlet_sample,
    _normal_logp_sum,
    _sample_logistic_normal,
    _sample_tanh_normal,
)
from biomarl.agents.policies.packer import pack_actions
from biomarl.agents.policies.rollout import (
    build_batched_policy_sampler,
    build_rollout_ops,
    execute_batched_policy_step,
)
from biomarl.config.schemas import ExperimentCfg
from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.registry import RewardRegistry
from biomarl.utils.biophysics import biophysical_analysis_metadata_from_env
from biomarl.viz.renderer import FrameSpec, RenderConfig, TrajectoryRenderer

ArrayLike = Union[np.ndarray, "jax.Array", "jax.numpy.ndarray"]  # type: ignore[name-defined]
PolicyCtor = Callable[[BioMAREnv, str], Any]
PolicyParams = Mapping[str, Any]

__all__ = [
    "TrajectoryRewards",
    "TrajectorySnapshot",
    "Trajectory",
    "load_experiment_cfg",
    "build_frame_spec",
    "collect_snapshot",
    "save_trajectory",
    "load_trajectory",
    "run_trajectory",
]


@dataclass
class TrajectoryRewards:
    """Reward bookkeeping for a single trajectory snapshot."""

    per_type: Mapping[str, float]
    total: Optional[float] = None
    alive_counts: Optional[Mapping[str, float]] = None


@dataclass
class TrajectorySnapshot:
    """Container describing one environment snapshot used for plotting/rendering."""

    populations: Mapping[str, Mapping[str, np.ndarray]]
    biochem: Mapping[str, Mapping[str, np.ndarray]]
    fields: Optional[np.ndarray] = None
    rewards: Optional[TrajectoryRewards] = None


@dataclass
class Trajectory:
    """Trajectory rollout consisting of ordered snapshots and (optional) actions."""

    snapshots: List[TrajectorySnapshot]
    actions: List[Mapping[str, np.ndarray]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def populations(self) -> List[Mapping[str, Mapping[str, np.ndarray]]]:
        return [snap.populations for snap in self.snapshots]

    @property
    def biochem(self) -> List[Mapping[str, Mapping[str, np.ndarray]]]:
        return [snap.biochem for snap in self.snapshots]

    @property
    def fields(self) -> List[Optional[np.ndarray]]:
        return [snap.fields for snap in self.snapshots]

    @property
    def reward_records(self) -> List[Optional[Mapping[str, float]]]:
        return [snap.rewards.per_type if snap.rewards is not None else None for snap in self.snapshots]

    def summary_inputs(self) -> Tuple[List[Mapping[str, Mapping[str, np.ndarray]]],
                                      List[Mapping[str, Mapping[str, np.ndarray]]],
                                      List[Optional[np.ndarray]]]:
        """Return sequences compatible with `TrajectoryRenderer` and summary plots."""
        return self.populations, self.biochem, self.fields


_TRAJECTORY_ARCHIVE_FORMAT = "biomarl.trajectory"
_TRAJECTORY_ARCHIVE_VERSION = 1
_TRAJECTORY_ARCHIVE_KEY = "trajectory"


def _sanitize_rewards(rewards: TrajectoryRewards) -> TrajectoryRewards:
    per_type = {k: float(v) for k, v in rewards.per_type.items()}
    total = None if rewards.total is None else float(rewards.total)
    alive_counts = (
        None
        if rewards.alive_counts is None
        else {k: float(v) for k, v in rewards.alive_counts.items()}
    )
    return TrajectoryRewards(per_type=per_type, total=total, alive_counts=alive_counts)


def _sanitize_snapshot(snapshot: TrajectorySnapshot) -> TrajectorySnapshot:
    populations = {
        t: {k: _to_numpy(v) for k, v in pop_data.items()}
        for t, pop_data in snapshot.populations.items()
    }
    biochem = {
        t: {k: _to_numpy(v) for k, v in chem_data.items()}
        for t, chem_data in snapshot.biochem.items()
    }
    fields = _to_numpy(snapshot.fields) if snapshot.fields is not None else None
    rewards = None if snapshot.rewards is None else _sanitize_rewards(snapshot.rewards)
    return TrajectorySnapshot(populations=populations, biochem=biochem, fields=fields, rewards=rewards)


def _sanitize_actions(action_history: Sequence[Mapping[str, ArrayLike]]) -> List[Dict[str, np.ndarray]]:
    sanitized: List[Dict[str, np.ndarray]] = []
    for step in action_history:
        sanitized.append({agent_type: _to_numpy(arr) for agent_type, arr in step.items()})
    return sanitized


def _sanitize_trajectory(trajectory: Trajectory) -> Trajectory:
    snapshots = [_sanitize_snapshot(snapshot) for snapshot in trajectory.snapshots]
    actions = _sanitize_actions(trajectory.actions)
    metadata = copy.deepcopy(trajectory.metadata)
    return Trajectory(snapshots=snapshots, actions=actions, metadata=metadata)



def save_trajectory(trajectory: Trajectory, path: Union[str, Path]) -> None:
    """Serialise a trajectory to disk using a pickle-backed archive."""
    archive_path = Path(path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": _TRAJECTORY_ARCHIVE_FORMAT,
        "version": _TRAJECTORY_ARCHIVE_VERSION,
        _TRAJECTORY_ARCHIVE_KEY: _sanitize_trajectory(trajectory),
    }
    with archive_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_trajectory(path: Union[str, Path]) -> Trajectory:
    """Load a previously saved trajectory archive from disk."""
    archive_path = Path(path)
    with archive_path.open("rb") as handle:
        payload = pickle.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Invalid trajectory archive: expected dict payload")

    if payload.get("format") != _TRAJECTORY_ARCHIVE_FORMAT:
        raise ValueError("Invalid trajectory archive: unexpected format identifier")

    version = payload.get("version")
    if version != _TRAJECTORY_ARCHIVE_VERSION:
        raise ValueError(
            f"Unsupported trajectory archive version: {version!r}"
        )

    stored = payload.get(_TRAJECTORY_ARCHIVE_KEY)
    if not isinstance(stored, Trajectory):
        raise ValueError("Invalid trajectory archive: missing trajectory data")

    return _sanitize_trajectory(stored)


def load_experiment_cfg(
    path: Union[str, Path],
    *,
    reward_registry: Optional[RewardRegistry] = None,
) -> ExperimentCfg:
    """Load and validate an experiment configuration from YAML.

    Parameters
    ----------
    path:
        Filesystem path to the YAML experiment configuration.
    """
    return load_experiment(path, reward_registry=reward_registry).config


def build_frame_spec(env: BioMAREnv, exp: ExperimentCfg) -> FrameSpec:
    """Construct a renderer frame specification matching the environment layout."""
    receptor_channels = {
        t: tuple(exp.types[t].biochem.receptors) for t in env.types if t in exp.types
    }
    surface_channels = {
        t: tuple(exp.types[t].biochem.surface) for t in env.types if t in exp.types
    }
    surface_production_channels: Dict[str, Tuple[str, ...]] = {}
    for t in env.types:
        if t not in exp.types:
            continue
        cfg_t = exp.types[t]
        produced = set(cfg_t.actions.surface_prod_channels)
        produced.update(cfg_t.static_actions.surface_prod.keys())
        surface_production_channels[t] = tuple(
            name for name in cfg_t.biochem.surface if name in produced
        )
    body_radii = {
        t: float(getattr(env.type_static[t], "cell_radius", 0.0))
        for t in env.types
        if t in env.type_static
    }
    interaction_radii = {
        t: float(getattr(env.type_static[t], "cell_radius", 0.0)) + float(getattr(env, "_adhesion_pad", 0.0))
        for t in env.types
        if t in env.type_static
    }
    contact_radii = {
        t: interaction_radii[t]
        for t in env.types
        if t in env.type_static
    }
    return FrameSpec(
        world_size=env.world_static.size,
        dim=env.world_static.dim,
        field_names=env.world_static.field_names,
        agent_types=env.types,
        receptor_channels=receptor_channels,  # type: ignore[arg-type]
        surface_channels=surface_channels,  # type: ignore[arg-type]
        surface_production_channels=surface_production_channels,
        body_radii=body_radii,
        interaction_radii=interaction_radii,
        contact_radii=contact_radii,
        highlight_agent=None,
    )


def _to_numpy(value: ArrayLike) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        return np.asarray(value)
    except Exception:
        return np.array(value)


def collect_snapshot(
    env: BioMAREnv,
    state,
    *,
    rewards: Optional[Union[Mapping[str, float], TrajectoryRewards]] = None,
) -> TrajectorySnapshot:
    """Convert the current environment state into renderer-friendly numpy data."""
    populations: Dict[str, Dict[str, np.ndarray]] = {}
    biochem: Dict[str, Dict[str, np.ndarray]] = {}
    birth_parent = getattr(state, "birth_parent", {}) or {}
    differentiate_parent = getattr(state, "differentiate_parent", {}) or {}
    self_destruct = getattr(state, "self_destruct", {}) or {}
    prev_alive = getattr(state, "prev_alive", {}) or {}

    def _event_mask(event_map, type_name: str, count: int) -> np.ndarray:
        raw = event_map.get(type_name)
        if raw is None:
            return np.zeros((count,), dtype=bool)
        arr = _to_numpy(raw).astype(bool).reshape(-1)
        if arr.shape[0] == count:
            return arr
        out = np.zeros((count,), dtype=bool)
        take = min(count, arr.shape[0])
        out[:take] = arr[:take]
        return out

    for t in env.types:
        pop_state = state.pops[t]
        alive_arr = _to_numpy(pop_state.alive).astype(bool).reshape(-1)
        n_agents = int(alive_arr.shape[0])
        populations[t] = {
            "pos": _to_numpy(pop_state.pos),
            "vel": _to_numpy(pop_state.vel),
            "alive": alive_arr,
            "life_id": _to_numpy(pop_state.life_id),
            "clone_id": _to_numpy(pop_state.clone_id),
            "parent_id": _to_numpy(pop_state.parent_id),
            "division_elapsed": _to_numpy(pop_state.division_elapsed),
            "death_elapsed": _to_numpy(pop_state.death_elapsed),
            "birth_parent": _event_mask(birth_parent, t, n_agents),
            "differentiate_parent": _event_mask(differentiate_parent, t, n_agents),
            "self_destruct": _event_mask(self_destruct, t, n_agents),
            "prev_alive": _event_mask(prev_alive, t, n_agents),
        }
        mut = pop_state.mutation
        populations[t].update(
            {
                "mutation_surf_mask": _to_numpy(mut.surf_mask).astype(bool),
                "mutation_surf_val": _to_numpy(mut.surf_val),
                "mutation_sec_mask": _to_numpy(mut.sec_mask).astype(bool),
                "mutation_sec_val": _to_numpy(mut.sec_val),
                "mutation_rec_mask": _to_numpy(mut.rec_mask).astype(bool),
                "mutation_rec_val": _to_numpy(mut.rec_val),
                "mutation_tf_mask": _to_numpy(mut.tf_mask).astype(bool),
                "mutation_tf_val": _to_numpy(mut.tf_val),
                "mutation_obs_mask": _to_numpy(mut.obs_mask).astype(bool),
                "mutation_obs_val": _to_numpy(mut.obs_val),
                "mutation_lifecycle_mask": _to_numpy(mut.lifecycle_mask).astype(bool),
                "mutation_lifecycle_val": _to_numpy(mut.lifecycle_val),
                "policy_mutation_active": _to_numpy(mut.policy.active).astype(bool),
                "policy_mutation_seed": _to_numpy(mut.policy.seed),
                "policy_mutation_scale": _to_numpy(mut.policy.scale),
                "action_scale_surface_prod_mask": _to_numpy(mut.action_scale.surface_prod_mask).astype(bool),
                "action_scale_surface_prod_val": _to_numpy(mut.action_scale.surface_prod_val),
                "action_scale_surface_decay_mask": _to_numpy(mut.action_scale.surface_decay_mask).astype(bool),
                "action_scale_surface_decay_val": _to_numpy(mut.action_scale.surface_decay_val),
                "action_scale_secreted_prod_mask": _to_numpy(mut.action_scale.secreted_prod_mask).astype(bool),
                "action_scale_secreted_prod_val": _to_numpy(mut.action_scale.secreted_prod_val),
                "action_scale_secreted_decay_mask": _to_numpy(mut.action_scale.secreted_decay_mask).astype(bool),
                "action_scale_secreted_decay_val": _to_numpy(mut.action_scale.secreted_decay_val),
                "action_scale_secreted_release_mask": _to_numpy(mut.action_scale.secreted_release_mask).astype(bool),
                "action_scale_secreted_release_val": _to_numpy(mut.action_scale.secreted_release_val),
                "action_scale_receptor_prod_mask": _to_numpy(mut.action_scale.receptor_prod_mask).astype(bool),
                "action_scale_receptor_prod_val": _to_numpy(mut.action_scale.receptor_prod_val),
                "action_scale_receptor_decay_mask": _to_numpy(mut.action_scale.receptor_decay_mask).astype(bool),
                "action_scale_receptor_decay_val": _to_numpy(mut.action_scale.receptor_decay_val),
                "action_scale_field_endocytosis_mask": _to_numpy(mut.action_scale.field_endocytosis_mask).astype(bool),
                "action_scale_field_endocytosis_val": _to_numpy(mut.action_scale.field_endocytosis_val),
            }
        )
        bio = pop_state.biochem
        biochem[t] = {
            "surf": _to_numpy(bio.surf),
            "sec": _to_numpy(bio.sec),
            "rec": _to_numpy(bio.rec),
            "rec_act": _to_numpy(bio.rec_act),
            "tf": _to_numpy(bio.tf),
        }
    fields = _to_numpy(state.fields) if state.fields is not None else None
    reward_payload: Optional[TrajectoryRewards] = None
    if rewards is not None:
        if isinstance(rewards, TrajectoryRewards):
            reward_payload = rewards
        else:
            per_type = {t: float(rewards.get(t, 0.0)) for t in env.types}
            reward_payload = TrajectoryRewards(per_type=per_type, total=float(sum(per_type.values())))
    return TrajectorySnapshot(populations=populations, biochem=biochem, fields=fields, rewards=reward_payload)


def _aggregate_rewards_by_type(
    env: BioMAREnv,
    agent_rewards: Mapping[str, ArrayLike],
    alive_mask: Mapping[str, ArrayLike],
) -> TrajectoryRewards:
    """Aggregate rewards per type while tracking the alive counts used."""

    totals: Dict[str, float] = {t: 0.0 for t in env.types}
    counts: Dict[str, float] = {t: 0.0 for t in env.types}
    alive_arrays: Dict[str, np.ndarray] = {
        t: _to_numpy(alive_mask.get(t, np.zeros((0,), dtype=bool))).astype(bool)
        for t in env.types
    }

    for agent_name, value in agent_rewards.items():
        type_name, _, index_str = agent_name.partition(":")
        if type_name not in alive_arrays:
            continue
        alive = alive_arrays[type_name]
        try:
            idx = int(index_str)
        except ValueError:
            continue
        if idx < 0 or idx >= alive.shape[0]:
            continue
        if not alive[idx]:
            continue
        totals[type_name] = totals.get(type_name, 0.0) + float(np.asarray(value))
        counts[type_name] = counts.get(type_name, 0.0) + 1.0

    total_sum = float(sum(totals.values()))
    return TrajectoryRewards(per_type=totals, total=total_sum, alive_counts=counts)


def _sample_generic_policy_without_value(
    policy_module: GenericPolicy,
    variables: Mapping[str, Any],
    obs_vec: jnp.ndarray,
    tf: jnp.ndarray,
    rec_conc: jnp.ndarray,
    population_vec: Optional[jnp.ndarray],
    policy_mutation: Any,
    rng_key: jax.Array,
    deterministic_birth_death: bool,
) -> Tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]:
    def _sample_without_value(
        module,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        policy_mutation,
        rng,
        deterministic_birth_death,
    ):
        del population_vec
        obs_vec = obs_vec.astype(POLICY_DTYPE)
        tf = tf.astype(POLICY_DTYPE)
        rec_conc = rec_conc.astype(POLICY_DTYPE)
        key_rates, key_move, key_bd, key_endo, key_diff, key_tf_dt, key_tf_sigma = jax.random.split(rng, 7)
        latent, receptor_activations = module._actor_latent(
            obs_vec,
            tf,
            rec_conc,
            policy_mutation=policy_mutation,
        )
        mu_rates, log_std_rates, mu_endo, log_std_endo, bd_logits, diff_logits, mu_move, log_std_move = module._actor_heads(latent)
        mu_tf_dt, log_std_tf_dt, mu_tf_sigma, log_std_tf_sigma = module._tf_actor_heads(latent)

        components: Dict[str, jnp.ndarray] = {}
        logps = []
        entropies = []

        if module._rate_total > 0:
            rates, logp_rates, ent_rates = _sample_logistic_normal(
                mu_rates,
                log_std_rates,
                key_rates,
                module._rate_cap_vector,
            )
            logps.append(logp_rates)
            entropies.append(ent_rates)
            idx = 0
            for name, size in zip(module._rate_names, module._rate_sizes):
                components[name] = rates[..., idx:idx + size]
                idx += size

        if module._endo_dim > 0:
            endo, logp_endo, ent_endo = _sample_logistic_normal(
                mu_endo,
                log_std_endo,
                key_endo,
                module._endocytosis_cap,
            )
            components["field_endocytosis"] = endo
            logps.append(logp_endo)
            entropies.append(ent_endo)

        if module._tf_dt_dim > 0:
            tf_dt, logp_tf_dt, ent_tf_dt = _sample_tanh_normal(
                mu_tf_dt,
                log_std_tf_dt,
                key_tf_dt,
                module.tf_update_alpha,
            )
            components["tf_dt"] = tf_dt
            logps.append(logp_tf_dt)
            entropies.append(ent_tf_dt)

        if module._tf_sigma_dim > 0:
            tf_sigma, logp_tf_sigma, ent_tf_sigma = _sample_logistic_normal(
                mu_tf_sigma,
                log_std_tf_sigma,
                key_tf_sigma,
                module.tf_update_alpha,
            )
            components["tf_sigma"] = tf_sigma
            logps.append(logp_tf_sigma)
            entropies.append(ent_tf_sigma)

        if module._bd_total > 0:
            key_birth, key_die = jax.random.split(key_bd)
            idx = 0
            if module._has_birth:
                logits_birth = bd_logits[..., idx:idx + 1]
                probs_birth = jax.nn.sigmoid(jnp.asarray(logits_birth, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    sample_birth = (probs_birth >= 0.5).astype(POLICY_DTYPE)
                else:
                    sample_birth = jax.random.bernoulli(key_birth, p=probs_birth).astype(POLICY_DTYPE)
                components["p_birth"] = sample_birth
                logps.append(_bernoulli_logp_sum(sample_birth, logits_birth))
                entropies.append(_bernoulli_entropy_from_logits(logits_birth))
                idx += 1
            if module._has_die:
                logits_die = bd_logits[..., idx:idx + 1]
                probs_die = jax.nn.sigmoid(jnp.asarray(logits_die, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    sample_die = (probs_die >= 0.5).astype(POLICY_DTYPE)
                else:
                    sample_die = jax.random.bernoulli(key_die, p=probs_die).astype(POLICY_DTYPE)
                components["p_die"] = sample_die
                logps.append(_bernoulli_logp_sum(sample_die, logits_die))
                entropies.append(_bernoulli_entropy_from_logits(logits_die))

        if module._has_differentiate:
            alpha = _dirichlet_alpha(diff_logits)
            probs = _dirichlet_sample(alpha, key_diff)
            components["p_differentiate"] = probs
            logps.append(_dirichlet_log_prob(probs, alpha))
            entropies.append(_dirichlet_entropy(alpha))

        if module.move_dim > 0:
            log_std_move32 = jnp.clip(log_std_move, -10.0, 6.0)
            std_move = jnp.exp(log_std_move32).astype(POLICY_DTYPE)
            eps_move = jax.random.normal(key_move, mu_move.shape, dtype=POLICY_DTYPE)
            move = mu_move + std_move * eps_move
            components["vel"] = move
            logps.append(_normal_logp_sum(move, mu_move, log_std_move32))
            entropies.append(
                0.5 * (1.0 + jnp.log(2 * jnp.pi)) * module.move_dim + jnp.sum(log_std_move32, axis=-1)
            )

        packed_action = pack_actions(components, module.dims)
        total_logp = (
            jnp.sum(jnp.stack(logps, axis=-1), axis=-1)
            if logps
            else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)
        )
        entropy = (
            jnp.sum(jnp.stack(entropies, axis=-1), axis=-1)
            if entropies
            else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)
        )
        return packed_action, {
            "logp": total_logp.astype(PARAM_DTYPE),
            "entropy": entropy.astype(PARAM_DTYPE),
            "rec_act": receptor_activations,
        }

    return policy_module.apply(
        variables,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        policy_mutation,
        rng_key,
        deterministic_birth_death,
        method=_sample_without_value,
    )


def _build_policy_apply(policy_module, deterministic_birth_death: bool) -> Callable[[Any, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, Any, jax.Array], Tuple[jnp.ndarray, Mapping[str, jnp.ndarray]]]:
    def _call_policy(variables, obs_vec, tf, rec, pop_vec, policy_mutation, rng_key):
        try:
            return policy_module.apply(
                variables,
                obs_vec,
                tf,
                rec,
                population_vec=pop_vec,
                policy_mutation=policy_mutation,
                rng=rng_key,
                deterministic_birth_death=deterministic_birth_death,
            )
        except TypeError:
            try:
                return policy_module.apply(
                    variables,
                    obs_vec,
                    tf,
                    rec,
                    population_vec=pop_vec,
                    policy_mutation=policy_mutation,
                    rng=rng_key,
                )
            except TypeError:
                try:
                    return policy_module.apply(
                        variables,
                        obs_vec,
                        tf,
                        rec,
                        population_vec=pop_vec,
                        rng=rng_key,
                        deterministic_birth_death=deterministic_birth_death,
                    )
                except TypeError:
                    return policy_module.apply(
                        variables,
                        obs_vec,
                        tf,
                        rec,
                        population_vec=pop_vec,
                        rng=rng_key,
                    )

    def _apply(params, obs_vec, tf, rec, pop_vec, policy_mutation, rng_key):
        variables = {"params": params}
        try:
            act, _value, extras = _call_policy(
                variables,
                obs_vec,
                tf,
                rec,
                pop_vec,
                policy_mutation,
                rng_key,
            )
        except ScopeParamShapeError:
            if not isinstance(policy_module, GenericPolicy):
                raise
            act, extras = _sample_generic_policy_without_value(
                policy_module,
                variables,
                obs_vec,
                tf,
                rec,
                pop_vec,
                policy_mutation,
                rng_key,
                deterministic_birth_death,
            )
        return act, extras or {}
    return _apply


def run_trajectory(
    env: BioMAREnv,
    *,
    steps: int,
    policy_ctor: Optional[PolicyCtor] = None,
    policy_params: Optional[PolicyParams] = None,
    rng: Optional[Union[int, jax.Array]] = None,
    random_action_scale: float = 0.2,
    deterministic_birth_death: bool = False,
    actor_only_policy_eval: bool = False,
    record_rewards: bool = True,
    state_transform_fn: Optional[Callable[[Any], Any]] = None,
) -> Trajectory:
    """Roll out the environment for a fixed number of steps and collect snapshots.

    When `policy_params` are provided the callable returned by `policy_ctor` is
    used to produce actions; otherwise simple uniform random actions are applied.
    Set `actor_only_policy_eval=True` for policies whose saved critic input is
    intentionally wider than the actor-time inputs available to this replay.
    The returned trajectory always includes the initial state (prior to any
    actions) followed by one snapshot per simulated step.
    Set `deterministic_birth_death=True` to force birth/death outputs to use a 0.5 threshold
    instead of Bernoulli sampling.
    When provided, `state_transform_fn` is applied to the current state
    immediately before every action. It must be JAX-compatible and preserve
    the state pytree structure; callers can condition on `state.step_idx` for
    one-time causal interventions.
    """
    if steps < 0:
        raise ValueError("steps must be non-negative")

    if rng is None:
        key = jax.random.PRNGKey(0)
    elif isinstance(rng, int):
        key = jax.random.PRNGKey(rng)
    else:
        key = rng

    key, reset_key = jax.random.split(key)
    _obs_dict, state = env.reset(reset_key)
    exogenous_key = _to_numpy(state.exo_key)

    trajectories: List[TrajectorySnapshot] = [collect_snapshot(env, state)]
    action_history: List[Mapping[str, np.ndarray]] = []

    type_names = tuple(env.types)
    num_types = len(type_names)
    type_action_dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in type_names}
    type_static = getattr(env, "type_static", {})
    trainable_types = tuple(t for t in type_names if bool(type_static[t].trainable))
    policy_driven_types = tuple(
        t for t in type_names if (policy_params is not None and t in policy_params)
    )

    action_dims = {t: type_action_dims[t] for t in type_names}
    policy_samplers: Dict[str, Callable[..., Mapping[str, jnp.ndarray]]] = {}
    if policy_params is not None and policy_driven_types:
        if policy_ctor is None:
            raise ValueError("policy_ctor must be provided when policy_params are supplied")
        missing = [t for t in trainable_types if t not in policy_params]
        if missing:
            raise ValueError(f"Missing policy parameters for trainable types: {missing}")
        for t in policy_driven_types:
            policy_module = policy_ctor(env, t)
            if bool(type_static[t].has_policy_mutation) and policy_module.__class__.__name__.lower() != "genericpolicy":
                raise ValueError(
                    f"Type '{t}' enables perturbations.mutations.policy_mutation, "
                    f"but policy kind '{type(policy_module).__name__}' is not supported. Use GenericPolicy."
                )
            policy_samplers[t] = build_batched_policy_sampler(
                policy_module.apply,
                use_policy_mutation=bool(type_static[t].has_policy_mutation),
                deterministic_birth_death=deterministic_birth_death,
                actor_only_method=(
                    GenericPolicy.actor_sample
                    if actor_only_policy_eval
                    and isinstance(policy_module, GenericPolicy)
                    else None
                ),
            )

    def _random_step(carry, _):
        current_state, current_key = carry
        if state_transform_fn is not None:
            current_state = state_transform_fn(current_state)
        alive_mask = {t: current_state.pops[t].alive for t in type_names}
        split_keys = jax.random.split(current_key, num_types + 1)
        next_key = split_keys[0]
        per_type_keys = split_keys[1:]
        actions_pack: Dict[str, jnp.ndarray] = {}
        for idx, t in enumerate(type_names):
            ts = env.type_static[t]
            total_dim = type_action_dims[t]
            if total_dim == 0:
                actions_pack[t] = jnp.zeros((ts.N, 0), dtype=jnp.float32)
                continue
            actions_pack[t] = jax.random.uniform(
                per_type_keys[idx],
                (ts.N, total_dim),
                minval=-random_action_scale,
                maxval=random_action_scale,
            )
        next_state = env.step_core(current_state, actions_pack, None)
        return (next_state, next_key), (next_state, actions_pack, alive_mask)

    def _policy_step(carry, _):
        current_state_E, current_key = carry
        if state_transform_fn is not None:
            current_state_E = state_transform_fn(current_state_E)
        keys_split = jax.random.split(current_key, len(policy_driven_types) + 1)
        next_key = keys_split[0]
        step_out = execute_batched_policy_step(
            current_state_E,
            ops=rollout_ops,
            types_all=type_names,
            sampled_types=policy_driven_types,
            action_dims=action_dims,
            samplers=policy_samplers,
            params_by_type=policy_params,
            keys_by_type={
                t: keys_split[idx + 1][None, ...]
                for idx, t in enumerate(policy_driven_types)
            },
            dtype=jnp.float32,
        )
        alive_mask = {
            t: step_out["alive_now_all"][t]
            for t in type_names
        }
        return (step_out["next_state"], next_key), (
            step_out["next_state"],
            step_out["actions_pack"],
            alive_mask,
        )

    if steps > 0:
        step_fn = _policy_step if policy_params is not None else _random_step
        rollout_ops = (
            build_rollout_ops(env, all_types=type_names, sampled_types=policy_driven_types)
            if policy_params is not None
            else None
        )
        rollout = jax.jit(
            lambda carry_state, carry_key: jax.lax.scan(
                step_fn,
                (
                    jax.tree_util.tree_map(lambda arr: arr[None, ...], carry_state)
                    if policy_params is not None
                    else carry_state,
                    carry_key,
                ),
                None,
                length=steps,
            )
        )
        (state, key), (state_seq, actions_seq, alive_masks_seq) = rollout(state, key)

        state_seq = jax.device_get(state_seq)
        actions_seq = jax.device_get(actions_seq)
        alive_masks_seq = jax.device_get(alive_masks_seq)

        for idx in range(steps):
            if policy_params is not None:
                step_state = jax.tree_util.tree_map(lambda arr, i=idx: arr[i, 0], state_seq)
                alive_mask = {t: alive_masks_seq[t][idx, 0] for t in type_names}
                step_actions = {t: actions_seq[t][idx, 0] for t in type_names}
            else:
                step_state = jax.tree_util.tree_map(lambda arr, i=idx: arr[i], state_seq)
                alive_mask = {t: alive_masks_seq[t][idx] for t in type_names}
                step_actions = {t: actions_seq[t][idx] for t in type_names}
            alive_post = {t: _to_numpy(step_state.pops[t].alive) for t in type_names}

            reward_payload: Optional[TrajectoryRewards] = None
            if record_rewards:
                agent_rewards, _term_rewards = env._compute_rewards(step_state)  # type: ignore[arg-type]
                reward_payload = _aggregate_rewards_by_type(env, agent_rewards, alive_post)

            trajectories.append(collect_snapshot(env, step_state, rewards=reward_payload))
            action_history.append({t: _to_numpy(step_actions[t]) for t in type_names})

        if policy_params is not None:
            state = jax.tree_util.tree_map(lambda arr: arr[0], state)

    metadata = {
        "steps": steps,
        "used_policy": policy_params is not None,
        "recorded_rewards": record_rewards,
        "used_state_transform": state_transform_fn is not None,
        "exogenous_key": exogenous_key.tolist(),
        "time": {
            "step_duration": float(env.step_duration),
            "step_unit": str(env.step_unit),
        },
        "biophysics": biophysical_analysis_metadata_from_env(env),
        "geometry": {
            "cell_radius": {
                t: float(getattr(env.type_static[t], "cell_radius", 0.0))
                for t in env.types
            },
            "interaction_radius": {
                t: float(getattr(env.type_static[t], "cell_radius", 0.0)) + float(getattr(env, "_adhesion_pad", 0.0))
                for t in env.types
            },
            "adhesion_pad": float(getattr(env, "_adhesion_pad", 0.0)),
        },
    }
    return Trajectory(snapshots=trajectories, actions=action_history, metadata=metadata)

def render_movie(env: BioMAREnv, exp, steps: int, out_path: str, policy_params=None, policy_ctor=None, rng=None, fps=24,
                 deterministic_birth_death: bool = False):
    rollout = run_trajectory(
        env,
        steps=steps,
        policy_ctor=policy_ctor,
        policy_params=policy_params,
        rng=rng if rng is not None else 0,
        random_action_scale=0.0,
        deterministic_birth_death=deterministic_birth_death,
        record_rewards=False,
    )
    pops_list, bio_list, fields_list = rollout.summary_inputs()
    spec = build_frame_spec(env, exp)
    renderer = TrajectoryRenderer(
        spec,
        RenderConfig(
            width=int(spec.world_size[0]),
            backend="auto",
            preset="balanced",
        ),
    )
    frame_iter = renderer.iter_frames_from_trajectory(pops_list, bio_list, fields_list)
    renderer.write_movie_stream(frame_iter, out_path, fps=fps)
    
