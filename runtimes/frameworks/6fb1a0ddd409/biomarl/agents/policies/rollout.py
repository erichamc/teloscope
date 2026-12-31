# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp

from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.envs.core.action_scoring import sum_lifecycle_scores
from biomarl.agents.policies.packer import RATE_ORDER


@dataclass(frozen=True)
class RolloutOps:
    observe_pack_batched: Callable[[Any], Mapping[str, jnp.ndarray]]
    population_pack_with_field_means_batched: Optional[Callable[[Any], tuple[jnp.ndarray, jnp.ndarray]]]
    step_core_batched: Callable[[Any, Mapping[str, jnp.ndarray], Mapping[str, Mapping[str, jnp.ndarray]]], Any]
    step_core_with_lifecycle_scores_batched: Optional[
        Callable[
            [Any, Mapping[str, jnp.ndarray], Mapping[str, Mapping[str, jnp.ndarray]]],
            tuple[Any, Mapping[str, jnp.ndarray]],
        ]
    ]
    get_alive_all: Mapping[str, Callable[[Any], jnp.ndarray]]
    get_tf: Mapping[str, Callable[[Any], jnp.ndarray]]
    get_rec: Mapping[str, Callable[[Any], jnp.ndarray]]
    get_policy_mutation: Mapping[str, Callable[[Any], PolicyMutationState]]
    get_agent_critic_extras: Mapping[str, Callable[[Any], jnp.ndarray]]
    so2_steering_types: tuple[str, ...] = ()

    def observation_dtype(self, type_name, default):
        return jnp.float32 if type_name in self.so2_steering_types else default


def build_rollout_ops(
    env: Any,
    *,
    all_types: Optional[Sequence[str]] = None,
    sampled_types: Optional[Sequence[str]] = None,
    lifecycle_score_types: Optional[Sequence[str]] = None,
    agent_critic_feature_packers: Optional[
        Mapping[str, Callable[[Any], jnp.ndarray]]
    ] = None,
) -> RolloutOps:
    all_type_names = tuple(all_types or tuple(env.types))
    sampled_type_names = tuple(sampled_types or all_type_names)
    lifecycle_score_type_names = tuple(lifecycle_score_types or ())
    critic_feature_packers = dict(agent_critic_feature_packers or {})

    observe_pack_batched = jax.jit(jax.vmap(lambda s: env._observe_pack(s)))
    population_pack_with_field_means_batched = (
        jax.jit(jax.vmap(lambda s: env.population_pack_with_field_means(s)))
        if hasattr(env, "population_pack_with_field_means")
        else None
    )
    trusted_step = getattr(env, "step_core_trusted", env.step_core)
    step_core_batched = jax.jit(jax.vmap(lambda s, a, i: trusted_step(s, a, i)))
    if lifecycle_score_type_names:
        lifecycle_step = getattr(env, "step_core_trusted_with_lifecycle_scores")
        step_core_with_lifecycle_scores_batched = jax.jit(
            jax.vmap(
                lambda s, a, i: lifecycle_step(
                    s,
                    a,
                    i,
                    score_types=lifecycle_score_type_names,
                )
            )
        )
    else:
        step_core_with_lifecycle_scores_batched = None

    get_alive_all = {
        t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].alive))
        for t in all_type_names
    }
    get_tf = {
        t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].biochem.tf))
        for t in sampled_type_names
    }
    get_rec = {
        t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].biochem.rec))
        for t in sampled_type_names
    }
    get_policy_mutation = {
        t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].mutation.policy))
        for t in sampled_type_names
    }
    get_agent_critic_extras = {
        type_name: jax.jit(jax.vmap(packer))
        for type_name, packer in critic_feature_packers.items()
    }

    return RolloutOps(
        so2_steering_types=getattr(env, "so2_steering_types", ()),
        observe_pack_batched=observe_pack_batched,
        population_pack_with_field_means_batched=population_pack_with_field_means_batched,
        step_core_batched=step_core_batched,
        step_core_with_lifecycle_scores_batched=step_core_with_lifecycle_scores_batched,
        get_alive_all=get_alive_all,
        get_tf=get_tf,
        get_rec=get_rec,
        get_policy_mutation=get_policy_mutation,
        get_agent_critic_extras=get_agent_critic_extras,
    )


def build_static_action_score_mask(type_static: Any) -> jnp.ndarray:
    """Return the packed GenericPolicy coordinates controlled by the policy."""
    dims = type_static.action_dims
    parts = []
    static_specs = {
        "surf_prod": ("static_surf_prod_mask", "surf_prod_idx"),
        "surf_decay": ("static_surf_decay_mask", "surf_decay_idx"),
        "sec_prod": ("static_sec_prod_mask", "sec_prod_idx"),
        "sec_decay": ("static_sec_decay_mask", "sec_decay_idx"),
        "sec_release": ("static_sec_release_mask", "sec_release_idx"),
        "rec_prod": ("static_rec_prod_mask", "rec_prod_idx"),
        "rec_decay": ("static_rec_decay_mask", "rec_decay_idx"),
    }
    for name in RATE_ORDER:
        width = int(dims.get(name, 0))
        if width <= 0:
            continue
        if name in static_specs:
            mask_name, idx_name = static_specs[name]
            overridden_full = jnp.asarray(getattr(type_static, mask_name), dtype=jnp.bool_)
            channel_idx = jnp.asarray(getattr(type_static, idx_name), dtype=jnp.int32)
            overridden = overridden_full[channel_idx]
        elif name == "field_endocytosis":
            overridden = jnp.asarray(
                type_static.static_field_endocytosis_mask,
                dtype=jnp.bool_,
            )
        else:
            overridden = jnp.zeros((width,), dtype=jnp.bool_)
        if overridden.shape != (width,):
            raise ValueError(
                f"Static score mask for {name!r} has shape {overridden.shape}, "
                f"expected {(width,)}."
            )
        parts.append(~overridden)

    for name in ("p_birth", "p_differentiate", "p_die"):
        width = int(dims.get(name, 0))
        if width <= 0:
            continue
        active = not (
            name == "p_differentiate"
            and bool(type_static.static_differentiate_mask)
        )
        parts.append(jnp.full((width,), active, dtype=jnp.bool_))

    move_width = int(dims.get("vel", 0))
    if move_width > 0:
        parts.append(
            jnp.full(
                (move_width,),
                float(type_static.random_move_scale) <= 0.0,
                dtype=jnp.bool_,
            )
        )

    if not parts:
        return jnp.zeros((0,), dtype=jnp.bool_)
    result = jnp.concatenate(parts, axis=0)
    expected = int(sum(dims.values()))
    if result.shape != (expected,):
        raise ValueError(
            f"Packed static score mask has shape {result.shape}, expected {(expected,)}."
        )
    return result


def mask_alive_value(arr: jnp.ndarray, alive_mask: jnp.ndarray) -> jnp.ndarray:
    mask = alive_mask
    while mask.ndim < arr.ndim:
        mask = mask[..., None]
    if arr.dtype == jnp.bool_:
        return jnp.logical_and(arr, mask)
    return jnp.where(mask, arr, jnp.zeros_like(arr))


def mask_alive_tree(tree: Any, alive_mask: jnp.ndarray) -> Any:
    def _mask_leaf(leaf: Any) -> Any:
        if isinstance(leaf, (jax.Array, jnp.ndarray)):
            return mask_alive_value(jnp.asarray(leaf), alive_mask)
        return leaf

    return jax.tree_util.tree_map(_mask_leaf, tree)


def normalize_policy_mutation_state(
    policy_mutation: PolicyMutationState,
    *,
    dtype: jnp.dtype,
) -> PolicyMutationState:
    return policy_mutation.replace(
        active=policy_mutation.active.astype(jnp.bool_),
        seed=policy_mutation.seed.astype(jnp.int32),
        scale=policy_mutation.scale.astype(dtype),
    )


def mask_policy_mutation_state(
    policy_mutation: PolicyMutationState,
    alive_mask: jnp.ndarray,
) -> PolicyMutationState:
    return policy_mutation.replace(
        active=jnp.logical_and(alive_mask, policy_mutation.active),
        seed=jnp.where(alive_mask, policy_mutation.seed, jnp.zeros_like(policy_mutation.seed)),
        scale=jnp.where(alive_mask, policy_mutation.scale, jnp.zeros_like(policy_mutation.scale)),
    )


def broadcast_population_pack(pop_vec_env: jnp.ndarray, obs: jnp.ndarray) -> jnp.ndarray:
    if pop_vec_env.ndim != 2:
        raise ValueError(f"Expected env population pack with rank 2, got shape {pop_vec_env.shape}.")
    return jnp.broadcast_to(
        pop_vec_env[:, None, :],
        (pop_vec_env.shape[0], obs.shape[1], pop_vec_env.shape[-1]),
    )


def build_batched_policy_sampler(
    policy_apply: Callable[..., Any],
    *,
    use_policy_mutation: bool,
    deterministic_birth_death: bool,
    use_action_scoring: bool = False,
    action_score_mask: Optional[jnp.ndarray] = None,
    actor_only_method: Optional[Callable[..., Any]] = None,
    actor_critic_method: Optional[Callable[..., Any]] = None,
    use_agent_critic_compact_input: bool = False,
    use_individual_critic_compact_input: bool = False,
    use_agent_global_critic_compact_input: Optional[bool] = None,
    include_agent_global_value: Optional[bool] = None,
) -> Callable[
    [Any, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, PolicyMutationState, jax.Array],
    Mapping[str, jnp.ndarray],
]:
    compact_global_input = (
        use_agent_critic_compact_input
        if use_agent_global_critic_compact_input is None
        else bool(use_agent_global_critic_compact_input)
    )
    emit_agent_global_value = (
        actor_critic_method is not None
        if include_agent_global_value is None
        else bool(include_agent_global_value)
    )

    def _sample(
        params: Any,
        obs_E: jnp.ndarray,
        tf_E: jnp.ndarray,
        rec_E: jnp.ndarray,
        pop_vec_E: jnp.ndarray,
        policy_mutation_E: PolicyMutationState,
        keys_E: jax.Array,
        critic_extras_E: Optional[jnp.ndarray] = None,
        time_to_go_E: Optional[jnp.ndarray] = None,
        critic_alive_E: Optional[jnp.ndarray] = None,
    ) -> Mapping[str, jnp.ndarray]:
        def _per_env(
            key: jax.Array,
            obs_vec: jnp.ndarray,
            tf: jnp.ndarray,
            rec: jnp.ndarray,
            pop_vec: jnp.ndarray,
            policy_mutation: PolicyMutationState,
            critic_extras: Optional[jnp.ndarray] = None,
            time_to_go: Optional[jnp.ndarray] = None,
            critic_alive: Optional[jnp.ndarray] = None,
        ) -> Mapping[str, jnp.ndarray]:
            base_kwargs = {
                "population_vec": pop_vec,
                "rng": key,
            }
            if use_action_scoring:
                base_kwargs["action_score_mask"] = action_score_mask
            if use_agent_critic_compact_input:
                if (
                    critic_extras is None
                    or time_to_go is None
                    or critic_alive is None
                ):
                    raise ValueError(
                        "Compact MAPPO critic sampling requires "
                        "critic_extras, time_to_go, and critic_alive."
                    )
                base_kwargs["critic_extras"] = critic_extras
                base_kwargs["time_to_go"] = time_to_go
                base_kwargs["critic_alive"] = critic_alive
                base_kwargs["individual_critic_compact"] = bool(
                    use_individual_critic_compact_input
                )
                base_kwargs["global_critic_compact"] = compact_global_input

            def _try_call(include_policy_mutation: bool, include_birth_death: bool):
                kwargs = dict(base_kwargs)
                if include_policy_mutation:
                    kwargs["policy_mutation"] = policy_mutation
                if include_birth_death:
                    kwargs["deterministic_birth_death"] = deterministic_birth_death
                if actor_only_method is not None:
                    kwargs["method"] = actor_only_method
                elif actor_critic_method is not None:
                    kwargs["method"] = actor_critic_method
                return policy_apply({"params": params}, obs_vec, tf, rec, **kwargs)

            try:
                result = _try_call(use_policy_mutation, True)
            except TypeError:
                try:
                    result = _try_call(use_policy_mutation, False)
                except TypeError:
                    if use_policy_mutation:
                        try:
                            result = _try_call(False, True)
                        except TypeError:
                            result = _try_call(False, False)
                    else:
                        raise
            if actor_only_method is None:
                act, value, outs = result
            else:
                act, outs = result
                value = jnp.zeros((obs_vec.shape[0],), dtype=obs_vec.dtype)
            outs = outs or {}
            values = jnp.asarray(value)
            logp = jnp.asarray(outs.get("logp", jnp.zeros_like(values, dtype=values.dtype)))
            entropy = jnp.asarray(outs.get("entropy", jnp.zeros_like(values, dtype=values.dtype)))
            tf_next = jnp.asarray(outs.get("tf_next", tf))
            rec_act = jnp.asarray(outs.get("rec_act", jnp.zeros_like(rec)))
            result = {
                "actions": jnp.asarray(act),
                "values": values,
                "logp": logp,
                "entropy": entropy,
                "tf_next": tf_next,
                "rec_act": rec_act,
            }
            if emit_agent_global_value:
                result["global_values"] = jnp.asarray(outs["global_value"])
            if use_action_scoring:
                result["non_lifecycle_logp"] = jnp.asarray(
                    outs.get(
                        "non_lifecycle_logp",
                        jnp.zeros_like(values, dtype=values.dtype),
                    )
                )
                result["non_lifecycle_entropy"] = jnp.asarray(
                    outs.get(
                        "non_lifecycle_entropy",
                        jnp.zeros_like(values, dtype=values.dtype),
                    )
                )
                for score_name in (
                    "birth_logp",
                    "differentiate_logp",
                    "death_logp",
                    "birth_entropy",
                    "differentiate_entropy",
                    "death_entropy",
                ):
                    result[score_name] = jnp.asarray(
                        outs.get(
                            score_name,
                            jnp.zeros_like(values, dtype=values.dtype),
                        )
                    )
            return result

        if use_agent_critic_compact_input:
            if (
                critic_extras_E is None
                or time_to_go_E is None
                or critic_alive_E is None
            ):
                raise ValueError(
                    "Compact MAPPO critic sampling requires "
                    "critic_extras, time_to_go, and critic_alive."
                )
            return jax.vmap(
                _per_env,
                in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0),
            )(
                keys_E,
                obs_E,
                tf_E,
                rec_E,
                pop_vec_E,
                policy_mutation_E,
                critic_extras_E,
                time_to_go_E,
                critic_alive_E,
            )
        return jax.vmap(_per_env, in_axes=(0, 0, 0, 0, 0, 0))(
            keys_E,
            obs_E,
            tf_E,
            rec_E,
            pop_vec_E,
            policy_mutation_E,
        )

    return jax.jit(_sample, donate_argnums=(1, 2, 3))


def build_batched_actor_sampler(
    policy_apply: Callable[..., Any],
    actor_method: Callable[..., Any],
    *,
    use_policy_mutation: bool,
    deterministic_birth_death: bool,
    use_action_scoring: bool = False,
    action_score_mask: Optional[jnp.ndarray] = None,
) -> Callable[..., Mapping[str, jnp.ndarray]]:
    """Build the rollout sampler while provably skipping the policy value head."""
    return build_batched_policy_sampler(
        policy_apply,
        use_policy_mutation=use_policy_mutation,
        deterministic_birth_death=deterministic_birth_death,
        use_action_scoring=use_action_scoring,
        action_score_mask=action_score_mask,
        actor_only_method=actor_method,
    )


def build_batched_mappo_critic(
    policy_apply: Callable[..., Any],
    critic_method: Callable[..., Any],
    *,
    use_policy_mutation: bool,
    use_agent_critic_compact_input: bool = False,
    use_individual_critic_compact_input: bool = False,
    use_agent_global_critic_compact_input: Optional[bool] = None,
) -> Callable[
    [
        Any,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        PolicyMutationState,
    ],
    tuple[jnp.ndarray, jnp.ndarray],
]:
    """Build a batched dual-value evaluator that never executes the actor.

    The returned callable preserves the existing ``[E,N,...]`` rollout shape
    and is instantiated for MAPPO's life-recursive global-credit mode or a
    compact individual critic.
    """

    compact_global_input = (
        use_agent_critic_compact_input
        if use_agent_global_critic_compact_input is None
        else bool(use_agent_global_critic_compact_input)
    )

    def _critic(
        params: Any,
        obs_E: jnp.ndarray,
        tf_E: jnp.ndarray,
        rec_E: jnp.ndarray,
        pop_vec_E: jnp.ndarray,
        policy_mutation_E: PolicyMutationState,
        critic_extras_E: Optional[jnp.ndarray] = None,
        time_to_go_E: Optional[jnp.ndarray] = None,
        critic_alive_E: Optional[jnp.ndarray] = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        def _per_env(
            obs_vec: jnp.ndarray,
            tf: jnp.ndarray,
            rec: jnp.ndarray,
            pop_vec: jnp.ndarray,
            policy_mutation: PolicyMutationState,
            critic_extras: Optional[jnp.ndarray] = None,
            time_to_go: Optional[jnp.ndarray] = None,
            critic_alive: Optional[jnp.ndarray] = None,
        ) -> tuple[jnp.ndarray, jnp.ndarray]:
            kwargs = {
                "population_vec": pop_vec,
                "method": critic_method,
            }
            if use_policy_mutation:
                kwargs["policy_mutation"] = policy_mutation
            if use_agent_critic_compact_input:
                if (
                    critic_extras is None
                    or time_to_go is None
                    or critic_alive is None
                ):
                    raise ValueError(
                        "Compact MAPPO bootstrap requires critic_extras, "
                        "time_to_go, and critic_alive."
                    )
                kwargs["critic_extras"] = critic_extras
                kwargs["time_to_go"] = time_to_go
                kwargs["critic_alive"] = critic_alive
                kwargs["individual_critic_compact"] = bool(
                    use_individual_critic_compact_input
                )
                kwargs["global_critic_compact"] = compact_global_input
            individual_value, global_value = policy_apply(
                {"params": params},
                obs_vec,
                tf,
                rec,
                **kwargs,
            )
            return jnp.asarray(individual_value), jnp.asarray(global_value)

        if use_agent_critic_compact_input:
            if (
                critic_extras_E is None
                or time_to_go_E is None
                or critic_alive_E is None
            ):
                raise ValueError(
                    "Compact MAPPO bootstrap requires critic_extras, "
                    "time_to_go, and critic_alive."
                )
            return jax.vmap(
                _per_env,
                in_axes=(0, 0, 0, 0, 0, 0, 0, 0),
            )(
                obs_E,
                tf_E,
                rec_E,
                pop_vec_E,
                policy_mutation_E,
                critic_extras_E,
                time_to_go_E,
                critic_alive_E,
            )
        return jax.vmap(_per_env, in_axes=(0, 0, 0, 0, 0))(
            obs_E,
            tf_E,
            rec_E,
            pop_vec_E,
            policy_mutation_E,
        )

    return jax.jit(_critic)


def execute_batched_policy_step(
    env_state: Any,
    *,
    ops: RolloutOps,
    types_all: Sequence[str],
    sampled_types: Sequence[str],
    action_dims: Mapping[str, int],
    samplers: Mapping[str, Callable[..., Mapping[str, Any]]],
    params_by_type: Mapping[str, Any],
    keys_by_type: Mapping[str, jax.Array],
    dtype: jnp.dtype,
    action_scoring_types: Sequence[str] = (),
    lifecycle_score_types: Sequence[str] = (),
    default_lifecycle_score_bits: Optional[Mapping[str, int]] = None,
    agent_critic_time_to_go: Optional[jnp.ndarray] = None,
    obs_pack: Optional[Mapping[str, jnp.ndarray]] = None,
) -> Mapping[str, Any]:
    all_type_names = tuple(types_all)
    sampled_type_names = tuple(sampled_types)
    action_scoring_type_set = frozenset(action_scoring_types)
    lifecycle_score_type_set = frozenset(lifecycle_score_types)
    default_lifecycle_score_bits = default_lifecycle_score_bits or {}

    if obs_pack is None:
        obs_pack = ops.observe_pack_batched(env_state)
    alive_now_all = {t: ops.get_alive_all[t](env_state) for t in all_type_names}

    if all_type_names:
        batch_size = int(obs_pack[all_type_names[0]].shape[0])
    else:
        batch_size = 1

    if ops.population_pack_with_field_means_batched is not None:
        pop_vec_env_raw, field_means_env = ops.population_pack_with_field_means_batched(env_state)
        pop_vec_env = pop_vec_env_raw.astype(dtype)
        field_means_env = field_means_env.astype(jnp.float32)
    else:
        pop_vec_env = jnp.zeros((batch_size, 1), dtype=dtype)
        field_means_env = jnp.zeros((batch_size, 0), dtype=jnp.float32)

    actions_pack: Dict[str, jnp.ndarray] = {}
    internal_pack: Dict[str, Dict[str, jnp.ndarray]] = {}
    sampled: Dict[str, Dict[str, Any]] = {}

    for type_name in sampled_type_names:
        obs = obs_pack[type_name].astype(ops.observation_dtype(type_name, dtype))
        tf = ops.get_tf[type_name](env_state).astype(dtype)
        rec = ops.get_rec[type_name](env_state).astype(dtype)
        policy_mutation = normalize_policy_mutation_state(
            ops.get_policy_mutation[type_name](env_state),
            dtype=dtype,
        )
        pop = broadcast_population_pack(pop_vec_env, obs)
        alive_mask = alive_now_all[type_name]
        critic_extras = None
        time_to_go = None
        if type_name in ops.get_agent_critic_extras:
            if agent_critic_time_to_go is None:
                raise ValueError(
                    "Compact MAPPO critic rollout requires normalized "
                    "time-to-go."
                )
            critic_extras = mask_alive_value(
                ops.get_agent_critic_extras[type_name](env_state).astype(dtype),
                alive_mask,
            )
            time_scalar = jnp.asarray(agent_critic_time_to_go, dtype=dtype)
            if time_scalar.ndim == 0:
                time_to_go = jnp.broadcast_to(
                    time_scalar,
                    alive_mask.shape + (1,),
                )
            elif time_scalar.shape == alive_mask.shape:
                time_to_go = time_scalar[..., None]
            elif time_scalar.shape == alive_mask.shape + (1,):
                time_to_go = time_scalar
            else:
                raise ValueError(
                    "agent_critic_time_to_go must be scalar or aligned with "
                    f"alive shape {alive_mask.shape}; got {time_scalar.shape}."
                )
            time_to_go = mask_alive_value(time_to_go, alive_mask)
            sample_out = samplers[type_name](
                params_by_type[type_name],
                obs,
                tf,
                rec,
                pop,
                policy_mutation,
                keys_by_type[type_name],
                critic_extras,
                time_to_go,
                alive_mask,
            )
        else:
            sample_out = samplers[type_name](
                params_by_type[type_name],
                obs,
                tf,
                rec,
                pop,
                policy_mutation,
                keys_by_type[type_name],
            )

        actions_raw = jnp.asarray(sample_out["actions"])
        values_raw = jnp.asarray(sample_out.get("values", jnp.zeros(obs.shape[:2], dtype=dtype)))
        logp_raw = jnp.asarray(sample_out.get("logp", jnp.zeros_like(values_raw, dtype=values_raw.dtype)))
        entropy_raw = jnp.asarray(
            sample_out.get("entropy", jnp.zeros_like(values_raw, dtype=values_raw.dtype))
        )
        tf_next_raw = jnp.asarray(sample_out.get("tf_next", tf))
        rec_act_raw = jnp.asarray(sample_out.get("rec_act", jnp.zeros_like(rec)))
        record_raw = sample_out.get("record")

        actions = mask_alive_value(actions_raw, alive_mask)
        values = mask_alive_value(values_raw, alive_mask)
        logp = mask_alive_value(logp_raw, alive_mask)
        entropy = mask_alive_value(entropy_raw, alive_mask)
        tf_masked = mask_alive_value(tf, alive_mask)
        rec_masked = mask_alive_value(rec, alive_mask)
        pop_masked = mask_alive_value(pop, alive_mask) if pop.shape[-1] > 0 else pop
        tf_next = mask_alive_value(tf_next_raw, alive_mask)
        rec_act = mask_alive_value(rec_act_raw, alive_mask)
        policy_mutation_masked = mask_policy_mutation_state(policy_mutation, alive_mask)

        actions_pack[type_name] = actions
        internal_pack[type_name] = {"tf_next": tf_next, "rec_act": rec_act}
        sampled[type_name] = {
            "obs": mask_alive_value(obs, alive_mask),
            "tf": tf_masked,
            "rec": rec_masked,
            "pop": pop_masked,
            "policy_mutation": policy_mutation_masked,
            "actions": actions,
            "values": values,
            "logp": logp,
            "entropy": entropy,
            "alive": alive_mask.astype(jnp.bool_),
            "tf_next": tf_next,
            "rec_act": rec_act,
            "record": None if record_raw is None else mask_alive_tree(record_raw, alive_mask),
        }
        if critic_extras is not None:
            sampled[type_name]["critic_extras"] = mask_alive_value(
                critic_extras,
                alive_mask,
            )
        if "global_values" in sample_out:
            sampled[type_name]["global_values"] = mask_alive_value(
                jnp.asarray(sample_out["global_values"]),
                alive_mask,
            )
        if type_name in action_scoring_type_set:
            sampled[type_name]["non_lifecycle_logp"] = mask_alive_value(
                jnp.asarray(sample_out["non_lifecycle_logp"]),
                alive_mask,
            )
            sampled[type_name]["non_lifecycle_entropy"] = mask_alive_value(
                jnp.asarray(sample_out["non_lifecycle_entropy"]),
                alive_mask,
            )
            for score_name in (
                "birth_logp",
                "differentiate_logp",
                "death_logp",
                "birth_entropy",
                "differentiate_entropy",
                "death_entropy",
            ):
                sampled[type_name][score_name] = mask_alive_value(
                    jnp.asarray(sample_out[score_name]),
                    alive_mask,
                )

    for type_name in all_type_names:
        if type_name in actions_pack:
            continue
        action_dim = int(action_dims.get(type_name, 0))
        num_agents = int(obs_pack[type_name].shape[1])
        actions_pack[type_name] = jnp.zeros((batch_size, num_agents, action_dim), dtype=dtype)

    if lifecycle_score_type_set:
        if ops.step_core_with_lifecycle_scores_batched is None:
            raise ValueError(
                "Lifecycle action scoring was requested without a metadata-returning env step."
            )
        next_state, lifecycle_score_bits = ops.step_core_with_lifecycle_scores_batched(
            env_state,
            actions_pack,
            internal_pack,
        )
    else:
        next_state = ops.step_core_batched(env_state, actions_pack, internal_pack)
        lifecycle_score_bits = {}

    for type_name in action_scoring_type_set:
        sampled_type = sampled[type_name]
        alive_mask = sampled_type["alive"]
        if type_name in lifecycle_score_type_set:
            dynamic_score_bits = lifecycle_score_bits[type_name].astype(jnp.uint8)
            sampled_type["lifecycle_score_bits"] = dynamic_score_bits
        else:
            dynamic_score_bits = jnp.zeros_like(alive_mask, dtype=jnp.uint8)
        default_bits = jnp.asarray(
            int(default_lifecycle_score_bits.get(type_name, 0)),
            dtype=jnp.uint8,
        )
        alive_default_bits = jnp.where(
            alive_mask,
            default_bits,
            jnp.uint8(0),
        )
        score_bits = jnp.bitwise_or(dynamic_score_bits, alive_default_bits)
        sampled_type["logp"] = (
            sampled_type.pop("non_lifecycle_logp")
            + sum_lifecycle_scores(
                sampled_type.pop("birth_logp"),
                sampled_type.pop("differentiate_logp"),
                sampled_type.pop("death_logp"),
                score_bits,
            )
        )
        sampled_type["entropy"] = (
            sampled_type.pop("non_lifecycle_entropy")
            + sum_lifecycle_scores(
                sampled_type.pop("birth_entropy"),
                sampled_type.pop("differentiate_entropy"),
                sampled_type.pop("death_entropy"),
                score_bits,
            )
        )
    return {
        "obs_pack": obs_pack,
        "pop_vec_env": pop_vec_env,
        "field_means_env": field_means_env,
        "alive_now_all": alive_now_all,
        "actions_pack": actions_pack,
        "internal_pack": internal_pack,
        "sampled": sampled,
        "next_state": next_state,
    }
