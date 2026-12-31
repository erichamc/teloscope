# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2025.
# BioMARL Analysis Module scaffold.
# This is a stub scaffold generated to match the specification in `analysis_module_spec.md`.
# Functions include pseudocode and references in docstrings. Replace with concrete implementations.

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, tree_util

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.agents.policies.rollout import (
    broadcast_population_pack,
    build_batched_policy_sampler,
    build_rollout_ops,
    execute_batched_policy_step,
)
from biomarl.utils.biophysics import biophysical_analysis_metadata_from_env
from biomarl.rewards.terms.common import term_scope

from .adapters import GenericPolicyAdapter, PolicyAdapter
from .types import TraceDataset, TraceEpisode, TraceSpec

class Tracer:
    """Rollout tracer for capturing intermediates and actions.

    Algorithm (pseudocode):
        for ep in range(num_episodes):
            state = env.reset(seed=seed+ep)
            for t in range(max_steps):
                # 1) Use adapter.apply(..., capture_intermediates=True) to get outputs + CID.
                # 2) Log tensors listed in TraceSpec.tensors to a step dict.
                # 3) env.step(packed_action); collect reward, done, info.
                # 4) If done: break.
        Save all step dicts per episode into a TraceDataset.

    Notes:
        - Ensure reproducibility by fixing RNG keys for policy and env per step.
        - Chunk to avoid RAM blow-ups; write episodic NPZ files.
    """

    def __init__(self, adapter: Union[PolicyAdapter, Mapping[str, PolicyAdapter]], trace_spec: TraceSpec):
        if isinstance(adapter, Mapping):
            self._adapter_map = dict(adapter)
            self._default_adapter: Optional[PolicyAdapter] = None
        else:
            self._adapter_map = {}
            self._default_adapter = adapter
        self.trace_spec = trace_spec

    def _adapter_for(self, type_name: str) -> PolicyAdapter:
        if type_name in self._adapter_map:
            return self._adapter_map[type_name]
        if self._default_adapter is not None:
            return self._default_adapter
        raise KeyError(f"No adapter registered for type '{type_name}'")

    @staticmethod
    def _params_for_type(params: Any, type_name: str) -> Any:
        if isinstance(params, Mapping):
            return params[type_name]
        return params

    def rollout(
        self,
        env: Any,
        params: Any,
        rng: jax.Array,
        episodes: int,
        max_steps: int,
        *,
        run_dir: Optional[Union[str, Path]] = None,
        save_traces: bool = True,
        reset_zero: bool = True,
    ) -> TraceDataset:
        rng = jnp.asarray(rng)
        episodes = int(episodes)
        max_steps = int(max_steps)
        if run_dir is None:
            run_dir = Path("runs") / f"analysis_{uuid.uuid4().hex[:8]}"
        else:
            run_dir = Path(run_dir)
        traces_dir = run_dir / "traces" if save_traces else None
        time_meta = {
            "step_duration": float(getattr(env, "step_duration", 1.0)),
            "step_unit": str(getattr(env, "step_unit", "hour")),
        }
        biophysics_meta = biophysical_analysis_metadata_from_env(env)

        if episodes <= 0 or max_steps <= 0:
            dataset_meta = {
                "run_dir": str(run_dir),
                "trace_spec": list(self.trace_spec.tensors),
                "episodes": int(episodes),
                "time": time_meta,
                "biophysics": biophysics_meta,
            }
            return TraceDataset(episodes=[], meta=dataset_meta)

        if save_traces and traces_dir is not None:
            traces_dir.mkdir(parents=True, exist_ok=True)

        types = tuple(env.types)
        type_static = getattr(env, "type_static", {})
        cfg_types = getattr(getattr(env, "cfg", None), "types", {}) or {}
        trace_names = tuple(self.trace_spec.tensors)
        trace_core = tuple(name for name in trace_names if name not in ("reward", "done"))
        want_reward = "reward" in trace_names
        want_done = "done" in trace_names
        rewards_cfg = getattr(getattr(env, "cfg", None), "rewards", None)
        cfg_terms_raw = getattr(rewards_cfg, "terms", None)
        if hasattr(cfg_terms_raw, "items"):
            cfg_terms = {str(name): term for name, term in cfg_terms_raw.items()}
        else:
            cfg_terms = {}
        individual_term_names = tuple(
            sorted(name for name, term in cfg_terms.items() if term_scope(term) != "global")
        )
        global_term_names = tuple(
            sorted(name for name, term in cfg_terms.items() if term_scope(term) == "global")
        )

        def _can_revive_after_zero(type_name: str) -> bool:
            cfg_t = cfg_types.get(type_name)
            perts = getattr(cfg_t, "perturbations", None)
            if perts is None:
                return False
            spawn_cfg = getattr(perts, "spontaneous_births", None)
            if spawn_cfg is not None:
                spawn_prob = float(getattr(spawn_cfg, "probability", 0.0) or 0.0)
                spawn_count = int(getattr(spawn_cfg, "count", 0) or 0)
                if spawn_prob > 0.0 and spawn_count > 0:
                    return True
            pulse_cfg = getattr(perts, "transient_population_pulse", None)
            return bool(pulse_cfg is not None and getattr(pulse_cfg, "enabled", False))

        revival_possible = any(_can_revive_after_zero(t) for t in types)
        terminate_on_empty = bool(reset_zero) and not revival_possible

        trainable_flags = {
            t: bool(getattr(type_static.get(t), "trainable", True)) for t in types
        }
        trainable_types = tuple(t for t in types if trainable_flags[t])
        adapter_by_type = {}
        params_by_type = {}
        for t in types:
            if trainable_flags[t]:
                adapter_by_type[t] = self._adapter_for(t)
                try:
                    params_by_type[t] = self._params_for_type(params, t)
                except KeyError as exc:
                    raise KeyError(f"Missing parameters for trainable type '{t}'") from exc
            else:
                params_by_type[t] = None
        type_sizes = {t: env.type_static[t].N for t in types}
        action_dims = {
            t: int(sum(type_static[t].action_dims.values())) if t in type_static else 0
            for t in types
        }
        type_indices = {t: idx for idx, t in enumerate(types)}
        agent_name_map = {
            t: tuple(f"{t}:{i:05d}" for i in range(type_sizes[t])) for t in types
        }

        agent_ids = {
            t: jnp.broadcast_to(
                jnp.arange(type_sizes[t], dtype=jnp.int32)[None, :],
                (episodes, type_sizes[t]),
            )
            for t in types
        }
        type_ids = {
            t: jnp.broadcast_to(
                jnp.full((1, type_sizes[t]), type_indices[t], dtype=jnp.int32),
                (episodes, type_sizes[t]),
            )
            for t in types
        }

        def _reset_one(key: jax.Array) -> Any:
            _, state = env.reset(key)
            return state

        reset_batched = jax.jit(jax.vmap(_reset_one))
        rollout_ops = build_rollout_ops(
            env,
            all_types=types,
            sampled_types=types,
        )
        observe_pack_batched = rollout_ops.observe_pack_batched
        rewards_batched = jax.jit(jax.vmap(lambda s: env._compute_rewards(s)))
        reward_streams_batched = (
            jax.jit(jax.vmap(lambda s: env._compute_reward_streams(s)))
            if hasattr(env, "_compute_reward_streams")
            else None
        )

        get_tf = rollout_ops.get_tf
        get_rec = rollout_ops.get_rec
        get_rec_act = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].biochem.rec_act)) for t in types
        }
        get_alive = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].alive)) for t in types
        }
        get_life_id = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].life_id)) for t in types
        }
        get_clone_id = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].clone_id)) for t in types
        }
        get_parent_id = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].parent_id)) for t in types
        }
        get_division_elapsed = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].division_elapsed)) for t in types
        }
        get_death_elapsed = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].death_elapsed)) for t in types
        }
        get_lifecycle_mask = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].mutation.lifecycle_mask))
            for t in types
        }
        get_lifecycle_val = {
            t: jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].mutation.lifecycle_val))
            for t in types
        }

        gather_rewards = {}
        for t in types:
            names = agent_name_map[t]

            def _g(rew_dict, *, _names=names):
                return jnp.stack([rew_dict[name] for name in _names], axis=1)
            gather_rewards[t] = _g

        gather_term_rewards = {}
        for t in types:
            names = agent_name_map[t]
            if not individual_term_names:
                def _g_terms(_term_dict, *, _episodes=episodes, _size=type_sizes[t]):
                    return jnp.zeros((_episodes, _size, 0), dtype=jnp.float32)
                gather_term_rewards[t] = _g_terms
                continue

            def _g_terms(term_dict, *, _names=names, _term_names=individual_term_names):
                stacked_terms = []
                for term_name in _term_names:
                    per_agent = jnp.stack([term_dict[term_name][name] for name in _names], axis=1)
                    stacked_terms.append(per_agent)
                return jnp.stack(stacked_terms, axis=-1)

            gather_term_rewards[t] = _g_terms

        if not global_term_names:
            def gather_global_term_rewards(_term_dict, *, _episodes=episodes):
                return jnp.zeros((_episodes, 0), dtype=jnp.float32)
        else:
            def gather_global_term_rewards(term_dict, *, _term_names=global_term_names):
                return jnp.stack([term_dict[term_name] for term_name in _term_names], axis=1)

        sample_vmapped = {}
        built_in_trace_names = {
            "obs",
            "tf_pre",
            "tf_post",
            "rec_conc",
            "rec_act",
            "packed_action",
            "logp",
            "entropy",
            "population_pack",
            "type_id",
            "agent_id",
            "life_id",
            "clone_id",
            "parent_id",
            "division_elapsed",
            "death_elapsed",
            "lifecycle_mutation_active",
            "lifecycle_mutation_mask",
            "lifecycle_mutation_value",
            "policy_mutation_active",
            "policy_mutation_seed",
            "policy_mutation_scale",
            "alive",
            "mutated",
        }
        needs_adapter_capture = any(name not in built_in_trace_names for name in trace_core)
        for t in types:
            if not trainable_flags[t]:
                sample_vmapped[t] = None
                continue

            adapter_t = adapter_by_type[t]
            if not isinstance(adapter_t, GenericPolicyAdapter):
                raise TypeError(
                    f"Tracer only supports GenericPolicy adapters, but type '{t}' received "
                    f"'{type(adapter_t).__name__}'."
                )
            policy_t = getattr(adapter_t, "_policy", None)
            if not isinstance(policy_t, GenericPolicy):
                raise TypeError(
                    f"Tracer only supports GenericPolicy modules, but type '{t}' received "
                    f"'{type(policy_t).__name__}'."
                )
            base_sampler = build_batched_policy_sampler(
                policy_t.apply,
                use_policy_mutation=bool(type_static[t].has_policy_mutation),
                deterministic_birth_death=False,
            )
            use_policy_mutation = bool(type_static[t].has_policy_mutation)

            def _capture_intermediates(
                obs_E,
                tf_E,
                rec_E,
                pop_E,
                policy_mutation_E,
                *,
                _adapter=adapter_t,
                _params=params_by_type[t],
            ):
                def _per_env(obs, tf, rec, pop, policy_mutation):
                    return _adapter.intermediates(
                        _params,
                        obs,
                        tf,
                        rec,
                        population_vec=pop,
                        policy_mutation=policy_mutation if use_policy_mutation else None,
                    )

                return jax.vmap(_per_env)(obs_E, tf_E, rec_E, pop_E, policy_mutation_E)

            capture_vmapped = jax.jit(_capture_intermediates)

            def _sample(
                params,
                obs_E,
                tf_E,
                rec_E,
                pop_E,
                policy_mutation_E,
                keys_E,
                *,
                _base_sampler=base_sampler,
                _capture_vmapped=capture_vmapped,
            ):
                sampled = dict(
                    _base_sampler(
                        params,
                        obs_E,
                        tf_E,
                        rec_E,
                        pop_E,
                        policy_mutation_E,
                        keys_E,
                    )
                )
                if needs_adapter_capture:
                    record = dict(
                        _capture_vmapped(
                            obs_E,
                            tf_E,
                            rec_E,
                            pop_E,
                            policy_mutation_E,
                        )
                    )
                else:
                    record = {}
                record["packed_action"] = sampled["actions"]
                record["logp"] = sampled["logp"]
                record["entropy"] = sampled["entropy"]
                record["rec_act"] = sampled["rec_act"]
                sampled["record"] = record
                return sampled

            sample_vmapped[t] = _sample

        def _mask_value(arr: jnp.ndarray, active_mask: jnp.ndarray) -> jnp.ndarray:
            mask = active_mask
            while mask.ndim < arr.ndim:
                mask = mask[..., None]
            if arr.dtype == jnp.bool_:
                return jnp.logical_and(arr, mask)
            mask_cast = mask.astype(arr.dtype)
            return arr * mask_cast

        def _mutation_any(pop) -> jnp.ndarray:
            """Return per-agent flags for whether any channel is mutated."""
            target_shape = pop.alive.shape
            target_ndim = pop.alive.ndim
            agg = jnp.zeros(target_shape, dtype=jnp.bool_)
            components = (
                pop.mutation.surf_mask,
                pop.mutation.sec_mask,
                pop.mutation.rec_mask,
                pop.mutation.tf_mask,
                pop.mutation.obs_mask,
                pop.mutation.lifecycle_mask,
            )
            for mask in components:
                mask_arr = jnp.asarray(mask, dtype=jnp.bool_)
                if mask_arr.size == 0:
                    continue
                while mask_arr.ndim > target_ndim:
                    mask_arr = jnp.any(mask_arr, axis=-1)
                while mask_arr.ndim < target_ndim:
                    mask_arr = mask_arr[None, ...]
                if mask_arr.shape != target_shape:
                    mask_arr = jnp.broadcast_to(mask_arr, target_shape)
                agg = jnp.logical_or(agg, mask_arr)
            return agg

        rng, reset_key = jax.random.split(rng)
        reset_keys = jax.random.split(reset_key, episodes)
        env_state0 = reset_batched(reset_keys)
        rng, rollout_key = jax.random.split(rng)

        def _collect_step(carry, _):
            env_state_E, key_in, done_flags, step_counts = carry
            key_in, step_key = jax.random.split(key_in)
            keys_types = jax.random.split(step_key, len(trainable_types) + 1)
            next_key = keys_types[0]

            rollout_step = execute_batched_policy_step(
                env_state_E,
                ops=rollout_ops,
                types_all=types,
                sampled_types=trainable_types,
                action_dims=action_dims,
                samplers=sample_vmapped,
                params_by_type=params_by_type,
                keys_by_type={
                    t: jax.random.split(keys_types[idx + 1], episodes)
                    for idx, t in enumerate(trainable_types)
                },
                dtype=jnp.float32,
            )

            obs_pack = rollout_step["obs_pack"]
            tf_pack = {t: get_tf[t](env_state_E) for t in types}
            rec_pack = {t: get_rec[t](env_state_E) for t in types}
            alive_prev = {t: get_alive[t](env_state_E) for t in types}
            life_id_prev = {t: get_life_id[t](env_state_E) for t in types}
            clone_id_prev = {t: get_clone_id[t](env_state_E) for t in types}
            parent_id_prev = {t: get_parent_id[t](env_state_E) for t in types}
            division_elapsed_prev = {t: get_division_elapsed[t](env_state_E) for t in types}
            death_elapsed_prev = {t: get_death_elapsed[t](env_state_E) for t in types}
            lifecycle_mask_prev = {t: get_lifecycle_mask[t](env_state_E) for t in types}
            lifecycle_val_prev = {t: get_lifecycle_val[t](env_state_E) for t in types}
            mutated_prev = {
                t: jnp.logical_and(_mutation_any(env_state_E.pops[t]), alive_prev[t])
                for t in types
            }
            pop_vec_env = rollout_step["pop_vec_env"]

            active_mask = jnp.logical_not(done_flags)
            step_records: Dict[str, Dict[str, jnp.ndarray]] = {t: {} for t in types}
            global_step_records: Dict[str, jnp.ndarray] = {}

            for t in types:
                obs_t = obs_pack[t]
                tf_t = tf_pack[t]
                rec_t = rec_pack[t]
                if pop_vec_env is not None:
                    pop_t = broadcast_population_pack(pop_vec_env, obs_t)
                else:
                    pop_t = jnp.zeros(
                        (episodes, obs_t.shape[1], 0), dtype=obs_t.dtype
                    )
                actions_dtype = obs_t.dtype
                if not trainable_flags[t] or sample_vmapped[t] is None:
                    action_dim = action_dims.get(t, 0)
                    actions_raw = jnp.zeros(
                        (episodes, obs_t.shape[1], action_dim), dtype=actions_dtype
                    )
                    cid = {
                        "obs": obs_t,
                        "tf_pre": tf_t,
                        "tf_post": tf_t,
                        "rec_conc": rec_t,
                        "rec_act": rec_t,
                        "packed_action": actions_raw,
                        "logp": jnp.zeros((episodes, obs_t.shape[1]), dtype=actions_dtype),
                        "entropy": jnp.zeros((episodes, obs_t.shape[1]), dtype=actions_dtype),
                    }
                else:
                    sampled_t = rollout_step["sampled"][t]
                    cid = dict(sampled_t["record"] or {})
                    actions_raw = sampled_t["actions"]
                    policy_mutation_t = sampled_t.get("policy_mutation")
                    if policy_mutation_t is not None:
                        cid["policy_mutation_active"] = jnp.asarray(
                            policy_mutation_t.active,
                            dtype=jnp.bool_,
                        )
                        cid["policy_mutation_seed"] = jnp.asarray(
                            policy_mutation_t.seed,
                            dtype=jnp.int32,
                        )
                        cid["policy_mutation_scale"] = jnp.asarray(
                            policy_mutation_t.scale,
                            dtype=obs_t.dtype,
                        )

                cid["obs"] = obs_t
                cid["tf_pre"] = tf_t
                cid["rec_conc"] = rec_t
                cid["population_pack"] = pop_t
                cid["type_id"] = type_ids[t]
                cid["agent_id"] = agent_ids[t]
                cid["life_id"] = life_id_prev[t]
                cid["clone_id"] = clone_id_prev[t]
                cid["parent_id"] = parent_id_prev[t]
                cid["division_elapsed"] = division_elapsed_prev[t]
                cid["death_elapsed"] = death_elapsed_prev[t]
                cid["lifecycle_mutation_mask"] = lifecycle_mask_prev[t]
                cid["lifecycle_mutation_value"] = lifecycle_val_prev[t]
                cid["lifecycle_mutation_active"] = jnp.any(lifecycle_mask_prev[t], axis=-1)

                for name in trace_core:
                    value = cid.get(name)
                    if value is None:
                        value = jnp.zeros(
                            (episodes, obs_t.shape[1], 0), dtype=obs_t.dtype
                        )
                    step_records[t][name] = _mask_value(value, active_mask)

            state_candidate = rollout_step["next_state"]

            def _merge(new_leaf, old_leaf):
                mask = active_mask
                while mask.ndim < new_leaf.ndim:
                    mask = mask[..., None]
                return jnp.where(mask, new_leaf, old_leaf)

            env_state_next = tree_util.tree_map(_merge, state_candidate, env_state_E)

            if reward_streams_batched is not None:
                rewards_dict, term_rewards, rewards_global, global_term_rewards = reward_streams_batched(
                    env_state_next
                )
            else:
                rewards_dict, term_rewards = rewards_batched(env_state_next)
                rewards_global = jnp.zeros((episodes,), dtype=jnp.float32)
                global_term_rewards = {}

            reward_terms_pack = {
                t: gather_term_rewards[t](term_rewards).astype(jnp.float32)
                for t in types
            }
            global_term_rewards_pack = gather_global_term_rewards(global_term_rewards).astype(
                jnp.float32
            )
            alive_next = {t: get_alive[t](env_state_next) for t in types}
            tf_post = {t: get_tf[t](env_state_next) for t in types}
            rec_act_post = {t: get_rec_act[t](env_state_next) for t in types}

            alive_any_next = jnp.zeros((episodes,), dtype=jnp.bool_)
            for t in types:
                alive_any_next = jnp.logical_or(
                    alive_any_next, jnp.any(alive_next[t], axis=1)
                )

            for t in types:
                if want_reward:
                    rewards_t = gather_rewards[t](rewards_dict).astype(jnp.float32)
                    step_records[t]["reward"] = _mask_value(rewards_t, active_mask)
                for term_idx, term_name in enumerate(individual_term_names):
                    step_records[t][f"reward_term/{term_name}"] = _mask_value(
                        reward_terms_pack[t][..., term_idx],
                        active_mask,
                    )
                if want_done:
                    done_t = jnp.logical_not(alive_next[t])
                    step_records[t]["done"] = done_t
                step_records[t]["alive"] = _mask_value(alive_prev[t], active_mask)
                step_records[t]["mutated"] = _mask_value(mutated_prev[t], active_mask)
                step_records[t]["tf_post"] = _mask_value(tf_post[t], active_mask)
                step_records[t]["rec_act"] = _mask_value(rec_act_post[t], active_mask)

            global_step_records["global_reward"] = _mask_value(
                rewards_global.astype(jnp.float32),
                active_mask,
            )
            for term_idx, term_name in enumerate(global_term_names):
                global_step_records[f"global_reward_term/{term_name}"] = _mask_value(
                    global_term_rewards_pack[..., term_idx],
                    active_mask,
                )

            # Analysis rollouts should only terminate on an empty world when no
            # exogenous mechanism can repopulate it later in the episode.
            if terminate_on_empty:
                terminate_mask = jnp.logical_not(alive_any_next)
            else:
                terminate_mask = jnp.zeros_like(alive_any_next, dtype=jnp.bool_)
            done_next = jnp.logical_or(done_flags, terminate_mask)
            step_counts_next = step_counts + active_mask.astype(jnp.int32)

            return (
                env_state_next,
                next_key,
                done_next,
                step_counts_next,
            ), (step_records, global_step_records)

        def _run_rollout(state_init, key_init):
            carry0 = (
                state_init,
                key_init,
                jnp.zeros((episodes,), dtype=jnp.bool_),
                jnp.zeros((episodes,), dtype=jnp.int32),
            )
            carry_final, steps_buf = lax.scan(
                _collect_step, carry0, None, length=max_steps
            )
            _, _, _, step_counts_out = carry_final
            return steps_buf, step_counts_out

        run_rollout = jax.jit(_run_rollout)
        steps_time, step_counts = run_rollout(env_state0, rollout_key)

        steps_host = jax.device_get(step_counts)
        buffers_host, global_buffers_host = jax.device_get(steps_time)

        episode_records: list[TraceEpisode] = []
        for episode_idx in range(episodes):
            step_limit = int(steps_host[episode_idx])
            step_limit = int(min(step_limit, max_steps))

            episode_tensors: Dict[str, np.ndarray] = {}
            for t in types:
                tensors_t = buffers_host[t]
                for name, arr in tensors_t.items():
                    horizon_len = min(max_steps, arr.shape[0])
                    sliced = np.asarray(arr[:horizon_len, episode_idx])
                    episode_tensors[f"{t}/{name}"] = sliced
            for name, arr in global_buffers_host.items():
                horizon_len = min(max_steps, arr.shape[0])
                episode_tensors[name] = np.asarray(arr[:horizon_len, episode_idx])

            episode_meta = {
                "episode_index": episode_idx,
                "step_count": step_limit,
                "max_steps": max_steps,
                "time": time_meta,
                "biophysics": biophysics_meta,
            }

            if save_traces and traces_dir is not None:
                npz_path = traces_dir / f"episode_{episode_idx:04d}.npz"
                np.savez_compressed(npz_path, **episode_tensors)
                meta_path = traces_dir / f"episode_{episode_idx:04d}_meta.json"
                meta_path.write_text(json.dumps(episode_meta), encoding="utf-8")

            episode_records.append(
                TraceEpisode(tensors=episode_tensors, meta=episode_meta)
            )

        dataset_meta = {
            "run_dir": str(run_dir),
            "trace_spec": list(trace_names),
            "individual_reward_terms": list(individual_term_names),
            "global_reward_terms": list(global_term_names),
            "episodes": episodes,
            "time": time_meta,
            "biophysics": biophysics_meta,
        }
        if save_traces and traces_dir is not None:
            dataset_meta_path = traces_dir / "dataset_meta.json"
            dataset_meta_path.write_text(json.dumps(dataset_meta), encoding="utf-8")
        return TraceDataset(episodes=episode_records, meta=dataset_meta)
