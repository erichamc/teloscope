# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Helpers for constructing fresh policy parameters for rollout utilities."""

from __future__ import annotations

from typing import Any, Dict

import jax
import jax.numpy as jnp

from biomarl.agents.policies.biopolicy import POLICY_DTYPE
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.perturbations import PolicyMutationState


def policy_action_types(env: BioMAREnv, experiment) -> tuple[str, ...]:
    """Return types that should receive policy-network parameters."""
    cfg_types = getattr(experiment, "types", {}) or {}
    selected = []
    for type_name in env.types:
        cfg_t = cfg_types.get(type_name)
        has_init_params = cfg_t is not None and getattr(cfg_t, "init_params_path", None) is not None
        if bool(env.type_static[type_name].trainable) or has_init_params:
            selected.append(type_name)
    return tuple(selected)


def initialize_random_policy_params(
    env: BioMAREnv,
    experiment,
    policy_ctor,
    *,
    rng_key: jax.Array,
) -> Dict[str, Any]:
    """Initialize fresh policy parameters for policy-driven types in an experiment."""
    policy_types = policy_action_types(env, experiment)
    if not policy_types:
        raise ValueError(
            "No policy-driven agent types configured. "
            "Expected at least one trainable type or a type with init_params_path."
        )

    params_by_type: Dict[str, Any] = {}
    key = rng_key
    pop_dummy = (
        jnp.zeros((env.population_feature_dim,), dtype=POLICY_DTYPE)
        if hasattr(env, "population_feature_dim")
        else None
    )

    for type_name in policy_types:
        ts = env.type_static[type_name]
        policy_module = policy_ctor(env, type_name)
        n_agents = int(ts.N)
        obs_dim = int(len(ts.obs_spec))
        tf_dim = int(ts.tf_dim)
        rec_dim = int(ts.R)

        obs0 = jnp.zeros((n_agents, obs_dim), dtype=POLICY_DTYPE)
        tf0 = jnp.zeros((n_agents, tf_dim), dtype=POLICY_DTYPE)
        rec0 = jnp.zeros((n_agents, rec_dim), dtype=POLICY_DTYPE)
        key, init_key = jax.random.split(key)

        if ts.has_policy_mutation:
            policy_mutation0 = PolicyMutationState(
                active=jnp.zeros((n_agents,), dtype=jnp.bool_),
                seed=jnp.zeros((n_agents,), dtype=jnp.int32),
                scale=jnp.zeros((n_agents,), dtype=POLICY_DTYPE),
            )
        else:
            policy_mutation0 = None

        init_kwargs: Dict[str, Any] = {
            "policy_mutation": policy_mutation0,
            "rng": init_key,
        }
        if pop_dummy is not None:
            init_kwargs["population_vec"] = pop_dummy

        variables = policy_module.init(
            init_key,
            obs0,
            tf0,
            rec0,
            **init_kwargs,
        )
        params_by_type[type_name] = variables["params"]

    return params_by_type
