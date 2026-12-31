# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import pytest

from biomarl.config.schemas import RewardsCfg, RewardsTermCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.adapter.reward_signals import analyze_reward_signal_usage
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.rewards.registry import (
    REWARD_SIGNAL_FIELD_VALUES,
    RewardDefinition,
    RewardProvider,
    builtin_reward_registry,
)
from biomarl.utils.validate import validate_experiment_file


FRAMEWORK = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class _ExternalParams:
    scale: float


def _individual(term, signals, types):
    return [
        (
            signals["agent_names"][type_name],
            jnp.asarray(term.params.scale * term.weight, dtype=jnp.float32)
            * signals["alive"][type_name].astype(jnp.float32),
        )
        for type_name in types
    ]


def _global(term, signals, types):
    return jnp.asarray(term.params.scale * term.weight, dtype=jnp.float32) * sum(
        jnp.sum(signals["alive"][type_name].astype(jnp.float32))
        for type_name in types
    )


def _episode_builder(_exp, _name, _term, _index):
    def hook(traj_by_t, traj_global, _env_state):
        return traj_by_t, traj_global

    return hook


def _provider(*, kind: str = "outside.scaled_alive") -> RewardProvider:
    definition = RewardDefinition(
        kind=kind,
        provider="outside",
        supported_scopes=frozenset({"individual", "global"}),
        individual_handler=_individual,
        global_handler=_global,
        episode_builder=_episode_builder,
        signal_requirements=frozenset({REWARD_SIGNAL_FIELD_VALUES}),
        parameter_type=_ExternalParams,
        semantic_version="3",
    )
    return RewardProvider(name="outside", definitions=(definition,), version="1.2.0")


def test_registry_is_immutable_and_extension_rejects_collisions():
    registry = builtin_reward_registry.extend(_provider())
    with pytest.raises(TypeError):
        registry.definitions["outside.other"] = registry.definitions["outside.scaled_alive"]
    with pytest.raises(ValueError, match="Duplicate reward provider"):
        registry.extend(_provider(kind="outside.second"))
    collision = RewardProvider(
        name="collision",
        definitions=(
            RewardDefinition(
                kind="biomarl.survival",
                provider="collision",
                supported_scopes=frozenset({"individual"}),
                individual_handler=_individual,
            ),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate reward kind"):
        registry.extend(collision)


def test_external_params_are_strictly_coerced(tmp_path):
    config_path = tmp_path / "external.yaml"
    source = (tmp_path.parents[0] / "unused")
    del source
    base = (
        "time:\n  step_duration: 1\n  step_unit: second\n"
        "world:\n  dim: 0\n  size: [1]\n  grid: [1]\n  fields: {}\n"
        "types:\n  A:\n    name: A\n    max_agents: 2\n"
        "    biochem:\n      tf_dim: 1\n"
        "rewards:\n  terms:\n    score:\n"
        "      kind: outside.scaled_alive\n      scope: individual\n"
    )
    config_path.write_text(base + "      params:\n        scale: 2.5\n", encoding="utf-8")
    registry = builtin_reward_registry.extend(_provider())
    config = validate_experiment_file(config_path, reward_registry=registry)
    assert config.rewards.terms["score"].params == _ExternalParams(scale=2.5)

    config_path.write_text(
        base + "      params:\n        scale: 2.5\n        surprise: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid params"):
        validate_experiment_file(config_path, reward_registry=registry)


def test_external_reward_executes_under_jit_and_declares_signal_usage():
    config_path = str(FRAMEWORK / "configs/experiment/core_0d_minimal.yaml")
    registry = builtin_reward_registry.extend(_provider())
    config = validate_experiment_file(config_path)
    config.rewards = RewardsCfg(
        terms={
            "individual_score": RewardsTermCfg(
                kind="outside.scaled_alive",
                scope="individual",
                params={"scale": 2.0},
            ),
            "global_score": RewardsTermCfg(
                kind="outside.scaled_alive",
                scope="global",
                params={"scale": 3.0},
            ),
        }
    )
    env = BioMAREnv(config, reward_registry=registry)
    _, state = env.reset(jax.random.PRNGKey(0))

    type_name = env.types[0]
    individual = jax.jit(
        lambda value: env._compute_reward_packs(value)[0][type_name]
    )(state)
    global_reward = jax.jit(env._compute_global_reward)(state)
    assert individual.shape == state.pops[type_name].alive.shape
    assert jnp.all(individual[state.pops[type_name].alive] == 2.0)
    assert global_reward == 3.0 * jnp.sum(state.pops[type_name].alive)

    usage = analyze_reward_signal_usage(
        config.rewards,
        [type_name],
        reward_registry=registry,
    )
    assert usage.field_values == {type_name: True}


def test_external_episode_builder_uses_kind_not_instance_name():
    registry = builtin_reward_registry.extend(_provider())
    config = validate_experiment_file(str(FRAMEWORK / "configs/experiment/core_0d_minimal.yaml"))
    config.rewards = RewardsCfg(
        terms={
            "arbitrary_metric_name": RewardsTermCfg(
                kind="outside.scaled_alive",
                scope="global",
                params={"scale": 1.0},
            )
        }
    )
    BioMAREnv(config, reward_registry=registry)
    assert build_episode_reward_fn(config, reward_registry=registry) is not None


def test_builtin_kind_params_normalize_to_legacy_handler_fields():
    config = validate_experiment_file(str(FRAMEWORK / "configs/experiment/core_0d_minimal.yaml"))
    type_name = next(iter(config.types))
    term = RewardsTermCfg(
        kind="biomarl.population_band",
        scope="global",
        weight=1.0,
        params={
            "types": [type_name],
            "target": {type_name: 1.0},
            "permissivity": {type_name: 1.0},
        },
    )
    config.rewards = RewardsCfg(terms={"stable_metric_name": term})
    env = BioMAREnv(config)
    assert term.types == [type_name]
    assert term.target == {type_name: 1.0}
    _, state = env.reset(jax.random.PRNGKey(1))
    assert jnp.isfinite(jax.jit(env._compute_global_reward)(state))


def test_episode_builders_update_both_streams_with_independent_term_indices():
    from dataclasses import replace
    from types import SimpleNamespace
    from flax import struct
    import numpy as np

    @struct.dataclass
    class Buffer:
        rewards: object
        reward_terms: object

    seen = []
    def builder(_exp, name, term, index):
        seen.append((name, index))
        def hook(types, glob, _state):
            buffer = glob if term.scope == 'global' else types['A']
            reward = jnp.full_like(buffer.rewards, term.weight)
            updated = buffer.replace(
                rewards=buffer.rewards-buffer.reward_terms[..., index]+reward,
                reward_terms=buffer.reward_terms.at[..., index].set(reward))
            return (types, updated) if term.scope == 'global' else ({'A': updated}, glob)
        return hook

    base = _provider().definitions[0]
    provider = RewardProvider(name='outside', definitions=(
        replace(base, episode_builder=builder),
        replace(base, kind='outside.instant', episode_builder=None)))
    registry = builtin_reward_registry.extend(provider)
    terms = {
        'a_local_instant': RewardsTermCfg(kind='outside.instant', scope='individual', params={'scale': 1}),
        'b_global_instant': RewardsTermCfg(kind='outside.instant', scope='global', params={'scale': 1}),
        'c_local_episode': RewardsTermCfg(kind=base.kind, scope='individual', weight=2, params={'scale': 1}),
        'd_global_episode': RewardsTermCfg(kind=base.kind, scope='global', weight=3, params={'scale': 1}),
    }
    config = SimpleNamespace(rewards=RewardsCfg(terms=terms))
    hook = build_episode_reward_fn(config, reward_registry=registry)
    assert seen == [('d_global_episode', 1), ('c_local_episode', 1)]
    cell = Buffer(jnp.ones((4, 1, 3)), jnp.ones((4, 1, 3, 2)).at[..., 1].set(0))
    glob = Buffer(jnp.ones((4, 1)), jnp.ones((4, 1, 2)).at[..., 1].set(0))
    types, glob = jax.jit(lambda a, g: hook(a, g, None))({'A': cell}, glob)
    np.testing.assert_allclose(types['A'].rewards, 3)
    np.testing.assert_allclose(glob.rewards, 4)
    np.testing.assert_allclose(types['A'].reward_terms.sum(-1), types['A'].rewards)
    np.testing.assert_allclose(glob.reward_terms.sum(-1), glob.rewards)
    # An individual-only episode configuration must also produce a hook.
    config.rewards.terms = {'c_local_episode': terms['c_local_episode']}
    assert build_episode_reward_fn(config, reward_registry=registry) is not None
