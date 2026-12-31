# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.agents.policies.packer import RATE_ORDER
from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    TypePerturbationsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.action_scoring import (
    LIFECYCLE_BIRTH_BIT,
    LIFECYCLE_DEATH_BIT,
    LIFECYCLE_DIFFERENTIATE_BIT,
)


def _agent_type(
    name,
    *,
    init_count,
    max_agents,
    proliferation=False,
    death=False,
    differentiate=False,
    differentiate_targets=(),
    stem=False,
    min_division_time=0.0,
    min_death_time=0.0,
    lifecycle_mutation=None,
):
    mutation_cfg = {}
    if lifecycle_mutation is not None:
        mutation_cfg["lifecycle"] = lifecycle_mutation
    return AgentTypeCfg(
        name=name,
        max_agents=max_agents,
        init_count=init_count,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=max(1, max_agents)),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation={
                "enabled": proliferation,
                "min_division_time": min_division_time,
                "min_division_time_unit": "hour",
            },
            death={
                "enabled": death,
                "min_death_time": min_death_time,
                "min_death_time_unit": "hour",
            },
            differentiate=differentiate,
            differentiate_targets=list(differentiate_targets),
            stem=stem,
        ),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations=mutation_cfg,
        ),
    )


def _env(types):
    return BioMAREnv(
        ExperimentCfg(
            world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
            types=types,
            rewards=RewardsCfg(terms={}),
        )
    )


def _action_spans(type_static):
    offset = 0
    spans = {}
    for name in [*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"]:
        width = int(type_static.action_dims.get(name, 0))
        spans[name] = slice(offset, offset + width)
        offset += width
    return spans


def _zero_actions(env):
    return {
        name: jnp.zeros(
            (type_static.N, int(sum(type_static.action_dims.values()))),
            dtype=jnp.float32,
        )
        for name, type_static in env.type_static.items()
    }


def _has_bit(bits, bit):
    return (np.asarray(bits, dtype=np.uint8) & np.uint8(bit)) != 0


def _assert_state_trees_equal(left, right):
    left_leaves = jax.tree_util.tree_leaves(left)
    right_leaves = jax.tree_util.tree_leaves(right)
    assert len(left_leaves) == len(right_leaves)
    for left_leaf, right_leaf in zip(left_leaves, right_leaves):
        np.testing.assert_array_equal(np.asarray(left_leaf), np.asarray(right_leaf))


def test_lifecycle_score_bits_follow_refractory_boundaries():
    env = _env(
        {
            "A": _agent_type(
                "A",
                init_count=1,
                max_agents=2,
                proliferation=True,
                death=True,
                min_division_time=3.0,
                min_death_time=3.0,
            )
        }
    )
    actions = _zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["A"]

    def with_elapsed(value):
        updated = pop.replace(
            division_elapsed=jnp.where(
                pop.alive,
                jnp.full_like(pop.division_elapsed, value),
                pop.division_elapsed,
            ),
            death_elapsed=jnp.where(
                pop.alive,
                jnp.full_like(pop.death_elapsed, value),
                pop.death_elapsed,
            ),
        )
        return state.replace(pops={**state.pops, "A": updated})

    _, blocked = env.step_core_trusted_with_lifecycle_scores(
        with_elapsed(2.999),
        actions,
        score_types=("A",),
    )
    _, ready = env.step_core_trusted_with_lifecycle_scores(
        with_elapsed(3.0),
        actions,
        score_types=("A",),
    )

    assert not np.any(_has_bit(blocked["A"], LIFECYCLE_BIRTH_BIT))
    assert not np.any(_has_bit(blocked["A"], LIFECYCLE_DEATH_BIT))
    alive = np.asarray(pop.alive, dtype=bool)
    np.testing.assert_array_equal(
        _has_bit(ready["A"], LIFECYCLE_BIRTH_BIT),
        alive,
    )
    np.testing.assert_array_equal(
        _has_bit(ready["A"], LIFECYCLE_DEATH_BIT),
        alive,
    )


def test_policy_death_releases_same_step_birth_capacity_and_metadata_preserves_transition():
    env = _env(
        {
            "A": _agent_type(
                "A",
                init_count=2,
                max_agents=2,
                proliferation=True,
                death=True,
            )
        }
    )
    ts = env.type_static["A"]
    spans = _action_spans(ts)
    actions = _zero_actions(env)
    actions["A"] = actions["A"].at[1, spans["p_birth"]].set(1.0)
    _, state = env.reset(jax.random.PRNGKey(1))

    _, full_bits = env.step_core_trusted_with_lifecycle_scores(
        state,
        actions,
        score_types=("A",),
    )
    assert not np.any(_has_bit(full_bits["A"], LIFECYCLE_BIRTH_BIT))

    death_then_birth = dict(actions)
    death_then_birth["A"] = death_then_birth["A"].at[
        0, spans["p_die"]
    ].set(1.0)
    next_with_metadata, score_bits = env.step_core_trusted_with_lifecycle_scores(
        state,
        death_then_birth,
        score_types=("A",),
    )
    next_without_metadata = env.step_core_trusted(state, death_then_birth)

    birth_active = _has_bit(score_bits["A"], LIFECYCLE_BIRTH_BIT)
    death_active = _has_bit(score_bits["A"], LIFECYCLE_DEATH_BIT)
    np.testing.assert_array_equal(birth_active, np.asarray([False, True]))
    # Unconditionally active death is reconstructed from the existing alive
    # mask by MAPPO and is intentionally absent from dynamic metadata.
    np.testing.assert_array_equal(death_active, np.asarray([False, False]))
    assert int(np.asarray(next_with_metadata.pops["A"].alive).sum()) == 2
    _assert_state_trees_equal(next_with_metadata, next_without_metadata)


def test_stem_fate_is_scored_for_effective_pinned_birth_while_birth_and_death_are_masked():
    lifecycle_override = {
        "per_agent_prob": 1.0,
        "per_step_prob": 1.0,
        "timing": "initialized",
        "p_birth": 1.0,
        "p_die": 0.0,
    }
    env = _env(
        {
            "A": _agent_type(
                "A",
                init_count=1,
                max_agents=2,
                proliferation=True,
                death=True,
                differentiate=True,
                differentiate_targets=("B",),
                stem=True,
                lifecycle_mutation=lifecycle_override,
            ),
            "B": _agent_type("B", init_count=0, max_agents=1),
        }
    )
    ts = env.type_static["A"]
    spans = _action_spans(ts)
    actions = _zero_actions(env)
    fate = jnp.zeros((1, ts.action_dims["p_differentiate"]), dtype=jnp.float32)
    b_local_idx = ts.differentiate_child_types.index("B")
    fate = fate.at[0, b_local_idx].set(1.0)
    actions["A"] = actions["A"].at[:, spans["p_differentiate"]].set(fate)

    _, state = env.reset(jax.random.PRNGKey(2))
    next_state, score_bits = env.step_core_trusted_with_lifecycle_scores(
        state,
        actions,
        score_types=("A",),
    )

    bits = score_bits["A"]
    assert not np.any(_has_bit(bits, LIFECYCLE_BIRTH_BIT))
    assert not np.any(_has_bit(bits, LIFECYCLE_DEATH_BIT))
    assert np.any(_has_bit(bits, LIFECYCLE_DIFFERENTIATE_BIT))
    assert int(np.asarray(next_state.pops["B"].alive).sum()) == 1


def test_replacement_fate_requires_non_birth_candidate_and_nonself_capacity():
    def build_env(child_count):
        return _env(
            {
                "A": _agent_type(
                    "A",
                    init_count=1,
                    max_agents=2,
                    proliferation=True,
                    differentiate=True,
                    differentiate_targets=("B",),
                    stem=False,
                ),
                "B": _agent_type("B", init_count=child_count, max_agents=1),
            }
        )

    env = build_env(child_count=0)
    ts = env.type_static["A"]
    spans = _action_spans(ts)
    actions = _zero_actions(env)
    fate = jnp.zeros((1, ts.action_dims["p_differentiate"]), dtype=jnp.float32)
    b_local_idx = ts.differentiate_child_types.index("B")
    fate = fate.at[0, b_local_idx].set(1.0)
    actions["A"] = actions["A"].at[:, spans["p_differentiate"]].set(fate)
    _, state = env.reset(jax.random.PRNGKey(3))

    _, replacement_bits = env.step_core_trusted_with_lifecycle_scores(
        state,
        actions,
        score_types=("A",),
    )
    assert np.any(
        _has_bit(replacement_bits["A"], LIFECYCLE_DIFFERENTIATE_BIT)
    )

    birth_actions = dict(actions)
    birth_actions["A"] = birth_actions["A"].at[:, spans["p_birth"]].set(1.0)
    _, birth_bits = env.step_core_trusted_with_lifecycle_scores(
        state,
        birth_actions,
        score_types=("A",),
    )
    assert not np.any(_has_bit(birth_bits["A"], LIFECYCLE_DIFFERENTIATE_BIT))

    full_env = build_env(child_count=1)
    full_ts = full_env.type_static["A"]
    full_spans = _action_spans(full_ts)
    full_actions = _zero_actions(full_env)
    full_fate = jnp.zeros(
        (1, full_ts.action_dims["p_differentiate"]),
        dtype=jnp.float32,
    ).at[0, full_ts.differentiate_child_types.index("B")].set(1.0)
    full_actions["A"] = full_actions["A"].at[
        :, full_spans["p_differentiate"]
    ].set(full_fate)
    _, full_state = full_env.reset(jax.random.PRNGKey(4))
    _, full_bits = full_env.step_core_trusted_with_lifecycle_scores(
        full_state,
        full_actions,
        score_types=("A",),
    )
    assert not np.any(
        _has_bit(full_bits["A"], LIFECYCLE_DIFFERENTIATE_BIT)
    )
