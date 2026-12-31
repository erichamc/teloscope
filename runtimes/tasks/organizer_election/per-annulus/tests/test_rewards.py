# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp

from teloscope_organizer_election.rewards import (
    OneBPerAnnulusParams,
    _global_handler,
    _persistent_organizer_reward,
    reward_provider,
)


class Term:
    weight = 1.0
    params = OneBPerAnnulusParams(
        organizer_type="B", centers=((2.5, 5.0), (7.5, 5.0)), island_radius=2.0
    )


def _signals(positions):
    return {
        "pos": {"B": jnp.asarray(positions, dtype=jnp.float32)},
        "alive": {"B": jnp.ones((len(positions),), dtype=jnp.float32)},
        "world_size": (10.0, 10.0),
    }


def test_exactly_one_b_per_annulus_is_rewarded_under_jit():
    score = jax.jit(_global_handler, static_argnums=(0, 2))(
        Term(), _signals(((2.5, 5.0), (7.5, 5.0))), ("A", "B")
    )
    assert float(score) == 1.0


def test_zero_or_duplicate_b_per_annulus_is_not_rewarded():
    assert float(_global_handler(Term(), _signals(((2.5, 5.0),)), ("A", "B"))) == 0.0
    assert float(
        _global_handler(
            Term(),
            _signals(((2.5, 5.0), (2.8, 5.0), (7.5, 5.0))),
            ("A", "B"),
        )
    ) == 0.0


def _persistence_reward(exact_reward, life_ids, alive, done=None):
    exact_reward = jnp.asarray(exact_reward, dtype=jnp.float32)[:, None]
    life_ids = jnp.asarray(life_ids, dtype=jnp.int32)[:, None, :]
    alive = jnp.asarray(alive, dtype=jnp.bool_)[:, None, :]
    if done is None:
        done = jnp.zeros(exact_reward.shape, dtype=jnp.bool_)
    else:
        done = jnp.asarray(done, dtype=jnp.bool_)[:, None]
    return jax.jit(
        lambda rewards, ids, masks, terminals: _persistent_organizer_reward(
            rewards,
            ids,
            masks,
            terminals,
            expected_count=2,
        )
    )(exact_reward, life_ids, alive, done)[:, 0]


def test_same_b_lives_remain_rewarded_across_episode():
    reward = _persistence_reward(
        [1.0, 1.0, 1.0, 1.0],
        [[10, 20, 0], [10, 20, 0], [10, 20, 0], [10, 20, 0]],
        [[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]],
    )
    assert jnp.array_equal(reward, jnp.ones((4,), dtype=jnp.float32))


def test_switch_frame_is_unrewarded_but_new_b_can_earn_by_persisting():
    reward = _persistence_reward(
        [1.0, 1.0, 1.0, 1.0],
        [[10, 20, 0], [11, 20, 0], [11, 20, 0], [11, 20, 0]],
        [[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]],
    )
    assert jnp.array_equal(reward, jnp.asarray([1.0, 0.0, 1.0, 1.0]))


def test_each_switch_loses_only_its_own_frame():
    reward = _persistence_reward(
        [1.0, 1.0, 1.0, 1.0],
        [[10, 20, 0], [11, 20, 0], [11, 21, 0], [11, 21, 0]],
        [[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]],
    )
    assert jnp.array_equal(reward, jnp.asarray([1.0, 0.0, 0.0, 1.0]))


def test_extra_b_suppresses_reward_without_replacing_locked_organizers():
    reward = _persistence_reward(
        [1.0, 0.0, 1.0],
        [[10, 20, 0], [10, 20, 30], [10, 20, 0]],
        [[1, 1, 0], [1, 1, 1], [1, 1, 0]],
    )
    assert jnp.array_equal(reward, jnp.asarray([1.0, 0.0, 1.0]))


def test_first_exact_selection_can_occur_late_and_terminal_resets_identity():
    reward = _persistence_reward(
        [0.0, 1.0, 1.0, 1.0],
        [[10, 0, 0], [10, 20, 0], [11, 21, 0], [11, 21, 0]],
        [[1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]],
        done=[0, 1, 0, 0],
    )
    assert jnp.array_equal(reward, jnp.asarray([0.0, 1.0, 1.0, 1.0]))


def test_provider_declares_episode_semantics_and_minimum_horizon():
    provider = reward_provider()
    definition = provider.definitions[0]
    assert provider.version == "0.3.3"
    assert definition.semantic_version == "2"
    assert definition.episode_builder is not None
    assert definition.minimum_horizon == 2
