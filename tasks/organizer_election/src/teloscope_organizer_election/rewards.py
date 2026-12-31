# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Persistent per-annulus organizer reward for Organizer election."""
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider

TASK_PROVIDER = "teloscope.organizer-election"
TASK_KIND = f"{TASK_PROVIDER}.one_b_per_annulus"


@dataclass(frozen=True)
class OneBPerAnnulusParams:
    organizer_type: str
    centers: tuple[tuple[float, float], ...]
    island_radius: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "organizer_type", str(self.organizer_type))
        object.__setattr__(self, "centers", tuple(tuple(float(v) for v in center) for center in self.centers))
        object.__setattr__(self, "island_radius", float(self.island_radius))


def _global_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    """Return one only when every fixed annular island contains exactly one B.

    The cell islands are stationary, so fixed centers are an immutable hidden
    assay definition rather than an actor-visible cue.  The all-islands product
    rejects the otherwise trivial global solution of choosing a B in just one
    annulus.
    """
    params = term.params
    positions = jnp.asarray(signals["pos"][params.organizer_type], dtype=jnp.float32)
    alive = jnp.asarray(signals["alive"][params.organizer_type], dtype=jnp.float32)
    centers = jnp.asarray(params.centers, dtype=jnp.float32)
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - centers[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    in_island = jnp.sum(jnp.square(delta), axis=-1) <= params.island_radius**2
    counts = jnp.sum(alive[:, None] * in_island.astype(jnp.float32), axis=0)
    correct = jnp.all(counts == jnp.asarray(1.0, dtype=jnp.float32))
    return jnp.asarray(term.weight, dtype=jnp.float32) * correct.astype(jnp.float32)


def _persistent_organizer_reward(
    exact_reward: jnp.ndarray,
    post_life_id: jnp.ndarray,
    post_alive: jnp.ndarray,
    done_env: jnp.ndarray,
    *,
    expected_count: int,
) -> jnp.ndarray:
    """Reward exact organizer states while penalizing identity switches.

    A B ``life_id`` ends when that cell differentiates out of B, even though
    the replacement cell inherits its clone identity.  The first exact state
    earns reward and establishes the reference identities.  A later exact
    state with different B lives earns zero on that switch frame and becomes
    the new reference; it can earn reward on subsequent exact frames if it
    persists.  Non-exact frames earn zero and do not erase the last reference.
    """
    exact_reward = jnp.asarray(exact_reward, dtype=jnp.float32)
    post_life_id = jnp.asarray(post_life_id, dtype=jnp.int32)
    post_alive = jnp.asarray(post_alive, dtype=jnp.bool_)
    done_env = jnp.asarray(done_env, dtype=jnp.bool_)
    organizer_count = int(expected_count)
    sentinel = jnp.asarray(jnp.iinfo(jnp.int32).max, dtype=jnp.int32)
    env_count = exact_reward.shape[1]

    selected0 = jnp.zeros((env_count,), dtype=jnp.bool_)
    reference_ids0 = jnp.zeros((env_count, organizer_count), dtype=jnp.int32)

    def _step(carry, inputs):
        selected, reference_ids = carry
        raw_reward, life_id, alive, terminal = inputs
        alive_count = jnp.sum(alive.astype(jnp.int32), axis=-1)
        current_ids = jnp.sort(jnp.where(alive, life_id, sentinel), axis=-1)[
            ..., :organizer_count
        ]
        exact = (raw_reward > 0.0) & (alive_count == organizer_count)
        first_selection = (~selected) & exact
        same_reference = exact & selected & jnp.all(
            current_ids == reference_ids, axis=-1
        )
        reward = jnp.where(
            first_selection | same_reference,
            raw_reward,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        # An exact switch is deliberately unrewarded, then becomes the new
        # reference so persistence of the new organizer can earn future reward.
        reference_ids = jnp.where(exact[:, None], current_ids, reference_ids)
        selected = selected | exact

        # ``terminal`` is after this transition, so the terminal reward belongs
        # to the current episode and state is reset only for the next step.
        selected_next = jnp.where(terminal, False, selected)
        reference_ids_next = jnp.where(terminal[:, None], 0, reference_ids)
        return (selected_next, reference_ids_next), reward

    _, reward = jax.lax.scan(
        _step,
        (selected0, reference_ids0),
        (exact_reward, post_life_id, post_alive, done_env),
    )
    return reward


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _episode_builder(_experiment: Any, _term_name: str, term: Any, term_index: int):
    params = _term_value(term, "params", {})
    organizer_type = str(_term_value(params, "organizer_type"))
    expected_count = len(tuple(_term_value(params, "centers", ())))

    def _episode_reward(traj_by_t, traj_global, _env_state):
        organizer = traj_by_t[organizer_type]
        post_life_id = jnp.concatenate(
            [organizer.life_id[1:], organizer.life_id_last[None, ...]], axis=0
        )
        post_alive = jnp.concatenate(
            [organizer.alive[1:], organizer.alive_last[None, ...]], axis=0
        )
        reward_terms = traj_global.reward_terms.astype(jnp.float32)
        exact_reward = reward_terms[..., int(term_index)]
        persistent_reward = _persistent_organizer_reward(
            exact_reward,
            post_life_id,
            post_alive,
            traj_global.done_env,
            expected_count=expected_count,
        )
        reward_terms = reward_terms.at[..., int(term_index)].set(persistent_reward)
        traj_global = traj_global.replace(
            rewards=(
                traj_global.rewards.astype(jnp.float32)
                - exact_reward
                + persistent_reward
            ),
            reward_terms=reward_terms,
        )
        return traj_by_t, traj_global

    return _episode_reward


def _validate(experiment: Any, instance_name: str, term: Any, params: OneBPerAnnulusParams) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional assay")
    if params.organizer_type not in experiment.types:
        raise ValueError(f"{context}.organizer_type references an unknown type")
    if not experiment.types[params.organizer_type].trainable:
        raise ValueError(f"{context}.organizer_type must be trainable for episode identity tracking")
    if not params.centers or any(len(center) != 2 for center in params.centers):
        raise ValueError(f"{context}.centers must contain at least one 2-D island center")
    if params.island_radius <= 0.0:
        raise ValueError(f"{context}.island_radius must be > 0")
    if len(params.centers) > experiment.types[params.organizer_type].max_agents:
        raise ValueError(f"{context}.centers exceeds organizer_type max_agents")
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")



def _local_shaping_handler(term, signals, _types):
    """Local count quality plus same-B retention, without a joint-island gate.

    This task has no births/deaths. A current B in a previously occupied slot
    is the same B only if that slot did not differentiate out during the step;
    the latter check excludes same-step slot reuse by a new B.
    """
    params = term.params
    t = params.organizer_type
    pos = jnp.asarray(signals["pos"][t], dtype=jnp.float32)
    alive = jnp.asarray(signals["alive"][t], dtype=jnp.bool_)
    delta = pos[:, None, :] - jnp.asarray(params.centers)[None, :, :]
    size = jnp.asarray(signals["world_size"][:2])
    delta = delta - size * jnp.round(delta / size)
    member = (jnp.sum(delta ** 2, axis=-1) <= params.island_radius ** 2) & alive[:, None]
    counts = jnp.sum(member, axis=0)
    same_b = (alive & jnp.asarray(signals["alive_prev"][t], dtype=jnp.bool_)
              & ~jnp.asarray(signals["differentiate_parent"][t], dtype=jnp.bool_))
    retained = (counts == 1) & (jnp.sum(member & same_b[:, None], axis=0) == 1)
    count_quality = jnp.where(counts > 0, 1.0 / jnp.maximum(counts, 1), 0.0)
    return jnp.asarray(term.weight, dtype=jnp.float32) * jnp.mean(
        0.25 * count_quality + 0.75 * retained.astype(jnp.float32))


def _validate_shaping(experiment, instance_name, term, params):
    _validate(experiment, instance_name, term, params)
    for cfg in experiment.types.values():
        if cfg.actions.proliferation.enabled or cfg.actions.death.enabled:
            raise ValueError("Local organizer shaping requires disabled policy birth/death")
        if cfg.perturbations.death_prob or cfg.perturbations.proliferation_prob:
            raise ValueError("Local organizer shaping requires disabled basal birth/death")



def _per_annulus_persistent_reward(post_pos, post_life_id, post_alive, done_env,
                                   *, centers, radius, world_size, weight):
    """Average independently persistent organizer scores over fixed annuli."""
    delta = post_pos[..., :, None, :] - jnp.asarray(centers)
    size = jnp.asarray(world_size)
    delta = delta - size * jnp.round(delta / size)
    member = (jnp.sum(delta ** 2, axis=-1) <= radius ** 2) & post_alive[..., :, None]
    scores = []
    for island in range(len(centers)):
        island_alive = member[..., island]
        exact = (jnp.sum(island_alive, axis=-1) == 1).astype(jnp.float32) * weight
        scores.append(_persistent_organizer_reward(
            exact, post_life_id, island_alive, done_env, expected_count=1))
    return jnp.mean(jnp.stack(scores, axis=-1), axis=-1)


def _per_annulus_handler(term, signals, _types):
    params = term.params
    pos = jnp.asarray(signals["pos"][params.organizer_type])
    alive = jnp.asarray(signals["alive"][params.organizer_type], dtype=jnp.bool_)
    delta = pos[:, None, :] - jnp.asarray(params.centers)
    size = jnp.asarray(signals["world_size"][:2])
    delta = delta - size * jnp.round(delta / size)
    member = (jnp.sum(delta ** 2, axis=-1) <= params.island_radius ** 2) & alive[:, None]
    return term.weight * jnp.mean((jnp.sum(member, axis=0) == 1).astype(jnp.float32))


def _per_annulus_episode_builder(experiment, _term_name, term, term_index):
    params = _term_value(term, "params", {})
    organizer_type = str(_term_value(params, "organizer_type"))
    centers = tuple(_term_value(params, "centers"))
    radius = float(_term_value(params, "island_radius"))
    weight = float(_term_value(term, "weight", 1.0))
    world_size = tuple(experiment.world.size[:2])

    def _episode_reward(traj_by_t, traj_global, _env_state):
        organizer = traj_by_t[organizer_type]
        if organizer.post_pos is None:
            raise ValueError("Independent annulus persistence requires post_pos rollout geometry")
        post_ids = jnp.concatenate([organizer.life_id[1:], organizer.life_id_last[None]], axis=0)
        post_alive = jnp.concatenate([organizer.alive[1:], organizer.alive_last[None]], axis=0)
        persistent = _per_annulus_persistent_reward(
            organizer.post_pos, post_ids, post_alive, traj_global.done_env,
            centers=centers, radius=radius, world_size=world_size, weight=weight)
        terms = traj_global.reward_terms.astype(jnp.float32)
        raw = terms[..., int(term_index)]
        return traj_by_t, traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw + persistent,
            reward_terms=terms.at[..., int(term_index)].set(persistent))
    return _episode_reward


def _validate_per_annulus(experiment, instance_name, term, params):
    _validate(experiment, instance_name, term, params)
    # This objective is constant; the separate shaping term owns its schedule.
    if _term_value(_term_value(term, "weight_schedule", {}), "enabled", False):
        raise ValueError("Independent annulus persistence does not support scheduled weights")

def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.3.3",
        definitions=(RewardDefinition(
            kind=TASK_KIND,
            provider=TASK_PROVIDER,
            supported_scopes=frozenset({"global"}),
            global_handler=_global_handler,
            episode_builder=_episode_builder,
            validator=_validate,
            minimum_horizon=2,
            parameter_type=OneBPerAnnulusParams,
            semantic_version="2",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.local_organizer_shaping",
            provider=TASK_PROVIDER,
            supported_scopes=frozenset({"global"}),
            global_handler=_local_shaping_handler,
            validator=_validate_shaping,
            parameter_type=OneBPerAnnulusParams,
            semantic_version="1",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.per_annulus_persistence",
            provider=TASK_PROVIDER,
            supported_scopes=frozenset({"global"}),
            global_handler=_per_annulus_handler,
            episode_builder=_per_annulus_episode_builder,
            validator=_validate_per_annulus,
            minimum_horizon=2,
            parameter_type=OneBPerAnnulusParams,
            semantic_version="1",
        )),
    )
