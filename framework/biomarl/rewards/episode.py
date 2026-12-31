# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from biomarl.train.rollout_buffers import (
    EpisodeGlobalBuffer,
    EpisodeTypeBuffers,
)

from .terms.common import term_scope
from .terms.global_reward.lyapunov import build_lyapunov_population_episode_reward_from_config
from .terms.global_reward.population_correlation import build_population_correlation_episode_reward_from_config

if TYPE_CHECKING:
    from .registry import RewardRegistry


EpisodeRewardFn = Callable[
    [EpisodeTypeBuffers, EpisodeGlobalBuffer, Any],
    tuple[EpisodeTypeBuffers, EpisodeGlobalBuffer],
]
EpisodeRewardBuilder = Callable[[Any, str, Any, int], Optional[EpisodeRewardFn]]


def _term_int(term: Any, name: str, default: int) -> int:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    return int(default if value is None else value)


def _reward_burn_in(exp_cfg: Any, term: Any) -> int:
    rewards_cfg = getattr(exp_cfg, "rewards", None)
    default = int(getattr(rewards_cfg, "burn_in_steps", 0) or 0)
    return max(_term_int(term, "burn_in_steps", default), 0)


def _population_correlation_minimum_horizon(exp_cfg: Any, term: Any) -> int:
    return max(_term_int(term, "window", 32), _reward_burn_in(exp_cfg, term) + 1)


def _lyapunov_minimum_horizon(exp_cfg: Any, term: Any) -> int:
    embedding = max(_term_int(term, "embedding_dim", 2), 1)
    delay = max(_term_int(term, "delay", 1), 1)
    prediction = max(_term_int(term, "prediction_horizon", 1), 1)
    theiler = max(_term_int(term, "theiler_window", 1), 0)
    estimator_minimum = (embedding - 1) * delay + prediction + theiler + 2
    return max(
        _term_int(term, "window", 64),
        estimator_minimum,
        _reward_burn_in(exp_cfg, term) + 1,
    )


EPISODE_REWARD_BUILDERS: Dict[str, EpisodeRewardBuilder] = {
    "lyapunov_population": build_lyapunov_population_episode_reward_from_config,
    "population_correlation": build_population_correlation_episode_reward_from_config,
}

EPISODE_MINIMUM_HORIZONS: Dict[str, Callable[[Any, Any], int]] = {
    "lyapunov_population": _lyapunov_minimum_horizon,
    "population_correlation": _population_correlation_minimum_horizon,
}


def build_episode_reward_fn(
    exp_cfg: Any,
    *,
    reward_registry: "RewardRegistry | None" = None,
) -> Optional[EpisodeRewardFn]:
    """Build a composed post-rollout reward hook from configured reward terms."""
    # Local import avoids a construction cycle: the built-in registry consumes
    # ``EPISODE_REWARD_BUILDERS`` while this function consumes the registry.
    from .registry import builtin_reward_registry, resolve_reward_registry

    effective_registry = resolve_reward_registry(
        getattr(exp_cfg, "rewards", None),
        reward_registry=reward_registry or builtin_reward_registry,
    )
    terms = getattr(getattr(exp_cfg, "rewards", None), "terms", None)
    if not isinstance(terms, dict) or not terms:
        return None

    hooks: List[EpisodeRewardFn] = []
    # Each reward stream owns a separately sorted term axis. Keep global hooks
    # first for compatibility; individual hooks can replace per-cell rewards
    # through the same trainer-neutral return contract, before either GAE pass.
    for scope in ("global", "individual"):
        scoped_terms = [
            name for name in sorted(terms)
            if (term_scope(terms[name]) == "global") == (scope == "global")
        ]
        for term_index, term_name in enumerate(scoped_terms):
            definition = effective_registry.resolve(term_name, terms[term_name])
            builder = definition.episode_builder
            if builder is None:
                continue
            hook = builder(exp_cfg, term_name, terms[term_name], term_index)
            if hook is not None:
                hooks.append(hook)

    if not hooks:
        return None
    if len(hooks) == 1:
        return hooks[0]

    def _episode_reward(traj_by_t, traj_global, env_state):
        for hook in hooks:
            traj_by_t, traj_global = hook(traj_by_t, traj_global, env_state)
        return traj_by_t, traj_global

    return _episode_reward
