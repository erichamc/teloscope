# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.rewards import builtin_reward_registry
from biomarl.rewards.compose import compose_global_reward
from biomarl.utils.validate import validate_experiment_file
from teloscope_organizer_election.rewards import reward_provider


ROOT = Path(__file__).resolve().parents[1]


def test_canonical_shaping_fades_to_zero_and_stays_zero():
    registry = builtin_reward_registry.extend(reward_provider())
    cfg = validate_experiment_file(
        ROOT / "configs/organizer_election_basic_environment.yaml",
        reward_registry=registry,
    )
    signals = {
        "world_size": (10.0, 10.0),
        "pos": {"B": jnp.array([[2.5, 5.0], [7.5, 5.0]])},
        "alive": {"B": jnp.ones(2, dtype=bool)},
        "alive_prev": {"B": jnp.ones(2, dtype=bool)},
        "differentiate_parent": {"B": jnp.zeros(2, dtype=bool)},
    }

    @jax.jit
    def score(update):
        return compose_global_reward(
            cfg.rewards.terms, signals, ("A", "B"), (),
            schedule_step_idx=update, reward_registry=registry,
        )

    for update, expected in ((0, 2.0), (256, 1.5), (512, 1.0), (513, 1.0), (1024, 1.0)):
        total, terms = score(jnp.int32(update))
        np.testing.assert_allclose(total, expected)
        np.testing.assert_allclose(terms["per_annulus_persistence"], 1.0)
        np.testing.assert_allclose(terms["local_shaping"], expected - 1.0)
