# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from teloscope_spot_spacing.rewards import (
    IsolatedBSpotsParams,
    TASK_KIND_ISOLATED_B_SPOTS,
    _isolated_b_spot_components,
    reward_provider,
)


def _line_signals(labels: str):
    positions = np.column_stack(
        (np.arange(len(labels), dtype=np.float32), np.zeros(len(labels), np.float32))
    )
    result = {"pos": {}, "alive": {}, "cell_radius": {}, "world_size": (20.0, 20.0)}
    for type_name in ("A", "B"):
        alive = np.asarray([label == type_name for label in labels], dtype=np.float32)
        result["pos"][type_name] = jnp.asarray(positions)
        result["alive"][type_name] = jnp.asarray(alive)
        result["cell_radius"][type_name] = jnp.full(len(labels), 0.25)
    slots = len(labels)
    result["type_slices"] = {"A": (0, slots), "B": (slots, 2 * slots)}
    result["alive_prev"] = dict(result["alive"])
    result["differentiate_parent"] = {
        "A": jnp.zeros(slots, dtype=jnp.bool_),
        "B": jnp.zeros(slots, dtype=jnp.bool_),
    }
    result["neighbors_prev_idx"] = {
        "A": jnp.zeros((slots, 2), dtype=jnp.int32),
        "B": jnp.zeros((slots, 2), dtype=jnp.int32),
    }
    result["neighbors_prev_mask"] = {
        "A": jnp.zeros((slots, 2), dtype=jnp.bool_),
        "B": jnp.zeros((slots, 2), dtype=jnp.bool_),
    }
    return result


def test_isolated_b_spots_count_only_b_cells_with_all_a_neighbors():
    term = SimpleNamespace(
        params=IsolatedBSpotsParams(contact_padding=0.6), weight=1.0
    )
    two_spots = _isolated_b_spot_components(term, _line_signals("ABABA"))
    one_spot = _isolated_b_spot_components(term, _line_signals("AABAA"))
    adjacent_b = _isolated_b_spot_components(term, _line_signals("ABBAA"))
    all_a = _isolated_b_spot_components(term, _line_signals("AAAAA"))

    assert float(two_spots["spot_count"]) == 2.0
    assert np.isclose(float(two_spots["score"]), 0.4)
    assert np.isclose(float(one_spot["score"]), 0.2)
    assert float(adjacent_b["score"]) == 0.0
    assert float(all_a["score"]) == 0.0
    assert bool(
        jnp.isfinite(
            jax.jit(
                lambda: _isolated_b_spot_components(
                    term, _line_signals("ABABA")
                )["score"]
            )()
        )
    )


def test_isolated_b_spot_penalizes_exact_qualifying_b_to_a_state_change():
    term = SimpleNamespace(
        params=IsolatedBSpotsParams(contact_padding=0.6), weight=1.0
    )
    signals = _line_signals("AAAAA")
    signals["alive_prev"] = _line_signals("AABAA")["alive"]
    signals["differentiate_parent"]["B"] = (
        signals["differentiate_parent"]["B"].at[2].set(True)
    )
    signals["neighbors_prev_idx"]["B"] = (
        signals["neighbors_prev_idx"]["B"].at[2].set(jnp.asarray([1, 3]))
    )
    signals["neighbors_prev_mask"]["B"] = (
        signals["neighbors_prev_mask"]["B"].at[2].set(True)
    )

    components = _isolated_b_spot_components(term, signals)
    assert float(components["state_change_count"]) == 1.0
    assert np.isclose(float(components["state_change_penalty"]), 0.01)
    assert np.isclose(float(components["score"]), -0.01)


def test_provider_publishes_cell_type_spot_reward():
    definition = next(
        item
        for item in reward_provider().definitions
        if item.kind == TASK_KIND_ISOLATED_B_SPOTS
    )
    assert definition.semantic_version == "1"
    assert definition.episode_builder is None
    assert definition.signal_requirements == frozenset({"previous_neighbors"})
