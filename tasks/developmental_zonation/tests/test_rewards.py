# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from teloscope_developmental_zonation.rewards import (
    CONTACT_OVERCROWDING_PENALTY_KIND,
    REGIONAL_FATE_ZONATION_KIND,
    REGIONAL_TARGET_COUNT_KIND,
    RESIDUAL_STEM_PENALTY_KIND,
    ContactOvercrowdingPenaltyParams,
    RegionalFateZonationParams,
    ResidualStemPenaltyParams,
    _components,
    _target_count_handler,
    _final_state_diagnostics_builder,
    _contact_overcrowding_components,
    _contact_overcrowding_handler,
    _global_handler,
    _residual_stem_components,
    _residual_stem_handler,
    reward_provider,
)


PARAMS = RegionalFateZonationParams()
TERM = SimpleNamespace(params=PARAMS, weight=1.0)


def _signals(a_counts, b_counts):
    region_x = (1.0, 5.0, 9.0)
    positions_by_type = {}
    alive_by_type = {}
    for name, counts in (("A", a_counts), ("B", b_counts)):
        if sum(counts) > 80:
            raise ValueError(f"synthetic {name} counts exceed configured capacity")
        positions = np.zeros((80, 2), dtype=np.float32)
        alive = np.zeros((80,), dtype=np.float32)
        start = 0
        for x, count in zip(region_x, counts, strict=True):
            stop = start + count
            positions[start:stop, 1] = x
            alive[start:stop] = 1.0
            start = stop
        positions_by_type[name] = jnp.asarray(positions)
        alive_by_type[name] = jnp.asarray(alive)
    return {"pos": positions_by_type, "alive": alive_by_type}


def _score(a_counts, b_counts):
    return float(_components(TERM, _signals(a_counts, b_counts))["score"])


TARGET_A = (6, 15, 24)
TARGET_B = (24, 15, 6)


def test_exact_regional_target_has_unit_score_under_jit():
    score = jax.jit(
        lambda: _global_handler(TERM, _signals(TARGET_A, TARGET_B), ("A", "B"))
    )()
    assert np.isclose(float(score), 1.0)


def test_target_proportional_growth_improves_monotonically_from_empty():
    path = [
        ((0, 0, 0), (0, 0, 0)),
        ((2, 5, 8), (8, 5, 2)),
        ((4, 10, 16), (16, 10, 4)),
        (TARGET_A, TARGET_B),
    ]
    scores = [_score(*counts) for counts in path]
    assert np.all(np.diff(scores) > 0.0)


def test_wrong_region_composition_and_density_score_below_target():
    swapped = _score(TARGET_B, TARGET_A)
    too_dense = _score((8, 20, 32), (32, 20, 8))
    all_a = _score((27, 26, 27), (0, 0, 0))
    single_region_error = _score((7, 15, 24), (23, 15, 6))
    assert max(swapped, too_dense, all_a, single_region_error) < 1.0


def test_region_boundaries_use_requested_x_axis():
    signals = _signals(TARGET_A, TARGET_B)
    # Move one left-region A cell across x=10/3 while preserving y. If the
    # reward accidentally uses axis 0, this would not alter regional counts.
    positions = signals["pos"]["A"].at[0, 1].set(4.0)
    moved = {**signals, "pos": {**signals["pos"], "A": positions}}
    components = _components(TERM, moved)
    np.testing.assert_allclose(np.asarray(components["count_a"]), [5, 16, 24])
    assert float(components["score"]) < 1.0


def test_provider_is_global_only_and_versioned():
    provider = reward_provider()
    definitions = {definition.kind: definition for definition in provider.definitions}
    assert provider.version == "0.3.0"
    assert set(definitions) == {
        REGIONAL_FATE_ZONATION_KIND,
        REGIONAL_TARGET_COUNT_KIND,
        RESIDUAL_STEM_PENALTY_KIND,
        CONTACT_OVERCROWDING_PENALTY_KIND,
    }
    for definition in definitions.values():
        assert definition.semantic_version == "1"
        assert definition.supported_scopes == frozenset({"global"})
        assert definition.individual_handler is None
        if definition.kind in {REGIONAL_FATE_ZONATION_KIND, REGIONAL_TARGET_COUNT_KIND}:
            assert definition.episode_builder is _final_state_diagnostics_builder
        else:
            assert definition.episode_builder is None
    assert definitions[CONTACT_OVERCROWDING_PENALTY_KIND].signal_requirements == (
        frozenset({"contact_counts"})
    )


def _alive_signals(sc1_count, sc2_count):
    return {
        "alive": {
            "SC1": jnp.arange(24) < sc1_count,
            "SC2": jnp.arange(80) < sc2_count,
        }
    }


def test_residual_stem_penalty_is_zero_only_without_stem_cells_and_bounded():
    term = SimpleNamespace(params=ResidualStemPenaltyParams(), weight=0.5)
    penalties = [
        float(
            jax.jit(
                lambda n: _residual_stem_handler(
                    term, _alive_signals(n, 0), ("SC1", "SC2")
                )
            )(count)
        )
        for count in (0, 1, 4, 12, 24)
    ]
    assert penalties[0] == 0.0
    assert np.all(np.diff(penalties) < 0.0)
    assert all(-0.5 < value <= 0.0 for value in penalties)
    components = _residual_stem_components(term, _alive_signals(3, 2))
    assert float(components["residual_count"]) == 5.0


def _crowding_signals(sc1_counts, sc1_alive=None):
    sc1_counts = jnp.asarray(sc1_counts, dtype=jnp.float32)
    if sc1_alive is None:
        sc1_alive = jnp.ones_like(sc1_counts, dtype=jnp.bool_)
    return {
        "alive": {
            "SC1": jnp.asarray(sc1_alive, dtype=jnp.bool_),
            "SC2": jnp.zeros((2,), dtype=jnp.bool_),
            "A": jnp.zeros((2,), dtype=jnp.bool_),
            "B": jnp.zeros((2,), dtype=jnp.bool_),
        },
        "contact_count": {
            "SC1": sc1_counts,
            "SC2": jnp.zeros((2,), dtype=jnp.float32),
            "A": jnp.zeros((2,), dtype=jnp.float32),
            "B": jnp.zeros((2,), dtype=jnp.float32),
        },
    }


def test_contact_overcrowding_penalty_uses_worst_living_local_excess():
    term = SimpleNamespace(params=ContactOvercrowdingPenaltyParams(), weight=0.5)
    evaluate = jax.jit(lambda signals: _contact_overcrowding_handler(term, signals, ()))
    at_limit = _crowding_signals([0, 3, 6])
    one_over = _crowding_signals([0, 7, 6])
    four_over = _crowding_signals([10, 6, 0])
    assert float(evaluate(at_limit)) == 0.0
    one_penalty = float(evaluate(one_over))
    four_penalty = float(evaluate(four_over))
    assert -0.5 < four_penalty < one_penalty < 0.0
    components = _contact_overcrowding_components(term, four_over)
    assert float(components["maximum_contact_count"]) == 10.0


def test_contact_overcrowding_ignores_dead_slots():
    term = SimpleNamespace(params=ContactOvercrowdingPenaltyParams(), weight=0.5)
    signals = _crowding_signals([20, 6], [False, True])
    assert float(_contact_overcrowding_handler(term, signals, ())) == 0.0


# New isolated dev reward: scalar bounds, shape, and the specific developmental
# incentive are tested independently of the diagnostic hook below.
def test_target_count_empty_exact_target_and_overshoot_under_jit_vmap():
    samples = [
        _signals((0, 0, 0), (0, 0, 0)),
        _signals(TARGET_A, TARGET_B),
        _signals((7, 15, 24), TARGET_B),
        _signals((80, 0, 0), (80, 0, 0)),
    ]
    batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *samples)
    evaluate = jax.jit(jax.vmap(lambda signals: _target_count_handler(TERM, signals, ())))
    score = evaluate(batch)
    assert score.shape == (4,)
    np.testing.assert_allclose(score, [0., 1., 89/90, 0.], atol=1e-7)
    weighted = SimpleNamespace(params=PARAMS, weight=.7)
    assert np.isclose(float(_target_count_handler(weighted, samples[1], ())), .7)


def test_target_count_each_first_cell_improves_and_regions_matter():
    for type_index in range(2):
        for region in range(3):
            counts = [[0, 0, 0], [0, 0, 0]]
            counts[type_index][region] = 1
            assert np.isclose(
                float(_target_count_handler(TERM, _signals(*counts), ())), 1/90,
                atol=1e-7,
            )
    # Moving one target A across a boundary creates one deficit and one excess.
    signals = _signals(TARGET_A, TARGET_B)
    signals['pos']['A'] = signals['pos']['A'].at[0, 1].set(4.)
    assert np.isclose(float(_target_count_handler(TERM, signals, ())), 88/90)
    # Orthogonal y translation must not affect an x-zonation score.
    signals['pos'] = {t: pos.at[:, 0].set(8.) for t, pos in signals['pos'].items()}
    assert np.isclose(float(_target_count_handler(TERM, signals, ())), 88/90)


def _diagnostic_fixture():
    from flax import struct

    @struct.dataclass
    class Population:
        pos: object
        alive: object

    @struct.dataclass
    class State:
        pops: object
        step_idx: object

    @struct.dataclass
    class GlobalBuffer:
        rewards: object
        reward_terms: object
        done_env: object
        episode_diagnostics: object

    signals = [_signals(TARGET_A, TARGET_B), _signals((0, 0, 0), (0, 0, 0))]
    populations = {
        name: Population(
            pos=jnp.stack([s['pos'][name] for s in signals]),
            alive=jnp.stack([s['alive'][name] for s in signals]),
        ) for name in ('A', 'B')
    }
    populations['SC1'] = Population(jnp.zeros((2, 8, 2)), jnp.ones((2, 8)))
    state = State(populations, jnp.array([512, 512]))
    global_buffer = GlobalBuffer(
        rewards=jnp.arange(1024, dtype=jnp.float32).reshape(512, 2),
        reward_terms=jnp.arange(3072, dtype=jnp.float32).reshape(512, 2, 3),
        done_env=jnp.zeros((512, 2), dtype=bool).at[-1].set(True),
        episode_diagnostics={'existing': jnp.array([2., 3.])},
    )
    hook = _final_state_diagnostics_builder(
        SimpleNamespace(types={'A': None, 'B': None, 'SC1': None}), 'zonation',
        SimpleNamespace(params=PARAMS, weight=123.), 0,
    )
    return state, global_buffer, hook


def test_final_diagnostics_jit_uses_batched_state_and_preserves_optimization():
    state, global_buffer, hook = _diagnostic_fixture()
    trajectories = {'sentinel': jnp.array([91., 92.])}
    unchanged, measured = hook(trajectories, global_buffer, state)
    assert unchanged is trajectories
    assert measured.rewards is global_buffer.rewards
    assert measured.reward_terms is global_buffer.reward_terms
    out_trajectories, out = jax.jit(hook)(trajectories, global_buffer, state)
    np.testing.assert_array_equal(out.rewards, global_buffer.rewards)
    np.testing.assert_array_equal(out.reward_terms, global_buffer.reward_terms)
    np.testing.assert_array_equal(out_trajectories['sentinel'], trajectories['sentinel'])
    diagnostics = out.episode_diagnostics
    assert all(value.shape == (2,) for value in diagnostics.values())
    np.testing.assert_array_equal(diagnostics['existing'], [2., 3.])
    np.testing.assert_allclose(diagnostics['final_original_zonation'], [1., .1])
    np.testing.assert_allclose(diagnostics['final_target_count_score'], [1., 0.])
    np.testing.assert_allclose(diagnostics['final_A_count_region_2'], [24., 0.])
    np.testing.assert_allclose(diagnostics['final_B_count_region_0'], [24., 0.])
    np.testing.assert_allclose(diagnostics['final_SC1_alive_count'], [8., 8.])
    np.testing.assert_array_equal(diagnostics['final_developmental_state_valid'], [1., 1.])


def test_final_diagnostics_mark_reset_or_partial_rollouts_invalid_without_zero_scores():
    state, global_buffer, hook = _diagnostic_fixture()
    # First environment ended/reset during the rollout; second did not start at reset.
    interrupted = global_buffer.replace(done_env=global_buffer.done_env.at[10, 0].set(True))
    incomplete = state.replace(step_idx=jnp.array([512, 511]))
    _, out = jax.jit(hook)({}, interrupted, incomplete)
    diagnostics = out.episode_diagnostics
    np.testing.assert_array_equal(diagnostics['final_developmental_state_valid'], [0., 0.])
    assert np.isnan(np.asarray(diagnostics['final_original_zonation'])).all()
    assert np.isnan(np.asarray(diagnostics['final_A_count_region_0'])).all()
    np.testing.assert_array_equal(out.rewards, global_buffer.rewards)


def test_final_diagnostics_accept_nonterminal_final_marker_too():
    state, global_buffer, hook = _diagnostic_fixture()
    buffer = global_buffer.replace(done_env=global_buffer.done_env.at[-1].set(False))
    _, out = jax.jit(hook)({}, buffer, state)
    np.testing.assert_array_equal(out.episode_diagnostics['final_developmental_state_valid'], [1., 1.])
    np.testing.assert_allclose(out.episode_diagnostics['final_original_zonation'], [1., .1])
