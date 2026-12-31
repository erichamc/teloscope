# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import asdict
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import biomarl.envs.adapter.marl_env as marl_env_module
from biomarl.config.schemas import (
    AgentTypeCfg, BiochemChannelsCfg, ExperimentCfg, PhysicsCfg,
    TransientPopulationPulseCfg, TypePerturbationsCfg, WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.perturbations import focal_overlap_mask, sample_focal_center
from biomarl.utils.validate import validate_experiment, validate_experiment_file


def _pulse(kind="disc", **overrides):
    values = dict(enabled=True, kind=kind, x=20.0, y=10.0,
                  interval_steps={"min": 1, "max": 1}, repeat=False)
    if kind == "disc":
        values.update(radius=1.0)
    else:
        values.update(width=2.0, height=2.0)
    return TransientPopulationPulseCfg(**(values | overrides))


def _experiment(pulse):
    return ExperimentCfg(
        world=WorldCfg(dim=2, size=[64.0, 64.0], grid=[8, 8]),
        types={"A": AgentTypeCfg(
            name="A", max_agents=5, init_count=4,
            physics=PhysicsCfg(stationary=True, cell_radius=1.0),
            biochem=BiochemChannelsCfg(tf_dim=2),
            perturbations=TypePerturbationsCfg(transient_population_pulse=pulse),
        )},
    )


def _mask(kind, **kwargs):
    return jax.jit(partial(focal_overlap_mask, kind=kind, **(
        dict(x=20.0, y=10.0, radius=2.0, width=4.0, height=2.0, angle_degrees=0.0) | kwargs
    )))


def test_disc_overlap_uses_cell_extent_tangency_and_yx_coordinates():
    pos = jnp.array([[10., 20.], [10., 23.], [10., 23.01], [10., 24.], [20., 10.]])
    radii = jnp.array([0., 1., 1., 2., 1.])
    np.testing.assert_array_equal(_mask("disc")(pos, radii), [True, True, False, True, False])


def test_rectangle_overlap_edges_corners_and_full_extents():
    pos = jnp.array([[10., 20.], [10., 23.], [10., 23.01],
                     [11.6, 22.6], [11.8, 22.8], [12.01, 20.]])
    np.testing.assert_array_equal(
        _mask("rectangle")(pos, jnp.ones(6)), [True, True, False, True, False, False]
    )


def test_rotated_rectangle_width_points_from_positive_x_toward_positive_y():
    # Positive 45 degrees follows the +x,+y diagonal, with a narrow height.
    pos = jnp.array([[11.2, 21.2], [8.8, 21.2], [11.7, 21.7], [11.6, 21.2]])
    radii = jnp.full(4, 0.1)
    np.testing.assert_array_equal(
        _mask("rectangle", angle_degrees=45., height=0.2)(pos, radii),
        [True, False, False, False],
    )


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
@pytest.mark.parametrize("repeat", [False, True])
def test_focal_pulse_jitted_step_schedule_cleanup_and_repeat(kind, repeat):
    env = BioMAREnv(_experiment(_pulse(kind, repeat=repeat)))
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["A"]
    # Cell 1 overlaps only because its current radius differs from the type default.
    # The inactive slot is inside the region and must never enter the freelist twice.
    positions = jnp.array([[10., 20.], [10., 22.5], [10., 24.], [10., 30.], [10., 20.]])
    state = state.replace(pops={"A": pop.replace(
        pos=positions, cell_radius=jnp.array([1., 2., .25, 1., 1.]),
    )})
    actions = {"A": jnp.zeros((5, sum(env.type_static["A"].action_dims.values())))}
    step = jax.jit(env.step_core)
    before = step(state, actions)
    np.testing.assert_array_equal(before.pops["A"].alive, [True, True, True, True, False])
    after = step(before, actions)
    np.testing.assert_array_equal(after.pops["A"].alive, [False, False, True, True, False])
    assert int(after.pops["A"].alive_count) == 2
    np.testing.assert_array_equal(after.pops["A"].alive_idx[:2], [2, 3])
    assert int(after.freelist["A"].top) == 3
    assert set(np.asarray(after.freelist["A"].stack[:3]).tolist()) == {0, 1, 4}
    np.testing.assert_array_equal(after.pops["A"].pos[:2], np.zeros((2, 2)))
    np.testing.assert_array_equal(after.pops["A"].biochem.tf[:2], np.zeros((2, 2)))
    assert int(after.next_life_id) == int(state.next_life_id)
    assert int(after.pulse_next_step["A"]) == (2 if repeat else 2147483647)
    # Put a survivor in the focal region: a repeating pulse kills it; a one-shot does not.
    after = after.replace(pops={"A": after.pops["A"].replace(
        pos=after.pops["A"].pos.at[2].set(jnp.array([10., 20.])),
    )})
    later = step(after, actions)
    assert int(later.pops["A"].alive_count) == (1 if repeat else 2)
    assert int(later.freelist["A"].top) == (4 if repeat else 3)


@pytest.mark.parametrize("coordinates", [
    {},
    {"x": None, "y": None, "x_range": {"min": 19., "max": 21.},
     "y_range": {"min": 9., "max": 11.}},
])
def test_focal_pulse_vmap_all_and_no_hits_with_type_scope(coordinates):
    cfg = _experiment(_pulse(radius=5.0, **coordinates))
    cfg.types["B"] = AgentTypeCfg(
        name="B", max_agents=1, init_count=1,
        physics=PhysicsCfg(stationary=True, cell_radius=1.0),
        biochem=BiochemChannelsCfg(tf_dim=2),
    )
    env = BioMAREnv(cfg)
    _, state = env.reset(jax.random.PRNGKey(2))
    state = state.replace(step_idx=jnp.asarray(1, dtype=state.step_idx.dtype), pops={
        t: p.replace(pos=jnp.broadcast_to(jnp.array([10., 20.]), p.pos.shape))
        for t, p in state.pops.items()
    })
    missed = state.replace(pops={
        t: p.replace(pos=jnp.full_like(p.pos, 50.)) for t, p in state.pops.items()
    })
    batched = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), state, missed)
    result = jax.jit(jax.vmap(env._apply_perturbations))(batched.rng_key, batched)
    np.testing.assert_array_equal(result.pops["A"].alive_count, [0, 4])
    np.testing.assert_array_equal(result.freelist["A"].top, [5, 1])
    np.testing.assert_array_equal(result.pops["B"].alive_count, [1, 1])


@pytest.mark.parametrize("boundary", ["wrap", "reflect", "clamp"])
def test_focal_region_uses_literal_coordinates_without_periodic_images(boundary):
    cfg = _experiment(_pulse(x=-0.5, y=10.))
    cfg.world.boundary = boundary
    env = BioMAREnv(cfg)
    _, state = env.reset(jax.random.PRNGKey(0))
    state = state.replace(step_idx=jnp.asarray(1), pops={"A": state.pops["A"].replace(
        pos=jnp.array([[10., 0.], [10., 63.5], [10., 20.], [10., 30.], [0., 0.]]),
    )})
    result = env._apply_perturbations(state.rng_key, state)
    np.testing.assert_array_equal(result.pops["A"].alive, [False, True, True, True, False])


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
@pytest.mark.parametrize("coordinates", [
    {},
    {"x": None, "x_range": {"min": -2., "max": 12.}},
    {"y": None, "y_range": {"min": 10., "max": 10.}},
    {"x": None, "y": None, "x_range": {"min": 0., "max": 64.},
     "y_range": {"min": 0., "max": 64.}},
])
def test_focal_pulse_yaml_roundtrip(tmp_path, kind, coordinates):
    cfg = _experiment(_pulse(kind, **coordinates))
    path = tmp_path / "focal.yaml"
    data = asdict(cfg)
    # The constructor retains this legacy alias; YAML requires time.step_duration.
    data["types"]["A"]["physics"].pop("dt")
    path.write_text(yaml.safe_dump(data))
    loaded = validate_experiment_file(path)
    assert asdict(loaded.types["A"].perturbations.transient_population_pulse) == asdict(_pulse(kind, **coordinates))


@pytest.mark.parametrize("kind,overrides,match", [
    ("disc", {"kind": "unknown"}, "kind must"),
    ("disc", {"x": None}, "x must"),
    ("disc", {"y": float("nan")}, "y must"),
    ("disc", {"radius": None}, "radius must"),
    ("disc", {"radius": 0.}, "radius must"),
    ("disc", {"radius": -1.}, "radius must"),
    ("disc", {"radius": float("inf")}, "radius must"),
    ("disc", {"width": 3.}, "do not apply"),
    ("disc", {"angle_degrees": 30.}, "angle_degrees applies only"),
    ("disc", {"delta": {"min": -1, "max": -1}}, "zero delta"),
    ("disc", {"clamp_after": {"min_alive": 1, "max_alive": 5}}, "no clamp_after"),
    ("disc", {"interval_steps": {"min": 0, "max": 1}}, "min must"),
    ("rectangle", {"width": None}, "width must"),
    ("rectangle", {"height": -1.}, "height must"),
    ("rectangle", {"angle_degrees": float("nan")}, "angle_degrees must"),
    ("rectangle", {"radius": 1.}, "do not apply"),
])
def test_reject_invalid_focal_configuration(kind, overrides, match):
    pulse = _pulse(kind)
    values = asdict(pulse) | overrides
    with pytest.raises(ValueError, match=match):
        validate_experiment(_experiment(TransientPopulationPulseCfg(**values)))


@pytest.mark.parametrize("dim", [0, 1])
def test_reject_focal_pulse_in_non_2d_world(dim):
    cfg = _experiment(_pulse())
    cfg.world = WorldCfg(dim=dim, size=[64.], grid=[8])
    with pytest.raises(ValueError, match="require world.dim == 2"):
        validate_experiment(cfg)


def test_uniform_centers_are_bounded_independent_and_reproducible_under_jit_vmap():
    draw = jax.jit(jax.vmap(partial(
        sample_focal_center, x=0., y=0., x_range=(-20., 80.), y_range=(100., 300.),
    )))
    keys = jax.random.split(jax.random.PRNGKey(123), 8192)
    x, y = np.asarray(draw(keys))
    np.testing.assert_array_equal(np.asarray(draw(keys)), [x, y])
    assert np.all((-20. <= x) & (x < 80.))
    assert np.all((100. <= y) & (y < 300.))
    u, v = (x + 20.) / 100., (y - 100.) / 200.
    # Broad deterministic distribution checks catch biased or coupled axes.
    np.testing.assert_allclose([u.mean(), v.mean()], .5, atol=.015)
    np.testing.assert_allclose([u.var(), v.var()], 1. / 12., atol=.01)
    counts, _, _ = np.histogram2d(u, v, bins=4, range=[[0., 1.], [0., 1.]])
    np.testing.assert_allclose(counts, len(keys) / 16., rtol=.2)
    assert abs(np.corrcoef(u, v)[0, 1]) < .05


@pytest.mark.parametrize("axis", ["x", "y"])
def test_uniform_center_can_randomize_only_one_axis(axis):
    ranges = {"x_range": None, "y_range": None, f"{axis}_range": (-5., 5.)}
    draw = jax.jit(jax.vmap(partial(sample_focal_center, x=20., y=10., **ranges)))
    x, y = np.asarray(draw(jax.random.split(jax.random.PRNGKey(6), 32)))
    random, fixed = (x, y) if axis == "x" else (y, x)
    np.testing.assert_array_equal(fixed, np.full(32, 10. if axis == "x" else 20.))
    assert np.all((-5. <= random) & (random < 5.))
    assert np.unique(random).size > 1


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
@pytest.mark.parametrize("repeat", [False, True])
def test_random_focal_centers_are_resampled_only_on_firing_and_drive_removal(monkeypatch, kind, repeat):
    captured = []

    def record_center(key, **kwargs):
        center = sample_focal_center(key, **kwargs)
        jax.debug.callback(lambda x, y: captured.append((float(x), float(y))), *center)
        return center

    monkeypatch.setattr(marl_env_module, "sample_focal_center", record_center)
    env = BioMAREnv(_experiment(_pulse(
        kind, repeat=repeat, interval_steps={"min": 2, "max": 2},
        x=None, y=None, x_range={"min": 22., "max": 23.},
        y_range={"min": 9.8, "max": 10.2},
    )))
    _, initial = env.reset(jax.random.PRNGKey(7))
    initial = initial.replace(pops={"A": initial.pops["A"].replace(
        pos=jnp.array([[10., 20.], [10., 22.5], [10., 30.], [10., 40.], [0., 0.]]),
        cell_radius=jnp.full(5, .1),
    )})
    actions = {"A": jnp.zeros((5, sum(env.type_static["A"].action_dims.values())))}
    step = jax.jit(env.step_core)
    state = initial
    for index in range(5):
        state = jax.block_until_ready(step(state, actions))
        expected_draws = (int(index >= 2) + int(repeat and index >= 4))
        assert len(captured) == expected_draws
    np.testing.assert_array_equal(state.pops["A"].alive, [True, False, True, True, False])
    first_centers = list(captured)
    assert all(22. <= x < 23. and 9.8 <= y < 10.2 for x, y in first_centers)
    if repeat:
        assert first_centers[0] != first_centers[1]
    captured.clear()
    replayed = initial
    for _ in range(5):
        replayed = jax.block_until_ready(step(replayed, actions))
    assert captured == first_centers
    for expected, actual in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(replayed)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
@pytest.mark.parametrize("random_axes", [("x",), ("y",), ("x", "y")])
def test_degenerate_ranges_match_fixed_placement_and_preserve_rng_and_schedule(kind, random_axes):
    coordinates = {}
    for axis in random_axes:
        value = 20. if axis == "x" else 10.
        coordinates[axis] = None
        coordinates[f"{axis}_range"] = {"min": value, "max": value}
    fixed_env = BioMAREnv(_experiment(_pulse(kind, repeat=True)))
    range_env = BioMAREnv(_experiment(_pulse(kind, repeat=True, **coordinates)))
    _, initial = fixed_env.reset(jax.random.PRNGKey(0))
    initial = initial.replace(step_idx=jnp.asarray(1), pops={"A": initial.pops["A"].replace(
        pos=jnp.array([[10., 20.], [10., 23.], [10., 30.], [10., 40.], [0., 0.]]),
    )})
    fixed = fixed_env._apply_perturbations(initial.rng_key, initial)
    ranged = jax.jit(range_env._apply_perturbations)(initial.rng_key, initial)
    for expected, actual in zip(jax.tree_util.tree_leaves(fixed), jax.tree_util.tree_leaves(ranged)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("bounds,keep_fixed,match", [
    ({"min": 0., "max": 1.}, True, "exactly one"),
    ({"min": 2., "max": 1.}, False, "max must be >= min"),
    ({"min": float("nan"), "max": 1.}, False, "endpoints must be finite"),
    ({"min": 0., "max": float("inf")}, False, "endpoints must be finite"),
])
def test_reject_invalid_focal_coordinate_ranges(axis, bounds, keep_fixed, match):
    coordinates = {f"{axis}_range": bounds}
    if not keep_fixed:
        coordinates[axis] = None
    with pytest.raises(ValueError, match=match):
        validate_experiment(_experiment(_pulse(**coordinates)))


def test_reject_coordinate_ranges_on_size_pulses():
    pulse = TransientPopulationPulseCfg(
        enabled=True, interval_steps={"min": 1, "max": 1}, x_range={"min": 0., "max": 64.},
    )
    with pytest.raises(ValueError, match="do not apply to kind 'size'"):
        validate_experiment(_experiment(pulse))


def _grouped_experiment(kind="disc", **overrides):
    cfg = _experiment(_pulse(
        kind, event_group="wound", repeat=True,
        x=None, y=None, x_range={"min": 19., "max": 21.},
        y_range={"min": 9., "max": 11.},
        **overrides,
    ))
    cfg.types["A"].biochem.tf_dim = 3
    for name, capacity in (("B", 7), ("C", 4)):
        cfg.types[name] = deepcopy(cfg.types["A"])
        cfg.types[name].name = name
        cfg.types[name].max_agents = capacity
    cfg.types["C"].perturbations.transient_population_pulse = None
    return cfg


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
@pytest.mark.parametrize("repeat", [False, True])
def test_shared_focal_centers_schedules_removal_and_replay(monkeypatch, kind, repeat):
    centers = []

    def record_center(key, **kwargs):
        center = sample_focal_center(key, **kwargs)
        jax.debug.callback(lambda x, y: centers.append((float(x), float(y))), *center)
        return center

    monkeypatch.setattr(marl_env_module, "sample_focal_center", record_center)
    cfg = _grouped_experiment(kind)
    for name in ("A", "B"):
        pulse = cfg.types[name].perturbations.transient_population_pulse
        pulse.repeat = repeat
        pulse.interval_steps.min, pulse.interval_steps.max = 1, 3
        if kind == "rectangle":
            pulse.angle_degrees = 35.
    env = BioMAREnv(cfg)
    _, initial = jax.jit(env.reset)(jax.random.PRNGKey(7))
    initial = initial.replace(pops={
        t: p.replace(pos=jnp.broadcast_to(jnp.array([10., 20.]), p.pos.shape))
        for t, p in initial.pops.items()
    })
    actions = {t: jnp.zeros((ts.N, sum(ts.action_dims.values())))
               for t, ts in env.type_static.items()}
    step = jax.jit(env.step_core)
    state = initial
    event_centers = []
    for _ in range(12):
        assert int(state.pulse_next_step["A"]) == int(state.pulse_next_step["B"])
        fires = int(state.step_idx) == int(state.pulse_next_step["A"])
        centers.clear()
        previous = state
        state = jax.block_until_ready(step(state, actions))
        assert len(centers) == (2 if fires else 0)
        if fires:
            assert centers[0] == centers[1]
            event_centers.append(centers[0])
            x, y = centers[0]
            for t in ("A", "B"):
                old = previous.pops[t]
                pulse = cfg.types[t].perturbations.transient_population_pulse
                hits = focal_overlap_mask(
                    old.pos, old.cell_radius, kind=kind, x=x, y=y,
                    radius=pulse.radius, width=pulse.width, height=pulse.height,
                    angle_degrees=pulse.angle_degrees,
                )
                np.testing.assert_array_equal(state.pops[t].alive, old.alive & ~hits)
        np.testing.assert_array_equal(state.pops["C"].alive, initial.pops["C"].alive)
    # Empty populations must still reschedule and draw the same subsequent wound.
    assert int(state.pops["A"].alive_count) == int(state.pops["B"].alive_count) == 0
    assert int(state.pulse_next_step["A"]) == int(state.pulse_next_step["B"])
    if repeat:
        assert len(set(event_centers)) > 1
    else:
        assert len(event_centers) == 1
        assert int(state.pulse_next_step["A"]) == 2147483647
    centers.clear()
    replayed = initial
    for _ in range(12):
        replayed = jax.block_until_ready(step(replayed, actions))
    assert centers[::2] == event_centers
    for expected, actual in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(replayed)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["disc", "rectangle"])
def test_shared_focal_vmap_scan_uses_per_cell_radii_and_recycles_slots(kind):
    cfg = _grouped_experiment(kind)
    for name in ("A", "B"):
        pulse = cfg.types[name].perturbations.transient_population_pulse
        pulse.x_range.min = pulse.x_range.max = 20.
        pulse.y_range.min = pulse.y_range.max = 10.
    env = BioMAREnv(cfg)
    _, state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(3), 3))
    pops = {}
    for t, pop in state.pops.items():
        # Same centers but different radii: only B overlaps the radius-1 / width-2 wound.
        pops[t] = pop.replace(
            pos=jnp.broadcast_to(jnp.array([10., 22.5]), pop.pos.shape),
            cell_radius=jnp.full_like(pop.cell_radius, 2. if t == "B" else .25),
        )
    state = state.replace(pops=pops)

    def body(state, _):
        result = jax.vmap(env._apply_perturbations)(state.rng_key, state)
        return result.replace(step_idx=result.step_idx + 1), result.pulse_next_step

    result, schedules = jax.jit(lambda s: jax.lax.scan(body, s, None, length=5))(state)
    for t, alive in (("A", 4), ("B", 0), ("C", 4)):
        np.testing.assert_array_equal(result.pops[t].alive_count, [alive] * 3)
        np.testing.assert_array_equal(result.freelist[t].top, [cfg.types[t].max_agents - alive] * 3)
    np.testing.assert_array_equal(schedules["A"], schedules["B"])
    for slots in np.asarray(result.freelist["B"].stack):
        assert sorted(slots.tolist()) == list(range(7))


@pytest.mark.parametrize("other_group", [None, "another_wound"])
def test_other_focal_pulses_have_independent_centers(monkeypatch, other_group):
    centers = []

    def record_center(key, **kwargs):
        center = sample_focal_center(key, **kwargs)
        jax.debug.callback(lambda x, y: centers.append((float(x), float(y))), *center)
        return center

    monkeypatch.setattr(marl_env_module, "sample_focal_center", record_center)
    cfg = _grouped_experiment()
    cfg.types["C"].perturbations.transient_population_pulse = deepcopy(
        cfg.types["A"].perturbations.transient_population_pulse
    )
    cfg.types["C"].perturbations.transient_population_pulse.event_group = other_group
    env = BioMAREnv(cfg)
    _, state = env.reset(jax.random.PRNGKey(4))
    state = state.replace(step_idx=jnp.asarray(1))
    jax.block_until_ready(jax.jit(env._apply_perturbations)(state.rng_key, state))
    # A/B share one center and C has a separate draw, even with the same ranges.
    assert len(centers) == 3
    assert len(set(centers)) == 2


@pytest.mark.parametrize("other_group", ["aaa", "zzz"])
def test_assigning_unrelated_pulse_to_group_preserves_existing_wound(other_group):
    cfg = _grouped_experiment(interval_steps={"min": 1, "max": 3})
    cfg.types["C"].perturbations.transient_population_pulse = deepcopy(
        cfg.types["A"].perturbations.transient_population_pulse
    )
    cfg.types["C"].perturbations.transient_population_pulse.event_group = None
    altered = deepcopy(cfg)
    altered.types["C"].perturbations.transient_population_pulse.event_group = other_group
    original_env, altered_env = BioMAREnv(cfg), BioMAREnv(altered)
    keys = jax.random.split(jax.random.PRNGKey(8), 8)
    _, original = jax.jit(jax.vmap(original_env.reset))(keys)
    _, changed = jax.jit(jax.vmap(altered_env.reset))(keys)

    def rollout(env, state):
        def body(state, _):
            state = jax.vmap(env._apply_perturbations)(state.rng_key, state)
            return state.replace(step_idx=state.step_idx + 1), (state.pops, state.pulse_next_step)
        return jax.jit(lambda s: jax.lax.scan(body, s, None, length=12))(state)

    _, (original_pops, original_schedule) = rollout(original_env, original)
    _, (changed_pops, changed_schedule) = rollout(altered_env, changed)
    for t in ("A", "B"):
        np.testing.assert_array_equal(original.pulse_next_step[t], changed.pulse_next_step[t])
        np.testing.assert_array_equal(original_schedule[t], changed_schedule[t])
        for expected, actual in zip(jax.tree_util.tree_leaves(original_pops[t]),
                                    jax.tree_util.tree_leaves(changed_pops[t])):
            np.testing.assert_array_equal(actual, expected)


def test_ungrouped_focal_pulses_preserve_legacy_random_draws(monkeypatch):
    centers = []

    def record_center(key, **kwargs):
        center = sample_focal_center(key, **kwargs)
        jax.debug.callback(lambda x, y: centers.append((float(x), float(y))), *center)
        return center

    monkeypatch.setattr(marl_env_module, "sample_focal_center", record_center)
    cfg = _grouped_experiment(interval_steps={"min": 1, "max": 3})
    for t in ("A", "B"):
        cfg.types[t].perturbations.transient_population_pulse.event_group = None
    env = BioMAREnv(cfg)
    apply = jax.jit(env._apply_perturbations)
    for seed in range(3):
        _, state = env.reset(jax.random.PRNGKey(seed))
        state = state.replace(step_idx=jnp.asarray(1), pulse_next_step={
            **state.pulse_next_step, "A": jnp.asarray(1), "B": jnp.asarray(1),
        })
        # Freeze the pre-grouping PRNG contract, independent of the new helpers.
        key_fold, key_next = jax.random.split(state.rng_key)
        type_keys = jax.random.split(jax.random.fold_in(key_fold, 1), len(env.types))
        expected_centers, expected_schedules = [], {}
        for t, key in zip(env.types, type_keys):
            if t == "C":
                continue
            pulse_key = jax.random.split(key, 6)[5]
            _, selection_key, _, _, interval_key = jax.random.split(pulse_key, 5)
            center = sample_focal_center(
                selection_key, x=0., y=0., x_range=(19., 21.), y_range=(9., 11.),
            )
            expected_centers.append(tuple(float(v) for v in center))
            expected_schedules[t] = 1 + int(jax.random.randint(interval_key, (), 1, 4))
        centers.clear()
        result = jax.block_until_ready(apply(state.rng_key, state))
        assert sorted(centers) == sorted(expected_centers)
        for t, expected in expected_schedules.items():
            assert int(result.pulse_next_step[t]) == expected
        np.testing.assert_array_equal(result.rng_key, key_next)


@pytest.mark.parametrize("group", ["", "  ", 123, ["wound"]])
def test_reject_invalid_focal_event_group_name(group):
    cfg = _grouped_experiment()
    cfg.types["B"].perturbations.transient_population_pulse.event_group = group
    with pytest.raises(ValueError, match="event_group must be a nonempty string"):
        validate_experiment(cfg)


@pytest.mark.parametrize("change", ["geometry", "interval", "repeat", "disabled", "size"])
def test_reject_incompatible_shared_focal_pulses(change):
    cfg = _grouped_experiment()
    pulse = cfg.types["B"].perturbations.transient_population_pulse
    match = "event_group 'wound' requires identical pulse configuration.*differs from \\[A\\]"
    if change == "geometry":
        pulse.radius = 5.
    elif change == "interval":
        pulse.interval_steps.max = 2
    elif change == "repeat":
        pulse.repeat = False
    elif change == "disabled":
        pulse.enabled = False
        match = "event_group requires an enabled focal pulse"
    else:
        cfg.types["B"].perturbations.transient_population_pulse = TransientPopulationPulseCfg(
            enabled=True, event_group="wound", interval_steps={"min": 1, "max": 1},
        )
        match = "event_group requires an enabled focal pulse"
    with pytest.raises(ValueError, match=match):
        validate_experiment(cfg)


def test_shared_focal_group_yaml_roundtrip(tmp_path):
    cfg = _grouped_experiment()
    data = asdict(cfg)
    for type_cfg in data["types"].values():
        type_cfg["physics"].pop("dt")
    path = tmp_path / "grouped-focal.yaml"
    path.write_text(yaml.safe_dump(data))
    loaded = validate_experiment_file(path)
    for t in ("A", "B"):
        assert asdict(loaded.types[t].perturbations.transient_population_pulse) == asdict(
            cfg.types[t].perturbations.transient_population_pulse
        )
    assert loaded.types["C"].perturbations.transient_population_pulse is None
