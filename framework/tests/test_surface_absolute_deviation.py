# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Surface deviations must be measured before cells share a voxel or kernel."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.config.schemas import (
    ActionsCfg, AgentTypeCfg, BiochemChannelsCfg, ExogenousCfg,
    ExogenousFunctionCfg, ExogenousSurfaceDensityCfg, ExperimentCfg,
    ObservablesCfg, PhysicsCfg, RewardsCfg, WorldCfg, WorldFieldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.validate import validate_experiment


def _config(dim=2):
    functions = [
        ExogenousFunctionCfg(name="surface_density", output_field=name,
                             surface_ligands=["ligX"], params=params)
        for name, params in [
            ("mean", {}),
            ("stress", {"absolute_deviation_target": 0.1}),
            ("shifted", {"absolute_deviation_target": 0.3}),
        ]
    ]
    return ExperimentCfg(
        world=WorldCfg(dim=dim, size=[8.] * max(1, dim), grid=[16] * max(1, dim),
                       fields={name: WorldFieldCfg() for name in ["mean", "stress", "shifted"]}),
        types={"cell": AgentTypeCfg(
            name="cell", max_agents=3, min_initial=2, max_initial=2,
            trainable=False, physics=PhysicsCfg(stationary=True),
            biochem=BiochemChannelsCfg(surface=["ligX"], tf_dim=1),
            observables=ObservablesCfg(features=[]),
            actions=ActionsCfg(velocity=False, proliferation=False, death=False),
        )},
        rewards=RewardsCfg(),
        exogenous=ExogenousCfg(functions=functions,
            surface_density=ExogenousSurfaceDensityCfg(
                gaussian_sigma_scale=1., normalize_by_occupancy=True)),
    )


@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("levels,expected", [([0., .2], .1), ([.1, .1], 0.)])
def test_absolute_deviations_precede_deposition_and_smoothing(dim, levels, expected):
    env = BioMAREnv(_config(dim))
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["cell"]
    # Two live cells share a position. The dead cell has an extreme value
    # and must not contribute to either numerator or occupancy denominator.
    pop = pop.replace(
        pos=jnp.full_like(pop.pos, 4.),
        alive=jnp.array([True, True, False]),
        biochem=pop.biochem.replace(surf=jnp.asarray([*levels, 10.])[:, None]),
    )
    state = state.replace(pops={"cell": pop})
    result = jax.jit(env._apply_exogenous)(state)
    fields = {name: np.asarray(result.fields[i])
              for i, name in enumerate(env.world_static.field_names)}
    support = fields["mean"] > 0
    assert np.any(support)
    np.testing.assert_allclose(fields["mean"][support], .1, atol=2e-4)
    np.testing.assert_allclose(fields["stress"][support], expected, atol=2e-4)
    np.testing.assert_allclose(fields["shifted"][support], .2, atol=3e-4)
    # Empty parts of the world do not emit stress simply for lacking cells.
    np.testing.assert_array_equal(fields["stress"][~support], 0.)


@pytest.mark.parametrize("target", [None, True, "invalid", float("nan"), float("inf")])
def test_absolute_deviation_target_rejects_invalid_values(target):
    cfg = _config()
    cfg.exogenous.functions[1].params["absolute_deviation_target"] = target
    with pytest.raises(ValueError, match="absolute_deviation_target.*finite"):
        validate_experiment(cfg)


def test_absolute_deviation_target_requires_surface_source():
    cfg = _config()
    cfg.exogenous.functions[1].surface_ligands = []
    with pytest.raises(ValueError, match="requires surface_ligands"):
        validate_experiment(cfg)


@pytest.mark.parametrize("dim", [0, 1, 2])
def test_zero_at_reset_gates_initial_observation_then_restores_stress(dim):
    cfg = _config(dim)
    cfg.types["cell"].observables.features = ["field:stress:mean"]
    baseline = BioMAREnv(cfg)
    _, original = baseline.reset(jax.random.PRNGKey(0))
    cfg.exogenous.functions[1].params["zero_at_reset"] = True
    validate_experiment(cfg)
    env = BioMAREnv(cfg)
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    stress_idx = list(env.world_static.field_names).index("stress")
    assert np.max(np.asarray(original.fields[stress_idx])) > 0
    np.testing.assert_array_equal(state.fields[stress_idx], 0.)
    observations = env._observe_pack(state)
    np.testing.assert_array_equal(observations["cell"], 0.)
    # The other pseudo-fields still reflect initial intracellular expression.
    other = [i for i in range(state.fields.shape[0]) if i != stress_idx]
    np.testing.assert_array_equal(state.fields[jnp.array(other)], original.fields[jnp.array(other)])

    actions = {name: jnp.zeros((ts.N, sum(ts.action_dims.values())), jnp.float32)
               for name, ts in env.type_static.items()}
    advance = jax.jit(env.step_core)
    for _ in range(2):
        state = advance(state, actions)
        original = baseline.step_core(original, actions)
        np.testing.assert_allclose(state.fields, original.fields, atol=2e-4)
        observed = np.asarray(env._observe_pack(state)["cell"])
        assert np.all(observed[np.asarray(state.pops["cell"].alive)] > 0)


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_zero_at_reset_requires_boolean(value):
    cfg = _config()
    cfg.exogenous.functions[1].params["zero_at_reset"] = value
    with pytest.raises(ValueError, match="zero_at_reset.*boolean"):
        validate_experiment(cfg)


def test_zero_at_reset_rejects_unsupported_function():
    cfg = _config()
    cfg.exogenous.functions[1] = ExogenousFunctionCfg(
        name="time_signal", output_field="stress", params={"zero_at_reset": True})
    with pytest.raises(ValueError, match="zero_at_reset.*requires surface_density"):
        validate_experiment(cfg)
