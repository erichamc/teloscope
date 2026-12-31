# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    WorldCfg,
    WorldFieldCfg,
)
from biomarl.envs.adapter.marl_env import (
    BioMAREnv,
    _apply_production_machinery,
    _apply_rate_group_machinery,
)
from biomarl.envs.core.biochem_update import MIN_DECAY_RATE
from biomarl.utils.biophysics import (
    biophysical_analysis_metadata,
    resolve_biophysical_constraints,
)
from biomarl.utils.validate import validate_experiment, validate_experiment_file


DESIGN_TO_BUILD_TASK_CONFIG = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "experiment_configs"
    / "design_to_build_population_size_control_2d.yaml"
)


def test_machinery_soft_cap_scales_rate_group_by_total_demand():
    rates = jnp.asarray([[3.0, 4.0]], dtype=jnp.float32)
    effective, extra = _apply_rate_group_machinery(
        rates,
        capacity=5.0,
        sharpness=2.0,
    )
    scale = (1.0 + (7.0 / 5.0) ** 2.0) ** -0.5
    np.testing.assert_allclose(np.asarray(effective), np.asarray([[3.0 * scale, 4.0 * scale]]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(extra), np.asarray([0.0]), atol=1e-7)


def test_production_interference_penalizes_even_ligand_splitting():
    surf_equal = jnp.asarray([[2.0, 2.0]], dtype=jnp.float32)
    surf_dominant = jnp.asarray([[4.0, 0.0]], dtype=jnp.float32)
    empty_sec = jnp.zeros((1, 0), dtype=jnp.float32)
    empty_rec = jnp.zeros((1, 0), dtype=jnp.float32)

    equal_eff, _, _, _ = _apply_production_machinery(
        surf_equal,
        empty_sec,
        empty_rec,
        capacity=1.0e9,
        sharpness=4.0,
        interference_strength=1.0,
    )
    dominant_eff, _, _, _ = _apply_production_machinery(
        surf_dominant,
        empty_sec,
        empty_rec,
        capacity=1.0e9,
        sharpness=4.0,
        interference_strength=1.0,
    )

    np.testing.assert_allclose(np.asarray(equal_eff), np.asarray([[1.0, 1.0]]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(dominant_eff), np.asarray([[4.0, 0.0]]), rtol=1e-6)


def test_channel_scoped_machinery_strongly_penalizes_mixtures_without_touching_other_channels():
    empty = jnp.zeros((1, 0), dtype=jnp.float32)
    secreted = jnp.asarray([[7.0, 2.0, 2.0]], dtype=jnp.float32)
    rgb_scope = jnp.asarray([False, True, True])

    _, effective_production, _, _ = _apply_production_machinery(
        empty,
        secreted,
        empty,
        capacity=1.0e9,
        sharpness=4.0,
        interference_strength=4.0,
        secreted_scope_mask=rgb_scope,
    )
    effective_release, _ = _apply_rate_group_machinery(
        secreted,
        capacity=1.0e9,
        sharpness=4.0,
        scope_mask=rgb_scope,
        interference_strength=4.0,
    )

    expected = np.asarray([[7.0, 2.0 / 16.0, 2.0 / 16.0]])
    np.testing.assert_allclose(np.asarray(effective_production), expected, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(effective_release), expected, rtol=1e-6)


def test_production_interference_has_finite_gradient_at_zero():
    empty = jnp.zeros((1, 0), dtype=jnp.float32)

    def effective_total(secreted_row):
        _, effective, _, _ = _apply_production_machinery(
            empty,
            secreted_row[None, :],
            empty,
            capacity=10.0,
            sharpness=4.0,
            interference_strength=4.0,
        )
        return jnp.sum(effective)

    gradient = jax.grad(effective_total)(
        jnp.zeros((3,), dtype=jnp.float32)
    )

    assert np.all(np.isfinite(np.asarray(gradient)))
    assert np.all(np.asarray(gradient) > 0.0)


def _build_type(
    name: str,
    *,
    max_agents: int = 4,
    velocity: bool = False,
    vmax: float = 5.0,
    cell_radius: float | None = None,
    production: bool = True,
    endocytosis: bool = False,
    field_name: str = "signal",
) -> AgentTypeCfg:
    secreted = [field_name] if production else []
    return AgentTypeCfg(
        name=name,
        max_agents=max_agents,
        init_count=1,
        physics=PhysicsCfg(stationary=not velocity, vmax=vmax, drag=0.1, cell_radius=cell_radius),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=secreted,
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=max_agents, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=velocity,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=list(secreted),
            secreted_decay_channels=list(secreted),
            secreted_release_channels=list(secreted),
            field_endocytosis_channels=[field_name] if endocytosis else [],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation={"enabled": False, "min_division_time": 0.0, "min_division_time_unit": "hour"},
            death={"enabled": False, "min_death_time": 0.0, "min_death_time_unit": "hour"},
        ),
    )


def _build_experiment(
    *,
    constraints,
    types,
    field_decay: float = 1.0,
) -> ExperimentCfg:
    return validate_experiment(
        ExperimentCfg(
            time={"step_duration": 1.0, "step_unit": "hour"},
            biophysics={"constraints": list(constraints)},
            world=WorldCfg(
                dim=1,
                size=[10.0],
                grid=[10],
                fields={"signal": WorldFieldCfg(diffusion=0.0, decay=field_decay, init="zero")},
            ),
            types=types,
            rewards=RewardsCfg(terms={}),
        )
    )


def test_resolve_biophysical_constraints_respects_order_and_shared_units():
    exp = _build_experiment(
        constraints=[
            {"scope": "type", "type": "A", "category": "velocity", "value": 20.0, "unit": "micron/hour"},
            {"scope": "global", "category": "velocity", "value": 12.0, "unit": "micron/hour"},
            {"scope": "global", "category": "production", "value": 100.0, "unit": "molecule/hour"},
            {"scope": "type", "type": "B", "category": "production", "value": 50.0, "unit": "molecule/hour"},
        ],
        types={
            "A": _build_type("A", velocity=True, vmax=5.0, production=True),
            "B": _build_type("B", velocity=True, vmax=10.0, production=True),
        },
    )

    resolved = resolve_biophysical_constraints(exp, {"rate_cap": 10.0})

    assert resolved["distance_unit"] == pytest.approx(4.0)
    assert resolved["material_unit"] == pytest.approx(10.0)
    assert resolved["types"]["A"]["velocity_cap"] == pytest.approx(3.0)
    assert resolved["types"]["B"]["velocity_cap"] == pytest.approx(3.0)
    assert resolved["types"]["A"]["production_cap"] == pytest.approx(10.0)
    assert resolved["types"]["B"]["production_cap"] == pytest.approx(5.0)
    assert resolved["constraints"][0]["anchored_unit"] == "distance_unit"
    assert resolved["constraints"][0]["anchor_type"] == "A"
    assert resolved["constraints"][2]["anchored_unit"] == "material_unit"
    assert resolved["constraints"][2]["anchor_type"] == "A"


def test_resolve_biophysical_constraints_uses_policy_family_cap_overrides():
    exp = _build_experiment(
        constraints=[],
        types={"A": _build_type("A", production=True, endocytosis=True)},
    )

    resolved = resolve_biophysical_constraints(
        exp,
        {
            "rate_cap": 500.0,
            "production_cap": 250.0,
            "decay_cap": 28.8,
            "secreted_release_cap": 144.0,
            "endocytosis_cap": 144.0,
        },
    )

    caps = resolved["types"]["A"]
    assert caps["production_cap"] == pytest.approx(250.0)
    assert caps["decay_cap"] == pytest.approx(28.8)
    assert caps["secreted_release_cap"] == pytest.approx(144.0)
    assert caps["endocytosis_cap"] == pytest.approx(144.0)


def test_resolve_biophysical_constraints_secreted_flux_uses_current_source_envelope():
    exp = _build_experiment(
        constraints=[
            {"scope": "global", "category": "production", "value": 100.0, "unit": "molecule/hour"},
            {"scope": "type", "type": "A", "category": "secreted_flux", "value": 50.0, "unit": "molecule/hour"},
        ],
        types={"A": _build_type("A", production=True)},
    )

    resolved = resolve_biophysical_constraints(exp, {"rate_cap": 10.0})
    expected_source_envelope = 10.0 / float(MIN_DECAY_RATE)
    expected_release_cap = 50.0 / (expected_source_envelope * 10.0)
    assert resolved["types"]["A"]["secreted_release_cap"] == pytest.approx(expected_release_cap)


def test_resolve_biophysical_constraints_cell_radius_shares_distance_unit():
    exp = _build_experiment(
        constraints=[
            {"scope": "type", "type": "A", "category": "cell_radius", "value": 10.0, "unit": "micron"},
            {"scope": "global", "category": "velocity", "value": 15.0, "unit": "micron/hour"},
            {"scope": "type", "type": "B", "category": "cell_radius", "value": 20.0, "unit": "micron"},
        ],
        types={
            "A": _build_type("A", velocity=True, vmax=4.0, production=True, cell_radius=2.0),
            "B": _build_type("B", velocity=True, vmax=6.0, production=True, cell_radius=1.0),
        },
    )

    resolved = resolve_biophysical_constraints(exp, {"rate_cap": 10.0})

    assert resolved["distance_unit"] == pytest.approx(5.0)
    assert resolved["types"]["A"]["cell_radius"] == pytest.approx(2.0)
    assert resolved["types"]["B"]["cell_radius"] == pytest.approx(4.0)
    assert resolved["types"]["A"]["velocity_cap"] == pytest.approx(3.0)
    assert resolved["types"]["B"]["velocity_cap"] == pytest.approx(3.0)
    assert resolved["constraints"][0]["anchored_unit"] == "distance_unit"
    assert resolved["constraints"][0]["anchor_type"] == "A"


def test_resolve_biophysical_constraints_rejects_unbounded_endocytosis_field():
    exp = _build_experiment(
        constraints=[
            {"scope": "type", "type": "A", "category": "endocytosis", "value": 2.0e5, "unit": "molecule/hour"},
        ],
        types={"A": _build_type("A", production=True, endocytosis=True)},
        field_decay=0.0,
    )

    with pytest.raises(ValueError, match="unbounded"):
        resolve_biophysical_constraints(exp, {"rate_cap": 10.0})


def test_environment_uses_resolved_biophysical_caps():
    exp = _build_experiment(
        constraints=[
            {"scope": "global", "category": "production", "value": 50.0, "unit": "molecule/hour"},
            {"scope": "type", "type": "A", "category": "production", "value": 25.0, "unit": "molecule/hour"},
            {"scope": "type", "type": "A", "category": "velocity", "value": 20.0, "unit": "micron/hour"},
            {"scope": "global", "category": "velocity", "value": 10.0, "unit": "micron/hour"},
        ],
        types={"A": _build_type("A", velocity=True, vmax=4.0, production=True)},
    )

    env = BioMAREnv(exp, policy_params={"rate_cap": 10.0})
    ts = env.type_static["A"]
    metadata = env.biophysical_resolution_metadata()

    assert ts.production_cap == pytest.approx(5.0)
    assert ts.velocity_cap == pytest.approx(2.0)
    assert ts.vmax == pytest.approx(2.0)
    assert metadata["types"]["A"]["production_cap"] == pytest.approx(5.0)
    assert metadata["types"]["A"]["velocity_cap"] == pytest.approx(2.0)


def test_environment_uses_resolved_cell_radius():
    exp = _build_experiment(
        constraints=[
            {"scope": "type", "type": "A", "category": "velocity", "value": 20.0, "unit": "micron/hour"},
            {"scope": "type", "type": "A", "category": "cell_radius", "value": 15.0, "unit": "micron"},
        ],
        types={"A": _build_type("A", velocity=True, vmax=4.0, production=True, cell_radius=2.0)},
    )

    env = BioMAREnv(exp, policy_params={"rate_cap": 10.0})
    ts = env.type_static["A"]
    metadata = env.biophysical_resolution_metadata()

    assert metadata["distance_unit"] == pytest.approx(5.0)
    assert ts.cell_radius == pytest.approx(3.0)
    assert metadata["types"]["A"]["cell_radius"] == pytest.approx(3.0)


def test_biophysical_analysis_metadata_describes_time_and_units():
    meta = biophysical_analysis_metadata(
        step_duration=0.5,
        step_unit="hour",
        resolved_metadata={"material_unit": 10.0, "distance_unit": 2.0},
    )

    assert meta["time"]["step_duration"] == pytest.approx(0.5)
    assert meta["time"]["elapsed_time_unit"] == "hour"
    assert meta["time"]["seconds_per_step"] == pytest.approx(1800.0)
    assert meta["state_quantities"]["material_amount"]["real_unit"] == "molecule"
    assert meta["state_quantities"]["material_amount"]["numeric_to_real_multiplier"] == pytest.approx(10.0)
    assert meta["action_families"]["production"]["real_unit"] == "molecule/hour"
    assert meta["action_families"]["production"]["numeric_to_real_multiplier"] == pytest.approx(10.0)
    assert meta["action_families"]["decay"]["real_unit"] == "1/hour"
    assert meta["state_quantities"]["cell_radius"]["real_unit"] == "micron"
    assert meta["state_quantities"]["cell_radius"]["numeric_to_real_multiplier"] == pytest.approx(2.0)
    assert meta["action_families"]["secreted_release"]["head_real_unit"] == "1/hour"
    assert meta["action_families"]["secreted_release"]["realized_flux_unit"] == "molecule/hour"
    assert meta["action_families"]["velocity"]["real_unit"] == "micron/hour"
    assert meta["action_families"]["velocity"]["numeric_to_real_multiplier"] == pytest.approx(2.0)


def test_design_to_build_population_size_control_2d_resolves_200_micron_world_geometry():
    exp = validate_experiment_file(DESIGN_TO_BUILD_TASK_CONFIG)
    env = BioMAREnv(exp, policy_params={"rate_cap": 10.0})
    metadata = env.biophysical_resolution_metadata()
    ts = env.type_static["A"]
    production_constraints = [c for c in metadata["constraints"] if c["category"] == "production"]

    assert metadata["distance_unit"] == pytest.approx(20.0)
    assert metadata["material_unit"] == pytest.approx(1.0e6)
    assert ts.cell_radius == pytest.approx(0.5)
    assert ts.production_cap == pytest.approx(10.0)
    np.testing.assert_allclose(np.asarray(ts.static_surf_decay), np.array([0.03, 0.03, 0.03], dtype=np.float32), rtol=0.0, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(ts.static_surf_decay_mask), np.array([True, True, True]))
    assert metadata["types"]["A"]["cell_radius"] == pytest.approx(0.5)
    assert metadata["types"]["A"]["production_cap"] == pytest.approx(10.0)
    assert float(env.world_static.size[0]) == pytest.approx(10.0)
    assert float(env.world_static.size[1]) == pytest.approx(10.0)
    assert float(env.world_static.size[0] * metadata["distance_unit"]) == pytest.approx(200.0)
    assert float(env.world_static.size[1] * metadata["distance_unit"]) == pytest.approx(200.0)
    assert len(production_constraints) == 1
    assert production_constraints[0]["scope"] == "global"
    assert production_constraints[0]["value"] == pytest.approx(1.0e7)
    assert production_constraints[0]["unit"] == "molecule/hour"
