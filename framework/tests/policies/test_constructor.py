# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.agents.policies.blocks import renewal_step_count
from biomarl.agents.policies.constructor import build_policy_ctor


def test_build_policy_ctor_derives_generic_kwargs_from_type_static():
    type_name = "stem"
    type_static = SimpleNamespace(
        action_dims={
            "surf_prod": 2,
            "surf_decay": 1,
            "secreted_release": 3,
            "field_endocytosis": 1,
            "p_birth": 1,
            "p_differentiate": 2,
            "vel": 2,
        },
        tf_dim=4,
        R=3,
        D=2,
        vmax=7.5,
        production_cap=11.0,
        decay_cap=12.0,
        secreted_release_cap=13.0,
        endocytosis_cap=14.0,
        min_division_time=9.0,
        step_duration=1.5,
        tf_update_alpha=0.25,
        differentiate_child_types=("stem", "diff"),
        has_policy_mutation=True,
    )
    env = SimpleNamespace(
        type_static={type_name: type_static},
        population_feature_dim=6,
    )

    policy = build_policy_ctor(
        kind="generic",
        params={
            "policy_hidden": (32, 16),
            "value_hidden": (24, 12),
            "rec_activation_hidden": (20, 10),
            "receptor_gate": True,
            "activation_mode": "sigmoid",
            "rate_cap": 17.0,
            "rate_mu_bias_init": 0.0,
            "rate_logstd_init": -1.0,
        },
    )(env, type_name)

    assert isinstance(policy, GenericPolicy)
    assert policy.dims == dict(type_static.action_dims)
    assert policy.tf_dim == type_static.tf_dim
    assert policy.rec_dim == type_static.R
    assert policy.move_dim == type_static.action_dims["vel"]
    assert policy.spatial_dim == type_static.D
    assert policy.vmax == pytest.approx(type_static.vmax)
    assert policy.production_cap == pytest.approx(type_static.production_cap)
    assert policy.decay_cap == pytest.approx(type_static.decay_cap)
    assert policy.secreted_release_cap == pytest.approx(type_static.secreted_release_cap)
    assert policy.endocytosis_cap == pytest.approx(type_static.endocytosis_cap)
    assert policy.tf_update_alpha == pytest.approx(type_static.tf_update_alpha)
    assert policy.birth_renewal_steps == pytest.approx(
        renewal_step_count(
            refractory_time=type_static.min_division_time,
            step_duration=type_static.step_duration,
        )
    )
    assert policy.differentiate_child_types == type_static.differentiate_child_types
    assert tuple(policy.policy_hidden) == (32, 16)
    assert tuple(policy.value_hidden) == (24, 12)
    assert tuple(policy.rec_activation_hidden) == (20, 10)
    assert policy.receptor_gate is True
    assert policy.activation_mode == "sigmoid"
    assert policy.rate_cap == pytest.approx(17.0)
    assert policy.rate_mu_bias_init == 0.0
    assert policy.rate_logstd_init == -1.0


def test_build_policy_ctor_allows_explicit_generic_family_cap_overrides():
    type_name = "cell"
    type_static = SimpleNamespace(
        action_dims={"sec_prod": 1, "sec_release": 1, "field_endocytosis": 1},
        tf_dim=1,
        R=0,
        D=0,
        vmax=0.0,
        production_cap=500.0,
        decay_cap=500.0,
        secreted_release_cap=500.0,
        endocytosis_cap=500.0,
        min_division_time=0.0,
        step_duration=1.0,
        tf_update_alpha=0.0,
        differentiate_child_types=(),
        has_policy_mutation=False,
    )
    env = SimpleNamespace(type_static={type_name: type_static})

    policy = build_policy_ctor(
        kind="generic",
        params={
            "rate_cap": 500.0,
            "production_cap": 250.0,
            "decay_cap": 28.8,
            "secreted_release_cap": 144.0,
            "endocytosis_cap": 144.0,
        },
    )(env, type_name)

    assert policy.production_cap == pytest.approx(250.0)
    assert policy.decay_cap == pytest.approx(28.8)
    assert policy.secreted_release_cap == pytest.approx(144.0)
    assert policy.endocytosis_cap == pytest.approx(144.0)


def test_build_policy_ctor_rejects_empty_generic_policy_hidden_when_policy_mutation_enabled():
    env = SimpleNamespace(
        type_static={
            "stem": SimpleNamespace(
                action_dims={},
                tf_dim=0,
                R=0,
                D=0,
                vmax=0.0,
                production_cap=1.0,
                decay_cap=1.0,
                secreted_release_cap=1.0,
                endocytosis_cap=1.0,
                min_division_time=0.0,
                step_duration=1.0,
                tf_update_alpha=0.0,
                differentiate_child_types=(),
                has_policy_mutation=True,
            )
        }
    )

    ctor = build_policy_ctor(kind="generic", params={"policy_hidden": ()})
    with pytest.raises(ValueError, match="policy_mutation"):
        ctor(env, "stem")
