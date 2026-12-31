# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import jax
import numpy as np

from biomarl.analysis import symbolic
from biomarl.analysis.types import SymbolicModel


def test_finite_dim_stats_with_mask():
    arr = np.array([[[1.0], [2.0]], [[3.0], [4.0]]], dtype=np.float32)
    mask = np.array([[True, False], [True, False]])
    max_vals, median_vals = symbolic._finite_dim_stats(arr, expected_dim=1, mask=mask)
    assert max_vals.shape == (1,)
    assert median_vals.shape == (1,)
    assert max_vals[0] == 3.0
    assert median_vals[0] == 2.0


def test_build_obs_sweep_uses_max_and_median():
    stats = {
        "obs_max": np.array([5.0], dtype=np.float32),
        "obs_median": np.array([1.0], dtype=np.float32),
        "rec_median": np.array([2.0], dtype=np.float32),
        "tf_median": np.array([0.5], dtype=np.float32),
        "pop_median": np.array([0.25], dtype=np.float32),
    }
    result = symbolic._build_obs_sweep(stats, obs_points=4)
    assert result is not None
    obs_centers, obs_vec, tf_vec, rec_vec, pop_vec = result

    expected = np.linspace(0.0, 5.0, 4, dtype=np.float32)
    np.testing.assert_allclose(obs_centers, expected)
    np.testing.assert_allclose(obs_vec[:, 0], expected)
    np.testing.assert_allclose(rec_vec[:, 0], 2.0)
    np.testing.assert_allclose(tf_vec[:, 0], 0.5)
    np.testing.assert_allclose(pop_vec[:, 0], 0.25)


def test_fit_symbolic_profiles_passes_feature_names():
    calls = []

    def _fake_fit(x, y, constraints=None):
        calls.append((x.copy(), y.copy(), dict(constraints or {})))
        return SymbolicModel(expression="x", params={"constraints": constraints or {}}, score=0.0)

    profiles = {
        "surf_prod[0]": symbolic.PolicyProfile(
            action_name="surf_prod[0]",
            obs_values=np.array([0.0, 1.0], dtype=np.float64),
            action_values=np.array([0.5, 0.75], dtype=np.float64),
        )
    }

    models = symbolic.fit_symbolic_profiles(
        profiles,
        obs_feature_name="obs[0]",
        constraints={"population_size": 4},
        fit_fn=_fake_fit,
    )

    assert "surf_prod[0]" in models
    assert calls
    x, y, constraints = calls[0]
    assert x.shape == (2, 1)
    assert y.shape == (2,)
    assert constraints["feature_names"] == ["obs[0]"]
    assert constraints["population_size"] == 4


def test_fit_parametric_prefers_simpler_form():
    x = np.linspace(0.0, 1.0, 8, dtype=np.float32).reshape(-1, 1)
    y = np.ones(8, dtype=np.float32)

    model = symbolic.fit_parametric(
        x,
        y,
        constraints={
            "feature_names": ["obs[0]"],
            "forms": ["constant", "hill", "hill_product"],
            "selection": "mse+penalty",
            "complexity_weight": 1.0,
            "learning_rate": 0.1,
            "max_iters": 10,
        },
    )

    assert model.params["form"] == "constant"
    assert model.params["raw_feature_names"] == ["obs[0]"]
    assert model.params["sanitized_feature_names"]


def test_fit_parametric_profiles_passes_feature_name():
    profiles = {
        "surf_prod[0]": symbolic.PolicyProfile(
            action_name="surf_prod[0]",
            obs_values=np.array([0.0, 1.0], dtype=np.float64),
            action_values=np.array([1.0, 1.0], dtype=np.float64),
        )
    }

    models = symbolic.fit_parametric_profiles(
        profiles,
        obs_feature_name="obs[0]",
        selection="mse+penalty",
        complexity_weight=1.0,
        learning_rate=0.1,
        max_iters=10,
    )

    assert models["surf_prod[0]"].params["raw_feature_names"] == ["obs[0]"]


def test_action_component_parses_named_differentiate_labels():
    label, idx = symbolic._action_component("p_differentiate[C]")
    assert label == "p_differentiate"
    assert idx is None


def test_symbolic_policy_adapter_supports_resolved_rate_caps():
    result = symbolic.SymbolicPolicyResult(
        run_dir=Path("."),
        type_name="A",
        profiles={
            "surf_prod[0]": symbolic.PolicyProfile(
                action_name="surf_prod[0]",
                obs_values=np.array([0.0, 1.0], dtype=np.float64),
                action_values=np.array([0.5, 0.5], dtype=np.float64),
                symbolic_model=SymbolicModel(
                    expression="3.0",
                    params={
                        "expression_sanitized": "3.0",
                        "sanitized_feature_names": ["obs_0_"],
                        "feature_aliases": {"obs_0_": "obs[0]"},
                    },
                    score=0.0,
                ),
            ),
            "field_endocytosis[0]": symbolic.PolicyProfile(
                action_name="field_endocytosis[0]",
                obs_values=np.array([0.0, 1.0], dtype=np.float64),
                action_values=np.array([0.5, 0.5], dtype=np.float64),
                symbolic_model=SymbolicModel(
                    expression="5.0",
                    params={
                        "expression_sanitized": "5.0",
                        "sanitized_feature_names": ["obs_0_"],
                        "feature_aliases": {"obs_0_": "obs[0]"},
                    },
                    score=0.0,
                ),
            ),
        },
        input_stats={
            "obs_max": np.array([1.0], dtype=np.float32),
            "obs_median": np.array([0.0], dtype=np.float32),
            "rec_max": np.array([], dtype=np.float32),
            "rec_median": np.array([], dtype=np.float32),
            "tf_max": np.array([], dtype=np.float32),
            "tf_median": np.array([], dtype=np.float32),
        },
    )
    adapter = symbolic.SymbolicPolicyAdapter.from_symbolic_result(
        result,
        dims={"surf_prod": 1, "field_endocytosis": 1},
        move_dim=0,
        rec_dim=0,
        spatial_dim=0,
        feature_names=("obs[0]",),
        rate_cap=np.array([2.0], dtype=np.float32),
        endocytosis_cap=4.0,
    )
    sampled = adapter.sample_actions(
        params={},
        obs_vec=np.array([[0.25]], dtype=np.float32),
        tf=np.zeros((1, 0), dtype=np.float32),
        rec_conc=np.zeros((1, 0), dtype=np.float32),
        population_vec=np.zeros((0,), dtype=np.float32),
    )
    components = sampled["components"]
    np.testing.assert_allclose(np.asarray(components["surf_prod"]), np.array([[2.0]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(components["field_endocytosis"]),
        np.array([[4.0]], dtype=np.float32),
        atol=1e-6,
    )


def test_symbolic_policy_adapter_samples_lifecycle_probabilities_with_rng():
    result = symbolic.SymbolicPolicyResult(
        run_dir=Path("."),
        type_name="A",
        profiles={
            "p_birth[0]": symbolic.PolicyProfile(
                action_name="p_birth[0]",
                obs_values=np.array([0.0, 1.0], dtype=np.float64),
                action_values=np.array([0.25, 0.25], dtype=np.float64),
                symbolic_model=SymbolicModel(
                    expression="0.25",
                    params={
                        "expression_sanitized": "0.25",
                        "sanitized_feature_names": ["obs_0_"],
                        "feature_aliases": {"obs_0_": "obs[0]"},
                    },
                    score=0.0,
                ),
            ),
            "p_die[0]": symbolic.PolicyProfile(
                action_name="p_die[0]",
                obs_values=np.array([0.0, 1.0], dtype=np.float64),
                action_values=np.array([0.75, 0.75], dtype=np.float64),
                symbolic_model=SymbolicModel(
                    expression="0.75",
                    params={
                        "expression_sanitized": "0.75",
                        "sanitized_feature_names": ["obs_0_"],
                        "feature_aliases": {"obs_0_": "obs[0]"},
                    },
                    score=0.0,
                ),
            ),
        },
        input_stats={
            "obs_max": np.array([1.0], dtype=np.float32),
            "obs_median": np.array([0.0], dtype=np.float32),
            "rec_max": np.array([], dtype=np.float32),
            "rec_median": np.array([], dtype=np.float32),
            "tf_max": np.array([], dtype=np.float32),
            "tf_median": np.array([], dtype=np.float32),
        },
    )
    adapter = symbolic.SymbolicPolicyAdapter.from_symbolic_result(
        result,
        dims={"p_birth": 1, "p_die": 1},
        move_dim=0,
        rec_dim=0,
        spatial_dim=0,
        feature_names=("obs[0]",),
    )
    sampled = adapter.sample_actions(
        params={},
        obs_vec=np.zeros((4096, 1), dtype=np.float32),
        tf=np.zeros((4096, 0), dtype=np.float32),
        rec_conc=np.zeros((4096, 0), dtype=np.float32),
        population_vec=np.zeros((4096, 0), dtype=np.float32),
        rng=jax.random.PRNGKey(0),
    )

    birth = np.asarray(sampled["components"]["p_birth"])
    death = np.asarray(sampled["components"]["p_die"])
    assert set(np.unique(birth).tolist()) <= {0.0, 1.0}
    assert set(np.unique(death).tolist()) <= {0.0, 1.0}
    assert 0.20 < float(birth.mean()) < 0.30
    assert 0.70 < float(death.mean()) < 0.80
