# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import numpy as np

from biomarl.analysis import policy_probe


def test_packed_action_labels_order_and_names():
    dims = {
        "surf_prod": 2,
        "sec_prod": 1,
        "field_endocytosis": 1,
        "tf_dt": 2,
        "tf_sigma": 1,
        "p_birth": 1,
        "p_die": 1,
        "vel": 3,
    }
    labels = policy_probe.packed_action_labels(dims, move_dim=3)
    assert labels[:2] == ("surf_prod[0]", "surf_prod[1]")
    assert "sec_prod[0]" in labels
    assert "field_endocytosis[0]" in labels
    field_idx = labels.index("field_endocytosis[0]")
    assert labels[field_idx + 1 : field_idx + 4] == ("tf_dt[0]", "tf_dt[1]", "tf_sigma[0]")
    assert labels[-5:] == ("p_birth", "p_die", "vel[0]", "vel[1]", "vel[2]")


def test_packed_action_labels_use_named_differentiate_children():
    dims = {"p_birth": 1, "p_differentiate": 2}
    labels = policy_probe.packed_action_labels(
        dims,
        move_dim=0,
        differentiate_child_types=("A", "C"),
    )
    assert labels == ("p_birth", "p_differentiate[A]", "p_differentiate[C]")


def test_resolve_artifact_dir_accepts_artifact_path(tmp_path: Path):
    artifact = tmp_path / "artifact_a"
    artifact.mkdir()
    (artifact / "metadata.json").write_text("{}", encoding="utf-8")
    resolved = policy_probe.resolve_artifact_dir(artifact)
    assert resolved == artifact


def test_resolve_artifact_dir_from_wandb_run(tmp_path: Path):
    run_dir = tmp_path / "run-xyz"
    artifact_dir = run_dir / "files" / "artifacts" / "artifact_b"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "metadata.json").write_text("{}", encoding="utf-8")
    resolved = policy_probe.resolve_artifact_dir(run_dir)
    assert resolved == artifact_dir


def test_deterministic_rate_from_mu_lognormal_respects_cap():
    mu = np.array([[0.0, 2.0]], dtype=np.float32)  # exp -> [1, 7.389]
    out = policy_probe._deterministic_rate_from_mu(mu, rate_cap=5.0, mode="lognormal")
    np.testing.assert_allclose(np.asarray(out), np.array([[1.0, 5.0]], dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_deterministic_rate_from_mu_logistic_normal_respects_cap():
    mu = np.array([[0.0, 4.0]], dtype=np.float32)  # sigmoid -> [0.5, ~0.982]
    out = policy_probe._deterministic_rate_from_mu(mu, rate_cap=10.0, mode="logistic_normal")
    expected = np.array([[5.0, 10.0 * (1.0 / (1.0 + np.exp(-4.0)))]], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-6, atol=1e-6)


def test_deterministic_rate_from_mu_logistic_normal_supports_vector_caps():
    mu = np.array([[0.0, 0.0]], dtype=np.float32)
    out = policy_probe._deterministic_rate_from_mu(
        mu,
        rate_cap=np.array([2.0, 6.0], dtype=np.float32),
        mode="logistic_normal",
    )
    np.testing.assert_allclose(np.asarray(out), np.array([[1.0, 3.0]], dtype=np.float32), rtol=1e-6, atol=1e-6)


def test_build_generic_adapter_defaults_tf_update_alpha_for_old_type_static():
    class _OldTypeStatic:
        tf_dim = 2
        R = 1
        D = 1
        vmax = 3.0
        differentiate_child_types = ()

    adapter = policy_probe._build_generic_adapter(_OldTypeStatic(), {"surf_prod": 1}, move_dim=0, params={})
    assert adapter._policy.tf_update_alpha == 0.0


def test_complete_deterministic_components_for_packing_pads_missing_tf_heads():
    completed = policy_probe._complete_deterministic_components_for_packing(
        {"sec_prod": np.array([[0.2, 0.4]], dtype=np.float32)},
        {"sec_prod": 2, "tf_dt": 2, "tf_sigma": 1},
        batch_size=1,
    )

    np.testing.assert_allclose(completed["sec_prod"], np.array([[0.2, 0.4]], dtype=np.float32))
    np.testing.assert_allclose(completed["tf_dt"], np.zeros((1, 2), dtype=np.float32))
    np.testing.assert_allclose(completed["tf_sigma"], np.zeros((1, 1), dtype=np.float32))
