# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from biomarl.analysis.representation import (
    EmbeddingConfig,
    ModeFitConfig,
    ProbePanelConfig,
    RepresentationSpec,
    TypeSummary,
    assign_type_modes,
    build_embedding_results,
    build_joint_policy_representations,
    build_probe_panel,
    build_type_rows,
    fit_mode_atlas,
    summarize_policy_sets,
)
from biomarl.analysis.types import TraceDataset, TraceEpisode


@dataclass(frozen=True)
class _FakeProbe:
    gain: float

    def packed_action_labels_for_type(self, type_name: str):
        assert type_name == "A"
        return ("act0", "act1")

    def evaluate(
        self,
        *,
        type_name: str,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        batch_axis: bool = False,
    ):
        del type_name, batch_axis
        obs = np.asarray(obs_vec, dtype=np.float32)
        tf_arr = np.asarray(tf, dtype=np.float32)
        rec = np.asarray(rec_conc, dtype=np.float32)
        if population_vec is None:
            pop = np.zeros((obs.shape[0], 1), dtype=np.float32)
        else:
            pop = np.asarray(population_vec, dtype=np.float32)
        packed = np.concatenate(
            [
                obs[:, :1] + self.gain * tf_arr[:, :1],
                rec[:, :1] + pop[:, :1],
            ],
            axis=1,
        )
        return SimpleNamespace(deterministic_packed_action=packed)


def _dataset_s1() -> TraceDataset:
    tensors = {
        "A/alive": np.array([[True, True], [True, False], [True, False]], dtype=bool),
        "A/life_id": np.array([[10, 20], [10, -1], [11, -1]], dtype=np.int32),
        "A/clone_id": np.array([[100, 200], [100, -1], [100, -1]], dtype=np.int32),
        "A/parent_id": np.full((3, 2), -1, dtype=np.int32),
        "A/obs": np.array(
            [
                [[0.0, 0.1], [5.0, 5.1]],
                [[0.2, 0.3], [0.0, 0.0]],
                [[0.4, 0.5], [0.0, 0.0]],
            ],
            dtype=np.float32,
        ),
        "A/tf_pre": np.array([[[0.0], [5.0]], [[0.1], [0.0]], [[0.2], [0.0]]], dtype=np.float32),
        "A/rec_conc": np.array([[[0.0], [5.0]], [[0.1], [0.0]], [[0.2], [0.0]]], dtype=np.float32),
        "A/population_pack": np.array([[[1.0], [1.0]], [[1.2], [1.2]], [[1.4], [1.4]]], dtype=np.float32),
        "A/packed_action": np.array(
            [
                [[0.1, 1.0], [5.1, 6.0]],
                [[0.3, 1.2], [0.0, 0.0]],
                [[0.6, 1.4], [0.0, 0.0]],
            ],
            dtype=np.float32,
        ),
    }
    episode = TraceEpisode(tensors=tensors, meta={"episode_index": 0, "step_count": 3, "max_steps": 3})
    return TraceDataset(episodes=[episode], meta={})


def _dataset_s2() -> TraceDataset:
    tensors = {
        "A/alive": np.array([[True, True], [True, True], [False, True]], dtype=bool),
        "A/life_id": np.array([[30, 40], [30, 40], [-1, 41]], dtype=np.int32),
        "A/clone_id": np.array([[300, 400], [300, 400], [-1, 400]], dtype=np.int32),
        "A/parent_id": np.full((3, 2), -1, dtype=np.int32),
        "A/obs": np.array(
            [
                [[5.2, 5.3], [5.4, 5.5]],
                [[5.6, 5.7], [5.8, 5.9]],
                [[0.0, 0.0], [6.0, 6.1]],
            ],
            dtype=np.float32,
        ),
        "A/tf_pre": np.array([[[5.1], [5.2]], [[5.3], [5.4]], [[0.0], [5.5]]], dtype=np.float32),
        "A/rec_conc": np.array([[[5.1], [5.2]], [[5.4], [5.5]], [[0.0], [5.7]]], dtype=np.float32),
        "A/population_pack": np.array([[[2.0], [2.0]], [[2.2], [2.2]], [[2.4], [2.4]]], dtype=np.float32),
    }
    episode = TraceEpisode(tensors=tensors, meta={"episode_index": 0, "step_count": 3, "max_steps": 3})
    return TraceDataset(episodes=[episode], meta={})


def _datasets():
    return {"set_low": _dataset_s1(), "set_high": _dataset_s2()}


def _default_spec() -> RepresentationSpec:
    return RepresentationSpec(
        internal_tensors=("rec_conc", "tf_pre"),
        context_tensors=("obs", "population_pack"),
        output_tensors=("packed_action",),
    )


def test_build_type_rows_flattens_alive_rows_and_zero_fills_missing_outputs():
    rows = build_type_rows(_datasets(), spec=_default_spec())
    type_rows = rows["A"]

    assert type_rows.n_rows == 9
    assert type_rows.internal_matrix.shape == (9, 2)
    assert type_rows.context_matrix.shape == (9, 3)
    assert type_rows.output_matrix.shape == (9, 2)

    s2_mask = type_rows.mask_for_policy_set("set_high")
    np.testing.assert_allclose(type_rows.tensor("packed_action")[s2_mask], 0.0)
    assert set(type_rows.policy_set_ids_unique()) == {"set_high", "set_low"}


def test_fit_mode_atlas_supports_kmeans_and_gmm():
    rows = build_type_rows(_datasets(), spec=_default_spec())

    atlas_kmeans = fit_mode_atlas(rows, ModeFitConfig(method="kmeans", n_modes=2, random_state=0))
    assign_kmeans = assign_type_modes(rows["A"], atlas_kmeans.by_type["A"])
    assert assign_kmeans.shape == (rows["A"].n_rows, 2)
    np.testing.assert_allclose(assign_kmeans.sum(axis=1), 1.0)

    atlas_gmm = fit_mode_atlas(rows, ModeFitConfig(method="gmm", n_modes=2, random_state=0))
    assign_gmm = assign_type_modes(rows["A"], atlas_gmm.by_type["A"])
    assert assign_gmm.shape == (rows["A"].n_rows, 2)
    np.testing.assert_allclose(assign_gmm.sum(axis=1), 1.0, atol=1e-6)
    assert atlas_gmm.by_type["A"].representative_indices.shape == (2,)


def test_probe_panel_and_response_summaries_are_consistent():
    rows = build_type_rows(_datasets(), spec=_default_spec())
    atlas = fit_mode_atlas(rows, ModeFitConfig(method="kmeans", n_modes=2, random_state=0))
    panel_a = build_probe_panel(rows, atlas, spec=_default_spec(), config=ProbePanelConfig(n_contexts=3))
    panel_b = build_probe_panel(rows, atlas, spec=_default_spec(), config=ProbePanelConfig(n_contexts=3))

    np.testing.assert_array_equal(panel_a.by_type["A"].context_indices, panel_b.by_type["A"].context_indices)
    assert len(np.unique(panel_a.by_type["A"].context_indices)) == 3

    probes = {"set_low": _FakeProbe(gain=1.0), "set_high": _FakeProbe(gain=2.0)}
    summaries = summarize_policy_sets(
        rows,
        atlas,
        panel_a,
        probes,
        spec=_default_spec(),
        include_clone_block=True,
    )

    response_low = summaries["set_low"]["A"].response
    response_high = summaries["set_high"]["A"].response
    assert response_low.shape == (2, 3, 2)
    assert response_high.shape == (2, 3, 2)
    assert summaries["set_low"]["A"].output_feature_names == ("act0", "act1")
    assert not np.allclose(response_low, response_high)


def test_life_id_drives_transitions_and_clone_id_drives_clone_occupancy():
    rows = build_type_rows(_datasets(), spec=_default_spec())
    atlas = fit_mode_atlas(rows, ModeFitConfig(method="kmeans", n_modes=2, random_state=0))
    panel = build_probe_panel(rows, atlas, spec=_default_spec(), config=ProbePanelConfig(n_contexts=2))
    summaries = summarize_policy_sets(
        rows,
        atlas,
        panel,
        {"set_low": _FakeProbe(gain=1.0), "set_high": _FakeProbe(gain=2.0)},
        spec=_default_spec(),
        include_clone_block=True,
    )

    centers = atlas.by_type["A"].centers
    low_mode, high_mode = np.argsort(np.sum(centers, axis=1))
    summary = summaries["set_low"]["A"]

    assert summary.occupancy[low_mode] > summary.occupancy[high_mode]
    np.testing.assert_allclose(summary.transition[low_mode, low_mode], 1.0, atol=1e-6)
    np.testing.assert_allclose(summary.transition[low_mode, high_mode], 0.0, atol=1e-6)
    np.testing.assert_allclose(summary.clone_occupancy[[low_mode, high_mode]], np.array([0.5, 0.5], dtype=np.float32), atol=1e-6)


def test_embedding_builder_preserves_blocks_and_zero_fills_missing_types():
    summary_a = TypeSummary(
        policy_set_id="p1",
        type_name="A",
        occupancy=np.array([0.25, 0.75], dtype=np.float32),
        transition=np.array([[1.0, 0.0], [0.25, 0.75]], dtype=np.float32),
        response=np.ones((2, 2, 2), dtype=np.float32),
        output_feature_names=("a0", "a1"),
        context_count=2,
        clone_occupancy=np.array([0.4, 0.6], dtype=np.float32),
    )
    summary_b = TypeSummary(
        policy_set_id="p1",
        type_name="B",
        occupancy=np.array([1.0], dtype=np.float32),
        transition=np.array([[1.0]], dtype=np.float32),
        response=np.full((1, 2, 1), 3.0, dtype=np.float32),
        output_feature_names=("b0",),
        context_count=2,
        clone_occupancy=np.array([1.0], dtype=np.float32),
    )
    summaries = {
        "p1": {"A": summary_a, "B": summary_b},
        "p2": {"A": summary_a},
    }

    embeddings = build_embedding_results(
        summaries,
        config=EmbeddingConfig(include_clone_block=True, type_order=("A", "B")),
    )

    p1 = embeddings["p1"]
    p2 = embeddings["p2"]
    assert p1.vector.shape == p2.vector.shape
    assert p1.blocks == p2.blocks

    b_blocks = [block for block in p2.blocks if block.type_name == "B"]
    assert b_blocks
    for block in b_blocks:
        np.testing.assert_allclose(p2.vector[block.start : block.stop], 0.0)


def test_build_joint_policy_representations_end_to_end():
    bundle = build_joint_policy_representations(
        _datasets(),
        {"set_low": _FakeProbe(gain=1.0), "set_high": _FakeProbe(gain=2.0)},
        spec=_default_spec(),
        mode_config=ModeFitConfig(method="kmeans", n_modes=2, random_state=0),
        probe_config=ProbePanelConfig(n_contexts=2),
        embedding_config=EmbeddingConfig(include_clone_block=True),
    )

    assert "A" in bundle.rows_by_type
    assert "A" in bundle.atlas.by_type
    assert "A" in bundle.probe_panel.by_type
    assert set(bundle.summaries.keys()) == {"set_low", "set_high"}
    assert set(bundle.embeddings.keys()) == {"set_low", "set_high"}
