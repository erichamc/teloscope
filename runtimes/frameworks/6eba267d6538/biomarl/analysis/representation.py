# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from biomarl.analysis.policy_probe import PolicyProbe
from biomarl.analysis.types import TraceDataset


ArrayDict = Dict[str, np.ndarray]


@dataclass(frozen=True)
class RepresentationSpec:
    """Configuration for converting traces into comparable representation inputs."""

    internal_tensors: Tuple[str, ...] = ("rec_conc", "tf_pre")
    context_tensors: Tuple[str, ...] = ("obs", "population_pack")
    output_tensors: Tuple[str, ...] = ("n1_mu", "bd_logits", "n4_mu", "n5_mu", "packed_action")
    alive_tensor: str = "alive"
    life_id_tensor: str = "life_id"
    clone_id_tensor: str = "clone_id"
    parent_id_tensor: str = "parent_id"
    obs_tensor: str = "obs"
    tf_input_tensor: str = "tf_pre"
    rec_input_tensor: str = "rec_conc"
    population_input_tensor: str = "population_pack"
    alive_only: bool = True
    float_dtype: Any = np.float32

    def selected_tensors(self) -> Tuple[str, ...]:
        ordered = list(self.internal_tensors)
        ordered.extend(self.context_tensors)
        ordered.extend(self.output_tensors)
        ordered.extend(
            tensor
            for tensor in (
                self.obs_tensor,
                self.tf_input_tensor,
                self.rec_input_tensor,
                self.population_input_tensor,
            )
            if tensor is not None
        )
        seen = set()
        unique = []
        for name in ordered:
            if not name or name in seen:
                continue
            seen.add(name)
            unique.append(name)
        return tuple(unique)


@dataclass(frozen=True)
class ModeFitConfig:
    method: str = "kmeans"
    n_modes: int = 4
    normalize: bool = True
    random_state: int = 0
    max_iter: int = 300
    covariance_type: str = "full"
    reg_covar: float = 1e-6
    n_init: int = 10


@dataclass(frozen=True)
class ProbePanelConfig:
    n_contexts: int = 8
    normalize_contexts: bool = True


@dataclass(frozen=True)
class EmbeddingConfig:
    include_clone_block: bool = False
    normalize_blocks: bool = False
    type_order: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class TypeRows:
    type_name: str
    policy_set_ids: np.ndarray
    episode_index: np.ndarray
    step_index: np.ndarray
    agent_index: np.ndarray
    alive: np.ndarray
    life_id: np.ndarray
    clone_id: np.ndarray
    parent_id: np.ndarray
    tensors: ArrayDict
    tensor_feature_names: Dict[str, Tuple[str, ...]]
    internal_matrix: np.ndarray
    context_matrix: np.ndarray
    output_matrix: np.ndarray
    internal_slices: Dict[str, Tuple[int, int]]
    context_slices: Dict[str, Tuple[int, int]]
    output_slices: Dict[str, Tuple[int, int]]
    internal_feature_names: Tuple[str, ...]
    context_feature_names: Tuple[str, ...]
    output_feature_names: Tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return int(self.policy_set_ids.shape[0])

    def tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            return np.zeros((self.n_rows, 0), dtype=np.float32)
        return self.tensors[name]

    def mask_for_policy_set(self, policy_set_id: str) -> np.ndarray:
        return np.asarray(self.policy_set_ids == policy_set_id, dtype=bool)

    def policy_set_ids_unique(self) -> Tuple[str, ...]:
        values = np.asarray(self.policy_set_ids, dtype=object)
        return tuple(str(v) for v in np.unique(values))


@dataclass(frozen=True)
class TypeModeAtlas:
    type_name: str
    method: str
    n_modes_requested: int
    n_modes_effective: int
    normalize: bool
    feature_names: Tuple[str, ...]
    centers: np.ndarray
    representative_indices: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    model: Optional[Any] = None


@dataclass(frozen=True)
class ModeAtlas:
    by_type: Dict[str, TypeModeAtlas]
    config: ModeFitConfig

    def type_order(self) -> Tuple[str, ...]:
        return tuple(sorted(self.by_type.keys()))


@dataclass(frozen=True)
class TypeProbePanel:
    type_name: str
    context_indices: np.ndarray
    internal_indices: np.ndarray
    context_matrix: np.ndarray
    internal_matrix: np.ndarray
    context_feature_names: Tuple[str, ...]
    internal_feature_names: Tuple[str, ...]
    context_tensors: ArrayDict
    internal_tensors: ArrayDict

    @property
    def n_contexts(self) -> int:
        return int(self.context_indices.shape[0])

    @property
    def n_modes(self) -> int:
        return int(self.internal_indices.shape[0])


@dataclass(frozen=True)
class ProbePanel:
    by_type: Dict[str, TypeProbePanel]
    config: ProbePanelConfig


@dataclass(frozen=True)
class TypeSummary:
    policy_set_id: str
    type_name: str
    occupancy: np.ndarray
    transition: np.ndarray
    response: np.ndarray
    output_feature_names: Tuple[str, ...]
    context_count: int
    clone_occupancy: Optional[np.ndarray] = None


@dataclass(frozen=True)
class EmbeddingBlock:
    name: str
    type_name: str
    start: int
    stop: int
    shape: Tuple[int, ...]
    labels: Tuple[str, ...]


@dataclass(frozen=True)
class EmbeddingResult:
    policy_set_id: str
    vector: np.ndarray
    blocks: Tuple[EmbeddingBlock, ...]


@dataclass(frozen=True)
class RepresentationBundle:
    spec: RepresentationSpec
    rows_by_type: Dict[str, TypeRows]
    atlas: ModeAtlas
    probe_panel: ProbePanel
    summaries: Dict[str, Dict[str, TypeSummary]]
    embeddings: Dict[str, EmbeddingResult]


@dataclass(frozen=True)
class _RawTypeChunk:
    type_name: str
    policy_set_id: str
    policy_set_ids: np.ndarray
    episode_index: np.ndarray
    step_index: np.ndarray
    agent_index: np.ndarray
    alive: np.ndarray
    life_id: np.ndarray
    clone_id: np.ndarray
    parent_id: np.ndarray
    tensors: ArrayDict
    tensor_feature_names: Dict[str, Tuple[str, ...]]

    @property
    def n_rows(self) -> int:
        return int(self.policy_set_ids.shape[0])


def build_type_rows(
    datasets: Mapping[str, TraceDataset],
    spec: Optional[RepresentationSpec] = None,
) -> Dict[str, TypeRows]:
    """Flatten traced rollouts into pooled per-type row tables."""

    spec = spec or RepresentationSpec()
    chunks_by_type: Dict[str, list[_RawTypeChunk]] = {}
    widths_by_type: Dict[str, Dict[str, int]] = {}

    for policy_set_id, dataset in datasets.items():
        dataset_chunks = _extract_dataset_chunks(policy_set_id, dataset, spec)
        for type_name, chunks in dataset_chunks.items():
            if not chunks:
                continue
            chunks_by_type.setdefault(type_name, []).extend(chunks)
            width_map = widths_by_type.setdefault(type_name, {})
            for chunk in chunks:
                for tensor_name, arr in chunk.tensors.items():
                    width_map[tensor_name] = max(width_map.get(tensor_name, 0), int(arr.shape[1]))

    rows_by_type: Dict[str, TypeRows] = {}
    for type_name, chunks in chunks_by_type.items():
        rows_by_type[type_name] = _assemble_type_rows(type_name, chunks, widths_by_type.get(type_name, {}), spec)
    return rows_by_type


def fit_mode_atlas(
    rows_by_type: Mapping[str, TypeRows],
    config: Optional[ModeFitConfig] = None,
) -> ModeAtlas:
    """Fit a shared internal-state atlas per type."""

    config = config or ModeFitConfig()
    by_type: Dict[str, TypeModeAtlas] = {}
    for type_name, rows in rows_by_type.items():
        X = np.asarray(rows.internal_matrix, dtype=np.float64)
        n_rows, n_features = X.shape
        if n_rows == 0:
            by_type[type_name] = TypeModeAtlas(
                type_name=type_name,
                method=config.method,
                n_modes_requested=int(config.n_modes),
                n_modes_effective=0,
                normalize=bool(config.normalize),
                feature_names=rows.internal_feature_names,
                centers=np.zeros((0, n_features), dtype=np.float64),
                representative_indices=np.zeros((0,), dtype=np.int32),
                mean=np.zeros((n_features,), dtype=np.float64),
                scale=np.ones((n_features,), dtype=np.float64),
                model=None,
            )
            continue

        mean = np.zeros((n_features,), dtype=np.float64)
        scale = np.ones((n_features,), dtype=np.float64)
        X_fit = X.copy()
        if config.normalize and n_features > 0:
            mean = np.mean(X_fit, axis=0)
            scale = np.std(X_fit, axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            X_fit = (X_fit - mean) / scale

        if n_features == 0:
            representative_indices = np.zeros((1,), dtype=np.int32)
            by_type[type_name] = TypeModeAtlas(
                type_name=type_name,
                method=config.method,
                n_modes_requested=int(config.n_modes),
                n_modes_effective=1,
                normalize=bool(config.normalize),
                feature_names=rows.internal_feature_names,
                centers=np.zeros((1, 0), dtype=np.float64),
                representative_indices=representative_indices,
                mean=mean,
                scale=scale,
                model=None,
            )
            continue

        n_modes = max(1, min(int(config.n_modes), n_rows))
        method = str(config.method).lower()
        if method == "kmeans":
            model = KMeans(
                n_clusters=n_modes,
                n_init=int(config.n_init),
                random_state=int(config.random_state),
                max_iter=int(config.max_iter),
            )
            model.fit(X_fit)
            centers_fit = np.asarray(model.cluster_centers_, dtype=np.float64)
            centers = _inverse_standardize(centers_fit, mean, scale, config.normalize)
            assignments = _one_hot(np.asarray(model.labels_, dtype=np.int32), n_modes)
        elif method == "gmm":
            model = GaussianMixture(
                n_components=n_modes,
                covariance_type=str(config.covariance_type),
                reg_covar=float(config.reg_covar),
                random_state=int(config.random_state),
                max_iter=int(config.max_iter),
            )
            model.fit(X_fit)
            centers_fit = np.asarray(model.means_, dtype=np.float64)
            centers = _inverse_standardize(centers_fit, mean, scale, config.normalize)
            assignments = np.asarray(model.predict_proba(X_fit), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported mode method '{config.method}'. Expected 'kmeans' or 'gmm'.")

        representative_indices = _representative_indices(X_fit, assignments, centers_fit, method)
        by_type[type_name] = TypeModeAtlas(
            type_name=type_name,
            method=method,
            n_modes_requested=int(config.n_modes),
            n_modes_effective=int(n_modes),
            normalize=bool(config.normalize),
            feature_names=rows.internal_feature_names,
            centers=centers,
            representative_indices=representative_indices,
            mean=mean,
            scale=scale,
            model=model,
        )

    return ModeAtlas(by_type=by_type, config=config)


def assign_type_modes(rows: TypeRows, atlas: TypeModeAtlas) -> np.ndarray:
    """Assign pooled rows to shared internal-state modes."""

    if atlas.n_modes_effective == 0:
        return np.zeros((rows.n_rows, 0), dtype=np.float64)
    if rows.n_rows == 0:
        return np.zeros((0, atlas.n_modes_effective), dtype=np.float64)
    if rows.internal_matrix.shape[1] == 0:
        return np.ones((rows.n_rows, 1), dtype=np.float64)

    X = np.asarray(rows.internal_matrix, dtype=np.float64)
    if atlas.normalize:
        X = (X - atlas.mean) / atlas.scale

    if atlas.method == "kmeans":
        if atlas.model is None:
            return np.ones((rows.n_rows, atlas.n_modes_effective), dtype=np.float64)
        labels = np.asarray(atlas.model.predict(X), dtype=np.int32)
        return _one_hot(labels, atlas.n_modes_effective)
    if atlas.method == "gmm":
        if atlas.model is None:
            return np.ones((rows.n_rows, atlas.n_modes_effective), dtype=np.float64)
        return np.asarray(atlas.model.predict_proba(X), dtype=np.float64)
    raise ValueError(f"Unsupported atlas method '{atlas.method}'.")


def build_probe_panel(
    rows_by_type: Mapping[str, TypeRows],
    atlas: ModeAtlas,
    spec: Optional[RepresentationSpec] = None,
    config: Optional[ProbePanelConfig] = None,
) -> ProbePanel:
    """Build pooled medoid probe contexts and internal representatives per type."""

    spec = spec or RepresentationSpec()
    config = config or ProbePanelConfig()
    by_type: Dict[str, TypeProbePanel] = {}

    for type_name, rows in rows_by_type.items():
        type_atlas = atlas.by_type.get(type_name)
        if type_atlas is None:
            continue

        context_indices = _select_context_medoids(
            rows.context_matrix,
            n_select=int(config.n_contexts),
            normalize=bool(config.normalize_contexts),
        )
        internal_indices = np.asarray(type_atlas.representative_indices, dtype=np.int32)

        context_tensors = {
            name: rows.tensor(name)[context_indices]
            for name in _probe_tensor_names(spec)
        }
        internal_tensors = {
            name: rows.tensor(name)[internal_indices]
            for name in _probe_tensor_names(spec)
        }

        by_type[type_name] = TypeProbePanel(
            type_name=type_name,
            context_indices=context_indices,
            internal_indices=internal_indices,
            context_matrix=rows.context_matrix[context_indices] if context_indices.size else np.zeros((0, rows.context_matrix.shape[1]), dtype=np.float32),
            internal_matrix=rows.internal_matrix[internal_indices] if internal_indices.size else np.zeros((0, rows.internal_matrix.shape[1]), dtype=np.float32),
            context_feature_names=rows.context_feature_names,
            internal_feature_names=rows.internal_feature_names,
            context_tensors=context_tensors,
            internal_tensors=internal_tensors,
        )

    return ProbePanel(by_type=by_type, config=config)


def prepare_policy_probes(
    probes_or_paths: Mapping[str, Union[PolicyProbe, str, Path, Any]],
) -> Dict[str, PolicyProbe]:
    probes: Dict[str, PolicyProbe] = {}
    for policy_set_id, value in probes_or_paths.items():
        if isinstance(value, PolicyProbe) or (
            hasattr(value, "evaluate") and hasattr(value, "packed_action_labels_for_type")
        ):
            probes[policy_set_id] = value  # type: ignore[assignment]
        else:
            probes[policy_set_id] = PolicyProbe.from_run_dir(value)
    return probes


def summarize_policy_sets(
    rows_by_type: Mapping[str, TypeRows],
    atlas: ModeAtlas,
    probe_panel: ProbePanel,
    probes_or_paths: Mapping[str, Union[PolicyProbe, str, Path]],
    spec: Optional[RepresentationSpec] = None,
    *,
    include_clone_block: bool = False,
) -> Dict[str, Dict[str, TypeSummary]]:
    """Compute occupancy, transition, and conditional response summaries."""

    spec = spec or RepresentationSpec()
    probes = prepare_policy_probes(probes_or_paths)
    policy_set_ids = _ordered_policy_set_ids(rows_by_type, probes.keys())
    missing = [policy_set_id for policy_set_id in policy_set_ids if policy_set_id not in probes]
    if missing:
        raise ValueError(f"Missing PolicyProbe inputs for policy sets: {missing}")
    summaries: Dict[str, Dict[str, TypeSummary]] = {policy_set_id: {} for policy_set_id in policy_set_ids}

    for type_name, rows in rows_by_type.items():
        type_atlas = atlas.by_type.get(type_name)
        if type_atlas is None:
            continue
        assignments = assign_type_modes(rows, type_atlas)
        panel = probe_panel.by_type.get(type_name)
        output_labels = _output_labels_for_type(type_name, probes)
        output_dim = len(output_labels)

        for policy_set_id in policy_set_ids:
            mask = rows.mask_for_policy_set(policy_set_id)
            occupancy = _occupancy_from_assignments(assignments[mask], type_atlas.n_modes_effective)
            transition = _transition_matrix(rows, assignments, mask, type_atlas.n_modes_effective)
            clone_occupancy = None
            if include_clone_block:
                clone_occupancy = _clone_level_occupancy(rows, assignments, mask, type_atlas.n_modes_effective)

            response = np.zeros(
                (
                    type_atlas.n_modes_effective,
                    panel.n_contexts if panel is not None else 0,
                    output_dim,
                ),
                dtype=np.float32,
            )
            if panel is not None and type_atlas.n_modes_effective > 0 and panel.n_contexts > 0:
                response = _evaluate_type_responses(
                    policy_set_id=policy_set_id,
                    type_name=type_name,
                    probe=probes[policy_set_id],
                    panel=panel,
                    spec=spec,
                )

            summaries[policy_set_id][type_name] = TypeSummary(
                policy_set_id=policy_set_id,
                type_name=type_name,
                occupancy=occupancy,
                transition=transition,
                response=response,
                output_feature_names=output_labels,
                context_count=panel.n_contexts if panel is not None else 0,
                clone_occupancy=clone_occupancy,
            )

    return summaries


def build_embedding_results(
    summaries: Mapping[str, Mapping[str, TypeSummary]],
    config: Optional[EmbeddingConfig] = None,
) -> Dict[str, EmbeddingResult]:
    """Flatten block-preserving summaries into fixed-length embeddings."""

    config = config or EmbeddingConfig()
    policy_set_ids = tuple(sorted(summaries.keys()))
    type_order = config.type_order
    if type_order is None:
        type_names = set()
        for per_type in summaries.values():
            type_names.update(per_type.keys())
        type_order = tuple(sorted(type_names))

    templates = _summary_templates(summaries, type_order)
    embeddings: Dict[str, EmbeddingResult] = {}
    for policy_set_id in policy_set_ids:
        vector_parts: list[np.ndarray] = []
        blocks: list[EmbeddingBlock] = []
        offset = 0
        per_type = summaries.get(policy_set_id, {})
        for type_name in type_order:
            template = templates.get(type_name)
            if template is None:
                continue
            summary = per_type.get(type_name)
            if summary is None:
                occupancy = np.zeros(template["occupancy_shape"], dtype=np.float32)
                transition = np.zeros(template["transition_shape"], dtype=np.float32)
                response = np.zeros(template["response_shape"], dtype=np.float32)
                clone_occupancy = (
                    np.zeros(template["clone_shape"], dtype=np.float32)
                    if config.include_clone_block and template["clone_shape"][0] > 0
                    else None
                )
                output_labels = template["output_labels"]
                context_count = template["response_shape"][1]
            else:
                occupancy = np.asarray(summary.occupancy, dtype=np.float32)
                transition = np.asarray(summary.transition, dtype=np.float32)
                response = np.asarray(summary.response, dtype=np.float32)
                clone_occupancy = (
                    None
                    if summary.clone_occupancy is None
                    else np.asarray(summary.clone_occupancy, dtype=np.float32)
                )
                output_labels = summary.output_feature_names
                context_count = summary.context_count

            offset, block = _append_block(
                vector_parts,
                blocks,
                offset,
                name="occupancy",
                type_name=type_name,
                data=occupancy,
                labels=tuple(f"mode_{i}" for i in range(occupancy.shape[0])),
                normalize=config.normalize_blocks,
            )
            offset, block = _append_block(
                vector_parts,
                blocks,
                offset,
                name="transition",
                type_name=type_name,
                data=transition,
                labels=tuple(
                    f"mode_{i}->mode_{j}"
                    for i in range(transition.shape[0])
                    for j in range(transition.shape[1])
                ),
                normalize=config.normalize_blocks,
            )
            response_labels = tuple(
                f"mode_{mode_idx}|context_{ctx_idx}|{label}"
                for mode_idx in range(response.shape[0])
                for ctx_idx in range(context_count)
                for label in output_labels
            )
            offset, block = _append_block(
                vector_parts,
                blocks,
                offset,
                name="response",
                type_name=type_name,
                data=response,
                labels=response_labels,
                normalize=config.normalize_blocks,
            )
            if config.include_clone_block:
                clone_data = clone_occupancy
                if clone_data is None:
                    clone_data = np.zeros(template["clone_shape"], dtype=np.float32)
                offset, block = _append_block(
                    vector_parts,
                    blocks,
                    offset,
                    name="clone_occupancy",
                    type_name=type_name,
                    data=clone_data,
                    labels=tuple(f"clone_mode_{i}" for i in range(clone_data.shape[0])),
                    normalize=config.normalize_blocks,
                )

        vector = np.concatenate(vector_parts, axis=0) if vector_parts else np.zeros((0,), dtype=np.float32)
        embeddings[policy_set_id] = EmbeddingResult(
            policy_set_id=policy_set_id,
            vector=vector,
            blocks=tuple(blocks),
        )
    return embeddings


def build_joint_policy_representations(
    datasets: Mapping[str, TraceDataset],
    probes_or_paths: Mapping[str, Union[PolicyProbe, str, Path]],
    *,
    spec: Optional[RepresentationSpec] = None,
    mode_config: Optional[ModeFitConfig] = None,
    probe_config: Optional[ProbePanelConfig] = None,
    embedding_config: Optional[EmbeddingConfig] = None,
) -> RepresentationBundle:
    """End-to-end representation builder for joint policy sets."""

    spec = spec or RepresentationSpec()
    embedding_config = embedding_config or EmbeddingConfig()
    rows_by_type = build_type_rows(datasets, spec=spec)
    atlas = fit_mode_atlas(rows_by_type, config=mode_config)
    panel = build_probe_panel(rows_by_type, atlas, spec=spec, config=probe_config)
    summaries = summarize_policy_sets(
        rows_by_type,
        atlas,
        panel,
        probes_or_paths,
        spec=spec,
        include_clone_block=embedding_config.include_clone_block,
    )
    embeddings = build_embedding_results(summaries, config=embedding_config)
    return RepresentationBundle(
        spec=spec,
        rows_by_type=rows_by_type,
        atlas=atlas,
        probe_panel=panel,
        summaries=summaries,
        embeddings=embeddings,
    )


def _extract_dataset_chunks(
    policy_set_id: str,
    dataset: TraceDataset,
    spec: RepresentationSpec,
) -> Dict[str, list[_RawTypeChunk]]:
    chunks_by_type: Dict[str, list[_RawTypeChunk]] = {}
    selected_tensors = spec.selected_tensors()
    for episode in dataset.episodes:
        grouped = _episode_tensors_by_type(episode.tensors)
        for type_name, tensors in grouped.items():
            alive_tensor = tensors.get(spec.alive_tensor)
            step_limit = _step_limit(episode, tensors.values())
            n_agents = _infer_agent_count(tensors, step_limit, spec)
            if n_agents <= 0 or step_limit <= 0:
                continue

            alive = _flatten_bool_tensor(
                alive_tensor,
                steps=step_limit,
                n_agents=n_agents,
                default=True,
            )
            mask = alive if spec.alive_only else np.ones_like(alive, dtype=bool)
            if not np.any(mask):
                continue

            metadata = _build_row_metadata(
                policy_set_id=policy_set_id,
                episode_index=int(episode.meta.get("episode_index", 0)),
                steps=step_limit,
                n_agents=n_agents,
                mask=mask,
                tensors=tensors,
                spec=spec,
            )
            flat_tensors: ArrayDict = {}
            feature_names: Dict[str, Tuple[str, ...]] = {}
            for tensor_name in selected_tensors:
                arr = tensors.get(tensor_name)
                flat = _flatten_float_tensor(
                    arr,
                    steps=step_limit,
                    n_agents=n_agents,
                    mask=mask,
                    dtype=spec.float_dtype,
                )
                flat_tensors[tensor_name] = flat
                feature_names[tensor_name] = _feature_names(tensor_name, flat.shape[1])

            chunks_by_type.setdefault(type_name, []).append(
                _RawTypeChunk(
                    type_name=type_name,
                    policy_set_id=policy_set_id,
                    policy_set_ids=metadata["policy_set_ids"],
                    episode_index=metadata["episode_index"],
                    step_index=metadata["step_index"],
                    agent_index=metadata["agent_index"],
                    alive=metadata["alive"],
                    life_id=metadata["life_id"],
                    clone_id=metadata["clone_id"],
                    parent_id=metadata["parent_id"],
                    tensors=flat_tensors,
                    tensor_feature_names=feature_names,
                )
            )
    return chunks_by_type


def _assemble_type_rows(
    type_name: str,
    chunks: Sequence[_RawTypeChunk],
    width_map: Mapping[str, int],
    spec: RepresentationSpec,
) -> TypeRows:
    tensors: ArrayDict = {}
    tensor_feature_names: Dict[str, Tuple[str, ...]] = {}
    selected_tensors = spec.selected_tensors()
    policy_set_ids = np.concatenate([chunk.policy_set_ids for chunk in chunks], axis=0)
    episode_index = np.concatenate([chunk.episode_index for chunk in chunks], axis=0)
    step_index = np.concatenate([chunk.step_index for chunk in chunks], axis=0)
    agent_index = np.concatenate([chunk.agent_index for chunk in chunks], axis=0)
    alive = np.concatenate([chunk.alive for chunk in chunks], axis=0)
    life_id = np.concatenate([chunk.life_id for chunk in chunks], axis=0)
    clone_id = np.concatenate([chunk.clone_id for chunk in chunks], axis=0)
    parent_id = np.concatenate([chunk.parent_id for chunk in chunks], axis=0)

    for tensor_name in selected_tensors:
        width = int(width_map.get(tensor_name, 0))
        if width <= 0:
            tensors[tensor_name] = np.zeros((policy_set_ids.shape[0], 0), dtype=spec.float_dtype)
            tensor_feature_names[tensor_name] = tuple()
            continue
        parts = []
        for chunk in chunks:
            arr = chunk.tensors.get(tensor_name)
            if arr is None or arr.shape[1] == 0:
                parts.append(np.zeros((chunk.n_rows, width), dtype=spec.float_dtype))
                continue
            if arr.shape[1] < width:
                pad = np.zeros((arr.shape[0], width - arr.shape[1]), dtype=arr.dtype)
                arr = np.concatenate([arr, pad], axis=1)
            parts.append(arr.astype(spec.float_dtype, copy=False))
        tensors[tensor_name] = np.concatenate(parts, axis=0)
        tensor_feature_names[tensor_name] = _feature_names(tensor_name, width)

    internal_matrix, internal_slices, internal_labels = _combine_named_arrays(
        tensors,
        tensor_feature_names,
        spec.internal_tensors,
    )
    context_matrix, context_slices, context_labels = _combine_named_arrays(
        tensors,
        tensor_feature_names,
        spec.context_tensors,
    )
    output_matrix, output_slices, output_labels = _combine_named_arrays(
        tensors,
        tensor_feature_names,
        spec.output_tensors,
    )

    return TypeRows(
        type_name=type_name,
        policy_set_ids=policy_set_ids,
        episode_index=episode_index,
        step_index=step_index,
        agent_index=agent_index,
        alive=alive,
        life_id=life_id,
        clone_id=clone_id,
        parent_id=parent_id,
        tensors=tensors,
        tensor_feature_names=tensor_feature_names,
        internal_matrix=internal_matrix,
        context_matrix=context_matrix,
        output_matrix=output_matrix,
        internal_slices=internal_slices,
        context_slices=context_slices,
        output_slices=output_slices,
        internal_feature_names=internal_labels,
        context_feature_names=context_labels,
        output_feature_names=output_labels,
    )


def _episode_tensors_by_type(tensors: Mapping[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for key, value in tensors.items():
        if "/" not in key:
            continue
        type_name, tensor_name = key.split("/", 1)
        grouped.setdefault(type_name, {})[tensor_name] = np.asarray(value)
    return grouped


def _step_limit(episode: Any, tensors: Iterable[np.ndarray]) -> int:
    step_count = int(episode.meta.get("step_count", 0))
    lengths = [int(np.asarray(arr).shape[0]) for arr in tensors if np.asarray(arr).ndim >= 1]
    if not lengths:
        return step_count
    if step_count <= 0:
        return min(lengths)
    return max(0, min(step_count, min(lengths)))


def _infer_agent_count(
    tensors: Mapping[str, np.ndarray],
    step_limit: int,
    spec: RepresentationSpec,
) -> int:
    preferred = (
        spec.alive_tensor,
        spec.life_id_tensor,
        spec.clone_id_tensor,
        spec.obs_tensor,
        spec.rec_input_tensor,
        spec.tf_input_tensor,
    )
    for key in preferred:
        arr = tensors.get(key)
        if arr is None:
            continue
        arr = np.asarray(arr)
        if arr.ndim >= 2 and arr.shape[0] >= step_limit:
            return int(arr.shape[1])
    for arr in tensors.values():
        arr = np.asarray(arr)
        if arr.ndim >= 2 and arr.shape[0] >= step_limit:
            return int(arr.shape[1])
    return 0


def _reshape_for_rows(
    arr: Optional[np.ndarray],
    *,
    steps: int,
    n_agents: int,
    default_value: float = 0.0,
    dtype: Any = np.float32,
) -> np.ndarray:
    if steps <= 0 or n_agents <= 0:
        return np.zeros((0, 0), dtype=dtype)

    if arr is None:
        base = np.full((steps, n_agents, 1), default_value, dtype=dtype)
        return base.reshape(steps * n_agents, 1)

    arr = np.asarray(arr)
    arr = arr[:steps]
    if arr.ndim == 0:
        arr = np.full((steps, n_agents, 1), arr.item(), dtype=dtype)
    elif arr.ndim == 1:
        arr = np.broadcast_to(arr[:, None, None], (steps, n_agents, 1))
    elif arr.ndim == 2:
        if arr.shape[1] == n_agents:
            arr = arr[:, :, None]
        else:
            arr = np.broadcast_to(arr[:, None, :], (steps, n_agents, arr.shape[1]))
    elif arr.ndim >= 3:
        if arr.shape[1] == n_agents:
            arr = arr.reshape(steps, n_agents, -1)
        else:
            arr = arr.reshape(steps, 1, -1)
            arr = np.broadcast_to(arr, (steps, n_agents, arr.shape[-1]))
    return arr.astype(dtype, copy=False).reshape(steps * n_agents, -1)


def _flatten_float_tensor(
    arr: Optional[np.ndarray],
    *,
    steps: int,
    n_agents: int,
    mask: np.ndarray,
    dtype: Any,
) -> np.ndarray:
    if arr is None:
        return np.zeros((int(np.count_nonzero(mask)), 0), dtype=dtype)
    flat = _reshape_for_rows(arr, steps=steps, n_agents=n_agents, default_value=0.0, dtype=dtype)
    if flat.shape[0] == 0:
        return flat
    return flat[mask]


def _flatten_bool_tensor(
    arr: Optional[np.ndarray],
    *,
    steps: int,
    n_agents: int,
    default: bool,
) -> np.ndarray:
    value = 1.0 if default else 0.0
    flat = _reshape_for_rows(arr, steps=steps, n_agents=n_agents, default_value=value, dtype=np.float32)
    return flat[:, 0].astype(bool, copy=False)


def _flatten_int_tensor(
    arr: Optional[np.ndarray],
    *,
    steps: int,
    n_agents: int,
    mask: np.ndarray,
    default_value: int,
) -> np.ndarray:
    flat = _reshape_for_rows(arr, steps=steps, n_agents=n_agents, default_value=float(default_value), dtype=np.float32)
    if flat.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    return flat[mask, 0].astype(np.int32, copy=False)


def _build_row_metadata(
    *,
    policy_set_id: str,
    episode_index: int,
    steps: int,
    n_agents: int,
    mask: np.ndarray,
    tensors: Mapping[str, np.ndarray],
    spec: RepresentationSpec,
) -> Dict[str, np.ndarray]:
    step_index = np.repeat(np.arange(steps, dtype=np.int32), n_agents)
    agent_index = np.tile(np.arange(n_agents, dtype=np.int32), steps)
    policy_set_ids = np.repeat(np.asarray(policy_set_id, dtype=object), steps * n_agents)
    episode_arr = np.repeat(np.asarray(episode_index, dtype=np.int32), steps * n_agents)
    alive = _flatten_bool_tensor(
        tensors.get(spec.alive_tensor),
        steps=steps,
        n_agents=n_agents,
        default=True,
    )
    return {
        "policy_set_ids": policy_set_ids[mask],
        "episode_index": episode_arr[mask],
        "step_index": step_index[mask],
        "agent_index": agent_index[mask],
        "alive": alive[mask],
        "life_id": _flatten_int_tensor(tensors.get(spec.life_id_tensor), steps=steps, n_agents=n_agents, mask=mask, default_value=-1),
        "clone_id": _flatten_int_tensor(tensors.get(spec.clone_id_tensor), steps=steps, n_agents=n_agents, mask=mask, default_value=-1),
        "parent_id": _flatten_int_tensor(tensors.get(spec.parent_id_tensor), steps=steps, n_agents=n_agents, mask=mask, default_value=-1),
    }


def _combine_named_arrays(
    tensors: Mapping[str, np.ndarray],
    tensor_feature_names: Mapping[str, Tuple[str, ...]],
    ordered_names: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int]], Tuple[str, ...]]:
    parts = []
    slices: Dict[str, Tuple[int, int]] = {}
    labels: list[str] = []
    offset = 0
    row_count = 0
    for name in ordered_names:
        arr = np.asarray(tensors.get(name, np.zeros((0, 0), dtype=np.float32)))
        if row_count == 0:
            row_count = arr.shape[0]
        elif arr.shape[0] != row_count:
            raise ValueError(f"Tensor '{name}' row count {arr.shape[0]} does not match expected {row_count}.")
        width = int(arr.shape[1]) if arr.ndim == 2 else 0
        slices[name] = (offset, offset + width)
        parts.append(arr.astype(np.float32, copy=False))
        labels.extend(tensor_feature_names.get(name, tuple()))
        offset += width
    if not parts:
        return np.zeros((0, 0), dtype=np.float32), slices, tuple()
    matrix = np.concatenate(parts, axis=1) if parts else np.zeros((row_count, 0), dtype=np.float32)
    return matrix, slices, tuple(labels)


def _feature_names(name: str, width: int) -> Tuple[str, ...]:
    return tuple(f"{name}[{idx}]" for idx in range(width))


def _one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((labels.shape[0], n_classes), dtype=np.float64)
    if labels.size == 0 or n_classes == 0:
        return out
    out[np.arange(labels.shape[0]), labels] = 1.0
    return out


def _inverse_standardize(X: np.ndarray, mean: np.ndarray, scale: np.ndarray, normalize: bool) -> np.ndarray:
    if not normalize:
        return X
    return X * scale[None, :] + mean[None, :]


def _representative_indices(
    X: np.ndarray,
    assignments: np.ndarray,
    centers: np.ndarray,
    method: str,
) -> np.ndarray:
    if centers.shape[0] == 0:
        return np.zeros((0,), dtype=np.int32)
    out = np.full((centers.shape[0],), -1, dtype=np.int32)
    hard_labels = np.argmax(assignments, axis=1) if assignments.size else np.zeros((0,), dtype=np.int32)
    for mode_idx in range(centers.shape[0]):
        if method == "kmeans":
            candidates = np.flatnonzero(hard_labels == mode_idx)
            if candidates.size == 0:
                candidates = np.arange(X.shape[0], dtype=np.int32)
        else:
            probs = assignments[:, mode_idx]
            order = np.argsort(-probs)
            keep = min(max(1, int(np.count_nonzero(probs > 0.0))), 32)
            candidates = order[:keep].astype(np.int32)
            if candidates.size == 0:
                candidates = np.arange(X.shape[0], dtype=np.int32)
        center = centers[mode_idx]
        dists = np.sum((X[candidates] - center[None, :]) ** 2, axis=1)
        out[mode_idx] = int(candidates[int(np.argmin(dists))])
    return out


def _select_context_medoids(
    X: np.ndarray,
    *,
    n_select: int,
    normalize: bool,
) -> np.ndarray:
    if X.shape[0] == 0 or n_select <= 0:
        return np.zeros((0,), dtype=np.int32)
    n_select = min(int(n_select), int(X.shape[0]))
    if X.shape[1] == 0:
        return np.arange(n_select, dtype=np.int32)
    X_fit = np.asarray(X, dtype=np.float64)
    if normalize:
        mean = np.mean(X_fit, axis=0)
        scale = np.std(X_fit, axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        X_fit = (X_fit - mean) / scale

    center = np.mean(X_fit, axis=0, keepdims=True)
    first = int(np.argmin(np.sum((X_fit - center) ** 2, axis=1)))
    selected = [first]
    min_dist = np.sum((X_fit - X_fit[first : first + 1]) ** 2, axis=1)
    min_dist[first] = -np.inf
    while len(selected) < n_select:
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        candidate_dist = np.sum((X_fit - X_fit[next_idx : next_idx + 1]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, candidate_dist)
        min_dist[selected] = -np.inf
    return np.asarray(selected, dtype=np.int32)


def _probe_tensor_names(spec: RepresentationSpec) -> Tuple[str, ...]:
    names = [spec.obs_tensor, spec.tf_input_tensor, spec.rec_input_tensor]
    if spec.population_input_tensor:
        names.append(spec.population_input_tensor)
    seen = set()
    out = []
    for name in names:
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return tuple(out)


def _ordered_policy_set_ids(
    rows_by_type: Mapping[str, TypeRows],
    probe_ids: Iterable[str],
) -> Tuple[str, ...]:
    names = set(str(name) for name in probe_ids)
    for rows in rows_by_type.values():
        names.update(rows.policy_set_ids_unique())
    return tuple(sorted(names))


def _output_labels_for_type(type_name: str, probes: Mapping[str, PolicyProbe]) -> Tuple[str, ...]:
    labels: Optional[Tuple[str, ...]] = None
    for probe in probes.values():
        current = tuple(str(label) for label in probe.packed_action_labels_for_type(type_name))
        if labels is None:
            labels = current
            continue
        if labels != current:
            raise ValueError(f"Inconsistent packed action labels for type '{type_name}'.")
    return labels or tuple()


def _occupancy_from_assignments(assignments: np.ndarray, n_modes: int) -> np.ndarray:
    if assignments.shape[0] == 0 or n_modes == 0:
        return np.zeros((n_modes,), dtype=np.float32)
    return np.asarray(np.mean(assignments, axis=0), dtype=np.float32)


def _transition_matrix(
    rows: TypeRows,
    assignments: np.ndarray,
    mask: np.ndarray,
    n_modes: int,
) -> np.ndarray:
    if n_modes == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if not np.any(mask):
        return np.zeros((n_modes, n_modes), dtype=np.float32)

    subset_idx = np.flatnonzero(mask)
    order = np.lexsort(
        (
            rows.step_index[subset_idx],
            rows.life_id[subset_idx],
            rows.episode_index[subset_idx],
        )
    )
    idx = subset_idx[order]
    ep = rows.episode_index[idx]
    step = rows.step_index[idx]
    life = rows.life_id[idx]
    valid = (
        (life[:-1] >= 0)
        & (life[1:] >= 0)
        & (ep[1:] == ep[:-1])
        & (life[1:] == life[:-1])
        & (step[1:] == step[:-1] + 1)
    )
    if not np.any(valid):
        return np.zeros((n_modes, n_modes), dtype=np.float32)

    left = assignments[idx[:-1][valid]]
    right = assignments[idx[1:][valid]]
    counts = left.T @ right
    row_sums = counts.sum(axis=1, keepdims=True)
    transition = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0.0)
    return np.asarray(transition, dtype=np.float32)


def _clone_level_occupancy(
    rows: TypeRows,
    assignments: np.ndarray,
    mask: np.ndarray,
    n_modes: int,
) -> np.ndarray:
    if n_modes == 0 or not np.any(mask):
        return np.zeros((n_modes,), dtype=np.float32)
    clone_ids = rows.clone_id[mask]
    valid = clone_ids >= 0
    if not np.any(valid):
        return np.zeros((n_modes,), dtype=np.float32)
    clone_ids = clone_ids[valid]
    ass = assignments[mask][valid]
    clone_vectors = []
    for clone_id in np.unique(clone_ids):
        clone_vectors.append(np.mean(ass[clone_ids == clone_id], axis=0))
    if not clone_vectors:
        return np.zeros((n_modes,), dtype=np.float32)
    return np.asarray(np.mean(np.stack(clone_vectors, axis=0), axis=0), dtype=np.float32)


def _evaluate_type_responses(
    *,
    policy_set_id: str,
    type_name: str,
    probe: PolicyProbe,
    panel: TypeProbePanel,
    spec: RepresentationSpec,
) -> np.ndarray:
    output_labels = probe.packed_action_labels_for_type(type_name)
    out = np.zeros((panel.n_modes, panel.n_contexts, len(output_labels)), dtype=np.float32)
    if panel.n_modes == 0 or panel.n_contexts == 0:
        return out

    obs_context = panel.context_tensors.get(spec.obs_tensor, np.zeros((panel.n_contexts, 0), dtype=np.float32))
    pop_context = panel.context_tensors.get(spec.population_input_tensor)
    tf_modes = panel.internal_tensors.get(spec.tf_input_tensor, np.zeros((panel.n_modes, 0), dtype=np.float32))
    rec_modes = panel.internal_tensors.get(spec.rec_input_tensor, np.zeros((panel.n_modes, 0), dtype=np.float32))

    if obs_context.shape[1] == 0:
        raise ValueError(
            f"Probe panel for type '{type_name}' is missing required obs tensor '{spec.obs_tensor}'."
        )
    if tf_modes.shape[1] == 0:
        raise ValueError(
            f"Probe panel for type '{type_name}' is missing required tf tensor '{spec.tf_input_tensor}'."
        )
    if rec_modes.shape[1] == 0:
        raise ValueError(
            f"Probe panel for type '{type_name}' is missing required receptor tensor '{spec.rec_input_tensor}'."
        )

    for mode_idx in range(panel.n_modes):
        tf_batch = np.repeat(tf_modes[mode_idx : mode_idx + 1], panel.n_contexts, axis=0)
        rec_batch = np.repeat(rec_modes[mode_idx : mode_idx + 1], panel.n_contexts, axis=0)
        pop_batch = pop_context if pop_context is not None and pop_context.shape[1] > 0 else None
        result = probe.evaluate(
            type_name=type_name,
            obs_vec=obs_context,
            tf=tf_batch,
            rec_conc=rec_batch,
            population_vec=pop_batch,
            batch_axis=True,
        )
        packed = np.asarray(result.deterministic_packed_action, dtype=np.float32)
        if packed.ndim != 2:
            raise ValueError(
                f"Policy probe for policy set '{policy_set_id}' returned packed actions with rank {packed.ndim}."
            )
        out[mode_idx] = packed
    return out


def _summary_templates(
    summaries: Mapping[str, Mapping[str, TypeSummary]],
    type_order: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    templates: Dict[str, Dict[str, Any]] = {}
    for type_name in type_order:
        for per_type in summaries.values():
            summary = per_type.get(type_name)
            if summary is None:
                continue
            templates[type_name] = {
                "occupancy_shape": tuple(summary.occupancy.shape),
                "transition_shape": tuple(summary.transition.shape),
                "response_shape": tuple(summary.response.shape),
                "clone_shape": tuple(summary.clone_occupancy.shape) if summary.clone_occupancy is not None else (0,),
                "output_labels": tuple(summary.output_feature_names),
            }
            break
    return templates


def _append_block(
    parts: list[np.ndarray],
    blocks: list[EmbeddingBlock],
    offset: int,
    *,
    name: str,
    type_name: str,
    data: np.ndarray,
    labels: Tuple[str, ...],
    normalize: bool,
) -> Tuple[int, EmbeddingBlock]:
    flat = np.asarray(data, dtype=np.float32).reshape(-1)
    if normalize:
        norm = float(np.linalg.norm(flat))
        if norm > 0.0:
            flat = flat / norm
    start = offset
    stop = start + flat.size
    parts.append(flat)
    block = EmbeddingBlock(
        name=name,
        type_name=type_name,
        start=start,
        stop=stop,
        shape=tuple(np.asarray(data).shape),
        labels=labels,
    )
    blocks.append(block)
    return stop, block


__all__ = [
    "EmbeddingBlock",
    "EmbeddingConfig",
    "EmbeddingResult",
    "ModeAtlas",
    "ModeFitConfig",
    "ProbePanel",
    "ProbePanelConfig",
    "RepresentationBundle",
    "RepresentationSpec",
    "TypeModeAtlas",
    "TypeProbePanel",
    "TypeRows",
    "TypeSummary",
    "assign_type_modes",
    "build_embedding_results",
    "build_joint_policy_representations",
    "build_probe_panel",
    "build_type_rows",
    "fit_mode_atlas",
    "prepare_policy_probes",
    "summarize_policy_sets",
]
