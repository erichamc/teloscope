# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping, Optional, Tuple, Union

import jax.numpy as jnp
import numpy as np
from flax import traverse_util
from flax.core import FrozenDict

PathLike = Union[str, Path]
InitParamsCache = MutableMapping[str, Tuple[Mapping[str, Any], str]]


def _load_saved_params(param_dir: Path) -> Dict[str, Any]:
    params_by_type: Dict[str, Any] = {}
    for npz_file in param_dir.glob("*_params.npz"):
        agent_type = npz_file.name.removesuffix("_params.npz")
        data = np.load(npz_file)
        flat = {tuple(k.split("/")): jnp.array(v) for k, v in data.items()}
        nested = traverse_util.unflatten_dict(flat)
        params_by_type[agent_type] = FrozenDict(nested)
    return params_by_type


def resolve_init_params_path(init_params_path: str, *, base_dir: Optional[PathLike] = None) -> Path:
    if not isinstance(init_params_path, str) or not init_params_path.strip():
        raise ValueError("init_params_path must be a non-empty string")

    raw = Path(init_params_path).expanduser()
    if raw.is_absolute():
        return raw
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    return (base / raw).resolve()


def _load_params_map(path: Path) -> Tuple[Mapping[str, Any], str]:
    if not path.exists():
        raise FileNotFoundError(f"Init params path does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"Init params path must be a directory: {path}")

    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        params_rel = (metadata.get("paths") or {}).get("params")
        if not params_rel:
            raise ValueError(f"Artifact at '{path}' does not reference a params directory")
        params_dir = path / str(params_rel)
        params_by_type = _load_saved_params(params_dir)
        if not params_by_type:
            raise ValueError(f"Artifact at '{path}' has no saved params_by_type")
        return params_by_type, "artifact"

    npz_files = tuple(path.glob("*_params.npz"))
    if npz_files:
        params_by_type = _load_saved_params(path)
        if not params_by_type:
            raise ValueError(f"Params directory at '{path}' has no loadable *_params.npz files")
        return params_by_type, "params_dir"

    raise ValueError(
        f"Init params path '{path}' is not a supported source. "
        "Expected an artifact directory (with metadata.json) or params directory (with *_params.npz files)."
    )


def load_init_params_for_type(
    *,
    target_type: str,
    init_params_path: str,
    init_params_type: Optional[str] = None,
    base_dir: Optional[PathLike] = None,
    cache: Optional[InitParamsCache] = None,
) -> Any:
    resolved = resolve_init_params_path(init_params_path, base_dir=base_dir)
    cache_key = str(resolved)

    params_by_type: Mapping[str, Any]
    source_kind: str
    if cache is not None and cache_key in cache:
        params_by_type, source_kind = cache[cache_key]
    else:
        params_by_type, source_kind = _load_params_map(resolved)
        if cache is not None:
            cache[cache_key] = (params_by_type, source_kind)

    source_type = init_params_type or target_type
    if source_type not in params_by_type:
        available = sorted(params_by_type.keys())
        raise KeyError(
            f"Init params source type '{source_type}' not found in {source_kind} at '{resolved}'. "
            f"Available types: {available}"
        )
    return params_by_type[source_type]
