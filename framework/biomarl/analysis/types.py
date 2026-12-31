# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2025.

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping

import numpy as np

@dataclass
class TraceSpec:
    tensors: List[str]

@dataclass
class TraceEpisode:
    """Per-episode payload of logged tensors."""

    tensors: Mapping[str, Any] = field(default_factory=dict)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tensors = {
            str(name): np.asarray(value) for name, value in dict(self.tensors).items()
        }
        self.meta = dict(self.meta)

    def keys(self) -> Iterable[str]:
        return self.tensors.keys()

    def tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            available = ", ".join(sorted(self.tensors.keys()))
            raise KeyError(f"Tensor '{name}' not found. Available: {available}")
        return self.tensors[name]

    def type_tensors(self, type_name: str) -> Dict[str, np.ndarray]:
        prefix = f"{type_name}/"
        scoped = {
            key[len(prefix):]: value
            for key, value in self.tensors.items()
            if key.startswith(prefix)
        }
        if not scoped:
            available = ", ".join(sorted(self.tensors.keys()))
            raise KeyError(
                f"No tensors recorded for type '{type_name}'. Available keys: {available}"
            )
        return scoped

    def asdict(self) -> Dict[str, Any]:
        return {"tensors": dict(self.tensors), "meta": dict(self.meta)}

@dataclass
class TraceDataset:
    """A bundle of trace episodes and accompanying metadata."""

    episodes: List[TraceEpisode] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

@dataclass
class SymbolicModel:
    expression: str
    params: Dict[str, float]
    score: float
