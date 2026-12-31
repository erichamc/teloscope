# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Serializable layout metadata for population-level feature vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class PopulationFeatureLayout:
    """Layout metadata for a type's population feature vector."""

    count_index: int
    mean_block: Tuple[int, int]
    var_block: Tuple[int, int]
    initial_count_index: Optional[int]
    features: Tuple[Tuple[str, int, int], ...]
    feat_len: int

    def mean_slice(self, name: str) -> slice:
        for feature_name, start, stop in self.features:
            if feature_name == name:
                return slice(start, stop)
        raise KeyError(f"Unknown population feature '{name}'")

    def var_slice(self, name: str) -> slice:
        mean_range = self.mean_slice(name)
        offset = self.feat_len
        return slice(mean_range.start + offset, mean_range.stop + offset)

    def feature_lengths(self) -> Dict[str, int]:
        return {
            name: stop - start
            for name, start, stop in self.features
        }

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "count_index": self.count_index,
            "mean_block": [self.mean_block[0], self.mean_block[1]],
            "var_block": [self.var_block[0], self.var_block[1]],
            **(
                {"initial_count_index": self.initial_count_index}
                if self.initial_count_index is not None
                else {}
            ),
            "features": [
                {"name": name, "start": start, "stop": stop}
                for name, start, stop in self.features
            ],
            "feature_lengths": self.feature_lengths(),
        }


@dataclass(frozen=True)
class PopulationSharedFeatureLayout:
    """Absolute layout metadata for the shared tail of the population vector."""

    start_index: int
    stop_index: int
    features: Tuple[Tuple[str, int, int], ...]

    def feature_slice(self, name: str) -> slice:
        for feature_name, start, stop in self.features:
            if feature_name == name:
                return slice(start, stop)
        raise KeyError(f"Unknown shared population feature '{name}'")

    def feature_lengths(self) -> Dict[str, int]:
        return {
            name: stop - start
            for name, start, stop in self.features
        }

    def to_serializable(self) -> Dict[str, Any]:
        return {
            "start_index": self.start_index,
            "stop_index": self.stop_index,
            "features": [
                {"name": name, "start": start, "stop": stop}
                for name, start, stop in self.features
            ],
            "feature_lengths": self.feature_lengths(),
        }
