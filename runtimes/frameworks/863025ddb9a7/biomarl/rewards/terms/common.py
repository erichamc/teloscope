# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping, Sequence


def term_scope(term) -> str | None:
    if hasattr(term, "scope"):
        return term.scope
    if isinstance(term, Mapping):
        return term.get("scope")
    return None


def term_weight(term) -> float:
    if hasattr(term, "weight"):
        return term.weight
    if isinstance(term, Mapping):
        return term.get("weight", 1.0)
    return 1.0


def term_types(term, default: Sequence[str]) -> Sequence[str]:
    if hasattr(term, "types"):
        return term.types or default
    if isinstance(term, Mapping):
        return term.get("types") or default
    return default


def resolve_mapping(cfg, type_name: str, default=None):
    if isinstance(cfg, Mapping):
        if type_name in cfg:
            return cfg[type_name]
        if "default" in cfg:
            return cfg["default"]
        return default
    if cfg is None:
        return default
    return cfg
