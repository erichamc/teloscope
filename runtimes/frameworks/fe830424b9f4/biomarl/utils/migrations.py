# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Pure, in-memory migrations for saved experiment and training configs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


CURRENT_ARTIFACT_VERSION = "2.0"
CURRENT_EXPERIMENT_SCHEMA_VERSION = 2
SUPPORTED_ARTIFACT_VERSIONS = frozenset({"1.0", CURRENT_ARTIFACT_VERSION})


def migrate_experiment_config(
    raw: Mapping[str, Any],
    *,
    artifact_version: str,
) -> dict[str, Any]:
    """Return a current experiment mapping without mutating ``raw``."""
    if artifact_version not in SUPPORTED_ARTIFACT_VERSIONS:
        raise ValueError(
            f"Unsupported artifact version '{artifact_version}'; supported versions are "
            f"{sorted(SUPPORTED_ARTIFACT_VERSIONS)}"
        )
    migrated = deepcopy(dict(raw))
    schema_version = int(migrated.get("schema_version", 1))
    if schema_version > CURRENT_EXPERIMENT_SCHEMA_VERSION:
        raise ValueError(
            f"Experiment schema version {schema_version} is newer than supported version "
            f"{CURRENT_EXPERIMENT_SCHEMA_VERSION}"
        )

    # Historical artifact-v1 normalizations previously lived inline in the
    # loader.  Their ordering is retained here and covered by migration tests.
    migrated.pop("runtime", None)
    migrated.pop("alg", None)
    for type_cfg in (migrated.get("types") or {}).values():
        actions_cfg = type_cfg.get("actions") if isinstance(type_cfg, dict) else None
        if isinstance(actions_cfg, dict):
            actions_cfg.pop("transdiff", None)
    reward_terms = ((migrated.get("rewards") or {}).get("terms") or {})
    proliferation_term = reward_terms.get("proliferation")
    if isinstance(proliferation_term, dict) and proliferation_term.get("scope") is None:
        proliferation_term["scope"] = "global"

    migrated["schema_version"] = CURRENT_EXPERIMENT_SCHEMA_VERSION
    return migrated


def migrate_training_config(
    raw: Mapping[str, Any],
    *,
    artifact_version: str,
) -> dict[str, Any]:
    """Return a current discriminated trainer mapping without mutating ``raw``."""
    if artifact_version not in SUPPORTED_ARTIFACT_VERSIONS:
        raise ValueError(
            f"Unsupported artifact version '{artifact_version}'; supported versions are "
            f"{sorted(SUPPORTED_ARTIFACT_VERSIONS)}"
        )
    migrated = deepcopy(dict(raw))
    algorithm = str(migrated.get("algorithm", "mappo") or "mappo").strip().lower()
    if algorithm not in {"mappo", "grpo"}:
        raise ValueError(
            f"Unsupported saved training algorithm {algorithm!r}; expected 'mappo' or 'grpo'"
        )
    migrated["algorithm"] = algorithm
    if migrated.get("wandb_tags") is not None:
        migrated["wandb_tags"] = tuple(migrated["wandb_tags"])
    if algorithm == "mappo" and "value_norm_algorithm" not in migrated:
        migrated["value_norm_algorithm"] = "raw_moments"
    if algorithm == "mappo":
        migrated.setdefault("agent_global_critic_input_profile", "existing")
        migrated.setdefault("individual_critic_input_profile", "existing")
    return migrated


__all__ = [
    "CURRENT_ARTIFACT_VERSION",
    "CURRENT_EXPERIMENT_SCHEMA_VERSION",
    "SUPPORTED_ARTIFACT_VERSIONS",
    "migrate_experiment_config",
    "migrate_training_config",
]
