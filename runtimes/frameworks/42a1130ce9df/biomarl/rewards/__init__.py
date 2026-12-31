# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""BioMARL reward composition and extension contracts."""

from .registry import (
    REWARD_PROVIDER_API_VERSION,
    REWARD_PROVIDER_ENTRY_POINT_GROUP,
    REWARD_SIGNAL_CONTACT_COUNTS,
    REWARD_SIGNAL_FIELD_VALUES,
    REWARD_SIGNAL_GRADIENTS,
    REWARD_SIGNAL_POPULATION_FRACTIONS,
    REWARD_SIGNAL_PREVIOUS_NEIGHBORS,
    RewardDefinition,
    RewardProvider,
    RewardRegistry,
    available_reward_providers,
    builtin_reward_registry,
    load_reward_provider,
    reward_provider_provenance,
    resolve_reward_registry,
)

__all__ = [
    "REWARD_PROVIDER_API_VERSION",
    "REWARD_PROVIDER_ENTRY_POINT_GROUP",
    "REWARD_SIGNAL_CONTACT_COUNTS",
    "REWARD_SIGNAL_FIELD_VALUES",
    "REWARD_SIGNAL_GRADIENTS",
    "REWARD_SIGNAL_POPULATION_FRACTIONS",
    "REWARD_SIGNAL_PREVIOUS_NEIGHBORS",
    "RewardDefinition",
    "RewardProvider",
    "RewardRegistry",
    "available_reward_providers",
    "builtin_reward_registry",
    "load_reward_provider",
    "reward_provider_provenance",
    "resolve_reward_registry",
]
