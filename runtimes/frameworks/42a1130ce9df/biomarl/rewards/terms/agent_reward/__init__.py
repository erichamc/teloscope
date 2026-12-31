# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from .fields import (
    efflux_term,
    field_exponential_term,
    field_term,
    production_cost_term,
    secreted_production_target_term,
)
from .expression import expression_target_term
from .interaction import (
    local_density_term,
    homotypic_aggregation_term,
    paired_aggregation_term,
    proximity_term,
    quorum_term,
    local_density_ratio_term,
    neighbor_elimination_credit_term,
    neighbor_damage_penalty_term,
    neighbor_state_ratio_term,
    state_activation_term,
    state_commitment_term,
    xor_term,
)
from .movement import chemotaxis_term, directional_drift_term, energy_term
from .population import (
    boundary_term,
    count_ratio_term,
    elimination_deaths_term,
    damage_deaths_term,
    death_rate_term,
    homeostasis_term,
    proliferation_rate_term,
    survival_term,
)
from .predator_prey import predator_capture_term, prey_escape_term


AGENT_TERM_HANDLERS = {
    "chemotaxis": chemotaxis_term,
    "energy": energy_term,
    "directional_drift": directional_drift_term,
    "expression_target": expression_target_term,
    "predator_capture": predator_capture_term,
    "survival": survival_term,
    "prey_escape": prey_escape_term,
    "proximity": proximity_term,
    "local_density": local_density_term,
    "local_density_ratio": local_density_ratio_term,
    "homotypic_aggregation": homotypic_aggregation_term,
    "paired_aggregation": paired_aggregation_term,
    "quorum": quorum_term,
    "elimination_deaths": elimination_deaths_term,
    "damage_deaths": damage_deaths_term,
    "neighbor_elimination_credit": neighbor_elimination_credit_term,
    "neighbor_damage_penalty": neighbor_damage_penalty_term,
    "neighbor_state_ratio": neighbor_state_ratio_term,
    "state_activation": state_activation_term,
    "state_commitment": state_commitment_term,
    "xor": xor_term,
    "production_cost": production_cost_term,
    "secreted_production_target": secreted_production_target_term,
    "homeostasis": homeostasis_term,
    "count_ratio": count_ratio_term,
    "boundary": boundary_term,
    "field_exponential": field_exponential_term,
    "proliferation_rate": proliferation_rate_term,
    "death_rate": death_rate_term,
}

AGENT_TERM_PREFIX_HANDLERS = {
    "boundary_": boundary_term,
    "count_ratio_": count_ratio_term,
    "efflux": efflux_term,
    "field_exponential_": field_exponential_term,
    "field": field_term,
}
