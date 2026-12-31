# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from .expression import expression_target_term
from .interaction import global_homotypic_aggregation_term, global_paired_aggregation_term
from .movement import energy_term
from .lyapunov import lyapunov_population_term
from .population_correlation import population_correlation_term
from .population import (
    count_ratio_term,
    variable_count_ratio_term,
    capacity_count_ratio_term,
    variable_capacity_count_ratio_term,
    clonal_diversity_term,
    clonal_entropy_term,
    global_ratio_term,
    global_local_density_term,
    global_local_density_ratio_term,
    global_spatial_density_deviation_term,
    global_proximity_term,
    global_fraction_near_target_term,
    field_exponential_term,
    elimination_fraction_term,
    damage_penalty_term,
    population_damage_hinge_term,
    boundary_term,
    target_alive_penalty_term,
    target_capacity_penalty_term,
    bystander_clearance_penalty_term,
    death_rate_term,
    lifecycle_mutant_death_bonus_term,
    wildtype_purity_term,
    population_band_term,
    proliferation_term,
    proliferation_rate_term,
    production_cost_term,
    endocytosis_overuse_term,
    variable_population_size_term,
    dynamic_population_size_term,
    zero_bistable_control_term,
)


GLOBAL_TERM_HANDLERS = {
    "energy": energy_term,
    "expression_target": expression_target_term,
    "count_ratio": count_ratio_term,
    "variable_count_ratio": variable_count_ratio_term,
    "capacity_count_ratio": capacity_count_ratio_term,
    "variable_capacity_count_ratio": variable_capacity_count_ratio_term,
    "clonal_diversity": clonal_diversity_term,
    "clonal_entropy": clonal_entropy_term,
    "global_ratio": global_ratio_term,
    "global_local_density": global_local_density_term,
    "global_local_density_ratio": global_local_density_ratio_term,
    "global_spatial_density_deviation": global_spatial_density_deviation_term,
    "global_proximity": global_proximity_term,
    "global_homotypic_aggregation": global_homotypic_aggregation_term,
    "global_paired_aggregation": global_paired_aggregation_term,
    "global_fraction_near_target": global_fraction_near_target_term,
    "field_exponential": field_exponential_term,
    "elimination_fraction": elimination_fraction_term,
    "damage_penalty": damage_penalty_term,
    "population_damage_hinge": population_damage_hinge_term,
    "boundary": boundary_term,
    "target_alive_penalty": target_alive_penalty_term,
    "target_capacity_penalty": target_capacity_penalty_term,
    "bystander_clearance_penalty": bystander_clearance_penalty_term,
    "population_band": population_band_term,
    "proliferation": proliferation_term,
    "proliferation_rate": proliferation_rate_term,
    "death_rate": death_rate_term,
    "lifecycle_mutant_death_bonus": lifecycle_mutant_death_bonus_term,
    "wildtype_purity": wildtype_purity_term,
    "production_cost": production_cost_term,
    "endocytosis_overuse": endocytosis_overuse_term,
    "variable_population_size": variable_population_size_term,
    "dynamic_population_size": dynamic_population_size_term,
    "zero_bistable_control": zero_bistable_control_term,
    "lyapunov_population": lyapunov_population_term,
    "population_correlation": population_correlation_term,
}

GLOBAL_TERM_PREFIX_HANDLERS = {
    "count_ratio_": count_ratio_term,
    "field_exponential_": field_exponential_term,
}
