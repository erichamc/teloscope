# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0


from typing import Dict, Optional

import flax.struct as struct
import jax.numpy as jnp
from .perturbations import MutationState

@struct.dataclass
class AgentBiochem:
    surf: jnp.ndarray   # [N, L]
    sec: jnp.ndarray    # [N, P]
    rec: jnp.ndarray    # [N, R]
    rec_act: jnp.ndarray# [N, R] receptor activations
    tf: jnp.ndarray     # [N, K]

@struct.dataclass
class PopulationState:
    pos: jnp.ndarray    # [N, D]
    vel: jnp.ndarray    # [N, D]
    cell_radius: jnp.ndarray  # [N]
    alive: jnp.ndarray  # [N]
    alive_count: jnp.ndarray  # scalar int32
    alive_idx: jnp.ndarray  # [N] int32, alive slots packed into prefix [0:alive_count)
    life_id: jnp.ndarray  # [N] int32, globally unique per environment episode
    clone_id: jnp.ndarray  # [N] int32, root clone identifier (-1 for empty slots)
    parent_id: jnp.ndarray  # [N] int32, parent life_id (-1 for roots/empty slots)
    division_elapsed: jnp.ndarray  # [N] biological time since last realized division event
    death_elapsed: jnp.ndarray  # [N] biological time since birth/reset for death refractory
    biochem: AgentBiochem
    mutation: MutationState  # mutation masks + pinned values

@struct.dataclass
class FreeList:
    stack: jnp.ndarray  # [N]
    top: jnp.ndarray    # scalar int32

@struct.dataclass
class EnvState:
    fields: jnp.ndarray     # concentrations: 2D -> [F,H,W]; 1D -> [F,W]; 0D -> [F]
    field_spatial_noise_factor: jnp.ndarray  # [F,*grid] reset-sampled multiplicative spatial field perturbation
    initial_field_values: jnp.ndarray  # [F] scalar reset-time field values (non-uniform fields map to 0)
    field_decay: jnp.ndarray  # [F] per-step physical amount lost to decay + actual endocytosis uptake
    pops: Dict[str, PopulationState]
    active_vel: Dict[str, jnp.ndarray]  # type_name -> [N, D] pre-mechanics velocity applied by policy/random action
    freelist: Dict[str, FreeList]
    initial_alive: Dict[str, jnp.ndarray]
    step_idx: jnp.ndarray   # scalar int32
    prev_alive: Dict[str, jnp.ndarray]
    prev_lifecycle_mutant: Dict[str, jnp.ndarray]  # lifecycle-mutant mask at step start
    prev_neighbors_idx: Dict[str, jnp.ndarray]
    prev_neighbors_mask: Dict[str, jnp.ndarray]
    birth_parent: Dict[str, jnp.ndarray]
    differentiate_parent: Dict[str, jnp.ndarray]
    self_destruct: Dict[str, jnp.ndarray]
    field_efflux: Dict[str, jnp.ndarray]  # type_name -> [N, F] per-step physical amount deposited
    production_rates: Dict[str, jnp.ndarray]  # type_name -> [N] summed production effort per agent
    secreted_production_rates: Dict[str, jnp.ndarray]  # type_name -> [N, P] post-machinery secreted production
    endocytosis_rates: Dict[str, jnp.ndarray]  # type_name -> [N, F] per-step endocytosis-rate usage aligned to world fields
    pulse_next_step: Dict[str, jnp.ndarray]  # type_name -> scalar int32 next transient pulse step
    field_perturb_next_step: jnp.ndarray  # scalar int32 next scheduled world-field perturbation step
    tf_type_init: Dict[str, jnp.ndarray]  # type_name -> [K] reset-time TF init template for non-random-by-agent modes
    next_life_id: jnp.ndarray  # scalar int32 global life-id counter for this episode
    next_clone_id: jnp.ndarray  # scalar int32 global clone-id counter for this episode
    exo_key: jnp.ndarray    # PRNG key for exogenous random functions (stable within an episode)
    rng_key: jnp.ndarray    # PRNG key threaded through stochastic perturbations
    cache: Optional[object] = None  # optional per-step cache (neighbors, field samples, grads)


@struct.dataclass
class StepCache:
    field_samples: Dict[str, jnp.ndarray]
    neighbors_idx: Dict[str, jnp.ndarray]
    neighbors_mask: Dict[str, jnp.ndarray]
    grad_dFy: Optional[jnp.ndarray]
    grad_dFx: Optional[jnp.ndarray]
    geometry_idx: Optional[jnp.ndarray] = None
    geometry_mask: Optional[jnp.ndarray] = None
    geometry_dx: Optional[jnp.ndarray] = None
    geometry_d: Optional[jnp.ndarray] = None
    geometry_overlap: Optional[jnp.ndarray] = None
    geometry_weight: Optional[jnp.ndarray] = None
    geometry_overflow: Optional[jnp.ndarray] = None
    all_pos: Optional[jnp.ndarray] = None
    all_alive: Optional[jnp.ndarray] = None
    all_cell_radius: Optional[jnp.ndarray] = None
