# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Periodic homotypic cohesion-and-purity reward for Partner sorting."""
from dataclasses import dataclass
from typing import Any
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition, RewardProvider

TASK_PROVIDER = "teloscope.partner-sorting"
TASK_KIND = f"{TASK_PROVIDER}.homotypic_partner_score"

@dataclass(frozen=True)
class HomotypicPartnerParams:
    types: tuple[str, ...]
    cohesion_length: float = 2.0
    purity_length: float = 0.5
    def __post_init__(self):
        object.__setattr__(self, "types", tuple(self.types))

def _parts(term: Any, signals: Any):
    names = term.params.types
    pos = [jnp.asarray(signals["pos"][n], jnp.float32) for n in names]
    alive = [jnp.asarray(signals["alive"][n], jnp.float32) for n in names]
    radii = [jnp.full(x.shape[0], signals["cell_radius"][n], dtype=jnp.float32) for n, x in zip(names, pos)]
    p, a, r = jnp.concatenate(pos), jnp.concatenate(alive), jnp.concatenate(radii)
    labels = jnp.concatenate([jnp.full(x.shape[0], i, jnp.int32) for i, x in enumerate(pos)])
    delta = p[:, None] - p[None, :]
    size = jnp.asarray(signals["world_size"][:2], jnp.float32)
    delta = delta - size * jnp.round(delta / size)
    d = jnp.sqrt(jnp.sum(delta**2, -1) + 1e-12)
    gap = jnp.maximum(d - r[:, None] - r[None, :], 0.0)
    nonself = 1.0 - jnp.eye(p.shape[0], dtype=jnp.float32)
    pair = a[:, None] * a[None, :] * nonself
    same = pair * (labels[:, None] == labels[None, :])
    other = pair * (labels[:, None] != labels[None, :])
    class_n = jnp.sum(same, 1)
    cohesion = jnp.sum(same * jnp.exp(-gap / term.params.cohesion_length), 1) / jnp.maximum(class_n, 1.)
    close_same = jnp.sum(same * jnp.exp(-gap / term.params.purity_length), 1)
    close_other = jnp.sum(other * jnp.exp(-gap / term.params.purity_length), 1)
    score = cohesion * close_same / (close_same + close_other + 1e-6)
    return a, score

def _individual(term, signals, _types):
    alive, score = _parts(term, signals); out=[]; start=0
    for name in term.params.types:
        n = signals["alive"][name].shape[0]
        out.append((signals["agent_names"][name], term.weight * alive[start:start+n] * score[start:start+n])); start += n
    return out

def _global(term, signals, _types):
    alive, score = _parts(term, signals)
    return term.weight * jnp.sum(alive * score) / jnp.maximum(jnp.sum(alive), 1.) * (jnp.sum(alive) > 0)

def _validate(experiment, instance_name, _term, params):
    if tuple(params.types) != ("A", "B") or experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"rewards.terms.{instance_name}.params requires periodic A/B positions")

def reward_provider():
    return RewardProvider(name=TASK_PROVIDER, api_version=1, version="0.1.0", definitions=(RewardDefinition(kind=TASK_KIND, provider=TASK_PROVIDER, provider_api_version=1, supported_scopes=frozenset({"individual","global"}), individual_handler=_individual, global_handler=_global, validator=_validate, signal_requirements=frozenset(), parameter_type=HomotypicPartnerParams, semantic_version="1"),))
