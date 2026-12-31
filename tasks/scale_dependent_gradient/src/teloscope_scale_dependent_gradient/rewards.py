# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Linear extracellular concentration profile in a dynamically rescaled sheet."""

from dataclasses import dataclass
import math

import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider

PROVIDER = 'teloscope.scale-dependent-gradient'
KIND = f'{PROVIDER}.scaled_gradient_v1'


@dataclass(frozen=True)
class GradientParams:
    source_type: str = 'S'
    growing_type: str = 'A'
    field_name: str = 'secA'
    source_concentration: float = 1.0
    edge_concentration: float = 0.0
    error_width: float = 0.2
    longitudinal_samples: int = 32


def components(params, signals):
    """Quadrature on [source center, furthest A center] x full sheet width.

    Coordinate 1 is longitudinal x, as in Developmental zonation. Fields are cell-centered
    [transverse, longitudinal] arrays. Interpolate only longitudinally: each
    transverse voxel row receives equal weight. This retains all transverse
    variation rather than allowing opposite errors to cancel in a row average.
    """
    p = params
    source_alive = jnp.asarray(signals['alive'][p.source_type], bool)
    a_alive = jnp.asarray(signals['alive'][p.growing_type], bool)
    source_x = jnp.asarray(signals['pos'][p.source_type])[:, 1]
    a_x = jnp.asarray(signals['pos'][p.growing_type])[:, 1]
    source_count = jnp.sum(source_alive)
    start = jnp.sum(jnp.where(source_alive, source_x, 0.)) / jnp.maximum(source_count, 1)
    end = jnp.max(jnp.where(a_alive, a_x, start))
    length = jnp.maximum(end - start, 0.)
    relative = jnp.linspace(0., 1., p.longitudinal_samples)
    locations = start + length * relative
    field = jnp.asarray(signals['fields'][tuple(signals['field_names']).index(p.field_name)], jnp.float32)
    grid_x = locations * field.shape[1] / signals['world_size'][1] - .5
    lower = jnp.floor(grid_x).astype(jnp.int32)
    alpha = grid_x - lower
    lo = jnp.clip(lower, 0, field.shape[1] - 1)
    hi = jnp.clip(lower + 1, 0, field.shape[1] - 1)
    sampled = field[:, lo] * (1. - alpha) + field[:, hi] * alpha
    target = p.source_concentration + (p.edge_concentration - p.source_concentration) * relative
    mse = jnp.mean(jnp.square(sampled - target[None, :]))
    valid = (source_count > 0) & jnp.any(a_alive) & (length > 1e-6)
    score = jnp.where(valid, 1. / (1. + mse / p.error_width**2), 0.)
    return {'score': score, 'mse': mse, 'rmse': jnp.sqrt(mse),
            'sheet_length': length, 'source_x': start, 'edge_x': end,
            'source_mean': jnp.mean(sampled[:, 0]), 'edge_mean': jnp.mean(sampled[:, -1]),
            'transverse_variance': jnp.mean(jnp.var(sampled, axis=0))}


def _global_handler(term, signals, _types):
    return jnp.asarray(term.weight, jnp.float32) * components(term.params, signals)['score']


def _validate(experiment, instance_name, term, params):
    prefix = f'rewards.terms.{instance_name}.params'
    if experiment.world.dim != 2 or experiment.world.boundary != 'clamp':
        raise ValueError(f'{prefix} requires a 2-D clamp world')
    if params.source_type == params.growing_type or not {params.source_type, params.growing_type} <= set(experiment.types):
        raise ValueError(f'{prefix} requires distinct existing source and growing types')
    if params.field_name not in experiment.world.fields:
        raise ValueError(f'{prefix}.field_name must exist')
    if not all(math.isfinite(float(x)) for x in (params.source_concentration, params.edge_concentration, params.error_width)):
        raise ValueError(f'{prefix} concentrations and error width must be finite')
    if not params.source_concentration > params.edge_concentration >= 0 or params.error_width <= 0:
        raise ValueError(f'{prefix} requires high > low >= 0 and positive error width')
    if isinstance(params.longitudinal_samples, bool) or not isinstance(params.longitudinal_samples, int) or params.longitudinal_samples < 2:
        raise ValueError(f'{prefix}.longitudinal_samples must be an integer >= 2')
    source = experiment.types[params.source_type]
    if not source.physics.stationary or source.actions.proliferation.enabled or source.actions.death.enabled:
        raise ValueError(f'{prefix} requires fixed source cells without lifecycle actions')
    if source.perturbations.proliferation_prob or source.perturbations.death_prob:
        raise ValueError(f'{prefix} requires no basal source lifecycle events')


def reward_provider():
    return RewardProvider(name=PROVIDER, api_version=1, version='0.1.0',
        config_base='pkg://teloscope_scale_dependent_gradient.conf',
        definitions=(RewardDefinition(kind=KIND, provider=PROVIDER,
            provider_api_version=1, supported_scopes=frozenset({'global'}),
            global_handler=_global_handler, validator=_validate,
            signal_requirements=frozenset(), parameter_type=GradientParams,
            semantic_version='1'),))
