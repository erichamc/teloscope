# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Episode-keyed pulse sequence confined to the leftmost sheet column."""
import jax
import jax.numpy as jnp
from biomarl.envs.core.exogenous import ExogenousFunctionDefinition, ExogenousFunctionProvider

PROVIDER = 'teloscope.signal-relay'
HORIZON = 192
PULSE_WIDTH = 12
PULSE_COUNT = 6
TAIL_STEPS = 54


def validate_timing(horizon, pulse_count, tail_steps=TAIL_STEPS):
    if (type(horizon) is not int or type(pulse_count) is not int
            or type(tail_steps) is not int or tail_steps < 0 or pulse_count < 1
            or horizon <= pulse_count*PULSE_WIDTH
            or horizon < tail_steps + pulse_count*PULSE_WIDTH + pulse_count-1):
        raise ValueError('Cue timing requires integer horizon/count and room for separated pulses plus the requested tail')


def pulse_schedule(key, horizon=HORIZON, pulse_count=PULSE_COUNT, tail_steps=TAIL_STEPS):
    validate_timing(horizon, pulse_count, tail_steps)
    # Sorted distinct samples leave at least one off step between pulses.
    choices = horizon-tail_steps-pulse_count*PULSE_WIDTH+1
    return (jnp.sort(jax.random.choice(key, choices, (pulse_count,), replace=False))
            + PULSE_WIDTH*jnp.arange(pulse_count))


def cue_at(times, key, horizon=HORIZON, pulse_count=PULSE_COUNT, tail_steps=TAIL_STEPS):
    starts = pulse_schedule(key, horizon, pulse_count, tail_steps)
    t = jnp.asarray(times)[..., None]
    return jnp.any((t >= starts) & (t < starts+PULSE_WIDTH), axis=-1).astype(jnp.float32)


def border_pulses(step_idx, input_fields, surface_density, cfg, *, exogenous_key,
                  spatial_shape, dtype, **kwargs):
    value = cue_at(step_idx, exogenous_key, **cfg.params)
    # Runtime stencil maps position component 0 to field spatial axis 0.
    xs = jnp.arange(spatial_shape[0])*10./spatial_shape[0]
    return jnp.broadcast_to(value*(xs[:,None] < 1.), spatial_shape).astype(dtype)


def validate(experiment, cfg, output_fields, field_substeps, context):
    if experiment.time.step_unit != 'hour' or experiment.time.step_duration != 1.:
        raise ValueError(context+' requires one-hour steps')
    if experiment.world.dim != 2 or list(experiment.world.size) != [10,10] or experiment.world.boundary != 'clamp':
        raise ValueError(context+' requires the 10x10 clamp sheet')
    if field_substeps != 1 or len(experiment.exogenous.functions) != 1 or list(output_fields) != ['fieldX'] or cfg.mode != 'set' or set(cfg.params)-{'horizon', 'pulse_count', 'tail_steps'}:
        raise ValueError(context+' requires the sole set-mode border cue with supported timing parameters')
    validate_timing(cfg.params.get('horizon', HORIZON), cfg.params.get('pulse_count', PULSE_COUNT), cfg.params.get('tail_steps', TAIL_STEPS))
    field = experiment.world.fields['fieldX']
    if field.diffusion != 0 or field.decay != 0 or field.init != 'zero':
        raise ValueError(context+' requires initially zero, nondiffusing fieldX')


def exogenous_provider():
    return ExogenousFunctionProvider(PROVIDER, (ExogenousFunctionDefinition(
        PROVIDER+'.border_pulses_v1', border_pulses, validate),), version='0.1.0')
