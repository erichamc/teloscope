# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Actual secA efflux reconstruction retained from Synchronized oscillation."""
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

def secretion_reader(experiment, params):
    """Resolve existing compact-critic/action layouts, without adding buffers.

    This base task supports unmutated, unconstrained single-step biochemistry.
    The actual framework biochemical integrator is reused, not reimplemented.
    """
    from biomarl.envs.adapter.marl_env import BioMAREnv
    env = BioMAREnv(experiment)
    ts = env.type_static[params.type_name]
    cfg = experiment.types[params.type_name]
    if env._field_substeps_configured or ts.has_action_scale_mutation or ts.mut_sec_idx.shape[0]:
        raise ValueError('Signal relay secretion reconstruction requires no substeps or biochemical/action mutations')
    if any(getattr(experiment.biophysics.machinery, name).enabled for name in ('production', 'secretion', 'endocytosis')):
        raise ValueError('Signal relay requires disabled machinery caps')
    if ts.machinery_stress_secreted_idx >= 0 or ts.machinery_stress_release_rate > 0:
        raise ValueError('Signal relay requires no stress secretion')
    spec = env.agent_critic_feature_spec(params.type_name)
    offset = 0
    for block in spec.blocks:
        if block.source == 'AgentBiochem.sec':
            if block.transform != 'identity': raise ValueError('Expected identity secreted concentration feature')
            sec_index = offset + tuple(cfg.biochem.secreted).index(params.field_name)
            break
        offset += block.width
    else: raise ValueError('Compact critic has no intracellular secreted state')
    action_offsets = {}; offset = 0
    for head, width in ts.action_dims.items():
        action_offsets[head] = offset; offset += width
    readers = []
    for head, attr, cap in [('sec_prod','secreted_prod',ts.production_cap), ('sec_decay','secreted_decay',ts.decay_cap), ('sec_release','secreted_release',ts.secreted_release_cap)]:
        channels = tuple(getattr(cfg.actions, attr+'_channels'))
        index = action_offsets[head] + channels.index(params.field_name)
        static = getattr(cfg.static_actions, attr).get(params.field_name)
        readers.append((index, static, cap))
    dt = float(ts.step_duration)
    def read(cells):
        if cells.critic_extras is None:
            raise ValueError('Signal relay requires MAPPO compact_state critic_extras in its existing buffers')
        initial = cells.critic_extras[..., sec_index].astype(jnp.float32)
        rates = [jnp.clip(cells.actions[..., i] if static is None else jnp.full_like(initial, static), 0., cap)
                 for i, static, cap in readers]
        _, amount = update_secreted_internal(initial, *rates, dt)
        return jnp.where(cells.alive, amount/dt, 0.)
    return read

