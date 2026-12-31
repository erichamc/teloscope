# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Mechanical scale calibration and zero-control tissue growth; no assessment."""
from pathlib import Path
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from teloscope_scale_dependent_gradient.rewards import GradientParams, components

ROOT = Path(__file__).resolve().parents[1]


def main():
    loaded = load_experiment(ROOT / f'configs/{ROOT.name}_basic_environment.yaml')
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    zero = {t: jnp.zeros((s.N, sum(s.action_dims.values()))) for t, s in env.type_static.items()}
    reset, step = jax.jit(env.reset), jax.jit(env.step_core)
    rows = []
    for seed in (0, 1, 2, 104):
        _, state = reset(jax.random.PRNGKey(seed))
        original_s = np.asarray(state.pops['S'].pos)
        first_capacity = None
        for time in range(257):
            count = int(state.pops['A'].alive_count)
            if count == 90 and first_capacity is None: first_capacity = time
            if time in (0, 12, 24, 48, 64, 128, 256):
                result = components(GradientParams(), env._build_reward_signals(state))
                rows.append({'seed': seed, 'hour': time, 'a_count': count,
                    **{k: float(v) for k, v in result.items()}})
            assert np.array_equal(np.asarray(state.pops['S'].pos), original_s)
            assert int(state.pops['S'].alive_count) == 10
            assert np.all(np.isfinite(np.asarray(state.fields)))
            if time < 256: state = step(state, zero)
        assert first_capacity is not None
        rows.append({'seed': seed, 'first_capacity_hour': first_capacity})

    calibration = {}
    field_x = (jnp.arange(64) + .5) * 10 / 64
    signals = env._build_reward_signals(state)
    for length in (.85, 2., 4., 8.):
        a_pos = state.pops['A'].pos.at[:, 1].set(.5 + length)
        base = {**signals, 'pos': {**signals['pos'], 'A': a_pos}}
        ideal = jnp.broadcast_to(1. - (field_x - .5) / length, (64, 64))
        results = {}
        for name, field in {'ideal_affine': ideal, 'uniform_half': jnp.full_like(ideal, .5),
                            'zero': jnp.zeros_like(ideal), 'reversed': 1. - ideal,
                            'fixed_length_2': jnp.broadcast_to(1. - (field_x - .5) / 2., (64, 64))}.items():
            trial = {**base, 'fields': state.fields.at[0].set(field)}
            results[name] = float(components(GradientParams(), trial)['score'])
        assert abs(results['ideal_affine'] - 1.) < 1e-6
        calibration[str(length)] = results
    report = {'checks_passed': True, 'workflow_level': 'dev', 'scientific_review': 'not_requested',
        'growth_trace_zero_controls': rows, 'synthetic_scores': calibration,
        'oracle_note': 'Affine extensions outside the scored slab isolate interpolation accuracy; they are not physical field solutions.',
        'field_scales': {k: {'diffusion': f.diffusion, 'decay': f.decay,
            'screening_length': math.sqrt(f.diffusion / f.decay), 'half_life_hours': math.log(2) / f.decay}
            for k, f in loaded.config.world.fields.items()},
        'world': [10, 10], 'grid': [64, 64], 'grid_spacing': 10/64,
        'cell_radius': .5, 'contact_reach': 1., 'initial_area_fraction_range': [15*np.pi*.25/100, 20*np.pi*.25/100],
        'capacity_area_fraction': np.pi*.25, 'basal_division_probability': .25,
        'division_interval_hours': 12., 'a_capacity': 90, 's_capacity': 10,
        'active_motion_cap': 0., 'passive_repulsion': .3,
        'numeric_rate_cap': 1., 'production_constraints': False,
        'signal_authority': 'Both S and A learn standard surface and secreted production/decay/release; no uptake.',
        'initial_contact_note': '5–10 equal-spaced A founders at x=1.35 lie within 1.0 of the S line; verified across 64 resets in tests.'}
    output = ROOT / 'analysis/outputs/environment.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'checks_passed': True, 'output': str(output), 'growth_summary': [r for r in rows if 'first_capacity_hour' in r],
                      'final_lengths': [r['sheet_length'] for r in rows if r.get('hour') == 256],
                      'synthetic_scores': calibration}, indent=2))


if __name__ == '__main__': main()
