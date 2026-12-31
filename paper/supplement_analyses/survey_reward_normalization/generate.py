#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Divide the training score of each survey policy by the analytical upper bound of its reward.

inputs.json holds the recorded scores and the reward definitions. The bounds follow from the reward terms, the
episode length and the burn-in, and are checked here against the configurations of the published runs. The
performance figure of the survey reads the bounds and the normalized scores.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RECORD = HERE / 'normalized_seed_scores.json'


def is_base(row):
    return (row.get('tf_update_alpha') == 0
            and row.get('sensing_condition') == 'without_noise'
            and row.get('sensing_noise_scope', 'none') == 'none'
            and row.get('agent_condition') == 'original'
            and row.get('signaling_condition', 'original') == 'original')


def reward_bound(survey, task):
    """Bounds on the *recorded metric*, not optimal returns under dynamics."""
    h = int(task['horizon'])
    terms = task['terms']
    if h <= 0 or any(t.get('weight_schedule') for t in terms.values()):
        raise ValueError('Positive horizon and static reward weights required')
    if any(t.get('burn_in_steps') for t in terms.values()):
        raise ValueError('Per-term burn-in needs a new bound audit')
    weights = {k: t['weight'] for k, t in terms.items()}
    if any(w < 0 for w in weights.values()):
        raise ValueError('Negative configured weights need a new bound audit')
    instantaneous = sum(weights.values())
    derivations = {
        '001': 'Cue-weighted mean of 1-exp(-degree/1.5) and exp(-degree/0.25), each at most 1; velocity cost is nonpositive.',
        '002': 'Mean exp(-nonnegative two-radius count error/1.5) is at most 1.',
        '003': 'Mean cohesion times homotypic purity; both factors are at most 1. Finite-distance and epsilon effects can make the attainable optimum smaller.',
        '004': 'Every factor is at most 1; interface <= 1-exp(-1/interface_scale). Jointly optimize the two compactness factors: exp(-min_gyration^2/(max_gyration^2+min_gyration_width^2)). Multiply these bounds.',
        '009': 'The first angular mode has magnitude <= 1 by the triangle inequality, so purity <= 1/(1+purity_floor). Other factors <= 1. Post-step burn-in excludes indices 1 through 15, leaving 177/192 scored transitions.',
        '014': 'Indicator that both annuli each contain exactly one B; identity persistence only removes reward.',
        '017': 'Isolated-B fraction minus a nonnegative switching cost. Equal contact radii imply at most 5 mutually nonadjacent B neighbors per A. Thus 6*isolated_B <= 5*N, and with conserved N=127 the ceiling is floor(5*N/6)/N=105/127. This is a geometric upper bound; graph/dynamic attainability is unproved.',
        '020': 'Mean exp(-one-hot zone MSE/match_width); temporal consistency multiplies by values <= 1. The canonical task samples extracellular concentrations at each living cell; match width is 0.25.',
        '023': 'exp(-error_strength * balanced field MSE) <= 1, with equality for the exact target concentration mask.',
        '025': 'Product of two inverse-quadratic errors <= 1; equality at 48 A and 48 B.',
        '032': 'exp(-abs(N_A-64)/8) <= 1; equality at N_A=64. Only one target type is summed.',
        '101': 'Mean regional count/composition score <= 1, minus nonnegative residual-stem and crowding penalties. Equality requires A counts (6,15,24), B counts (24,15,6), no stems and no excess neighbors.',
        '102': 'Clipped growth, aspect and span fractions times squared connected fraction; each factor <= 1.',
        '104': '1/(1+MSE/error_width^2) <= 1; equality for the exact scaled linear profile.',
        '105': 'Quality and synchrony <= 1 and start at sample 12; persistence <= 1 and starts at sample 24. Mean ceiling = (0.7*(192-11)+0.3*(192-23))/192. Finite secretion amplitude can lower the attainable score.',
        '108': 'Quality <= 1; directed wave power P(k)-P(-k) <= 1; persistence <= 1. First 11 samples have zero quality/wave reward and first 23 have zero persistence. Mean ceiling = (0.7*181+0.3*169)/192.',
        '109': 'Mean exp(-distance_to_nearest_live_emitter/radius) <= 1.',
        '110': 'Terminal score: max over nonnegative lags of positive(on_mean-off_mean)*coverage*exp(-lag/latency_scale). Clipped output, coverage and latency factors <= 1. No division by horizon or shaped-increment normalization.',
        '123': 'Global elimination fraction is in [0,1] with weight 2; the single A population-target exp(-abs(count-target)/permissivity) is at most 1 with weight 1. Total upper bound is 3; individual energy and credit terms are outside this metric.',
    }
    if survey == '020' and terms['three_zone_flag']['kind'].endswith('three_zone_flag_v4'):
        derivations[survey] = 'Historical flux objective: exp(-normalized secretion MSE/width) and the persistence multiplier are each at most one.'
    if survey not in derivations:
        raise ValueError(f'Unaudited task {survey}')
    if survey == '001':
        instantaneous = weights['cue_gated_connectivity_global']
    elif survey == '004':
        p = terms['core_shell_global']['params']
        instantaneous = weights['core_shell_global'] * (1-math.exp(-1/p['interface_scale'])) * math.exp(-p['min_gyration']**2/(p['max_gyration']**2+p['min_gyration_width']**2))
    elif survey == '009':
        instantaneous = weights['seca_polarity_global']/(1+terms['seca_polarity_global']['params']['purity_floor'])
    elif survey == '017':
        pop = task['population']
        n = sum(p['min_initial'] for p in pop.values())
        radii = {p['physics']['cell_radius'] for p in pop.values()}
        if len(radii) != 1 or set(pop) != {'A', 'B'}:
            raise ValueError('Isolated-B bound assumes equal radii and two types')
        for p in pop.values():
            if p['min_initial'] != p['max_initial'] or any(p['actions'][k]['enabled'] for k in ('death', 'proliferation')) or any(p['perturbations'].get(k, 0) for k in ('death_prob', 'proliferation_prob')):
                raise ValueError('Isolated-B bound assumes fixed population size')
        reach = 2*next(iter(radii))+terms['isolated_b_spots']['params']['contact_padding']
        if 4*reach >= min(task['world']['size']):
            raise ValueError('World too small for the local planar packing proof')
        instantaneous = weights['isolated_b_spots'] * math.floor(5*n/6)/n
    elif survey == '123':
        if set(terms)!={'elimination_fraction','proliferation'} or terms['proliferation']['types']!=['A']:
            raise ValueError('ImmuneSurveillance bound requires elimination and one A population target')
    elif survey == '101':
        instantaneous = weights['regional_fate_zonation']
    elif survey in ('105', '108'):
        # Episode builders replace instantaneous zeros with bounded window scores.
        eligible_weight = sum(w*max(0, h-(23 if terms[k]['params']['component']=='persistence' else 11)) for k,w in weights.items())
        if task['burn_in_steps']:
            raise ValueError('Episode-hook burn-in interaction needs a new audit')
        return {'ceiling': eligible_weight/h, 'instantaneous_ceiling': instantaneous,
                'derivation': derivations[survey], 'classification': 'analytical_upper_bound'}
    if survey == '110':
        denominator = instantaneous
    else:
        # Environment increments before scoring: recorded post-step indices 1..H.
        suppressed = max(0, int(task['burn_in_steps'])-1)
        denominator = instantaneous*max(0,h-suppressed)/h
    return {'ceiling': denominator, 'instantaneous_ceiling': instantaneous,
            'derivation': derivations[survey], 'classification': 'analytical_upper_bound'}


def normalize(inputs):
    tasks = inputs['tasks']
    bounds = {s: reward_bound(s,t) for s,t in tasks.items()}
    records = []
    seen = set()
    for row in inputs['rows']:
        if not is_base(row):
            continue
        key = (row['survey'], row['seed'])
        if key in seen:
            raise ValueError(f'Duplicate base identity {key}')
        seen.add(key)
        metric = row['metric']
        value = metric.get('value')
        available = row['status']=='completed' and metric.get('status')=='available'
        if available and (not isinstance(value,(float,int)) or not math.isfinite(value)):
            raise ValueError(f'Invalid available score {key}')
        if row['survey']=='110' and available and metric['metric_key']!='full_horizon_global_relay_score':
            raise ValueError('Signal relay must use the full-horizon evaluation score')
        bound = bounds[row['survey']]['ceiling']
        if not math.isfinite(bound) or bound <= 0:
            raise ValueError(f'Invalid denominator {key}')
        if available and value > bound+1e-6:
            raise ValueError(f'Score exceeds bound: {key}: {value} > {bound}')
        records.append({'survey':key[0], 'label':tasks[key[0]]['label'], 'seed':key[1],
                        'status':row['status'], 'raw_score':value if available else None,
                        'ceiling':bound, 'normalized_score':value/bound if available else None,
                        'metric_key':metric.get('metric_key'), 'artifact':row.get('artifact')})
    if {r['survey'] for r in records} != set(tasks):
        raise ValueError('Task definitions and selected rows disagree')
    return bounds, sorted(records,key=lambda r:(r['survey'],r['seed']))


def check_runs(bounds):
    """The bound of each task must also follow from the saved configuration of every published run."""
    sys.path.insert(0, str(HERE.parent / 'survey_task_grid'))
    import rollout_store as store
    selection = json.loads((HERE.parent / 'survey_trajectory_grid/selection.json').read_text())
    checked = 0
    for row in selection['runs']:
        run = store.public_runs().get(Path(row['local_artifact_dir']).name)
        if run is None:  # Rod growth is not a task of the paper.
            continue
        experiment = json.loads((run / 'configs/experiment.json').read_text())
        training = json.loads((run / 'configs/training.json').read_text())
        scored = row['training_global_reward']['included_global_terms'] if row['survey'] == '014' else None
        terms = {k: t for k, t in experiment['rewards']['terms'].items()
                 if t['scope'] == 'global' and (scored is None or k in scored)}
        task = dict(horizon=training['horizon'], burn_in_steps=experiment['rewards'].get('burn_in_steps', 0),
                    terms=terms, world=experiment['world'], population=experiment['types'])
        found = reward_bound(row['survey'], task)['ceiling']
        if found != bounds[row['survey']]['ceiling']:
            raise ValueError(f"The bound of {run} is {found}, recorded {bounds[row['survey']]['ceiling']}")
        checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE, help='Folder for the scores (default: this one)')
    args = parser.parse_args()
    bounds, records = normalize(json.loads((HERE / 'inputs.json').read_text()))
    checked = check_runs(bounds)
    # The other entries identify the sources of the recorded scores and stay as they are.
    saved = json.loads(RECORD.read_text()) | {'bounds': bounds, 'records': records}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORD.name).write_text(json.dumps(saved, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(f'Saved {len(records)} scores of {len(bounds)} tasks. The bounds agree with {checked} published runs')


if __name__ == '__main__':
    main()
