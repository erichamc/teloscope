#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot pinned survey base results against analytical reward upper bounds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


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


def plot(tasks, records, output, *, raw=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from biomarl.viz import plotting as viz
    viz.apply_style(base_font_size=8)
    viz.set_plot_params(font_size=8)
    fig,ax=plt.subplots(figsize=(13,4.5))
    fig.subplots_adjust(left=.065,right=.995,bottom=.25,top=.80)
    from paper.supplement_analyses.survey_reward_normalization.task_groups import task_layout
    layout=task_layout(tasks)
    order=layout["task_order"]
    color=viz.soften(viz.PASTEL_PALETTE[0],amount=.15)
    score_key='raw_score' if raw else 'normalized_score'
    scale=1. if raw else 100.
    mean_key='mean_raw_score' if raw else 'mean_percent'
    groups=[]
    for survey in order:
        i=layout["task_positions"][survey]
        rs=sorted([r for r in records if r['survey']==survey],key=lambda r:r['seed'])
        values=[scale*r[score_key] for r in rs if r[score_key] is not None]
        complete=len(values)==len(rs)
        mean=float(np.mean(values)) if values and complete else None
        if mean is not None:
            ax.bar(i,mean,width=.65,color=color,edgecolor='#657078',linewidth=.45,zorder=2)
        else:
            ax.text(i,.035,'Pending',ha='center',fontsize=7,color='#707070',
                    rotation=90,transform=ax.get_xaxis_transform())
        offsets=np.linspace(-.16,.16,len(rs)) if len(rs)>1 else [0.]
        for offset,r in zip(offsets,rs):
            if r[score_key] is not None:
                ax.scatter(i+offset,scale*r[score_key],s=17,
                           c=viz.PASTEL_PALETTE[0],edgecolors='#263845',linewidths=.5,zorder=4)
        groups.append({'survey':survey,'x':i,'seeds':[r['seed'] for r in rs],
                       mean_key:mean,'available_seed_count':len(values)})
    if not raw:
        ax.axhline(100,color='#888888',linestyle=(0,(3,3)),linewidth=.7,zorder=1)
    ax.axhline(0,color='#75808a',linewidth=.6,zorder=1)
    ax.set_xticks([layout["task_positions"][s] for s in order],[s+(' †' if s=='110' else '') for s in order])
    ax.set_xlim(-.65,max(layout["task_positions"].values())+.65)
    lo=min([0]+[scale*r[score_key] for r in records if r[score_key] is not None])
    if raw:
        hi=max([1.]+[r[score_key] for r in records if r[score_key] is not None])
        ax.set_ylim(min(0,lo-.03),hi*1.05)
    else:
        ax.set_ylim(min(0,lo-3),105)
        ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel('Survey Task',labelpad=8)
    ax.set_ylabel('Global Reward' if raw else 'Score / analytical reward ceiling (%)',labelpad=8)
    ax.set_title('Survey base tasks — raw scores' if raw else 'Survey base tasks',loc='left',y=1.23,pad=0)
    ax.grid(False)
    viz.conform_style(ax,font_size=8,major_tick_length=3)
    viz.label_axis_groups(ax,layout['task_groups'],font_size=layout['group_label_size'])
    fig.text(.065,.09,'Bars: three-seed mean; dots: individual seeds, ordered left to right. TF updates off; no sensing noise; original agents and signaling.',fontsize=7,color='#555555')
    note='† Signal relay: full-episode evaluation; others: final-update rollout mean.'
    note += ' No normalization.' if raw else ' Ceilings need not be attainable.'
    fig.text(.065,.054,note,fontsize=7,color='#555555')
    viz.save_figure(fig,output,formats=('png','pdf'),transparent=False)
    return {**layout,'kind':'mean_bars_with_individual_seed_points',
            'bar_aggregation':f'Arithmetic mean of three {"raw" if raw else "normalized"} seed scores; omit bar if any seed is unavailable',
            'point_offsets':'Evenly spaced by ascending seed ID',
            'bar_count':sum(g[mean_key] is not None for g in groups),
            'point_count':sum(g['available_seed_count'] for g in groups),'groups':groups}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=HERE/'inputs.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--raw',action='store_true',help='Plot raw registry scores without normalization')
    parser.add_argument('--verify-sources',action='store_true')
    args=parser.parse_args()
    if args.output is None:
        args.output=HERE/('raw_seed_scores' if args.raw else 'normalized_seed_scores')
    inputs=json.loads(args.inputs.read_text())
    if args.verify_sources:
        for name,expected in inputs['source_sha256'].items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Source changed since audit: {name}')
    bounds,records=normalize(inputs)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix('.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    manifest={'registry':inputs['registry'],'registry_sha256':inputs['registry_sha256'],
              'registry_generated_at':inputs['registry_generated_at'],
              'input_sha256':hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'normalization':'none' if args.raw else 'raw_score / analytical_upper_bound; no clipping or baseline subtraction',
              'bounds':bounds,'records':records,'source_sha256':inputs['source_sha256']}
    manifest['plot']=plot(inputs['tasks'],records,args.output,raw=args.raw)
    args.output.with_suffix('.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(f"Saved {sum(r['normalized_score'] is not None for r in records)} scores, {len(records)} identities, {len(bounds)} tasks")
    for sid,b in bounds.items():print(sid,f"{b['ceiling']:.9f}")


if __name__=='__main__':
    main()
