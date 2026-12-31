# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Task observables from physical states; these are not training reward totals.

All positions and field axes use (y, x). Distances respect the saved boundary.
Missing populations produce NaN where a ratio or geometry is undefined.
"""
import numpy as np


DEFINITIONS = {
    "001": ("Cluster size", "Cell-weighted connected-component size with edges at distance <= 0.85 world units.", None),
    "002": ("Group size", "Mean number of living A cells within the task core radius, including self.", 6),
    "003": ("Type purity", "Fraction of cells whose nearest living neighbor has the same type; distance is not a cohesion score.", 1),
    "004": ("Radial gap", "Mean shell B radius minus mean core A radius about their common center, in world units.", None),
    "009": ("Polarity", "Magnitude of the secA-weighted displacement from the A-cell center, divided by the furthest cell radius; zero if secA is absent.", None),
    "014": ("Organizers", "Number of living B organizers; the target is two, but this count does not test one per annulus or persistence.", 2),
    "017": ("Isolated B", "Number of B cells with no other B within two B radii plus the task contact padding.", None),
    "020": ("Domain match", "Fraction of living tissue cells whose largest ambient secA/secB/secC concentration matches the coordinate-defined target third. The intended concentration must reach 0.5 target units and strictly exceed both alternatives.", 1),
    "023": ("Pattern RMSE", "Square root of the balanced inside/outside squared error against the task's central secA disk, normalized by target concentration.", 0),
    "025": ("A fraction", "Living A / (A+B), excluding undifferentiated SC; undefined until a differentiated cell exists. Target 0.5 does not establish target population size.", .5),
    "032": ("Cell count", "Number of living A cells.", 64),
    "101": ("Zone error", "Sum of absolute regional A and B count errors, divided by total target differentiated count. Zero means all three region counts match.", 0),
    "102": ("Aspect ratio", "Ratio of principal-axis bounding spans after adding one cell diameter to both spans; undefined below two cells.", 5),
    "104": ("Gradient RMSE", "RMSE of the full transverse secA field against the task linear target from mean source x to furthest A x, using the recorded longitudinal quadrature.", 0),
    "105": ("Mean secA", "Whole-world mean extracellular secA concentration, in native simulation concentration units; temporal oscillation is visible directly.", None),
    "108": ("Local secA", "Mean extracellular secA in a fixed radius-0.5 disk at world center, in native simulation concentration units. Shows local wave passages but does not prove propagation.", None),
    "109": ("Cue distance", "Mean distance from living A cells to their nearest living emitter, in world units.", 0),
    "110": ("Distal secA", "Mean extracellular secA in the quarter of the domain opposite the initially pulsed fieldX boundary, in native concentration units.", None),
    "123": ("Pathogens", "Number of living type C cells.", 0),
}


def delta(a, b, world):
    d = np.asarray(a) - np.asarray(b)
    if world["boundary"] == "wrap":
        size = np.asarray(world["size"])
        d -= size * np.round(d / size)
    return d


def centered(pos, world):
    if world["boundary"] == "wrap":
        size = np.asarray(world["size"])
        angle = pos / size * (2 * np.pi)
        center = np.arctan2(np.sin(angle).mean(0), np.cos(angle).mean(0)) * size / (2 * np.pi)
    else:
        center = pos.mean(0)
    return delta(pos, center, world)


def distances(pos, other, world):
    return np.linalg.norm(delta(pos[:, None, :], other[None, :, :], world), axis=-1)


def component_size(pos, world, radius):
    if len(pos) == 0:
        return np.nan
    edges = distances(pos, pos, world) <= radius
    remaining = set(range(len(pos)))
    sizes = []
    while remaining:
        frontier = [remaining.pop()]
        count = 0
        while frontier:
            current = frontier.pop()
            count += 1
            neighbors = set(np.flatnonzero(edges[current])) & remaining
            remaining -= neighbors
            frontier.extend(neighbors)
        sizes.append(count)
    return sum(s*s for s in sizes) / len(pos)


def sample(field, pos, world):
    """Bilinear interpolation of a cell-centered physical field."""
    grid = np.asarray(field.shape)
    coordinate = pos / np.asarray(world["size"]) * grid - .5
    lower = np.floor(coordinate).astype(int)
    weight = coordinate - lower
    result = np.zeros(len(pos))
    for y in (0, 1):
        for x in (0, 1):
            index = lower + [y, x]
            if world["boundary"] == "wrap":
                index %= grid
            else:
                index = np.clip(index, 0, grid-1)
            factor = (weight[:, 0] if y else 1-weight[:, 0]) * (weight[:, 1] if x else 1-weight[:, 1])
            result += factor * field[index[:, 0], index[:, 1]]
    return result


def term_params(experiment, name):
    return experiment["rewards"]["terms"][name]["params"]


def series(task, arrays, experiment):
    # NPZ entries decompress on every indexing operation; load needed arrays once.
    arrays = {k: arrays[k] for k in arrays if k == 'fields' or k.endswith(('/pos', '/alive'))}
    world = experiment["world"]
    field_names = list(world["fields"])
    frames = len(arrays[next(k for k in arrays if k.endswith('/alive'))])
    def pos(name, t):
        return arrays[f"populations/{name}/pos"][t][arrays[f"populations/{name}/alive"][t].astype(bool)]
    def field(name, t):
        return arrays["fields"][t, field_names.index(name)]
    # Determine distal side from the input field itself, never from output.
    distal = None
    if task == "110":
        inputs = arrays['fields'][:, field_names.index('fieldX')]
        active = np.flatnonzero(inputs.max(axis=(1, 2)) > 1e-8)
        if not len(active):
            raise ValueError("Relay rollout has no input pulse")
        cue = inputs[active[0]]
        edges = [cue[0].mean(), cue[-1].mean(), cue[:, 0].mean(), cue[:, -1].mean()]
        side = int(np.argmax(edges))
        n, m = cue.shape
        distal = [(slice(3*n//4, n), slice(None)), (slice(0, n//4), slice(None)),
                  (slice(None), slice(3*m//4, m)), (slice(None), slice(0, m//4))][side]
    values = []
    for t in range(frames):
        if task in ('014', '032', '123'):
            value = len(pos({'014':'B','032':'A','123':'C'}[task], t))
        elif task == '025':
            a, b = len(pos('A', t)), len(pos('B', t))
            value = a/(a+b) if a+b else np.nan
        elif task == '001':
            value = component_size(pos('A', t), world, .85)
        elif task == '002':
            a = pos('A', t)
            radius = term_params(experiment, 'size_limited_group_global')['core_radius']
            value = (distances(a, a, world) <= radius).sum(1).mean() if len(a) else np.nan
        elif task in ('003', '004'):
            a, b = pos('A', t), pos('B', t)
            both = np.concatenate([a, b])
            if not len(a) or not len(b):
                value = np.nan
            elif task == '003':
                types = np.arange(len(both)) >= len(a)
                d = distances(both, both, world)
                np.fill_diagonal(d, np.inf)
                value = np.mean(types[d.argmin(1)] == types)
            else:
                radial = np.linalg.norm(centered(both, world), axis=1)
                value = radial[len(a):].mean() - radial[:len(a)].mean()
        elif task == '009':
            a = pos('A', t)
            if not len(a):
                value = np.nan
            else:
                d = centered(a, world)
                weight = sample(field('secA', t), a, world)
                denom = weight.sum() * np.linalg.norm(d, axis=1).max()
                value = np.linalg.norm((weight[:, None]*d).sum(0))/denom if denom > 1e-12 else 0.
        elif task == '017':
            b = pos('B', t)
            radius = 2*experiment['types']['B']['physics']['cell_radius'] + term_params(experiment, 'isolated_b_spots')['contact_padding']
            d = distances(b, b, world)
            np.fill_diagonal(d, np.inf)
            value = np.count_nonzero(~(d <= radius).any(1))
        elif task == '020':
            p = term_params(experiment, 'three_zone_flag')
            tissue = pos(p['type_name'], t)
            output = np.stack([sample(field(name, t), tissue, world) for name in p['field_names']], axis=1)
            zone = np.clip(np.floor(3*(tissue[:, p['axis']]-p['coordinate_min'])/(p['coordinate_max']-p['coordinate_min'])), 0, 2).astype(int)
            unique = (output == output.max(axis=1, keepdims=True)).sum(1) == 1
            value = np.mean((output.argmax(1)==zone) & unique & (output.max(1)>=.5*p['concentration_scale'])) if len(tissue) else np.nan
        elif task in ('023','108'):
            f = field('secA', t)
            coords = [(np.arange(n)+.5)*length/n-length/2 for n,length in zip(f.shape, world['size'])]
            radius = term_params(experiment, 'circular_central_seca_field')['center_radius'] if task=='023' else .5
            inside = coords[0][:,None]**2+coords[1][None,:]**2 <= radius**2
            if task == '108':
                value = f[inside].mean()
            else:
                target = term_params(experiment, 'circular_central_seca_field')['target_concentration']
                value = np.sqrt(.5*(np.mean((f[inside]/target-1)**2)+np.mean((f[~inside]/target)**2)))
        elif task == '101':
            p = term_params(experiment, 'regional_fate_zonation')
            counts=[]
            for name in (p['type_a'],p['type_b']):
                x=pos(name,t)[:,p['axis']]
                bins=np.clip(np.floor(3*(x-p['coordinate_min'])/(p['coordinate_max']-p['coordinate_min'])),0,2).astype(int)
                counts.append(np.bincount(bins,minlength=3))
            total=np.asarray(p['target_totals']);fractions=np.asarray(p['target_a_fractions'])
            value=(np.abs(counts[0]-total*fractions).sum()+np.abs(counts[1]-total*(1-fractions)).sum())/total.sum()
        elif task == '102':
            a=pos('A',t)
            if len(a)<2:
                value=np.nan
            else:
                centered_a=centered(a,world)
                _,axes=np.linalg.eigh(centered_a.T@centered_a/len(a))
                span=np.ptp(centered_a@axes,axis=0)+term_params(experiment,'rod')['cell_diameter']
                value=span.max()/span.min()
        elif task == '104':
            p=term_params(experiment,'scaled_gradient');s=pos(p['source_type'],t);a=pos(p['growing_type'],t)
            if not len(s) or not len(a) or a[:,1].max()<=s[:,1].mean():
                value=np.nan
            else:
                relative=np.linspace(0,1,p['longitudinal_samples']);start=s[:,1].mean();end=a[:,1].max()
                f=field(p['field_name'],t);x=(start+(end-start)*relative)*f.shape[1]/world['size'][1]-.5
                lo=np.floor(x).astype(int);alpha=x-lo
                sampled=f[:,np.clip(lo,0,f.shape[1]-1)]*(1-alpha)+f[:,np.clip(lo+1,0,f.shape[1]-1)]*alpha
                target=p['source_concentration']+(p['edge_concentration']-p['source_concentration'])*relative
                value=np.sqrt(np.mean((sampled-target)**2))
        elif task == '105':
            value=field('secA',t).mean()
        elif task == '109':
            a,b=pos('A',t),pos('emitter',t)
            value=distances(a,b,world).min(1).mean() if len(a) and len(b) else np.nan
        elif task == '110':
            value=field('secA',t)[distal].mean()
        else:
            raise ValueError(f'No observable defined for task {task}')
        values.append(value)
    return np.asarray(values,dtype=float)
