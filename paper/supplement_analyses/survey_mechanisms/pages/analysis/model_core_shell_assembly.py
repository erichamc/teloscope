# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of core-shell assembly and the measurements drawn on its page.

Level 1, the cell. A shell cell moves with the revised symbolic rule (refinements/aligned_core_shell_assembly.py): up the D
gradient along the axis of the C gradient (gain 0.18), down the C gradient (0.145), down the A gradient in
every direction (0.015), with a drift (0.048, 0.038) times clip((3.1 - A)/2.84, -1, 1) set by the local A
level. Core cells release C, D and A at 0.5, 0.15 and 0.195 per hour. Shell cells release D and A at 0.15
and 0.38.

Level 2, the medium. Each release is deposited on the four grid cells under the cell and then diffuses
and decays on the periodic 64 x 64 grid, exactly as in the simulator (math/00_simulator.md). The steady
field of a fixed source is the hourly propagator f summed over past hours, f/(1 - f) in Fourier space.

Level 3, the tissue. The core is a fixed close-packed disc of sixteen cells (pitch one cell diameter).
Sixteen point shell cells follow the rule in the fields of the core and of their own past releases.
There are no contacts between cells, the core does not move and the two travel biases are left out, so
the model works in the frame of the core. It gives the ring radius (where the pull up D balances the push
down C and down A), the return of a displaced shell, the holding strength (the largest common drift the
ring survives), the shell's travel against the A level that movement reads, and the closing of angular gaps.

Nothing here is fitted to the trained policy or to the simulated symbolic tissue. Run after
pages/tools/sim.py has written the replays (see the page docstring): writes pages/data/004.json and
pages/data/004_worlds.csv. Replays of the trained policy made for the first version of the page are read
import os
from RAW. Replays of the revised symbolic rule, the probe and the cuts added with the revision are read
from RAW/aligned/page. The probe of the previous rule (RAW/probe.npz) is read only for the alignment table.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/004"
REVISED = RAW / "aligned/page"
GAIN_D, GAIN_C, GAIN_A = .18, .145, .015                                       # shell gains on the D, C and A slopes
SEEDS = range(67201, 67213)
L, G, CAP, ONSET = 10., 64, .1714285714, 96
H = L/G
VOXEL = H*H
FIELD = {"A": (.02, .2), "B": (.02, .02), "C": (.2, .2), "D": (.2, .02)}     # diffusion, decay
RATES = {"core": {"A": .195, "C": .5, "D": .15}, "shell": {"A": .38, "C": 0., "D": .15}}
DRIFT = np.array([.048, .038])                                                 # (y, x)
BAND = (1.1, 2.8)                                                              # the ring, as in the audit
CELLS, DIAMETER = 16, .5
MID = np.array([5., 5.])

_theta = 2*np.pi*np.fft.fftfreq(G)
LAPLACIAN = (4 - 2*np.cos(_theta)[:, None] - 2*np.cos(_theta)[None, :])/VOXEL


# Level 2: the medium ---------------------------------------------------------------------------

def hourly(ligand):
    """Fourier multiplier of one hour of diffusion and decay."""
    diffusion, decay = FIELD[ligand]
    return np.exp(-(diffusion*LAPLACIAN + decay))


def stencil(pos):
    """Bilinear weights of each cell on the four grid cells under it (deposition and sensing)."""
    g = pos/H - .5
    low = np.floor(g).astype(int)
    f = g - low
    for dy in (0, 1):
        for dx in (0, 1):
            yield ((low[:, 0] + dy) % G, (low[:, 1] + dx) % G,
                   (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1]))


def deposit(pos, amount):
    field = np.zeros((G, G))
    for iy, ix, w in stencil(pos):
        np.add.at(field, (iy, ix), w*amount/VOXEL)
    return field


def steady(pos, amount, ligand):
    """Field sensed in the steady state of sources that release `amount` per hour at fixed positions."""
    f = hourly(ligand)
    return np.real(np.fft.ifft2(np.fft.fft2(deposit(pos, amount))*f/(1 - f)))


def sense(field, pos):
    """Level and gradient (y, x) read by cells at pos: the simulator's stencil and central differences."""
    gy = (np.roll(field, -1, 0) - np.roll(field, 1, 0))/(2*H)
    gx = (np.roll(field, -1, 1) - np.roll(field, 1, 1))/(2*H)
    out = np.zeros((len(pos), 3))
    for iy, ix, w in stencil(pos):
        out[:, 0] += w*field[iy, ix]
        out[:, 1] += w*gy[iy, ix]
        out[:, 2] += w*gx[iy, ix]
    return out


def packed_core():
    """Sixteen cells close-packed at one cell diameter, centered on the origin."""
    points = [(DIAMETER*(i + .5*j), DIAMETER*np.sqrt(3)/2*j) for i in range(-6, 7) for j in range(-6, 7)]
    points = np.array(sorted(points, key=lambda p: p[0]**2 + p[1]**2 + 1e-6*p[0] + 1e-7*p[1])[:CELLS])
    return points - points.mean(0)


def ring(radius, phase=0.):
    angle = phase + 2*np.pi*np.arange(CELLS)/CELLS
    return radius*np.stack([np.cos(angle), np.sin(angle)], 1)


# Level 1: the cell ------------------------------------------------------------------------------

def shell_rule(level_a, grad_a, grad_c, grad_d, level_d, *, gain_c=1., gain_d=1.):
    """Movement command (y, x) of a shell cell in the symbolic rule, without its noise.

    Gradients are (y, x). gain_c and gain_d multiply the C and D gradients that the cell reads.
    Source: refinements/aligned_core_shell_assembly.py.
    """
    core, shared = gain_c*grad_c, gain_d*grad_d
    turn = np.stack([core[:, 1], -core[:, 0]], 1)
    strength = (core**2).sum(1, keepdims=True)
    cue = (.2*level_d[:, None])**2
    confidence = strength/(strength + cue + 1e-12)
    normal = core/np.sqrt(strength + cue + 1e-12)
    radial = normal*(normal*shared).sum(1, keepdims=True)
    base = GAIN_D*(2*radial + (1 - 2*confidence)*shared) - GAIN_C*core + .02*turn + np.array([.04, 0.])
    base = np.clip(base, -CAP, CAP)
    set_point = np.clip((3.1 - level_a[:, None])/2.84, -1., 1.)
    return np.clip(base + set_point*DRIFT - GAIN_A*grad_a, -CAP, CAP)


# Level 3: the tissue ----------------------------------------------------------------------------

def gap_event(rel):
    """Turn shell cells into two 120 degree sectors at their radii (two opposite 60 degree gaps)."""
    radius = np.linalg.norm(rel, axis=1, keepdims=True)
    theta = np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2*np.pi)
    theta = np.floor(theta/np.pi)*np.pi + np.pi/6 + (2/3)*np.mod(theta, np.pi)
    return radius*np.stack([np.cos(theta), np.sin(theta)], 1)


def simulate(hours=96, *, warm=150, start=1.85, event=None, push=0., hold_a=None, read_a_gradient=True,
             gain_c=1., gain_d=1., noise=.01, seed=0):
    """Sixteen point shell cells around a fixed packed core. Returns positions relative to the core,
    hours + 1 rows from the end of the warm-up, and the mean sensed A level at the end of the warm-up.

    After the warm-up: event(positions) moves the cells once, push adds a common velocity along DRIFT,
    hold_a replaces the A level that movement reads, read_a_gradient=False hides the A gradient, and
    gain_c, gain_d scale the gradients that movement reads.
    """
    rng = np.random.default_rng(seed)
    turn = rng.uniform(0, 2*np.pi)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    middle = MID + rng.uniform(-H, H, 2)
    core = packed_core() @ rotation.T + middle
    fixed = {k: steady(core, np.full(CELLS, RATES["core"][k]), k) for k in "ACD"}
    own = {k: np.zeros((G, G)) for k in "AD"}
    factor = {k: hourly(k) for k in "AD"}
    pos = ring(start, turn) + middle
    track, level = [], None
    for t in range(warm + hours):
        late = t >= warm
        if t == warm:
            level = float(sense(fixed["A"] + own["A"], pos % L)[:, 0].mean())
            if event is not None:
                pos = middle + event(pos - middle)
        read = {k: sense(fixed[k] + own.get(k, 0.), pos % L) for k in "ACD"}
        a = np.full(CELLS, hold_a) if (late and hold_a is not None) else read["A"][:, 0]
        grad_a = read["A"][:, 1:] if (read_a_gradient or not late) else np.zeros((CELLS, 2))
        v = shell_rule(a, grad_a, read["C"][:, 1:], read["D"][:, 1:], read["D"][:, 0],
                       gain_c=gain_c if late else 1., gain_d=gain_d if late else 1.)
        v = v - np.array([.04, 0.]) + noise*rng.standard_normal((CELLS, 2))      # frame of the core
        if late:
            v = v + push*DRIFT/np.linalg.norm(DRIFT)
        track.append(pos - middle)
        pos = pos + np.clip(v, -CAP, CAP)
        for k in "AD":
            released = deposit(pos % L, np.full(CELLS, RATES["shell"][k]))
            own[k] = np.real(np.fft.ifft2(np.fft.fft2(own[k] + released)*factor[k]))
    track.append(pos - middle)
    return np.array(track)[warm:], level


def balance(reference=1.85, radii=np.arange(.9, 4.61, .05), samples=8):
    """Pull up D and pushes down C and A on a shell cell at each distance, in the fields of the packed core
    and of the shell at rest on a ring at the reference radius. D lasts 50 h, so the D that the cell left
    on the ring stays there while it is displaced. A lasts 5 h and travels with the cell: its own A gives a
    level and no slope, so the A slope is that of the core and of the fifteen other shell cells. Averaged
    over the sixteen cells and over grid placements."""
    rng = np.random.default_rng(1)
    rows = np.zeros((len(radii), 7))
    for _ in range(samples):
        turn = rng.uniform(0, 2*np.pi)
        rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        middle = MID + rng.uniform(-H, H, 2)
        core = packed_core() @ rotation.T + middle
        shell = ring(reference, turn) + middle
        fields = {k: steady(core, np.full(CELLS, RATES["core"][k]), k)
                  + steady(shell, np.full(CELLS, RATES["shell"][k]), k) for k in "ACD"}
        for i in range(CELLS):
            unit = ring(1., turn)[i:i + 1]
            test = middle + radii[:, None]*unit
            mine = steady(shell[i:i + 1], np.array([RATES["shell"]["A"]]), "A")
            level = sense(mine, shell[i:i + 1])[0, 0]
            read = {k: sense(fields[k], test) for k in "CD"}
            read["A"] = sense(fields["A"] - mine, test) + np.array([level, 0., 0.])
            v = shell_rule(read["A"][:, 0], read["A"][:, 1:], read["C"][:, 1:], read["D"][:, 1:], read["D"][:, 0])
            rows += np.column_stack([-GAIN_D*(read["D"][:, 1:]*unit).sum(1), -GAIN_C*(read["C"][:, 1:]*unit).sum(1),
                                     -GAIN_A*(read["A"][:, 1:]*unit).sum(1), (v*unit).sum(1), read["C"][:, 0],
                                     read["D"][:, 0], read["A"][:, 0]])
    rows /= samples*CELLS
    net = rows[:, 3]
    cross = np.flatnonzero((net[:-1] > 0) & (net[1:] <= 0))[0]
    radius = radii[cross] - net[cross]*(radii[cross + 1] - radii[cross])/(net[cross + 1] - net[cross])
    at = lambda column: float(np.interp(radius, radii, rows[:, column]))
    return dict(radius=radii.tolist(), pull=rows[:, 0].tolist(), push=rows[:, 1].tolist(), push_A=rows[:, 2].tolist(),
                net=net.tolist(), level_C=rows[:, 4].tolist(), level_D=rows[:, 5].tolist(), level_A=rows[:, 6].tolist(),
                ring_radius=float(radius), pull_at_ring=at(0), push_at_ring=at(1), push_A_at_ring=at(2),
                slope_C_at_ring=at(1)/GAIN_C, slope_D_at_ring=at(0)/GAIN_D, slope_A_at_ring=at(2)/GAIN_A,
                stiffness=float(-(net[cross + 1] - net[cross])/(radii[cross + 1] - radii[cross])),
                strongest_pull=float(-net[cross:].min()), strongest_pull_at=float(radii[cross:][net[cross:].argmin()]))


def a_budget():
    """A level at a shell cell at rest: its own releases, its ring neighbors and the core."""
    middle = MID + np.array([.03, .07])
    shell = ring(1.85) + middle
    one = sense(steady(shell[:1], np.array([RATES["shell"]["A"]]), "A"), shell[:1])[0, 0]
    everyone = sense(steady(shell, np.full(CELLS, RATES["shell"]["A"]), "A"), shell)[:, 0].mean()
    core = sense(steady(packed_core() + middle, np.full(CELLS, RATES["core"]["A"]), "A"), shell)[:, 0].mean()
    unit = sense(steady(shell[:1], np.array([1.]), "A"), shell[:1])[0, 0]
    # A cell that moves leaves its A behind: the same sum with the source shifted back each hour.
    ky = 2*np.pi*np.fft.fftfreq(G, d=H)[:, None]
    moving, trail = {}, {}
    for speed in (.01, .02, .05, .1):
        values = []
        for offset in np.linspace(0, H, 5)[:-1]:                      # average over placements on the grid
            at = shell[:1] + np.array([offset, offset/2])
            f = hourly("A")*np.exp(1j*ky*speed)
            field = np.real(np.fft.ifft2(np.fft.fft2(deposit(at, np.array([1.])))*f/(1 - f)))
            values.append(sense(field, at)[0])
        level, slope = np.mean(values, 0)[:2]
        moving[f"{speed:g}"] = float(level)
        trail[f"{speed:g}"] = float(-RATES["shell"]["A"]*slope/speed)   # own A slope behind the cell, per unit speed
    return dict(own=float(one), neighbors=float(everyone - one), core=float(core), own_per_unit=float(unit),
                own_per_unit_moving=moving, own_slope_per_speed=trail)


def continuum_c_slope(radius):
    """Slope of C at a distance from a uniform disc source, from the modified Bessel solution."""
    from scipy.special import i1, k1
    diffusion, decay = FIELD["C"]
    reach = np.sqrt(diffusion/decay)
    disc = np.sqrt(CELLS*np.sqrt(3)/2*DIAMETER**2/np.pi)             # close-packed area as a disc
    lump = decay/(np.exp(decay) - 1)                                   # hourly release in one lump
    total = CELLS*RATES["core"]["C"]
    return dict(disc_radius=float(disc), reach=float(reach), lump=float(lump),
                slope=float(total*lump/(2*np.pi*diffusion*reach)*k1(radius/reach)*2*i1(disc/reach)/(disc/reach)))


def half_loss(push, in_ring):
    """Added drift at which half of the shell has left the ring (linear interpolation)."""
    push, in_ring = np.asarray(push, float), np.asarray(in_ring, float)
    i = np.flatnonzero((in_ring[:-1] >= .5) & (in_ring[1:] < .5))[0]
    return float(push[i] + (in_ring[i] - .5)*(push[i + 1] - push[i])/(in_ring[i] - in_ring[i + 1]))


# Measurements on tracks (the same for the model and for the simulated tissues) --------------------

def wrap(x):
    return x - L*np.round(x/L)


def center(pos):
    phase = pos*2*np.pi/L
    return np.arctan2(np.sin(phase).mean(-2), np.cos(phase).mean(-2))*L/(2*np.pi)


def geometry(rel):
    """Distance from the core center, cells in the ring band, and occupied sectors (of 16), per hour."""
    radius = np.linalg.norm(rel, axis=-1)
    inside = (radius > BAND[0]) & (radius < BAND[1])
    sector = np.floor(16*np.mod(np.arctan2(rel[..., 1], rel[..., 0]), 2*np.pi)/(2*np.pi)).astype(int) % 16
    occupied = np.array([len(set(s[b])) for s, b in zip(sector, inside)])
    return radius, inside, occupied


def measure_run(path):
    with np.load(path) as z:
        run = {k: z[k] for k in z.files}
    middle = center(run["core_pos"])
    rel = wrap(run["shell_pos"] - middle[:, None])
    radius, inside, occupied = geometry(rel)
    core_radius = np.linalg.norm(wrap(run["core_pos"] - middle[:, None]), axis=-1)
    relative = run["shell_step"].mean(1) - run["core_step"].mean(1)
    travel = np.linalg.norm(np.cumsum(relative[ONSET:], axis=0), axis=1)
    late = slice(144, 192)
    scalars = dict(score=float(run["score"]), late_score=float(run["global_reward"][late].mean()),
                   shell_radius=float(radius[late].mean()), in_ring=float(inside[late].mean()),
                   core_radius=float(core_radius[late].mean()), sectors=float(occupied[late].mean()),
                   travel=float(travel[-1]), speed=float(np.linalg.norm(run["core_step"][late].mean((0, 1)))),
                   level_A=float(run["shell_obs"][late, :, 0].mean()))
    series = dict(travel=np.r_[0., travel], radius=radius[ONSET:].mean(1), sectors=occupied[ONSET:],
                  in_ring=inside[ONSET:].mean(1))
    return scalars, series, run


def model_run(**kwargs):
    seeds = kwargs.pop("seeds", range(8))
    out = []
    for seed in seeds:
        track, level = simulate(seed=seed, **kwargs)
        radius, inside, occupied = geometry(track)
        travel = np.r_[0., np.linalg.norm(np.cumsum(np.diff(track, axis=0).mean(1), axis=0), axis=1)]
        out.append(dict(travel=travel, radius=radius.mean(1), sectors=occupied, in_ring=inside.mean(1),
                        spread=radius.std(1), level=level))
    return {k: np.mean([o[k] for o in out], axis=0) for k in out[0]}


def interval(values):
    """Mean and 95% t interval across worlds (rows)."""
    from scipy.stats import t
    values = np.asarray(values, float)
    mean = values.mean(0)
    half = t.ppf(.975, len(values) - 1)*values.std(0, ddof=1)/np.sqrt(len(values))
    return dict(mean=mean.tolist(), low=(mean - half).tolist(), high=(mean + half).tolist())


def main():
    data = {}

    # Open-loop responses (evidence panels) ---------------------------------------------------------
    probe = np.load(REVISED/"probe.npz")
    before = np.load(RAW/"probe.npz")                                # the previous rule, for the alignment table
    assert all(np.array_equal(probe[k], before[k]) for k in probe.files if k.startswith("neural_"))
    axis = DRIFT/np.linalg.norm(DRIFT)
    data["probe"] = {"grid_A": probe["grid_A"].tolist(), "grid_C": probe["grid_C"].tolist(),
                     "grid_D": probe["grid_D"].tolist(), "grid_level": probe["grid_level"].tolist()}
    for arm in ("neural", "symbolic"):
        data["probe"][arm] = {
            "core_radial_by_C": probe[f"{arm}_core_radial_by_grad_C"].tolist(),
            "shell_radial_by_C": probe[f"{arm}_shell_radial_by_grad_C"].tolist(),
            "shell_radial_by_D": probe[f"{arm}_shell_radial_by_grad_D"].tolist(),
            "shell_radial_by_A": probe[f"{arm}_shell_radial_by_grad_A"].tolist(),
            "shell_ring_by_A": probe[f"{arm}_shell_ring_by_grad_A"].tolist(),
            "shell_ring_by_D": probe[f"{arm}_shell_ring_by_grad_D"].tolist(),
            "core_radial_by_D": probe[f"{arm}_core_radial_by_grad_D"].tolist(),
            "shell_radial_by_B": probe[f"{arm}_shell_radial_by_grad_B"].tolist(),
            "shell_drift_by_A_level": (probe[f"{arm}_shell_vel_by_A_level"] @ axis).tolist(),
            "shell_velocity_by_A_level": probe[f"{arm}_shell_vel_by_A_level"].tolist(),
            "shell_common_by_A_level": probe[f"{arm}_shell_common_by_A_level"].tolist()}
    slopes = {}
    for arm in ("neural", "symbolic"):
        for name, key, grid in (("core_C", "core_radial_by_grad_C", "grid_C"), ("shell_C", "shell_radial_by_grad_C", "grid_C"),
                                ("shell_D", "shell_radial_by_grad_D", "grid_D"), ("shell_A_radial", "shell_radial_by_grad_A", "grid_A"),
                                ("shell_A_ring", "shell_ring_by_grad_A", "grid_A"), ("shell_D_ring", "shell_ring_by_grad_D", "grid_D")):
            x, y = probe[grid], probe[f"{arm}_{key}"]
            near = np.abs(x) <= 1.01
            slopes[f"{arm}_{name}"] = float(np.polyfit(x[near], y[near], 1)[0])
            slopes[f"{arm}_{name}_full"] = float(np.polyfit(x, y, 1)[0])       # over the whole probed range
    levels = probe["grid_level"]
    for arm in ("neural", "symbolic"):
        v = probe[f"{arm}_shell_vel_by_A_level"]
        slopes[f"{arm}_drift_without_A"] = (v[0] - v[np.argmin(np.abs(levels - 3.))]).tolist()
    data["probe"]["slopes"] = slopes

    # Response alignment: rms difference between the symbolic and neural mean responses over the probed
    # range, divided by the range of the neural response. Previous rule and revised rule.
    def response(source, arm, key):
        return source[f"{arm}_shell_vel_by_A_level"] @ axis if key == "level" else source[f"{arm}_{key}"]

    def mismatch(source, key):
        neural, symbolic = response(source, "neural", key), response(source, "symbolic", key)
        return float(np.sqrt(((symbolic - neural)**2).mean())/(neural.max() - neural.min()))

    panels = {"core outward speed by C slope": "core_radial_by_grad_C", "shell outward speed by C slope": "shell_radial_by_grad_C",
              "shell outward speed by D slope": "shell_radial_by_grad_D", "shell drift by A level": "level",
              "shell outward speed by A slope": "shell_radial_by_grad_A", "shell ring speed by A slope": "shell_ring_by_grad_A",
              "shell ring speed by D slope": "shell_ring_by_grad_D", "core outward speed by D slope": "core_radial_by_grad_D",
              "shell outward speed by B slope": "shell_radial_by_grad_B"}
    data["alignment"] = {name: dict(previous=mismatch(before, key), revised=mismatch(probe, key)) for name, key in panels.items()}
    # Mean command on the recorded states (y, x) and its outward part, for the three policies.
    data["probe"]["natural_command"] = {
        name: dict(shell=source[f"{arm}_shell_natural_vel"].mean(0).tolist(),
                   shell_outward=float(source[f"{arm}_shell_natural_radial"].mean()))
        for name, arm, source in (("neural", "neural", probe), ("symbolic", "symbolic", probe), ("previous", "symbolic", before))}
    natural = probe["shell_natural_obs"]
    data["probe"]["natural"] = dict(A_level=float(natural[:, 9].mean()), C_level=float(natural[:, 15].mean()),
                                    D_level=float(natural[:, 18].mean()),
                                    radial_grad={k: float(probe[f"shell_natural_radial_grad_{k}"].mean()) for k in "ABCD"})

    # Closed-loop runs ------------------------------------------------------------------------------
    rows, series, release = [], {}, {}
    for path in sorted([*RAW.glob("neural-*-*.npz"), *REVISED.glob("*-*-*.npz")]):
        arm, rest = path.stem.split("-", 1)
        condition, seed = rest.rsplit("-", 1)
        if int(seed) not in SEEDS:
            continue
        scalars, curves, run = measure_run(path)
        rows.append(dict(arm=arm, condition=condition, seed=int(seed), **scalars))
        for name, values in curves.items():
            series.setdefault((arm, condition, name), []).append(values)
        if condition == "native":
            for role in ("core", "shell"):
                release.setdefault((arm, role), []).append(run[f"{role}_release"][120:].mean(0))
    worlds = pd.DataFrame(rows).sort_values(["arm", "condition", "seed"])
    worlds.to_csv(HERE.parent/"data/004_worlds.csv", index=False)
    metrics = [c for c in worlds.columns if c not in ("arm", "condition", "seed")]
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in metrics}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}
    data["release"] = {f"{arm}/{role}": np.mean(v, axis=0).tolist() for (arm, role), v in release.items()}
    keep = {"native": ("travel", "radius", "sectors"), "S_noAlevel": ("travel",), "radius1.3": ("radius",),
            "radius3.0": ("radius",), "gap": ("sectors",), "gap+S_noAgrad": ("sectors",)}
    data["series"] = {f"{arm}/{condition}/{name}": interval(series[(arm, condition, name)])
                      for arm in ("neural", "symbolic") for condition, names in keep.items() for name in names
                      if (arm, condition, name) in series}

    # Radial profiles of the ligands in the simulated tissues (first scored world, hours 150-191).
    data["profile"] = {"radius": (np.arange(41)*.125).tolist()}
    for arm in ("neural", "symbolic"):
        with np.load((RAW if arm == "neural" else REVISED)/f"{arm}-native-67201.npz") as z:
            data["profile"][arm] = z["profile"][150:].mean(0).tolist()

    # The reduced model -----------------------------------------------------------------------------
    model = {"balance": balance(), "a_budget": a_budget()}
    native = model_run(hours=96)
    model["native"] = dict(radius=float(native["radius"][-48:].mean()), spread=float(native["spread"][-48:].mean()),
                           sectors=float(native["sectors"][-48:].mean()), level_A=float(native["level"]),
                           travel=native["travel"].tolist())
    for start in (1.3, 3.0):
        run = model_run(hours=96, event=lambda rel, start=start: start*rel/np.linalg.norm(rel, axis=1, keepdims=True))
        model[f"radius{start:g}"] = run["radius"].tolist()
    hidden = model_run(hours=96, hold_a=0.)
    model["hidden_A"] = dict(travel=hidden["travel"].tolist(), radius=float(hidden["radius"][-48:].mean()),
                             in_ring=float(hidden["in_ring"][-48:].mean()))
    pushes = np.round(np.arange(0., .141, .01), 3)
    scan = [model_run(hours=96, push=float(u), seeds=range(6)) for u in pushes]
    model["push"] = dict(push=pushes.tolist(), travel=[float(s["travel"][-1]) for s in scan],
                         in_ring=[float(s["in_ring"][-48:].mean()) for s in scan])
    held = np.round(np.arange(0., 6.01, .5), 2)
    scan = [model_run(hours=96, hold_a=float(a), seeds=range(6)) for a in held]
    model["hold_A"] = dict(level=held.tolist(), travel=[float(s["travel"][-1]) for s in scan],
                           in_ring=[float(s["in_ring"][-48:].mean()) for s in scan])
    gains = np.array([.35, .5, .7, 1., 1.4, 2., 2.8])
    for name in ("gain_d", "gain_c"):
        scan = [model_run(hours=96, seeds=range(4), **{name: float(g)}) for g in gains]
        model[name] = dict(gain=gains.tolist(), radius=[float(s["radius"][-48:].mean()) for s in scan])
    for name, kwargs in (("gap", {}), ("gap_no_A_gradient", dict(read_a_gradient=False))):
        run = model_run(hours=96, event=gap_event, seeds=range(12), **kwargs)
        model[name] = run["sectors"].tolist()
    blind = model_run(hours=96, read_a_gradient=False)
    model["no_A_gradient"] = dict(radius=float(blind["radius"][-48:].mean()), sectors=float(blind["sectors"][-48:].mean()))
    model["continuum_C"] = continuum_c_slope(model["balance"]["ring_radius"])
    order = ["native"] + [f"S_push{u:g}" for u in (.02, .04, .06, .08, .1, .14)]
    model["half_loss"] = {"model": half_loss(model["push"]["push"], model["push"]["in_ring"]),
                          **{arm: half_loss([0, .02, .04, .06, .08, .1, .14],
                                            [np.mean(data["worlds"][f"{arm}/{c}"]["in_ring"]) for c in order])
                             for arm in ("neural", "symbolic")}}
    data["model"] = model

    # The rule in numpy against the registered rule, on the recorded states of the probe.
    obs = natural
    mine = shell_rule(obs[:, 9], obs[:, [11, 10]], obs[:, [17, 16]], obs[:, [20, 19]], obs[:, 18])
    data["checks"] = dict(rule_max_error=float(np.abs(mine.mean(0) - probe["symbolic_shell_natural_vel"].mean(0)).max()),
                          rule_cell_rms=float(np.sqrt(((mine - probe["symbolic_shell_natural_vel"])**2).mean())))

    (HERE.parent/"data/004.json").write_text(json.dumps(data, indent=1) + "\n")

    b = model["balance"]
    print("balance: ring radius %.3f (pull %.3f, push C %.3f, push A %.3f), stiffness %.3f per h, strongest pull %.3f at %.2f" %
          (b["ring_radius"], b["pull_at_ring"], b["push_at_ring"], b["push_A_at_ring"], b["stiffness"],
           b["strongest_pull"], b["strongest_pull_at"]))
    print("alignment", {k: (round(v["previous"], 2), round(v["revised"], 2)) for k, v in data["alignment"].items()})
    print("natural command", data["probe"]["natural_command"])
    print("A budget", model["a_budget"], "native", {k: v for k, v in model["native"].items() if k != "travel"})
    print("hidden A", model["hidden_A"]["travel"][-1], model["hidden_A"]["radius"], model["hidden_A"]["in_ring"])
    print("push", dict(zip(model["push"]["push"], np.round(model["push"]["travel"], 2))))
    print("push in ring", dict(zip(model["push"]["push"], np.round(model["push"]["in_ring"], 2))))
    print("hold A", dict(zip(model["hold_A"]["level"], np.round(model["hold_A"]["travel"], 2))))
    print("gain D", dict(zip(gains, np.round(model["gain_d"]["radius"], 2))), "gain C", dict(zip(gains, np.round(model["gain_c"]["radius"], 2))))
    print("gap sectors at 0, 8, 24, 48, 96 h", np.round(np.array(model["gap"])[[0, 8, 24, 48, 96]], 2),
          "without A gradient", np.round(np.array(model["gap_no_A_gradient"])[[0, 8, 24, 48, 96]], 2))
    print("continuum C", model["continuum_C"], "half loss", model["half_loss"])
    print("checks", data["checks"], "slopes", {k: np.round(v, 4) for k, v in slopes.items()})
    print("release", {k: np.round(v, 3) for k, v in data["release"].items()})
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(worlds.groupby(["condition", "arm"])[metrics].mean().round(3))


if __name__ == "__main__":
    main()
