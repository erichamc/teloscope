# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Two soluble guidance fields, regulated synthesis and local recapture."""
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.scipy.special import ndtr


KINETICS = json.loads((Path(__file__).resolve().parent /
                       "evidence/guidance/kinetics_v2.json").read_text())
B_SWITCH, D_SWITCH = (KINETICS["switch_parameters"][name] for name in ("B", "D"))


def concentrations(obs):
    # Variation of the external field over one native voxel also reports proximity.
    h = obs[:, 6] + (10/64) * jnp.linalg.norm(obs[:, 7:9], axis=1)
    return h, obs[:, 9], obs[:, 15]


def switch(h, b, d, parameters):
    basal, b_gain, half, d_gain, exponent = parameters[:5]
    stimulus = (h + basal + b_gain*b)**exponent
    return stimulus / (stimulus + (half + d_gain*d)**exponent)


def uptake_center(gate, b, parameters):
    baseline, gate_gain, b_gain = parameters[5:8]
    return baseline - gate_gain*gate - b_gain*b/(1+b)


def chemistry(obs, cut_b=False):
    h, b, d = concentrations(obs)
    fb, fd = switch(h,b,d,B_SWITCH), switch(h,b,d,D_SWITCH)
    sensed_b = jnp.full_like(b,.29) if cut_b else b
    at_uptake = switch(h,sensed_b,d,B_SWITCH) if cut_b else fb
    centers = jnp.column_stack((uptake_center(at_uptake,sensed_b,B_SWITCH),
                                uptake_center(fd,b,D_SWITCH)))
    cues = {"F_B":fb,"F_D":fd,"B":b/(1+b),"D":d/(1+d)}
    def rates(kind):
        values = []
        for ligand in ("B","D"):
            coefficients = KINETICS["storage"][ligand+"_"+kind]
            values.append(coefficients["baseline"] + sum(gain*cues[name] for name,gain in coefficients.items()
                                                         if name != "baseline"))
        return jnp.column_stack((values[0],jnp.zeros_like(b),values[1]))
    return centers, rates("synthesis"), rates("decay"), rates("release")


def escape_probabilities(obs, cut_b=False):
    centers, *_ = chemistry(obs, cut_b)
    return ndtr((jnp.log(.06/.94)-centers)/jnp.array([B_SWITCH[8],D_SWITCH[8]]))


def velocity(obs):
    # The sensor reports x,y; the simulator accepts velocity in y,x order.
    grad_b, grad_d, contact = obs[:, [11,10]], obs[:, [17,16]], obs[:, [2,1]]
    def respond(gradient, half):
        return gradient/(half+jnp.linalg.norm(gradient,axis=1,keepdims=True))
    drive = .15*(respond(grad_d,.025)+.65*respond(grad_b,.10))-.04*contact
    return drive/jnp.maximum(1.,jnp.linalg.norm(drive,axis=1,keepdims=True)/.15)


def get_policy(case, experiments, env, worker, variant="updated"):
    if case != "109" or variant not in ("updated","edge_off"):
        raise ValueError(f"Unsupported source-finding controller {case}/{variant}")

    def actions(type_name, obs, tf, rec, key):
        eta, synthesis, decay, release = chemistry(obs, variant == "edge_off")
        noise = jax.random.normal(key,eta.shape)*jnp.array([B_SWITCH[8],D_SWITCH[8]])
        uptake = jax.nn.sigmoid(eta+noise)
        zero = jnp.zeros(len(obs),obs.dtype)
        return {
            "vel":velocity(obs),
            "surf_prod":jnp.column_stack((zero+.62,zero)),
            "surf_decay":jnp.column_stack((zero+.22,zero)),
            "sec_prod":synthesis, "sec_decay":decay, "sec_release":release,
            "field_endocytosis":jnp.column_stack((zero+.45,uptake[:,0],zero,uptake[:,1])),
        }

    return SimpleNamespace(actions=actions)
