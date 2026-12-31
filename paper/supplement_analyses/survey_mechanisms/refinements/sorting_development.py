# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Development alternatives for like-type recruitment and transport of separate groups."""
from functools import partial
import jax.numpy as jnp


def actions(t, obs, tf, rec, key, *, bias=0., release=.25, repel=1., cross_gain=1., speed=1., floor=0., moving=False, simple=False, avoid_b=.25):
    own, other, channel, cross, short, scale = (16,19,2,.43,.12,3.) if t=="A" else (19,16,3,.25,.08,8.)
    if simple:
        short = .25
        cross = .4 if t=="A" else avoid_b
    level = obs[:,own-1:own]
    def grad(i):
        return obs[:,[i+1,i]]
    sensitivity = 1/(1+(level/scale)**1.4)
    gain = floor+(1-floor)*sensitivity
    steer = grad(own)-cross_gain*cross*grad(other)-repel*short*grad(10)
    drift = jnp.array([.8,-.5]) * (1. if t=="A" else -.75)
    cmd = 2*gain*speed*steer+bias*drift*(sensitivity if moving else 1.)
    def constant(row):
        return jnp.broadcast_to(jnp.array(row, dtype=obs.dtype), (len(obs), len(row)))
    return dict(vel=(5/24)*jnp.tanh(cmd), surf_prod=constant((0,0,0)), surf_decay=constant((1,1,1)),
                sec_prod=constant((release,0,0,0)).at[:,channel].set(1.),
                sec_decay=constant((.2,.2,.2,.2)), sec_release=constant((.5,.5,.5,.5)))


def build(name):
    options = {"drift":dict(bias=.8), "search":dict(bias=.8,moving=True),
               "short":dict(repel=3.), "adapting":dict(floor=.4),
               "weakcross":dict(cross_gain=.45), "fast":dict(speed=2.)}
    if name.startswith("simple"):
        bias, avoid_b = map(float, name[6:].split("_"))
        return partial(actions, bias=bias, simple=True, moving=True, avoid_b=avoid_b)
    if name.startswith("mixed"):
        bias, repel = map(float, name[5:].split("_"))
        return partial(actions, bias=bias, repel=repel, moving=True)
    return partial(actions, **options[name])
