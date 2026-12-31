# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A bath of B and D for Stem proportioning (used by pages/tools/sim.py, condition "physical_bath").

From hour 240 the whole field of B and of D is set every hour to one pair of levels, in a fixed random order that visits
all 125 pairs twice. Stems move, divide and die as usual and read the imposed levels. The other ligands are left as the
tissue makes them. measure() records the living stems, those that command division, and the levels they sensed.
"""
import jax
import jax.numpy as jnp
import numpy as np
from biomarl.envs.adapter.marl_env import _build_step_cache

START = 240
PAIRS = np.array([(b, d) for b in (0, 10, 25, 40, 60) for d in range(25)], dtype=np.float32)
ORDER = np.vstack([np.random.default_rng(s).permutation(PAIRS) for s in (3406, 9812)])


def transform(env, state, time, condition):
    if condition != "physical_bath":
        return state

    def impose(s):
        b, d = jnp.asarray(ORDER)[time - START]
        s = s.replace(fields=s.fields.at[1].set(b).at[3].set(d))
        return s.replace(cache=_build_step_cache(env, s)) if s.cache is not None else s

    return jax.lax.cond((time >= START) & (time < START + len(ORDER)), impose, lambda s: s, state)


def measure(env, state, nxt, obs, actions):
    alive = state.pops["SC"].alive.astype(jnp.float32)
    n = jnp.maximum(alive.sum(), 1)
    return {"before": alive.sum(), "commands": (alive*actions["SC"][:, 16]).sum(),
            "B": (alive*obs["SC"][:, 9]).sum()/n, "D": (alive*obs["SC"][:, 15]).sum()/n}
