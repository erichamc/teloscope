# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Discriminate broad-field geometry classes and proportional gain loss.

The gate uses a published, local, preintervention chemistry classifier and is
re-evaluated every hour. A 50% loss of absolute D and its gradient together
tests whether their ratio alone suffices. Compare against independent forks
with scalar or vector loss in either class. All other actions are untouched.
"""
import json

import jax.numpy as jnp
import numpy as np

from feedback_fate import score
from replay import HERE, build

ARMS = ("scalar_weak", "scalar_strong", "gradient_weak", "gradient_strong", "proportional")


def change(index, actions, obs, choose, live, key):
    a, d, ga, gd, dot, cross = jnp.moveaxis(obs, -1, 0)
    gain = 32. / (5. + d) * d**4 / (10.**4 + d**4)
    weak = gain * dot < jnp.sqrt(10.) * gd
    scalar = ((index == 0) & weak) | ((index == 1) & ~weak) | (index == 4)
    slope = ((index == 2) & weak) | ((index == 3) & ~weak) | (index == 4)
    obs = obs.at[...,1].multiply(jnp.where(scalar, .5, 1))
    obs = obs.at[...,3:6].multiply(jnp.where(slope, .5, 1)[...,None])
    altered = choose(obs)[...,11]
    return actions.at[...,11].set(jnp.where(scalar | slope, altered, actions[...,11]))


def main():
    run = build("reference", True, action_intervention=change, intervention_names=ARMS)
    reference = json.loads((HERE / "feedback_fate.json").read_text())
    output = {}
    for seed in range(1504,1536):
        row={}
        for name in ("native", *ARMS):
            tr = run(seed, name, 24, 256)
            row[name] = score(tr)
            if name == "native":
                assert row[name] == reference[str(seed)][name]
                native = tr
                continue
            for field in ("action", "before", "death", "life", "prev"):
                np.testing.assert_array_equal(native[field][:24],tr[field][:24])
            np.testing.assert_array_equal(native["action"][24,:,:11],tr["action"][24,:,:11])
            np.testing.assert_array_equal(native["action"][24,:,12:],tr["action"][24,:,12:])
        output[seed] = row
        (HERE/"feedback_fate_selective.json").write_text(json.dumps(output, indent=1)+"\n")
        print(seed, {k:round(v["mean_reward"],3) for k,v in row.items()}, flush=True)


if __name__=="__main__":
    main()
