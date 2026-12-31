# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Separate immediate fate sensitivity from feedback through changed tissue states.

On each trajectory evaluate unaltered, scalar-halved and gradient-halved death
decisions with the same hourly random keys, reading the actual local observations
of that trajectory. Only the designated arm feeds its decision into the simulator.
"""
import json

import jax.numpy as jnp
import numpy as np

from replay import HERE, build


def probe(obs, choose):
    d = choose(obs.at[...,1].multiply(.5))[...,11]
    g = choose(obs.at[...,3:6].multiply(.5))[...,11]
    return jnp.stack((choose(obs)[...,11],d,g),axis=-1)


def summarize(r, decision_index):
    out=[]
    for t in range(96,112):
        live=r["prev"][t]
        bits = r["probe"][t]>.5
        np.testing.assert_array_equal(live & bits[:,decision_index],r["death"][t])
        a,d,ga,gd,dot,cross = r["obs"][t].T
        h=32./(5.+d)*d**4/(10.**4+d**4)
        weak = h*dot < np.sqrt(10.)*gd
        counts={}
        for k,group in (("weak",live&weak),("strong",live&~weak)):
            counts[k] = dict(
                cells=int(group.sum()), choices=bits[group].sum(0).tolist(),
                total_field=r["obs"][t,group].sum(0,dtype=float).tolist())
        out.append(dict(t=t, classes=counts, births=int(r["births"][t])))
    return out


def founders(native, changed, decision_index):
    # Cohort identities coincide at the fork. Subsequent births can be
    # assigned the same integer in both runs even with different parents.
    original=native["life"][96,native["prev"][96]]
    out=[]
    for t in range(96,112):
        rows={}
        for label,r,other in (("native",native,changed),("changed",changed,native)):
            ids=r["life"][t]
            live=r["prev"][t]
            initial=live & np.isin(ids,original)
            shared=initial & np.isin(ids,other["life"][t,other["prev"][t]])
            parts={"shared":shared,"exclusive":initial & ~shared,"new":live & ~initial}
            rows[label]={}
            for group, mask in parts.items():
                b=r["probe"][t,mask]>.5
                rows[label][group]=[int(mask.sum()),int(b[:,0].sum()),int(b[:,decision_index].sum())]
        assert rows["native"]["shared"][0]==rows["changed"]["shared"][0]
        out.append(rows)
    return out


def main():
    episode = build("reference", True, concentration_challenge=True, fate_probe=probe)
    output={}
    cohort_output={}
    reference=json.loads((HERE/"feedback_fate.json").read_text())
    for seed in range(1504,1536):
        row={}
        cohort_output[seed]={}
        for k, (name, index) in enumerate((("native",0),("halve_D_fate",1),("halve_grad_D",2))):
            r=episode(seed,name,96,112)
            label=("native","pulse_scalar","pulse_gradient")[k]
            expected=reference[str(seed)][label]
            np.testing.assert_allclose(r["reward"].mean(dtype=float),expected["mean_reward"],rtol=1e-7)
            row[label]=summarize(r,index)
            if k == 0:
                native = r
            else:
                cohort_output[seed][label]=founders(native,r,index)
        output[seed]=row
        (HERE/"feedback_fate_paths.json").write_text(json.dumps(output,separators=(",",":"))+"\n")
        (HERE/"feedback_fate_cohorts.json").write_text(json.dumps(cohort_output,separators=(",",":"))+"\n")
        print(seed, flush=True)

if __name__=="__main__":
    main()
