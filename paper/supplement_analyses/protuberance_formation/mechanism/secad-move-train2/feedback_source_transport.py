# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Test conditional one-hour source flux and the next observation of a fixed neighbour."""
import json
import sys

import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS, paired_flux
from replay import HERE, build

NAMES = ("all_mean", "one_poor_weak")


def focal_slot(obs, live, mean):
    a = obs[0,:,0]
    mask = live & (a<mean) & (obs[0,:,4]<9.)
    ordered = jnp.sort(jnp.where(mask,a,jnp.inf))
    middle = ordered[jnp.maximum(0,(mask.sum()-1)//2)]
    return mask & (jnp.arange(len(a))==jnp.argmin(jnp.where(mask,jnp.abs(a-middle),jnp.inf)))


def intervene(index, action, obs, choose, live, key):
    a = obs[...,0]
    mean = (a*live).sum()/jnp.maximum(1,live.sum())
    select = (index==0) | ((index==1) & focal_slot(obs,live,mean))
    other = choose(obs.at[...,0].set(mean))
    ch = jnp.array(CHANNELS)
    return action.at[...,ch].set(jnp.where(select[...,None],other[...,ch],action[...,ch]))


def run(actor, first,last):
    from feedback_source_policy import actions
    from unittest.mock import patch
    if actor == "revised":
        with patch("policy.actions",actions):
            replay=build("symbolic",True,action_intervention=intervene,intervention_names=NAMES)
    else:
        replay=build(actor,True,action_intervention=intervene,intervention_names=NAMES)
    rows=[]
    for seed in range(first,last+1):
        base=replay(seed,"native",0,256)
        cf=replay(seed,"all_mean",96,97)
        np.testing.assert_array_equal(base["before"][:97],cf["before"][:97])
        data=dict(seed=seed,matched=paired_flux(base,cf,96))
        if actor=="reference":
            t=48
            perturb=replay(seed,"one_poor_weak",t,t+1)
            np.testing.assert_array_equal(base["before"][:t+1],perturb["before"][:t+1])
            np.testing.assert_allclose(base["before"][t+1],perturb["before"][t+1],atol=1.e-6)
            np.testing.assert_array_equal(base["prev"][t+1],perturb["prev"][t+1])
            mask=np.any(base["action"][t]!=perturb["action"][t],axis=1)
            assert mask.sum()<=1
            if mask.any():
                i=np.flatnonzero(mask)[0]
                delta_q=perturb["flux"][t,i,0]-base["flux"][t,i,0]
                # Neighbour at the next observation follows the identities that were
                # already alive at intervention, excluding newborns and the focal cell.
                v=base["prev"][t+1] & base["prev"][t] & (base["life"][t+1]==base["life"][t])
                v[i]=False
                # The source is deposited at its moved position in this transition.
                # When focal dies here, its post-lifecycle location is not a physical
                # position for a deposition kernel. Exclude those from spatial ratios.
                if v.any() and base["prev"][t+1,i] and base["life"][t+1,i]==base["life"][t,i]:
                    pos=base["before"][t+1]
                    d=pos-pos[i]
                    d[:,1]=(d[:,1]+5.)%10.-5.
                    dist=np.linalg.norm(d,axis=1)
                    j=np.argmin(np.where(v,dist,np.inf))
                    delta=perturb["obs"][t+1,:,0]-base["obs"][t+1,:,0]
                    far=v & (dist>1.25)
                    data["neighbor"]=dict(id=int(base["life"][t,i]), neighbour_id=int(base["life"][t+1,j]),
                        delta_q=float(delta_q),delta_neighbor=float(delta[j]), distance=float(dist[j]),
                        delta_focal=float(delta[i]),far_abs=float(np.abs(delta[far]).mean()) if far.any() else None,
                        focal_a=float(base["obs"][t,i,0]),focal_dot=float(base["obs"][t,i,4]))
        rows.append(data)
    (HERE/f"feedback_source_confirm_transport_{actor}.json").write_text(json.dumps(rows,indent=1)+"\n")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
