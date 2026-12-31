# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Two-signal extension policy with 40 chemical response terms at each stage.

The JSON table contains fixed effective susceptibilities derived algebraically.
A cell receives two concentrations, two gradient lengths, the gradients' dot
product and their signed cross product. It receives no time, tissue geometry
or checkpoint. Each call represents one native hour.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

TABLE=Path(__file__).with_name("extension_coefficients.json")
_record=json.loads(TABLE.read_text())
assert _record["format"]=="protuberance-formation-angular-cell-40-v1"

def _metric(values):
    n=int((np.sqrt(1+8*len(values))-1)/2)
    upper=np.triu_indices(n)
    q=np.empty((n,n),np.float32)
    q[upper]=values
    q[upper[::-1]]=values
    return q

C={k:jnp.asarray(_metric(v) if k in ("q1","q2") else v,dtype=jnp.float32)
   for k,v in _record["coefficients"].items()}

def normalize(x,metric):
    norm2=jnp.maximum(0.,jnp.sum((x@metric)*x,axis=1,keepdims=True))
    return x*jax.lax.rsqrt(norm2+1.e-6)

def potentials(obs):
    """Six biochemical log odds, one mortality log odds and two steering gains."""
    one=jnp.ones((len(obs),1),dtype=obs.dtype)
    u=normalize(jnp.column_stack((obs,one)),C["q1"])
    h=jnp.tanh(u@C["linear1"]+C["offset1"])
    v=normalize(jnp.column_stack((u,one,h)),C["q2"])
    k=jnp.tanh(v@C["linear2"]+C["offset2"])
    return v@C["transfer"]+C["out_offset"]+k@C["readout"]

def death_log_odds(obs,ordinary=None,axial=False):
    """Angle-sensitive survival that treats mirror-image neighborhoods alike."""
    if axial:
        # Retain the signed component of the short gradient on the broad axis.
        # At zero broad slope its direction is undefined; retain the true short slope.
        broad=obs[:,3]
        along=obs[:,4]/jnp.maximum(broad,1e-8)
        projected=obs.at[:,2].set(jnp.where(broad>1e-8,abs(along),obs[:,2])).at[:,5].set(0.)
        return potentials(projected)[:,6]
    if ordinary is None:
        ordinary=potentials(obs)
    reflected=potentials(obs.at[:,5].multiply(-1.))
    return .5*(ordinary[:,6]+reflected[:,6])

def movement(obs,gains,key):
    """Sum both gradient drives with cue-scaled noise in the stronger cue's frame."""
    g,b,m,c=obs[:,2:].T
    dominant=jnp.maximum(g,b)
    divisor=jnp.where(dominant>0.,dominant,1.)
    x=jnp.column_stack((jnp.where(g>=b,g,m/divisor),jnp.where(g>=b,m/divisor,b)))
    y=jnp.column_stack((jnp.where(g>=b,0.,-c/divisor),jnp.where(g>=b,c/divisor,0.)))
    full_plane=jnp.max(abs(y),axis=1)>8.*jnp.finfo(jnp.float32).eps*jnp.max(abs(x),axis=1)
    y=jnp.where(full_plane[:,None],y,0.)
    mean=jnp.column_stack(((gains*x).sum(1),(gains*y).sum(1)))
    sx,sy=x*C["motor_sd"],y*C["motor_sd"]
    longitudinal=jnp.linalg.norm(sx,axis=1)
    unit=sx/jnp.where(longitudinal>0,longitudinal,1.)[:,None]
    shared=(sy*unit).sum(1)
    transverse=jnp.linalg.norm(sy-shared[:,None]*unit,axis=1)
    z=jax.random.normal(key,mean.shape)
    raw=mean+jnp.column_stack((longitudinal*z[:,0],shared*z[:,0]+transverse*z[:,1]))
    return raw/(1.+jnp.linalg.norm(raw,axis=1,keepdims=True)/.1)

def _actions(obs,key,cell_type,axial):
    if cell_type=="Base":
        return jnp.broadcast_to(jnp.array([1.,1.,.36,.72,.5,.5,.5,.5]),(len(obs),8))
    if cell_type!="A":
        raise ValueError(f"Unknown cell type {cell_type}")
    kr,km,kl=jax.random.split(key,7)[:3]
    birth_key=jax.random.split(key)[0]
    death_key=jax.random.split(kl)[1]
    scores=potentials(obs)
    noise=jax.random.normal(kr,(len(obs),10))[:,4:10]
    rates=jax.nn.sigmoid(scores[:,:6]+C["rate_sd"]*noise)
    divide=jax.random.bernoulli(birth_key,.8,(len(obs),))
    die=jax.random.bernoulli(death_key,jax.nn.sigmoid(death_log_odds(obs,scores,axial))[:,None])[:,0]
    motor=movement(obs,scores[:,7:9],km)
    return jnp.column_stack((jnp.ones((len(obs),4)),rates,divide,die,motor))

def actions(obs,key,cell_type):
    """Full mirror-symmetric dependence on both gradient strengths and their angle."""
    return _actions(obs,key,cell_type,False)

def axial_actions(obs,key,cell_type):
    """Mechanistic restriction using only the short slope along the broad axis for fate."""
    return _actions(obs,key,cell_type,True)
