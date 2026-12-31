# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Autonomous scalar pole rule. Each row contains one cell's current readings."""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid


def evaluate(cell_type, obs, tf, rec, key, *, span, gain, lag, length=3.):
    contact_a, contact_b, a, _, c, d = obs.T
    source_key, marker_key = jax.random.split(key)
    contact = (contact_a - contact_b) / jnp.maximum(contact_a + contact_b, 1.e-6)
    drive = a - 1.9*c + 2.52*contact
    noise = (.28 + jnp.exp(-d)) * jax.random.normal(source_key, a.shape)
    young = jnp.exp(-d/length)
    active = sigmoid((.8 + gain*young)*drive + noise)
    initial_marker = sigmoid(2*jax.random.normal(marker_key, a.shape))
    marker = jnp.where(contact_a + contact_b > 0, active, initial_marker)
    # A young sheet can seed D before appreciable A accumulates. Later,
    # positive feedback from D itself maintains competence to polarize.
    competence = sigmoid(10*(d-.50))
    d_source = .001 + .48*sigmoid(6*(.55-a)) + .35*competence
    # A first packet can be amplified while local A is scarce. After A builds
    # up, continued contrast requires the D-supported source state.
    responsive = competence + (1-competence)*jnp.exp(-a/.4)
    permitted = .25 + .75*responsive
    source = .14 + (.02 + (.36+span*young*competence)*active - .14)*permitted
    opponent = source * (1-lag*young*competence)
    soluble = jnp.stack((source, jnp.zeros_like(a), opponent, d_source), axis=1)
    surface = jnp.stack((marker, 1-marker), axis=1)
    return dict(surf_prod=surface, surf_decay=jnp.ones_like(surface),
                sec_prod=soluble, sec_decay=jnp.zeros_like(soluble).at[:,3].set(1.), sec_release=jnp.ones_like(soluble))


def reserve(cell_type, obs, tf, rec, key, *, peak, threshold, contact_gain, shared):
    u,v,a,_,c,d = obs.T
    source_key,marker_key=jax.random.split(key)
    contact=(u-v)/jnp.maximum(u+v,1.e-6)
    young=jnp.exp(-d/4.)
    drive=a-1.9*c+(2.52+contact_gain*young)*contact
    active=sigmoid(.8*drive+(.28+jnp.exp(-d))*jax.random.normal(source_key,a.shape))
    marker=jnp.where(u+v>0,active,sigmoid(2*jax.random.normal(marker_key,a.shape)))
    competence=sigmoid(10*(d-.5))
    responsive=competence+(1-competence)*jnp.exp(-a/.4)
    q=.14+(.02+.36*active-.14)*(.25+.75*responsive)
    ds=.001+.48*sigmoid(6*(.55-a))+.35*competence
    # Store the extra synthesis behind a local export gate. A cell that
    # switches to the high-source state can immediately release its reserve.
    supply=q+peak*young*competence*active
    gate=.035+.965*sigmoid(12*(active-threshold))
    export=1-young*(1-gate)
    if shared:
        c_export=export
    else:
        c_export=jnp.ones_like(export)
    surface=jnp.stack((marker,1-marker),axis=1)
    soluble=jnp.stack((supply,0*a,supply,ds),axis=1)
    rates=jnp.stack((export,1+0*a,c_export,1+0*a),axis=1)
    return dict(surf_prod=surface,surf_decay=jnp.ones_like(surface),
                sec_prod=soluble,sec_decay=jnp.zeros_like(soluble).at[:,3].set(1.),sec_release=rates)


def recruit(cell_type, obs, tf, rec, key, *, start, close, strength, chemical=False, primer=0.):
    u,v,a,_,c,d = obs.T
    source_key,marker_key=jax.random.split(key)
    contact=(u-v)/jnp.maximum(u+v,1.e-6)
    recruitment=(d**3/(start**3+d**3))/(1+(d/close)**4)
    factor=1+strength*recruitment
    drive=(a-1.9*c)*((factor if chemical else 1.)+primer*jnp.exp(-d))+2.52*factor*contact
    active=sigmoid(.8*drive+(.28+jnp.exp(-d))*jax.random.normal(source_key,a.shape))
    marker=jnp.where(u+v>0,active,sigmoid(2*jax.random.normal(marker_key,a.shape)))
    competence=sigmoid(10*(d-.5))
    responsive=competence+(1-competence)*jnp.exp(-a/.4)
    q=.14+(.02+.36*factor*active-.14)*(.25+.75*responsive)
    ds=.001+.48*sigmoid(6*(.55-a))+.35*competence
    surface=jnp.stack((marker,1-marker),axis=1)
    sol=jnp.stack((q,0*a,q,ds),axis=1)
    return dict(surf_prod=surface,surf_decay=jnp.ones_like(surface),sec_prod=sol,
                sec_decay=jnp.zeros_like(sol).at[:,3].set(1.),sec_release=jnp.ones_like(sol))


def build(label):
    from functools import partial
    if label.startswith("prime") or label.startswith("both"):
        start,gain=map(float,label[4 if label.startswith("both") else 5:].split("_"))
        return partial(recruit,start=start,close=4.,strength=1.4,chemical=label.startswith("both"),primer=gain)
    if label.startswith("band"):
        start,close,strength=map(float,label[4:].split("_"))
        return partial(recruit,start=start,close=close,strength=strength)
    reserves={"store":(.6,.65,0,True), "contact":(.6,.65,5,True),
              "donor":(.6,.65,5,False), "contactonly":(.6,0.,5,True)}
    if label in reserves:
        peak,threshold,g,shared=reserves[label]
        return partial(reserve,peak=peak,threshold=threshold,contact_gain=g,shared=shared)
    settings = {
        "range": (.62, 0., 0.), "gain": (0., 2., 0.), "lag": (0., 0., .55),
        "rangegain": (.62, 2., 0.), "rangehold": (.62, 0., 0., 6.),
    }
    span, gain, lag, *scale = settings[label]
    return partial(evaluate, span=span, gain=gain, lag=lag, length=scale[0] if scale else 3.)
