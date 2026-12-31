# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Finite-source challenge to the Guo et al. (2014) Meinhardt branching subsystem.

Run from any directory with NumPy and SciPy. Writes feedback_meinhardt.json beside
this script. All units below belong to the comparator, except the release ratio.
"""
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.linalg import expm, solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
C, MU, NU = .002, .16, .04
RHO_A, RHO_H = .03, .0001
DA, DH = .02, .26
DX, N_SITES, DURATION = .3, 32, 128
REPLICATES, SEED = 256, 818171
STATES = {"mature_stalk": (.60, 1.), "near_onset": (.35, .27), "tip_window": (.35, .24)}
THRESHOLDS = (.05, .10, .20)


def equilibrium(s, y):
    """Use the unique positive equilibrium for the simulated S,Y states."""
    cs, qa, qh = C*s, RHO_A*y, RHO_H*y
    roots = np.roots([MU*cs, -cs*(NU+qa), MU*qh, -qa*qh])
    positive = [r.real for r in roots if abs(r.imag) < 1.e-10 and r.real > 0.]
    if len(positive) != 1:
        raise ValueError(f"S={s}, Y={y} has {len(positive)} positive roots")
    a = positive[0]
    h = (cs*a**2 + qh)/NU
    np.testing.assert_allclose(cs*a*a/h - MU*a + qa, 0., atol=1.e-13)
    return a, h


def linear_modes(s, y, gain):
    """Exact linear propagation per unit interval with unit-mean source activity."""
    a, h = equilibrium(s, y)
    cs, qa = C*s, RHO_A*y
    jac = np.array([[2*cs*a/h - MU - gain*qa/a, -cs*a*a/h**2], [2*cs*a,-NU]])
    # Test the source-response sign and the whole Jacobian against the nonlinear RHS.
    def rhs(x, z):
        return np.array([cs*x*x/z - MU*x + qa/(1+gain*(x/a-1)), cs*x*x - NU*z + RHO_H*y])
    derivative = np.column_stack(((rhs(a*1.000001,h)-rhs(a*.999999,h))/(2.e-6*a),
                                  (rhs(a,h*1.000001)-rhs(a,h*.999999))/(2.e-6*h)))
    np.testing.assert_allclose(derivative,jac,rtol=2.e-8,atol=1.e-11)
    k2 = (2/DX*np.sin(np.arange(N_SITES)*np.pi/(2*N_SITES)))**2
    matrices = jac - k2[:,None,None]*np.diag([DA,DH])
    rates = np.linalg.eigvals(matrices).real.max(axis=1)
    stable = rates.max() < 0.
    variances = []
    if stable:
        # Orthonormal DCT preserves the identity covariance of independent sites.
        for j in matrices:
            augmented = np.zeros((3,3))
            augmented[:2,:2], augmented[0,2] = j, qa
            step = expm(augmented)
            u, b = step[:2,:2], step[:2,2]
            sigma = solve_discrete_lyapunov(u, np.outer(b,b))
            np.testing.assert_allclose(sigma-u@sigma@u.T, np.outer(b,b), atol=1.e-12)
            variances.append(sigma[0,0])
    mode = int(1+np.argmax(rates[1:]))
    return dict(a_star=a, h_star=h, uniform_rate=rates[0], fastest_spatial_mode=mode,
                fastest_spatial_rate=rates[mode], two_edge_rate=rates[2],
                stationary_spatial_rms_over_a_per_unit_source_sd=(
                    (sum(variances[1:])/N_SITES)**.5/a if stable else None),
                stationary_mode2_rms_over_a_per_unit_source_sd=(
                    (2*variances[2]/N_SITES)**.5/a if stable else None))


def lap(field):
    """Second difference on the cell-centred strip with reflecting ends."""
    out = -2*field
    out[...,1:] += field[...,:-1]
    out[...,:-1] += field[...,1:]
    out[...,0] += field[...,0]
    out[...,-1] += field[...,-1]
    return out/DX**2


def simulate(s, y, gain, sources, initial_mode, dt=.125, count=REPLICATES, seed=SEED,
             budget_match=False, reporter=False, observe=None):
    """Source gates are constant for one model time unit, independent across sites/time."""
    assert abs(round(1/dt)*dt-1) < 1.e-12 and dt*DH/DX**2 < .5
    a0, h0 = equilibrium(s,y)
    x = (np.arange(N_SITES)+.5)/N_SITES
    shape = np.cos(2*np.pi*x)
    np.testing.assert_allclose(lap(shape), -(2*np.sin(np.pi/N_SITES)/DX)**2*shape, atol=2.e-13)
    a = np.broadcast_to(a0*(1+initial_mode*shape),(count,N_SITES)).copy()
    h = np.full_like(a,h0)
    peak_abs = np.zeros(count)
    source_sum = np.zeros(count)
    max_budget_error = 0.
    rng = np.random.default_rng(seed)
    if reporter:
        # Guo's local Y switch. A passive receiver does not alter frozen S,Y.
        # At A=0 the middle root separates return to zero from lasting commitment.
        d, e, f = .008, .1, 10.
        switch = (1-np.sqrt(1-4*e**2*f))/(2*e*f)
        roots = np.roots([-e*f,1+d*a0*f,-e,d*a0])
        low = min(r.real for r in roots if abs(r.imag)<1.e-10 and r.real>=0.)
        assert low < switch
        receiver = np.full_like(a,low)
        report = {}
    if observe is not None:
        observe(0, a, h, receiver if reporter else None, None)
    end = 2*DURATION if reporter else DURATION
    for epoch in range(end):
        if sources is None or epoch >= DURATION:
            gates = np.ones_like(a)
        else:
            gates = 2*rng.binomial(sources,.5,size=a.shape)/sources
        for _ in range(round(1/dt)):
            activity = gates/(1+gain*(a/a0-1))
            if budget_match:
                total = activity.sum(axis=1)
                scale = np.divide(gates.sum(axis=1),total,out=np.ones_like(total),where=total>0)
                activity *= scale[:,None]
                max_budget_error = max(max_budget_error,float(np.abs(activity.sum(1)-gates.sum(1)).max()))
            reaction = C*s*a*a
            da = reaction/h - MU*a + RHO_A*y*activity + DA*lap(a)
            dh = reaction - NU*h + RHO_H*y + DH*lap(h)
            if reporter:
                receiver += dt*(d*a - e*receiver + receiver**2/(1+f*receiver**2))
            a += dt*da
            h += dt*dh
            source_sum += dt*activity.mean(1)
        if observe is not None:
            observe(epoch+1, a, h, receiver if reporter else None, gates)
        signed = 2*((a/a0-1)*shape).mean(1)
        peak_abs = np.maximum(peak_abs,np.abs(signed))
        if reporter and epoch+1 in (DURATION,2*DURATION):
            switched = receiver>switch
            report[str(epoch+1)] = dict(any_switched=switched.any(1), switched_per_strip=switched.sum(1),
                                         patterned=np.abs(signed)>=.10, receiver_mean=receiver.mean(1))
    if reporter:
        assert np.all(report[str(2*DURATION)]['switched_per_strip']>=report[str(DURATION)]['switched_per_strip'])
        return report
    assert np.isfinite(a).all() and a.min() > 0. and h.min() > 0.
    coeff = np.sqrt(2/N_SITES)*dct(a/a0-1, norm="ortho",axis=-1)
    np.testing.assert_allclose(coeff[:,2],signed,atol=1.e-13)
    return dict(signed=signed, peak_abs=peak_abs, dominant=np.abs(coeff[:,1:]).argmax(1)+1,
                source=source_sum/DURATION, spatial_rms=(a/a0).std(1), max_budget_error=max_budget_error)


def summaries(raw):
    rows = {}
    for arm, rec in raw.items():
        signed, peak = rec['signed'], rec['peak_abs']
        rows[arm] = dict(n=len(signed), signed_mode2_mean=signed.mean(),
                         signed_mode2_quantiles=np.quantile(signed,[.1,.5,.9]).tolist(),
                         spatial_rms_mean=rec['spatial_rms'].mean(),
                         rms_across_sites_and_replicates=np.mean(rec['spatial_rms']**2)**.5,
                         mean_source_over_nominal=rec['source'].mean(),
                         max_budget_error=rec['max_budget_error'], events={})
        for threshold in THRESHOLDS:
            events = {"mode2_ever_either_phase":peak>=threshold,
                      "mode2_final_either_phase":np.abs(signed)>=threshold,
                      "mode2_final_two_edges_dominant":(signed>=threshold)&(rec['dominant']==2)}
            for name, flags in events.items():
                key = f'{name}_{threshold:.2f}'
                r = dict(count=int(flags.sum()))
                if arm != 'published':
                    base = raw['published']
                    if name == 'mode2_ever_either_phase':
                        base_flags = base['peak_abs']>=threshold
                    elif name == 'mode2_final_either_phase':
                        base_flags = np.abs(base['signed'])>=threshold
                    else:
                        base_flags = (base['signed']>=threshold)&(base['dominant']==2)
                    r.update(gained=int(np.sum(flags & ~base_flags)),lost=int(np.sum(~flags & base_flags)))
                rows[arm]['events'][key]=r
    return rows


def analyze():
    evidence = json.loads((HERE/'evidence/final/reference-source.json').read_text())
    q0,q2 = [np.mean([r[k][0] for r in evidence]) for k in ('baseline','boosted')]
    gain = q0/q2-1
    out = dict(parameters=dict(c=C,mu=MU,nu=NU,rho_a=RHO_A,rho_h=RHO_H,da=DA,dh=DH,
                               dx=DX,sites=N_SITES,epoch=1,duration=DURATION,dt=.125,replicates=REPLICATES,
                               random_seed=SEED,measured_q0=q0,measured_q2=q2,mapped_gain=gain),
               regimes={}, gain_scan={}, validation={})
    for state, (s,y) in STATES.items():
        rec = dict(s=s,y=y,linear={},challenges={})
        out['regimes'][state]=rec
        for key, g in [('published',0),('half_gain',gain/2),('full_gain',gain)]:
            rec['linear'][key] = linear_modes(s,y,g)
        init = .02 if state == 'tip_window' else 0.
        for n in (None,1,4,16,64):
            count = REPLICATES if n is not None else 1
            arms = dict(published=(0,False), full_gain=(gain,False))
            if n in (None,4):
                arms['half_gain']=(gain/2,False)
            if n == 4:
                arms['full_gain_fixed_total']=(gain,True)
            raw = {k:simulate(s,y,g,n,init,count=count,budget_match=match) for k,(g,match) in arms.items()}
            rec['challenges'][str(n)]=dict(initial_amplitude=init,summary=summaries(raw))
        print(state, flush=True)
    # Nonlinear fate relay and noise withdrawal. Background chemistry stays frozen
    # as in the two-field assay; a receiver at every site reads its experienced A(t).
    out['passive_receiver']={}
    for state in ('near_onset','tip_window'):
        s,y=STATES[state]
        summaries_by_n={}
        for n in (None,1,4,16,64):
            arms={'published':(0,False),'full_gain':(gain,False)}
            if n==4:
                arms['full_gain_fixed_total']=(gain,True)
            records={k:simulate(s,y,g,n,.02 if state=='tip_window' else 0.,
                                count=REPLICATES if n is not None else 1,
                                budget_match=match,reporter=True) for k,(g,match) in arms.items()}
            summaries_by_n[str(n)]={}
            for k,record in records.items():
                by_time={}
                for t,rec in record.items():
                    flags, base=rec['any_switched'],records['published'][t]['any_switched']
                    by_time[t]=dict(n=len(flags), strips_with_committed_site=int(flags.sum()),
                                    mean_committed_sites=rec['switched_per_strip'].mean(),
                                    strips_with_mode2_above_tenth=int(rec['patterned'].sum()),
                                    switched_gained_vs_published=int(np.sum(flags & ~base)),
                                    switched_lost_vs_published=int(np.sum(~flags & base)))
                summaries_by_n[str(n)][k]=by_time
        out['passive_receiver'][state]=summaries_by_n
    for y in np.linspace(.23,.30,15):
        out['gain_scan'][f'{y:.3f}']={k:linear_modes(.35,y,g)['two_edge_rate']
                                       for k,g in [('published',0),('half_gain',gain/2),('full_gain',gain)]}
    # Convergence on matched noise, including the largest excursions.
    for state,(s,y) in STATES.items():
        checks={}
        for k,g in [('published',0),('full_gain',gain)]:
            args=dict(s=s,y=y,gain=g,sources=4,initial_mode=.02 if state=='tip_window' else 0.,count=32)
            coarse, fine, finer = [simulate(**args,dt=dt) for dt in (.125,.0625,.03125)]
            checks[k] = dict(coarse_vs_fine_mean_abs_mode2=float(np.abs(coarse['signed']-fine['signed']).mean()),
                             fine_vs_finer_mean_abs_mode2=float(np.abs(fine['signed']-finer['signed']).mean()),
                             coarse_vs_fine_mean_abs_rms=float(np.abs(coarse['spatial_rms']-fine['spatial_rms']).mean()))
        out['validation'][state]=checks
    # Repeat the headline commitment count with two integration refinements.
    out['validation']['near_onset_commitment_convergence']={}
    for k,g in [('published',0),('full_gain',gain)]:
        out['validation']['near_onset_commitment_convergence'][k]={}
        for dt in (.125,.0625,.03125):
            rec=simulate(*STATES['near_onset'],gain=g,sources=4,initial_mode=0.,
                         dt=dt,reporter=True)
            out['validation']['near_onset_commitment_convergence'][k][str(dt)]={
                t:int(r['any_switched'].sum()) for t,r in rec.items()}
    return out


if __name__=='__main__':
    (HERE/'feedback_meinhardt.json').write_text(json.dumps(analyze(),indent=2,allow_nan=False)+'\n')
