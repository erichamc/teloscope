# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""End-to-end supply/release factorial, phase cuts and hourly deposit balance."""
import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS
from feedback_source_interaction import replace_response
from feedback_source_phase_context import SWITCH, confirm_fork, contrast, measures
from feedback_summary import estimate
from illustrated_rollouts import metrics

HEADS = ("supply_cut", "release_cut", "both_cut")
WINDOWS = {
    "native": ("native", 0, 256),
    "supply_cut": ("supply_cut", 0, 256),
    "release_cut": ("release_cut", 0, 256),
    "both_cut": ("both_cut", 0, 256),
    "early": ("both_cut", 0, SWITCH),
    "late": ("both_cut", SWITCH, 256),
}
DESIGN = dict(hours=256, tall_threshold=4.05, switch_hour=SWITCH,
              supply_controls=list(CHANNELS[:2]), release_control=CHANNELS[2],
              windows=WINDOWS, late_clock="Post-step h129–256; h128 is measured before the late cut.",
              mass="Mean across h129–256 of Q_A-Q_B = (N_A-N_B)(q_A+q_B)/2 + (q_A-q_B)(N_A+N_B)/2. N counts living growing cells before decisions; q is their actual mean deposit in that hour, set to zero for an empty population.")


def split_heads(index, action, obs, choose, live, key):
    # All three cuts use the same genuine mean-anchored, zero-broad-gradient
    # command difference as the mass study. Retain only the named head group.
    full = replace_response(1, action, obs, choose, live, key,log_odds=False, weak_gain=0.)
    group = jnp.asarray([index==0,index==0,index==1])
    channels = jnp.asarray(CHANNELS)
    return action.at[...,channels].set(jnp.where(group,full[...,channels],action[...,channels]))


def dose_response(index, action, obs, choose, live, key):
    """Use the earlier matched-context dose encoding for this separate fork."""
    active = (index == 0) | (index == 1)
    gain = jnp.where(index == 1, .25, 0.)
    return replace_response(jnp.where(active,1,-1),action,obs,choose,live,key,
                            log_odds=False,weak_gain=gain)


def same_traj(first, second):
    for k in ("before","prev","life","store","action","base_action","flux","pos","alive","reward","height"):
        np.testing.assert_array_equal(first[k],second[k])


def hourly_source(r):
    live = r["prev"][SWITCH:]
    n = live.sum(1)
    total = np.where(live,r["flux"][SWITCH:,:,0],0.).sum(1,dtype=float)
    q = np.divide(total,n,out=np.zeros_like(total),where=n>0)
    np.testing.assert_allclose(n*q,total,atol=1.e-12,rtol=0.)
    return n, q, total


def mass_balance(native, changed):
    n0, q0, total0 = hourly_source(native)
    n1, q1, total1 = hourly_source(changed)
    diff = total1-total0
    cells = (n1-n0)*(q1+q0)/2
    per_cell = (q1-q0)*(n1+n0)/2
    np.testing.assert_allclose(diff, cells+per_cell,rtol=0.,atol=2.e-12)
    return dict(native_population=float(n0.mean()),cut_population=float(n1.mean()),
                native_deposit=float(total0.mean()),cut_deposit=float(total1.mean()),
                native_per_cell=float(q0.mean()),cut_per_cell=float(q1.mean()),
                deposit_difference=float(diff.mean()),population_term=float(cells.mean()),
                per_cell_term=float(per_cell.mean()),max_accounting_error=float(np.abs(diff-cells-per_cell).max()))


WITHDRAWAL_HOURS = (1, 8, 32, 128)


def withdrawal_renewal(native, late_cut):
    """Count completed fates since the common pre-cut state at hour 128."""
    arms = {}
    for name, trace in (("native", native), ("late_cut", late_cut)):
        before = trace["prev"][SWITCH:].sum(axis=1, dtype=np.int64)
        after = trace["alive"][SWITCH:].sum(axis=1, dtype=np.int64)
        births = trace["births"][SWITCH:].astype(np.int64)
        deaths = trace["deaths"][SWITCH:].astype(np.int64)
        np.testing.assert_array_equal(after - before, births - deaths)
        np.testing.assert_array_equal(before[1:], after[:-1])
        np.testing.assert_array_equal(after - before[0], np.cumsum(births - deaths))
        arms[name] = {str(h): dict(births=int(births[:h].sum()), deaths=int(deaths[:h].sum()),
                                   living=int(after[h-1]), net_living=int(after[h-1] - before[0]))
                      for h in WITHDRAWAL_HOURS}
    initial_n = int(native["prev"][SWITCH].sum())
    np.testing.assert_equal(initial_n, late_cut["prev"][SWITCH].sum())
    deltas = {}
    for h in arms["native"]:
        a, b = arms["native"][h], arms["late_cut"][h]
        excess = {k: b[k] - a[k] for k in ("births", "deaths", "net_living")}
        assert excess["net_living"] == excess["births"] - excess["deaths"] == b["living"] - a["living"]
        deltas[h] = excess
    return dict(pre_cut_living=initial_n, arms=arms, late_cut_minus_native=deltas)


def summarize_withdrawal(rows, actor):
    tall = [r for r in rows if r[actor]["arms"]["native"]["at_switch"]]
    cohorts = {}
    for name, cohort in (("all", rows), ("already_tall_at_128", tall)):
        effects = {}
        for h in WITHDRAWAL_HOURS:
            values = [r[actor]["withdrawal_renewal"]["late_cut_minus_native"][str(h)] for r in cohort]
            effects[str(h)] = {k: estimate([v[k] for v in values]) if values else None
                               for k in ("births", "deaths", "net_living")}
        cohorts[name] = dict(n=len(cohort), seeds=[r["seed"] for r in cohort],
                             late_cut_minus_native=effects)
    return cohorts


def run(actors,seeds,rows,make_run,mass,quarter_broad=False,withdrawal=False):
    initial = {}
    for name, actor in actors.items():
        simulate = make_run(actor,action_intervention=split_heads,intervention_names=HEADS[:2])
        donor = make_run(actor,store_action_intervention=mass.intervene,intervention_names=mass.NAMES)
        dose = (make_run(actor,action_intervention=dose_response,intervention_names=("zero_broad","quarter_broad"))
                if quarter_broad else None)
        for seed,row in zip(seeds,rows):
            # Execute the phase arms through the actual existing mass hook.
            # Changing a compiled export can alter the rounding of an anchored
            # subtraction; later stochastic trajectories amplify differences.
            traces = {}
            for label,(arm,begin,end) in WINDOWS.items():
                if label in HEADS[:2]:
                    traces[label] = simulate(seed,arm,begin,end)
                else:
                    name_in_donor = "native" if arm == "native" else "source_cut"
                    traces[label] = donor(seed,name_in_donor,begin,end)
            native, full = traces["native"], traces["both_cut"]
            same_traj(native,simulate(seed,"native",0,256))
            if seed not in initial:
                initial[seed]={k:native[k][0].copy() for k in ("before","prev","life","age","store","obs")}
            for k,start in initial[seed].items():
                np.testing.assert_array_equal(start,native[k][0])
            confirm_fork(native,traces["late"],SWITCH)
            confirm_fork(full,traces["early"],SWITCH)
            # Verify each selected head against the full cut on the same state.
            # Newly evolved states after the first altered hour need not agree.
            t = 96
            acute = donor(seed,"source_cut",t,t+1)
            confirm_fork(native,acute,t)
            for label,channels in ((HEADS[0],CHANNELS[:2]),(HEADS[1],CHANNELS[2:])):
                fork = simulate(seed,label,t,t+1)
                confirm_fork(native,fork,t)
                expected = native["action"][t].copy()
                expected[:,channels] = acute["action"][t][:,channels]
                np.testing.assert_allclose(fork["action"][t][:,channels], expected[:,channels],atol=2.e-6,rtol=2.e-6)
                other = [i for i in range(14) if i not in channels]
                np.testing.assert_array_equal(fork["action"][t][:,other], expected[:,other])
            if dose is not None:
                traces["quarter_broad"] = dose(seed,"quarter_broad",0,256)
                confirm_fork(native,traces["quarter_broad"],0)
                pulse = dose(seed,"quarter_broad",t,t+1)
                confirm_fork(native,pulse,t)
                live = native["prev"][t]
                p,k,u = (pulse["action"][t,:,j] for j in CHANNELS)
                expected = mass.deposit(native["store"][t,:,0],p,k,u)
                np.testing.assert_allclose(pulse["flux"][t,live,0],np.asarray(expected)[live],
                                           rtol=2.e-6,atol=2.e-6)
            outcomes = {}
            for arm,r in traces.items():
                values = measures(r)
                values.update(metrics(r,0))
                outcomes[arm] = values
            row[name] = dict(arms=outcomes,
                             late_cut_minus_native=mass_balance(native,traces["late"]),
                             continuous_cut_minus_native=mass_balance(native,full))
            if withdrawal:
                row[name]["withdrawal_renewal"] = withdrawal_renewal(native, traces["late"])
        print(f"{name}: verified {len(rows)} phase and head-factorial sets",flush=True)


def summarize(actors,rows):
    report = {}
    for actor in actors:
        records = [{"seed":r["seed"],actor:r[actor]["arms"]} for r in rows]
        def v(arm,key):
            return np.array([r[actor][arm][key] for r in records],dtype=float)
        factorial={}
        for key in ("tall","height","score","births","deaths","final_cells"):
            native,supply,release,both=(v(a,key) for a in ("native",*HEADS))
            factorial[key]=dict(arms={a:estimate(v(a,key)) for a in ("native",*HEADS)},
                    supply_minus_native=estimate(supply-native),release_minus_native=estimate(release-native),
                    both_minus_native=estimate(both-native),supply_cut_minus_release_cut=estimate(supply-release),
                    supply_given_release_cut=estimate(both-release),release_given_supply_cut=estimate(both-supply),
                    interaction=estimate(both-supply-release+native))
        established=[r for r in records if r[actor]["native"]["at_switch"]]
        no_entry=[r for r in records if not r[actor]["early"]["early_entry"]]
        phase_keys=("early_entry","at_switch","early_fraction","late_fraction","late_hours","late_entry","at_end")
        phase={a:contrast(records,actor,("native",a),phase_keys) for a in ("early","late","both_cut")}
        phase["established"]=contrast(established,actor,("native","late"),
                                      ("late_hours","initial_late_run","dipped","regained_after_dip","at_end"))
        phase["restored"]=contrast(records,actor,("both_cut","early"),("late_fraction","late_hours","late_entry"))
        phase["restored_after_no_entry"]=contrast(no_entry,actor,("both_cut","early"),("late_fraction","late_entry"))
        balance={}
        for label in ("late_cut_minus_native","continuous_cut_minus_native"):
            balance[label]={k:estimate([r[actor][label][k] for r in rows])
                            for k in rows[0][actor][label]}
        report[actor] = dict(factorial=factorial,phase=phase,mass_balance=balance)
        if "withdrawal_renewal" in rows[0][actor]:
            report[actor]["withdrawal_renewal"] = summarize_withdrawal(rows, actor)
        if "quarter_broad" in records[0][actor]:
            endpoints=("tall","height","score","early_entry","late_hours","final_cells","births","deaths")
            report[actor]["broad_dose"] = {
                "quarter_minus_native":contrast(records,actor,("native","quarter_broad"),endpoints),
                "quarter_minus_zero":contrast(records,actor,("both_cut","quarter_broad"),endpoints),
            }
        if actor != "reference" and "reference" in actors:
            cross = {}
            for arm,key in (("supply_cut","tall"),("release_cut","tall"),("both_cut","tall"),
                            ("early","early_entry"),("late","late_hours")):
                def effect(row,name):
                    arms = row[name]["arms"]
                    return float(arms[arm][key])-float(arms["native"][key])
                cross[f"{arm}_{key}"] = estimate([effect(r,actor)-effect(r,"reference") for r in rows])
            report[actor]["difference_of_changes_vs_reference"] = cross
    return report

