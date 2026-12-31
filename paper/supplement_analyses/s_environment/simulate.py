# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Fixed-policy, one-hour demonstrations of BioMAREnv's default well-mixed step."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import json
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from biomarl.config.schemas import AgentTypeCfg, ExperimentCfg, ExogenousCfg, RewardsCfg, WorldCfg
import biomarl
from biomarl.utils.validate import validate_experiment
from biomarl.envs.adapter import marl_env
from biomarl.envs.adapter.marl_env import BioMAREnv

HERE = Path(__file__).resolve().parent
FEATURE = "field:c1"


def cell(name, start, cap, features=(), actions=None, perturbations=None, secreted=()):
    return AgentTypeCfg(name=name, max_agents=cap, min_initial=start[0], max_initial=start[1],
                        physics={"stationary": True, "vmax": 0.},
                        contact={"radius": 0., "neighbor_limit": 1},
                        biochem={"tf_dim": 2, "secreted": list(secreted)},
                        observables={"features": list(features)}, actions=actions or {},
                        perturbations=perturbations or {})


def environment(types, fields=None, cue=False):
    functions = [{"name": "time_signal", "output_field": "cue", "mode": "set",
                  "params": {"mode": "sine", "base": .5, "amp": .4, "period": 12}}] if cue else []
    cfg = ExperimentCfg(world=WorldCfg(dim=0, size=[1.], grid=[1], fields=fields or {}),
                        types={t.name: t for t in types}, rewards=RewardsCfg(),
                        exogenous=ExogenousCfg(functions=functions))
    env = BioMAREnv(validate_experiment(cfg))
    assert env.step_duration == 1 and not env._field_substeps_configured
    return env


def fixed_actions(env, **heads):
    result = {}
    for t, static in env.type_static.items():
        result[t] = jnp.asarray(np.concatenate(
            [np.full((static.N, n), heads.get(k, 0.)) for k, n in static.action_dims.items()], axis=1),
            dtype=jnp.float16)
    return result


def initial(env, seed):
    return env.reset(jax.random.PRNGKey(seed))[1]


def series(env, state, actions, steps, measure):
    advance = jax.jit(env.step_core)
    values = [measure(state)]
    for _ in range(steps):
        state = advance(state, actions)
        values.append(measure(state))
    return np.array(values)


def fields_demo():
    rates = [0., .1, .4]
    fields = {f"reservoir{i}": {"init": "one", "decay": r} for i, r in enumerate(rates)}
    fields["cue"] = {"init": "zero"}
    c = cell("A", (1, 1), 8, ["field:cue"], {"proliferation": True})
    env = environment([c], fields, cue=True)
    idx = {k:i for i,k in enumerate(env.world_static.field_names)}
    read = lambda state: np.r_[np.asarray(state.fields), int(state.pops["A"].alive_count)]
    stationary, dividing = [series(env, initial(env, 0), fixed_actions(env, p_birth=b), 24, read)
                            for b in (0, 1)]
    np.testing.assert_allclose(stationary[:, :-1], dividing[:, :-1])
    assert tuple(dividing[[0,-1],-1]) == (1, 8)
    time = np.arange(25)
    np.testing.assert_allclose(stationary[:, idx["cue"]], .5+.4*np.sin(2*np.pi*time/12), atol=2e-6)
    for i, rate in enumerate(rates):
        np.testing.assert_allclose(stationary[:, idx[f"reservoir{i}"]], np.exp(-rate*time), atol=2e-6)
    return {"rates": rates, "levels": stationary[:,[idx[f"reservoir{i}"] for i in range(3)]].T.tolist(),
            "cue": stationary[:, idx["cue"]].tolist(), "dividing_counts": dividing[:,-1].tolist()}


def population():
    a = cell("A", (1,4), 12, [FEATURE], {"proliferation": {"enabled": True, "min_division_time": 2}})
    b = cell("B", (5,8), 18, ["field:cue"], {"proliferation": {"enabled": True, "min_division_time": 4},
                                            "death": True})
    env = environment([a,b], {"c1": {}, "cue": {}}, cue=True)
    def counts(state):
        return jnp.stack([state.pops[t].alive_count for t in ("A","B")])
    keys = jax.random.split(jax.random.PRNGKey(1), 256)
    starts = np.asarray(jax.jit(jax.vmap(lambda k: counts(env.reset(k)[1])))(keys))
    growth = series(env, initial(env, 1), fixed_actions(env, p_birth=1), 20, counts)
    np.testing.assert_array_equal(growth[-1], [a.max_agents,b.max_agents])
    return {"type_settings": [asdict(t) for t in (a,b)], "resets": starts.T.tolist(),
            "growth": growth.T.tolist()}


def pulses():
    result = []
    for delta,interval in [(3,3),(-2,2)]:
        pulse = {"enabled": True, "delta": {"min": delta, "max": delta},
                 "interval_steps": {"min": interval, "max": interval},
                 "clamp_after": {"min_alive": 2, "max_alive": 11}}
        env = environment([cell("A",(5,5),16,perturbations={"transient_population_pulse":pulse})])
        values = series(env, initial(env, 2), fixed_actions(env), 14, lambda s: int(s.pops["A"].alive_count))
        assert values[-1] == (11 if delta>0 else 2)
        result.append({"pulse": pulse,"counts":values.tolist()})
    return result


def obs_mutation(mode, scale, timing="initialized", prob=1.):
    return {"mutations": {"observations": {"mode":mode,"timing":timing,
            "per_step_prob":1., "per_agent_prob":prob, "feature_scales":{FEATURE:scale}}}}


def mutants():
    fields = {"c1":{"init":"one"}}
    curves = {}
    for label, mode, scale in [("Intact","scale",1.), ("Blind","scale",0.),
                               ("Gaussian","gaussian",1.), ("Lognormal","lognormal",1.)]:
        env = environment([cell("A",(1,1),1,[FEATURE],
                                  perturbations={} if label=="Intact" else obs_mutation(mode,scale))], fields)
        state = initial(env, 3)
        if label != "Intact":
            assert bool(state.pops["A"].mutation.obs_mask[0,0])
        curves[label] = [float(env._observe_pack(state.replace(fields=jnp.array([x],dtype=state.fields.dtype),
                                                               cache=None))["A"][0,0])
                         for x in np.linspace(0,2,9)]
    # A single marked clone; only the founder is eligible to acquire a mutation.
    founder = cell("A",(1,1),4,[FEATURE], {"proliferation":True}, obs_mutation("scale",.5))
    env = environment([founder], fields)
    state = initial(env, 4)
    tree = []
    for time in range(3):
        p = state.pops["A"]
        live = np.asarray(p.alive).astype(bool)
        assert np.asarray(p.mutation.obs_mask)[live].all()
        assert (np.asarray(p.mutation.obs_val)[live] == -.5).all()
        assert len(np.unique(np.asarray(p.clone_id)[live])) == 1
        tree.append({"life":np.asarray(p.life_id)[live].tolist(),
                     "parent":np.asarray(p.parent_id)[live].tolist()})
        if time < 2:
            state = env.step_core(state, fixed_actions(env,p_birth=1))
    assert [len(row["life"]) for row in tree] == [1,2,4]
    cohort = cell("A",(16,16),16,[FEATURE], perturbations=obs_mutation("scale",0.,"during",.1))
    env = environment([cohort], fields)
    actions = fixed_actions(env)
    def one_world(key):
        state = env.reset(key)[1]
        def advance(state, _):
            after = env.step_core(state, actions)
            return after, jnp.mean(after.pops["A"].mutation.obs_mask[:,0])
        return jax.lax.scan(advance, state, None, length=24)[1]
    fractions = jax.jit(jax.vmap(one_world))(jax.random.split(jax.random.PRNGKey(5),32))
    return {"true":np.linspace(0,2,9).tolist(),"sensed":curves,"tree":tree,
            "fractions":np.pad(np.asarray(fractions),((0,0),(1,0))).tolist(),"per_cell_probability":.1}


def trace():
    producer = cell("A",(1,1),2,[FEATURE], {"proliferation":{"enabled":True,"min_division_time":1.},
                    "secreted_prod_channels":["c1"], "secreted_release_channels":["c1"]}, secreted=["c1"])
    env = environment([producer], {"c1":{"init":"zero","decay":.2}})
    state = initial(env, 6)
    # Synchronize the founder at division eligibility and set its intracellular store to zero.
    p = state.pops["A"]
    p = p.replace(division_elapsed=p.division_elapsed.at[0].set(1.),
                  biochem=p.biochem.replace(sec=jnp.zeros_like(p.biochem.sec)))
    state = state.replace(pops={"A":p},cache=None)
    obs = env._observe_pack(state)["A"]
    actions = fixed_actions(env, sec_prod=1.,sec_release=1.,p_birth=1.)
    records = {}
    def record(name, original):
        def inner(*args,**kwargs):
            result = original(*args,**kwargs)
            if name=="store":
                records["store"] = float(result[0][0,0])
                records["release"] = float(result[1][0,0])
            elif name=="deposition":
                records["deposit_field"] = float(result[0])
            elif name=="division":
                pop = result[0]["A"]
                records["division_count"] = int(pop.alive_count)
                records["division_parent_store"] = float(pop.biochem.sec[0,0])
                records["division_parent_timer"] = float(pop.division_elapsed[0])
            elif name=="decay":
                records["before_decay"] = float(args[0][0])
                records["after_decay"] = float(result[0][0])
            return result
        return inner
    with patch.object(marl_env,"update_secreted_internal",record("store",marl_env.update_secreted_internal)), \
         patch.object(env,"_deposit_outflux",record("deposition",env._deposit_outflux)), \
         patch.object(env,"_apply_differentiation_births",record("division",env._apply_differentiation_births)), \
         patch.object(env,"_world_step_with_decay",record("decay",env._world_step_with_decay)):
        after = env.step_core(state,actions)
    p2 = after.pops["A"]
    next_obs = env._observe_pack(after)["A"]
    records.update({"field0":float(state.fields[0]),"store0":float(p.biochem.sec[0,0]),
                    "starter_timer":float(p.division_elapsed[0]),"sensed":float(obs[0,0]),
                    "next_sensed":np.asarray(next_obs[:,0]).tolist(),
                    "next_timers":np.asarray(p2.division_elapsed).tolist(),
                    "next_stores":np.asarray(p2.biochem.sec[:,0]).tolist(),
                    "first_efflux":np.asarray(after.field_efflux["A"][:,0]).tolist(),
                    "next_efflux":np.asarray(env.step_core(after,actions).field_efflux["A"][:,0]).tolist()})
    assert records["sensed"]==0 and records["division_count"]==2
    assert records["next_timers"]==[0.,0.] and records["first_efflux"][1]==0.
    np.testing.assert_allclose(records["first_efflux"][0],records["release"],rtol=.002)
    assert records["next_efflux"][1]>0. and records["before_decay"]>records["after_decay"]>0
    np.testing.assert_allclose(records["next_sensed"],records["after_decay"],rtol=.002)
    return records


def source_hashes():
    root = Path(biomarl.__file__).resolve().parent
    files = {src: root / src for src in ("envs/adapter/marl_env.py", "envs/core/biochem_update.py",
                                         "envs/core/exogenous.py", "envs/core/perturbations.py",
                                         "config/schemas.py")}
    files["simulate.py"] = Path(__file__)
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()}


def main():
    data = {"source_sha256": source_hashes(), "fields":fields_demo(), "population":population(), "pulses":pulses(), "mutants":mutants(),
            "trace":trace()}
    (HERE/"demonstrations.json").write_text(json.dumps(data,indent=1)+"\n")


if __name__=="__main__":
    main()
