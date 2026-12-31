# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure the division and death probabilities that each policy requests in cultures held at fixed counts.

    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/receiver.py

Each policy runs for 128 h in 100 cultures whose A and B counts are held fixed, with its own signalling. The
actor of every living cell is then evaluated on the signals of its culture and on altered signals. The result is
measurements/constraints-<policy>/receiver_native_h128.csv.gz. The two Bernoulli parameters are the actor's
requested birth and death probabilities. Lifecycle gating, including the refractory period, occurs downstream.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from functools import partial
import gzip
from pathlib import Path

import numpy as np
from replay import CACHE, checkpoint, hours_per_step, in_framework, prepare

TYPES = ("A", "B")
SIZES = (8, 16, 24, 32, 40)
FRACTIONS = (.25, .375, .5, .625, .75)
REPS = 4


def contexts():
    return [dict(N=n, A=int(x*n), B=n-int(x*n), x=x, rep=k)
            for n in SIZES for x in FRACTIONS for k in range(REPS)]


def action_slices(ts):
    from biomarl.agents.policies.packer import RATE_ORDER
    offset = 0
    spans = {}
    for head in (*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"):
        width = ts.action_dims.get(head, 0)
        spans[head] = slice(offset, offset+width)
        offset += width
    assert offset == sum(ts.action_dims.values())
    return spans


def initialize(env, grid):
    import jax
    import jax.numpy as jnp
    # Full native reset, then remove unused slots. Initial TFs are type-specific
    # and physical input, receptor/store initialization is count independent.
    for t in TYPES:
        tc = env.cfg.types[t]
        assert tc.biochem.tf_init_mode == "orthogonal_by_type"
        assert not tc.perturbations.death_prob and not tc.perturbations.proliferation_prob
        assert not tc.perturbations.transient_population_pulse.enabled
        tc.min_initial = tc.max_initial = env.type_static[t].N
        tc.init_count = None

    def reset(a, b, seed):
        state = env.reset(jax.random.PRNGKey(seed))[1]
        for t, n in zip(TYPES, (a, b)):
            p, fl = state.pops[t], state.freelist[t]
            p, fl, _ = env._remove_population_slots(p, fl, jnp.arange(p.alive.size) >= n)
            state = state.replace(pops={**state.pops, t: p}, freelist={**state.freelist, t: fl})
        return env.rebuild_step_cache(state)

    return jax.jit(jax.vmap(reset))(*(jnp.array([c[key] for c in grid]) for key in ("A", "B")),
                                    jnp.arange(len(grid),dtype=jnp.uint32)+3000)


def construct_scan(artifact, env, sampled, samplers, grid):
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
    base = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in env.types}
    spans = {t: action_slices(env.type_static[t]) for t in TYPES}
    per_type_n = {t: jnp.array([c[t] for c in grid])[:, None, None] for t in TYPES}
    field_ids = {t: np.asarray(env.type_static[t].field_endocytosis_fidx, int) for t in TYPES}
    seeds = jnp.arange(len(grid),dtype=jnp.uint32)+5000

    def step(states, idx_mode_rates):
        idx, mode, fixed = idx_mode_rates
        def controlled(states, pack, internal):
            pack = dict(pack)
            for ti,t in enumerate(TYPES):
                a, s = pack[t], spans[t]
                a = a.at[...,s["p_birth"]].set(0).at[...,s["p_die"]].set(0)
                if len(field_ids[t]):
                    original = a[...,s["field_endocytosis"]]
                    fixed_rate = fixed[ti,field_ids[t]][None,None,:] / per_type_n[t]
                    rate = jnp.where(mode==1, 0., jnp.where(mode==2, fixed_rate, original))
                    a = a.at[...,s["field_endocytosis"]].set(rate)
                pack[t] = a
            return base.step_core_batched(states,pack,internal)
        ops = replace(base,step_core_batched=controlled)
        keys = {t:jax.vmap(lambda s:jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(s),100+i),idx))(seeds)
                for i,t in enumerate(sampled)}
        result = execute_batched_policy_step(states,ops=ops,types_all=env.types,sampled_types=sampled,
            action_dims=dims,samplers=samplers,params_by_type=artifact.params_by_type,keys_by_type=keys,dtype=jnp.float32)
        nxt=result["next_state"]
        rates=jnp.stack([nxt.endocytosis_rates[t].astype(jnp.float32).sum(-2) for t in TYPES],axis=-2)
        counts=jnp.stack([nxt.pops[t].alive_count for t in TYPES],axis=-1)
        return nxt,(nxt.fields,rates,counts)

    @partial(jax.jit,static_argnums=(2,))
    def scan(states,start,length,mode,fixed):
        return jax.lax.scan(step,states,(jnp.arange(length)+start,jnp.broadcast_to(mode,(length,)),
                                         jnp.broadcast_to(fixed,(length,)+fixed.shape)))
    return scan


def birth_death(policy, obs, tf, rec):
    import jax
    import jax.numpy as jnp
    latent, _ = policy._actor_latent(obs, tf, rec)
    logits = policy.bd_head(latent)
    if logits.shape[-1] != 2:
        raise ValueError("Expected separate birth and death heads in this order")
    return jax.nn.sigmoid(logits.astype(jnp.float32))


def intervention_inputs(fields, balanced, grid, slots):
    """The same gain realization follows a cell across paired composition/size queries."""
    yield "native_fields", fields
    yield "balanced_fields", balanced
    for i in range(fields.shape[-1]):
        y = fields.copy()
        y[..., i] = balanced[..., i]
        yield f"clamp_{i}", y
        for gain, label in [(0, "KO"), (100, "high")]:
            y = fields.copy()
            y[..., i] *= gain
            yield f"{label}_{i}", y
    yield "KO_all", np.zeros_like(fields)
    yield "high_all", 100 * fields
    for common in (False, True):
        # Fix the receiver's lognormal gains across inputs; E[gain]=1, CV=.2.
        per_rep = {}
        ls = np.sqrt(np.log1p(0.2 ** 2))
        for rep in sorted({int(r["rep"]) for r in grid}):
            rng = np.random.default_rng(9711 + rep)
            n_features = 1 if common else fields.shape[-1]
            per_rep[rep] = np.exp(rng.normal(size=(slots, n_features)) * ls - 0.5 * ls ** 2)
        gains = np.stack([per_rep[int(r["rep"])] for r in grid]).astype(np.float32)
        yield "gain_common" if common else "gain_independent", fields * gains


def probe(artifact, env, states, grid, output_path):
    """Measure responses in all living cells and on a common panel of receivers.

    grid rows MUST describe the exact incoming batched states. The transplant
    uses TF and receptor concentrations from a matched reference culture of
    N=32,x=.5; all transplanted cells then see the field conditioned by the
    named donor census. Clamps use the balanced donor field at the SAME size.
    """
    import jax
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training
    path = Path(output_path)
    path.mkdir(exist_ok=True, parents=True)
    if len({(r["intervention"], r["hour"]) for r in grid}) != 1:
        raise ValueError("Probe one hour and intervention per batch")
    hour, intervention = grid[0]["hour"], grid[0]["intervention"]
    where = {(int(r["N"]), float(r["x"]), int(r["rep"])): i for i, r in enumerate(grid)}
    if len(where) != len(grid):
        raise ValueError("Repeated donor conditions")
    same_size = np.array([where[(int(r["N"]), .5, int(r["rep"]))] for r in grid])
    reference = np.array([where[(32, .5, int(r["rep"]))] for r in grid])
    meta = artifact.metadata["extra"]["policy"]
    settings = generic_policy_params_for_training(artifact.training_config, meta["params"])
    ctor = build_policy_ctor(kind=meta["kind"], params=settings)
    observations = jax.vmap(env._observe_pack)(states)
    rows = []
    for t in ("A", "B"):
        ts = env.type_static[t]
        features = list(ts.obs_spec)
        if features not in (["field:secA:mean"], ["field:secA:mean", "field:secB:mean"]):
            raise ValueError(f"Unexpected receiver inputs for {t}: {features}")
        if ts.has_policy_mutation:
            raise ValueError("Actor mutations are outside this assay")
        policy = configure_generic_policy_for_mappo(ctor(env, t), artifact.training_config)
        @jax.jit
        def evaluate(obs, tf, rec):
            return policy.apply({"params": artifact.params_by_type[t]}, obs, tf, rec, method=birth_death)
        alive = np.asarray(states.pops[t].alive).astype(bool)
        slots = alive.shape[1]
        assert np.all(alive.sum(1) == [int(r[t]) for r in grid])
        native_obs = np.asarray(observations[t], dtype=np.float32)
        fields = native_obs[np.arange(len(grid)), alive.argmax(1), :][:, None, :]
        if np.max(np.abs(np.where(alive[..., None], native_obs - fields, 0))) > 1e-5:
            raise ValueError("The clean zero-dimensional culture must expose the same field to all living receivers")
        tf = np.asarray(states.pops[t].biochem.tf, dtype=np.float32)
        rec = np.asarray(states.pops[t].biochem.rec, dtype=np.float32)
        for receiver, idx in [("resident", np.arange(len(grid))), ("reference", reference)]:
            mask = alive[idx]
            for name, changed in intervention_inputs(fields, fields[same_size], grid, slots):
                if receiver == "resident" and name not in ("native_fields", "balanced_fields"):
                    continue
                batch = np.broadcast_to(changed, (len(grid), slots, len(features))).reshape(-1, len(features))
                bd = np.asarray(evaluate(batch, tf[idx].reshape(len(grid)*slots, -1),
                                         rec[idx].reshape(len(grid)*slots, -1))).reshape(len(grid), slots, 2)
                means = np.sum(bd * mask[..., None], axis=1) / mask.sum(axis=1)[:, None]
                net = bd[..., 0] - bd[..., 1]
                net_std = np.sqrt(np.sum(mask * (net - (means[:, 0]-means[:, 1])[:, None])**2, axis=1)
                                  / mask.sum(axis=1))
                if not np.isfinite(means).all():
                    raise ValueError("Nonfinite population probability")
                # Fixed reference-cell slots permit *within-cell* contrasts, even
                # with a heterogeneous TF history. Pair each imposed fraction with
                # the same culture size, field replicate, receiver and focal gain.
                orientation = -1 if t == "A" else 1
                for i, g in enumerate(grid):
                    extra = dict(cell_correct_fraction="", cell_delta_q10="", cell_delta_q50="", cell_delta_q90="")
                    if receiver == "reference" and g["x"] != .5:
                        d = (net[i] - net[same_size[i]])[mask[i]] * orientation * np.sign(g["x"] - .5)
                        extra = dict(cell_correct_fraction=float(np.mean(d > 0)),
                                     **dict(zip(("cell_delta_q10", "cell_delta_q50", "cell_delta_q90"),
                                                np.quantile(d, [.1,.5,.9]))))
                    rows.append({**g, **extra, "run_id": artifact.metadata["run_id"], "cell_type": t,
                                 "receiver": receiver, "probe": name, "L0": float(fields[i, 0, 0]),
                                 "L1": float(fields[i, 0, 1]) if len(features) == 2 else "",
                                 "birth": means[i, 0], "death": means[i, 1],
                                 "net": means[i, 0]-means[i, 1], "net_sd": net_std[i]})
    target = path / f"receiver_{intervention}_h{hour}.csv.gz"
    with gzip.open(target, "wt", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return target


def run(out=CACHE):
    for condition in ("clean", "ab-ko"):
        path, _ = checkpoint(condition)
        artifact,env,sampled,samplers,_=prepare(path,dict(sensing=dict(clean_evaluation=True)))
        if hours_per_step(env.cfg)!=1 or env.cfg.world.dim or env._field_substeps_configured:
            raise ValueError("This experiment requires a well mixed hourly field solver without substeps.")
        assert not any(env.type_static[t].action_dims["field_endocytosis"] for t in TYPES)
        grid=contexts()
        states=initialize(env,grid)
        scan=construct_scan(artifact,env,sampled,samplers,grid)
        planned=np.array([[c["A"],c["B"]] for c in grid])
        fixed=np.zeros((2,len(env.world_static.field_names)),np.float32)
        for hour in (0,32,64,96):
            states,(_,_,counts)=scan(states,hour,32,0,fixed)
            if not np.all(np.asarray(counts)==planned[None,...]):
                raise RuntimeError("Count clamp failure")
        target=probe(artifact,env,states,[dict(c,hour=128,intervention="native") for c in grid],
                     out/f"constraints-distinct2-{condition}-e0-t0-seed14")
        print(target,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out",type=Path,default=CACHE,help="Folder for the two policy folders.")
    parser.add_argument("--replay",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.replay:
        run(args.out)
    else:
        in_framework(__file__,["--out",args.out.resolve()])
