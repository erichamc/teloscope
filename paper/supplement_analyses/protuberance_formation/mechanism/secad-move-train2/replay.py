# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the specific checkpoint or the symbolic controller under native physics."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.agents.policies.rollout import (
    build_rollout_ops, build_batched_policy_sampler, execute_batched_policy_step,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.viz.animate import _policy_ctor_from_metadata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PANEL = HERE.parents[1] / "replay_panel"
sys.path.insert(0, str(PANEL))
from evaluate import metric_function

MANIFEST = HERE.parents[1] / "movies/two-signal/best-rollouts/secad-move-train2.json"
CONDITIONS = ("native", "no_move", "no_birth", "no_death", "no_A_secA",
              "no_A_secD", "no_Base_secA", "no_Base_secD", "reverse", "no_adhA",
              "no_secA", "no_secD", "mix_death", "mix_secretion", "up_A", "down_D", "difference", "protect_rival", "protect_winner", "reverse_bearing", "boost_A_fate", "halve_D_fate", "halve_grad_A", "halve_grad_D", "boost_A_source", "orthogonal_fate", "antiparallel_fate")
SHAPE_CONDITIONS = ("no_vertical_motor", "no_lateral_motor", "protect_shoulders", "protect_core")
SHAPE_SENSING = ("boost_shoulder_A_fate", "boost_core_A_fate")
CONDITIONS += SHAPE_CONDITIONS + SHAPE_SENSING + ("boost_A_division",)
PATCH_TESTS = ("no_patch_D", "no_patch_inflow")
ADHESION_TESTS = ("no_cell_affinity", "no_anchor_affinity")
PULSE_TESTS = ("pulse_A_seen", "pulse_A_hidden_from_source")
CONDITIONS += PATCH_TESTS + ADHESION_TESTS + PULSE_TESTS
TYPES = ("A", "Base")


def load_policy(load_params=True):
    """The published trained policy and its environment. Episodes of seeds 0-15 are checked against its recorded scores."""
    meta = json.loads(MANIFEST.read_text())
    saved = load_training_artifact(REPO / meta["artifact"], load_params=load_params, load_train_state=False,
                                   compatibility_level="replay", allow_framework_mismatch=True)
    saved.require("replay")
    extra = saved.metadata["extra"]
    env = BioMAREnv(saved.experiment_config, policy_params=extra["policy"]["params"],
                    resolved_biophysics=extra["biophysics"]["resolved"])
    return saved, env


def build(actor, full, extra_interventions=False, local_challenge=False, sense_challenge=False, concentration_challenge=False, shape_challenge=False, shape_sensing=False, fate_probe=None, patch_tests=False, adhesion_tests=False, probe_motion=False, action_intervention=None, intervention_names=(), pulse_amplitude=None, store_action_intervention=None):
    if action_intervention is not None and store_action_intervention is not None:
        raise ValueError("Choose one action intervention callback")
    if bool(intervention_names) != (action_intervention is not None or store_action_intervention is not None):
        raise ValueError("Supply a named set of interventions together with its action function")
    conditions = (*CONDITIONS, *intervention_names)
    if len(set(conditions)) != len(conditions):
        raise ValueError("Each intervention needs a unique name")
    if probe_motion and fate_probe is None:
        raise ValueError("probe_motion requires a counterfactual motor readout")
    meta = json.loads(MANIFEST.read_text())
    saved, env = load_policy(load_params=actor == "reference")
    extra = saved.metadata["extra"]
    ops = build_rollout_ops(env, all_types=TYPES, sampled_types=TYPES)
    # Switch only the pair-force calculation; the nominal environment supplies
    # the same observations, policy, motor-contact gate and lifecycle rules.
    alternate_steps = {}
    if adhesion_tests:
        for name in ADHESION_TESTS:
            cfg = deepcopy(saved.experiment_config)
            pairs = cfg.biophysics.surface_mechanics.adhesion_affinity
            assert pairs["adhA"]["adhA"] == .01
            assert pairs["anchorA"]["anchorBase"] == pairs["anchorBase"]["anchorA"] == 1.
            if name == "no_cell_affinity":
                pairs["adhA"]["adhA"] = 0.
            else:
                pairs["anchorA"]["anchorBase"] = pairs["anchorBase"]["anchorA"] = 0.
            variant = BioMAREnv(cfg, policy_params=extra["policy"]["params"],
                                resolved_biophysics=extra["biophysics"]["resolved"])
            alternate_steps[name] = build_rollout_ops(
                variant, all_types=TYPES, sampled_types=TYPES).step_core_batched
    if pulse_amplitude is not None:
        assert env.world_static.field_names[0] == "secA"
        decay_a = saved.experiment_config.world.fields["secA"].decay
        assert env.step_duration == 1.
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in TYPES}
    assert dims == {"A": 14, "Base": 8} and tuple(env.types) == TYPES
    references = {}
    if actor == "reference":
        for t in TYPES:
            module = _policy_ctor_from_metadata(saved)(env, t)
            references[t] = build_batched_policy_sampler(module.apply, use_policy_mutation=False,
                deterministic_birth_death=saved.training_config.deterministic_birth_death,
                actor_only_method=GenericPolicy.actor_sample if
                saved.training_config.individual_critic_input_profile == "compact_state" else None)
    else:
        if actor.startswith("trial"):
            from development.trials import factory
            actions = factory(actor)
        elif actor == "first":
            from first_model.policy import actions
        elif actor == "second":
            from second_model.policy import actions
        elif actor == "algebraic":
            from development.gain_circuit.circuit import factory
            actions = factory(HERE / "development/gain_circuit/coefficients-64x64.npz")
        elif actor == "extension":
            from extension_policy import actions
        elif actor == "axial":
            from extension_policy import axial_actions as actions
        elif actor == "bearing":
            from bearing_policy import actions
        elif actor == "contrast":
            from cell_policy import actions
        elif actor == "corrected":
            from bud_policy import actions
        elif actor == "projected":
            from corrected_policy import actions
        elif actor in ("published", "symbolic"):
            # Historical study scripts select and sometimes instrument this frozen actor.
            from policy import actions
        else:
            raise ValueError(f"Unknown actor {actor}")

    def sampler(t, condition, live, pos, rival_x, axis, pedestal, store):
        def sample(params, obs, tf, rec, pop, mut, keys):
            def choose(inputs):
                if actor == "reference":
                    return references[t](params, inputs, tf, rec, pop, mut, keys)["actions"]
                return actions(inputs[0], keys[0], t)[None]
            a = choose(obs)
            match = lambda name: condition == CONDITIONS.index(name)
            if t == "A":
                if pulse_amplitude is not None:
                    # Remove only the freely decaying imposed zero mode from
                    # the three secA-source controls. All other heads sense it.
                    without_pulse = choose(obs.at[...,0].set(jnp.maximum(0.,obs[...,0]-pedestal)))
                    ch = jnp.array([4,6,8])
                    a = a.at[...,ch].set(jnp.where(match("pulse_A_hidden_from_source"),
                                                   without_pulse[...,ch],a[...,ch]))
                if patch_tests:
                    dx = (pos[:, 1] - rival_x + 5.) % 10. - 5.
                    z = 9.75 - pos[:, 0]
                    in_bud = (jnp.abs(dx) < 1.25) & (z > 1.25)
                    a = a.at[..., 9].multiply(~(match("no_patch_D") & in_bud))
                    # Remove only the world-x motor component pointing into
                    # the focal sector, in its flanking basal sheet.
                    x_axis = jnp.stack((axis[..., 0], -axis[..., 1]), axis=-1)
                    motor = a[..., -2:]
                    vx = (motor*x_axis).sum(-1)
                    moving_in = ((vx*dx < 0) & (jnp.abs(dx) >= 1.25) &
                                 (jnp.abs(dx) < 3.5) & (z > 0) & (z <= 1.25))
                    a = a.at[..., -2:].set(motor - (match("no_patch_inflow") *
                                            moving_in * vx)[..., None]*x_axis)
                if shape_challenge:
                    # Project only the chosen world component out of the local command.
                    # The steering frame is (axis, perpendicular), both in x,y order.
                    perpendicular = jnp.stack((-axis[...,1], axis[...,0]), axis=-1)
                    motor = a[..., -2:]
                    for name, dim in (("no_vertical_motor", 1), ("no_lateral_motor", 0)):
                        direction = jnp.stack((axis[...,dim], perpendicular[...,dim]), axis=-1)
                        component = (motor*direction).sum(-1, keepdims=True)*direction
                        motor = jnp.where(match(name), motor-component, motor)
                    a = a.at[..., -2:].set(motor)
                    lateral = jnp.abs((pos[:,1]-rival_x+5.) % 10.-5.)
                    high = 9.75-pos[:,0] > 1.25
                    protect = ((match("protect_shoulders") & (lateral>=.55) & (lateral<1.75))
                               | (match("protect_core") & (lateral<.55)))
                    a = a.at[...,11].multiply(~(high & protect))
                if shape_sensing:
                    lateral = jnp.abs((pos[:,1]-rival_x+5.) % 10.-5.)
                    high = 9.75-pos[:,0] > 1.25
                    region = ((match("boost_shoulder_A_fate") & (lateral>=.55) & (lateral<1.75))
                              | (match("boost_core_A_fate") & (lateral<.55)))
                    changed = choose(obs.at[...,0].multiply(2.))
                    a = a.at[...,11].set(jnp.where(high & region,changed[...,11],a[...,11]))
                if sense_challenge:
                    aligned = obs[...,4] > .8*obs[...,2]*obs[...,3]
                    alternative = choose(obs.at[...,4:6].multiply(-1.))
                    for region in (slice(4,10),slice(11,12)):
                        a = a.at[...,region].set(jnp.where((aligned & match("reverse_bearing"))[...,None],
                                                         alternative[...,region],a[...,region]))
                if concentration_challenge:
                    values = obs.at[...,0].multiply(jnp.where(match("boost_A_fate") | match("boost_A_division"),2.,1.))
                    values = values.at[...,1].multiply(jnp.where(match("halve_D_fate"),.5,1.))
                    for name,i in (("halve_grad_A",2),("halve_grad_D",3)):
                        scale = jnp.where(match(name),.5,1.)
                        values = values.at[...,i].multiply(scale)
                        values = values.at[...,4:6].multiply(scale)
                    values = values.at[...,0].multiply(jnp.where(match("boost_A_source"),2.,1.))
                    orthogonal = match("orthogonal_fate")
                    opposite = match("antiparallel_fate")
                    product = obs[...,2]*obs[...,3]
                    values = values.at[...,4].set(jnp.where(orthogonal,0.,
                        jnp.where(opposite,-product,values[...,4])))
                    oriented = jnp.where(obs[...,5]<0,-product,product)
                    values = values.at[...,5].set(jnp.where(orthogonal,oriented,
                        jnp.where(opposite,0.,values[...,5])))
                    altered = choose(values)
                    a = a.at[...,4:10].set(jnp.where(match("boost_A_source"),altered[...,4:10],a[...,4:10]))
                    a = a.at[...,10].set(jnp.where(match("boost_A_division"),altered[...,10],a[...,10]))
                    fate = altered[...,11]
                    replace_death = ((condition >= CONDITIONS.index("boost_A_fate"))
                                  & (condition <= CONDITIONS.index("antiparallel_fate"))
                                  & ~match("boost_A_source"))
                    a = a.at[...,11].set(jnp.where(replace_death,fate,a[...,11]))
                if local_challenge:
                    for name, center in (("protect_rival",rival_x), ("protect_winner",6.7)):
                        dx = (pos[:,1]-center+5.) % 10. - 5.
                        mask = (jnp.abs(dx) < 1.25) & (9.75-pos[:,0] > 1.25)
                        a = a.at[...,11].multiply(~(match(name) & mask))
                if extra_interventions:
                    # Permute among living slots, keeping each hourly multiset exactly.
                    ids = jnp.argsort(~live, stable=True)
                    order = jnp.argsort(jax.random.uniform(jax.random.fold_in(keys[0], 130), live.shape)
                                        + 2*(~live))
                    source = jnp.zeros_like(ids).at[ids].set(order)
                    for op, channels in (("mix_death", slice(11,12)), ("mix_secretion", slice(4,10))):
                        a = a.at[..., channels].set(jnp.where(match(op), a[:,source,channels], a[...,channels]))
                    ga, gd, dot, cross = jnp.moveaxis(obs[..., 2:6], -1, 0)
                    length = jnp.maximum(jnp.maximum(ga, gd), 1e-8)
                    pivot = ga >= gd
                    zero = jnp.zeros_like(ga)
                    grad_a = jnp.stack((jnp.where(pivot,ga,dot/length), jnp.where(pivot,zero,-cross/length)), -1)
                    grad_d = jnp.stack((jnp.where(pivot,dot/length,gd), jnp.where(pivot,cross/length,zero)), -1)
                    for op, v in (("up_A", grad_a), ("down_D", -grad_d), ("difference", grad_a-grad_d)):
                        v = .09*v/jnp.maximum(jnp.linalg.norm(v,axis=-1,keepdims=True), 1.)
                        a = a.at[..., -2:].set(jnp.where(match(op),v,a[..., -2:]))
                a = a.at[..., -2:].multiply(jnp.where(match("reverse"), -1, ~match("no_move")).astype(a.dtype))
                a = a.at[..., 10].multiply(~match("no_birth"))
                a = a.at[..., 11].multiply(~match("no_death"))
                a = a.at[..., 1].multiply(~match("no_adhA"))
            release = 8 if t == "A" else 6
            for k, ch in enumerate(("secA", "secD")):
                a = a.at[..., release+k].multiply(~(match(f"no_{t}_{ch}") | match(f"no_{ch}")))
            if t == "A" and action_intervention is not None:
                a = action_intervention(condition - len(CONDITIONS), a, obs, choose, live, keys[0])
            if t == "A" and store_action_intervention is not None:
                a, record = store_action_intervention(condition - len(CONDITIONS), a, obs, choose, live, keys[0], store)
                records = {"store": record}
                if fate_probe is not None:
                    records["probe"] = fate_probe(obs, choose)
                return {"actions": a, "record": records}
            if t == "A" and fate_probe is not None:
                return {"actions": a, "record": fate_probe(obs, choose)}
            return {"actions": a}
        return sample

    @jax.jit
    def run(key, condition, start, end, rival_x):
        key, reset = jax.random.split(key)
        _, state = env.reset(reset)
        def step(carry, time):
            st, key = carry
            key, ka, kb = jax.random.split(key, 3)
            trial = jnp.where((time >= start) & (time < end), condition, 0)
            pedestal = 0.
            if pulse_amplitude is not None:
                pulse = (trial == CONDITIONS.index("pulse_A_seen")) | (trial == CONDITIONS.index("pulse_A_hidden_from_source"))
                def inject(state):
                    fields = state.fields.at[0].add(pulse_amplitude)
                    return env.rebuild_step_cache(state.replace(fields=fields))
                st = jax.lax.cond(pulse & (time == start), jax.vmap(inject), lambda state: state, st)
                pedestal = pulse_amplitude*jnp.exp(-decay_a*jnp.maximum(0,time-start))*pulse
            axis = jax.vmap(lambda state: env._observe_pack(state, steering_axes_only=True)["A"])(st) if shape_challenge or patch_tests else None
            out = execute_batched_policy_step(st, ops=ops, types_all=TYPES, sampled_types=TYPES,
                action_dims=dims, samplers={t: sampler(t, trial, st.pops[t].alive[0], st.pops[t].pos[0], rival_x, axis, pedestal,
                    st.pops[t].biochem.sec[0] if t == "A" and store_action_intervention is not None else None) for t in TYPES},
                params_by_type=saved.params_by_type if actor == "reference" else dict.fromkeys(TYPES),
                keys_by_type={"A": ka[None], "Base": kb[None]}, dtype=jnp.float32)
            new = out["next_state"]
            for name, advance in alternate_steps.items():
                new = jax.lax.cond(trial == CONDITIONS.index(name),
                    lambda: advance(st, out["actions_pack"], out["internal_pack"]),
                    lambda: new)
            a = st.pops["A"]
            row = dict(pos=new.pops["A"].pos[0], alive=new.pops["A"].alive[0], prev=a.alive[0],
                       births=new.birth_parent["A"][0].sum(), deaths=new.self_destruct["A"][0].sum())
            if full:
                row.update(before=a.pos[0], life=a.life_id[0], parent=a.parent_id[0], clone=a.clone_id[0],
                           age=a.division_elapsed[0], obs=out["obs_pack"]["A"][0],
                           base_obs=out["obs_pack"]["Base"][0], action=out["actions_pack"]["A"][0],
                           base_action=out["actions_pack"]["Base"][0], vel=new.active_vel["A"][0],
                           birth=new.birth_parent["A"][0], death=new.self_destruct["A"][0],
                           surf=a.biochem.surf[0], store=a.biochem.sec[0],
                           flux=new.field_efflux["A"][0], base_flux=new.field_efflux["Base"][0])
            if store_action_intervention is not None:
                record = out["sampled"]["A"]["record"]
                row["store_record"] = record["store"][0]
                if fate_probe is not None:
                    row["probe"] = record["probe"][0]
            elif fate_probe is not None:
                row["probe"] = out["sampled"]["A"]["record"][0]
            if pulse_amplitude is not None:
                row["mean_field_A"] = jnp.mean(st.fields[0,0])
            if probe_motion:
                # Use the archived mechanics and lifecycle in a one-step fork.
                # No changed state enters the next hour of the original replay.
                probe_actions = dict(out["actions_pack"])
                probe_actions["A"] = probe_actions["A"].at[..., -2:].set(row["probe"][None])
                other = ops.step_core_batched(st, probe_actions, out["internal_pack"])
                row.update(probe_pos=other.pops["A"].pos[0], probe_live=other.pops["A"].alive[0],
                           probe_life=other.pops["A"].life_id[0], probe_birth=other.birth_parent["A"][0])
            if (shape_challenge or patch_tests) and full:
                row["axis_xy"] = axis[0]
            return (new, key), row
        _, rows = jax.lax.scan(step, (jax.tree.map(lambda v: v[None], state), key), jnp.arange(256))
        return rows, state.pops["Base"].pos, state.pops["Base"].alive
    measure = metric_function(saved.experiment_config)

    def episode(seed, condition, start, end, rival_x=1.1):
        if condition in PULSE_TESTS and pulse_amplitude is None:
            raise ValueError(f"{condition} requires a field pulse amplitude")
        if condition in PATCH_TESTS and not patch_tests:
            raise ValueError(f"{condition} requires build(..., patch_tests=True)")
        if condition in ADHESION_TESTS and not adhesion_tests:
            raise ValueError(f"{condition} requires build(..., adhesion_tests=True)")
        r, base, ba = jax.device_get(run(jax.random.PRNGKey(seed), conditions.index(condition), start, end, rival_x))
        r["reward"], r["height"] = map(np.asarray, measure((r["pos"], r["alive"],
            np.broadcast_to(base, (256, *base.shape)), np.broadcast_to(ba, (256, len(ba))), r["prev"])))
        if actor == "reference" and condition == "native" and seed < 16 and not extra_interventions:
            expected = meta["replays"][seed]
            np.testing.assert_allclose(r["reward"].mean(dtype=float), expected["score"], atol=1e-6)
            np.testing.assert_allclose(r["height"].max(), expected["peak_height"], atol=1e-5)
        return r
    return episode


def build_replay(actor, full, *args, **kwargs):
    """Public replay entry. Historical actors retain their explicit names."""
    return build("extension" if actor == "symbolic" else actor, full, *args, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", choices=("reference","symbolic","extension","axial","bearing","algebraic","contrast","corrected","published","projected"), default="reference",
                        help="symbolic selects extension_policy.py. axial uses the signed-axis fate rule, bearing the 32-term revision, and contrast the earlier hand rule.")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["native"])
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=256)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--pulse-amplitude", type=float, default=1., help="Uniform extracellular secA increment for pulse conditions")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    episode = build_replay(args.actor, True, any(c in CONDITIONS[12:17] for c in args.conditions), any(c in CONDITIONS[17:19] for c in args.conditions), "reverse_bearing" in args.conditions, any(c in (*CONDITIONS[20:28], "boost_A_division") for c in args.conditions), any(c in SHAPE_CONDITIONS for c in args.conditions), any(c in SHAPE_SENSING for c in args.conditions), patch_tests=any(c in PATCH_TESTS for c in args.conditions), adhesion_tests=any(c in ADHESION_TESTS for c in args.conditions), pulse_amplitude=args.pulse_amplitude if any(c in PULSE_TESTS for c in args.conditions) else None)
    for condition in args.conditions:
        for seed in args.seeds:
            r = episode(seed, condition, args.start, args.end)
            window = "" if (args.start,args.end)==(0,256) else f"-{args.start}-{args.end}"
            path = args.out / f"{args.actor}-{condition}{window}-{seed}.npz"
            # Keep the compiled trajectory identical for compact and full output.
            compact = ("pos", "alive", "prev", "births", "deaths", "reward", "height")
            output = r if args.full else {name: r[name] for name in compact}
            np.savez_compressed(path, **output)
            print(path.stem, round(r["reward"].mean().item(),4), round(r["height"].max().item(),2),
                  r["alive"][-1].sum(), flush=True)
