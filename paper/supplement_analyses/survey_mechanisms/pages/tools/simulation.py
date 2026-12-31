# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop simulation of a trained or symbolic policy, with hooks for measurements and interventions.

Runs inside the framework of the trained run (see sim.py). One episode is one compiled scan. Both policies act
through the same sampler, on the same reset and with the same random keys, so their worlds are matched.
"""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from flax import struct

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.agents.policies.packer import pack_actions
from biomarl.agents.policies.rollout import build_batched_policy_sampler, build_rollout_ops, execute_batched_policy_step
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training
from biomarl.utils.io import load_training_artifact


@struct.dataclass
class Cells:
    actions: object
    critic_extras: object
    obs: object
    alive: object
    life_id: object
    rewards: object
    reward_terms: object
    alive_count: object
    post_pos: object
    life_id_last: object
    alive_last: object


@struct.dataclass
class Global:
    rewards: object
    reward_terms: object
    done_env: object
    field_means: object
    field_means_last: object
    episode_diagnostics: object


def load(run):
    """The trained run and its task environment."""
    import os
    options = {} if os.environ.get("BIOMARL_RELEASE_STRICT") == "1" else {"allow_framework_mismatch": True}
    artifact = load_training_artifact(str(run), load_params=True, load_train_state=False,
                                      compatibility_level="replay", **options)
    artifact.compatibility.require("replay")
    return SimpleNamespace(artifact=artifact, env=environment(artifact))


def environment(artifact, experiment=None):
    """The environment of a run, or of the same run with a changed experiment configuration."""
    extra = artifact.metadata["extra"]
    return BioMAREnv(experiment or artifact.experiment_config, policy_params=extra["policy"]["params"],
                     resolved_biophysics=extra["biophysics"]["resolved"])


def actor(env, artifact, kind):
    """The trained actor of one cell type."""
    options = artifact.metadata["extra"]["policy"]
    settings = generic_policy_params_for_training(artifact.training_config, options["params"])
    ctor = build_policy_ctor(kind=options["kind"], params=settings)
    return configure_generic_policy_for_mappo(ctor(env, kind), artifact.training_config)


def make_simulation(env, artifact, study, condition, candidate, steps):
    """A compiled function of the seed that returns the hourly series of one episode.

    candidate is None for the trained policy, or a module with actions(type, obs, tf, rec, key). The hooks of
    study are measure, intervene, transform and post_actions. All but measure are skipped in condition "native",
    except transform, which receives the condition.
    """
    training = artifact.training_config
    types = tuple(env.types)
    controlled = tuple(t for t in types if t in artifact.params_by_type)
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in types}
    samplers = {}
    for t in controlled:
        trained = actor(env, artifact, t)
        if env.type_static[t].has_policy_mutation:
            raise ValueError(f"Policy parameter mutation requires explicit support for {t}")

        def actor_call(variables, obs, tf, rec, *, rng, method=None, _actor=trained, _type=t, **kw):
            def reference(o, f, r, key):
                return _actor.apply(variables, o, f, r, rng=key, method=GenericPolicy.actor_sample, **kw)

            if candidate is None:
                sampled, aux = reference(obs, tf, rec, rng)

                def action(o, f, r, key):
                    return reference(o, f, r, key)[0]
            else:
                def action(o, f, r, key):
                    return pack_actions(candidate.actions(_type, o, f, r, key), env.type_static[_type].action_dims)
                sampled = action(obs, tf, rec, rng)
                aux = {"rec_act": jnp.zeros_like(rec), "tf_next": tf}
            if condition != "native" and hasattr(study, "intervene"):
                sampled = study.intervene(_type, obs, tf, rec, rng, action, condition)
            return sampled, aux

        samplers[t] = build_batched_policy_sampler(
            actor_call, use_policy_mutation=False, deterministic_birth_death=training.deterministic_birth_death,
            actor_only_method=GenericPolicy.actor_sample)
    ops = build_rollout_ops(env, all_types=types, sampled_types=controlled)
    hook = build_episode_reward_fn(env.cfg, reward_registry=env.reward_registry)
    packers = {t: env.agent_critic_feature_packer(t) for t in types} if hook else {}
    globals_order = sorted(k for k, v in env.cfg.rewards.terms.items() if v.scope == "global")
    # Rewards are those at the end of the training schedule.
    schedule_index = int((artifact.metadata.get("checkpoint") or {})["step"])

    def batch(x):
        return jax.tree_util.tree_map(lambda a: a[None], x)

    def first(x):
        return jax.tree_util.tree_map(lambda a: a[0], x)

    def fieldmeans(s):
        return jnp.mean(s.fields, axis=(-2, -1)) if s.fields is not None else jnp.zeros((0,))

    def step(carry, time):
        state_batch, key = carry
        state = first(state_batch)
        if hasattr(study, "transform"):
            state = study.transform(env, state, time, condition)
            state_batch = batch(state)
        keys = jax.random.split(key, len(controlled) + 1)
        out = execute_batched_policy_step(
            state_batch, ops=ops, types_all=types, sampled_types=controlled, action_dims=dims,
            samplers=samplers, params_by_type=artifact.params_by_type,
            keys_by_type={t: keys[i+1][None] for i, t in enumerate(controlled)}, dtype=jnp.float32)
        actions = first(out["actions_pack"])
        obs = first(out["obs_pack"])
        next_batch = out["next_state"]
        if condition != "native" and hasattr(study, "post_actions"):
            actions = study.post_actions(env, state, obs, actions, jax.random.fold_in(key, 83011), time, condition)
            next_batch = ops.step_core_batched(state_batch, batch(actions), out["internal_pack"])
        nxt = first(next_batch)
        ri, ti, rg, tg = env._compute_reward_stream_packs(nxt, schedule_step_idx=schedule_index)
        terms = jnp.stack([tg[n] for n in globals_order]) if globals_order else jnp.zeros((0,))
        metrics = study.measure(env, state, nxt, obs, actions) if hasattr(study, "measure") else {}
        metrics = {**metrics, **{f"count/{t}": jnp.sum(nxt.pops[t].alive) for t in types}}
        buffers = {}
        if hook:
            for t in types:
                pop = state.pops[t]
                buffers[t] = (actions[t], packers[t](state), obs[t], pop.alive, pop.life_id,
                              ri[t], ti[t], jnp.sum(pop.alive), nxt.pops[t].pos)
        return (next_batch, keys[0]), (metrics, rg, terms, buffers, fieldmeans(state))

    def simulate(seed):
        key, reset_key = jax.random.split(jax.random.PRNGKey(seed))
        _, initial = env.reset(reset_key)
        (final, _), (metrics, rg, terms, buffers, fm) = jax.lax.scan(
            step, (batch(initial), key), jnp.arange(steps))
        if hook:
            cells = {}
            for t, tpl in buffers.items():
                cells[t] = Cells(*(arr[:, None] for arr in tpl), final.pops[t].life_id, final.pops[t].alive)
            glob = Global(rg[:, None], terms[:, None], jnp.zeros((steps, 1), bool).at[-1].set(True),
                          fm[:, None], fieldmeans(first(final))[None], {})
            cells, glob = hook(cells, glob, final)
            rg, terms = glob.rewards[:, 0], glob.reward_terms[:, 0]
        metrics["global_reward"] = rg
        for i, name in enumerate(globals_order):
            metrics["reward/" + name] = terms[:, i]
        return metrics

    return jax.jit(simulate)
