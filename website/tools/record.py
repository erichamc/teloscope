# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Record rollouts of the simulator for comparison with the browser engine.

    record.py steps RUN OUT [ROLLOUTS] [FIRST]   every state, action, network output, random draw and global reward
    record.py runs  RUN OUT [ROLLOUTS] [FIRST]   positions, living cells, and the mean and unevenness of each field

Add --height H for a taller world, as in export.py. OUT.bin holds float32 arrays and OUT.json says where each one is. Random draws outside the policy are
reproduced from the simulator's keys, following BioMAREnv._step_core_impl, so that the browser engine
can be stepped with the same births, deaths, directions and noise.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.rewards.compose import compose_global_reward

from export import load, option

HEADS = ("rates", None, "endo", None, "bd", "differentiate", "move", None)


def birth_draws(env, key, parent, dtype):
    """Daughter directions for each possible child type, and the draw that picks the type.

    The latter depends on the precision of the action it is compared with."""
    ts, n = env.type_static[parent], len(env.types)
    keys = jax.random.split(key, n + 1)
    out = {}
    stem = ts.differentiate_enabled and ts.differentiate_stem
    children = ts.differentiate_child_types if stem else (parent,)
    for child in children:
        k = keys[1 + env._type_index[child]]
        k = k if child == parent else jax.random.split(k, 3)[0]
        out[f"direction/{child}"] = jax.random.normal(k, (ts.N, 2), dtype=jnp.float32)
    if ts.differentiate_enabled:
        out["gumbel"] = jax.random.gumbel(keys[0], (ts.N, len(ts.differentiate_child_types)), dtype)
    return out


def draws(env, state, dtype):
    """The random numbers that the next environment step will use."""
    n, out, key = len(env.types), {}, state.rng_key
    if any(not ts.stationary and ts.random_move_scale > 0 for ts in env.type_static.values()):
        moves, key = jax.random.split(key)
        for t, k in zip(env.types, jax.random.split(moves, n)):
            ts = env.type_static[t]
            if ts.random_move_scale > 0:
                scale = jnp.float32(ts.random_move_scale * ts.vmax)
                out[f"{t}/velocity"] = jax.random.uniform(k, (ts.N, 2), minval=-scale, maxval=scale, dtype=jnp.float32) / scale
    births, key = jax.random.split(key)
    for t, k in zip(env.types, jax.random.split(births, n)):
        if t in env._policy_lifecycle_rng_types:
            stage = "policy" if t in env._policy_birth_types else "differentiate"
            out |= {f"{t}/{stage}/{name}": v for name, v in birth_draws(env, jax.random.split(k)[0], t, dtype[t]).items()}
    fold, key = jax.random.split(key)
    if env._has_step_perturbations:
        step = jnp.asarray(state.step_idx, dtype=jnp.uint32)
        for t, k in zip(env.types, jax.random.split(jax.random.fold_in(fold, step), n)):
            ts = env.type_static[t]
            killed, died, _, divides, _, pulse = jax.random.split(k, 6)
            uniform = lambda q: jax.random.uniform(q, (ts.N,))
            if ts.sus_surface_idx.shape[0]:
                out[f"{t}/killed"] = uniform(killed)
            if ts.death_prob > 0:
                out[f"{t}/died"] = uniform(died)
            if ts.prolif_prob > 0:
                out[f"{t}/divides"] = uniform(divides)
                out |= {f"{t}/growth/{name}": v for name, v in birth_draws(env, divides, t, jnp.float32).items()}
            if ts.pulse_enabled:
                change, rank, spawn, _, interval = jax.random.split(pulse, 5)
                integer = lambda q, lo, hi: jax.random.randint(q, (), int(lo), int(hi) + 1, jnp.int32).astype(jnp.float32)
                out[f"{t}/pulse"] = jnp.stack([integer(change, ts.pulse_delta_min, ts.pulse_delta_max),
                                               integer(interval, ts.pulse_interval_min, ts.pulse_interval_max),
                                               state.pulse_next_step[t].astype(jnp.float32)])
                out[f"{t}/pulse/rank"] = uniform(rank)
                out[f"{t}/pulse/position"] = jax.random.uniform(jax.random.split(spawn, 3)[0], (ts.N, 2), dtype=jnp.float32)
    if env.world_static.has_environment_noise:
        out["noise"] = jax.random.normal(jax.random.split(key)[0], state.fields.shape, jnp.float32)
    return out


def cue_schedule(spec, key):
    """The random timing of an external field, from the key that fixes it for the whole rollout."""
    p = dict(spec.cfg.params)
    if p.get("mode") == "random_steps":
        values, intervals = jax.random.split(key, 2)
        return jnp.stack([jax.random.uniform(values, (p["k"],), minval=p["min_value"], maxval=p["max_value"], dtype=jnp.float32),
                          jnp.cumsum(jax.random.randint(intervals, (p["k"],), p["min_interval"], p["max_interval"] + 1))])
    if "pulse_count" in p:
        return spec.fn.__globals__["pulse_schedule"](key, **p)
    return jnp.zeros((0,))


class Record:
    """Arrays under the names that training gives them."""

    def __init__(self, **values):
        self.__dict__.update(values)

    def replace(self, **values):
        return Record(**(self.__dict__ | values))


def global_terms(env):
    return sorted(name for name, term in env.cfg.rewards.terms.items() if term.scope == "global")


def global_reward(env, last, rows):
    """The global reward of every step of one rollout, as training receives it at its end.

    Some rewards depend on what cells did earlier. The task then recomputes them from the whole rollout."""
    from biomarl.rewards.episode import build_episode_reward_fn
    terms = rows.pop("reward/terms")
    hook = build_episode_reward_fn(env.cfg, reward_registry=env.reward_registry)
    total = terms.sum(axis=-1)
    if hook is not None:
        steps, alone = terms.shape[0], sum(term.scope != "global" for term in env.cfg.rewards.terms.values())
        cells = {t: Record(**{k: rows.pop(f"reward/{t}/{k}")[:, None] for k in ("obs", "alive", "life_id", "actions", "post_pos", "critic_extras")},
                           alive_last=last.pops[t].alive[None], life_id_last=last.pops[t].life_id[None],
                           rewards=jnp.zeros((steps, 1, env.type_static[t].N)), reward_terms=jnp.zeros((steps, 1, env.type_static[t].N, alone)))
                 for t in env.types if env.type_static[t].trainable}
        shared = Record(rewards=total[:, None], reward_terms=terms[:, None], episode_diagnostics={}, done_env=jnp.zeros((steps, 1), bool))
        ended = jax.tree_util.tree_map(lambda v: v[None], last)
        total = hook(cells, shared, ended)[1].rewards[:, 0]
    return rows | {"reward": total.astype(jnp.float32)}


def stepper(run, full, height=None):
    env, adapters, params = load(run, height)
    trained = [t for t in env.types if env.type_static[t].trainable]
    names = global_terms(env)
    history = full and not height and any(env.reward_registry.resolve(n, q).episode_builder for n, q in env.cfg.rewards.terms.items())
    pack = {t: env.agent_critic_feature_packer(t) for t in trained} if history else {}

    def step(state, key):
        obs, population = env._observe_pack(state), env.population_pack(state)
        actions, row = {}, {}
        for i, t in enumerate(env.types):
            pop, ts = state.pops[t], env.type_static[t]
            row |= {f"{t}/alive": pop.alive, f"{t}/pos": pop.pos}
            if full:
                rank = jnp.where(jnp.arange(ts.N) < pop.alive_count, pop.alive_idx, -1)
                free = jnp.where(jnp.arange(ts.N) < state.freelist[t].top, state.freelist[t].stack, -1)
                row |= {f"{t}/order": rank, f"{t}/free": free, f"{t}/surf": pop.biochem.surf, f"{t}/sec": pop.biochem.sec,
                        f"{t}/since_division": pop.division_elapsed, f"{t}/since_birth": pop.death_elapsed}
            if t not in trained:
                continue
            policy, variables = adapters[t]._policy, {"params": params[t]}
            actions[t], _ = policy.apply(variables, obs[t], pop.biochem.tf, pop.biochem.rec, population_vec=population,
                                         rng=jax.random.fold_in(key, i), method=GenericPolicy.actor_sample)
            if full:
                heads = policy.apply(variables, obs[t], pop.biochem.tf, pop.biochem.rec,
                                     method=lambda m, o, f, r: m._actor_heads(m._actor_latent(o, f, r)[0]))
                row |= {f"{t}/obs": obs[t], f"{t}/tf": pop.biochem.tf, f"{t}/act": actions[t]}
                row |= {f"{t}/net/{h}": v for h, v in zip(HEADS, heads) if h and v is not None}
        if full:
            row |= {"fields": state.fields, "texture": state.field_spatial_noise_factor,
                    "overflow": jnp.asarray(False if state.cache.geometry_overflow is None else state.cache.geometry_overflow)}
            row |= {f"draw/{k}": v for k, v in draws(env, state, {t: a.dtype for t, a in actions.items()}).items()}
        else:
            level = state.fields.mean(axis=(1, 2))
            row |= {"level": level, "unevenness": state.fields.std(axis=(1, 2)) / jnp.maximum(level, 1e-9)}
        after = env.step_core(state, actions)
        if full and not height:                          # a taller world would change what the reward measures
            _, terms = compose_global_reward(env.cfg.rewards.terms, env._build_reward_signals(after), env.types, env.agents,
                                             schedule_step_idx=jnp.int32(10**9), burn_in_step_idx=after.step_idx,
                                             burn_in_steps=env.cfg.rewards.burn_in_steps, reward_registry=env.reward_registry)
            row["reward/terms"] = jnp.stack([terms[name] for name in names])
        row = jax.tree_util.tree_map(lambda v: v.astype(jnp.float32), row)
        for t in pack:
            row |= {f"reward/{t}/obs": obs[t], f"reward/{t}/alive": state.pops[t].alive, f"reward/{t}/life_id": state.pops[t].life_id,
                    f"reward/{t}/actions": actions[t], f"reward/{t}/post_pos": after.pops[t].pos, f"reward/{t}/critic_extras": pack[t](state)}
        return after, row
    return env, step


def main():
    height = option("--height")
    mode, run, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    training = json.loads((run / "configs/training.json").read_text())
    horizon = int(training.get("horizon") or training["wandb_config"]["training"]["horizon"])
    rollouts = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    first = int(sys.argv[5]) if len(sys.argv) > 5 else 0     # a different first rollout gives fresh random numbers
    env, step = stepper(run, mode == "steps", height)

    @jax.jit
    def rollout(seed):
        _, state = env.reset(jax.random.PRNGKey(seed))
        cues = {f"cue/{i}": cue_schedule(c, jax.random.fold_in(state.exo_key, i)) for i, c in enumerate(env._exo_specs)} if env._exo_enabled else {}
        last, rows = jax.lax.scan(step, state, jax.random.split(jax.random.PRNGKey(seed + 9999), horizon))
        return last, cues | rows

    index, at = {}, 0
    with open(out.with_suffix(".bin"), "wb") as f:
        for s in range(rollouts):
            last, rows = rollout(1000 + first + s)
            for name, value in jax.device_get(global_reward(env, last, rows) if "reward/terms" in rows else rows).items():
                value = np.ascontiguousarray(value, dtype="<f4")
                index[f"{s}/{name}"] = [at, list(value.shape)]
                f.write(value.tobytes())
                at += value.size
    out.with_suffix(".json").write_text(json.dumps({"run": str(run), "rollouts": rollouts, "first": first, "steps": horizon, "arrays": index}))
    print(f"{run.parents[1].name}: {rollouts} rollouts of {horizon} steps, {4 * at / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
