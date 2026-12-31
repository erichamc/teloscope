#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the independently attributable core performance candidates.

The script is intentionally source-tree agnostic: select a BioMARL snapshot by
placing it first on ``PYTHONPATH``.  ``micro`` compares old and proposed kernels
inside one process, while ``training`` measures the imported source snapshot's
end-to-end GenericPolicy MAPPO update.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np

import biomarl
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.perturbations import (
    PolicyMutationState,
    init_policy_mutation_state,
)
from biomarl.perf.benchmarks import _build_experiment_cfg
from biomarl.train.mappo import (
    MAPPOConfig,
    ValueNormState,
    _global_norm,
    _value_norm_denormalize,
    _value_norm_normalize,
    build_runner,
)


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _cost_value(cost: Any, *names: str) -> float:
    if isinstance(cost, (list, tuple)):
        cost = cost[0] if cost else {}
    if not isinstance(cost, Mapping):
        return 0.0
    for name in names:
        if name in cost:
            return float(cost[name])
    return 0.0


def _memory_value(memory: Any, name: str) -> int:
    return int(getattr(memory, name, 0) or 0)


def _compile_and_measure(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    warmups: int,
    repeats: int,
) -> tuple[dict[str, Any], Any]:
    started = time.perf_counter()
    lowered = jax.jit(fn).lower(*args)
    lower_ms = (time.perf_counter() - started) * 1_000.0
    started = time.perf_counter()
    compiled = lowered.compile()
    compile_ms = (time.perf_counter() - started) * 1_000.0

    output = None
    for _ in range(warmups):
        output = compiled(*args)
        _block_tree(output)

    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        output = compiled(*args)
        _block_tree(output)
        samples.append((time.perf_counter() - started) * 1_000.0)

    cost = compiled.cost_analysis()
    memory = compiled.memory_analysis()
    result = {
        "lower_ms": lower_ms,
        "compile_ms": compile_ms,
        "runtime_ms": {
            "median": statistics.median(samples),
            "mean": statistics.fmean(samples),
            "std": statistics.pstdev(samples),
            "samples": samples,
        },
        "compiled_cost": {
            "flops": _cost_value(cost, "flops"),
            "bytes_accessed": _cost_value(cost, "bytes accessed", "bytes_accessed"),
            "bytes_accessed_out": _cost_value(
                cost,
                "bytes accessedout{}",
                "bytes accessed out",
            ),
            "transcendentals": _cost_value(cost, "transcendentals"),
            "argument_size_in_bytes": _memory_value(memory, "argument_size_in_bytes"),
            "output_size_in_bytes": _memory_value(memory, "output_size_in_bytes"),
            "temp_size_in_bytes": _memory_value(memory, "temp_size_in_bytes"),
        },
    }
    return result, output


def _allclose(a: Any, b: Any, *, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    leaves_a = jax.tree_util.tree_leaves(a)
    leaves_b = jax.tree_util.tree_leaves(b)
    if len(leaves_a) != len(leaves_b):
        return False
    return all(
        np.allclose(np.asarray(x), np.asarray(y), rtol=rtol, atol=atol, equal_nan=True)
        for x, y in zip(leaves_a, leaves_b)
    )


def _pair(
    name: str,
    baseline_fn: Callable[..., Any],
    optimized_fn: Callable[..., Any],
    args: tuple[Any, ...],
    *,
    warmups: int,
    repeats: int,
    equivalent: Callable[[Any, Any], bool] | None = None,
) -> dict[str, Any]:
    print(f"BENCHMARK_START case={name} variant=baseline", flush=True)
    baseline, baseline_out = _compile_and_measure(
        baseline_fn,
        args,
        warmups=warmups,
        repeats=repeats,
    )
    print(f"BENCHMARK_START case={name} variant=optimized", flush=True)
    optimized, optimized_out = _compile_and_measure(
        optimized_fn,
        args,
        warmups=warmups,
        repeats=repeats,
    )
    baseline_median = baseline["runtime_ms"]["median"]
    optimized_median = optimized["runtime_ms"]["median"]
    speedup = baseline_median / optimized_median if optimized_median > 0 else None
    equivalent_result = (
        equivalent(baseline_out, optimized_out)
        if equivalent is not None
        else _allclose(baseline_out, optimized_out)
    )
    result = {
        "name": name,
        "baseline": baseline,
        "optimized": optimized,
        "runtime_speedup": speedup,
        "equivalent": bool(equivalent_result),
    }
    print(
        f"BENCHMARK_DONE case={name} speedup={speedup:.4f} "
        f"equivalent={equivalent_result}",
        flush=True,
    )
    return result


def _reward_case(agent_count: int, warmups: int, repeats: int) -> dict[str, Any]:
    cfg = _build_experiment_cfg(2, agent_count)
    env = BioMAREnv(cfg)
    _, state = env.reset(jax.random.PRNGKey(1))

    def baseline_fn(s):
        return env._compute_rewards(s)

    if not hasattr(env, "_compute_reward_packs"):
        return {"name": "packed_rewards", "unsupported": True}

    def optimized_fn(s):
        return env._compute_reward_packs(s)

    def equivalent(old, new):
        old_rewards, old_terms = old
        new_rewards, new_terms = new
        individual_names = tuple(sorted(old_terms))
        for type_name in env.types:
            names = tuple(f"{type_name}:{i:05d}" for i in range(env.type_static[type_name].N))
            old_total = np.stack([np.asarray(old_rewards[name]) for name in names])
            if not np.allclose(old_total, np.asarray(new_rewards[type_name])):
                return False
            if individual_names:
                old_term = np.stack(
                    [
                        np.stack([np.asarray(old_terms[term][name]) for name in names])
                        for term in individual_names
                    ],
                    axis=-1,
                )
                if not np.allclose(old_term, np.asarray(new_terms[type_name])):
                    return False
        return True

    return _pair(
        "packed_rewards",
        baseline_fn,
        optimized_fn,
        (state,),
        warmups=warmups,
        repeats=repeats,
        equivalent=equivalent,
    )


def _population_buffer_cases(
    shape: tuple[int, int, int, int],
    warmups: int,
    repeats: int,
) -> list[dict[str, Any]]:
    T, E, N, P = shape
    key_pop, key_mask, key_idx = jax.random.split(jax.random.PRNGKey(2), 3)
    shared = jax.random.normal(key_pop, (T, E, P), dtype=jnp.float16)
    alive = jax.random.bernoulli(key_mask, 0.8, (T, E, N))
    sample_count = min(T * E * N, max(1024, T * E * N // 4))
    indices = jax.random.randint(key_idx, (sample_count,), 0, T * E * N)

    def record_baseline(pop, mask, _indices):
        return jnp.where(mask[..., None], pop[:, :, None, :], jnp.zeros((), pop.dtype))

    def record_optimized(pop, _mask, _indices):
        return pop

    record = _pair(
        "shared_population_record",
        record_baseline,
        record_optimized,
        (shared, alive, indices),
        warmups=warmups,
        repeats=repeats,
        equivalent=lambda _old, _new: True,
    )
    record["shape"] = {"T": T, "E": E, "N": N, "P": P}

    full = record_baseline(shared, alive, indices)

    def gather_baseline(pop_full, _shared, _mask, idx):
        return pop_full.reshape(T * E * N, P)[idx]

    def gather_optimized(_pop_full, pop_shared, mask, idx):
        rows = pop_shared.reshape(T * E, P)[idx // N]
        alive_rows = mask.reshape(T * E * N)[idx]
        return jnp.where(alive_rows[:, None], rows, jnp.zeros_like(rows))

    gather = _pair(
        "shared_population_minibatch",
        gather_baseline,
        gather_optimized,
        (full, shared, alive, indices),
        warmups=warmups,
        repeats=repeats,
    )
    gather["sample_count"] = sample_count
    return [record, gather]


def _reward_term_case(
    shape: tuple[int, int, int, int],
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    T, E, N, R = shape
    key_terms, key_alive = jax.random.split(jax.random.PRNGKey(3))
    terms = jax.random.normal(key_terms, shape, dtype=jnp.float32)
    alive = jax.random.bernoulli(key_alive, 0.75, (T, E, N))

    def baseline_fn(term_values, mask):
        return term_values * mask[..., None]

    def optimized_fn(term_values, mask):
        return jnp.sum(term_values * mask[..., None], axis=2)

    def equivalent(old, new):
        return np.allclose(
            np.asarray(old).sum(axis=2),
            np.asarray(new),
            rtol=1e-5,
            atol=1e-5,
        )

    result = _pair(
        "reduced_reward_terms",
        baseline_fn,
        optimized_fn,
        (terms, alive),
        warmups=warmups,
        repeats=repeats,
        equivalent=equivalent,
    )
    result["shape"] = {"T": T, "E": E, "N": N, "R": R}
    return result


def _generic_policy_fixture(batch_size: int):
    dims = {
        "surface_prod": 4,
        "surface_decay": 4,
        "secreted_prod": 4,
        "secreted_decay": 4,
        "secreted_release": 4,
        "field_endocytosis": 4,
        "receptor_prod": 4,
        "receptor_decay": 4,
        "p_birth": 1,
        "p_differentiate": 3,
        "p_die": 1,
        "vel": 2,
    }
    policy = GenericPolicy(
        dims=dims,
        tf_dim=8,
        rec_dim=4,
        move_dim=2,
        spatial_dim=2,
        rec_activation_hidden=(32, 32),
        policy_hidden=(128, 128),
        value_hidden=(128, 128),
        differentiate_child_types=("B", "C", "D"),
        compute_dtype="fp32",
        dot_precision="default",
    )
    key = jax.random.PRNGKey(4)
    obs = jax.random.normal(key, (batch_size, 16), dtype=jnp.float32)
    tf = jax.random.normal(jax.random.fold_in(key, 1), (batch_size, 8), dtype=jnp.float32)
    rec = jnp.abs(
        jax.random.normal(jax.random.fold_in(key, 2), (batch_size, 4), dtype=jnp.float32)
    )
    pop = jax.random.normal(jax.random.fold_in(key, 3), (batch_size, 128), dtype=jnp.float32)
    mutation = init_policy_mutation_state(batch_size, dtype=jnp.float32)
    variables = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=mutation,
        rng=jax.random.fold_in(key, 4),
    )
    return policy, variables, obs, tf, rec, pop, mutation, jax.random.fold_in(key, 5)


def _policy_cases(batch_size: int, warmups: int, repeats: int) -> list[dict[str, Any]]:
    policy, variables, obs, tf, rec, pop, mutation, key = _generic_policy_fixture(batch_size)
    args = (variables, obs, tf, rec, pop, mutation, key)

    def full_bootstrap(v, o, t, r, p, m, k):
        _actions, value, _outputs = policy.apply(
            v,
            o,
            t,
            r,
            population_vec=p,
            policy_mutation=m,
            rng=k,
        )
        return value

    def value_bootstrap(v, o, t, r, p, m, _k):
        def value_method(module, obs_values, tf_values, _rec_values, pop_values, mutation_values):
            value_input = module._value_input(
                obs_values,
                tf_values,
                pop_values,
                policy_mutation=mutation_values,
            )
            return module.value_fn(value_input).astype(jnp.float32)

        return policy.apply(
            v,
            o,
            t,
            r,
            p,
            m,
            method=value_method,
        )

    bootstrap = _pair(
        "value_only_bootstrap",
        full_bootstrap,
        value_bootstrap,
        args,
        warmups=warmups,
        repeats=repeats,
    )
    return [bootstrap]


def _value_norm_case(size: int, warmups: int, repeats: int) -> dict[str, Any]:
    values = jax.random.normal(jax.random.PRNGKey(5), (size,), dtype=jnp.float32)
    state = ValueNormState.create(dtype=jnp.float32)
    state = state.replace(
        running_mean=jnp.asarray(3.0, dtype=jnp.float32),
        running_mean_sq=jnp.asarray(11.0, dtype=jnp.float32),
        debiasing_term=jnp.asarray(1.0, dtype=jnp.float32),
    )

    def baseline_fn(v, s):
        return _value_norm_denormalize(
            s,
            _value_norm_normalize(s, v, 1e-5, 1e-2),
            1e-5,
            1e-2,
        )

    def optimized_fn(v, _s):
        return v

    return _pair(
        "value_norm_roundtrip",
        baseline_fn,
        optimized_fn,
        (values, state),
        warmups=warmups,
        repeats=repeats,
        equivalent=lambda old, new: np.allclose(old, new, rtol=1e-5, atol=1e-5),
    )


def _target_kl_cases(width: int, warmups: int, repeats: int) -> list[dict[str, Any]]:
    key_x, key_w1, key_w2 = jax.random.split(jax.random.PRNGKey(6), 3)
    x = jax.random.normal(key_x, (width, width), dtype=jnp.float32)
    params = {
        "w1": jax.random.normal(key_w1, (width, width), dtype=jnp.float32) / np.sqrt(width),
        "w2": jax.random.normal(key_w2, (width, width), dtype=jnp.float32) / np.sqrt(width),
    }

    def loss_fn(p, inputs):
        hidden = jnp.tanh(inputs @ p["w1"])
        output = hidden @ p["w2"]
        loss = jnp.mean(jnp.square(output))
        approx_kl = jnp.mean(jnp.abs(output))
        return loss, approx_kl

    def baseline_fn(p, inputs, threshold):
        (loss, approx_kl), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, inputs)
        rejected = approx_kl > threshold
        grad_norm = _global_norm(grads)
        return loss, approx_kl, rejected, jnp.where(rejected, 0.0, grad_norm)

    def optimized_fn(p, inputs, threshold):
        loss, pullback, approx_kl = jax.vjp(loss_fn, p, inputs, has_aux=True)
        rejected = approx_kl > threshold
        grads = jax.lax.cond(
            rejected,
            lambda _: jax.tree_util.tree_map(jnp.zeros_like, p),
            lambda _: pullback(jnp.asarray(1.0, loss.dtype))[0],
            operand=None,
        )
        return loss, approx_kl, rejected, _global_norm(grads)

    return [
        _pair(
            "target_kl_rejected_backward",
            baseline_fn,
            optimized_fn,
            (params, x, jnp.asarray(-1.0, dtype=jnp.float32)),
            warmups=warmups,
            repeats=repeats,
        ),
        _pair(
            "target_kl_accepted_backward",
            baseline_fn,
            optimized_fn,
            (params, x, jnp.asarray(1e9, dtype=jnp.float32)),
            warmups=warmups,
            repeats=repeats,
        ),
    ]


def _gradient_scan_case(width: int, warmups: int, repeats: int) -> dict[str, Any]:
    grads = tuple(
        jax.random.normal(
            jax.random.fold_in(jax.random.PRNGKey(7), i),
            (width, width),
            dtype=jnp.float32,
        )
        for i in range(12)
    )

    def baseline_fn(tree):
        norm = _global_norm(tree)
        finite = jax.tree_util.tree_reduce(
            lambda acc, x: acc & jnp.all(jnp.isfinite(x)),
            tree,
            initializer=jnp.bool_(True),
        )
        return norm, jnp.isfinite(norm) & finite

    def optimized_fn(tree):
        norm = _global_norm(tree)
        return norm, jnp.isfinite(norm)

    return _pair(
        "gradient_finiteness_scan",
        baseline_fn,
        optimized_fn,
        (grads,),
        warmups=warmups,
        repeats=repeats,
    )


def _population_moment_case(
    agent_count: int,
    feature_count: int,
    reward_feature_count: int,
    warmups: int,
    repeats: int,
) -> dict[str, Any]:
    key_dynamic, key_alive, key_rewards = jax.random.split(jax.random.PRNGKey(9), 3)
    dynamic = jax.random.normal(
        key_dynamic,
        (agent_count, feature_count),
        dtype=jnp.float32,
    )
    alive = jax.random.bernoulli(key_alive, 0.75, (agent_count,))
    reward_values = jax.random.normal(
        key_rewards,
        (reward_feature_count,),
        dtype=jnp.float32,
    )

    def baseline_fn(dynamic_values, alive_mask, reward_vals):
        alive_f = alive_mask.astype(jnp.float32)
        feat = jnp.concatenate(
            [
                alive_f[:, None],
                dynamic_values,
                jnp.broadcast_to(reward_vals[None, :], (agent_count, reward_vals.shape[0])),
            ],
            axis=1,
        )
        n_alive = jnp.sum(alive_f)
        safe = jnp.maximum(n_alive, 1.0)
        mean = jnp.sum(feat * alive_f[:, None], axis=0) / safe
        centered = jnp.where(alive_mask[:, None], feat - mean[None, :], 0.0)
        variance = jnp.sum(jnp.square(centered), axis=0) / safe
        return mean, jnp.maximum(variance, 0.0)

    def optimized_fn(dynamic_values, alive_mask, reward_vals):
        alive_f = alive_mask.astype(jnp.float32)
        n_alive = jnp.sum(alive_f)
        safe = jnp.maximum(n_alive, 1.0)
        mean_dynamic = jnp.sum(dynamic_values * alive_f[:, None], axis=0) / safe
        centered = jnp.where(
            alive_mask[:, None],
            dynamic_values - mean_dynamic[None, :],
            0.0,
        )
        var_dynamic = jnp.sum(jnp.square(centered), axis=0) / safe
        has_alive = (n_alive > 0).astype(jnp.float32)[None]
        mean = jnp.concatenate([has_alive, mean_dynamic, reward_vals * has_alive[0]])
        variance = jnp.concatenate(
            [jnp.zeros((1,), jnp.float32), jnp.maximum(var_dynamic, 0.0), jnp.zeros_like(reward_vals)]
        )
        return mean, variance

    return _pair(
        "analytic_population_constants",
        baseline_fn,
        optimized_fn,
        (dynamic, alive, reward_values),
        warmups=warmups,
        repeats=repeats,
        equivalent=lambda old, new: np.allclose(old, new, rtol=1e-5, atol=1e-6),
    )


def _last_observation_case(agent_count: int, warmups: int, repeats: int) -> dict[str, Any]:
    cfg = _build_experiment_cfg(2, agent_count)
    env = BioMAREnv(cfg)
    E = 4
    keys = jax.random.split(jax.random.PRNGKey(10), E)
    reset_batched = jax.jit(jax.vmap(lambda key: env.reset(key)[1]))
    states = reset_batched(keys)
    observe = jax.vmap(lambda state: env._observe_pack(state))
    existing = observe(states)

    def baseline_fn(env_states, _existing):
        return observe(env_states)

    def optimized_fn(_env_states, existing_obs):
        return existing_obs

    return _pair(
        "unused_last_observation",
        baseline_fn,
        optimized_fn,
        (states, existing),
        warmups=warmups,
        repeats=repeats,
    )


def run_micro(scale: str, warmups: int, repeats: int) -> list[dict[str, Any]]:
    if scale == "small":
        agents, T, E, P, R, policy_batch, matrix_width = 64, 16, 4, 138, 8, 256, 128
    else:
        agents, T, E, P, R, policy_batch, matrix_width = 128, 64, 16, 276, 10, 2048, 256

    results = [_reward_case(agents, warmups, repeats)]
    results.extend(
        _population_buffer_cases((T, E, agents, P), warmups, repeats)
    )
    results.append(
        _reward_term_case((T, E, agents, R), warmups, repeats)
    )
    results.extend(_policy_cases(policy_batch, warmups, repeats))
    results.append(_value_norm_case(T * E * agents, warmups, repeats))
    results.extend(_target_kl_cases(matrix_width, warmups, repeats))
    results.append(_gradient_scan_case(matrix_width, warmups, repeats))
    results.append(
        _population_moment_case(agents * 4, 128, 25, warmups, repeats)
    )
    results.append(_last_observation_case(agents, warmups, repeats))
    return results


def run_training(scale: str, warmups: int, repeats: int) -> dict[str, Any]:
    if scale == "small":
        agents, num_envs, horizon, minibatch = 32, 2, 8, 256
    else:
        agents, num_envs, horizon, minibatch = 64, 4, 16, 1024
    cfg = _build_experiment_cfg(2, agents)
    env = BioMAREnv(cfg)
    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        entropy_coef=0.01,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=horizon,
        minibatch_size=minibatch,
        epochs=2,
        target_kl=None,
        use_two_stream_rewards=False,
        num_envs=num_envs,
        policy_compute_dtype="fp32",
        policy_dot_precision="default",
        donate_env_state=False,
        donate_trainstate=False,
    )
    started = time.perf_counter()
    runner = build_runner(
        env,
        cfg,
        steps=max(repeats + warmups + 1, 2),
        config=mappo_cfg,
        rng_key=jax.random.PRNGKey(11),
    )
    build_ms = (time.perf_counter() - started) * 1_000.0
    state = runner.initial_state

    started = time.perf_counter()
    state, metrics, _ = runner.run_steps(state, 1)
    _block_tree(metrics)
    first_update_ms = (time.perf_counter() - started) * 1_000.0

    for _ in range(max(warmups - 1, 0)):
        state, metrics, _ = runner.run_steps(state, 1)
        _block_tree(metrics)

    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        state, metrics, _ = runner.run_steps(state, 1)
        _block_tree(metrics)
        samples.append((time.perf_counter() - started) * 1_000.0)
    return {
        "name": "generic_mappo_update",
        "shape": {
            "types": 2,
            "agents_per_type": agents,
            "num_envs": num_envs,
            "horizon": horizon,
            "minibatch_size": minibatch,
            "epochs": 2,
        },
        "build_ms": build_ms,
        "first_update_ms": first_update_ms,
        "runtime_ms": {
            "median": statistics.median(samples),
            "mean": statistics.fmean(samples),
            "std": statistics.pstdev(samples),
            "samples": samples,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("micro", "training", "all"), default="all")
    parser.add_argument("--scale", choices=("small", "medium"), default="small")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--variant", default="working-tree")
    parser.add_argument("--require-backend", choices=("cpu", "gpu"), default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.require_backend is not None and jax.default_backend() != args.require_backend:
        raise RuntimeError(
            f"Required JAX backend {args.require_backend!r}, got {jax.default_backend()!r} "
            f"from devices {jax.devices()!r}."
        )
    payload = {
        "variant": args.variant,
        "biomarl_source": str(Path(biomarl.__file__).resolve()),
        "jax_version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [
            {"platform": d.platform, "kind": d.device_kind, "id": d.id}
            for d in jax.devices()
        ],
        "settings": {
            "mode": args.mode,
            "scale": args.scale,
            "warmups": args.warmups,
            "repeats": args.repeats,
        },
    }
    if args.mode in ("micro", "all"):
        payload["microbenchmarks"] = run_micro(args.scale, args.warmups, args.repeats)
    if args.mode in ("training", "all"):
        payload["training"] = run_training(args.scale, args.warmups, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"BENCHMARK_OUTPUT {args.output}", flush=True)


if __name__ == "__main__":
    main()
