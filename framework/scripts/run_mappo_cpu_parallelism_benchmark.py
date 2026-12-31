#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark MAPPO CPU throughput under different env batching and "
            "logical-device sharding settings."
        )
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    trainer = sub.add_parser("trainer", help="Measure current end-to-end MAPPO trainer throughput.")
    trainer.add_argument("--num-envs", type=int, required=True)
    trainer.add_argument("--agents-per-type", type=int, default=16)
    trainer.add_argument("--num-types", type=int, default=2)
    trainer.add_argument("--horizon", type=int, default=16)
    trainer.add_argument("--epochs", type=int, default=1)
    trainer.add_argument("--minibatch-size", type=int, default=256)
    trainer.add_argument("--hidden-dim", type=int, default=32)
    trainer.add_argument("--warmup-updates", type=int, default=1)
    trainer.add_argument("--measure-updates", type=int, default=4)
    trainer.add_argument("--seed", type=int, default=0)

    env_step = sub.add_parser("env_step", help="Measure batched env stepping throughput.")
    env_step.add_argument("--method", choices=("vmap", "pmap_vmap", "shard_map_vmap"), required=True)
    env_step.add_argument("--num-envs", type=int, required=True)
    env_step.add_argument("--agents-per-type", type=int, default=16)
    env_step.add_argument("--num-types", type=int, default=2)
    env_step.add_argument("--warmup-steps", type=int, default=3)
    env_step.add_argument("--measure-steps", type=int, default=8)
    env_step.add_argument("--seed", type=int, default=0)

    matrix = sub.add_parser("matrix", help="Run a small benchmark matrix in subprocesses.")
    matrix.add_argument("--trainer-num-envs", default="16,64,128")
    matrix.add_argument("--env-step-num-envs", default="16,64,128")
    matrix.add_argument("--pmap-device-counts", default=None)
    matrix.add_argument("--sharded-env-step-methods", default="pmap_vmap")
    matrix.add_argument("--cpus-per-task-hint", type=int, default=None)
    matrix.add_argument("--agents-per-type", type=int, default=16)
    matrix.add_argument("--num-types", type=int, default=2)
    matrix.add_argument("--horizon", type=int, default=16)
    matrix.add_argument("--epochs", type=int, default=1)
    matrix.add_argument("--minibatch-size", type=int, default=256)
    matrix.add_argument("--hidden-dim", type=int, default=32)
    matrix.add_argument("--warmup-updates", type=int, default=1)
    matrix.add_argument("--measure-updates", type=int, default=4)
    matrix.add_argument("--warmup-steps", type=int, default=3)
    matrix.add_argument("--measure-steps", type=int, default=8)
    matrix.add_argument("--output", required=True)

    return parser.parse_args()


def _import_benchmark_deps():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.config.schemas import (
        ActionsCfg,
        AgentTypeCfg,
        BiochemChannelsCfg,
        ExperimentCfg,
        PhysicsCfg,
        RewardsCfg,
        RewardsTermCfg,
        WorldCfg,
        WorldFieldCfg,
    )
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.train.mappo import MAPPOConfig, build_runner
    from biomarl.utils.validate import validate_experiment

    return {
        "jax": jax,
        "jnp": jnp,
        "np": np,
        "build_policy_ctor": build_policy_ctor,
        "ActionsCfg": ActionsCfg,
        "AgentTypeCfg": AgentTypeCfg,
        "BiochemChannelsCfg": BiochemChannelsCfg,
        "ExperimentCfg": ExperimentCfg,
        "PhysicsCfg": PhysicsCfg,
        "RewardsCfg": RewardsCfg,
        "RewardsTermCfg": RewardsTermCfg,
        "WorldCfg": WorldCfg,
        "WorldFieldCfg": WorldFieldCfg,
        "BioMAREnv": BioMAREnv,
        "MAPPOConfig": MAPPOConfig,
        "build_runner": build_runner,
        "validate_experiment": validate_experiment,
    }


def _block_until_ready(jax_mod, tree) -> None:
    for leaf in jax_mod.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _tree_map_specs(jax_mod, tree, spec):
    return jax_mod.tree_util.tree_map(lambda _: spec, tree)


def _reshape_leading_axis(jax_mod, tree, outer: int, inner: int):
    return jax_mod.tree_util.tree_map(
        lambda x: x.reshape((outer, inner) + x.shape[1:]),
        tree,
    )


def _build_experiment_cfg(num_types: int, agents_per_type: int, deps: Dict[str, Any]):
    ActionsCfg = deps["ActionsCfg"]
    AgentTypeCfg = deps["AgentTypeCfg"]
    BiochemChannelsCfg = deps["BiochemChannelsCfg"]
    ExperimentCfg = deps["ExperimentCfg"]
    PhysicsCfg = deps["PhysicsCfg"]
    RewardsCfg = deps["RewardsCfg"]
    RewardsTermCfg = deps["RewardsTermCfg"]
    WorldCfg = deps["WorldCfg"]
    WorldFieldCfg = deps["WorldFieldCfg"]
    validate_experiment = deps["validate_experiment"]

    field_names = [f"sec{i}" for i in range(max(1, num_types))]
    fields = {name: WorldFieldCfg(diffusion=0.1, decay=0.01, init="zero") for name in field_names}
    world = WorldCfg(dim=2, size=[64.0, 64.0], grid=[64, 64], fields=fields)

    tf_dim = max(4, num_types)
    types = {}
    for idx in range(num_types):
        field_name = f"sec{idx}"
        ligand = f"lig{idx}"
        receptor = f"rec{idx}"
        biochem = BiochemChannelsCfg(
            surface=[ligand],
            secreted=[field_name],
            receptors=[receptor],
            tf_dim=tf_dim,
        )
        actions = ActionsCfg(
            velocity=True,
            surface_prod_channels=[ligand],
            surface_decay_channels=[ligand],
            secreted_prod_channels=[field_name],
            secreted_decay_channels=[field_name],
            secreted_release_channels=[field_name],
            receptor_prod_channels=[receptor],
            receptor_decay_channels=[receptor],
        )
        observables = [
            f"field:{field_name}:mean",
            f"grad:{field_name}:x",
            f"grad:{field_name}:y",
            f"contact:{ligand}:mean",
            f"contactdir:{ligand}:x",
            f"contactdir:{ligand}:y",
        ]
        contact_limit = max(agents_per_type, 8)
        initial_agents = max(1, agents_per_type)
        types[f"type{idx}"] = AgentTypeCfg(
            name=f"type{idx}",
            max_agents=agents_per_type,
            min_initial=initial_agents,
            max_initial=initial_agents,
            physics=PhysicsCfg(stationary=False, vmax=5.0, drag=0.05, dt=1.0),
            biochem=biochem,
            contact=dict(radius=12.0, neighbor_limit=contact_limit, reducers=["mean", "count"]),
            observables=dict(features=observables),
            actions=actions,
        )

    rewards = RewardsCfg(terms={"survival": RewardsTermCfg(weight=0.0, scope="individual")})
    cfg = ExperimentCfg(world=world, types=types, rewards=rewards)
    return validate_experiment(cfg)


def _policy_ctor_factory(hidden_dim: int, deps: Dict[str, Any]):
    del hidden_dim
    return deps["build_policy_ctor"](kind="generic", params={})


def _metadata(deps: Dict[str, Any]) -> Dict[str, Any]:
    jax = deps["jax"]
    return {
        "hostname": platform.node(),
        "platform": jax.devices()[0].platform if jax.devices() else "none",
        "device_count": int(jax.device_count()),
        "local_device_count": int(jax.local_device_count()),
        "devices": [str(d) for d in jax.devices()],
        "cpu_count": os.cpu_count(),
        "requested_jax_num_cpu_devices": int(os.environ.get("JAX_NUM_CPU_DEVICES", "1")),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }


def run_trainer(args: argparse.Namespace) -> Dict[str, Any]:
    deps = _import_benchmark_deps()
    jax = deps["jax"]
    np = deps["np"]
    BioMAREnv = deps["BioMAREnv"]
    MAPPOConfig = deps["MAPPOConfig"]
    build_runner = deps["build_runner"]

    exp_cfg = _build_experiment_cfg(args.num_types, args.agents_per_type, deps)
    env = BioMAREnv(exp_cfg)
    cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=args.horizon,
        minibatch_size=args.minibatch_size,
        epochs=args.epochs,
        normalize_advantages=True,
        policy_compute_dtype="fp16",
        policy_dot_precision="default",
        donate_env_state=False,
        donate_trainstate=False,
        use_two_stream_rewards=False,
        num_envs=args.num_envs,
        policy_ctor=_policy_ctor_factory(args.hidden_dim, deps),
        log_to_tensorboard=False,
        log_to_wandb=False,
    )

    runner = build_runner(
        env,
        exp_cfg,
        steps=args.measure_updates,
        config=cfg,
        rng_key=jax.random.PRNGKey(args.seed),
    )
    runner_state = runner.initial_state

    t0 = time.perf_counter()
    runner_state, warm_metrics, _ = runner.run_steps(runner_state, args.warmup_updates)
    _block_until_ready(jax, warm_metrics)
    warm_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    runner_state, measure_metrics, _ = runner.run_steps(runner_state, args.measure_updates)
    _block_until_ready(jax, measure_metrics)
    measure_s = time.perf_counter() - t1

    metrics_summary = {}
    for name, values in measure_metrics.items():
        arr = np.asarray(values)
        metrics_summary[name] = {
            "shape": list(arr.shape),
            "mean": float(np.mean(arr)),
            "last_mean": float(np.mean(arr[-1])),
        }

    return {
        "mode": "trainer",
        "config": {
            "num_envs": args.num_envs,
            "agents_per_type": args.agents_per_type,
            "num_types": args.num_types,
            "horizon": args.horizon,
            "epochs": args.epochs,
            "minibatch_size": args.minibatch_size,
            "warmup_updates": args.warmup_updates,
            "measure_updates": args.measure_updates,
            "hidden_dim": args.hidden_dim,
        },
        "timings": {
            "warmup_total_s": warm_s,
            "measure_total_s": measure_s,
            "measure_seconds_per_update": measure_s / max(args.measure_updates, 1),
            "env_steps_per_second": (args.measure_updates * args.horizon * args.num_envs) / max(measure_s, 1e-9),
        },
        "metrics": metrics_summary,
        "metadata": _metadata(deps),
    }


def _zero_actions(env, deps: Dict[str, Any]):
    jnp = deps["jnp"]
    actions = {}
    for t, ts in env.type_static.items():
        width = int(sum(ts.action_dims.values()))
        actions[t] = jnp.zeros((ts.N, width), dtype=jnp.float32)
    return actions


def run_env_step(args: argparse.Namespace) -> Dict[str, Any]:
    deps = _import_benchmark_deps()
    jax = deps["jax"]
    jnp = deps["jnp"]
    np = deps["np"]
    BioMAREnv = deps["BioMAREnv"]

    exp_cfg = _build_experiment_cfg(args.num_types, args.agents_per_type, deps)
    env = BioMAREnv(exp_cfg)
    D = int(jax.local_device_count())
    total_envs = int(args.num_envs)
    if args.method in {"pmap_vmap", "shard_map_vmap"}:
        if total_envs % D != 0:
            raise ValueError(f"num_envs={total_envs} must be divisible by local_device_count={D}")
        envs_per_device = total_envs // D
    else:
        envs_per_device = total_envs

    def _reset_one(k):
        _, s = env.reset(k)
        return s

    zero_actions = _zero_actions(env, deps)
    zero_internal = {
        t: {
            "tf_next": jnp.zeros((env.type_static[t].N, env.type_static[t].tf_dim), dtype=jnp.float32),
            "rec_act": jnp.zeros((env.type_static[t].N, env.type_static[t].R), dtype=jnp.float32),
        }
        for t in env.types
        if env.type_static[t].trainable
    }

    def _step_local(states_local, actions_local, internal_local):
        return jax.vmap(lambda s, a, i: env.step_core_trusted(s, a, i))(
            states_local,
            actions_local,
            internal_local,
        )

    def _step_shard(states_block, actions_block, internal_block):
        states_local = jax.tree_util.tree_map(lambda x: x[0], states_block)
        actions_local = jax.tree_util.tree_map(lambda x: x[0], actions_block)
        internal_local = jax.tree_util.tree_map(lambda x: x[0], internal_block)
        next_states = _step_local(states_local, actions_local, internal_local)
        return jax.tree_util.tree_map(lambda x: jnp.expand_dims(x, axis=0), next_states)

    if args.method == "vmap":
        keys = jax.random.split(jax.random.PRNGKey(args.seed), total_envs)
        reset_fn = jax.jit(jax.vmap(_reset_one))
        states = reset_fn(keys)
        actions = {
            t: jnp.broadcast_to(a[None, ...], (total_envs,) + a.shape)
            for t, a in zero_actions.items()
        }
        internal = {
            t: {
                name: jnp.broadcast_to(v[None, ...], (total_envs,) + v.shape)
                for name, v in block.items()
            }
            for t, block in zero_internal.items()
        }
        step_fn = jax.jit(_step_local)
    elif args.method == "pmap_vmap":
        keys = jax.random.split(jax.random.PRNGKey(args.seed), total_envs).reshape(D, envs_per_device, 2)
        reset_local = jax.vmap(_reset_one)
        reset_fn = jax.pmap(reset_local)
        states = reset_fn(keys)
        actions = {
            t: jnp.broadcast_to(a[None, None, ...], (D, envs_per_device) + a.shape)
            for t, a in zero_actions.items()
        }
        internal = {
            t: {
                name: jnp.broadcast_to(v[None, None, ...], (D, envs_per_device) + v.shape)
                for name, v in block.items()
            }
            for t, block in zero_internal.items()
        }
        step_fn = jax.pmap(_step_local)
    else:
        mesh = jax.sharding.Mesh(np.array(jax.devices()), ("device",))
        partition = jax.sharding.PartitionSpec("device")
        sharding = jax.sharding.NamedSharding(mesh, partition)

        keys = jax.random.split(jax.random.PRNGKey(args.seed), total_envs)
        reset_fn = jax.jit(jax.vmap(_reset_one))
        states = _reshape_leading_axis(jax, reset_fn(keys), D, envs_per_device)
        state_specs = _tree_map_specs(jax, states, partition)
        state_shardings = _tree_map_specs(jax, states, sharding)
        states = jax.device_put(states, state_shardings)
        actions = {
            t: jax.device_put(
                jnp.broadcast_to(a[None, None, ...], (D, envs_per_device) + a.shape),
                sharding,
            )
            for t, a in zero_actions.items()
        }
        internal = {
            t: {
                name: jax.device_put(
                    jnp.broadcast_to(v[None, None, ...], (D, envs_per_device) + v.shape),
                    sharding,
                )
                for name, v in block.items()
            }
            for t, block in zero_internal.items()
        }
        step_fn = jax.jit(
            jax.shard_map(
                _step_shard,
                mesh=mesh,
                in_specs=(
                    state_specs,
                    _tree_map_specs(jax, actions, partition),
                    _tree_map_specs(jax, internal, partition),
                ),
                out_specs=state_specs,
            )
        )

    for _ in range(args.warmup_steps):
        states = step_fn(states, actions, internal)
        _block_until_ready(jax, states)

    times = []
    for _ in range(args.measure_steps):
        t0 = time.perf_counter()
        states = step_fn(states, actions, internal)
        _block_until_ready(jax, states)
        times.append(time.perf_counter() - t0)

    return {
        "mode": "env_step",
        "method": args.method,
        "config": {
            "num_envs": total_envs,
            "envs_per_device": envs_per_device,
            "agents_per_type": args.agents_per_type,
            "num_types": args.num_types,
            "warmup_steps": args.warmup_steps,
            "measure_steps": args.measure_steps,
        },
        "timings": {
            "per_step_times_s": times,
            "mean_step_s": float(np.mean(times)),
            "std_step_s": float(np.std(times)) if len(times) > 1 else 0.0,
            "env_steps_per_second": total_envs / max(float(np.mean(times)), 1e-9),
        },
        "metadata": _metadata(deps),
    }


def run_matrix(args: argparse.Namespace) -> Dict[str, Any]:
    from biomarl.perf.cpu_parallelism import (
        default_pmap_device_counts,
        parse_int_csv,
        parse_method_csv,
        unique_positive,
    )

    trainer_envs = unique_positive(parse_int_csv(args.trainer_num_envs))
    env_step_envs = unique_positive(parse_int_csv(args.env_step_num_envs))
    sharded_methods = parse_method_csv(args.sharded_env_step_methods)
    if args.pmap_device_counts is None:
        pmap_device_counts = default_pmap_device_counts(args.cpus_per_task_hint)
    else:
        pmap_device_counts = unique_positive(parse_int_csv(args.pmap_device_counts))

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).resolve()
    base_env = os.environ.copy()
    base_env.setdefault("MPLCONFIGDIR", str((_repo_root() / ".mpl-cache").resolve()))
    Path(base_env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    base_env["OMP_NUM_THREADS"] = "1"
    base_env["MKL_NUM_THREADS"] = "1"
    base_env["OPENBLAS_NUM_THREADS"] = "1"

    def _run_point(device_count: int, cli_args: list[str]) -> Dict[str, Any]:
        child_env = dict(base_env)
        child_env["JAX_NUM_CPU_DEVICES"] = str(device_count)
        proc = subprocess.run(
            [sys.executable, str(script_path), *cli_args],
            cwd=str(_repo_root()),
            env=child_env,
            check=True,
            capture_output=True,
            text=True,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        payload = json.loads(lines[-1])
        payload["requested_jax_num_cpu_devices"] = device_count
        return payload

    results = []
    for num_envs in trainer_envs:
        results.append(
            _run_point(
                1,
                [
                    "trainer",
                    "--num-envs",
                    str(num_envs),
                    "--agents-per-type",
                    str(args.agents_per_type),
                    "--num-types",
                    str(args.num_types),
                    "--horizon",
                    str(args.horizon),
                    "--epochs",
                    str(args.epochs),
                    "--minibatch-size",
                    str(args.minibatch_size),
                    "--hidden-dim",
                    str(args.hidden_dim),
                    "--warmup-updates",
                    str(args.warmup_updates),
                    "--measure-updates",
                    str(args.measure_updates),
                ],
            )
        )

    for num_envs in env_step_envs:
        results.append(
            _run_point(
                1,
                [
                    "env_step",
                    "--method",
                    "vmap",
                    "--num-envs",
                    str(num_envs),
                    "--agents-per-type",
                    str(args.agents_per_type),
                    "--num-types",
                    str(args.num_types),
                    "--warmup-steps",
                    str(args.warmup_steps),
                    "--measure-steps",
                    str(args.measure_steps),
                ],
            )
        )
        for device_count in pmap_device_counts:
            if num_envs % device_count != 0:
                continue
            for method in sharded_methods:
                results.append(
                    _run_point(
                        device_count,
                        [
                            "env_step",
                            "--method",
                            method,
                            "--num-envs",
                            str(num_envs),
                            "--agents-per-type",
                            str(args.agents_per_type),
                            "--num-types",
                            str(args.num_types),
                            "--warmup-steps",
                            str(args.warmup_steps),
                            "--measure-steps",
                            str(args.measure_steps),
                        ],
                    )
                )

    payload = {
        "schema_version": 1,
        "hostname": platform.node(),
        "cpus_per_task_hint": args.cpus_per_task_hint,
        "trainer_num_envs": list(trainer_envs),
        "env_step_num_envs": list(env_step_envs),
        "pmap_device_counts": list(pmap_device_counts),
        "sharded_env_step_methods": list(sharded_methods),
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "mode": "matrix",
        "output": str(output_path),
        "result_count": len(results),
        "trainer_num_envs": list(trainer_envs),
        "env_step_num_envs": list(env_step_envs),
        "pmap_device_counts": list(pmap_device_counts),
        "sharded_env_step_methods": list(sharded_methods),
    }


def main() -> None:
    args = _parse_args()
    if args.mode == "trainer":
        result = run_trainer(args)
    elif args.mode == "env_step":
        result = run_env_step(args)
    else:
        result = run_matrix(args)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
