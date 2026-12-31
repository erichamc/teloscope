# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Time synchronized MAPPO training updates on the canonical 0D size-control workload."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

HERE = Path(__file__).resolve().parent
INPUT = HERE / "canonical_input.json"
HORIZON = 16
EPOCHS = 2
MINIBATCH = 1024
SEEDS = (101, 211, 307, 401, 503)
UPDATES = 3


@dataclass(frozen=True)
class Case:
    types: int = 1
    founders: int = 16
    envs: int = 16
    refractory_hours: int = 16


REFERENCE = Case()
SWEEPS = {
    "types": (1, 2, 4, 8),
    "founders": (8, 16, 32, 64, 128, 256, 512),
    "envs": (1, 4, 16, 64, 256),
    "refractory_hours": (64, 32, 16, 8, 4, 2),
}


def cases():
    unique = dict.fromkeys(replace(REFERENCE, **{key: n})
                           for key, sweep in SWEEPS.items() for n in sweep)
    ordered = list(unique)
    random.Random(3741).shuffle(ordered)
    return ordered


def experiment(base, case):
    from biomarl.config.schemas import ExperimentCfg
    from biomarl.utils.validate import validate_experiment

    data = deepcopy(base)
    template = data["types"].pop("A")
    assert template["physics"].pop("dt") is None  # retired, unset archive field
    # Orthogonal type templates require one coordinate per type. Keep width fixed
    # even in the single-type runs so the policy-count sweep has equal-size actors.
    template["biochem"]["tf_dim"] = max(SWEEPS["types"])
    capacity = 3 * case.founders // 2
    assert case.founders % case.types == capacity % case.types == 0
    for i in range(case.types):
        name = chr(ord("A") + i)
        cell = deepcopy(template)
        cell.update(name=name, max_agents=capacity // case.types,
                    min_initial=case.founders // case.types, max_initial=case.founders // case.types)
        cell["actions"]["proliferation"]["min_division_time"] = case.refractory_hours
        cell["actions"]["death"]["min_death_time"] = case.refractory_hours
        cell["perturbations"]["transient_population_pulse"]["enabled"] = False
        data["types"][name] = cell

    scale = case.founders / REFERENCE.founders
    target = data["world"]["fields"]["target"]
    target["init_min"] *= scale
    target["init_max"] *= scale
    data["rewards"]["burn_in_steps"] = 0
    terms = data["rewards"]["terms"]
    assert terms.pop("proliferation")["weight"] == 0
    # One global reward on the total population across all independently trained types.
    terms["variable_population_size"].update(types=["A"], source_types=list(data["types"]),
                                             permissivity=2 * scale)
    return validate_experiment(ExperimentCfg(**data))


def metadata(backend):
    import biomarl
    import jax
    import jaxlib
    import flax
    import optax

    device, = jax.devices()
    if device.platform != backend:
        raise ValueError(f"Requested {backend}, found {device}")
    if backend == "cpu":
        hardware = subprocess.check_output(["system_profiler", "SPHardwareDataType"], text=True)
        hardware = [s.strip() for s in hardware.splitlines() if s.strip().startswith(
            ("Chip:", "Total Number of Cores:", "Memory:"))]
    else:
        hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                            "--format=csv,noheader"], text=True).strip().splitlines()
        if len(hardware) != 1 or "H200" not in hardware[0]:
            raise ValueError(f"Expected exactly one H200, got {hardware}")
    package = Path(biomarl.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package)
        if relative.parts[0] != "viz":
            digest.update(str(relative).encode() + b"\0" + path.read_bytes())
    return dict(hardware=hardware, host=platform.node(), os=platform.platform(),
                backend=backend, device=device.device_kind, python=platform.python_version(),
                jax=jax.__version__, jaxlib=jaxlib.__version__, flax=flax.__version__,
                optax=optax.__version__, job=os.getenv("SLURM_JOB_ID"),
                framework_sha256=digest.hexdigest(),
                benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest())


def run_case(source, case):
    import jax
    import numpy as np
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.train.mappo import MAPPOConfig, build_runner

    exp = experiment(source["experiment"], case)
    policy = source["policy"]
    env = BioMAREnv(exp, policy_params=policy["params"])
    cfg = MAPPOConfig(**source["training"], horizon=HORIZON, num_envs=case.envs,
                      minibatch_size=MINIBATCH, epochs=EPOCHS, target_kl=None,
                      policy_compute_dtype="fp32", policy_dot_precision="highest",
                      entropy_coef_schedule={"enabled": False}, learning_rate_schedule={"enabled": False},
                      donate_env_state=False, donate_trainstate=False, policy_ctor=build_policy_ctor(policy))
    runner = build_runner(env, exp, steps=UPDATES + 1, config=cfg, rng_key=jax.random.PRNGKey(19))
    records = []
    for seed in SEEDS:
        states, initial_env, obs, _, critic, count = runner.initial_state
        state = (states, initial_env, obs, jax.random.PRNGKey(seed), critic, count)
        # Warm this exact compiled signature; each block starts at the same policy weights.
        state, _, _ = jax.block_until_ready(runner.run_steps(state, 1))
        for update in range(UPDATES):
            start = time.perf_counter_ns()
            state, metrics, _ = jax.block_until_ready(runner.run_steps(state, 1))
            elapsed = (time.perf_counter_ns() - start) / 1e9
            final = state[1]
            founders = sum(np.asarray(mask).sum(axis=1) for mask in final.initial_alive.values())
            live = sum(np.asarray(pop.alive).sum(axis=1) for pop in final.pops.values())
            issued = np.asarray(final.next_life_id)
            births, deaths = issued - founders, issued - live
            assert np.all(founders == case.founders) and np.all(final.step_idx == HORIZON)
            assert np.all(births >= 0) and np.all(deaths >= 0)
            assert int(state[5]) == update + 2 and set(state[0]) == set(exp.types)
            assert all(int(st.step) >= (update + 2) * EPOCHS for st in (*state[0].values(), state[4]))
            for field in ("total_loss", "total_loss_global", "grad_norm", "global_reward"):
                assert np.isfinite(np.asarray(metrics[field])).all(), (case, field)
            # Trainer records post-tick counts. Replace the final frame with the reset
            # frame to obtain the exact number of live agents that acted in the rollout.
            post_cell_steps = float(np.asarray(metrics["alive_agents"], dtype=np.float64).sum()) * HORIZON
            acting_cell_steps = round(post_cell_steps) + int((founders - live).sum())
            records.append(dict(seed=seed, update=update + 2, seconds=elapsed,
                                world_steps=HORIZON * case.envs, acting_cell_steps=acting_cell_steps,
                                births=int(births.sum()), deaths=int(deaths.sum()),
                                final_alive=int(live.sum()),
                                mean_reward=float(np.asarray(metrics["global_reward"]).mean())))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-only", action="store_true", help="Collect the reference condition only")
    args = parser.parse_args()
    import jax

    meta = metadata(args.backend)
    source = json.loads(INPUT.read_text())
    for case in cases():
        experiment(source["experiment"], case)
    result = dict(metadata=meta, horizon=HORIZON, epochs=EPOCHS, minibatch=MINIBATCH, cases=[])
    if args.output.exists():
        result = json.loads(args.output.read_text())
        for key in meta.keys() - {"job"}:
            if meta[key] != result["metadata"][key]:
                raise ValueError(f"Cannot resume with a different {key}")
    finished = {Case(**row["case"]) for row in result["cases"]}
    for case in ([REFERENCE] if args.reference_only else cases()):
        if case in finished:
            continue
        print(case, flush=True)
        samples = run_case(source, case)
        result["cases"].append(dict(case=asdict(case), job=meta["job"], samples=samples))
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(args.output)
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    main()
