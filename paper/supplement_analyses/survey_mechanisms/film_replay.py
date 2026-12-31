# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the first survey world of each task with everything the renderer draws (used by filmstrips.py).

    uv run --locked --group paper python film_replay.py [tasks]

Both policies start from the same state, world 67201. Writes <task number>-checkpoint.npz (trained policy) and
-symbolic.npz with their records (.json) to the folder filmstrips of the replays (pages/cache unless TELOSCOPE_REPLAYS
names another folder). filmstrips.py --raw <that folder> draws the strips from them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pages/tools"))
import sim

SEED = 67201
OUT = sim.REPLAYS / "filmstrips"
ARMS = {"checkpoint": "neural", "symbolic": "symbolic"}


def snapshot(state, types):
    data = {"fields": state.fields}
    for kind in types:
        pop = state.pops[kind]
        for name in ("pos", "alive", "life_id", "parent_id", "division_elapsed"):
            data[f"{kind}/{name}"] = getattr(pop, name)
        data[f"{kind}/birth_parent"] = state.birth_parent[kind]
        data[f"{kind}/differentiate_parent"] = state.differentiate_parent[kind]
        # The renderer tints any cell with a mutation or action-scale mask.
        for group, masks in (("mutation", pop.mutation), ("action_scale", pop.mutation.action_scale)):
            for name in masks.__dataclass_fields__:
                if name.endswith("_mask"):
                    data[f"{kind}/{group}_{name}"] = getattr(masks, name)
    return data


def record(case):
    import jax
    import numpy as np
    from biomarl.utils.trajectory import build_frame_spec
    endpoints = sim.module("page_endpoints", HERE / "pages/tools/endpoints.py")
    loaded = sim.load(case)
    env, artifact = loaded.env, loaded.artifact
    study, horizon = endpoints.study(case), int(artifact.training_config.horizon)
    spec = asdict(build_frame_spec(env, artifact.experiment_config))
    assert env.cfg.time.step_unit == "hour" and env.cfg.time.step_duration == 1 and not any(spec["receptor_channels"].values())

    def measure(env, state, nxt, obs, actions):
        return {**(study.measure(env, state, nxt, obs, actions) if study else {}),
                **{"film/" + k: v for k, v in snapshot(nxt, env.types).items()}}

    _, key = jax.random.split(jax.random.PRNGKey(SEED))
    initial = jax.device_get(jax.jit(lambda: env.reset(key)[1])())
    state = hashlib.sha256()
    for path, value in jax.tree_util.tree_flatten_with_path(initial)[0]:
        value = np.asarray(value)
        row = [jax.tree_util.keystr(path), str(value.dtype), list(value.shape),
               hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()]
        state.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
    first = snapshot(initial, env.types)
    source = {line.split(": ")[0]: line.split(": ")[1].strip() for line in (sim.run_folder(case) / "run.yaml").read_text().splitlines()
              if line.startswith("source_run: ")}["source_run"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, arm in ARMS.items():
        simulate = loaded.simulation.make_simulation(env, artifact, SimpleNamespace(measure=measure), "native",
                                                     None if arm == "neural" else loaded.symbolic, horizon)
        series = jax.device_get(simulate(SEED))
        score = float(endpoints.objective(case, series))
        sim.save(OUT / f"{case}-{name}.npz", **{k: np.concatenate((v[None], series["film/" + k])) for k, v in first.items()})
        policy = None if arm == "neural" else sim.digest(loaded.symbolic.__file__)
        (OUT / f"{case}-{name}.json").write_text(json.dumps(dict(
            seed=SEED, horizon=horizon, checkpoint=source, policy_sha256=policy, reset_sha256=state.hexdigest(), score=score,
            spec=spec, boundary=env.cfg.world.boundary), indent=2) + "\n")
        print(sim.RUNS[case][0], name, f"{score:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", type=sim.case_number, help="Names or numbers (default: all)")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        record(args.tasks[0])
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = [case for case, code in zip(args.tasks or sim.CASES, pool.map(
            lambda case: sim.start(case, __file__, [case]), args.tasks or sim.CASES)) if code]
    if failed:
        raise SystemExit(f"Failed: {failed}")


if __name__ == "__main__":
    main()
