# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the 112 policies of the protuberance variants with 16 seeds each and split their reward into its parts.

Each policy runs in the framework version it was trained with. The scores go to cache/, one file per policy,
and summarize.py collects them in the tables of Extended Data Fig. 5A.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/condition-comparison/replay_components.py
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RUNS = REPO / "tasks/protuberance_formation/runs"
# Runs whose name differs from that of their condition.
CONDITION = {"two-signal": "secad-move", "anchor-newreward-h256-seed0": "corrected-reward",
             "newreward-base-adha-ppo-mb32768-h256-seed0": "base-adha-ppo-mb32768",
             "contact-v01-mb32768-h256-h200-debug-seed0": "contact-v01"}


def policies():
    """Condition, training seed and run folder of every trained policy."""
    rows = []
    for run in sorted(RUNS.iterdir()):
        seed = json.loads((run / "configs/training.json").read_text())["seed"]
        name = run.name.removesuffix(f"-seed{seed}").removesuffix("-mb32768-h256").replace("-founder-", "-")
        rows.append(dict(condition=CONDITION.get(run.name, name), seed=seed,
                         artifact=run.relative_to(REPO).as_posix()))
    return rows


def evaluate(row, output):
    """Replay one policy with seeds 0-15 and write a row per rollout. Runs in the framework version of the policy."""
    import jax
    import jax.numpy as jnp
    sys.path.insert(0, str(HERE.parent / "replay_panel"))
    from evaluate import BioMAREnv, load_training_artifact, make_trajectory, supported_height
    from teloscope_protuberance_formation.rewards import _excess_protrusion_factors

    options = {} if os.environ.get("BIOMARL_RELEASE_STRICT") == "1" else {"allow_framework_mismatch": True}
    saved = load_training_artifact(REPO / row["artifact"], load_params=True, load_train_state=False,
                                   compatibility_level="replay", **options)
    saved.require("replay")
    cfg = saved.experiment_config
    assert saved.training_config.seed == row["seed"] and saved.metadata["checkpoint"]["step"] == 1024
    assert list(cfg.world.size) == [10, 10] and cfg.time.step_unit == "hour" and cfg.time.step_duration == 1
    env = BioMAREnv(cfg, policy_params=saved.metadata["extra"]["policy"]["params"],
                    resolved_biophysics=saved.metadata["extra"]["biophysics"]["resolved"])
    term = cfg.rewards.terms["rod"]
    assert term.kind.endswith(".anchored_protrusion_v4") and term.weight == 1
    world = jnp.asarray(cfg.world.size)

    def frame(v):
        pos, alive, base, base_alive, previous = v
        signals = dict(pos=dict(A=pos, Base=base), alive=dict(A=alive, Base=base_alive),
                       alive_prev=dict(A=previous), world_size=world)
        h, rod = _excess_protrusion_factors(term, signals)
        winner = jnp.argmax(.2*h + .6*rod)
        count = alive.sum()
        viable = .2*jnp.minimum(count/term.params.growth_count, 1.)
        penalty = -.25*((count == 0) & jnp.any(previous))
        excess = supported_height(pos, alive, base, base_alive, world, term.params)
        return jnp.stack([viable, .2*h[winner], .6*rod[winner], penalty, excess])

    measure = jax.jit(lambda v: jax.lax.map(frame, v))
    records = []
    for seed in range(16):
        tr = make_trajectory(saved, env, seed)
        p = tr.populations
        pos, alive, base, base_alive = [jnp.asarray(np.stack([f[n][k] for f in p]))
                                        for n in ("A","Base") for k in ("pos","alive")]
        alive = alive.astype(bool)
        a = np.asarray(measure((pos,alive,base,base_alive.astype(bool),jnp.concatenate([alive[:1],alive[:-1]]))))
        assert a.shape == (257,5) and np.isfinite(a).all()
        parts = a[1:,:4].mean(axis=0,dtype=float)
        score = float(sum(parts))
        records.append(dict(condition=row["condition"], training_seed=row["seed"], rollout_seed=seed, score=score,
                            viability=parts[0], height_credit=parts[1], rod_credit=parts[2], extinction=parts[3],
                            peak_height=float(a[:,4].max()), peak_hour=int(a[:,4].argmax())))
        del tr,p
    with output.open("w") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(records[0]),delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def replay(row, folder, compiled):
    from biomarl.release_runtime import in_runtime
    output = folder / f"{row['condition']}-train{row['seed']}.tsv"
    done = in_runtime(REPO / row["artifact"], [Path(__file__).resolve(), "--replay", json.dumps(row), output],
                      cwd=REPO, capture=True,
                      environment={"JAX_PLATFORMS": "cpu", "JAX_COMPILATION_CACHE_DIR": compiled,
                                   "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0"})
    if done.returncode:
        raise RuntimeError(f"Replay of {row['artifact']} failed:\n{done.stderr[-4000:]}")
    print(output.stem, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--replay"]:
        sys.exit(evaluate(json.loads(sys.argv[2]), Path(sys.argv[3])))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "cache", help="Folder of the written files")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    # The rollouts of a policy compile the same program, so it is kept until the end of the run.
    with TemporaryDirectory() as compiled, ThreadPoolExecutor(args.processes) as pool:
        list(pool.map(lambda row: replay(row, folder, compiled), policies()))
