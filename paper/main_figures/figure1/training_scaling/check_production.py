# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure complete outer updates using the archived 0D production workload."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np

from benchmark import HERE, INPUT, metadata
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.config.schemas import ExperimentCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import MAPPOConfig, build_runner


def measure(source, saved_training, arm):
    exp = deepcopy(source["experiment"])
    assert exp["types"]["A"]["physics"].pop("dt") is None
    policy = source["policy"]
    env = BioMAREnv(ExperimentCfg(**exp), policy_params=policy["params"])
    training = {k: v for k, v in saved_training.items()
                if not k.startswith("wandb_") and k not in ("log_dir", "init_params_base_dir", "policy_ctor")}
    assert training.pop("use_bfloat16") is False
    training.update(policy_compute_dtype="fp16", policy_dot_precision="default",
                    log_to_tensorboard=False, log_to_wandb=False)
    if arm.startswith("fixed_"):
        training["target_kl"] = None
    if arm == "fixed_fp32":
        training.update(policy_compute_dtype="fp32", policy_dot_precision="highest")
    cfg = MAPPOConfig(**training, policy_ctor=build_policy_ctor(policy))
    runner = build_runner(env, env.cfg, steps=512, config=cfg, rng_key=jax.random.PRNGKey(cfg.seed))
    state = runner.initial_state
    steps = []
    for i in range(6):
        jax.block_until_ready(state)
        start = time.perf_counter()
        state, metrics, _ = jax.block_until_ready(runner.run_steps(state, 1))
        seconds = time.perf_counter() - start
        counter = int(state[5])
        assert counter == i + 1 and state[5].device == jax.devices()[0]
        assert np.all(np.asarray(state[1].step_idx) == cfg.horizon)
        assert all(np.isfinite(np.asarray(metrics[k])).all() for k in
                   ("policy_loss", "total_loss_global", "grad_norm", "global_reward"))
        actors = {k:int(v.step) for k,v in state[0].items()}
        previous = steps[-1]["actor_steps"] if steps else {k:0 for k in actors}
        rec = dict(update=counter, seconds=seconds, warmup=(i == 0), actor_steps=actors,
                   accepted_actor_minibatches={k:actors[k]-previous[k] for k in actors},
                   global_steps=int(state[4].step), kl_stop=float(np.asarray(metrics["kl_stop"]).mean()),
                   mean_alive=float(np.asarray(metrics["alive_agents"]).mean()),
                   mean_reward=float(np.asarray(metrics["global_reward"]).mean()))
        steps.append(rec)
        print(arm, counter, round(seconds, 3), rec["accepted_actor_minibatches"], flush=True)
    return dict(arm=arm, training=training, device=str(state[5].device), samples=steps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend",required=True,choices=("gpu","cpu"))
    p.add_argument("--training",default=HERE/"archived_training.json",type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--arms",nargs="+",choices=("canonical","fixed_fp16","fixed_fp32"),
                   default=["canonical","fixed_fp16","fixed_fp32"])
    args=p.parse_args()
    source=json.loads(INPUT.read_bytes())
    raw=args.training.read_bytes()
    # The published settings differ from the original file only in machine paths.
    exported=json.loads((HERE/"export.json").read_bytes())
    assert source["training_sha256"]==exported["training_sha256"]
    assert hashlib.sha256(raw).hexdigest()==exported["portable_sha256"]
    info=metadata(args.backend)
    info["production_driver_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=dict(metadata=info, runs=[])
    if args.output.exists():
        raise FileExistsError(args.output)
    for arm in args.arms:
        result["runs"].append(measure(source,json.loads(raw),arm))
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n")
        tmp.replace(args.output)
        jax.clear_caches()
        gc.collect()


if __name__=="__main__":
    main()
