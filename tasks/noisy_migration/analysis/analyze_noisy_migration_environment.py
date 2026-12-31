# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Analyze Noisy migration geometry and untrained controls; writes JSON, no training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jax
import numpy as np
from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from teloscope_noisy_migration.diagnostics import metrics, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/outputs/environment_summary.json")
    args = parser.parse_args()
    if args.seeds < 1 or args.steps < 1:
        parser.error("seeds and steps must be positive")
    config_path = ROOT / "configs/noisy_migration_basic_environment.yaml"
    loaded = load_experiment(config_path)
    cfg = loaded.config
    result = {"config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
              "steps": args.steps, "seed_count": args.seeds, "controls": {}}
    a = cfg.types["A"]
    result["scales"] = {
        "voxel_length": cfg.world.size[0] / cfg.world.grid[0],
        "nominal_disc_occupancy": a.max_agents * a.physics.cell_radius ** 2 / a.initial_placement.radius_max ** 2,
        "initial_density": a.max_agents / (np.pi * a.initial_placement.radius_max ** 2),
        "physical_contact_reach": 2 * a.physics.cell_radius + cfg.biophysics.adhesion_pad,
        "secA_diffusion_decay_length": np.sqrt(cfg.world.fields["secA"].diffusion / cfg.world.fields["secA"].decay),
        "secA_decay_time_steps": 1 / cfg.world.fields["secA"].decay,
        "center_to_source_diffusion_time_approx": 3.75 ** 2 / (4 * cfg.world.fields["secA"].diffusion),
        "center_to_source_active_travel_steps": 3.75 / a.physics.vmax,
        "max_active_diagonal_speed": np.sqrt(2) * a.physics.vmax,
        "spatial_kernel_width_world": 5 * cfg.world.size[0] / cfg.world.grid[0],
        "temporal_noise_preclip_sigma": cfg.world.fields["secA"].environment_noise.scale / 2,
        "spatial_noise_preclip_sigma": cfg.world.fields["secA"].spatial_noise.scale,
    }
    for noisy in [True, False]:
        used = copy.deepcopy(cfg)
        if not noisy:
            used.world.fields["secA"].environment_noise.scale = 0.
            used.world.fields["secA"].spatial_noise.scale = 0.
        env = BioMAREnv(used, reward_registry=loaded.reward_registry)
        reset = jax.jit(env.reset)
        for mode in (["static", "random", "gradient", "oracle"] if noisy else ["static", "gradient"]):
            run = jax.jit(lambda state: rollout(env, state, steps=args.steps, mode=mode))
            records = []
            for seed in range(args.seeds):
                _, state = reset(jax.random.PRNGKey(seed))
                initial = metrics(env, state)
                final, history = run(state)
                history = {k: np.asarray(v) for k, v in history.items()}
                if not all(np.isfinite(v).all() for v in history.values()):
                    raise RuntimeError(f"Nonfinite control metrics: {noisy=}, {mode=}, {seed=}")
                record = {"seed": seed, "initial": {k: float(v) for k,v in initial.items()},
                          "final": {k: float(v[-1]) for k,v in history.items()},
                          "last_quarter_mean": {k: float(v[-max(1,args.steps//4):].mean()) for k,v in history.items()},
                          "emitter_displacement": float(np.linalg.norm(np.asarray(final.pops['emitter'].pos - state.pops['emitter'].pos)))}
                records.append(record)
            label = ("noisy_" if noisy else "clean_") + mode
            result["controls"][label] = records
            summary = {k: round(float(np.mean([r['final'][k] for r in records])),4)
                       for k in ['mean_distance','arrival_fraction_r2','global_reward','gradient_toward_fraction']}
            print(label, json.dumps(summary), flush=True)
    result['interpretation'] = (
        'Untrained diagnostic controls, not learned performance or proof of a collective strategy. '
        'Oracle uses privileged target positions only to check reachability. '
        'Clean/noisy runs share seed labels but consume RNG differently; no paired causal claim.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == "__main__":
    main()
