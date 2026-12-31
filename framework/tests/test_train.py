# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import os, pathlib, jax, jax.numpy as jnp, numpy as np
import matplotlib.pyplot as plt
import pytest
import time
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import train as mappo_train, MAPPOConfig
from biomarl.utils.trajectory import build_frame_spec, load_experiment_cfg, run_trajectory, render_movie
from biomarl.viz import trajectory_summary as ts
from biomarl.utils.network import save_params, load_saved_params

def test_train_and_render(tmp_path, do_render: bool = True):
    start = time.time()
    CFG_PATH = pathlib.Path(__file__).resolve().parents[1] / "configs/experiment/quorum.yaml"
    full = os.environ.get("BIOMARL_FULL_TRAIN_TEST") == "1"
    exp = load_experiment_cfg(CFG_PATH)
    seed = 101
    env = BioMAREnv(exp)

    from biomarl.agents.policies.biopolicy import GenericPolicy
    def type_policy(env, tname: str):
        ts = env.type_static[tname]
        dims = dict(ts.action_dims)
        move_dim = dims.get("vel", 0)
        return GenericPolicy(
            dims=dims,
            tf_dim=ts.tf_dim,
            rec_dim=ts.R,
            move_dim=move_dim,
            spatial_dim=ts.D,
            rec_activation_hidden=(32, 32),
            rate_cap=10.,
            vmax=float(ts.vmax),
            policy_hidden=(64, 64),
            value_hidden=(64, 64),
        )

    # Pre-training movie (random policy actions)
    pre_movie = tmp_path / "pre_policy.mp4"
    horizon = 1024 if full else 32
    num_envs = 48 if full else 4
    epochs = 4
    minibatch_size = (horizon * num_envs * epochs) // 2
    if do_render:
        render_movie(env, exp, steps=384 if full else 8, out_path=str(pre_movie), policy_ctor=type_policy,
                      rng=jax.random.PRNGKey(seed), fps=24)
        assert pre_movie.exists()
    mappo_cfg = MAPPOConfig()
    mappo_cfg.horizon = horizon
    mappo_cfg.num_envs = num_envs
    mappo_cfg.epochs = epochs
    mappo_cfg.minibatch_size = minibatch_size
    mappo_cfg.mask_alive = False
    mappo_cfg.terminate_dead = False
    mappo_cfg.donate_env_state = True
    mappo_cfg.donate_trainstate = True
    mappo_cfg.use_bfloat16 = False
    mappo_cfg.normalize_advantages = True
    mappo_cfg.policy_ctor = type_policy
    steps = 512 if full else 2
    # Training (very small # updates for speed)
    out = mappo_train(env, exp, steps=steps, config=mappo_cfg)
    params = out['params_by_type']
    end = time.time()
    print(f"Training {steps} steps took {end - start:.1f} seconds")
    with open(tmp_path / "training_log.txt", "w") as f:
        f.write(f"Training {steps} steps took {end - start:.1f} seconds\n"
        )

    save_params(params, tmp_path, param_dir=None)

    metrics_time_env = out["metrics_time_env"]
    policy_loss = np.mean(np.asarray(metrics_time_env["policy_loss"]), axis=1)
    fig = plt.plot(policy_loss)
    policy_plot = tmp_path / "post_training_policy_loss.png"
    plt.savefig(policy_plot)

    plt.figure()
    reward = np.mean(np.asarray(metrics_time_env["reward"]), axis=1)
    fig = plt.plot(reward)
    policy_plot = tmp_path / "post_training_reward.png"
    plt.savefig(policy_plot)

    # Run a short trajectory with trained parameters and plot population counts
    rollout = run_trajectory(
        env,
        steps=2048 if full else 64,
        policy_ctor=type_policy,
        policy_params=params,
        rng=jax.random.PRNGKey(seed + 5),
    )
    fig, ax = ts.plot_alive_counts(rollout)
    ax.axvline(x=horizon, color='k', linestyle='--', label='end of training')
    pop_plot = tmp_path / "post_training_population_counts.png"
    fig.savefig(pop_plot)
    fig, ax = ts.plot_reward_timeseries(rollout)
    ax.axvline(x=horizon, color='k', linestyle='--', label='end of training')
    reward_plot = tmp_path / "post_training_reward_timeseries.png"
    fig.savefig(reward_plot)
    fig, ax = ts.plot_birth_death_rates(rollout, include_total=False)
    bd_plot = tmp_path / "post_training_birth_death_rates.png"
    ax.axvline(x=horizon, color='k', linestyle='--', label='end of training')
    fig.savefig(bd_plot)
    fig, ax = ts.plot_field_mass(rollout)
    field_plot = tmp_path / "post_training_field_mass.png"
    ax.axvline(x=horizon, color='k', linestyle='--', label='end of training')
    fig.savefig(field_plot)
    plt.close(fig)
    if do_render:
        post_movie = tmp_path / "post_policy.mp4"
        render_movie(env, exp, steps=384 if full else 8, out_path=str(post_movie), policy_params=params,
                      policy_ctor=type_policy, rng=jax.random.PRNGKey(seed), fps=24)
        assert post_movie.exists()
    assert np.isfinite(policy_loss).all()
    assert np.isfinite(reward).all()
    plt.close("all")
