# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Behavioral invariants and real two-stream optimizer integration."""
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from teloscope_signal_relay.correlation import (
    CorrelationParams, correlation_rewards, prefix_scores, shaped_increments,
)

ROOT = Path(__file__).resolve().parents[1]
P = CorrelationParams(horizon=96, pulse_count=2, tail_steps=0)


def cue():
    x = np.zeros((96, 1), np.float32)
    x[8:20] = 1
    x[50:62] = 1
    return x


def shift(x, lag):
    out = np.zeros_like(x)
    if lag == 0:
        return x.copy()
    if lag > 0:
        out[lag:] = x[:-lag]
    else:
        out[:lag] = x[-lag:]
    return out


def test_amplitude_constants_and_speed():
    x = cue()
    f = jax.jit(lambda y: prefix_scores(jnp.clip(y, 0, 1), jnp.asarray(x), P))
    for gain, expected in [(0, 0), (.2, .2), (.5, .5), (1, 1), (2, 1), (20, 1)]:
        score, lag = f((gain*x)[..., None])
        np.testing.assert_allclose(score[-1], expected, atol=1e-6)
        np.testing.assert_array_equal(lag[-1], 0)
    for value in [0., .25, 1., 10.]:
        np.testing.assert_allclose(f(jnp.full((96, 1, 1), value))[0], 0, atol=1e-6)
    for delay in [1, 6, 12, 24]:
        score, lag = f(shift(x, delay)[..., None])
        np.testing.assert_array_equal(lag[-1], delay)
        np.testing.assert_allclose(score[-1], np.exp(-delay/24), atol=1e-6)
    early_score, early_lag = f(shift(x, -6)[..., None])
    assert 0 < float(early_score[-1, 0, 0]) < 1
    assert int(early_lag[-1, 0, 0]) >= 0
    noisy = x.copy()
    noisy[30:40] = 1
    assert float(f(noisy[..., None])[0][-1, 0, 0]) < 1


def test_reference_prefix_correlation_and_no_future_leak():
    rng = np.random.default_rng(71)
    x = np.concatenate([cue(), shift(cue(), 17)], axis=1)
    y = rng.uniform(0, 1, (96, 2, 3)).astype(np.float32)
    compiled = jax.jit(lambda v, c: prefix_scores(v, c, P))
    actual, lags = compiled(y, x)
    expected = np.zeros_like(y)
    expected_lags = np.zeros_like(y, dtype=np.int32)
    for t in range(96):
        for e in range(2):
            for lag in range(25):
                target = shift(x, lag)[:t+1, e] > 0
                if not target.any() or target.all():
                    continue
                c = y[:t+1, e][target].mean(axis=0)-y[:t+1, e][~target].mean(axis=0)
                candidate = np.maximum(c, 0)*target.sum()/max(x[:t+1, e].sum(), 1)*np.exp(-lag/24)
                better = candidate > expected[t, e]
                expected[t, e] = np.maximum(expected[t, e], candidate)
                expected_lags[t, e] = np.where(better, lag, expected_lags[t, e])
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    np.testing.assert_array_equal(lags, expected_lags)
    altered = y.copy()
    altered[48:] = 0
    other, _ = compiled(altered, x)
    np.testing.assert_array_equal(actual[:48], other[:48])
    changed_cue = x.copy()
    changed_cue[48:] = 1-changed_cue[48:]
    other_cue, _ = compiled(y, changed_cue)
    np.testing.assert_array_equal(actual[:48], other_cue[:48])


def test_discounted_telescoping_and_negative_corrections():
    scores = np.random.default_rng(12).uniform(size=(96, 2, 4)).astype(np.float32)
    for gamma in [.99, 1.]:
        reward = np.asarray(shaped_increments(jnp.asarray(scores), gamma))
        discounted = (reward * gamma**np.arange(96)[:, None, None]).sum(axis=0)
        np.testing.assert_allclose(discounted, gamma**95*scores[-1], atol=2e-6)
        assert (reward < 0).any()
        np.testing.assert_allclose(reward[0], scores[0])


def test_late_cue_coverage_and_common_output_lag():
    x = cue()
    x[50:62] = 0
    x[84:96] = 1
    score, _ = prefix_scores(jnp.asarray(shift(x, 24)[..., None]), jnp.asarray(x), P)
    assert float(score[-1, 0, 0]) <= .5*np.exp(-1)+1e-6
    x = cue()
    cells = np.concatenate([x[..., None], shift(x, 12)[..., None]], axis=-1)
    individual, _ = prefix_scores(jnp.asarray(cells), jnp.asarray(x), P)
    common, _ = prefix_scores(jnp.asarray(cells.mean(axis=-1, keepdims=True)), jnp.asarray(x), P)
    assert float(common[-1, 0, 0]) < float(individual[-1].mean())


def test_global_clips_before_averaging_and_ignores_other_cells():
    from teloscope_signal_relay.signals import cue_at
    keys = jax.random.PRNGKey(2)[None, :]
    x = cue_at(jnp.arange(96), keys[0], 96, 2, 0)
    values = jnp.broadcast_to(.5*x[:, None, None], (96, 1, 12))
    mask = jnp.broadcast_to(jnp.arange(12) < 10, values.shape)
    f = lambda v: correlation_rewards(v, mask, keys, P, global_scope=True)[1][-1]
    np.testing.assert_allclose(f(values), 1, atol=1e-6)
    np.testing.assert_allclose(f(values.at[..., 10:].set(100)), 1, atol=1e-6)
    np.testing.assert_allclose(f(values.at[..., 0].set(0).at[..., 1].multiply(10)), .9, atol=1e-6)


def test_real_two_stream_update_and_hook_invariants(tmp_path):
    from biomarl.config.experiments import load_experiment
    from biomarl.config.runner_validation import compose_and_validate_runner_config
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.rewards.episode import build_episode_reward_fn
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.train.mappo import build_runner

    data = yaml.safe_load((ROOT/'configs/signal_relay_basic_environment.yaml').read_text())
    delta = yaml.safe_load((ROOT/'correlation_delta.yaml').read_text())
    data['rewards']['terms'] = delta['operations'][0]['value']
    data['exogenous']['functions'][0]['params'] = {'horizon':96, 'pulse_count':2, 'tail_steps':0}
    path = tmp_path/'correlation.yaml'
    path.write_text(yaml.safe_dump(data))
    loaded = load_experiment(path)
    run = compose_and_validate_runner_config(config_dir=ROOT/'configs', config_name='signal_relay_runner')
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    hook = build_episode_reward_fn(loaded.config, reward_registry=loaded.reward_registry)
    observed = []

    def capture(types, glob, state):
        new_types, new_glob = hook(types, glob, state)
        twice_types, twice_glob = hook(new_types, new_glob, state)
        bad_types, bad_glob = hook(types, glob, state.replace(step_idx=state.step_idx+1))
        crossed_types, crossed_glob = hook(types, glob.replace(done_env=glob.done_env.at[48].set(True)), state)
        def save(*arrays):
            observed.append(tuple(np.asarray(a) for a in arrays))
        jax.debug.callback(save, new_types['A'].rewards, new_glob.rewards,
            twice_types['A'].rewards-new_types['A'].rewards, twice_glob.rewards-new_glob.rewards,
            bad_types['A'].rewards, bad_glob.rewards, crossed_types['A'].rewards, crossed_glob.rewards)
        return new_types, new_glob

    def ctor(e, name):
        ts = e.type_static[name]
        return GenericPolicy(dims=dict(ts.action_dims), tf_dim=ts.tf_dim, rec_dim=ts.R,
            move_dim=0, spatial_dim=ts.D, vmax=0., tf_update_alpha=0., rate_cap=1.,
            policy_hidden=(32,32), value_hidden=(128,128))

    cfg = replace(run.training, horizon=96, num_envs=2, minibatch_size=96*104,
        epochs=1, wG=.5, policy_ctor=ctor, episode_reward_fn=capture,
        donate_env_state=False, donate_trainstate=False)
    assert cfg.gamma == cfg.global_return_gamma == P.discount
    runner = build_runner(env, loaded.config, steps=1, config=cfg, rng_key=jax.random.PRNGKey(110))
    assert int(runner.initial_state[0]['A'].step) == 0
    updated, metrics, _ = runner.run_steps(runner.initial_state, 1)
    jax.block_until_ready(updated)
    assert observed
    for stream in observed[0][:2]:
        assert np.isfinite(stream).all() and np.any(stream != 0)
    for zero in observed[0][2:]:
        np.testing.assert_allclose(zero, 0, atol=1e-6)
    for leaf in jax.tree_util.tree_leaves(metrics):
        assert np.isfinite(np.asarray(leaf)).all()
    assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a,b in zip(
        jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),
        jax.tree_util.tree_leaves(updated[0]['A'].params)))


def test_bad_horizon_rejected():
    with pytest.raises(ValueError, match='96-step'):
        prefix_scores(jnp.zeros((48,1,1)), jnp.zeros((48,1)), P)
