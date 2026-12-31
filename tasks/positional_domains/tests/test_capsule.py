# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import biomarl
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from teloscope_positional_domains.rewards import PositionalDomainsParams, _components, reward_provider


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/positional_domains_basic_environment.yaml"
PACKAGED = ROOT / "src/teloscope_positional_domains/conf/experiment/teloscope/positional_domains.yaml"
FIELDS = {"secA": (0.02, 0.20), "secB": (0.02, 0.02), "secC": (0.20, 0.20), "secD": (0.20, 0.02)}


def _loaded(path=SOURCE):
    return load_experiment(path, reward_registry=builtin_reward_registry.extend(reward_provider()))


def _signals(values):
    x, y = np.meshgrid(np.linspace(2.1, 7.9, 16), np.linspace(2.05, 5.95, 8))
    pos = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    efflux = np.column_stack((0.5 * np.asarray(values, np.float32), np.zeros((128, 3), np.float32)))
    return {"field_names": tuple(FIELDS), "field_efflux": {"Tissue": jnp.asarray(efflux)}, "alive": {"Tissue": jnp.ones(128)}, "pos": {"Tissue": jnp.asarray(pos)}, "agent_names": {"Tissue": tuple(f"Tissue:{i:05d}" for i in range(128))}, "world_size": (10.0, 10.0)}


def test_exact_interface_and_packaged_equivalence():
    source = _loaded()
    assert asdict(source.config) == asdict(_loaded(PACKAGED).config)
    cfg = source.config
    assert cfg.world.size == [10, 10] and cfg.world.grid == [64, 64] and cfg.world.field_solver.method == "spectral_wrap"
    assert len(cfg.types) == 2
    tissue = cfg.types["Tissue"]
    assert tissue.initial_placement.mode == "annulus" and tissue.initial_placement.spacing == "hex"
    assert tissue.initial_placement.center == [5.0, 4.0] and tissue.initial_placement.radius_max == 1.86887
    for cell in cfg.types.values():
        assert cell.max_agents == cell.min_initial == cell.max_initial
        assert not cell.physics.stationary and cell.physics.vmax == 0 and not cell.actions.velocity
        assert cell.biochem.tf_dim == 2 and cell.biochem.tf_init_mode == "orthogonal_by_type" and cell.biochem.tf_update_alpha == 0
        assert len(cell.observables.features) == 18 and not any("count" in f for f in cell.observables.features)
        assert set(cell.actions.field_endocytosis_channels) == set(FIELDS)
    assert "sensing_noise" not in SOURCE.read_text() and "environment_noise" not in SOURCE.read_text()


def test_reward_prefers_four_alternating_seca_domains():
    y = np.repeat(np.linspace(2.05, 5.95, 8), 16)
    zone = np.floor(np.clip((y - 2.0) / 4.0, 0.0, 1.0 - 1.0e-7) * 4).astype(int)
    target = (1 - zone % 2).astype(np.float32)
    term = SimpleNamespace(params=PositionalDomainsParams(), weight=1.0)
    valid = float(_components(term, _signals(target))["score"])
    inverted = float(_components(term, _signals(1.0 - target))["score"])
    uniform = float(_components(term, _signals(np.full(128, 0.5)))["score"])
    assert valid > 0.99 and valid > inverted + 0.80 and valid > uniform + 0.50
    assert bool(jnp.isfinite(jax.jit(lambda: _components(term, _signals(target))["score"])()))


def test_reset_step_reward_and_compact_runner_profile():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    pos = np.asarray(state.pops["Tissue"].pos)
    delta = pos[:, None, :] - pos[None, :, :]
    delta -= 10.0 * np.round(delta / 10.0)
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    assert abs(float(distance.min()) - 0.285) < 1.0e-4
    assert float(distance.min()) < 2.0 * loaded.config.types["Tissue"].physics.cell_radius
    actions = {name: jnp.zeros((ts.N, sum(ts.action_dims.values())), jnp.float32) for name, ts in env.type_static.items()}
    next_state = jax.jit(env.step_core)(state, actions)
    rewards, _ = env._compute_rewards(next_state)
    assert bool(jnp.all(jnp.isfinite(next_state.fields))) and bool(jnp.isfinite(env._compute_global_reward(next_state)))
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in rewards.values())
    overrides = [line.strip() for line in (ROOT / "launches/training_overrides.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
    result = compose_and_validate_runner_config(overrides, config_dir=Path(biomarl.__file__).resolve().parent / "conf")
    assert result.training.global_credit_mode == "agent_life_gae" and result.training.agent_global_critic_input_profile == "compact_state"
    assert result.policy.params["policy_hidden"] == [16, 16] and result.policy.params["value_hidden"] == [128, 128]
    assert result.training.agent_global_critic_hidden == [128, 128]
    assert result.training.horizon == 256 and result.training.wG == 0.0
    assert result.training.wG_schedule["enabled"]
    assert result.training.wG_schedule["end"] == 0.7
    assert result.training.minibatch_size == 65536
    assert result.compute.num_envs == 64 and result.run.steps == 1024 and result.run.seed == 0
