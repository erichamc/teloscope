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
from biomarl.rewards.episode import build_episode_reward_fn
from teloscope_spot_spacing.persistence import (
    temporally_penalized_pattern_reward,
)
from teloscope_spot_spacing.rewards import (
    TASK_KIND_CHECKERBOARD_FIELD,
    CheckerboardFieldParams,
    _checkerboard_components,
    reward_provider,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/spot_spacing_basic_environment.yaml"
PACKAGED = ROOT / "src/teloscope_spot_spacing/conf/experiment/teloscope/spot_spacing.yaml"
SOURCE_NO_FIELDX = ROOT / "configs/spot_spacing_no_fieldx.yaml"
PACKAGED_NO_FIELDX = ROOT / "src/teloscope_spot_spacing/conf/experiment/teloscope/spot_spacing_no_fieldx.yaml"
FIELDS = {"secA": (0.02, 0.20), "secB": (0.02, 0.02), "secC": (0.20, 0.20), "secD": (0.20, 0.02)}
EXPECTED_FIELDS = {**FIELDS, "fieldX": (0.0, 0.0)}
FEATURES = [f for name in ("surfA", "surfB") for f in (f"contact:{name}:sum", f"contactdir:{name}:x", f"contactdir:{name}:y")] + [f for name in FIELDS for f in (f"field:{name}:mean", f"grad:{name}:x", f"grad:{name}:y")] + ["field:fieldX:mean"]


def _loaded(path=SOURCE):
    return load_experiment(path, reward_registry=builtin_reward_registry.extend(reward_provider()))


def test_exact_shared_interface_and_packaged_equivalence():
    source, packaged = _loaded(), _loaded(PACKAGED)
    assert asdict(source.config) == asdict(packaged.config)
    cfg = source.config
    assert cfg.world.size == [10, 10] and cfg.world.grid == [64, 64]
    assert cfg.world.field_solver.method == "spectral_wrap"
    assert {k: (v.diffusion, v.decay) for k, v in cfg.world.fields.items()} == EXPECTED_FIELDS
    cell = cfg.types["A"]
    assert cell.max_agents == cell.min_initial == cell.max_initial == 127
    assert cell.initial_placement.mode == "annulus" and cell.initial_placement.spacing == "hex"
    assert cell.initial_placement.center == [5.0, 5.0] and cell.initial_placement.radius_max == 3.078
    assert not cell.physics.stationary and cell.physics.vmax == 0 and not cell.actions.velocity
    assert cell.biochem.tf_dim == 2 and cell.biochem.tf_init_mode == "orthogonal_by_type" and cell.biochem.tf_update_alpha == 0
    assert cell.observables.features == FEATURES and not any("count" in f for f in FEATURES)
    assert set(cell.actions.field_endocytosis_channels) == set(FIELDS)
    assert "contact:" not in SOURCE.read_text().split("observables:", 1)[0]
    assert "sensing_noise" not in SOURCE.read_text() and "environment_noise" not in SOURCE.read_text()
    assert cfg.rewards.terms["checkerboard"].kind == TASK_KIND_CHECKERBOARD_FIELD
    definition = next(
        item
        for item in reward_provider().definitions
        if item.kind == TASK_KIND_CHECKERBOARD_FIELD
    )
    assert definition.signal_requirements == frozenset({"field_values"})
    assert definition.semantic_version == "4"
    assert definition.episode_builder is not None
    assert build_episode_reward_fn(cfg, reward_registry=source.reward_registry) is not None


def test_default_fieldx_and_matched_no_fieldx_control():
    default = _loaded()
    control = _loaded(SOURCE_NO_FIELDX)
    assert asdict(control.config) == asdict(_loaded(PACKAGED_NO_FIELDX).config)
    default_dict = asdict(default.config)
    control_dict = asdict(control.config)
    default_dict["world"]["fields"].pop("fieldX")
    default_dict["types"]["A"]["observables"]["features"].remove("field:fieldX:mean")
    default_dict["exogenous"] = control_dict["exogenous"]
    assert default_dict == control_dict
    fn = default.config.exogenous.functions[0]
    assert default.config.exogenous.providers == ["teloscope.spot-spacing"]
    assert fn.name == "constant_linear_gradient" and fn.output_field == "fieldX" and fn.mode == "set"
    assert fn.params == {"axis": 1, "amplitude": 1.0, "high_at_min": False}
    assert control.config.exogenous.functions == []


def test_reward_prefers_concentration_checkerboard_independent_set():
    rows = np.repeat(np.arange(9), 9)
    cols = np.tile(np.arange(9), 9)
    pitch = 0.513
    pos = np.column_stack(
        (
            2.0 + pitch * (cols + 0.5 * rows),
            2.0 + pitch * np.sqrt(3.0) * 0.5 * rows,
        )
    ).astype(np.float32)
    checker = ((cols - rows) % 3 == 0).astype(np.float32)
    adjacent_rows = (rows % 2 == 0).astype(np.float32)

    def signals(pattern):
        seca = np.where(pattern > 0.5, 7.3, 0.0).astype(np.float32)
        samples = np.column_stack((seca, np.zeros((len(seca), 4), np.float32)))
        return {
            "field_names": (*FIELDS, "fieldX"),
            "field_values": {"A": jnp.asarray(samples)},
            "alive": {"A": jnp.ones(len(seca))},
            "pos": {"A": jnp.asarray(pos)},
            "cell_radius": {"A": jnp.full(len(seca), 0.27)},
            "world_size": (20.0, 20.0),
        }

    term = SimpleNamespace(params=CheckerboardFieldParams(), weight=1.0)
    checker_score = float(_checkerboard_components(term, signals(checker))["score"])
    adjacent_score = float(
        _checkerboard_components(term, signals(adjacent_rows))["score"]
    )
    uniform_score = float(
        _checkerboard_components(term, signals(np.zeros_like(checker)))["score"]
    )
    assert checker_score > 0.45
    assert checker_score > adjacent_score + 0.20
    assert checker_score > uniform_score + 0.40

    constant_scores = []
    for concentration in np.linspace(0.0, 15.0, 61):
        constant = signals(np.zeros_like(checker))
        constant["field_values"]["A"] = constant["field_values"]["A"].at[:, 0].set(
            concentration
        )
        constant_scores.append(
            float(_checkerboard_components(term, constant)["score"])
        )
    assert max(constant_scores) <= 1.0e-5
    assert bool(
        jnp.isfinite(
            jax.jit(lambda: _checkerboard_components(term, signals(checker))["score"])()
        )
    )


def test_reset_step_reward_and_compact_runner_profile():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    fieldx_idx = env.world_static.field_names.index("fieldX")
    expected_fieldx = np.broadcast_to((np.arange(64, dtype=np.float32) + 0.5) / 64.0, (64, 64))
    np.testing.assert_allclose(np.asarray(state.fields[fieldx_idx]), expected_fieldx, atol=5.0e-4)
    pos = np.asarray(state.pops["A"].pos)
    delta = pos[:, None, :] - pos[None, :, :]
    delta -= 10.0 * np.round(delta / 10.0)
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    assert abs(float(distance.min()) - 0.513) < 1.0e-4
    assert float(distance.min()) < 2.0 * loaded.config.types["A"].physics.cell_radius
    actions = {"A": jnp.zeros((127, sum(env.type_static["A"].action_dims.values())), jnp.float32)}
    next_state = jax.jit(env.step_core)(state, actions)
    assert bool(jnp.all(jnp.isfinite(next_state.fields))) and bool(jnp.isfinite(env._compute_global_reward(next_state)))
    np.testing.assert_allclose(np.asarray(next_state.fields[fieldx_idx]), expected_fieldx, atol=5.0e-4)
    overrides = [line.strip() for line in (ROOT / "launches/training_overrides.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
    result = compose_and_validate_runner_config(overrides, config_dir=Path(biomarl.__file__).resolve().parent / "conf")
    assert result.training.global_credit_mode == "agent_life_gae"
    assert result.training.agent_global_critic_input_profile == "compact_state"
    assert result.policy.params["policy_hidden"] == [32, 32] and result.policy.params["value_hidden"] == [128, 128]
    assert result.training.agent_global_critic_hidden == [128, 128]
    assert result.training.horizon == 256 and result.training.wG == 1.0
    assert result.training.minibatch_size == 32768
    assert result.compute.num_envs == 64 and result.run.steps == 1024 and result.run.seed == 0


def test_realized_field_pattern_changes_are_always_penalized():
    raw = jnp.asarray([[0.5], [-0.5], [0.5]], dtype=jnp.float32)
    stable = jnp.asarray([3.0, 8.0, 3.0, 8.0], dtype=jnp.float32)
    changed = jnp.asarray([8.0, 3.0, 3.0, 8.0], dtype=jnp.float32)
    concentration = jnp.stack((stable, changed, changed))[:, None, :]
    alive = jnp.ones_like(concentration, dtype=jnp.bool_)
    done = jnp.zeros((3, 1), dtype=jnp.bool_)
    reward, penalty, _ = jax.jit(
        lambda r, a, m, d: temporally_penalized_pattern_reward(
            r,
            a,
            m,
            d,
            activity_threshold=6.7,
            temporal_change_cost=0.25,
        )
    )(raw, concentration, alive, done)
    np.testing.assert_allclose(np.asarray(penalty[:, 0]), [0.0, 0.125, 0.0])
    np.testing.assert_allclose(np.asarray(reward[:, 0]), [0.5, -0.625, 0.5])
