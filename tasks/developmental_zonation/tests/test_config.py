# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_task_manifest
from teloscope_developmental_zonation.rewards import (
    reward_provider,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    TASK_ROOT
    / "configs"
    / "developmental_zonation_basic_environment.yaml"
)
TERMINAL = (
    TASK_ROOT
    / "configs"
    / "developmental_zonation_terminal_environment.yaml"
)
PACKAGED = (
    TASK_ROOT
    / "src"
    / "teloscope_developmental_zonation"
    / "conf"
    / "experiment"
    / "teloscope"
    / "developmental_zonation.yaml"
)
RUNNER = TASK_ROOT / "configs" / "developmental_zonation_runner.yaml"
TYPE_ORDER = ("S", "SC1", "SC2", "A", "B")
FIELDS = {
    "secA": (0.02, 0.20),
    "secB": (0.02, 0.02),
    "secC": (0.20, 0.20),
    "secD": (0.20, 0.02),
}
FEATURES = [
    feature
    for name in ("surfA", "surfB")
    for feature in (
        f"contact:{name}:sum",
        f"contactdir:{name}:x",
        f"contactdir:{name}:y",
    )
] + [
    feature
    for name in FIELDS
    for feature in (
        f"field:{name}:mean",
        f"grad:{name}:x",
        f"grad:{name}:y",
    )
]


def _loaded(path=SOURCE):
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(path, reward_registry=registry)


def _zero_actions(env):
    return {
        name: jnp.zeros(
            (static.N, sum(static.action_dims.values())), dtype=jnp.float32
        )
        for name, static in env.type_static.items()
    }


def _action_spans(static):
    order = [
        "surf_prod",
        "surf_decay",
        "sec_prod",
        "sec_decay",
        "sec_release",
        "rec_prod",
        "rec_decay",
        "field_endocytosis",
        "tf_dt",
        "tf_sigma",
        "p_birth",
        "p_differentiate",
        "p_die",
        "vel",
    ]
    spans = {}
    offset = 0
    for name in order:
        width = int(static.action_dims.get(name, 0))
        spans[name] = slice(offset, offset + width)
        offset += width
    return spans


def test_source_and_packaged_configs_are_equivalent_and_exact():
    source = _loaded()
    packaged = _loaded(PACKAGED)
    assert asdict(source.config) == asdict(packaged.config)
    cfg = source.config

    assert cfg.world.dim == 2
    assert cfg.world.size == [10, 10]
    assert cfg.world.grid == [64, 64]
    assert cfg.world.boundary == "clamp"
    assert cfg.world.symmetry == "y"
    assert cfg.world.field_solver.method == "spectral_neumann"
    assert {
        name: (field.diffusion, field.decay)
        for name, field in cfg.world.fields.items()
    } == FIELDS
    assert cfg.biophysics.constraints == []
    assert cfg.biophysics.adhesion_pad == 0.0
    assert cfg.biophysics.k_repulsion == 0.30
    assert cfg.biophysics.k_adhesion == 0.0

    assert set(cfg.rewards.terms) == {
        "regional_fate_zonation",
        "residual_stem_penalty",
        "overcrowding_penalty",
    }
    zonation = cfg.rewards.terms["regional_fate_zonation"]
    residual = cfg.rewards.terms["residual_stem_penalty"]
    crowding = cfg.rewards.terms["overcrowding_penalty"]
    assert zonation.weight == 1.0
    assert zonation.burn_in_steps is None
    assert residual.weight == 0.5
    assert residual.types == ["SC1", "SC2"]
    assert residual.params.stem_types == ("SC1", "SC2")
    assert residual.params.count_width == 4.0
    assert residual.burn_in_steps is None
    assert crowding.weight == 0.5
    assert crowding.types == ["SC1", "SC2", "A", "B"]
    assert crowding.params.target_types == ("SC1", "SC2", "A", "B")
    assert crowding.params.max_neighbors == 6.0
    assert crowding.params.overflow_width == 2.0
    assert crowding.burn_in_steps is None

    assert {name: cfg.types[name].max_agents for name in TYPE_ORDER} == {
        "S": 10,
        "SC1": 24,
        "SC2": 80,
        "A": 80,
        "B": 80,
    }
    assert (cfg.types["S"].min_initial, cfg.types["S"].max_initial) == (10, 10)
    assert (cfg.types["SC1"].min_initial, cfg.types["SC1"].max_initial) == (5, 10)
    for name in ("SC2", "A", "B"):
        assert (cfg.types[name].min_initial, cfg.types[name].max_initial) == (0, 0)

    for name in TYPE_ORDER:
        cell = cfg.types[name]
        assert cell.trainable
        assert cell.physics.cell_radius == 0.5
        assert cell.biochem.tf_dim == 5
        assert cell.biochem.tf_init_mode == "orthogonal_by_type"
        assert cell.biochem.tf_update_alpha == 0.0
        assert cell.observables.features == FEATURES
        assert cell.actions.surface_prod_channels == ["surfA", "surfB"]
        assert cell.actions.surface_decay_channels == ["surfA", "surfB"]
        assert cell.actions.secreted_prod_channels == list(FIELDS)
        assert cell.actions.secreted_decay_channels == list(FIELDS)
        assert cell.actions.secreted_release_channels == list(FIELDS)
        assert cell.actions.field_endocytosis_channels == []
        assert cell.perturbations.death_prob == 0.0
        assert cell.perturbations.proliferation_prob == 0.0


def test_terminal_variant_config_only_changes_episode_reward_timing():
    baseline = _loaded().config
    terminal = _loaded(TERMINAL).config
    assert baseline.rewards.burn_in_steps == 0
    assert terminal.rewards.burn_in_steps == 256
    baseline.rewards.burn_in_steps = 256
    assert asdict(baseline) == asdict(terminal)


def test_terminal_variant_masks_every_reward_term_until_step_256():
    loaded = _loaded(TERMINAL)
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    before = state.replace(step_idx=jnp.asarray(255, dtype=state.step_idx.dtype))
    terminal = state.replace(step_idx=jnp.asarray(256, dtype=state.step_idx.dtype))

    _, _, total_before, terms_before = env._compute_reward_stream_packs(before)
    _, _, total_terminal, terms_terminal = env._compute_reward_stream_packs(terminal)
    assert float(total_before) == 0.0
    assert all(float(value) == 0.0 for value in terms_before.values())
    assert float(terms_terminal["regional_fate_zonation"]) > 0.0
    assert float(terms_terminal["residual_stem_penalty"]) < 0.0
    assert float(terms_terminal["overcrowding_penalty"]) == 0.0
    assert np.isclose(
        float(total_terminal),
        sum(float(value) for value in terms_terminal.values()),
    )


def test_resets_cover_sc1_count_range_and_exact_contacting_lines():
    env = BioMAREnv(_loaded().config, reward_registry=_loaded().reward_registry)
    reset = jax.jit(env.reset)
    counts = []
    expected_s = np.column_stack(
        (np.arange(10, dtype=np.float32) + 0.5, np.full(10, 0.5, np.float32))
    )
    contact_cutoff = 1.0

    for seed in range(96):
        _, state = reset(jax.random.PRNGKey(seed))
        s_alive = np.asarray(state.pops["S"].alive, dtype=bool)
        sc1_alive = np.asarray(state.pops["SC1"].alive, dtype=bool)
        s_pos = np.asarray(state.pops["S"].pos)[s_alive]
        sc1_pos = np.asarray(state.pops["SC1"].pos)[sc1_alive]
        counts.append(int(sc1_alive.sum()))

        np.testing.assert_allclose(s_pos[np.argsort(s_pos[:, 0])], expected_s)
        np.testing.assert_allclose(sc1_pos[:, 1], np.full(len(sc1_pos), 1.35))
        nearest_s = np.linalg.norm(
            sc1_pos[:, None, :] - s_pos[None, :, :], axis=-1
        ).min(axis=1)
        assert np.all(nearest_s <= contact_cutoff + 1.0e-6)
        for name in ("SC2", "A", "B"):
            assert int(np.asarray(state.pops[name].alive_count)) == 0

    assert set(counts) == set(range(5, 11))


def _force_stem_daughter(env, state, stem_name, daughter_index):
    static = env.type_static[stem_name]
    spans = _action_spans(static)
    pop = state.pops[stem_name]
    living_slots = np.flatnonzero(np.asarray(pop.alive, dtype=bool))
    assert living_slots.size > 0
    parent_slot = int(living_slots[0])
    pop = pop.replace(
        division_elapsed=pop.division_elapsed.at[parent_slot].set(12.0)
    )
    state = state.replace(pops={**state.pops, stem_name: pop})
    actions = _zero_actions(env)
    stem_actions = actions[stem_name]
    stem_actions = stem_actions.at[parent_slot, spans["p_birth"]].set(1.0)
    stem_actions = stem_actions.at[
        parent_slot, spans["p_differentiate"].start + daughter_index
    ].set(1.0)
    actions[stem_name] = stem_actions
    return env.step_core(state, actions)


def test_lifecycle_action_contract_and_native_stem_daughters():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    assert env.type_static["S"].action_dims["p_birth"] == 0
    assert env.type_static["S"].action_dims["p_die"] == 0
    assert env.type_static["S"].action_dims["vel"] == 0

    sc1 = env.type_static["SC1"]
    assert sc1.differentiate_child_types == ("SC1", "SC2", "A", "B")
    assert sc1.action_dims["p_birth"] == 1
    assert sc1.action_dims["p_differentiate"] == 4
    assert sc1.action_dims["p_die"] == 0
    assert sc1.action_dims["vel"] == 0

    sc2 = env.type_static["SC2"]
    assert sc2.differentiate_child_types == ("SC2", "A", "B")
    assert sc2.action_dims["p_birth"] == 1
    assert sc2.action_dims["p_differentiate"] == 3
    assert sc2.action_dims["p_die"] == 1
    assert sc2.action_dims["vel"] == 2

    for name in ("A", "B"):
        static = env.type_static[name]
        assert static.action_dims["p_birth"] == 0
        assert static.action_dims["p_differentiate"] == 0
        assert static.action_dims["p_die"] == 1
        assert static.action_dims["vel"] == 0

    _, initial = env.reset(jax.random.PRNGKey(7))
    initial_counts = {
        name: int(np.asarray(initial.pops[name].alive_count)) for name in TYPE_ORDER
    }
    for daughter_index, daughter_name in enumerate(("SC1", "SC2", "A", "B")):
        next_state = _force_stem_daughter(env, initial, "SC1", daughter_index)
        assert int(np.asarray(next_state.pops[daughter_name].alive_count)) == (
            initial_counts[daughter_name] + 1
        )

    with_sc2 = _force_stem_daughter(env, initial, "SC1", 1)
    with_sc2_counts = {
        name: int(np.asarray(with_sc2.pops[name].alive_count)) for name in TYPE_ORDER
    }
    for daughter_index, daughter_name in enumerate(("SC2", "A", "B")):
        next_state = _force_stem_daughter(env, with_sc2, "SC2", daughter_index)
        assert int(np.asarray(next_state.pops[daughter_name].alive_count)) == (
            with_sc2_counts[daughter_name] + 1
        )


def test_jitted_reset_and_step_are_finite():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    next_state = jax.jit(env.step_core)(state, _zero_actions(env))
    assert bool(jnp.all(jnp.isfinite(next_state.fields)))
    assert bool(jnp.isfinite(env._compute_global_reward(next_state)))


def test_s_is_fixed_while_sc1_relaxes_through_contact_forces():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    next_state = env.step_core(state, _zero_actions(env))
    np.testing.assert_allclose(next_state.pops["S"].pos, state.pops["S"].pos)
    alive = np.asarray(state.pops["SC1"].alive, dtype=bool)
    displacement = np.linalg.norm(
        np.asarray(next_state.pops["SC1"].pos)[alive]
        - np.asarray(state.pops["SC1"].pos)[alive],
        axis=1,
    )
    assert np.all(displacement > 0.0)


def test_task_manifest_declares_dev_capsule_and_packaged_choice():
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    assert manifest.task_id == "teloscope.developmental_zonation"
    assert manifest.version == "0.2.0"
    assert manifest.maturity == "executable"
    assert manifest.providers == (
        "teloscope.developmental-zonation",
    )
    assert manifest.hydra_choices == (
        "teloscope/developmental_zonation",
    )


def test_runner_uses_common_horizon_256_training_envelope():
    runner = OmegaConf.load(RUNNER)
    assert runner.experiment_file == (
        "configs/developmental_zonation_basic_environment.yaml"
    )
    assert runner.run.steps == 1024
    assert runner.run.seed == 0
    assert runner.run.name == "developmental-zonation-fate-zonation-base-s1024-seed0"
    assert len(runner.run.name) <= 80
    assert runner.training.algorithm == "mappo"
    assert runner.training.use_two_stream_rewards
    assert runner.training.global_credit_mode == "agent_life_gae"
    assert runner.training.agent_global_critic_input_profile == "compact_state"
    assert runner.training.horizon == 256
    assert runner.training.minibatch_size == 8192
    assert runner.training.wG == 1.0
    assert not runner.training.wG_schedule.enabled
    assert runner.compute.device == "gpu"
    assert runner.compute.num_envs == 64
    assert runner.compute.slurm.partition == "gpu"
    assert runner.compute.slurm.gpus_per_node is None
