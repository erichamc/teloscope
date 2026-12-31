# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import pytest

from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.config.runner_validation import validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import train
from teloscope_protuberance_formation.rewards import (
    ProtrusionParams, TASK_PROVIDER, _excess_protrusion_factors,
    _excess_protrusion_reward, _relative_protrusion_reward,
    _validate,
)

TASK = Path(__file__).resolve().parents[1]
BASE = np.column_stack((np.full(20, 9.75), np.arange(.25, 10, .5)))
SHEET = BASE - [.5, 0]
TERM = SimpleNamespace(params=ProtrusionParams(), weight=1.)


def sheet(layers):
    return np.concatenate([SHEET - [.5 * i, 0] for i in range(layers)])


def bud(layers=1, tiers=8, xs=(4.75, 5.25, 5.75)):
    return np.array([(9.25 - .5 * layers - .5 * i, x)
                     for i in range(tiers) for x in xs])


def signals(cells, shift=(0., 0.)):
    pos = np.full((128, 2), 1e4, np.float32)
    pos[:len(cells)] = cells
    pos = (pos + shift) % 10
    alive = np.arange(128) < len(cells)
    return dict(pos=dict(A=jnp.asarray(pos), Base=jnp.asarray((BASE + shift) % 10)),
                alive=dict(A=jnp.asarray(alive), Base=jnp.ones(20, bool)),
                alive_prev=dict(A=jnp.asarray(alive)), world_size=jnp.array([10., 10.]))


new_score = jax.jit(lambda s: _excess_protrusion_reward(TERM, s, ()))
old_score = jax.jit(lambda s: _relative_protrusion_reward(TERM, s, ()))


def score(cells, shift=(0., 0.)):
    return float(new_score(signals(cells, shift)))


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_same_bud_has_same_score_on_different_supporting_sheets(layers):
    cells = np.vstack((sheet(layers), bud(layers)))
    # H=4, W=1.5, 24 bud cells, one attached bud: all measured independently
    # of the 20/40/80 supporting cells.
    expected = .2 + .2 * (4 / 8.1) + .6 * (4 / (1.5 * 5)) * (4 / 8.1)
    assert score(cells) == pytest.approx(expected)
    if layers > 1:
        assert float(old_score(signals(cells))) < expected - .1


def test_flat_sheets_and_first_daughter():
    assert score(SHEET) == pytest.approx(1 / 6)
    for layers in (2, 4, 6):
        assert score(sheet(layers)) == pytest.approx(.2)
    for layers in (1, 2, 4):
        cells = np.vstack((sheet(layers), bud(layers, tiers=1, xs=(5.25,))))
        h, r = _excess_protrusion_factors(TERM, signals(cells))
        assert float(jnp.max(.2 * h)) == pytest.approx(.2 * .5 / 8.1)
        assert float(jnp.max(r)) == 0  # A single high cell gets height, not rod credit.
        assert score(cells) > score(sheet(layers))


def test_narrow_tall_bud_beats_wide_or_short_bud():
    narrow = np.vstack((sheet(2), bud(2)))
    wide = np.vstack((sheet(2), bud(2, xs=tuple(np.arange(3.75, 6.76, .5)))))
    short = np.vstack((sheet(2), bud(2, tiers=4)))
    assert score(narrow) > score(wide)
    assert score(narrow) > score(short)


def test_multiple_buds_stay_distinct_despite_connected_support():
    one = np.vstack((sheet(2), bud(2)))
    two = np.vstack((one, bud(2) + [0., 3.]))
    assert score(two) == pytest.approx(.2 + (score(one) - .2) / 4)
    # Full-credit legacy shaft remains full credit under v4.
    shaft = bud(1, tiers=17, xs=(4.75, 5.25))
    assert score(np.vstack((SHEET, shaft))) == pytest.approx(1.)
    assert score(shaft) == pytest.approx(.2)


def test_attachment_floating_cells_and_wrong_side():
    attached = np.vstack((SHEET, bud()))
    detached = bud() - [1., 0.]
    assert score(np.vstack((SHEET, detached))) == pytest.approx(.2)
    # A floating cell cannot inflate the reference surface or earn tip credit.
    assert score(np.vstack((sheet(2), [[2., .25]]))) == pytest.approx(.2)
    assert .2 < score(np.vstack((attached, [[2., .25]]))) < score(attached)
    underside = attached.copy()
    underside[:, 0] = (2 * BASE[0, 0] - underside[:, 0]) % 10
    assert score(underside) == pytest.approx(.2)
    # The upper tissue must retain a real contact path; missing a full tier
    # must not make a disconnected high section look like a supported bud.
    shaft = bud(1, tiers=17, xs=(4.75, 5.25))
    assert score(np.vstack((SHEET, shaft[:8], shaft[10:]))) < score(np.vstack((SHEET, shaft[:8])))


def test_periodic_translation_and_slot_order():
    cells = np.vstack((sheet(2), bud(2)))
    expected = score(cells)
    for shift in ((0., 5.), (0., .3), (3.1, 6.4)):
        assert score(cells, shift=shift) == pytest.approx(expected, abs=2e-6)
    assert score(cells[::-1]) == pytest.approx(expected)


def runner(version):
    cfg = OmegaConf.load(TASK / "tests/fixtures/anchored_parent_runner.yaml")
    cfg.experiment.rewards.terms.rod.kind = f"{TASK_PROVIDER}.anchored_protrusion_v{version}"
    return validate_runner_config(cfg, base_dir=TASK)


def test_native_environment_rewards_and_extinction():
    run = runner(4)  # Uses real provider discovery, not an injected registry.
    env = BioMAREnv(run.experiment, policy_params=run.policy.params)
    _, state = jax.jit(env.reset)(jax.random.key(4))
    assert float(env._compute_global_reward(state)) == pytest.approx(1 / 6)
    assert tuple(env.types) == ("A", "Base")
    cells = np.vstack((sheet(2), bud(2)))
    pop = state.pops["A"]
    alive = jnp.arange(128) < len(cells)
    pos = jnp.zeros_like(pop.pos).at[:len(cells)].set(cells)
    injected = state.replace(pops={**state.pops, "A": pop.replace(
        pos=pos, alive=alive, alive_count=jnp.int32(len(cells)),
        alive_idx=jnp.where(alive, jnp.arange(128), 128))}, cache=None)
    assert float(env._compute_global_reward(injected)) == pytest.approx(score(cells))
    actions = {t: jnp.zeros((ts.N, sum(ts.action_dims.values()))) for t, ts in env.type_static.items()}
    kill = {**actions, "A": actions["A"].at[:, -1].set(1)}
    step = jax.jit(env.step_core)
    extinct = step(state, kill)
    assert int(extinct.pops["A"].alive_count) == 0
    np.testing.assert_array_equal(extinct.pops["Base"].pos, state.pops["Base"].pos)
    assert float(env._compute_global_reward(extinct)) == pytest.approx(-.25)
    assert float(env._compute_global_reward(step(extinct, kill))) == 0.


def test_trainable_base_is_accepted_only_without_lifecycle_or_motion():
    experiment = runner(4).experiment
    base = replace(experiment.types["Base"], trainable=True)
    term = experiment.rewards.terms["rod"]

    def validate(candidate):
        configured = replace(experiment, types={**experiment.types, "Base": candidate})
        _validate(configured, "rod", term, TERM.params)

    validate(base)
    rejected = (
        replace(base, physics=replace(base.physics, stationary=False)),
        replace(base, actions=replace(base.actions, velocity=True)),
        replace(base, actions=replace(base.actions,
                proliferation=replace(base.actions.proliferation, enabled=True))),
        replace(base, actions=replace(base.actions,
                death=replace(base.actions.death, enabled=True))),
    )
    for candidate in rejected:
        with pytest.raises(ValueError, match="stationary|lifecycle|movement"):
            validate(candidate)


@pytest.mark.parametrize("version", [3, 4])
def test_native_training_update(version):
    run = runner(version)
    env = BioMAREnv(run.experiment, policy_params=run.policy.params)
    config = replace(run.training, horizon=4, num_envs=1, epochs=1,
                     minibatch_size=4 * env.type_static["A"].N,
                     policy_ctor=build_policy_ctor(run.policy), log_to_wandb=False,
                     donate_env_state=False, donate_trainstate=False)
    result = train(env, run.experiment, steps=1, config=config, rng_key=jax.random.key(7))
    for tree in (result["params_by_type"], result["metrics_time_env"]):
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(tree))
    assert set(result["params_by_type"]) == {"A"}
