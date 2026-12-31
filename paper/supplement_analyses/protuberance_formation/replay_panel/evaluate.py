# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay a selected Protuberance formation checkpoint in its replay-compatible task environment."""
import argparse
from collections import deque
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.utils.trajectory import build_frame_spec, run_trajectory
from biomarl.viz.animate import _policy_ctor_from_metadata
from biomarl.viz.render_cli import add_render_style_arguments, build_render_config
from teloscope_protuberance_formation.rewards import (
    _excess_protrusion_reward, _periodic_delta, _sheet_height, component_labels,
)

HERE = Path(__file__).resolve().parent
STEPS = 256
FRAME = 7 * STEPS // 8


def supported_height(pos, alive, base, base_alive, world, params):
    """Maximum attached tip distance above the v4 sheet reference in world units."""
    depth = (base[jnp.argmax(base_alive), 0] - pos[:, 0]) % world[0]
    dx_base = _periodic_delta(pos[:, None, 1] - base[None, :, 1], world[1])
    cutoff2 = params.connection_distance ** 2
    roots = alive & (depth > 0) & jnp.any(
        (dx_base**2 + depth[:, None]**2 <= cutoff2) & base_alive[None, :], axis=1
    )
    dx = _periodic_delta(pos[:, None, 1] - pos[None, :, 1], world[1])
    near = dx**2 + (depth[:, None] - depth[None, :])**2 <= cutoff2
    labels = component_labels(near & alive[:, None] & alive[None, :], alive)
    supported = jnp.zeros(alive.size + 1, dtype=bool).at[labels].max(roots)
    attached = alive & supported[labels]
    sheet = _sheet_height(depth, attached, dx_base, base_alive, params.cell_diameter)
    excess = jnp.max(jnp.where(attached, depth - sheet, 0.0))
    return jnp.where(excess > 1e-6 * params.cell_diameter, excess, 0.0)


def metric_function(experiment):
    world = jnp.asarray(experiment.world.size)
    term = experiment.rewards.terms['rod']
    assert term.kind.endswith('.anchored_protrusion_v4') and term.weight == 1

    def frame(inputs):
        pos, alive, base, base_alive, previous = inputs
        signals = dict(pos=dict(A=pos, Base=base), alive=dict(A=alive, Base=base_alive),
                       alive_prev=dict(A=previous), world_size=world)
        return (_excess_protrusion_reward(term, signals, ()),
                supported_height(pos, alive, base, base_alive, world, term.params))

    return jax.jit(lambda arrays: jax.lax.map(frame, arrays))


def make_trajectory(saved, env, seed):
    return run_trajectory(
        env, steps=STEPS, policy_ctor=_policy_ctor_from_metadata(saved),
        policy_params=saved.params_by_type, rng=seed, record_rewards=False,
        deterministic_birth_death=saved.training_config.deterministic_birth_death,
        actor_only_policy_eval=saved.training_config.individual_critic_input_profile == 'compact_state',
    )


def summarize_trajectory(trajectory, measure):
    populations = trajectory.populations
    arrays = tuple(jnp.asarray(np.stack([f[name][key] for f in populations]))
                   for name in ('A', 'Base') for key in ('pos', 'alive'))
    alive = arrays[1].astype(bool)
    rewards, heights = map(np.asarray, measure((
        arrays[0], alive, arrays[2], arrays[3].astype(bool),
        jnp.concatenate([alive[:1], alive[:-1]]),
    )))
    assert len(heights) == STEPS + 1 and np.isfinite(heights).all() and np.isfinite(rewards).all()
    return rewards[1:], heights


def save_example(saved, env, seed, task, output, expected, measure):
    from importlib.util import spec_from_file_location, module_from_spec
    camera_module = spec_from_file_location('protrusion_camera', task/'analysis/protrusion_camera.py')
    camera = module_from_spec(camera_module)
    camera_module.loader.exec_module(camera)
    tr = make_trajectory(saved, env, seed)
    score, height = summarize_trajectory(tr, measure)
    np.testing.assert_allclose(score.mean(dtype=float), expected['score'], rtol=1e-6)
    assert int(height.argmax()) == expected['peak_step']
    grid = json.loads((HERE.parents[1]/'survey_task_grid/settings.json').read_text())
    style = {**grid['render'], **grid['tasks']['102'].get('render', {})}
    ap = argparse.ArgumentParser()
    add_render_style_arguments(ap)
    config = build_render_config(ap.parse_args(style['args'] + style.get('extra_args', [])),
                                 width=style['pixels'], height=style['pixels'])
    r, info = camera.visible_growth_camera(build_frame_spec(env, saved.experiment_config),
                                           config, tr.populations)
    assert r.backend_active == 'wgpu'
    r.config.fields.alpha, r.config.fields.gamma = config.fields.alpha, config.fields.gamma
    states, biochem, fields = tr.summary_inputs()
    r._prepare_field_scale(fields)
    r._prepare_signal_scales(states, biochem)
    contexts = r._prepare_frame_contexts(states)
    assert not config.layers.trails
    trails = {name: deque(maxlen=config.agents.trail_length) for name in r.spec.agent_types}
    pixels, _ = r.render_centered_frame(states[FRAME], biochem[FRAME], fields[FRAME],
                                         t=FRAME, trail_histories=trails, frame_context=contexts[FRAME])
    Image.fromarray(pixels).save(output)
    return info


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('artifact', type=Path)
    cli.add_argument('--task', type=Path, required=True)
    cli.add_argument('--label', required=True)
    cli.add_argument('--frame-only', action='store_true')
    args = cli.parse_args()
    saved = load_training_artifact(args.artifact, load_params=True, load_train_state=False,
                                   compatibility_level='replay')
    saved.require('replay')
    seed = saved.training_config.seed
    cfg = saved.experiment_config
    assert list(cfg.types) == ['A', 'Base'] and cfg.time.step_unit == 'hour' and cfg.time.step_duration == 1
    env = BioMAREnv(cfg, policy_params=saved.metadata['extra']['policy']['params'],
                     resolved_biophysics=saved.metadata['extra']['biophysics']['resolved'])
    measure = metric_function(cfg)
    dest = HERE/'data'/f'{args.label}-train{seed}'
    dest.mkdir(parents=True, exist_ok=True)
    record = dest/'evaluation.json'
    if args.frame_only:
        info = json.loads(record.read_text())
        assert Path(info['artifact']).resolve() == args.artifact.resolve()
        best = max(info['rollouts'], key=lambda row: row['score'])
        info['camera'] = save_example(saved, env, best['replay_seed'], args.task, dest/'step224.png', best, measure)
        info['frame_step'] = FRAME
        record.write_text(json.dumps(info, indent=2)+'\n')
        return
    rows, scores, heights = [], [], []
    for replay in range(16):
        tr = make_trajectory(saved, env, replay)
        reward, h = summarize_trajectory(tr, measure)
        peak = int(h.argmax())
        rows.append(dict(replay_seed=replay, score=float(reward.mean(dtype=float)),
                         peak_step=peak, peak_height=float(h[peak])))
        scores.append(reward)
        heights.append(h)
        print(args.label, 'training', seed, 'replay', replay, rows[-1], flush=True)
        del tr
    np.savez_compressed(dest/'series.npz', step_reward=np.stack(scores), supported_height=np.stack(heights))
    summary = dict(label=args.label, training_seed=seed, artifact=str(args.artifact.resolve()),
                   steps=STEPS, score_mean=float(np.mean([r['score'] for r in rows])),
                   score_variance=float(np.var([r['score'] for r in rows], ddof=1)),
                   mean_peak_time_h=float(np.mean([r['peak_step'] for r in rows])),
                   best_replay_seed=max(rows,key=lambda r:r['score'])['replay_seed'], rollouts=rows)
    record.write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    main()
