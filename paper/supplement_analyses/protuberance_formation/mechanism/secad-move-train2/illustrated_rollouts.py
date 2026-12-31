# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired whole-tissue replays for the feedback guide. Use the archived interpreter."""
import argparse
import base64
import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.csgraph import connected_components

from confirm import CENTERS
from feedback_neck import geometry
from feedback_source_interaction import replace_response
from feedback_summary import estimate
from feedback_tests import permute_within
from replay import HERE, build


OUT = HERE / "evidence/illustrated-feedback"
START = {"short_only_motor": 0, "no_side_correction": 128, "mean_survival_signal": 128,
         "no_broad_slope_survival": 128, "shuffle_mortality": 128, "no_birth": 128, "no_shortage_response": 0,
         "no_broad_context": 0, "quarter_broad_context": 0}
CUSTOM = tuple(k for k in START if k != "no_birth")
FRAMES = tuple(range(0, 257, 4))
HELD_OUT = range(1968, 2000)


def intervene(index, action, obs, choose, live, key):
    active = lambda name: index == CUSTOM.index(name)
    a, _, ga, gd, dot, cross = jnp.moveaxis(obs, -1, 0)
    unit_dot = dot / jnp.maximum(ga*gd, 1e-12)
    unit_cross = cross / jnp.maximum(ga*gd, 1e-12)
    short_dir = jnp.stack((jnp.where(ga >= gd, 1., unit_dot),
                           jnp.where(ga >= gd, 0., -unit_cross)), axis=-1)
    motor = action[..., -2:]
    toward_short = short_dir*jnp.linalg.norm(motor, axis=-1, keepdims=True)
    # With no short gradient there is no short-directed drive.
    short_motor = jnp.where((ga > 1e-8)[..., None], toward_short, 0.)
    action = action.at[..., -2:].set(jnp.where(active("short_only_motor"), short_motor, motor))
    action = action.at[..., -1].set(jnp.where(active("no_side_correction"), 0., action[..., -1]))

    mean = jnp.sum(jnp.where(live, a, 0.)) / jnp.maximum(1, live.sum())
    fate_read = obs.at[..., 0].set(jnp.where(active("mean_survival_signal"), mean, a))
    fade = active("no_broad_slope_survival")
    fate_read = fate_read.at[..., 3:6].set(jnp.where(fade, 0., fate_read[..., 3:6]))
    altered_death = choose(fate_read)[..., 11]
    action = action.at[..., 11].set(jnp.where(fade | active("mean_survival_signal"), altered_death, action[..., 11]))
    noise = .9*jax.random.uniform(jax.random.fold_in(key, 422), live.shape)
    donors = permute_within((~live).astype(int), noise)
    action = action.at[..., 11].set(jnp.where(active("shuffle_mortality"), action[:, donors, 11], action[..., 11]))
    use_broad = active("no_broad_context") | active("quarter_broad_context")
    source_index = jnp.where(active("no_shortage_response"), 2, jnp.where(use_broad, 1, -1))
    return replace_response(source_index, action, obs, choose, live, key, log_odds=False,
                            weak_gain=jnp.where(active("no_broad_context"), 0., .25))


def frames(r):
    """Store display coordinates only after computing the physical contact graph."""
    packed = bytearray()
    for h in FRAMES:
        pos = r["pos"][h-1, r["alive"][h-1]] if h else r["before"][0, r["prev"][0]]
        adjacent, roots, depth = geometry(pos)
        _, labels = connected_components(adjacent, directed=False)
        attached = np.isin(labels, labels[roots])
        order = np.argsort(~attached, kind="stable")
        coords = np.column_stack((pos[:, 1], depth))[order]
        packed.extend([len(pos), int(attached.sum())])
        packed.extend(np.rint(coords*25.5).clip(0, 255).astype(np.uint8).tobytes())
    return base64.b64encode(packed).decode("ascii")


def metrics(r, start):
    height = r["height"][start:]
    return dict(tall=float(np.mean(height >= 4.05)), height=float(height.mean(dtype=float)),
                peak=float(height.max()), final_cells=int(r["alive"][-1].sum()),
                births=int(r["births"][start:].sum()), deaths=int(r["deaths"][start:].sum()),
                score=float(r["reward"].mean(dtype=float)))


def check_fork(base, changed, arm, t):
    # Same tissue, stores, clocks and random lineage history at the time of the cut.
    for key in ("before", "prev", "life", "store", "age"):
        np.testing.assert_array_equal(base[key][:t+1], changed[key][:t+1])
    a, b = (r["action"][t, base["prev"][t]] for r in (base, changed))
    if arm in ("mean_survival_signal", "no_broad_slope_survival", "shuffle_mortality"):
        selected = [11]
    elif arm in ("no_side_correction", "short_only_motor"):
        selected = [-2, -1]
    elif arm == "no_birth":
        selected = [10]
    else:
        selected = [4, 6, 8]
    np.testing.assert_array_equal(np.delete(a, selected, axis=1), np.delete(b, selected, axis=1))
    if arm == "shuffle_mortality":
        np.testing.assert_array_equal(np.sort(a[:, 11]), np.sort(b[:, 11]))
    if arm == "no_side_correction":
        np.testing.assert_array_equal(a[:, -2], b[:, -2])
        np.testing.assert_array_equal(b[:, -1], 0.)
    if arm == "no_birth":
        np.testing.assert_array_equal(changed["births"][t:], 0)


def run(actor):
    simulate = build(actor, True, action_intervention=intervene, intervention_names=CUSTOM)
    OUT.mkdir(parents=True, exist_ok=True)
    stats, bank = {}, {}
    for seed in (3, *HELD_OUT):
        base = simulate(seed, "native", 0, 256)
        native = {t: metrics(base, t) for t in (0, 128)}
        row = {"ordinary": native}
        clips = {}
        for arm in ("native", *START):
            if arm == "native":
                r = base
            else:
                start = START[arm]
                r = simulate(seed, arm, start, 256)
                check_fork(base, r, arm, start)
                row[arm] = metrics(r, start)
            displayed_height = [0., *r["height"][3::4].round(3).tolist()]
            clips[arm] = dict(frames=frames(r), height=[round(v, 3) for v in displayed_height])
        stats[seed] = row
        bank[seed] = clips
        print(actor, seed, flush=True)
    summary = {}
    for arm, start in START.items():
        outcomes = {}
        for k in stats[3][arm]:
            native = np.array([stats[s]["ordinary"][start][k] for s in HELD_OUT])
            cut = np.array([stats[s][arm][k] for s in HELD_OUT])
            outcomes[k] = dict(intact=estimate(native), changed=estimate(cut), delta=estimate(cut-native))
        summary[arm] = outcomes
    (OUT / f"{actor}.json").write_text(json.dumps(dict(
        start=START, confirmation=list(HELD_OUT), summaries=summary, seeds=stats), indent=1)+"\n")
    payload = dict(hours=FRAMES, base_x=CENTERS.tolist(), seeds=bank)
    (OUT / f"{actor}-frames.js").write_text(
        f'window.budReplays ??= {{}};\nwindow.budReplays.{actor}=' +
        json.dumps(payload, separators=(",", ":"))+";\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", choices=["symbolic", "reference"])
    run(parser.parse_args().actor)
