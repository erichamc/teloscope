# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Write one trained policy and its task settings as a file the browser engine can run.

Settings are read from the simulator after it has resolved the run's configuration, so defaults that a
saved configuration leaves out are written explicitly. Anything the browser engine does not implement
stops the export. From the repository root:

    uv run --locked biomarl-runtime script RUN website/tools/export.py RUN OUTPUT.json [--height H] [--untrained SEED]

--height places the tissue in a taller world with the same grid spacing, as Figure 3C does for protuberances.
--untrained replaces the trained weights with random ones, as biomarl-animate --random-policy does.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

import numpy as np

HEADS = ("rates", "endo", "bd", "differentiate", "move")
# Policies whose outputs change by more than check_steps.mjs allows when their weights are stored in three bytes.
FULL_PRECISION = {"scale_dependent_gradient", "traveling_waves"}


def number(value):
    """A float as JSON writes it, without the noise of single precision."""
    return float(f"{float(value):.9g}")


def placement(p, default_mode="uniform"):
    get = (lambda k: p.get(k)) if isinstance(p, dict) else (lambda k: getattr(p, k, None))
    out = {"mode": get("mode") or default_mode, "spacing": get("spacing") or "random"}
    if out["mode"] not in ("uniform", "box", "annulus") or out["spacing"] not in ("random", "equal", "hex"):
        raise NotImplementedError(f"placement {out}")
    for k in ("min", "max", "center"):
        if get(k) is not None:
            out[k] = [float(v) for v in get(k)]
    for k in ("radius_min", "radius_max", "fraction"):
        if get(k) is not None:
            out[k] = float(get(k))
    return out


def cue(spec, field_names):
    """An external field and its schedule."""
    cfg, p = spec.cfg, dict(spec.cfg.params)
    name = str(spec.name).split(".")[-1]
    if spec.mode != "set" or spec.input_idx.shape[0] or spec.ligand_idx.shape[0] or spec.output_idx.shape[0] != 1:
        raise NotImplementedError(f"external field {name}")
    out = {"field": field_names[int(spec.output_idx[0])]}
    if name == "time_signal" and p.get("mode") == "random_steps":
        return out | {"kind": "steps", "count": int(p["k"]), "interval": [int(p["min_interval"]), int(p["max_interval"])],
                      "value": [float(p["min_value"]), float(p["max_value"])]}
    if name in ("transient_linear_gradient", "constant_linear_gradient"):
        until = int(p.get("cue_steps", 64)) if name.startswith("transient") else None
        return out | {"kind": "ramp", "axis": int(p.get("axis", 1)), "amplitude": float(p.get("amplitude", 1.0)),
                      "descending": bool(p.get("high_at_min", name.startswith("transient"))), "until": until}
    if name == "border_pulses_v1":
        return out | {"kind": "pulses", "horizon": int(p["horizon"]), "count": int(p["pulse_count"]),
                      "tail": int(p["tail_steps"]), "width": 12, "edge": 1.0}
    raise NotImplementedError(f"external field {name}")


def option(name):
    """Take `name VALUE` out of the command line."""
    if name not in sys.argv:
        return None
    i = sys.argv.index(name)
    value = float(sys.argv[i + 1])
    del sys.argv[i:i + 2]
    return value


def heighten(cfg, height):
    """The same tissue in the middle of a taller world."""
    cfg, (rows, columns), (old, width) = deepcopy(cfg), cfg.world.grid, cfg.world.size
    cfg.world.size, cfg.world.grid = [height, width], [round(rows * height / old), columns]
    if cfg.world.grid[0] * old != rows * height:
        raise ValueError(f"a height of {height} changes the grid spacing")
    for c in cfg.types.values():
        p = c.initial_placement
        if p.mode != "box" or getattr(p, "placements", None):
            raise NotImplementedError("a taller world for this placement")
        p.min, p.max = ([q[0] + (height - old) / 2, q[1]] for q in (p.min, p.max))
    return cfg


def trained_height(run):
    return float(json.loads((Path(run) / "configs/experiment.json").read_text())["world"]["size"][0])


def load(run, height=None):
    """The simulator, policies and weights of a run. Cell types without a policy have no saved weights."""
    from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
    artifact = load_artifact(run, load_params=True)
    if height:
        artifact = replace(artifact, experiment_config=heighten(artifact.experiment_config, height))
    for t, c in artifact.experiment_config.types.items():
        if not c.trainable:
            artifact.params_by_type.setdefault(t, {})
    return prepare_env_and_adapters(artifact)[:3]


def pinned(ts):
    """The level at which surface ligands are held in every cell from the start, or None for any other mutation."""
    fixed = ts.mut_surf_has_bounds and ts.mut_surf_min_value == ts.mut_surf_max_value and ts.mut_surf_mode == "sampled"
    always = ts.mut_surf_timing == "initialized" and ts.mut_surf_p_step == ts.mut_surf_p_agent == 1 and not ts.mut_surf_prolif_only
    return number(ts.mut_surf_min_value) if fixed and always else None


def refuse_unsupported(env):
    """Stop on any mechanism of the simulator that the browser engine leaves out."""
    checks = {
        "field substeps": env._field_substeps_configured, "surface repulsion": env._surface_mechanics_repulsion_enabled,
        "field perturbation": env.world_static.has_field_perturbation, "dimension": env.world_dim != 2,
        "boundary": env.cfg.world.boundary not in ("wrap", "clamp"), "step": env.step_duration != 1.0,
        "initial fields": any(m != "zero" for m in env._field_init_modes),
    }
    for t, ts in env.type_static.items():
        checks |= {f"{t} {k}": v for k, v in {
            "receptors": ts.R, "TF updates": ts.tf_update_alpha, "sensing noise": ts.has_sensing_noise,
            "static differentiation": ts.static_differentiate_mask,
            "machinery": ts.machinery_production_enabled or ts.machinery_secretion_enabled or ts.machinery_endocytosis_enabled,
            "stress": ts.machinery_stress_surface_idx >= 0 or ts.machinery_stress_secreted_idx >= 0 or ts.machinery_stress_release_rate,
            "spawning": ts.spawn_prob, "pulse": ts.pulse_enabled and (ts.pulse_kind != "size" or ts.pulse_step_windows),
            "field susceptibility": ts.sus_field_idx.shape[0],
            "lifecycle mutations": ts.has_lifecycle_mutation, "observation mutations": ts.has_observation_mutation,
            "action mutations": ts.has_action_scale_mutation, "policy mutations": ts.has_policy_mutation,
            "channel mutations": ts.mut_surf_idx.shape[0] and pinned(ts) is None or ts.mut_sec_idx.shape[0] or ts.mut_tf_idx.shape[0],
            "untrained policy": not ts.trainable and ts.policy_driven_when_untrainable,
            "TF initialization": ts.trainable and ts.tf_init_mode != "orthogonal_by_type",
        }.items()}
    bad = [k for k, v in checks.items() if v]
    if bad:
        raise NotImplementedError("the browser engine does not implement: " + ", ".join(bad))


def static(names, values, mask):
    return {n: number(v) for n, v, m in zip(names, np.asarray(values), np.asarray(mask)) if m}


def grouped(data, count):
    """The `count` highest bytes of each float32: all first bytes, then all second, and so on.

    Bytes of the same position resemble each other, so they compress better together. Three bytes round each
    weight with a relative error of at most 2**-16."""
    dropped = 8 * (4 - count)
    bits = np.asarray(data, "<f4").view("<u4").astype(np.uint64)
    top = (bits + (1 << dropped >> 1)) >> dropped
    if not np.isfinite((top << dropped).astype("<u4").view("<f4")).all():
        raise ValueError("a weight is not finite")
    return b"".join(((top >> 8 * k) & 255).astype(np.uint8).tobytes() for k in reversed(range(count)))


def network(params, full):
    """Actor weights as one block, in the order the browser engine reads them."""
    flat = {}
    def walk(node, path=""):
        for k, v in node.items():
            walk(v, f"{path}{k}/") if hasattr(v, "items") else flat.__setitem__(path + k, np.asarray(v, np.float32))
    walk(params)
    layers, blocks, i = [], [], 0
    while f"actor_net/layers_{i}/kernel" in flat:            # Dense, LayerNorm, tanh
        kernel = flat[f"actor_net/layers_{i}/kernel"]
        layers.append(list(kernel.shape))
        blocks += [kernel, flat[f"actor_net/layers_{i}/bias"], flat[f"actor_net/layers_{i + 1}/scale"], flat[f"actor_net/layers_{i + 1}/bias"]]
        i += 3
    heads = {}
    for h in HEADS:
        prefix = f"{h}_logits" if h in ("bd", "differentiate") else f"{h}_mu"
        if f"{prefix}/kernel" not in flat:
            continue
        kernel = flat[f"{prefix}/kernel"]
        heads[h] = list(kernel.shape)
        blocks += [kernel, flat[f"{prefix}/bias"]]
        if f"{h}_logstd" in flat:
            blocks.append(np.broadcast_to(flat[f"{h}_logstd"], (kernel.shape[1],)))
    data = np.concatenate([np.ascontiguousarray(b).ravel() for b in blocks]).astype("<f4")
    return {"format": "float32" if full else "float24", "layers": layers, "heads": heads, "weights": base64.b64encode(grouped(data, 4 if full else 3)).decode()}


def reward(env, height=None):
    """The global reward, which all cells share, with the weights that its terms have at the end of training."""
    terms = []
    for name, term in env.cfg.rewards.terms.items():
        schedule, params = term.weight_schedule, term.params
        weight = float(schedule.end if schedule is not None and schedule.enabled else term.weight)
        if term.scope != "global" or not weight:
            continue
        kind = (term.kind or name).split(".")[-1]
        values = {} if params is None else params if isinstance(params, dict) else asdict(params)
        values |= {k: getattr(term, k) for k in ("types", "target_type", "radius", "target", "permissivity") if getattr(term, k, None) is not None and k not in values}
        terms.append({"kind": kind, "weight": number(weight)} | values)
        if height and "span" in "".join(values):         # judged by the height of the world in which the policy was trained
            terms[-1]["world_height"] = height
    return {"from": int(env.cfg.rewards.burn_in_steps or 0), "terms": terms}


def untrained(env, adapters, seed):
    """The weights that training starts from: the initialization of `biomarl-animate --random-policy`."""
    import jax
    from biomarl.utils.policy_initialization import initialize_random_policy_params
    return initialize_random_policy_params(env, env.cfg, lambda _, t: adapters[t]._policy, rng_key=jax.random.PRNGKey(seed))


def pack(run, height=None, start=None):
    env, adapters, params = load(run, height)
    if start is not None:
        params = untrained(env, adapters, int(start))
    refuse_unsupported(env)
    cfg, world = env.cfg, env.cfg.world
    fields = []
    for i, name in enumerate(env.world_static.field_names):
        f = {"name": name, "diffusion": number(env.world_static.diffusion.ravel()[i]), "decay": number(env.world_static.decay.ravel()[i])}
        noise, spatial = float(env.world_static.environment_noise_scale[i]), env._field_spatial_noise_scales[i]
        if noise:
            sigma = 0.5 * noise
            a = 1 / sigma
            f["noise"] = {"sigma": sigma, "mean": 0.5 * (1 + math.erf(a / math.sqrt(2))) + sigma * math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi)}
        if spatial:
            f["texture"] = {"scale": spatial, "kernel": int(round(env._field_spatial_noise_kernel_sizes[i]))}
        fields.append(f)
    surface = list(dict.fromkeys(s for t in env.types for s in cfg.types[t].biochem.surface))
    types = []
    for t in env.types:
        ts, c = env.type_static[t], cfg.types[t]
        a, place = c.actions, c.initial_placement
        lo, hi = (c.min_initial, c.max_initial) if c.min_initial is not None and c.max_initial is not None else \
                 (c.init_count, c.init_count) if c.init_count is not None else (0, ts.N)
        placements = getattr(place, "placements", None)
        one = {
            "name": t, "slots": int(ts.N), "initial": [int(lo), int(hi)], "radius": number(ts.cell_radius),
            "vmax": number(ts.vmax), "stationary": bool(ts.stationary), "contact_forces": bool(c.physics.contact_forces),
            "surface": list(c.biochem.surface), "secreted": list(c.biochem.secreted),
            "placements": [placement(p) for p in placements] if placements else [placement(place)],
            "static": {"surf_prod": static(c.biochem.surface, ts.static_surf_prod, ts.static_surf_prod_mask),
                       "surf_decay": static(c.biochem.surface, ts.static_surf_decay, ts.static_surf_decay_mask),
                       "sec_prod": static(c.biochem.secreted, ts.static_sec_prod, ts.static_sec_prod_mask),
                       "sec_decay": static(c.biochem.secreted, ts.static_sec_decay, ts.static_sec_decay_mask),
                       "sec_release": static(c.biochem.secreted, ts.static_sec_release, ts.static_sec_release_mask)},
            "caps": {"prod": number(ts.production_cap), "decay": number(ts.decay_cap),
                     "release": number(ts.secreted_release_cap), "endo": number(ts.endocytosis_cap)},
            "min_division_time": number(ts.min_division_time), "min_death_time": number(ts.min_death_time),
            "divide_probability": number(ts.prolif_prob), "death_probability": number(ts.death_prob),
        }
        if ts.random_move_scale:
            one["random_velocity"] = number(ts.random_move_scale * ts.vmax)
        if ts.sus_surface_idx.shape[0]:
            if bool(np.any(np.asarray(ts.sus_surface_normalize))):
                raise NotImplementedError("mean-normalized susceptibility")
            one["killed_by"] = [{"ligand": c.biochem.surface[int(i)], "midpoint": number(m), "steepness": number(s)}
                                for i, m, s in zip(ts.sus_surface_idx, ts.sus_surface_mid, ts.sus_surface_steep)]
        if ts.velocity_requires_contact and ts.action_dims["vel"]:
            one["moves_in_contact"] = True
        if ts.mut_surf_idx.shape[0]:
            one["pinned"] = {c.biochem.surface[int(i)]: pinned(ts) for i in ts.mut_surf_idx}
        if ts.pulse_enabled:
            one["pulse"] = {"change": [int(ts.pulse_delta_min), int(ts.pulse_delta_max)], "interval": [int(ts.pulse_interval_min), int(ts.pulse_interval_max)],
                            "alive": [int(ts.pulse_min_alive), int(min(ts.pulse_max_alive, ts.N))], "repeat": bool(ts.pulse_repeat)}
        if ts.trainable:
            dims_t = dict(ts.action_dims)
            one |= {
                "observes": list(ts.obs_spec if not ts.so2_layout else c.observables.features), "invariant": bool(ts.so2_layout),
                "tf": [number(v) for v in np.asarray(env._type_tf_init[t])],
                "actions": {"surf_prod": list(a.surface_prod_channels), "surf_decay": list(a.surface_decay_channels),
                            "sec_prod": list(a.secreted_prod_channels), "sec_decay": list(a.secreted_decay_channels),
                            "sec_release": list(a.secreted_release_channels), "endo": list(a.field_endocytosis_channels),
                            "divide": bool(dims_t["p_birth"]), "die": bool(dims_t["p_die"]), "move": bool(dims_t["vel"])},
                "network": network(params[t], Path(run).resolve().parents[1].name in FULL_PRECISION),
            }
            if ts.differentiate_enabled:
                one["differentiate"] = {"stem": bool(ts.differentiate_stem), "into": list(ts.differentiate_child_types)}
        types.append(one)
    training = json.loads((Path(run) / "configs/training.json").read_text())
    adhesion = {} if not env._surface_mechanics_enabled else {"adhesion": {
        "ligands": list(env._surface_mechanics_molecules), "scale": number(env._surface_mechanics_adhesion_scale),
        "affinity": [[number(v) for v in row] for row in np.asarray(env._surface_mechanics_adhesion_affinity)],
        "strongest": None if env._surface_mechanics_max_pair_strength is None else number(env._surface_mechanics_max_pair_strength)}}
    return {
        "boundary": world.boundary, "size": [float(v) for v in world.size[:2]], "grid": [int(v) for v in world.grid],
        "mirror": list(env._configured_initial_symmetry_axes()), "fields": fields, "surface": surface, "adhesion_pad": env._adhesion_pad, "k_repulsion": env._k_repulsion, "k_adhesion": env._k_adhesion,
        "cues": [cue(s, env.world_static.field_names) for s in env._exo_specs] if env._exo_enabled else [],
        "horizon": int(training.get("horizon") or training["wandb_config"]["training"]["horizon"]), "reward": reward(env, height and trained_height(run)), "types": types,
    } | adhesion


if __name__ == "__main__":
    height, start = option("--height"), option("--untrained")
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    data = pack(run, height, start)
    out.write_text(json.dumps({"task": run.resolve().parents[1].name, "run": run.name} | ({} if start is None else {"untrained": int(start)}) | data, separators=(",", ":")))
    print(f"{out.name}: {out.stat().st_size / 1024:.0f} KB")
