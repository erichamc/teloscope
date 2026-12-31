# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the trained population size policies and save the measurements of Figure 2.

The saved arrays are named by a letter and are measured as follows.

    A, B, C, D   Proliferation, death, cytokine flux and net growth of the naive policy against the sensed cytokine,
                 at targets of 4, 8, 12 and 16 cells.
    H            Proliferation against the sensed cytokine in the naive and the sensing-mutant-trained policy.
    G            Cell counts of both policies in a culture where a tenth of the founders cannot sense the cytokine.

    uv run --locked --group paper python paper/main_figures/figure2/replay_population_size.py [--out DIR]

The arrays named J are simulations of the published symbolic circuit with the response of the mutant-trained
policy added. Its fitted coefficients are published values, and these arrays are carried over from the saved file.
The four replays run in parallel, each in its own process, in the framework of its run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "tasks/population_size/runs"
RUN = {"naive": RUNS / "naive", "mutant_trained": RUNS / "sensing-mutant-trained"}
JOBS = [(name, mutants) for mutants in (False, True) for name in RUN]
PROFILE_KEYS = {"A": "p_birth", "B": "p_die", "C": "cytokine_flux", "D": "delta", "H": "p_birth"}
TARGETS = (4.0, 8.0, 12.0, 16.0)
CULTURES, HOURS = 128, 1000


def measure(name, mutants, cache):
    """Replay one policy in 128 cultures, with or without sensing mutants. Runs in its own process."""
    import numpy as np
    from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
    import population_size_profiles as analysis

    artifact = load_artifact(RUN[name])
    training = artifact.training_config
    assert (training.num_envs, training.horizon) == (CULTURES, 512)

    def sensing_mutants(cfg):
        analysis._pin_symbolic_target_field(cfg)
        analysis._set_observation_ko_mutant_prob(cfg, 0.1)

    env, adapters, params, dims_meta, meta = prepare_env_and_adapters(
        artifact, exp_cfg_override=sensing_mutants if mutants else None)
    seed = analysis.ESCAPE_MUTANT_ROLLOUT_SEED if mutants else int(training.seed) + 17
    dataset = analysis._run_tracer_rollout(env, adapters, params, CULTURES, HOURS, cache / "traces", seed,
                                           reset_zero=bool(getattr(training, "reset_zero", True)))
    arrays = {}
    if mutants:
        arrays["counts"] = analysis._compute_episode_alive_counts(
            dataset.episodes[0], ("A",), analysis.ESCAPE_MUTANT_HORIZON)
        arrays["max_agents"] = env.type_static["A"].N
    else:
        data = analysis._aggregate_type_rollout(dataset, "A")
        ts = env.type_static["A"]
        dims, move_dim = dims_meta["A"]
        def save(label, profiles):
            for key, profile in profiles.items():
                centers, mean, count, _, _ = analysis._profile_parts(profile)
                arrays[f"{label}/{key}"] = np.stack([centers, mean, count])
        if name == "naive":
            target_index = analysis._obs_index_for_field(tuple(ts.obs_spec), "target")
            cytokine_index = analysis._obs_index_for_field(tuple(ts.obs_spec), analysis.FIELD_NAME)
            for target in TARGETS:
                mask = analysis._combined_sample_mask(
                    data, analysis._obs_value_mask(data, obs_index=target_index, target_value=target))
                profiles = analysis._conditioned_line_profiles_for_target(
                    env, data, adapters["A"], params["A"], ts, dims, move_dim, meta,
                    sample_mask=mask, sweep_obs_index=cytokine_index)
                save(f"target_{target:g}", analysis._extract_birth_death_components(profiles, "A"))
        sample_seed = (seed + analysis._stable_seed_from_str("A")) & 0xFFFFFFFF
        profiles, _ = analysis._policy_profiles_for_type(
            env, data, adapters["A"], params["A"], ts, dims, move_dim, meta, sample_seed)
        save("all", analysis._extract_birth_death_components(profiles))
    np.savez(cache / f"{name}{'_mutants' if mutants else ''}.npz", **arrays)


def first_zero(x, y, valid):
    """The cytokine at which net growth first crosses zero, with near-zero endpoints taken in order."""
    import numpy as np
    for i in np.flatnonzero(valid[:-1] & valid[1:]):
        if abs(y[i]) <= 1e-8:
            return x[i]
        if abs(y[i + 1]) <= 1e-8:
            return x[i + 1]
        if y[i] * y[i + 1] < 0:
            return x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    raise ValueError("Missing equilibrium in the net-growth profile")


def interpolate(centers, values, counts, x):
    """A response on the common cytokine grid, held constant beyond its sampled range."""
    import numpy as np
    valid = np.isfinite(values) & (counts > 0) & np.isfinite(centers)
    order = np.argsort(centers[valid])
    c, v = centers[valid][order], values[valid][order]
    y = np.interp(x, c, v, left=v[0], right=v[-1])
    return y, np.isfinite(y)


def collect_profile(arrays, letter, parts, xlim):
    import numpy as np
    centers = [p[0] for p in parts]
    x = np.linspace(min(np.nanmin(c) for c in centers), max(np.nanmax(c) for c in centers),
                    max(c.size for c in centers))
    values = []
    for i, (c, mean, count) in enumerate(parts):
        y, valid = interpolate(c, mean, count, x)
        arrays[f"{letter}_x{i}"], arrays[f"{letter}_y{i}"] = x[valid], y[valid]
        values.append(y[valid])
        if letter == "D":
            arrays[f"D_marker{i}"] = [[first_zero(x, y, valid), 0.0]]
    lo, hi = np.min(np.concatenate(values)), np.max(np.concatenate(values))
    margin = (hi - lo) * .05
    arrays[f"{letter}_xlim"] = xlim
    arrays[f"{letter}_ylim"] = (0 if letter == "C" else lo - margin, hi + margin)


def main(argv):
    if argv[:1] == ["--measure"]:
        return measure(argv[1], argv[2] == "mutants", Path(argv[3]))
    import numpy as np
    from biomarl.release_runtime import in_runtime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for population_size.npz (default: this folder)")
    parser.add_argument("--jobs", type=int, default=4, help="Number of replays to run at once")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    def replay(job):
        name, mutants = job
        done = in_runtime(RUN[name], [Path(__file__).resolve(), "--measure", name,
                                      "mutants" if mutants else "intact", cache],
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"The replay of the {name} policy failed")

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, JOBS))

    with np.load(HERE / "population_size.npz") as saved:
        arrays = {key: saved[key] for key in saved.files
                  if key in ("framework_revision", "run_ids") or key.startswith("J_")}
    naive, trained = np.load(cache / "naive.npz"), np.load(cache / "mutant_trained.npz")
    for letter in "ABCD":
        collect_profile(arrays, letter, [naive[f"target_{t:g}/{PROFILE_KEYS[letter]}"] for t in TARGETS], (0.0, 3.0))
    collect_profile(arrays, "H", [data[f"all/{PROFILE_KEYS['H']}"] for data in (naive, trained)], (0.0, 2.5))
    cultures = [np.load(cache / f"{name}_mutants.npz") for name in RUN]
    for i, culture in enumerate(cultures):
        y = np.asarray(culture["counts"], dtype=np.float32).reshape(-1)
        valid = np.isfinite(y)
        arrays[f"G_x{i}"], arrays[f"G_y{i}"] = np.arange(y.size, dtype=np.int32)[valid], y[valid]
    arrays["G_xlim"] = (-.5, max(c["counts"].size for c in cultures) - 1)
    arrays["G_ylim"] = (0.0, max(float(c["max_agents"]) for c in cultures) + 1)
    np.savez_compressed(out / "population_size.npz", **arrays)
    print(f"Wrote {out / 'population_size.npz'}")


if __name__ == "__main__":
    main(sys.argv[1:])
