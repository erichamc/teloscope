# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the trained population size policies and save the cell counts of the Figure 1 panels.

    training.npz        The training-checkpoints run after 0, 4, 8, 20 and 512 updates, at a target of 12 cells for
                        200 hours (Extended Data Fig. 2).
    perturbations.npz   The naive policy at targets of 4, 8, 12 and 16 cells for 1,000 hours, with a population pulse
                        every 200 hours (Fig. 1).

    uv run --locked --group paper python paper/main_figures/figure1/population_size/replay.py [name] [--out DIR]

Each file is replayed in its own process, in the framework that its run needs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[3] / "tasks/population_size/runs"
RUN = {"training": RUNS / "training-checkpoints", "perturbations": RUNS / "naive"}
UPDATES = (0, 4, 8, 20, 512)
TARGETS = (4.0, 8.0, 12.0, 16.0)
HOURS = {"training": 200, "perturbations": 1000}


def pin_target(cfg, value, *, reward=False):
    """Give every culture the same target input. The checkpoint replay also sets the rewarded size."""
    field = cfg.world.fields["target"]
    field.init, field.init_min, field.init_max, field.init_integer = "zero", value, value, True
    if reward:
        cfg.rewards.terms["proliferation"].target["A"] = value


def measure(name, out):
    """Replay one panel. Runs in the framework of the run, in its own process."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import orbax.checkpoint as ocp
    from biomarl.analysis.capture import Tracer
    from biomarl.analysis.policy_probe import _patch_params_for_adapter, load_artifact, prepare_env_and_adapters
    from biomarl.analysis.types import TraceSpec

    artifact = load_artifact(RUN[name])
    training = artifact.training_config
    # One culture per replay, seeded from the training seed as in the paper's analysis.
    seed = int(training.seed) + 17

    def prepare(target, reward=False):
        return prepare_env_and_adapters(artifact, exp_cfg_override=lambda cfg: pin_target(cfg, target, reward=reward))

    def counts(env, adapters, params):
        data = Tracer(adapters, TraceSpec(["done"])).rollout(
            env, params, jax.random.PRNGKey(seed), episodes=1, max_steps=HOURS[name], run_dir=out / "traces",
            save_traces=False, reset_zero=bool(getattr(training, "reset_zero", True)))
        # The count after each transition: cells that are not done once the hour's births and deaths are applied.
        done = np.asarray(data.episodes[0].tensors["A/done"], dtype=bool)
        assert done.shape[0] == HOURS[name]
        return (~done).sum(axis=1).astype(np.float32)

    if name == "perturbations":
        series = []
        for target in TARGETS:
            env, adapters, params, _, _ = prepare(target)
            ts = env.type_static["A"]
            if not ts.pulse_enabled or ts.pulse_interval_min != ts.pulse_interval_max:
                raise ValueError("Expected a fixed perturbation interval")
            series.append(counts(env, adapters, params))
        np.savez(out / "perturbations.npz", targets=list(TARGETS), counts=np.stack(series),
                 pulse_interval=ts.pulse_interval_min)
        return

    env, adapters, final, _, meta = prepare(12.0, reward=True)
    ts = env.type_static["A"]

    def untrained():
        """The policy before its first update, initialized from the training seed."""
        rng, reset_key = jax.random.split(jax.random.PRNGKey(int(training.seed)))
        _, state = env.reset(reset_key)
        rng, init_key = jax.random.split(rng)
        rng, call_key = jax.random.split(rng)
        pop = state.pops["A"]
        variables = adapters["A"]._policy.init(
            init_key, jnp.asarray(env._observe_pack(state)["A"]), jnp.asarray(pop.biochem.tf),
            jnp.asarray(pop.biochem.rec), population_vec=jnp.asarray(env.population_pack(state)), rng=call_key)
        return {"A": _patch_params_for_adapter(variables["params"], ts, "generic")}

    def checkpoint(update):
        state = ocp.PyTreeCheckpointer().restore(str(RUN[name] / "checkpoints" / f"step_{update:08}"))
        return {"A": _patch_params_for_adapter(state["A"]["params"], ts, "generic",
                                               policy_params=meta.get("params") or {})}

    series = [counts(env, adapters, checkpoint(update) if update else untrained()) for update in UPDATES]
    np.savez(out / "training.npz", checkpoints=UPDATES, counts=np.stack(series))


def main(argv):
    if argv[:1] == ["--measure"]:
        return measure(argv[1], Path(argv[2]))
    from biomarl.release_runtime import in_runtime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", nargs="?", choices=tuple(RUN))
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for the saved counts (default: this folder)")
    parser.add_argument("--jobs", type=int, default=4, help="Number of replays to run at once")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def replay(name):
        done = in_runtime(RUN[name], [Path(__file__).resolve(), "--measure", name, out],
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"The replay of {name}.npz failed")
        print(f"Wrote {out / (name + '.npz')}")

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, [args.name] if args.name else list(RUN)))


if __name__ == "__main__":
    main(sys.argv[1:])
