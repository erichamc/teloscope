# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay or probe a survey task's trained (neural) and symbolic policies.

A study file supplies any of the hooks below. All are optional.

    measure(env, state, nxt, obs, actions) -> dict of arrays, recorded every hour (any shape)
    intervene(type, obs, tf, rec, key, action, condition) -> packed action (closed-loop cut;
        action(obs, tf, rec, key) is the unmodified policy of the arm being run)
    transform(env, state, time, condition) -> state (edit the physical state before the decision)
    post_actions(env, state, obs, actions, key, time, condition) -> actions
    probe(ctx) -> dict of arrays (open-loop: evaluate the policies on chosen inputs)

Closed-loop runs, with a task's name or number:

    uv run --locked --group paper python pages/tools/sim.py synchronized_oscillation \
        --study pages/analysis/study_synchronized_oscillation.py --arm neural symbolic \
        --conditions native uptake_x0 --seeds 67201 67202 --out pages/cache/105

writes <out>/<arm>-<condition>-<seed>.npz holding every measured series, the native global reward and its
terms, and the hourly living count of each type. The condition "native" skips intervene, transform and
post_actions, so it reproduces the ordinary policy.

Open-loop probes:

    ... sim.py synchronized_oscillation --study pages/analysis/study_synchronized_oscillation.py --probe --out <dir>

calls study.probe(ctx) once and writes <out>/probe.npz. With --record SEED ..., sim.py only records intact episodes of
the trained policy, in reference/<seed>.npz of the task's replay folder. ctx offers

    ctx.env                       the task environment
    ctx.neural(type)              f(obs, tf, rec, key) -> packed action, batched over cells
    ctx.symbolic(type)            the same for the symbolic policy
    ctx.reference(seed=None)      one intact episode of the trained policy: "inputs/<type>/obs", ".../tf", ".../rec"
                                  and "actions/<type>", each (hours, cells, width), and "populations/<type>/pos",
                                  ".../alive", "biochem/<type>/surf", ".../sec", ".../tf" and "fields", each with the
                                  initial state first
    ctx.slices(type)              {head name: slice} into the packed action (sec_prod, sec_release,
                                  field_endocytosis, p_birth, p_die, p_differentiate, vel, ...)
    ctx.features(type)            list of observation feature names, in order
    ctx.replays                   the task's replay folder, for a probe that reads the states of earlier replays

The neural policy samples its actions. Average ctx.neural over several keys for a mean response.

The trained policy is the run listed in RUNS below. The symbolic policy is the one named in refined_replays.json,
checked against its recorded hash. --policy FILE replays another module with actions(type, obs, tf, rec, key).
pages/tools/score.py scores a policy on the survey's 24 worlds, and pages/analysis/measure.py runs every replay of the
task pages. Replays go to pages/cache unless TELOSCOPE_REPLAYS names another folder.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parents[1]
REPO = FIGURE.parents[2]
REPLAYS = Path(os.environ.get("TELOSCOPE_REPLAYS", HERE.parent / "cache")).resolve()
# The task and the training seed studied in the task pages, by task number.
RUNS = {"001": ("cued_aggregation", 2), "002": ("group_sizing", 1), "003": ("partner_sorting", 2),
        "004": ("core_shell_assembly", 1), "109": ("noisy_migration", 1), "009": ("axis_selection", 0),
        "014": ("organizer_election", 1), "017": ("spot_spacing", 1), "020": ("positional_domains", 1),
        "023": ("scale_invariant_morphogen", 1), "104": ("scale_dependent_gradient", 2),
        "025": ("stem_proportioning", 0), "032": ("population_control", 1), "101": ("developmental_zonation", 0),
        "105": ("synchronized_oscillation", 1), "108": ("traveling_waves", 1), "110": ("signal_relay", 2),
        "123": ("immune_surveillance", 2)}
CASES = tuple(RUNS)
NUMBERS = {task: case for case, (task, _) in RUNS.items()}
REFERENCE_SEED = {"105": 1}          # the episode whose inputs the probes read, seed 0 for the other tasks


def case_number(name):
    """A task's number, from its number or its name."""
    case = NUMBERS.get(name, name)
    if case not in RUNS:
        raise argparse.ArgumentTypeError(f"Unknown task {name}. Choose from {', '.join(NUMBERS)}")
    return case


def read(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_folder(case):
    task, seed = RUNS[case]
    return REPO / "tasks" / task / "runs" / f"seed{seed}"


def start(case, script, arguments):
    """Start a script of this folder's analyses again in the framework of the task's trained run."""
    from biomarl.release_runtime import in_runtime
    paths = ("--study", "--out", "--policy")
    arguments = [str(Path(a).resolve()) if flag in paths else a for flag, a in zip([None, *arguments], arguments)]
    environment = dict(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                       TELOSCOPE_REPLAYS=str(REPLAYS))
    return in_runtime(run_folder(case), [Path(script).resolve(), *arguments, "--worker"], environment=environment).returncode


def load(case, policy=None):
    """Environment, trained run, simulation module and symbolic policy of a task."""
    simulation = module("page_simulation", HERE / "simulation.py")
    loaded = simulation.load(run_folder(case))
    refined = read(FIGURE / "refined_replays.json").get(case)
    if policy:
        path = Path(policy).resolve()
    elif refined:
        path = FIGURE / "refinements" / refined["policy"]
        assert digest(path) == refined["sha256"], "The symbolic policy changed since its recorded replay"
    else:
        path = FIGURE / "refinements" / f"{RUNS[case][0]}.py"
    sys.path.insert(0, str(FIGURE / "refinements"))
    return SimpleNamespace(case=case, env=loaded.env, artifact=loaded.artifact, simulation=simulation,
                           symbolic=module("page_policy", path))


def save(path, **arrays):
    """Write an .npz file under a temporary name first, so an interrupted run leaves no partial file."""
    import numpy as np
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def recorded_inputs(loaded, seed=None):
    """An intact episode of the trained policy with the inputs of every cell, recorded once and kept.

    The policy is evaluated in a compiled step of its own. Inside the compiled simulation, rounding differs in the
    last digit and the episode departs from the published one within some tens of hours.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.utils.trajectory import run_trajectory
    seed = REFERENCE_SEED.get(loaded.case, 0) if seed is None else seed
    path = REPLAYS / loaded.case / f"reference/{seed}.npz"
    if not path.is_file():
        artifact, inputs = loaded.artifact, {}
        fixed = bool(artifact.training_config.deterministic_birth_death)

        class Separate:
            def __init__(self, env, kind):
                self.static, self.kind = env.type_static[kind], kind
                actor, params = loaded.simulation.actor(env, artifact, kind), {"params": artifact.params_by_type[kind]}
                self.sample = jax.jit(lambda obs, tf, rec, key: actor.apply(
                    params, obs, tf, rec, rng=key, deterministic_birth_death=fixed, method=GenericPolicy.actor_sample))

            def apply(self, params, obs, tf, rec, *, rng, **_):
                n, width = obs.shape[0], sum(self.static.action_dims.values())
                shape = (jax.ShapeDtypeStruct((n, width), jnp.float32),
                         jax.ShapeDtypeStruct((n, self.static.R), jnp.float32))

                def evaluate(*values):
                    obs, tf, rec, key = (np.asarray(v) for v in values)
                    inputs.setdefault(self.kind, []).append((obs.copy(), tf.copy(), rec.copy()))
                    action, extra = self.sample(obs, tf, rec, key)
                    return np.asarray(action, np.float32), np.asarray(extra["rec_act"], np.float32)

                action, active = jax.pure_callback(evaluate, shape, obs, tf, rec, rng, vmap_method="sequential")
                return action, jnp.zeros((n,), jnp.float32), {"rec_act": active}

        episode = run_trajectory(loaded.env, steps=int(artifact.training_config.horizon), policy_ctor=Separate,
                                 policy_params={kind: {} for kind in artifact.params_by_type},
                                 rng=jax.random.PRNGKey(seed), deterministic_birth_death=fixed, record_rewards=False)
        arrays = {f"inputs/{kind}/{name}": np.stack([step[i] for step in steps])
                  for kind, steps in inputs.items() for i, name in enumerate(("obs", "tf", "rec"))}
        arrays |= {f"actions/{kind}": np.stack([step[kind] for step in episode.actions]) for kind in inputs}
        for group, names, steps in (("populations", ("pos", "alive", "life_id", "birth_parent"), episode.populations),
                                    ("biochem", ("surf", "sec", "tf"), episode.biochem)):
            arrays |= {f"{group}/{kind}/{name}": np.stack([np.asarray(step[kind][name]) for step in steps])
                       for kind in steps[0] for name in names if name in steps[0][kind]}
        arrays["fields"] = np.stack([np.asarray(step) for step in episode.fields])
        path.parent.mkdir(parents=True, exist_ok=True)
        save(path, **arrays)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def context(loaded):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.agents.policies.packer import RATE_ORDER, pack_actions

    env, artifact = loaded.env, loaded.artifact

    def slices(kind):
        dims, start, out = env.type_static[kind].action_dims, 0, {}
        for name in (*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"):
            width = int(dims.get(name, 0))
            if width:
                out[name] = slice(start, start + width)
                start += width
        return out

    def neural(kind):
        actor = loaded.simulation.actor(env, artifact, kind)
        variables = {"params": artifact.params_by_type[kind]}

        def one(o, t, r, k):
            return actor.apply(variables, o, t, r, rng=k, method=GenericPolicy.actor_sample,
                               deterministic_birth_death=artifact.training_config.deterministic_birth_death)[0]

        batched = jax.jit(jax.vmap(one))
        return lambda obs, tf, rec, key: batched(obs, tf, rec, jax.random.split(key, len(obs)))

    def symbolic(kind):
        dims = env.type_static[kind].action_dims
        return jax.jit(lambda obs, tf, rec, key: pack_actions(loaded.symbolic.actions(kind, obs, tf, rec, key), dims))

    return SimpleNamespace(env=env, neural=neural, symbolic=symbolic, reference=lambda seed=None: recorded_inputs(loaded, seed),
                           slices=slices, features=lambda kind: list(env.type_static[kind].obs_spec),
                           replays=REPLAYS / loaded.case, jnp=jnp, np=np)


def run(args):
    import jax
    import numpy as np
    endpoints = module("page_endpoints", HERE / "endpoints.py")
    loaded = load(args.case, args.policy)
    study = module("page_study", args.study.resolve()) if args.study else SimpleNamespace()
    if args.record is not None:
        for seed in args.record:
            recorded_inputs(loaded, seed)
            print(RUNS[args.case][0], "recorded episode", seed, flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if args.probe:
        result = {k: np.asarray(v) for k, v in study.probe(context(loaded)).items()}
        save(args.out / "probe.npz", **result)
        print(RUNS[args.case][0], "probe", len(result), "arrays", flush=True)
        return
    full = int(loaded.artifact.training_config.horizon)
    horizon = args.steps or full
    hooks = SimpleNamespace(**{name: getattr(study, name) for name in
                               ("measure", "intervene", "transform", "post_actions") if hasattr(study, name)})
    for arm in args.arm:
        for condition in args.conditions:
            seeds = [s for s in args.seeds if args.again or not (args.out / f"{arm}-{condition}-{s}.npz").is_file()]
            if not seeds:
                continue
            simulate = loaded.simulation.make_simulation(loaded.env, loaded.artifact, hooks, condition,
                                                         None if arm == "neural" else loaded.symbolic, horizon)
            for seed in seeds:
                series = {k: np.asarray(v) for k, v in jax.device_get(simulate(seed)).items()}
                score = float(endpoints.objective(args.case, series)) if horizon == full else float("nan")
                save(args.out / f"{arm}-{condition}-{seed}.npz", score=score, **series)
                print(RUNS[args.case][0], arm, condition, seed, f"{score:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", type=case_number, help="A task's name or number")
    parser.add_argument("--study", type=Path)
    parser.add_argument("--policy", type=Path, help="Another symbolic policy file, used for the symbolic arm")
    parser.add_argument("--arm", nargs="+", choices=("neural", "symbolic"), default=["neural"])
    parser.add_argument("--conditions", nargs="+", default=["native"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[67201])
    parser.add_argument("--steps", type=int, help="Shorter than the task horizon")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--record", nargs="+", type=int, metavar="SEED", help="Record intact episodes with every cell's inputs")
    parser.add_argument("--again", action="store_true", help="Replay worlds that are already saved")
    parser.add_argument("--out", type=Path, help="Default: the task's folder in pages/cache")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out or REPLAYS / args.case
    if not args.worker:
        sys.exit(start(args.case, __file__, sys.argv[1:]))
    run(args)


if __name__ == "__main__":
    main()
