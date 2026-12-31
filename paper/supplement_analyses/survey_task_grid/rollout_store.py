# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Read or replay the survey figures' saved trajectories.

Run this module without arguments to populate every numeric reference. Pass
task directory names to limit it to those tasks, and --jobs to set the number
of parallel replays (default 4). Every array is checked
against the original names, dtypes, shapes and values before it is cached.
The original worker is retained because its hash identifies each reference.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FRAMEWORK = REPO / "framework"
INDEX = HERE / "replays.json"
# Matches the notice verified by biomarl.release_runtime._training_sources.
RELEASE_HEADER_SHA256 = "41e89f6b3d4cfd04ac6d630939db8d6468256f5ec356feff61b799379bff21d8"

_index = None
_runs = None


def index():
    """Each of the paper's saved rollouts: the run it replays, the seed and length, and its digests."""
    global _index
    if _index is None:
        _index = json.loads(INDEX.read_text())["rollouts"] if INDEX.is_file() else {}
    return _index


def replay_worker_sha256():
    """Hash the original worker bytes that identified the paper's rollouts."""
    worker = HERE / "replay_worker.py"
    notice, separator, source = worker.read_bytes().partition(b"\n\n")
    if hashlib.sha256(notice + separator).hexdigest() != RELEASE_HEADER_SHA256:
        raise ValueError(f"Invalid release header in {worker}")
    return hashlib.sha256(source).hexdigest()


def rollout_key(identity):
    """Recover the archived key without depending on the original machine's paths."""
    matches = [item["record"]["cache_key"] for item in index().values()
               if item["record"]["identity"] == identity]
    if len(matches) != 1:
        raise ValueError(f"Expected one reference rollout for these files, seed, steps and worker, got {len(matches)}")
    return matches[0]


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arrays_sha256(path):
    """A digest of the arrays in an .npz file: names, types, shapes and values, not the file's bytes.

    Two files written at different times hold identical arrays but differ in the timestamps of the archive.
    """
    import numpy as np
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            value = np.ascontiguousarray(arrays[name])
            h.update(f"{name}\0{value.dtype.str}\0{value.shape}\0".encode())
            h.update(value.tobytes())
    return h.hexdigest()


def rollout_sha256(path):
    """The identity the figure records use for a rollout: the SHA-256 of the file the paper used.

    A replayed file has that identity when its arrays were checked against the paper's at replay time and
    the file has not changed since. Any other file is identified by its own bytes.
    """
    path = Path(path)
    own = file_sha256(path)
    record = path.with_suffix(".json")
    if record.is_file():
        details = json.loads(record.read_text())
        if details.get("replayed_file_sha256") == own:
            return details["npz_sha256"]
    return own


def public_runs():
    """The trained runs carried by the public repository, by the name of the run folder they were saved as."""
    global _runs
    if _runs is None:
        import yaml
        _runs = {}
        for record in sorted((REPO / "tasks").glob("*/runs/*/run.yaml")):
            _runs[yaml.safe_load(record.read_text())["source_run"]] = record.parent
    return _runs


def run_folder(recorded):
    """The folder of a trained run, given the folder the figure records name.

    The records name the copy in the research catalog. In the public repository the same run is
    tasks/<task>/runs/<run>, found by the name it was saved under.
    """
    recorded = Path(recorded)
    public = public_runs().get(recorded.name)
    if public is not None:          # the public repository never reads a run from outside itself
        return public
    raise FileNotFoundError(f"No trained run named {recorded.name} here or under {REPO / 'tasks'}")


def saved_files(run):
    """SHA-256 of a run's files as training saved them, or None for a folder that is not a public run.

    The public copy of a run has machine-specific strings in its JSON replaced, so run.yaml keeps the
    digests of the originals. The figure records identify a run by those.
    """
    record = Path(run) / "run.yaml"
    if not record.is_file():
        return None
    import yaml
    details = yaml.safe_load(record.read_text())
    files = dict(details["saved_json_sha256_before_export"])
    files.update({f"params/{name}": digest for name, digest in details["weights_sha256"].items()})
    return files


def saved_sha256(path, run):
    """SHA-256 of one of a run's files as training saved it. For a public run this is the recorded digest."""
    saved = saved_files(run)
    return saved[Path(path).relative_to(run).as_posix()] if saved is not None else file_sha256(path)


def replayable(path):
    """The public run a missing rollout can be replayed from, or None (always None in the research catalog)."""
    entry = index().get(Path(path).name)
    run = REPO / "tasks" / entry["task"] / "runs" / entry["run"] if entry else None
    return run if run is not None and (run / "metadata.json").is_file() else None


def rollout(path):
    """The saved rollout at `path`, replayed from the run's weights first if the public repository lacks it."""
    path = Path(path)
    if path.is_file():
        entry = index().get(path.name)
        if entry and arrays_sha256(path) != entry["arrays_sha256"]:
            raise ValueError(f"Cached rollout has changed: {path}")
        return path
    run = replayable(path)
    if run is None:
        raise FileNotFoundError(f"No saved rollout {path}, and no run under {REPO / 'tasks'} to replay it from")
    _replay(index()[path.name], run, path)
    return path


if __name__ != "__main__" or sys.argv[1:2] != ["--replay"]:
    from biomarl.release_runtime import in_runtime, runtime


def _replay(entry, run, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    print(f"Replaying {entry['task']} run {entry['run']}, seed {entry['seed']}, {entry['steps']} steps", flush=True)
    with tempfile.TemporaryDirectory() as scratch:
        request = Path(scratch) / "request.json"
        request.write_text(json.dumps({"run": str(run), "seed": entry["seed"], "steps": entry["steps"],
                                       "output": str(temporary)}))
        done = in_runtime(run, [Path(__file__).resolve(), "--replay", request], cwd=scratch, capture=True,
                          environment={"JAX_PLATFORMS": "cpu"})
    if done.returncode:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Replay of {path.name} failed:\n{(done.stdout + done.stderr)[-4000:]}")
    found = arrays_sha256(temporary)
    if found != entry["arrays_sha256"]:
        temporary.unlink()
        raise RuntimeError(
            f"The replayed rollout {path.name} differs from the one the paper used "
            f"(arrays {found[:12]}, recorded {entry['arrays_sha256'][:12]}). The framework or the run has changed.")
    temporary.replace(path)
    details = dict(entry["record"], npz_sha256=entry["npz_sha256"], arrays_sha256=found,
                   replayed_file_sha256=file_sha256(path),
                   replayed_from=str(run.relative_to(REPO)), runtime={"artifact_dir": str(run)})
    path.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")


def _worker(request_file):
    """Replay one run and save its arrays. Runs in its own process, with only this repository on the path."""
    request = json.loads(Path(request_file).read_text())
    import jax
    import numpy as np
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training
    from biomarl.utils.io import load_training_artifact
    from biomarl.utils.trajectory import run_trajectory

    options = {} if os.environ.get("BIOMARL_RELEASE_STRICT") == "1" else {"allow_framework_mismatch": True}
    artifact = load_training_artifact(request["run"], load_params=True, load_train_state=False,
                                      compatibility_level="replay", **options)
    artifact.compatibility.require("replay")
    extra = artifact.metadata.get("extra", {})
    policy = extra.get("policy", {})
    original = policy.get("params") or {}
    env = BioMAREnv(artifact.experiment_config, policy_params=original,
                    resolved_biophysics=extra.get("biophysics", {}).get("resolved"))
    training = artifact.training_config
    kind = policy.get("kind", "generic")
    is_mappo = str(getattr(training, "algorithm", "mappo")).lower() == "mappo"
    params = (generic_policy_params_for_training(training, original)
              if is_mappo and kind.lower() in ("generic", "genericpolicy") else original)
    base = build_policy_ctor(kind=kind, params=dict(params))

    def ctor(environment, type_name):
        actor = base(environment, type_name)
        if is_mappo and isinstance(actor, GenericPolicy):
            return configure_generic_policy_for_mappo(actor, training)
        return actor

    compact = str(getattr(training, "individual_critic_input_profile", "existing")).lower() == "compact_state"
    trajectory = run_trajectory(
        env, steps=int(request["steps"]), policy_ctor=ctor, policy_params=artifact.params_by_type,
        rng=jax.random.PRNGKey(request["seed"]),
        deterministic_birth_death=bool(training.deterministic_birth_death),
        actor_only_policy_eval=compact, record_rewards=False)
    pops, bio, fields = trajectory.summary_inputs()
    arrays = {}
    for group, sequence in (("populations", pops), ("biochem", bio)):
        for name, values in sequence[0].items():
            for key in values:
                arrays[f"{group}/{name}/{key}"] = np.stack([item[name][key] for item in sequence])
    if fields[0] is not None:
        arrays["fields"] = np.stack(fields)
    np.savez_compressed(request["output"], **arrays)


def main(argv):
    if argv[:1] == ["--replay"]:
        return _worker(argv[1])
    if argv[:1] == ["--in-runtime"]:
        if len(argv) < 3:
            sys.exit("usage: rollout_store.py --in-runtime tasks/<task>/runs/<run> script.py [arguments]")
        try:
            sys.exit(in_runtime(argv[1], argv[2:]).returncode)
        except FileNotFoundError as error:
            sys.exit(str(error))
    tasks = {entry["task"] for entry in index().values()}
    parser = argparse.ArgumentParser(description="Replay and check the saved rollouts of the survey figures.")
    parser.add_argument("tasks", nargs="*", help="Task directory names (default: every task)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    unknown = set(args.tasks) - tasks
    if unknown:
        sys.exit(f"Unknown task(s): {sorted(unknown)}. Choose from {sorted(tasks)}")
    wanted = [name for name, entry in sorted(index().items()) if not args.tasks or entry["task"] in args.tasks]
    with ThreadPoolExecutor(args.jobs) as pool:
        # Each rollout goes to the cache folder its figure reads, and is replayed in its own process.
        list(pool.map(lambda name: rollout(HERE.parents[1] / index()[name]["cache"] / name), wanted))
    print(f"{len(wanted)} rollouts are saved")


if __name__ == "__main__":
    main(sys.argv[1:])
