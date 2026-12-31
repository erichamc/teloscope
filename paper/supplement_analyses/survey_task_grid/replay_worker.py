# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay one artifact in its archived environment; write portable NumPy arrays.

Executed by generate.py with the selected runtime's Python, never imported into
the plotting process. No dependence on the current checkout's scientific code.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())

    import jax
    import numpy as np
    import biomarl
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training
    from biomarl.utils.io import load_training_artifact
    from biomarl.utils.trajectory import build_frame_spec, run_trajectory

    artifact = load_training_artifact(
        request["artifact"], load_params=True, load_train_state=False,
        compatibility_level="replay",
    )
    artifact.compatibility.require("replay")
    if not artifact.params_by_type:
        raise ValueError("Selected trained artifact has no saved policy parameters")
    extra = artifact.metadata.get("extra", {})
    policy = extra.get("policy", {})
    original_params = policy.get("params") or {}
    env = BioMAREnv(
        artifact.experiment_config, policy_params=original_params,
        resolved_biophysics=extra.get("biophysics", {}).get("resolved"),
    )
    kind = policy.get("kind", "generic")
    is_mappo = str(getattr(artifact.training_config, "algorithm", "mappo")).lower() == "mappo"
    params = (generic_policy_params_for_training(artifact.training_config, original_params)
              if is_mappo and kind.lower() in ("generic", "genericpolicy") else original_params)
    base_ctor = build_policy_ctor(kind=kind, params=dict(params))

    def ctor(environment, type_name):
        actor = base_ctor(environment, type_name)
        if is_mappo and isinstance(actor, GenericPolicy):
            return configure_generic_policy_for_mappo(actor, artifact.training_config)
        return actor

    horizon = int(request["steps"])
    trajectory = run_trajectory(
        env, steps=horizon, policy_ctor=ctor, policy_params=artifact.params_by_type,
        rng=jax.random.PRNGKey(request["seed"]),
        deterministic_birth_death=bool(artifact.training_config.deterministic_birth_death),
        actor_only_policy_eval=(str(getattr(artifact.training_config, "individual_critic_input_profile", "existing")).lower() == "compact_state"),
        record_rewards=False,
    )
    pops, bio, fields = trajectory.summary_inputs()
    arrays = {}
    for group, sequence in (("populations", pops), ("biochem", bio)):
        for name, values in sequence[0].items():
            for key in values:
                arrays[f"{group}/{name}/{key}"] = np.stack([item[name][key] for item in sequence])
    if fields[0] is not None:
        arrays["fields"] = np.stack(fields)
    for name, array in arrays.items():
        if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
            raise ValueError(f"Nonfinite rollout data: {name}")
    spec = asdict(build_frame_spec(env, artifact.experiment_config))
    details = {
        "spec": spec, "frame_count": len(pops), "reset_frame": 0,
        "seed": request["seed"], "steps": horizon, "compatibility": "verified replay",
        "framework_module": str(Path(biomarl.__file__).resolve()),
        "policy_params": original_params,
        "recorded_biophysics": extra.get("biophysics", {}).get("resolved"),
        "runtime": request["runtime"],
    }
    output = Path(request["output"])
    # An interrupted write cannot leave a valid cache entry.
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)
    details["npz_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"Saved {len(pops)} frames to {output}", flush=True)


if __name__ == "__main__":
    main()
