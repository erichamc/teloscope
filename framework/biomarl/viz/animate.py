# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render a trajectory movie from a saved BioMARL training artifact."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
MPLCONFIGDIR = ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import jax

from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import TrainingArtifact, load_training_artifact
from biomarl.utils.policy_initialization import initialize_random_policy_params
from biomarl.utils.trajectory import build_frame_spec, run_trajectory
from biomarl.train.mappo import (
    configure_generic_policy_for_mappo,
    generic_policy_params_for_training,
)
from biomarl.viz.animate_cli import build_parser, parse_args
from biomarl.viz.population_plot import report_population_plot
from biomarl.viz.render_cli import (
    build_render_config,
    write_trajectory_movie,
)
from biomarl.viz.renderer import TrajectoryRenderer


def _policy_ctor_from_metadata(artifact: TrainingArtifact) -> Callable[[BioMAREnv, str], object]:
    """Rehydrate the per-type policy constructor from artifact metadata."""
    extra = artifact.metadata.get("extra", {}) if artifact.metadata else {}
    policy_meta = extra.get("policy", {}) or {}
    kind = policy_meta.get("kind", "generic")
    params = policy_meta.get("params", {}) or {}
    is_mappo = str(getattr(artifact.training_config, "algorithm", "mappo")).lower() == "mappo"
    if is_mappo and str(kind).lower() in {"generic", "genericpolicy"}:
        params = generic_policy_params_for_training(
            artifact.training_config,
            params,
        )
    base_ctor = build_policy_ctor(kind=str(kind), params=dict(params))

    def _ctor(env: BioMAREnv, type_name: str):
        policy = base_ctor(env, type_name)
        if is_mappo and isinstance(policy, GenericPolicy):
            return configure_generic_policy_for_mappo(
                policy,
                artifact.training_config,
            )
        return policy

    return _ctor


def _default_steps(artifact: TrainingArtifact, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    extra_run = (artifact.metadata or {}).get("extra", {}).get("run", {})
    if isinstance(extra_run, dict):
        steps = extra_run.get("steps")
        if isinstance(steps, int) and steps > 0:
            return steps
    return int(getattr(artifact.training_config, "horizon", 256))


def _default_seed(artifact: TrainingArtifact, override: Optional[int]) -> int:
    if override is not None:
        return int(override)
    extra_run = (artifact.metadata or {}).get("extra", {}).get("run", {})
    if isinstance(extra_run, dict) and extra_run.get("seed") is not None:
        return int(extra_run["seed"])
    if getattr(artifact.training_config, "seed", None) is not None:
        return int(artifact.training_config.seed)
    return 0


def _population_plot_path(args, *, well_mixed: bool) -> Path:
    """Choose where the cell-number plot goes for this invocation."""
    if well_mixed and args.output is not None:
        return Path(args.output).with_suffix(".png")
    if args.output is not None:
        output = Path(args.output)
        return output.with_name(f"{output.stem}_population.png")
    return Path(args.artifact_dir) / "population.png"


def _report_replay_compatibility(artifact: TrainingArtifact) -> None:
    compatibility = getattr(artifact, "compatibility", None)
    if compatibility is None or bool(getattr(compatibility, "replay", True)):
        return
    reasons = getattr(compatibility, "reasons", {}) or {}
    reason = reasons.get("replay", "compatibility requirements are unavailable")
    print(
        "Warning: exact artifact replay compatibility was not established: "
        f"{reason}. Rendering will continue as a best-effort visualization.",
        file=sys.stderr,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    artifact = load_training_artifact(
        args.artifact_dir,
        load_params=True,
        load_train_state=False,
        compatibility_level="replay",
    )
    _report_replay_compatibility(artifact)

    policy_meta = artifact.metadata.get("extra", {}).get("policy", {}) or {}
    policy_params = policy_meta.get("params") or {}
    resolved_biophysics = artifact.metadata.get("extra", {}).get("biophysics", {}).get("resolved")
    env = BioMAREnv(
        artifact.experiment_config,
        policy_params=policy_params,
        resolved_biophysics=resolved_biophysics,
    )
    policy_ctor = _policy_ctor_from_metadata(artifact)

    steps = _default_steps(artifact, args.steps)
    seed = _default_seed(artifact, args.seed)
    seed_key = jax.random.PRNGKey(seed)

    params_by_type = artifact.params_by_type or None
    policy_mode = "learned"
    if args.random_actions:
        params_by_type = None
        policy_mode = "uniform-random-actions"
    elif args.random_policy:
        init_key, _ = jax.random.split(seed_key)
        params_by_type = initialize_random_policy_params(
            env,
            artifact.experiment_config,
            policy_ctor,
            rng_key=init_key,
        )
        policy_mode = "random-initialized"
    elif params_by_type is None:
        policy_mode = "uniform-random-actions"

    rollout = run_trajectory(
        env,
        steps=steps,
        policy_ctor=policy_ctor,
        policy_params=params_by_type,
        rng=seed_key,
        deterministic_birth_death=bool(artifact.training_config.deterministic_birth_death),
        actor_only_policy_eval=(
            str(
                getattr(
                    artifact.training_config,
                    "individual_critic_input_profile",
                    "existing",
                )
            ).strip().lower()
            == "compact_state"
        ),
        record_rewards=False,
    )

    pops_list, bio_list, fields_list = rollout.summary_inputs()
    spec = build_frame_spec(env, artifact.experiment_config)

    if spec.dim == 0 or args.population_plot:
        report_population_plot(
            pops_list,
            fields_list,
            experiment_config=artifact.experiment_config,
            field_names=spec.field_names,
            output_path=_population_plot_path(args, well_mixed=spec.dim == 0),
            well_mixed=spec.dim == 0,
            policy_label=policy_mode,
        )
        if spec.dim == 0:
            return

    width = args.pixels if args.pixels is not None else int(spec.world_size[0])
    render_config = build_render_config(args, width=width, height=args.height)

    renderer = TrajectoryRenderer(spec, render_config)
    output_path = args.output if args.output is not None else Path(args.artifact_dir) / "animation.mp4"
    frame_count = write_trajectory_movie(
        renderer,
        pops_list,
        bio_list,
        fields_list,
        output_path=output_path,
        fps=int(args.fps),
        stream=bool(args.stream),
        codec=args.codec,
        crf=int(args.crf),
        bitrate=args.bitrate,
    )

    print(
        f"Wrote {frame_count} frames to {output_path} "
        f"(steps={steps}, fps={args.fps}, backend={renderer.backend_active}, "
        f"preset={args.preset}, policy={policy_mode})"
    )


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = [
    "build_parser",
    "main",
    "parse_args",
]
