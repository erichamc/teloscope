#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render a random-policy rollout movie directly from a BioMARL experiment config.

Usage
-----
python scripts/run_random_animate.py configs/experiment/quorum.yaml --steps 256 --output movie.mp4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent


def _ensure_repo_root_on_syspath(path_entries: Optional[list[str]] = None) -> None:
    entries = sys.path if path_entries is None else path_entries
    root_str = str(ROOT)
    if root_str not in entries:
        entries.insert(0, root_str)


_ensure_repo_root_on_syspath()

MPLCONFIGDIR = ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import jax
from omegaconf import OmegaConf

from biomarl.agents.policies.constructor import DEFAULT_POLICY_KIND, build_policy_ctor
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.policy_initialization import initialize_random_policy_params
from biomarl.utils.trajectory import build_frame_spec, load_experiment_cfg, run_trajectory
from biomarl.viz.population_plot import report_population_plot
from biomarl.viz.render_cli import (
    add_common_movie_arguments,
    add_render_style_arguments,
    build_render_config,
    write_trajectory_movie,
)
from biomarl.viz.renderer import TrajectoryRenderer


def _default_output_path(experiment_config: Path) -> Path:
    return experiment_config.with_name(f"{experiment_config.stem}_random_rollout.mp4")


def _parse_policy_params(entries: Sequence[str]) -> Dict[str, Any]:
    if not entries:
        return {}
    invalid = [entry for entry in entries if "=" not in entry]
    if invalid:
        raise ValueError(
            "policy params must use KEY=VALUE syntax; invalid entries: "
            + ", ".join(invalid)
        )
    cfg = OmegaConf.from_dotlist(list(entries))
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise ValueError("policy params must resolve to a mapping")
    return dict(container)


def _build_policy_ctor(policy_kind: str, policy_params: Dict[str, Any]):
    return build_policy_ctor(kind=str(policy_kind), params=dict(policy_params))


_initialize_policy_params = initialize_random_policy_params


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a movie from a random-policy rollout of a BioMARL experiment config."
    )
    parser.add_argument("experiment_config", type=Path, help="Path to experiment YAML config.")
    add_common_movie_arguments(
        parser,
        output_help="Output mp4 path (default: <experiment_config stem>_random_rollout.mp4).",
        steps_default=256,
        seed_default=0,
    )
    parser.add_argument(
        "--policy-kind",
        choices=(DEFAULT_POLICY_KIND,),
        default=DEFAULT_POLICY_KIND,
        help="Policy architecture used to initialize the random rollout policy. Defaults to the current training policy kind.",
    )
    parser.add_argument(
        "--policy-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Policy parameter override using OmegaConf dotlist syntax, e.g. --policy-param receptor_gate=true.",
    )
    parser.add_argument(
        "--deterministic-birth-death",
        action="store_true",
        help="Threshold birth/death actions at 0.5 instead of Bernoulli sampling.",
    )
    add_render_style_arguments(parser)
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    experiment = load_experiment_cfg(args.experiment_config)
    env = BioMAREnv(experiment)
    policy_params_cfg = _parse_policy_params(args.policy_param)
    policy_ctor = _build_policy_ctor(args.policy_kind, policy_params_cfg)
    seed_key = jax.random.PRNGKey(int(args.seed))
    init_key, _ = jax.random.split(seed_key)
    params_by_type = _initialize_policy_params(
        env,
        experiment,
        policy_ctor,
        rng_key=init_key,
    )

    rollout = run_trajectory(
        env,
        steps=int(args.steps),
        policy_ctor=policy_ctor,
        policy_params=params_by_type,
        rng=seed_key,
        deterministic_birth_death=bool(args.deterministic_birth_death),
        record_rewards=False,
    )

    pops_list, bio_list, fields_list = rollout.summary_inputs()
    spec = build_frame_spec(env, experiment)
    if spec.dim == 0:
        movie_path = args.output if args.output is not None else _default_output_path(args.experiment_config)
        report_population_plot(
            pops_list,
            fields_list,
            experiment_config=experiment,
            field_names=spec.field_names,
            output_path=Path(movie_path).with_suffix(".png"),
            well_mixed=True,
            policy_label=f"untrained {args.policy_kind}",
        )
        return
    width = args.pixels if args.pixels is not None else int(spec.world_size[0])
    render_config = build_render_config(args, width=width, height=args.height)

    renderer = TrajectoryRenderer(spec, render_config)
    output_path = args.output if args.output is not None else _default_output_path(args.experiment_config)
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
        f"(steps={args.steps}, fps={args.fps}, backend={renderer.backend_active}, "
        f"preset={args.preset}, policy={args.policy_kind})"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
