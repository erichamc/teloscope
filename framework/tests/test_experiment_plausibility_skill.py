# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from biomarl.config.runner_validation import compose_and_validate_runner_config


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / ".agents"
    / "skills"
    / "experiment-plausibility"
    / "scripts"
    / "variant_plausibility_report.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("variant_plausibility_report", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_report_resolves_config_and_uses_receptor_gate_default_false():
    mod = _load_module()

    report = mod.build_report(
        config_id="core-smoke",
        task_spec="Minimal smoke plausibility review.",
        overrides=["experiment=core_0d_minimal", "run.steps=1"],
    )

    assert report["fingerprint"]
    assert report["verdict"] == "needs_user_risk_acceptance"
    assert report["policy"]["params"]["receptor_gate"] is False
    codes = {issue["code"] for issue in report["issues"]}
    assert "receptor_gate_true" not in codes
    assert "receptor_gate_omitted" not in codes
    assert "underpowered_budget" in codes


def test_explicit_receptor_gate_true_is_noncanonical():
    mod = _load_module()

    report = mod.build_report(
        config_id="gate-true-smoke",
        task_spec="Minimal smoke plausibility review.",
        overrides=[
            "experiment=core_0d_minimal",
            "run.steps=512",
            "policy.params.receptor_gate=true",
        ],
    )

    assert report["policy"]["params"]["receptor_gate"] is True
    codes = {issue["code"] for issue in report["issues"]}
    assert "receptor_gate_true" in codes
    assert report["verdict"] == "needs_user_risk_acceptance"


def test_field_radius_and_half_life_summary():
    mod = _load_module()

    report = mod.build_report(
        config_id="field-smoke",
        task_spec="Review secreted field reach.",
        overrides=[
            "experiment=core_0d_minimal",
            "+experiment.world.fields.sig.diffusion=0.2",
            "+experiment.world.fields.sig.decay=0.05",
            "+experiment.world.fields.sig.init=zero",
            "+experiment.types.cell.biochem.secreted=[sig]",
            "+experiment.types.cell.actions.secreted_prod_channels=[sig]",
            "+experiment.types.cell.actions.secreted_release_channels=[sig]",
            "+experiment.types.cell.observables.features=[field:sig:mean]",
            "run.steps=512",
            "policy.params.receptor_gate=false",
        ],
    )

    fields = report["experiment_summary"]["fields"]
    assert len(fields) == 1
    field = fields[0]
    assert field["name"] == "sig"
    assert field["approx_interaction_radius"] == 4.0
    assert field["half_life_steps"] > 13.0
    assert field["producers"] == ["cell"]
    assert field["releasers"] == ["cell"]
    assert field["observers"] == ["cell"]


def test_reward_scope_wg_and_minibatch_summary():
    mod = _load_module()

    report = mod.build_report(
        config_id="reward-smoke",
        task_spec="Population control-like calibration.",
        overrides=[
            "experiment=core_0d_minimal",
            "+experiment.rewards.terms.boundary.scope=global",
            "+experiment.rewards.terms.boundary.weight=1.0",
            "+experiment.rewards.terms.boundary.types=[cell]",
            "training.wG=0.0",
            "training.wG_schedule.enabled=false",
            "policy.params.receptor_gate=false",
            "run.steps=512",
        ],
    )

    rewards = report["experiment_summary"]["rewards"]
    assert rewards[0]["name"] == "boundary"
    assert rewards[0]["scope"] == "global"
    assert report["minibatches"][0]["num_minibatches"] == 1
    codes = {issue["code"] for issue in report["issues"]}
    assert "global_rewards_inactive" in codes
    assert report["verdict"] == "blocked_until_revised"


def test_runner_command_file_parsing(tmp_path: Path):
    mod = _load_module()
    command_file = tmp_path / "commands.txt"
    command_file.write_text(
        "uv run python scripts/runner.py experiment=core_0d_minimal run.steps=1 "
        "policy.params.receptor_gate=false\n",
        encoding="utf-8",
    )

    overrides = mod.overrides_from_runner_command_file(command_file)

    assert overrides == [
        "experiment=core_0d_minimal",
        "run.steps=1",
        "policy.params.receptor_gate=false",
    ]


def test_installed_runner_launch_request_parsing(tmp_path: Path):
    mod = _load_module()
    launch_request = tmp_path / "launch_request.json"
    launch_request.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workspace": {
                    "workspace_id": "worker-01",
                    "task_root": "/remote/task",
                    "environment_root": "/remote/task/.biomarl-workspace/.venv",
                    "output_root": "/remote/task/runs",
                },
                "entries": [
                    {
                        "config_id": "baseline",
                        "run_command": (
                            "biomarl-train --multirun "
                            "experiment_file=configs/baseline.yaml run.steps=512"
                        ),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    overrides = mod.overrides_from_runner_command_file(launch_request)

    assert overrides == [
        "experiment_file=configs/baseline.yaml",
        "run.steps=512",
    ]


def test_variant_record_uses_materialized_resolved_config(tmp_path: Path):
    mod = _load_module()
    composed = compose_and_validate_runner_config(
        [
            "experiment=core_0d_minimal",
            "run.steps=1024",
            "training.gamma=0.9",
            "training.lam=0.95",
            "compute.num_envs=64",
        ]
    )
    task_root = tmp_path / "task"
    variant_path = task_root / "variants" / "ligb" / "variant.json"
    variant_path.parent.mkdir(parents=True)
    resolved = mod._safe_cfg_container(composed.cfg)
    variant_path.write_text(json.dumps({"resolved_config": resolved}), encoding="utf-8")

    config, base_dir = mod.resolved_config_from_variant_record(variant_path)
    report = mod.build_report(
        config_id="ligb",
        task_spec="B-specific contact marker for C.",
        resolved_config=config,
        base_dir=base_dir,
    )

    assert report["config_source"] == "variant_record"
    assert report["run"]["steps"] == 1024
    assert report["training"]["gamma"] == 0.9
    assert report["training"]["lam"] == 0.95
    assert report["training"]["num_envs"] == 64


def test_scientific_fingerprint_ignores_config_id_and_run_name():
    mod = _load_module()
    composed = compose_and_validate_runner_config(
        ["experiment=core_0d_minimal", "run.steps=512"]
    )
    first = mod._safe_cfg_container(composed.cfg)
    second = json.loads(json.dumps(first))
    first["run"]["name"] = "first-transport-name"
    second["run"]["name"] = "second-transport-name"

    report_a = mod.build_report(
        config_id="first-id",
        task_spec="Same scientific intent.",
        resolved_config=first,
    )
    report_b = mod.build_report(
        config_id="second-id",
        task_spec="Same scientific intent.",
        resolved_config=second,
    )

    assert report_a["fingerprint"] == report_b["fingerprint"]


def test_notebook_ledger_status(tmp_path: Path):
    mod = _load_module()
    notebook = tmp_path / "notebook.md"
    notebook.write_text(
        "## 3.5 Plausibility Validation Ledger\n\n"
        "| Date/Time | Config ID/Set | Fingerprint | Verdict | Blockers | Warnings | Accepted Exceptions | Report Path |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "| now | cfg | abc123 | plausible | none | none | none | report.md |\n",
        encoding="utf-8",
    )

    assert mod.ledger_status(notebook, "abc123")["status"] == "matched"
    assert mod.ledger_status(notebook, "def456")["status"] == "stale_or_missing_fingerprint"
    assert mod.ledger_status(tmp_path / "missing.md", "abc123")["status"] == "missing_notebook"
