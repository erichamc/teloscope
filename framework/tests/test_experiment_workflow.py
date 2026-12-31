# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import hpc_launch_batch as hpc_launcher

from biomarl.experiment import (
    apply_delta,
    classify_fastpath,
    deploy_hpc_variant,
    finalize_variant_batch,
    link_variant_assessment,
    load_delta,
    load_regime,
    load_variant,
    launch_variant,
    launch_dev_wave,
    launch_variants,
    prepare_variant,
    preflight_variant,
    resolve_parent,
    sync_experiment_notebook,
    variant_status,
    verify_variant,
)
from biomarl.workspace import (
    _python_overlay_wrapper,
    build_environment,
    digest_path,
    environment_plan,
    initialize_workspace,
    hpc_provision_plan,
    main as workspace_main,
    plan_execution_bundle,
    task_input_fingerprint,
    verify_environment,
)


def _write_task(task: Path, framework: Path, *, ready_environment: bool = True) -> Path:
    (task / "configs").mkdir(parents=True)
    (task / "data").mkdir()
    (task / "src" / "example_task").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "history").mkdir()
    (task / "archive").mkdir()
    (framework / "biomarl").mkdir(parents=True)
    (framework / "pyproject.toml").write_text('[project]\nname="biomarl"\nversion="0.5.0"\n')
    (framework / "biomarl" / "runtime.py").write_text("VALUE = 1\n")
    (task / "src" / "example_task" / "__init__.py").write_text("VALUE = 1\n")
    (task / "tests" / "test_task.py").write_text("def test_task():\n    assert True\n")
    config = task / "configs" / "base.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "run": {"steps": 512, "seed": 0},
                "training": {"gamma": 0.9, "lam": 0.95, "entropy_coef": 0.002},
                "compute": {"device": "cpu", "num_envs": 8},
                "experiment": {
                    "time": {"step_duration": 1.0, "step_unit": "second"},
                    "world": {
                        "dim": 2,
                        "size": [4.0, 4.0],
                        "grid": [4, 4],
                        "boundary": "wrap",
                        "fields": {},
                    },
                    "types": {
                        "cell": {
                            "name": "cell",
                            "max_agents": 4,
                            "min_initial": 1,
                            "max_initial": 1,
                            "physics": {"stationary": True, "vmax": 0.0},
                            "biochem": {
                                "surface": [],
                                "secreted": [],
                                "receptors": [],
                                "tf_dim": 2,
                            },
                            "contact": {
                                "radius": 2.0,
                                "neighbor_limit": 4,
                                "reducers": ["mean"],
                            },
                            "observables": {"features": []},
                            "actions": {
                                "velocity": False,
                                "surface_prod_channels": [],
                                "surface_decay_channels": [],
                                "secreted_prod_channels": [],
                                "secreted_decay_channels": [],
                                "secreted_release_channels": [],
                                "receptor_prod_channels": [],
                                "receptor_decay_channels": [],
                                "field_endocytosis_channels": [],
                                "proliferation": {"enabled": False},
                                "death": {"enabled": False},
                            },
                        }
                    },
                    "rewards": {"burn_in_steps": 0, "terms": {}},
                },
            },
            sort_keys=False,
        )
    )
    config_digest = digest_path(config)
    (task / "data" / "manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "assets": {
                    "base_config": {
                        "mode": "tracked",
                        "role": "input",
                        "path": "configs/base.yaml",
                        "digest": config_digest,
                    },
                    "history": {
                        "mode": "tracked",
                        "role": "evidence",
                        "path": "history",
                    },
                },
            },
            sort_keys=False,
        )
    )
    (task / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {
                    "id": "teloscope.example",
                    "version": "0.1.0",
                    "maturity": "launch-ready",
                },
                "package": {
                    "distribution": "teloscope-example",
                    "import_package": "example_task",
                    "providers": [],
                    "hydra_choices": ["teloscope/example"],
                },
                "framework": {
                    "distribution": "biomarl",
                    "requires": ">=0.5,<0.6",
                    "capabilities": ["variant-workflow-v1"],
                },
                "data_manifest": "data/manifest.yaml",
                "execution": {"inputs": ["src", "tests"], "evidence": ["history", "archive"]},
            },
            sort_keys=False,
        )
    )
    (task / "framework.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": {"distribution": "biomarl", "dirty": False},
                "capabilities": ["variant-workflow-v1"],
            }
        )
    )
    (task / "pyproject.toml").write_text(
        '[project]\nname="teloscope-example"\nversion="0.1.0"\n'
    )
    descriptor = initialize_workspace(task_root=task, framework_root=framework)
    if ready_environment:
        plan = environment_plan(task_root=task, framework_root=framework)
        base = Path(plan["base_environment_root"])
        (base / "bin").mkdir(parents=True)
        (base / "bin" / "python").write_text("", encoding="utf-8")
        (base / "base-environment.json").write_text(
            json.dumps(
                {
                    "base_environment_id": plan["base_environment_id"],
                    "status": "ready",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        root = Path(plan["environment_root"])
        (root / "bin").mkdir(parents=True)
        runtime_python = root / "bin" / "python"
        runtime_python.write_text(
            _python_overlay_wrapper(
                base_python=base / "bin" / "python",
                overlay=root / "site-packages",
            ),
            encoding="utf-8",
        )
        runtime_python.chmod(0o755)
        (root / "bin" / "biomarl-train").write_text("#!/bin/sh\n")
        (root / "environment.json").write_text(
            json.dumps({**plan, "status": "ready"}, indent=2, sort_keys=True) + "\n"
        )
        assert descriptor.environment_id == plan["environment_id"]
    return config


def _write_regime(task: Path, config: Path) -> Path:
    path = task / "regimes" / "baseline" / "regime.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "regime_id": "baseline",
                "description": "Pinned baseline",
                "base": {
                    "type": "config",
                    "reference": str(config.relative_to(task)),
                    "digest": digest_path(config),
                },
                "fingerprints": {},
            },
            sort_keys=False,
        )
    )
    return path


def test_status_discovers_explicitly_linked_paired_assessment(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    parent = _write_task(task, framework)
    first = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent=str(parent),
        overrides=["run.seed=1"],
        label="first",
    )
    second = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent=str(parent),
        overrides=["run.seed=2"],
        label="second",
    )
    assessment = task / "assessments" / "paired.md"
    assessment.parent.mkdir()
    assessment.write_text("# Paired assessment\n")

    for variant_id in (first["variant_id"], second["variant_id"]):
        event = link_variant_assessment(task, variant_id, assessment)
        assert event["assessment"] == "assessments/paired.md"
        assert variant_status(task, variant_id)["assessments"] == [
            "assessments/paired.md"
        ]


def test_regime_rejects_policy_fields(tmp_path: Path) -> None:
    path = tmp_path / "regime.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "regime_id": "baseline",
                "description": "bad",
                "base": {"type": "config", "reference": "base.yaml"},
                "fingerprints": {},
                "allowed_overrides": ["training.gamma"],
            }
        )
    )
    with pytest.raises(ValueError, match="policy fields"):
        load_regime(path)


def test_regime_and_direct_parent_resolve_identically(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    config = _write_task(task, framework)
    regime = _write_regime(task, config)

    direct, direct_parent, _ = resolve_parent(
        task_root=task, parent="config:configs/base.yaml"
    )
    named, named_parent, regime_id = resolve_parent(task_root=task, regime=str(regime))
    assert direct == named
    assert direct_parent == named_parent
    assert regime_id == "baseline"

    direct_report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99", "training.lam=0.99"],
        resources=["device=gpu", "gpu_type=nvidia_h200"],
        label="gamma99-direct",
    )
    regime_report = prepare_variant(
        task_root=task,
        framework_root=framework,
        regime=str(regime),
        overrides=["training.gamma=0.99", "training.lam=0.99"],
        resources=["device=gpu", "gpu_type=nvidia_h200"],
        label="gamma99-regime",
    )
    direct_record = load_variant(
        task / "variants" / direct_report["variant_id"] / "variant.json"
    )
    regime_record = load_variant(
        task / "variants" / regime_report["variant_id"] / "variant.json"
    )
    assert direct_record["resolved_config"] == regime_record["resolved_config"]
    assert direct_record["normalized_diff"] == regime_record["normalized_diff"]
    assert direct_record["fastpath"] == regime_record["fastpath"]
    assert direct_record["fingerprints"] == regime_record["fingerprints"]


def test_gamma_lambda_continuation_preserves_scientific_config(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99", "training.lam=0.99"],
        resources=["device=gpu", "gpu_type=nvidia_h200"],
        label="gamma99",
    )
    record = load_variant(task / "variants" / report["variant_id"] / "variant.json")
    config_paths = {item["path"] for item in record["normalized_diff"] if not item["path"].startswith("resources.")}
    assert config_paths == {"training.gamma", "training.lam"}
    assert record["resolved_config"]["experiment"] == yaml.safe_load(
        (task / "configs" / "base.yaml").read_text()
    )["experiment"]
    assert record["resolved_config"]["experiment_choice"] == "teloscope/example"
    assert record["fastpath"]["classification"] == "training_hyperparameter_only"
    assert record["workflow_level"] == "dev"
    assert record["rerun_guarantee"] == "none"
    assert record["scientific_review"] == {"status": "not_requested"}
    assert record["launch"]["request"] is None
    assert record["launch_hydra_overrides"][0] == "hydra/launcher=submitit_biomarl"
    capsule_path = task / record["execution_capsule"]["manifest"]
    assert capsule_path.is_file()
    assert record["execution_capsule"]["manifest_digest"] == digest_path(capsule_path)
    assert record["execution_capsule"]["config_digest"] == digest_path(
        task / "variants" / report["variant_id"] / "resolved_runner.yaml"
    )


def test_legacy_launch_batch_does_not_treat_dev_variants_as_bound_requests(
    tmp_path: Path
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    parent = _write_task(task, framework)
    first = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent=str(parent),
        overrides=["run.seed=1"],
        label="first",
    )
    second = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent=str(parent),
        overrides=["run.seed=2"],
        label="second",
    )

    with pytest.raises(ValueError, match="launch-wave"):
        launch_variants(
            task,
            [first["variant_id"], second["variant_id"]],
            batch_id="seed-pair",
            execute=False,
            framework_root=framework,
        )


def test_launch_batch_embedded_network_execution_is_disabled(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Embedded batch execution is disabled"):
        launch_variants(
            tmp_path,
            ["variant-a", "variant-b"],
            batch_id="batch",
            execute=True,
        )


def test_single_launch_embedded_network_execution_is_disabled(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Embedded launch execution is disabled"):
        launch_variant(tmp_path, "variant-a", execute=True)


def test_hpc_provision_embedded_network_execution_is_disabled(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Embedded HPC provisioning is disabled"):
        workspace_main(
            [
                "provision-hpc",
                "--task-root",
                str(tmp_path / "task"),
                "--variant",
                "variant-a",
                "--archive",
                str(tmp_path / "capsule.tar.gz"),
                "--framework-root",
                str(tmp_path / "framework"),
                "--host",
                "user@login.example",
                "--remote-task-parent",
                "/remote/tasks",
                "--remote-framework-root",
                "/remote/framework",
                "--remote-environment-store",
                "/remote/environments",
                "--remote-workspace-cli",
                "/remote/python -m biomarl.workspace",
                "--accelerator",
                "cuda13",
                "--execute",
            ]
        )


def test_variant_status_reads_only_its_entry_from_shared_batch_registry(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    parent = _write_task(task, framework)
    variants = [
        prepare_variant(
            task_root=task,
            framework_root=framework,
            parent=str(parent),
            overrides=[f"run.seed={seed}"],
            label=f"seed-{seed}",
        )["variant_id"]
        for seed in (1, 2)
    ]
    batch_root = task / "launches" / "seed-pair"
    batch_root.mkdir(parents=True)
    request_path = batch_root / "launch_request.json"
    request_path.write_text("{}\n", encoding="utf-8")
    registry_path = batch_root / "run_registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "variant_id": variants[0],
                        "config_id": variants[0],
                        "status": "completed",
                        "runs": [{"idx": 0, "status": "completed"}],
                    },
                    {
                        "variant_id": variants[1],
                        "config_id": variants[1],
                        "status": "running",
                        "runs": [{"idx": 0, "status": "running"}],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    for variant_id in variants:
        events = task / "variants" / variant_id / "events.jsonl"
        events.write_text(
            json.dumps(
                {
                    "event": "batch_launched",
                    "status": "launched",
                    "variant_id": variant_id,
                    "batch_request": str(request_path.relative_to(task)),
                    "registry": str(registry_path.relative_to(task)),
                }
            )
            + "\n",
            encoding="utf-8",
        )

    first_status = variant_status(task, variants[0], verify_fingerprints=False)
    second_status = variant_status(task, variants[1], verify_fingerprints=False)
    assert first_status["status"] == "completed"
    assert second_status["status"] == "running"
    assert [entry["variant_id"] for entry in first_status["runs"]] == [variants[0]]
    assert [entry["variant_id"] for entry in second_status["runs"]] == [variants[1]]
    assert first_status["executed_launch_request"] == str(request_path)


def test_structured_delta_operations_are_ordered_and_non_mutating(tmp_path: Path) -> None:
    delta_path = tmp_path / "variant.delta.yaml"
    delta_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "operations": [
                    {"op": "set", "path": "nested.keep", "value": 3},
                    {
                        "op": "append_unique",
                        "path": "items",
                        "value": ["b", "c"],
                    },
                    {"op": "remove", "path": "items", "value": "a"},
                    {"op": "delete", "path": "nested.drop"},
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    parent = {"items": ["a", "b"], "nested": {"keep": 1, "drop": 2}}

    delta = load_delta(delta_path)
    child = apply_delta(parent, delta["operations"])

    assert parent == {"items": ["a", "b"], "nested": {"keep": 1, "drop": 2}}
    assert child == {"items": ["b", "c"], "nested": {"keep": 3}}
    assert delta["digest"] == digest_path(delta_path)


def test_structured_delta_rejects_unknown_and_invalid_operations(tmp_path: Path) -> None:
    delta_path = tmp_path / "invalid.delta.yaml"
    delta_path.write_text(
        "schema_version: 1\noperations:\n  - op: merge\n    path: items\n    value: c\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be set, append_unique, remove, or delete"):
        load_delta(delta_path)
    with pytest.raises(ValueError, match="remove values are absent"):
        apply_delta(
            {"items": ["a"]},
            [{"op": "remove", "path": "items", "value": "missing"}],
        )


def test_semantic_delta_preflights_and_syncs_notebook_without_source_edits(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    parent = _write_task(task, framework)
    notebook = task / "history" / "2026-08-08_experiment_notebook.md"
    notebook.write_text(
        "# Experiment Wave\n\nHuman rationale remains here.\n\n"
        "<!-- biomarl:variants:start -->\n"
        "| old generated content |\n"
        "<!-- biomarl:variants:end -->\n\n"
        "## Interpretation\n\nPending.\n",
        encoding="utf-8",
    )
    delta_path = task / "history" / "movement.delta.yaml"
    delta_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "operations": [
                    {
                        "op": "set",
                        "path": "experiment.types.cell.physics.vmax",
                        "value": 1.0,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    source_before = {
        "config": parent.read_text(encoding="utf-8"),
        "task": (task / "task.yaml").read_text(encoding="utf-8"),
        "manifest": (task / "data" / "manifest.yaml").read_text(encoding="utf-8"),
        "test": (task / "tests" / "test_task.py").read_text(encoding="utf-8"),
    }

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        delta_file=delta_path,
        label="movement",
        notebook=notebook,
        hypothesis="Allowing movement should improve exploration.",
        scientific_delta="Raise the cell velocity ceiling.",
    )

    assert report["status"] == "ready"
    assert report["fastpath"] == "full_preflight"
    assert report["preflight"]["status"] == "passed"
    record = load_variant(task / "variants" / report["variant_id"] / "variant.json")
    assert record["requested_delta"]["operations"] == load_delta(delta_path)["operations"]
    assert record["notebook"]["path"] == str(notebook.relative_to(task))
    notebook_text = notebook.read_text(encoding="utf-8")
    assert "Human rationale remains here." in notebook_text
    assert "Raise the cell velocity ceiling." in notebook_text
    assert "Allowing movement should improve exploration." in notebook_text
    assert report["variant_id"] in notebook_text
    assert notebook_text.count("<!-- biomarl:variants:start -->") == 1
    assert notebook_text.count("<!-- biomarl:variants:end -->") == 1

    sync_experiment_notebook(task, notebook)
    assert notebook.read_text(encoding="utf-8") == notebook_text
    assessment = task / "assessments" / "movement.md"
    assessment.parent.mkdir()
    assessment.write_text("# Assessment\n\nPromising.\n", encoding="utf-8")
    link_variant_assessment(task, report["variant_id"], assessment)
    assert "[assessment](../assessments/movement.md)" in notebook.read_text(
        encoding="utf-8"
    )
    assert parent.read_text(encoding="utf-8") == source_before["config"]
    assert (task / "task.yaml").read_text(encoding="utf-8") == source_before["task"]
    assert (task / "data" / "manifest.yaml").read_text(
        encoding="utf-8"
    ) == source_before["manifest"]
    assert (task / "tests" / "test_task.py").read_text(
        encoding="utf-8"
    ) == source_before["test"]


def test_frozen_policy_shape_change_is_blocked_without_variant_mutation(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    parent_path = _write_task(task, framework)
    parent = yaml.safe_load(parent_path.read_text(encoding="utf-8"))
    frozen_type = parent["experiment"]["types"]["cell"]
    frozen_type["trainable"] = False
    frozen_type["init_params_path"] = "data/frozen-policy"
    frozen_type["init_params_type"] = "cell"
    parent_path.write_text(
        yaml.safe_dump(parent, sort_keys=False),
        encoding="utf-8",
    )
    (task / "data" / "frozen-policy").write_text("fixture\n", encoding="utf-8")
    manifest_path = task / "data" / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    manifest["assets"]["base_config"]["digest"] = digest_path(parent_path)
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False),
        encoding="utf-8",
    )
    delta_path = task / "history" / "invalid-shape.delta.yaml"
    delta_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "operations": [
                    {
                        "op": "set",
                        "path": "experiment.types.cell.physics.stationary",
                        "value": False,
                    },
                    {
                        "op": "set",
                        "path": "experiment.types.cell.actions.velocity",
                        "value": True,
                    },
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        delta_file=delta_path,
        label="invalid-shape",
    )

    assert report["status"] == "preflight_blocked"
    assert report["mutated"] is False
    assert report["preflight"]["blockers"][0]["code"] == (
        "frozen_policy_signature_changed"
    )
    assert not list((task / "variants").iterdir())


def test_evidence_does_not_invalidate_inputs_or_bundle(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    before_fingerprint = task_input_fingerprint(task)
    before_bundle = plan_execution_bundle(task_root=task)
    (task / "history" / "notebook.md").write_text("new evidence\n")
    with (task / "archive" / "unrelated.bin").open("wb") as handle:
        handle.seek(1024**3 - 1)
        handle.write(b"x")
    assert task_input_fingerprint(task) == before_fingerprint
    after_bundle = plan_execution_bundle(task_root=task)
    assert after_bundle["bundle_digest"] == before_bundle["bundle_digest"]
    assert after_bundle["total_bytes"] == before_bundle["total_bytes"]


def test_selected_input_change_marks_variant_stale(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    config = _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="stale-check",
    )
    config.write_text(config.read_text() + "# changed\n")
    verification = verify_variant(task, report["variant_id"])
    assert verification["status"] == "stale"
    assert "task" in verification["stale_fingerprints"]


def test_execution_capsule_mutation_marks_variant_stale(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="capsule-stale",
    )
    resolved = task / "variants" / report["variant_id"] / "resolved_runner.yaml"
    resolved.write_text(resolved.read_text(encoding="utf-8") + "# mutated\n", encoding="utf-8")

    verification = verify_variant(task, report["variant_id"])

    assert verification["status"] == "stale"
    assert "capsule input digest changed" in verification["validation_errors"][0]


def test_sweep_override_is_preserved_as_hydra_argv_without_local_expansion(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        resources=["expected_run_count=2", "gpu_type=cpu"],
        sweep_overrides=["run.seed=3,5"],
        label="seed-sweep",
    )
    variant_root = task / "variants" / report["variant_id"]
    variant = json.loads((variant_root / "variant.json").read_text(encoding="utf-8"))
    assert variant["resolved_config"]["run"]["seed"] == 0
    assert variant["requested_sweep_overrides"] == ["run.seed=3,5"]
    assert variant["launch_hydra_overrides"][-1] == "run.seed=3,5"
    assert variant["expected_run_count"] == 2


def test_verify_can_use_the_reviewed_clean_framework_projection(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    reviewed_framework = tmp_path / "reviewed-framework"
    shutil.copytree(framework, reviewed_framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="reviewed-framework",
    )
    (framework / "biomarl" / "runtime.py").write_text("VALUE = 2\n")

    assert verify_variant(task, report["variant_id"])["status"] == "stale"
    assert (
        verify_variant(
            task,
            report["variant_id"],
            framework_root=reviewed_framework,
        )["status"]
        == "ready"
    )


def test_dev_preparation_does_not_require_a_verified_private_environment(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="needs-bootstrap",
    )
    assert report["status"] == "ready"
    record = load_variant(task / "variants" / report["variant_id"] / "variant.json")
    assert record["workflow_level"] == "dev"
    assert record["fingerprints"]["environment"] is None


def test_dev_preparation_does_not_require_framework_lock_or_create_ceremony(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    (task / "framework.lock.json").unlink()

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.97"],
        label="unlocked-dev",
    )

    variant_root = task / "variants" / report["variant_id"]
    record = load_variant(variant_root / "variant.json")
    assert report["status"] == "ready"
    assert record["workflow_level"] == "dev"
    assert record["rerun_guarantee"] == "none"
    assert record["scientific_review"] == {"status": "not_requested"}
    assert record["fingerprints"]["framework_lock"] is None
    assert record["fingerprints"]["environment"] is None
    assert not (variant_root / "launch_request.json").exists()
    assert not (variant_root / "canonical").exists()
    assert not (task / "assessments").exists()


def test_workspace_identity_is_stable_and_parallel_variants_are_unique(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    first = initialize_workspace(task_root=task, framework_root=framework)
    second = initialize_workspace(task_root=task, framework_root=framework)
    assert first.workspace_id == second.workspace_id
    assert first.environment_id == second.environment_id

    one = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="same-label",
    )
    two = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="same-label",
    )
    assert one["variant_id"] != two["variant_id"]
    assert classify_fastpath([{"path": "run.seed"}]) == "resource_seed_only"


def test_dev_variant_does_not_bind_a_remote_workspace_descriptor(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    local = json.loads(
        (task / ".biomarl-workspace" / "workspace.json").read_text(encoding="utf-8")
    )
    remote_root = "/work/tasks/example"
    local.update(
        {
            "execution_location": "hpc",
            "environment_id": "env-remote-ready",
            "launch_ready": True,
            "roots": {
                "task": remote_root,
                "framework": "/work/biomarl",
                "environment": "/work/environments/env-remote-ready",
                "output": f"{remote_root}/runs",
            },
            "task_manifest": f"{remote_root}/task.yaml",
            "framework_lock": f"{remote_root}/framework.lock.json",
        }
    )
    descriptor = task / ".biomarl-workspace" / "hpc.json"
    descriptor.write_text(json.dumps(local), encoding="utf-8")

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="remote-bound",
        workspace_descriptor=descriptor,
    )
    record = load_variant(task / "variants" / report["variant_id"] / "variant.json")
    assert record["workflow_level"] == "dev"
    assert record["launch"]["request"] is None
    assert record["launch"]["transport_ready"] is False
    assert report["status"] == "ready"


def test_dev_resources_do_not_select_a_persisted_hpc_descriptor(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    descriptor = json.loads(
        (task / ".biomarl-workspace" / "workspace.json").read_text(
            encoding="utf-8"
        )
    )
    remote_root = "/work/tasks/example"
    descriptor.update(
        {
            "execution_location": "hpc",
            "environment_id": "env-remote-ready",
            "launch_ready": True,
            "roots": {
                "task": remote_root,
                "framework": "/work/frameworks/pinned",
                "environment": "/work/environments/env-remote-ready",
                "output": f"{remote_root}/runs",
            },
            "task_manifest": f"{remote_root}/task.yaml",
            "framework_lock": f"{remote_root}/framework.lock.json",
        }
    )
    (task / ".biomarl-workspace" / "hpc.json").write_text(
        json.dumps(descriptor), encoding="utf-8"
    )

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        resources=["gpu_type=nvidia_h200", "timeout_min=30"],
        label="auto-hpc",
    )
    record = load_variant(task / "variants" / report["variant_id"] / "variant.json")
    assert report["status"] == "ready"
    assert record["launch"]["request"] is None
    assert record["resource_request"]["gpu_type"] == "nvidia_h200"


def test_hpc_resources_without_remote_descriptor_still_prepare_dev_variant(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)

    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        resources=["device=gpu", "gpu_type=nvidia_l40s"],
        label="needs-hpc",
    )
    record = load_variant(
        task / "variants" / report["variant_id"] / "variant.json"
    )
    assert report["status"] == "ready"
    assert report["variant_id"]
    assert record["status"] == "ready"
    assert record["launch"]["transport_ready"] is False
    assert record["launch"]["request"] is None
    assert verify_variant(task, report["variant_id"])["status"] == "ready"
    with pytest.raises(ValueError, match="deploy-hpc"):
        launch_variant(task, report["variant_id"], execute=False)


def test_deploy_hpc_plans_one_shot_dev_transport_without_binding_child(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _write_task(task, framework)
    remote_workspaces = tmp_path / "remote-workspaces"
    remote_environments = tmp_path / "remote-environments"
    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        yaml.safe_dump(
            {
                "hpc": {
                    "ssh_host": "user@example.invalid",
                    "repo_dir": str(tmp_path / "remote-controller"),
                    "uv_bin": "/opt/uv",
                    "uv_cache_dir": str(tmp_path / "remote-uv-cache"),
                    "base_environment_store": str(remote_environments),
                    "capsule_roots": [str(remote_workspaces)],
                    "environment_roots": [str(remote_environments)],
                    "output_roots": [str(remote_workspaces)],
                }
            }
        ),
        encoding="utf-8",
    )
    source = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        resources=["device=gpu", "gpu_type=nvidia_l40s"],
        label="cold-source",
    )
    source_root = task / "variants" / source["variant_id"]
    source_before = {
        name: digest_path(source_root / name)
        for name in (
            "variant.json",
            "capsule.json",
            "resolved_runner.yaml",
        )
    }

    cold = deploy_hpc_variant(
        task,
        source["variant_id"],
        framework_root=framework,
        local_config=local_config,
    )

    assert cold["status"] == "transport_planned"
    assert cold["remote"]["accelerator"] == "cuda13"
    assert cold["source_variant_unchanged"] is True
    assert len(cold["commands"]) == 4
    assert all(command.startswith(("ssh ", "scp ")) for command in cold["commands"])
    assert Path(cold["deployment_record"]).is_file()
    request = json.loads(Path(cold["request"]).read_text(encoding="utf-8"))
    assert request["schema_version"] == 2
    assert request["workflow_level"] == "dev"
    assert request["entries"][0]["variant_id"] == source["variant_id"]
    assert request["workspace"]["task_root"].startswith(
        str(remote_workspaces / "dev")
    )
    assert not (task / ".biomarl-workspace" / "hpc.json").exists()
    assert list((task / "variants").iterdir()) == [source_root]
    assert source_before == {
        name: digest_path(source_root / name)
        for name in source_before
    }


def test_deploy_hpc_maps_v100_to_cuda12(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _write_task(task, framework)
    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        yaml.safe_dump(
            {
                "hpc": {
                    "ssh_host": "user@example.invalid",
                    "repo_dir": str(tmp_path / "remote-controller"),
                    "uv_bin": "/opt/uv",
                    "base_environment_store": str(tmp_path / "remote-environments"),
                    "capsule_roots": [str(tmp_path / "remote-workspaces")],
                    "environment_roots": [str(tmp_path / "remote-environments")],
                    "output_roots": [str(tmp_path / "remote-workspaces")],
                }
            }
        ),
        encoding="utf-8",
    )
    source = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        resources=["device=gpu", "gpu_type=v100"],
        label="v100-source",
    )

    cold = deploy_hpc_variant(
        task,
        source["variant_id"],
        framework_root=framework,
        local_config=local_config,
    )

    assert cold["remote"]["accelerator"] == "cuda12"
    request = json.loads(Path(cold["request"]).read_text(encoding="utf-8"))
    assert request["workspace"]["accelerator"] == "cuda12"


def test_dev_training_child_uses_current_framework_without_review_inheritance(
    tmp_path: Path,
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    descriptor = json.loads(
        (task / ".biomarl-workspace" / "workspace.json").read_text(
            encoding="utf-8"
        )
    )
    descriptor.update(
        {
            "execution_location": "hpc",
            "launch_ready": True,
            "roots": {
                "task": "/work/tasks/example",
                "framework": "/work/frameworks/pinned",
                "environment": str(descriptor["roots"]["environment"]),
                "output": "/work/tasks/example/runs",
            },
        }
    )
    hpc_descriptor = task / ".biomarl-workspace" / "hpc.json"
    hpc_descriptor.write_text(json.dumps(descriptor), encoding="utf-8")
    parent = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.91"],
        label="reviewed-parent",
        workspace_descriptor=hpc_descriptor,
    )
    parent_record = load_variant(
        task / "variants" / parent["variant_id"] / "variant.json"
    )
    (framework / "biomarl" / "runtime.py").write_text("VALUE = 2\n")

    child = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent=f"variant:{parent['variant_id']}",
        overrides=["training.gamma=0.92"],
        resources=["gpu_type=nvidia_h200"],
        label="reviewed-child",
    )
    child_record = load_variant(
        task / "variants" / child["variant_id"] / "variant.json"
    )

    assert child["status"] == "ready"
    assert child_record["framework_source"]["mode"] == "current_at_prepare"
    assert "framework_review" not in child_record
    assert (
        child_record["fingerprints"]["framework"]
        != parent_record["fingerprints"]["framework"]
    )
    assert verify_variant(task, child["variant_id"])["status"] == "ready"


def test_launch_transport_envelope_imports_missing_variant_without_remote_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, framework = tmp_path / "local-task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        resources=["gpu_type=nvidia_h200"],
        label="enveloped",
    )
    policy_root = tmp_path
    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        yaml.safe_dump(
            {
                "hpc": {
                    "ssh_host": "user@example.invalid",
                    "repo_dir": str(tmp_path / "unused-remote-checkout"),
                    "uv_bin": "/opt/uv",
                    "base_environment_store": str(tmp_path / "remote-bases"),
                    "capsule_roots": [str(policy_root)],
                    "environment_roots": [str(policy_root)],
                    "output_roots": [str(policy_root)],
                }
            }
        ),
        encoding="utf-8",
    )

    launch = deploy_hpc_variant(
        task,
        report["variant_id"],
        local_config=local_config,
        framework_root=framework,
    )
    payload = Path(launch["request"]).parent / "launch_payload.pyz"
    request_document = json.loads(Path(launch["request"]).read_text(encoding="utf-8"))
    remote_task = Path(request_document["workspace"]["task_root"])
    assert payload.is_file()
    assert launch["commands"][0].startswith("ssh user@example.invalid mkdir -p ")
    assert launch["commands"][1].startswith(f"scp {payload} ")
    assert " remote-submit --protocol 2 " in launch["commands"][2]
    assert " --envelope " in launch["commands"][2]
    assert " --envelope-digest sha256:" in launch["commands"][2]
    executable_check = subprocess.run(
        [sys.executable, str(payload), "remote-submit", "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
    )
    assert executable_check.returncode == 0, executable_check.stderr
    assert "--envelope" in executable_check.stdout

    stage = tmp_path / "controller-stage"
    stage.mkdir()
    monkeypatch.setattr(hpc_launcher, "_controller_stage_dir", lambda: stage)
    staged_payload = stage / "launch_payload.pyz"
    shutil.copy2(payload, staged_payload)
    with pytest.raises(ValueError, match="Staged launch envelope digest mismatch"):
        hpc_launcher._cmd_remote_submit(
            SimpleNamespace(
                protocol=2,
                envelope=str(staged_payload),
                envelope_digest="sha256:" + "0" * 64,
                request=None,
                registry=str(stage / "registry.json"),
                remote_repo=str(tmp_path / "unused-remote-checkout"),
                uv_bin="/opt/uv",
                submission_id="digest-mismatch",
            )
        )
    monkeypatch.setattr(hpc_launcher, "build_environment", lambda *args, **kwargs: {})
    request, _policy, request_digest, envelope_digest = hpc_launcher._read_launch_envelope(
        payload, uv_bin="/opt/uv"
    )

    assert request.variant_ids == (report["variant_id"],)
    assert request_digest.startswith("sha256:")
    assert envelope_digest == digest_path(payload)
    assert (
        remote_task / "variants" / report["variant_id"] / "resolved_runner.yaml"
    ).is_file()


def test_environment_build_uses_framework_lock_and_accelerator_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    plan = environment_plan(
        task_root=task,
        framework_root=framework,
        accelerator="cuda13",
        environment_store=tmp_path / "environments",
    )
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> object:
        calls.append(command)
        if command[1] == "venv":
            base = Path(command[-1])
            (base / "bin").mkdir(parents=True)
            (base / "bin" / "python").write_text("", encoding="utf-8")
        elif command[1:3] == ["pip", "install"]:
            overlay = Path(command[command.index("--target") + 1])
            (overlay / "bin").mkdir(parents=True)
            (overlay / "bin" / "biomarl-train").write_text("", encoding="utf-8")
        return object()

    monkeypatch.setattr("biomarl.workspace.subprocess.run", fake_run)
    result = build_environment(
        plan,
        workspace_project=task / ".biomarl-workspace",
        uv_bin="uv",
    )

    assert result["verified"] is True
    assert calls[0][:4] == ["uv", "venv", "--python", "3.13"]
    assert Path(calls[0][-1]).parent == Path(plan["base_environment_root"]).parent
    assert calls[1][:3] == ["uv", "sync", "--offline"]
    assert calls[1][-2:] == ["--extra", "cuda13"]
    assert calls[2][:5] == [
        "uv",
        "pip",
        "install",
        "--offline",
        "--no-build-isolation",
    ]
    assert "--no-config" in calls[2]
    assert "--no-sources" in calls[2]
    assert calls[2][-2:] == [str(framework), str(task)]
    assert Path(result["runner"]).is_file()
    runtime_python = Path(result["python"])
    assert runtime_python.is_file()
    assert not runtime_python.is_symlink()
    assert str(Path(plan["base_environment_root"]) / "bin" / "python") in (
        runtime_python.read_text(encoding="utf-8")
    )
    runtime_python.unlink()
    missing_python = verify_environment(plan)
    assert missing_python["verified"] is False
    assert "missing_runtime_python" in missing_python["reasons"]


def test_python_overlay_wrapper_uses_base_environment_and_overlay(tmp_path: Path) -> None:
    overlay = tmp_path / "site-packages"
    overlay.mkdir()
    (overlay / "overlay_probe.py").write_text("VALUE = 'overlay-ready'\n", encoding="utf-8")
    runtime_python = tmp_path / "bin" / "python"
    runtime_python.parent.mkdir()
    runtime_python.write_text(
        _python_overlay_wrapper(base_python=Path(sys.executable), overlay=overlay),
        encoding="utf-8",
    )
    runtime_python.chmod(0o755)

    completed = subprocess.run(
        [
            str(runtime_python),
            "-c",
            "import overlay_probe, yaml; print(overlay_probe.VALUE)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.strip() == "overlay-ready"


def test_environment_source_change_reuses_dependency_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    stores = {
        "environment_store": tmp_path / "runtimes",
        "base_environment_store": tmp_path / "bases",
    }
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> object:
        calls.append(command)
        if command[1] == "venv":
            base = Path(command[-1])
            (base / "bin").mkdir(parents=True)
            (base / "bin" / "python").write_text("", encoding="utf-8")
        elif command[1:3] == ["pip", "install"]:
            overlay = Path(command[command.index("--target") + 1])
            (overlay / "bin").mkdir(parents=True)
            (overlay / "bin" / "biomarl-train").write_text("", encoding="utf-8")
        return object()

    monkeypatch.setattr("biomarl.workspace.subprocess.run", fake_run)
    first = environment_plan(task_root=task, framework_root=framework, **stores)
    build_environment(first, workspace_project=task / ".biomarl-workspace")
    first_call_count = len(calls)

    (task / "src" / "example_task" / "__init__.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    second = environment_plan(task_root=task, framework_root=framework, **stores)
    build_environment(second, workspace_project=task / ".biomarl-workspace")

    assert second["base_environment_id"] == first["base_environment_id"]
    assert second["environment_id"] != first["environment_id"]
    assert all(command[1] not in {"venv", "sync"} for command in calls[first_call_count:])
    assert [command[1:3] for command in calls[first_call_count:]] == [["pip", "install"]]


def test_failed_environment_overlay_is_retryable_without_manual_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    plan = environment_plan(
        task_root=task,
        framework_root=framework,
        environment_store=tmp_path / "runtimes",
        base_environment_store=tmp_path / "bases",
    )
    pip_attempts = 0

    def fake_run(command: list[str], **_: object) -> object:
        nonlocal pip_attempts
        if command[1] == "venv":
            base = Path(command[-1])
            (base / "bin").mkdir(parents=True)
            (base / "bin" / "python").write_text("", encoding="utf-8")
        elif command[1:3] == ["pip", "install"]:
            pip_attempts += 1
            if pip_attempts == 1:
                raise subprocess.CalledProcessError(1, command)
            overlay = Path(command[command.index("--target") + 1])
            (overlay / "bin").mkdir(parents=True)
            (overlay / "bin" / "biomarl-train").write_text("", encoding="utf-8")
        return object()

    monkeypatch.setattr("biomarl.workspace.subprocess.run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        build_environment(plan, workspace_project=task / ".biomarl-workspace")

    runtime_root = Path(plan["environment_root"])
    assert not runtime_root.exists()
    assert not list(runtime_root.parent.glob(f".{plan['environment_id']}.*"))

    result = build_environment(plan, workspace_project=task / ".biomarl-workspace")
    assert result["verified"] is True
    assert pip_attempts == 2


def test_multi_task_dev_wave_has_one_four_operation_transport_boundary(
    tmp_path: Path,
) -> None:
    task_a, task_b, framework = (
        tmp_path / "task-a",
        tmp_path / "task-b",
        tmp_path / "framework",
    )
    task_a.mkdir()
    framework.mkdir()
    _write_task(task_a, framework, ready_environment=False)
    shutil.copytree(task_a, task_b)
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    remote_workspaces = tmp_path / "remote-workspaces"
    remote_environments = tmp_path / "remote-environments"
    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        yaml.safe_dump(
            {
                "hpc": {
                    "ssh_host": "user@example.invalid",
                    "repo_dir": str(tmp_path / "remote-controller"),
                    "uv_bin": "/opt/uv",
                    "base_environment_store": str(remote_environments),
                    "capsule_roots": [str(remote_workspaces)],
                    "environment_roots": [str(remote_environments)],
                    "output_roots": [str(remote_workspaces)],
                }
            }
        ),
        encoding="utf-8",
    )
    first = prepare_variant(
        task_root=task_a,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["run.seed=1"],
        label="task-a",
    )
    second = prepare_variant(
        task_root=task_b,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["run.seed=2"],
        label="task-b",
    )

    wave = launch_dev_wave(
        [(task_a, first["variant_id"]), (task_b, second["variant_id"])],
        framework_root=framework,
        batch_id="cross-task-debug",
        local_config=local_config,
    )

    request = json.loads(Path(wave["request"]).read_text(encoding="utf-8"))
    assert wave["network_operation_count"] == 4
    assert len(wave["commands"]) == 4
    assert request["workflow_level"] == "dev"
    assert len(request["workspaces"]) == 2
    assert len(request["entries"]) == 2
    assert len({entry["workspace_id"] for entry in request["entries"]}) == 2
    assert not (task_a / ".biomarl-workspace" / "hpc.json").exists()
    assert not (task_b / ".biomarl-workspace" / "hpc.json").exists()


def test_environment_bases_are_keyed_by_accelerator_and_lock(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework, ready_environment=False)
    lock = framework / "uv.lock"
    lock.write_text("version = 1\n", encoding="utf-8")
    base_store = tmp_path / "bases"

    plans = {
        accelerator: environment_plan(
            task_root=task,
            framework_root=framework,
            accelerator=accelerator,
            base_environment_store=base_store,
        )
        for accelerator in ("cpu", "cuda12", "cuda13")
    }
    assert len({plan["base_environment_id"] for plan in plans.values()}) == 3

    lock.write_text("version = 2\n", encoding="utf-8")
    changed_lock = environment_plan(
        task_root=task,
        framework_root=framework,
        accelerator="cuda13",
        base_environment_store=base_store,
    )
    assert changed_lock["base_environment_id"] != plans["cuda13"]["base_environment_id"]


def test_hpc_provision_plan_reuses_task_workspace_and_minimal_bundle(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="remote-plan",
    )
    with pytest.raises(ValueError, match="one-shot"):
        hpc_provision_plan(
            task_root=task,
            framework_root=framework,
            variant=report["variant_id"],
            archive_path=tmp_path / "bundle.tar.gz",
            host="research@login.example.edu",
            remote_task_parent="/work/tasks",
            remote_framework_root="/work/biomarl",
            remote_environment_store="/work/environments",
            remote_workspace_cli="/work/biomarl/.venv/bin/biomarl-workspace",
            accelerator="cuda13",
            remote_uv_cache_dir="/work/.uv-cache",
            remote_base_environment_store="/work/bases",
        )


def test_hpc_provision_plan_accepts_module_workspace_cli(tmp_path: Path) -> None:
    task, framework = tmp_path / "task", tmp_path / "framework"
    task.mkdir()
    framework.mkdir()
    _write_task(task, framework)
    report = prepare_variant(
        task_root=task,
        framework_root=framework,
        parent="config:configs/base.yaml",
        overrides=["training.gamma=0.99"],
        label="module-cli",
    )

    with pytest.raises(ValueError, match="one-shot"):
        hpc_provision_plan(
            task_root=task,
            framework_root=framework,
            variant=report["variant_id"],
            archive_path=tmp_path / "bundle.tar.gz",
            host="research@login.example.edu",
            remote_task_parent="/work/tasks",
            remote_framework_root="/work/biomarl",
            remote_environment_store="/work/environments",
            remote_workspace_cli="/work/env/bin/python -m biomarl.workspace",
            accelerator="cuda13",
            remote_uv_bin="/opt/uv/bin/uv",
        )


def test_preflight_allows_valid_child_when_legacy_parent_no_longer_resolves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    child_validation = SimpleNamespace(
        experiment=SimpleNamespace(types={}, world=SimpleNamespace(dim=2))
    )

    def fake_validate(config: object, *, base_dir: Path) -> object:
        del base_dir
        if config.get("marker") == "legacy":
            raise ValueError("Unsupported reward kind 'provider.reward_v1'")
        return child_validation

    monkeypatch.setattr(
        "biomarl.config.runner_validation.validate_runner_config", fake_validate
    )

    report = preflight_variant(
        parent_config={"marker": "legacy"},
        resolved_config={"marker": "current"},
        task_root=tmp_path,
    )

    assert report["status"] == "passed"
    assert report["runner_validation"] == "child_passed"
    assert report["compatibility"] == {
        "status": "unavailable",
        "reason": "parent_runner_invalid",
    }
    assert report["warnings"][0]["code"] == "parent_runner_invalid"
