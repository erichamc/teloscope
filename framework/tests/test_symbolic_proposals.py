# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import pytest
import yaml

from biomarl.train.symbolic_proposals import (
    CodexExecBackend,
    EvaluationConfig,
    FakeProposalBackend,
    ProposalConfig,
    RefinementLoopConfig,
    SummaryConfig,
    ValidationConfig,
    build_task_context,
    create_proposal_run,
    evaluate_sealed_proposals,
    load_proposal_batch,
    load_summary_artifact,
    propose_symbolic_policies,
    resolve_symbolic_variant,
    run_symbolic_policy_refinement_loop,
    summarize_task,
    validate_and_seal_proposals,
)
from biomarl.train.symbolic_proposals.artifacts import (
    digest_path,
    digest_value,
    load_candidate_seal,
)
from biomarl.train.symbolic_proposals.context import _canonical_task_callable_source
from biomarl.train.symbolic_proposals.policy_api import (
    adapt_named_actions,
    load_policy_module,
    policy_function_name,
    validate_policy_module,
)
from biomarl.train.symbolic_proposals.protocol import (
    SandboxEnvironment,
    SandboxLaunchSpecV1,
    SandboxMount,
    SandboxProcessResult,
)
from biomarl.train.symbolic_proposals.prompts import (
    PROPOSAL_RESPONSE_SCHEMA,
    STRATEGY_RESPONSE_SCHEMA,
    SUMMARY_RESPONSE_SCHEMA,
    render_direct_proposal_prompt,
    render_full_workspace_proposal_prompt,
    render_proposal_prompt,
    render_strategy_prompt,
    render_summary_prompt,
)
from biomarl.train.symbolic_proposals.responses import ProposalQuery, ProposalResponse
from biomarl.train.symbolic_proposals.sandbox import (
    LocalProcessBackend,
    SubprocessSandboxBackend,
    validate_launch_spec,
)
from biomarl.utils.trajectory import load_trajectory
from biomarl.workspace import runtime_source_digest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _small_experiment() -> dict:
    value = yaml.safe_load(
        (REPOSITORY_ROOT / "tests/fixtures/experiment_configs/learn_to_learn_basic_environment.yaml").read_text(
            encoding="utf-8"
        )
    )
    value["world"]["fields"] = {
        "secA": {"diffusion": 0.0, "decay": 0.1, "init": "zero"}
    }
    value["types"]["A"]["max_agents"] = 4
    value["types"]["A"]["min_initial"] = 2
    value["types"]["A"]["max_initial"] = 2
    value["types"]["A"]["observables"]["features"] = ["field:secA:mean"]
    value["types"]["A"]["perturbations"] = {
        "death_prob": 0.0,
        "proliferation_prob": 0.0,
        "spontaneous_births": {"probability": 0.0, "count": 1},
    }
    value.pop("exogenous", None)
    value["rewards"] = {
        "burn_in_steps": 0,
        "terms": {
            "proliferation": {
                "weight": 1.0,
                "scope": "global",
                "target": {"A": 2},
            }
        },
    }
    return value


def _small_spatial_experiment() -> dict:
    value = _small_experiment()
    value["world"].update(
        {"dim": 2, "size": [4.0, 4.0], "grid": [4, 4], "boundary": "wrap"}
    )
    value["types"]["A"]["physics"] = {
        "stationary": False,
        "vmax": 1.0,
        "drag": 0.05,
        "dt": 1.0,
    }
    value["types"]["A"]["contact"] = {
        "radius": 1.0,
        "neighbor_limit": 4,
        "reducers": ["mean", "count"],
    }
    value["types"]["A"]["actions"]["velocity"] = True
    return value


def _episode_reward_experiment() -> dict:
    value = _small_experiment()
    value["types"]["A"]["max_agents"] = 2
    value["types"]["A"]["min_initial"] = 1
    value["types"]["A"]["max_initial"] = 1
    value["types"]["B"] = copy.deepcopy(value["types"]["A"])
    value["types"]["B"]["name"] = "B"
    value["rewards"] = {
        "burn_in_steps": 0,
        "terms": {
            "population_correlation": {
                "scope": "global",
                "weight": 1.0,
                "types": ["A", "B"],
                "pair_targets": {"A:B": 0.0},
                "window": 2,
            }
        },
    }
    return value


def _task_variant(
    tmp_path: Path,
    *,
    experiment: dict | None = None,
    variant_id: str = "symbolic-test-variant",
):
    task = tmp_path / "task"
    experiment = experiment or _small_experiment()
    variant_root = task / "variants" / variant_id
    variant_root.mkdir(parents=True)
    (task / "task.yaml").write_text(
        "schema_version: 1\ntask_id: test.symbolic\nmaturity: launch-ready\n",
        encoding="utf-8",
    )
    (task / "pyproject.toml").write_text(
        "[build-system]\nrequires = ['setuptools']\nbuild-backend = 'setuptools.build_meta'\n",
        encoding="utf-8",
    )
    runner = variant_root / "resolved_runner.yaml"
    runner.write_text(
        yaml.safe_dump(
            {
                "experiment": experiment,
                "policy": {"kind": "generic", "params": {"rate_cap": 2.0}},
                "training": {"algorithm": "mappo", "horizon": 4},
                "run": {"steps": 1},
                "compute": {"device": "cpu", "num_envs": 2},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    framework_digest = runtime_source_digest(REPOSITORY_ROOT)
    record = {
        "schema_version": 1,
        "variant_id": variant_id,
        "parent": {"type": "config", "reference": "test"},
        "resolved_config": {"experiment": experiment},
        "fingerprints": {
            "task": digest_path(task / "task.yaml"),
            "config": digest_path(runner),
            "framework": framework_digest,
            "environment": "env-symbolic-test",
        },
        "execution_capsule": {
            "config_digest": digest_path(runner),
            "environment_id": "env-symbolic-test",
        },
        "execution_bundle": {
            "inventory": [
                {"path": "task.yaml", "digest": digest_path(task / "task.yaml")},
                {
                    "path": f"variants/{variant_id}/resolved_runner.yaml",
                    "digest": digest_path(runner),
                },
            ]
        },
    }
    (variant_root / "variant.json").write_text(
        json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return resolve_symbolic_variant(
        task_root=task,
        variant_id=variant_id,
        framework_root=REPOSITORY_ROOT,
    )


def _summary_response(context) -> dict:
    interface = context.runtime_policy_interface
    names = []
    for type_name, record in interface["types"].items():
        names.append(type_name)
        names.extend(item["name"] for item in record["observation"]["features"])
        names.extend(item["name"] for item in record["actions"]["heads"])
    names.extend(context.reward_context["terms"])
    coverage = " ".join(names)
    return {
        "task_summary_markdown": f"Exact configured summary: {coverage}",
        "per_type_interface_summary": [
            {"type_name": type_name, "summary": coverage}
            for type_name in interface["types"]
        ],
        "reward_objective_summary": f"Maximize {coverage}",
        "policy_constraints": [coverage, "Only obs and tf are dynamic inputs."],
        "uncertainties_or_missing_context": [],
        "additional_source_requests": [],
        "important_source_ids": [
            "framework:biomarl/envs/adapter/marl_env.py"
        ],
    }


def _zero_policy_source(context) -> str:
    chunks = ["import jax.numpy as jnp", "", f"TASK_CONTEXT_DIGEST = {context.context_digest!r}", ""]
    registrations = []
    for type_name in context.runtime_policy_interface["controlled_types"]:
        function_name = policy_function_name(type_name)
        registrations.append(f"    {type_name!r}: {function_name},")
        chunks.append(f"def {function_name}(obs, tf):")
        chunks.append("    return {")
        record = context.runtime_policy_interface["types"][type_name]
        for head in record["actions"]["heads"]:
            chunks.append(
                f"        {head['name']!r}: jnp.zeros(({head['width']},), dtype=obs.dtype),"
            )
        chunks.extend(["    }", ""])
    chunks.extend(["POLICIES = {", *registrations, "}", ""])
    return "\n".join(chunks)


def _proposal_response(context) -> dict:
    return {
        "strategy": "Emit neutral actions as a deterministic control baseline.",
        "policy_source": _zero_policy_source(context),
        "rationale_by_type": [
            {
                "type_name": type_name,
                "rationale": "The interface is respected exactly.",
            }
            for type_name in context.runtime_policy_interface["controlled_types"]
        ],
        "expected_reward_mechanism": "This is a valid neutral proposal.",
        "assumptions": [],
        "known_limitations": ["It is not expected to outperform an informed controller."],
    }


def _strategy_response(context) -> dict:
    return {
        "strategy": "Use a deterministic observation-to-action controller.",
        "rationale_by_type": [
            {
                "type_name": type_name,
                "rationale": "React only to the declared local inputs.",
            }
            for type_name in context.runtime_policy_interface["controlled_types"]
        ],
        "expected_reward_mechanism": "Configured actions influence the declared reward pathway.",
        "assumptions": [],
        "known_limitations": [],
    }


def test_source_manifest_builds_curated_instruction_free_bundle(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="curated-source")
    context = build_task_context(binding, proposal_run=run)

    assert context.source_manifest["schema_version"] == 2
    entries = context.source_manifest["entries"]
    assert entries
    assert all(entry["source_id"].startswith(("framework:", "task:")) for entry in entries)
    assert all(not Path(entry["access_path"]).is_absolute() for entry in entries)
    bundle = run.context_root / "proposal_source_bundle"
    assert all((bundle / entry["access_path"]).is_file() for entry in entries)
    assert not (bundle / "AGENTS.md").exists()
    assert not (bundle / "framework/AGENTS.md").exists()
    assert not (bundle / "framework/learnings.md").exists()


def test_task_provider_source_prefers_canonical_src_tree(tmp_path):
    binding = _task_variant(tmp_path)
    canonical = binding.task_root / "src/example_task/rewards.py"
    installed = (
        binding.task_root
        / ".biomarl-workspace/environments/env-test/site-packages/example_task/rewards.py"
    )
    canonical.parent.mkdir(parents=True)
    installed.parent.mkdir(parents=True)
    canonical.write_text("def reward():\n    return 1\n", encoding="utf-8")
    installed.write_text("def reward():\n    return 1\n", encoding="utf-8")

    def reward():
        return 1

    reward.__module__ = "example_task.rewards"
    assert _canonical_task_callable_source(binding, reward, installed) == canonical.resolve()


def test_structured_output_schemas_use_strict_named_record_arrays():
    summary_records = SUMMARY_RESPONSE_SCHEMA["properties"]["per_type_interface_summary"]
    assert summary_records["type"] == "array"
    assert summary_records["items"]["additionalProperties"] is False
    for schema in (STRATEGY_RESPONSE_SCHEMA, PROPOSAL_RESPONSE_SCHEMA):
        rationales = schema["properties"]["rationale_by_type"]
        assert rationales["type"] == "array"
        assert rationales["items"]["additionalProperties"] is False


def test_named_action_adapter_and_jit_validation(tmp_path):
    interface = {
        "controlled_types": ["A"],
        "types": {
            "A": {
                "observation": {"shape": [2]},
                "tf": {"shape": [1]},
                "actions": {
                    "packed_width": 3,
                    "heads": [
                        {"name": "sec_release", "width": 1},
                        {"name": "p_birth", "width": 1},
                        {"name": "vel", "width": 1},
                    ],
                },
            }
        },
    }
    source = tmp_path / "policy.py"
    source.write_text(
        "import jax.numpy as jnp\n"
        "TASK_CONTEXT_DIGEST = 'sha256:test'\n"
        "def policy_A(obs, tf):\n"
        "    return {'sec_release': jnp.ones((1,)), "
        "'p_birth': jnp.zeros((1,)), "
        "'vel': tf[:1]}\n"
        "POLICIES = {'A': policy_A}\n",
        encoding="utf-8",
    )
    module = load_policy_module(source)
    result = validate_policy_module(
        module,
        interface,
        context_digest="sha256:test",
        probe_batch_sizes=(1, 3),
        require_jit=True,
    )
    assert result.status == "valid"
    observations = jnp.asarray([[0.0, 0.0], [1.0, 1.0]])
    tfs = jnp.asarray([[0.25], [0.75]])
    named = jax.vmap(module.POLICIES["A"], in_axes=(0, 0))(observations, tfs)
    assert named["vel"].tolist() == [[0.25], [0.75]]
    packed = adapt_named_actions(
        named,
        interface["types"]["A"],
        key=jnp.array([0, 1], dtype=jnp.uint32),
        batch_size=2,
    )
    assert packed.shape == (2, 3)


def test_batched_generated_policy_abi_is_rejected(tmp_path):
    interface = {
        "controlled_types": ["A"],
        "types": {
            "A": {
                "observation": {"shape": [2]},
                "tf": {"shape": [1]},
                "actions": {
                    "packed_width": 1,
                    "heads": [{"name": "sec_release", "width": 1}],
                },
            }
        },
    }
    source = tmp_path / "batched-policy.py"
    source.write_text(
        "import jax.numpy as jnp\n"
        "TASK_CONTEXT_DIGEST = 'sha256:test'\n"
        "def policy_A(obs, tf):\n"
        "    return {'sec_release': jnp.zeros((obs.shape[0], 1))}\n"
        "POLICIES = {'A': policy_A}\n",
        encoding="utf-8",
    )
    result = validate_policy_module(
        load_policy_module(source),
        interface,
        context_digest="sha256:test",
        probe_batch_sizes=(3,),
        require_jit=True,
    )
    assert result.status == "invalid"
    assert "expected (3, 1)" in result.diagnostics[0].message


def test_omitted_differentiation_head_defaults_to_self_target():
    type_interface = {
        "actions": {
            "packed_width": 3,
            "heads": [
                {
                    "name": "p_differentiate",
                    "width": 3,
                    "neutral_values": [0.0, 1.0, 0.0],
                }
            ],
        }
    }
    packed = adapt_named_actions(
        {},
        type_interface,
        key=jnp.array([0, 1], dtype=jnp.uint32),
        batch_size=2,
    )
    assert packed.tolist() == [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]


def test_profile_validation_rejects_environment_leakage(tmp_path):
    run = tmp_path / "variant" / "symbolic_proposals" / "run"
    output = run / "out"
    output.mkdir(parents=True)
    request = run / "request.json"
    request.write_text("{}", encoding="utf-8")
    spec = SandboxLaunchSpecV1(
        launch_id="launch",
        profile="policy_evaluate",
        argv=(
            "/runtime/bin/python",
            "-m",
            "biomarl.train.symbolic_proposals.worker",
            "--request",
            "/inputs/worker_request.json",
        ),
        working_directory="/outputs",
        mounts=(
            SandboxMount("worker_request", str(request), "/inputs/worker_request.json", "ro", digest_path(request)),
            SandboxMount("result_staging", str(output), "/outputs", "rw"),
        ),
        environment=SandboxEnvironment(set={"CODEX_API_KEY": "forbidden"}),
    )
    with pytest.raises(ValueError, match="model credentials"):
        validate_launch_spec(spec, proposal_run_root=run)


def test_fake_backend_pipeline_seals_and_evaluates_without_feedback(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="test-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_summary_response(context), _proposal_response(context)])
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    assert not summary.coverage_warnings
    important = json.loads(
        (run.context_root / "important_sources.json").read_text(encoding="utf-8")
    )
    assert important["sources"] == [
        {
            "access_path": "framework/biomarl/envs/adapter/marl_env.py",
            "bytes": (
                run.context_root
                / "proposal_source_bundle/framework/biomarl/envs/adapter/marl_env.py"
            ).stat().st_size,
            "digest": next(
                entry["digest"]
                for entry in context.source_manifest["entries"]
                if entry["source_id"]
                == "framework:biomarl/envs/adapter/marl_env.py"
            ),
            "source_id": "framework:biomarl/envs/adapter/marl_env.py",
            "status": "recorded",
        }
    ]
    usage_record = json.loads(
        (run.root / "calls/summary/000/usage.json").read_text(encoding="utf-8")
    )
    assert usage_record["response"]["completed_tool_calls"] == 0
    assert usage_record["warnings"] == []
    response_record = json.loads(
        (run.root / "calls/summary/000/response.json").read_text(encoding="utf-8")
    )
    assert "events" not in response_record
    assert response_record["events_artifact"] == "events.jsonl"
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(candidate_count=1, max_repairs=0),
    )
    assert "Do not use source-reading or other tools" in backend.queries[1].prompt
    assert backend.queries[0].reasoning_effort == "medium"
    assert backend.queries[1].reasoning_effort == "high"
    reloaded_summary = load_summary_artifact(run)
    assert reloaded_summary.summary_digest == summary.summary_digest
    batch = load_proposal_batch(run, context, backend)
    sandbox = LocalProcessBackend()
    sealed = validate_and_seal_proposals(
        batch,
        context,
        sandbox,
        ValidationConfig(probe_batch_sizes=(1, 2), timeout_seconds=120),
    )
    assert sealed[0].status == "sealed_valid"
    call_count_before_evaluation = len(backend.queries)
    publication = evaluate_sealed_proposals(
        run,
        [sealed[0].candidate_id],
        EvaluationConfig(
            episodes=2,
            num_envs=2,
            horizon=2,
            baselines=("noop",),
            sampled_trajectory_count=1,
            wall_timeout_seconds=180,
        ),
        sandbox,
        allow_nonisolated=True,
    )
    assert publication.root.parent == binding.variant_root / "symbolic_proposals" / "test-proposal" / "evaluations"
    assert publication.comparison["no_model_callback"] is True
    assert publication.comparison["execution"] == {
        "backend": "local-process",
        "isolation": False,
    }
    local_worker_result = json.loads(
        (publication.root / "candidates/000/result.json").read_text(encoding="utf-8")
    )
    assert local_worker_result["runtime"]["identity_source"] == (
        "local-process-nonisolated"
    )
    assert local_worker_result["runtime"]["isolation"] is False
    assert set(publication.comparison["candidates"]) == {"000", "baseline-noop"}
    assert len(backend.queries) == call_count_before_evaluation

    repeated = evaluate_sealed_proposals(
        run,
        [sealed[0].candidate_id],
        EvaluationConfig(
            episodes=2,
            num_envs=2,
            horizon=2,
            baselines=(),
            sampled_trajectory_count=1,
            evaluation_id="determinism-check",
            wall_timeout_seconds=180,
        ),
        sandbox,
        allow_nonisolated=True,
    )
    assert (
        repeated.comparison["candidates"]["000"]["primary_returns"]
        == publication.comparison["candidates"]["000"]["primary_returns"]
    )


def test_spatial_policy_rolls_out_through_separate_worker(tmp_path):
    binding = _task_variant(
        tmp_path,
        experiment=_small_spatial_experiment(),
        variant_id="symbolic-spatial-variant",
    )
    run = create_proposal_run(binding, proposal_run_id="spatial-proposal")
    context = build_task_context(binding, proposal_run=run)
    assert context.runtime_policy_interface["types"]["A"]["actions"]["heads"][-1]["name"] == "vel"
    backend = FakeProposalBackend([_summary_response(context), _proposal_response(context)])
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(candidate_count=1, max_repairs=0),
    )
    sandbox = SubprocessSandboxBackend()
    sealed = validate_and_seal_proposals(
        batch,
        context,
        sandbox,
        ValidationConfig(probe_batch_sizes=(1,), timeout_seconds=120),
    )
    publication = evaluate_sealed_proposals(
        run,
        [sealed[0].candidate_id],
        EvaluationConfig(
            episodes=1,
            num_envs=1,
            horizon=1,
            baselines=(),
            retain_trajectories="full",
            wall_timeout_seconds=180,
        ),
        sandbox,
        allow_nonisolated=True,
    )
    summary_value = publication.comparison["candidates"]["000"]
    assert summary_value["primary_statistics"]["count"] == 1
    assert summary_value["action_metrics"]["A:vel"]["count"] == 4
    target_root = publication.root / "candidates/000"
    trajectory = json.loads(
        (target_root / "artifacts/trajectories.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    type_interface = context.runtime_policy_interface["types"]["A"]
    assert trajectory["schema_version"] == 2
    assert len(trajectory["observations"]["A"]) == 1
    assert len(trajectory["observations"]["A"][0]) == 4
    assert len(trajectory["observations"]["A"][0][0]) == (
        type_interface["observation"]["shape"][0]
    )
    assert len(trajectory["tf"]["A"][0][0]) == type_interface["tf"]["shape"][0]
    assert len(trajectory["alive_at_action"]["A"][0]) == 4
    schema = json.loads(
        (target_root / "artifacts/trajectory_schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["trajectory_record_schema_version"] == 2
    assert schema["types"]["A"]["observation"] == type_interface["observation"]
    assert schema["types"]["A"]["tf"] == type_interface["tf"]
    renderer_index = json.loads(
        (target_root / "artifacts/renderer_trajectory_index.json").read_text(
            encoding="utf-8"
        )
    )
    assert renderer_index["retained_episode_count"] == 1
    renderer_record = renderer_index["files"][0]
    renderer_trajectory = load_trajectory(
        target_root / "artifacts" / renderer_record["path"]
    )
    assert len(renderer_trajectory.snapshots) == 2
    assert len(renderer_trajectory.actions) == 1
    assert renderer_trajectory.metadata["reset_seed"] == 0
    assert renderer_trajectory.snapshots[0].rewards is None
    assert renderer_trajectory.snapshots[1].populations["A"]["pos"].shape == (4, 2)


def test_episode_reward_hook_is_preserved_in_worker_report(tmp_path):
    binding = _task_variant(
        tmp_path,
        experiment=_episode_reward_experiment(),
        variant_id="symbolic-episode-reward-variant",
    )
    run = create_proposal_run(binding, proposal_run_id="episode-reward-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_summary_response(context), _proposal_response(context)])
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(candidate_count=1, max_repairs=0),
    )
    sandbox = SubprocessSandboxBackend()
    sealed = validate_and_seal_proposals(
        batch,
        context,
        sandbox,
        ValidationConfig(probe_batch_sizes=(1,), timeout_seconds=120),
    )
    publication = evaluate_sealed_proposals(
        run,
        [sealed[0].candidate_id],
        EvaluationConfig(
            episodes=2,
            num_envs=2,
            horizon=2,
            baselines=(),
            wall_timeout_seconds=180,
        ),
        sandbox,
        allow_nonisolated=True,
    )
    candidate = publication.comparison["candidates"]["000"]
    assert set(candidate["global_term_returns"]) == {"population_correlation"}
    assert candidate["global_returns"] == pytest.approx(
        candidate["global_term_returns"]["population_correlation"]
    )


def test_plan_then_implement_supports_independent_multiple_candidates(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="multiple-plan-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend(
        [
            _summary_response(context),
            _strategy_response(context),
            _proposal_response(context),
            _strategy_response(context),
            _proposal_response(context),
        ]
    )
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(
            candidate_count=2,
            prompt_shape="plan_then_implement",
            max_repairs=0,
        ),
    )
    assert [item.candidate_id for item in batch.candidates] == ["000", "001"]
    assert [query.stage for query in backend.queries] == [
        "summary",
        "strategy",
        "proposal",
        "strategy",
        "proposal",
    ]
    assert "candidate 000" in backend.queries[1].prompt
    assert "candidate 001" in backend.queries[3].prompt


def test_direct_from_context_skips_summary_and_uses_one_proposal_call(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="direct-context-proposal")
    context = build_task_context(binding, proposal_run=run)
    assert context.runtime_policy_interface["per_cell_independence"]["required"] is True
    assert context.runtime_policy_interface["types"]["A"]["observation"]["shape"] == [1]
    backend = FakeProposalBackend([_proposal_response(context)])

    batch = propose_symbolic_policies(
        context,
        backend=backend,
        config=ProposalConfig(
            candidate_count=1,
            prompt_shape="direct_from_context",
            max_repairs=0,
        ),
        proposal_run=run,
    )

    assert [query.stage for query in backend.queries] == ["proposal_direct"]
    assert "Exact unsummarized task context" in backend.queries[0].prompt
    assert '"resolved_config"' in backend.queries[0].prompt
    assert '"runtime_policy_interface"' not in backend.queries[0].prompt
    assert "Make at most 8 source-reading calls" in backend.queries[0].prompt
    assert not (run.root / "task_summary.json").exists()
    assert batch.summary_digest is None
    manifest = json.loads((run.root / "proposal_manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary_digest"] is None
    reloaded = load_proposal_batch(run, context, backend)
    assert reloaded.summary_digest is None

    sealed = validate_and_seal_proposals(
        reloaded,
        context,
        SubprocessSandboxBackend(),
        ValidationConfig(probe_batch_sizes=(1, 2), timeout_seconds=120),
    )
    assert sealed[0].status == "sealed_valid"
    assert sealed[0].seal["summary_digest"] is None


def test_full_workspace_baseline_skips_summary_and_marks_programmatic_copy(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="full-workspace-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_proposal_response(context)])

    batch = propose_symbolic_policies(
        context,
        backend=backend,
        config=ProposalConfig(
            prompt_shape="full_workspace_programmatic",
            max_repairs=0,
        ),
        proposal_run=run,
    )

    assert [query.stage for query in backend.queries] == ["proposal_workspace"]
    assert backend.queries[0].workspace_access == "full_copy"
    assert (
        "Propose a symbolic BioMARL policy for candidate 000 that maximizes "
        "the configured reward."
        in backend.queries[0].prompt
    )
    assert "/proposal-workspace/framework" in backend.queries[0].prompt
    assert "/proposal-workspace/task/task.yaml" in backend.queries[0].prompt
    assert (
        f"/proposal-workspace/task/variants/{binding.variant_id}/resolved_runner.yaml"
        in backend.queries[0].prompt
    )
    assert "Only the outer controller may perform environment rollouts" in backend.queries[0].prompt
    assert '"resolved_config"' not in backend.queries[0].prompt
    assert not (run.root / "task_summary.json").exists()
    assert batch.summary_digest is None
    manifest = json.loads((run.root / "proposal_manifest.json").read_text(encoding="utf-8"))
    assert manifest["workspace_access"] == "full_copy"
    assert manifest["summary_digest"] is None
    assert load_proposal_batch(run, context, backend).summary_digest is None


def test_all_proposal_prompt_shapes_accept_explicit_evaluation_feedback(tmp_path):
    binding = _task_variant(tmp_path)
    context = build_task_context(binding)
    feedback = {
        "schema_version": 2,
        "feedback_scope": "previous_round",
        "source_round_ids": ["round-000"],
        "prior_results": {
            "manifest_path": "../prior-results/manifest.json",
            "artifact": "rounds/round-001/prior_results",
            "digest": "sha256:" + "0" * 64,
        },
        "rounds": [
            {
                "round_id": "round-000",
                "evaluation_id": "round-000",
                "primary_score": {"stream": "global", "reducer": "episode_sum"},
                "ranking": [
                    {"candidate_id": "round-000-candidate-000", "mean": 1.25}
                ],
            }
        ],
    }
    common = {
        "interface": context.runtime_policy_interface,
        "context_digest": context.context_digest,
        "candidate_id": "round-001-candidate-000",
        "generation_feedback": feedback,
    }
    prompts = (
        render_strategy_prompt(task_summary=_summary_response(context), **common),
        render_proposal_prompt(task_summary=_summary_response(context), **common),
        render_direct_proposal_prompt(
            context_payload=context.prompt_payload(),
            **common,
        ),
    )
    for prompt in prompts:
        assert "Prior-results orientation" in prompt
        assert "../prior-results/manifest.json" in prompt
        assert "round-000-candidate-000" in prompt
        assert "1.25" in prompt
        assert "programmatically inspect that evidence" in prompt
        assert "at most 12 inspection/analysis tool calls" in prompt
        assert "renderer_trajectory_index.json" in prompt
        assert "analyze at least one relevant archive" in prompt
        assert "biomarl.utils.trajectory.load_trajectory" in prompt
        assert "../analysis-bin/python3" in prompt
        assert 'snapshot.populations[type_name]["pos"]' in prompt
        assert "`.fields` is `None` or a NumPy array" in prompt
        assert "`.rewards` is `None` for the initial snapshot" in prompt
        assert "never use generic `pickle.load`" in prompt
        assert "never print full JSONL records" in prompt
        assert "Do not instantiate environments" in prompt
        assert _zero_policy_source(context) not in prompt

    workspace_prompt = render_full_workspace_proposal_prompt(
        binding=context.prompt_payload()["binding"],
        reward_context=context.reward_context,
        **common,
    )
    assert (
        "Propose a symbolic BioMARL policy for candidate "
        "round-001-candidate-000 that maximizes the configured reward."
        in workspace_prompt
    )
    assert "../../prior-results/manifest.json" in workspace_prompt
    assert "../../analysis-bin/python3" in workspace_prompt


def test_two_round_refinement_loop_feeds_published_results_to_next_policy(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="two-round-refinement")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend(
        [
            _summary_response(context),
            _proposal_response(context),
            _proposal_response(context),
        ]
    )
    loop = run_symbolic_policy_refinement_loop(
        context,
        backend,
        LocalProcessBackend(),
        RefinementLoopConfig(
            rounds=2,
            feedback_scope="all_previous_rounds",
            summary=SummaryConfig(max_followups=0),
            proposal=ProposalConfig(candidate_count=1, max_repairs=0),
            validation=ValidationConfig(
                probe_batch_sizes=(1,), timeout_seconds=120
            ),
            evaluation=EvaluationConfig(
                episodes=1,
                num_envs=1,
                horizon=1,
                baselines=("noop",),
                retain_trajectories="sampled",
                sampled_trajectory_count=1,
                wall_timeout_seconds=180,
            ),
        ),
        proposal_run=run,
        allow_nonisolated=True,
    )

    assert [query.stage for query in backend.queries] == [
        "summary",
        "proposal",
        "proposal",
    ]
    assert "Do not inspect prior candidates or symbolic evaluation outputs" in (
        backend.queries[1].prompt
    )
    second_prompt = backend.queries[2].prompt
    assert "Prior-results orientation" in second_prompt
    assert "../prior-results/manifest.json" in second_prompt
    assert "round-000-candidate-000" in second_prompt
    assert json.dumps(_zero_policy_source(context))[1:-1] not in second_prompt
    assert backend.queries[1].prior_results_artifact is None
    assert backend.queries[2].prior_results_artifact == (
        "rounds/round-001/prior_results"
    )
    assert backend.queries[2].prior_results_digest == digest_path(
        run.root / "rounds/round-001/prior_results"
    )

    assert [item.round_id for item in loop.rounds] == ["round-000", "round-001"]
    assert [
        item.sealed_candidates[0].candidate_id for item in loop.rounds
    ] == ["round-000-candidate-000", "round-001-candidate-000"]
    assert loop.rounds[0].sealed_candidates[0].seal["feedback_digest"] is None
    assert loop.rounds[1].sealed_candidates[0].seal["feedback_digest"] == (
        loop.rounds[1].generation_feedback_digest
    )
    assert loop.rounds[1].prior_results_path == (
        run.root / "rounds/round-001/prior_results"
    )
    assert loop.rounds[1].sealed_candidates[0].seal["prior_results_digest"] == (
        loop.rounds[1].prior_results_digest
    )
    assert all(
        item.evaluation.comparison["no_model_callback"] is True
        for item in loop.rounds
    )
    assert loop.best_candidate is not None
    assert loop.best_candidate["candidate_id"].startswith("round-")

    generation_record = json.loads(
        (run.root / "rounds/round-001/generation_feedback.json").read_text(
            encoding="utf-8"
        )
    )
    assert generation_record["feedback_digest"] == digest_value(
        generation_record["payload"]
    )
    assert generation_record["payload"]["source_round_ids"] == ["round-000"]
    source_round = generation_record["payload"]["rounds"][0]
    assert source_round["evaluation_id"] == "round-000"
    assert source_round["ranking"]
    assert "policies" not in source_round
    snapshot_root = run.root / "rounds/round-001/prior_results"
    snapshot_manifest = json.loads(
        (snapshot_root / "manifest.json").read_text(encoding="utf-8")
    )
    snapshot_paths = {item["path"] for item in snapshot_manifest["files"]}
    expected_target = "round-000/evaluation/targets/round-000-candidate-000"
    expected_baseline = "round-000/evaluation/targets/baseline-noop"
    assert f"{expected_target}/trajectories.jsonl" in snapshot_paths
    assert f"{expected_target}/trajectory_schema.json" in snapshot_paths
    assert f"{expected_target}/renderer_trajectory_index.json" in snapshot_paths
    assert (
        f"{expected_target}/renderer_trajectories/episode-000000.trajectory.pkl"
        in snapshot_paths
    )
    assert f"{expected_baseline}/trajectories.jsonl" in snapshot_paths
    assert f"{expected_baseline}/trajectory_schema.json" in snapshot_paths
    assert (
        "round-000/policies/round-000-candidate-000/policy.py" in snapshot_paths
    )
    assert all("worker_request" not in path for path in snapshot_paths)
    assert all("inputs/" not in path for path in snapshot_paths)
    retained = json.loads(
        (snapshot_root / f"{expected_target}/trajectories.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert "observations" in retained
    assert "tf" in retained
    copied_renderer_trajectory = load_trajectory(
        snapshot_root
        / expected_target
        / "renderer_trajectories/episode-000000.trajectory.pkl"
    )
    assert len(copied_renderer_trajectory.snapshots) == 2
    second_feedback_path = run.root / "rounds/round-001/generation_feedback.json"
    assert second_feedback_path.stat().st_mode & 0o222 == 0

    loop_manifest = json.loads(loop.manifest_path.read_text(encoding="utf-8"))
    assert loop_manifest["status"] == "completed"
    assert loop_manifest["completed_rounds"] == 2
    assert [item["status"] for item in loop_manifest["rounds"]] == [
        "completed",
        "completed",
    ]
    assert not (run.root / "proposal_manifest.json").exists()
    assert not (run.root / "rounds/round-000/generation_feedback.json").exists()

    snapshot_file = snapshot_root / f"{expected_target}/trajectories.jsonl"
    original_snapshot_bytes = snapshot_file.read_bytes()
    snapshot_root.chmod(0o755)
    snapshot_file.chmod(0o644)
    snapshot_file.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prior-results snapshot digest mismatch"):
        load_candidate_seal(loop.rounds[1].sealed_candidates[0].root)
    snapshot_file.write_bytes(original_snapshot_bytes)
    snapshot_file.chmod(0o444)
    snapshot_root.chmod(0o555)

    second_feedback_path.chmod(0o644)
    tampered_feedback = json.loads(second_feedback_path.read_text(encoding="utf-8"))
    tampered_feedback["payload"]["source_round_ids"] = ["tampered"]
    second_feedback_path.write_text(json.dumps(tampered_feedback), encoding="utf-8")
    with pytest.raises(ValueError, match="generation feedback artifact mismatch"):
        load_candidate_seal(loop.rounds[1].sealed_candidates[0].root)


def test_round_batch_reload_verifies_generation_feedback_digest(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="feedback-reload")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend(
        [_summary_response(context), _proposal_response(context)]
    )
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    feedback = {
        "schema_version": 2,
        "feedback_scope": "previous_round",
        "source_round_ids": ["round-000"],
        "prior_results": {
            "manifest_path": "../prior-results/manifest.json",
            "artifact": "rounds/round-001/prior_results",
        },
        "rounds": [{"round_id": "round-000", "evaluation_id": "round-000"}],
    }
    prior_results = run.root / "rounds/round-001/prior_results"
    prior_results.mkdir(parents=True)
    (prior_results / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "files": []}), encoding="utf-8"
    )
    prior_results_digest = digest_path(prior_results)
    feedback["prior_results"]["digest"] = prior_results_digest
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(max_repairs=0),
        batch_id="round-001",
        generation_feedback=feedback,
        prior_results_artifact="rounds/round-001/prior_results",
        prior_results_digest=prior_results_digest,
    )
    reloaded = load_proposal_batch(
        run,
        context,
        backend,
        batch_id="round-001",
    )
    assert reloaded.feedback_digest == digest_value(feedback)
    assert reloaded.prior_results_digest == prior_results_digest
    assert reloaded.prior_results_access_mode == "programmatic"
    assert backend.queries[-1].prior_results_artifact is not None
    assert "programmatically inspect that evidence" in backend.queries[-1].prompt
    assert reloaded.manifest_path == batch.manifest_path

    feedback_path = run.root / "rounds/round-001/generation_feedback.json"
    feedback_record = json.loads(feedback_path.read_text(encoding="utf-8"))
    feedback_record["payload"]["source_round_ids"] = ["tampered"]
    feedback_path.write_text(json.dumps(feedback_record), encoding="utf-8")
    with pytest.raises(ValueError, match="generation feedback artifact digest"):
        load_proposal_batch(
            run,
            context,
            backend,
            batch_id="round-001",
        )


def test_refinement_loop_evaluates_baseline_when_generated_policy_is_invalid(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="invalid-round-refinement")
    context = build_task_context(binding, proposal_run=run)
    invalid = _proposal_response(context)
    invalid["policy_source"] = (
        "import jax.numpy as jnp\n"
        f"TASK_CONTEXT_DIGEST = {context.context_digest!r}\n"
        "def policy_A(obs, tf):\n"
        "    return {'unknown': jnp.zeros((1,), dtype=obs.dtype)}\n"
        "POLICIES = {'A': policy_A}\n"
    )
    backend = FakeProposalBackend([_summary_response(context), invalid])
    loop = run_symbolic_policy_refinement_loop(
        context,
        backend,
        LocalProcessBackend(),
        RefinementLoopConfig(
            rounds=1,
            summary=SummaryConfig(max_followups=0),
            proposal=ProposalConfig(max_repairs=0),
            validation=ValidationConfig(
                probe_batch_sizes=(1,), timeout_seconds=120
            ),
            evaluation=EvaluationConfig(
                episodes=1,
                num_envs=1,
                horizon=1,
                baselines=("noop",),
                retain_trajectories="none",
                sampled_trajectory_count=0,
                wall_timeout_seconds=180,
            ),
        ),
        proposal_run=run,
        allow_nonisolated=True,
    )
    assert loop.rounds[0].sealed_candidates[0].status == "invalid_exhausted"
    assert set(loop.rounds[0].evaluation.comparison["candidates"]) == {
        "baseline-noop"
    }
    assert loop.best_candidate is None
    feedback_source = json.loads(
        loop.rounds[0].feedback_source_path.read_text(encoding="utf-8")
    )
    assert feedback_source["policies"][0]["validation_status"] == (
        "invalid_exhausted"
    )
    assert feedback_source["policies"][0]["evaluation_result"] is None


def test_refinement_feedback_scope_can_select_only_the_previous_round():
    from biomarl.train.symbolic_proposals.refinement import _generation_feedback

    records = [
        {
            "round_id": "round-000",
            "evaluation_id": "round-000",
            "evaluation": {},
        },
        {
            "round_id": "round-001",
            "evaluation_id": "round-001",
            "evaluation": {},
        },
    ]
    previous = _generation_feedback(
        records,
        scope="previous_round",
        target_round_index=2,
        prior_results_artifact="rounds/round-002/prior_results",
        prior_results_digest="sha256:" + "1" * 64,
    )
    all_previous = _generation_feedback(
        records,
        scope="all_previous_rounds",
        target_round_index=2,
        prior_results_artifact="rounds/round-002/prior_results",
        prior_results_digest="sha256:" + "2" * 64,
    )
    assert previous is not None
    assert previous["source_round_ids"] == ["round-001"]
    assert all_previous is not None
    assert all_previous["source_round_ids"] == ["round-000", "round-001"]


def test_summary_prompt_does_not_request_policy_failure_modes(tmp_path):
    binding = _task_variant(tmp_path)
    context = build_task_context(binding)
    prompt = render_summary_prompt(context.prompt_payload())
    assert "failure modes" not in prompt.lower()
    assert "configured partial observability, delays, and tradeoffs" in prompt
    assert "Make at most 8 source-reading tool calls" in prompt
    assert "Return exact manifest `source_id` values" in prompt
    assert "Do not emit progress updates" in prompt


def test_call_usage_diagnostics_warn_on_cumulative_agent_growth(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="usage-guardrails")
    context = build_task_context(binding, proposal_run=run)

    class UsageBackend:
        def complete(self, query):
            return ProposalResponse(
                content=_summary_response(context),
                provider="usage-test",
                model="test",
                model_revision=None,
                parameters={},
                usage={
                    "input_tokens": 101,
                    "cached_input_tokens": 80,
                    "output_tokens": 21,
                },
                latency_seconds=0.1,
                finish_reason="completed",
                request_id="usage-test",
                events=(
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "command-1",
                            "type": "command_execution",
                            "aggregated_output": "source output",
                        },
                    },
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "message-1",
                            "type": "agent_message",
                            "text": json.dumps(_summary_response(context)),
                        },
                    },
                ),
            )

    summarize_task(
        context,
        UsageBackend(),
        SummaryConfig(
            max_source_reads=0,
            warn_cumulative_input_tokens=10,
            warn_output_tokens=10,
            warn_tool_output_bytes=1,
        ),
        proposal_run=run,
    )
    usage = json.loads(
        (run.root / "calls/summary/000/usage.json").read_text(encoding="utf-8")
    )
    assert usage["response"]["cached_input_fraction"] == pytest.approx(80 / 101)
    assert usage["response"]["completed_tool_calls"] == 1
    assert {warning["metric"] for warning in usage["warnings"]} == {
        "max_tool_calls",
        "max_tool_output_bytes",
        "max_cumulative_input_tokens",
        "max_output_tokens",
    }


def test_evaluation_rejects_nonisolating_backend_and_tampered_seal(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="seal-integrity-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_summary_response(context), _proposal_response(context)])
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(max_repairs=0),
    )
    sandbox = SubprocessSandboxBackend()
    sealed = validate_and_seal_proposals(batch, context, sandbox)
    config = EvaluationConfig(episodes=1, num_envs=1, horizon=1, baselines=())
    with pytest.raises(ValueError, match="isolating sandbox"):
        evaluate_sealed_proposals(run, [sealed[0].candidate_id], config, sandbox)

    seal_path = sealed[0].root / "seal.json"
    seal_value = json.loads(seal_path.read_text(encoding="utf-8"))
    seal_value["summary_digest"] = "sha256:" + "f" * 64
    seal_path.chmod(0o644)
    seal_path.write_text(json.dumps(seal_value), encoding="utf-8")
    with pytest.raises(ValueError, match="seal digest"):
        evaluate_sealed_proposals(
            run,
            [sealed[0].candidate_id],
            config,
            sandbox,
            allow_nonisolated=True,
        )


def test_validation_transport_failure_is_not_sent_to_repair_model(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="validation-transport-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_summary_response(context), _proposal_response(context)])
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(max_repairs=1),
    )

    class FailingSandbox:
        isolation = True
        name = "failing"

        def launch(self, spec, *, stdin=None):
            raise RuntimeError("sandbox unavailable")

    sealed = validate_and_seal_proposals(batch, context, FailingSandbox())
    assert sealed[0].status == "invalid_exhausted"
    assert [query.stage for query in backend.queries] == ["summary", "proposal"]
    evidence = json.loads(
        (sealed[0].root / "validations/attempt-000/evidence_error.json").read_text(
            encoding="utf-8"
        )
    )
    assert evidence["status"] == "sandbox_launch_failed"


def test_worker_request_rejects_validation_evaluation_smuggling():
    from biomarl.train.symbolic_proposals.protocol import SymbolicWorkerRequestV1

    with pytest.raises(ValueError, match="validate requests require only"):
        SymbolicWorkerRequestV1.from_dict(
            {
                "schema_version": 1,
                "request_id": "request",
                "operation": "validate",
                "candidate": {
                    "candidate_id": "000",
                    "kind": "generated",
                    "policy": "/inputs/candidate/policy.py",
                    "policy_digest": "sha256:" + "0" * 64,
                    "context_digest": "sha256:" + "1" * 64,
                },
                "validation": {
                    "runtime_policy_interface": "/inputs/interface.json",
                    "interface_digest": "sha256:" + "2" * 64,
                    "expected_framework_digest": "sha256:" + "3" * 64,
                    "expected_environment_id": "env-test",
                },
                "evaluation": {
                    "evaluation_id": "smuggled",
                    "episodes": 1,
                    "num_envs": 1,
                    "horizon": 1,
                    "discount": 1.0,
                    "reward_schedule_step": 0,
                    "reset_seeds": [0],
                    "policy_seeds": [1],
                    "primary_score": {"stream": "global", "reducer": "episode_sum"},
                },
                "outputs": {
                    "result": "/outputs/result.json",
                    "events": "/outputs/events.jsonl",
                    "artifacts": "/outputs/artifacts",
                },
            }
        )


def test_codex_exec_backend_uses_ephemeral_schema_jsonl_and_stdin(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="codex-shape")
    build_task_context(binding, proposal_run=run)

    class RecordingSandbox:
        isolation = True
        name = "recording"

        def __init__(self):
            self.spec = None
            self.stdin = None
            self.workspace_observation = None

        def launch(self, spec, *, stdin=None):
            self.spec = spec
            self.stdin = stdin
            workspace_mounts = [
                mount for mount in spec.mounts if mount.role == "proposal_workspace"
            ]
            if workspace_mounts:
                workspace = Path(workspace_mounts[0].source)
                self.workspace_observation = {
                    "framework": (workspace / "framework/biomarl/__init__.py").is_file(),
                    "task": (workspace / "task/task.yaml").is_file(),
                    "variant": (
                        workspace
                        / f"task/variants/{binding.variant_id}/resolved_runner.yaml"
                    ).is_file(),
                    "source": workspace,
                    "mode": workspace_mounts[0].mode,
                }
            content = _summary_response(build_task_context(binding))
            stdout = "\n".join(
                [
                    json.dumps({"type": "thread.started", "thread_id": "thread-1"}),
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "type": "agent_message",
                                "text": json.dumps(content),
                            },
                        }
                    ),
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {"input_tokens": 10, "output_tokens": 20},
                        }
                    ),
                ]
            )
            return SandboxProcessResult(
                backend="recording",
                backend_version="1",
                isolation=True,
                started_at="2026-01-01T00:00:00+00:00",
                finished_at="2026-01-01T00:00:01+00:00",
                elapsed_seconds=1.0,
                exit_code=0,
                terminating_signal=None,
                classification="completed",
                stdout=stdout,
                stderr="",
            )

    sandbox = RecordingSandbox()
    backend = CodexExecBackend(
        proposal_run=run,
        sandbox_backend=sandbox,
        secret_refs=("CODEX_API_KEY",),
    )
    call_directory = run.root / "calls" / "backend-shape"
    response = backend.complete(
        ProposalQuery(
            stage="summary",
            prompt="Summarize without running BioMARL.",
            response_schema=SUMMARY_RESPONSE_SCHEMA,
            model="frontier-test",
            reasoning_effort="high",
            timeout_seconds=30,
            artifact_directory=str(call_directory),
        )
    )
    assert response.request_id == "thread-1"
    assert response.usage == {"input_tokens": 10, "output_tokens": 20}
    assert sandbox.stdin == b"Summarize without running BioMARL."
    assert sandbox.spec.profile == "proposal_codex"
    assert sandbox.spec.network == "provider-only"
    assert "--ephemeral" in sandbox.spec.argv
    assert "--json" in sandbox.spec.argv
    assert "--skip-git-repo-check" in sandbox.spec.argv
    assert "--output-schema" in sandbox.spec.argv
    assert sandbox.spec.argv[-1] == "-"
    assert all("evaluations" not in mount.source for mount in sandbox.spec.mounts)
    without_codex_sandbox = replace(
        sandbox.spec,
        argv=tuple(
            item
            for index, item in enumerate(sandbox.spec.argv)
            if index not in {
                sandbox.spec.argv.index("--sandbox"),
                sandbox.spec.argv.index("--sandbox") + 1,
            }
        ),
    )
    with pytest.raises(ValueError, match="requires exactly one --sandbox"):
        validate_launch_spec(without_codex_sandbox, proposal_run_root=run.root)

    prior_results = run.root / "rounds/round-001/prior_results"
    prior_results.mkdir(parents=True)
    (prior_results / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "files": []}), encoding="utf-8"
    )
    prior_digest = digest_path(prior_results)
    backend.complete(
        ProposalQuery(
            stage="proposal",
            prompt="Programmatically inspect prior trajectories.",
            response_schema=SUMMARY_RESPONSE_SCHEMA,
            candidate_id="round-001-candidate-000",
            artifact_directory=str(
                run.root
                / "candidates/round-001-candidate-000/calls/proposal-000"
            ),
            prior_results_artifact="rounds/round-001/prior_results",
            prior_results_digest=prior_digest,
        )
    )
    prior_mounts = [
        mount for mount in sandbox.spec.mounts if mount.role == "prior_results"
    ]
    assert len(prior_mounts) == 1
    assert prior_mounts[0].target == "/prior-results"
    assert prior_mounts[0].digest == prior_digest
    assert sandbox.spec.profile == "proposal_codex_analysis"

    workspace_call = run.root / "calls" / "workspace-shape"
    backend.complete(
        ProposalQuery(
            stage="proposal_workspace",
            prompt="Inspect the copied framework and task.",
            response_schema=SUMMARY_RESPONSE_SCHEMA,
            artifact_directory=str(workspace_call),
            workspace_access="full_copy",
        )
    )
    assert sandbox.spec.profile == "proposal_codex_workspace"
    assert sandbox.spec.working_directory == "/proposal-workspace/framework"
    sandbox_index = sandbox.spec.argv.index("--sandbox")
    assert sandbox.spec.argv[sandbox_index + 1] == "workspace-write"
    assert sandbox.workspace_observation["framework"] is True
    assert sandbox.workspace_observation["task"] is True
    assert sandbox.workspace_observation["variant"] is True
    assert sandbox.workspace_observation["mode"] == "rw"
    assert sandbox.workspace_observation["source"] != binding.framework_root
    assert sandbox.workspace_observation["source"] != binding.task_root
    assert not (workspace_call / "workspace").exists()
    workspace_manifest = json.loads(
        (workspace_call / "inputs/workspace-manifest.json").read_text(encoding="utf-8")
    )
    assert workspace_manifest["mode"] == "full_copy"
    excluded = workspace_manifest["excluded_or_symlinked_paths"]
    assert (".venv" in excluded) == (binding.framework_root / ".venv").exists()
    assert "configs" in excluded
    assert (workspace_call / "workspace-lifecycle.json").is_file()


def test_local_process_backend_keeps_codex_sandbox_and_scopes_secrets(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="local-process-codex")
    build_task_context(binding, proposal_run=run)
    fake_executable = tmp_path / "fake-codex"
    fake_executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, subprocess, sys\n"
        "shell = shutil.which('zsh') or shutil.which('sh')\n"
        "content = {\n"
        "    'secret_present': os.environ.get('CODEX_API_KEY') == 'local-test-secret',\n"
        "    'home_exists': os.path.isdir(os.environ['HOME']),\n"
        "    'home_is_scratch': 'biomarl-symbolic-local-' in os.environ['HOME'],\n"
        "    'cwd_is_scratch': 'biomarl-symbolic-local-' in os.getcwd(),\n"
        "    'framework_source_exists': os.path.isfile('framework/biomarl/envs/adapter/marl_env.py'),\n"
        "    'task_source_exists': os.path.isfile('task/task.yaml'),\n"
        "    'repository_instructions_present': os.path.isfile('AGENTS.md'),\n"
        "    'copied_framework_root': os.path.isfile('biomarl/__init__.py'),\n"
        "    'copied_task_exists': os.path.isfile('../task/task.yaml'),\n"
        "    'prior_results_manifest_exists': os.path.isfile('../prior-results/manifest.json'),\n"
        "    'analysis_python_is_shim': subprocess.run([\n"
        "        shell, '-lc', 'command -v python3'\n"
        "    ], capture_output=True, text=True).stdout.strip().endswith(\n"
        "        '/analysis-bin/python3'\n"
        "    ) if os.path.isfile('../prior-results/manifest.json') else False,\n"
        "    'trajectory_loader_imports': subprocess.run([\n"
        "        shell, '-lc',\n"
        "        \"python3 -c 'from biomarl.utils.trajectory import load_trajectory'\"\n"
        "    ], capture_output=True).returncode == 0\n"
        "    if os.path.isfile('../prior-results/manifest.json') else False,\n"
        "    'prompt': sys.stdin.read(),\n"
        "}\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'local-thread'}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {\n"
        "    'type': 'agent_message', 'text': json.dumps(content)}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {}}))\n",
        encoding="utf-8",
    )
    fake_executable.chmod(0o755)
    local = LocalProcessBackend(
        executable_map={
            "/runtime/bin/codex": str(fake_executable),
            "/runtime/bin/python": str(fake_executable),
        },
        secrets={"CODEX_API_KEY": "local-test-secret"},
    )
    backend = CodexExecBackend(proposal_run=run, sandbox_backend=local)
    call_directory = run.root / "calls" / "local-process-shape"
    response = backend.complete(
        ProposalQuery(
            stage="local_process",
            prompt="local process prompt",
            response_schema={"type": "object"},
            artifact_directory=str(call_directory),
        )
    )
    assert response.content == {
        "secret_present": True,
        "home_exists": True,
        "home_is_scratch": True,
        "cwd_is_scratch": True,
        "framework_source_exists": True,
        "task_source_exists": True,
        "repository_instructions_present": False,
        "copied_framework_root": False,
        "copied_task_exists": False,
        "prior_results_manifest_exists": False,
        "analysis_python_is_shim": False,
        "trajectory_loader_imports": False,
        "prompt": "local process prompt",
    }
    launch_text = (call_directory / "launch.json").read_text(encoding="utf-8")
    launch = json.loads(launch_text)
    assert launch["process"]["backend"] == "local-process"
    assert launch["process"]["isolation"] is False
    assert launch["process"]["stdout"]["artifact"] == "events.jsonl"
    assert isinstance(launch["process"]["stdout"]["digest"], str)
    assert launch["spec"]["working_directory"] == "/proposal-source"
    assert [mount["role"] for mount in launch["spec"]["mounts"]].count(
        "proposal_source"
    ) == 1
    codex_argv = launch["spec"]["argv"]
    sandbox_index = codex_argv.index("--sandbox")
    assert codex_argv[sandbox_index + 1] == "read-only"
    assert "--dangerously-bypass-approvals-and-sandbox" not in codex_argv
    assert "--skip-git-repo-check" in codex_argv
    assert "local-test-secret" not in launch_text

    prior_results = run.root / "rounds/round-001/prior_results"
    prior_results.mkdir(parents=True)
    (prior_results / "manifest.json").write_text(
        json.dumps({"schema_version": 1, "files": []}), encoding="utf-8"
    )
    prior_response = backend.complete(
        ProposalQuery(
            stage="proposal",
            prompt="inspect prior results",
            response_schema={"type": "object"},
            candidate_id="round-001-candidate-000",
            artifact_directory=str(
                run.root
                / "candidates/round-001-candidate-000/calls/proposal-000"
            ),
            prior_results_artifact="rounds/round-001/prior_results",
            prior_results_digest=digest_path(prior_results),
        )
    )
    assert prior_response.content["prior_results_manifest_exists"] is True
    assert prior_response.content["analysis_python_is_shim"] is True
    assert prior_response.content["trajectory_loader_imports"] is True
    assert prior_response.content["repository_instructions_present"] is False

    workspace_directory = run.root / "calls" / "local-workspace"
    workspace_response = backend.complete(
        ProposalQuery(
            stage="proposal_workspace",
            prompt="inspect copied workspace",
            response_schema={"type": "object"},
            artifact_directory=str(workspace_directory),
            workspace_access="full_copy",
        )
    )
    assert workspace_response.content["copied_framework_root"] is True
    assert workspace_response.content["copied_task_exists"] is True
    assert workspace_response.content["repository_instructions_present"] == (binding.framework_root / "AGENTS.md").is_file()
    workspace_launch = json.loads(
        (workspace_directory / "launch.json").read_text(encoding="utf-8")
    )
    assert workspace_launch["spec"]["profile"] == "proposal_codex_workspace"
    workspace_argv = workspace_launch["spec"]["argv"]
    assert workspace_argv[workspace_argv.index("--sandbox") + 1] == "workspace-write"

    worker_inputs = run.root / "local-process-worker-inputs"
    worker_inputs.mkdir()
    request = worker_inputs / "request.json"
    candidate = worker_inputs / "policy.py"
    interface = worker_inputs / "interface.json"
    request.write_text("{}\n", encoding="utf-8")
    candidate.write_text("# local process test\n", encoding="utf-8")
    interface.write_text("{}\n", encoding="utf-8")
    output = run.root / "local-process-worker-output"
    output.mkdir()
    worker_spec = SandboxLaunchSpecV1(
        launch_id="local-process-worker",
        profile="policy_validate",
        argv=(
            "/runtime/bin/python",
            "-m",
            "biomarl.train.symbolic_proposals.worker",
            "--request",
            "/inputs/worker_request.json",
        ),
        working_directory="/outputs",
        mounts=(
            SandboxMount(
                "worker_request",
                str(request),
                "/inputs/worker_request.json",
                "ro",
                digest_path(request),
            ),
            SandboxMount(
                "candidate_source",
                str(candidate),
                "/inputs/candidate/policy.py",
                "ro",
                digest_path(candidate),
            ),
            SandboxMount(
                "policy_interface",
                str(interface),
                "/inputs/runtime_policy_interface.json",
                "ro",
                digest_path(interface),
            ),
            SandboxMount("result_staging", str(output), "/outputs", "rw"),
        ),
        environment=SandboxEnvironment(
            set={
                "HOME": "/scratch/home",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
            }
        ),
        network="none",
    )
    validate_launch_spec(worker_spec, proposal_run_root=run.root)
    worker_process = local.launch(worker_spec)
    worker_events = [json.loads(line) for line in worker_process.stdout.splitlines()]
    worker_content = json.loads(worker_events[1]["item"]["text"])
    assert worker_content["secret_present"] is False
    assert worker_content["home_exists"] is True
    assert worker_content["home_is_scratch"] is True


def test_structural_repair_uses_only_validation_diagnostics(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="repair-proposal")
    context = build_task_context(binding, proposal_run=run)
    invalid = _proposal_response(context)
    invalid["policy_source"] = (
        "import jax.numpy as jnp\n"
        f"TASK_CONTEXT_DIGEST = {context.context_digest!r}\n"
        "def policy_A(obs, tf):\n"
        "    return {'not_a_configured_head': jnp.zeros((1,))}\n"
        "POLICIES = {'A': policy_A}\n"
    )
    backend = FakeProposalBackend(
        [_summary_response(context), invalid, _proposal_response(context)]
    )
    summary = summarize_task(
        context,
        backend,
        SummaryConfig(max_followups=0),
        proposal_run=run,
    )
    batch = propose_symbolic_policies(
        context,
        summary,
        backend,
        ProposalConfig(candidate_count=1, max_repairs=1),
    )
    sealed = validate_and_seal_proposals(
        batch,
        context,
        SubprocessSandboxBackend(),
        ValidationConfig(probe_batch_sizes=(1,), timeout_seconds=120),
    )
    assert sealed[0].status == "sealed_valid"
    assert sealed[0].seal["attempt"] == 1
    assert (sealed[0].root / "source_attempts/attempt-000.py").is_file()
    assert (sealed[0].root / "source_attempts/attempt-001.py").is_file()
    repair_query = backend.queries[-1]
    assert repair_query.stage == "repair"
    assert "unknown action heads" in repair_query.prompt
    forbidden = ("trajectory", "primary_return", "episode_records", "comparison.json")
    # The policy prompt mentions that trajectories/evaluation are prohibited,
    # but no concrete result artifact or score is present.
    assert all(item not in repair_query.prompt for item in forbidden[1:])


@pytest.mark.parametrize("retention", ["none", "full"])
def test_evaluator_uses_task_horizon_and_preserves_individual_hook_updates(tmp_path, monkeypatch, retention):
    from biomarl.train.symbolic_proposals import evaluate as evaluator

    binding = _task_variant(tmp_path)

    def build_hook(*args, **kwargs):
        def hook(types, global_buffer, final_state):
            cells = types["A"]
            # A task hook may use the same scientific fields as trainer hooks.
            assert cells.obs.shape[:3] == cells.alive.shape
            assert cells.actions.shape[:3] == cells.alive.shape
            assert cells.critic_extras.shape[:3] == cells.alive.shape
            assert cells.life_id.shape == cells.alive.shape
            assert cells.alive_last.shape == cells.alive.shape[1:]
            assert global_buffer.done_env.shape == global_buffer.rewards.shape
            rewards = jnp.full_like(cells.rewards, 7)
            types = dict(types, A=cells.replace(rewards=rewards))
            return types, global_buffer.replace(
                rewards=jnp.ones_like(global_buffer.rewards) * 3,
                reward_terms=jnp.ones_like(global_buffer.reward_terms) * 3,
                episode_diagnostics={"terminal_outcome": jnp.asarray([0.25, jnp.nan])},
            )
        return hook

    monkeypatch.setattr(evaluator, "build_episode_reward_fn", build_hook)
    result = evaluator.evaluate_policy_in_process(
        resolved_runner=binding.resolved_runner, task_root=binding.task_root,
        policy_path=None, candidate_kind="noop", candidate_id="baseline-noop",
        context_digest="test", config=EvaluationConfig(
            episodes=3, num_envs=2, primary_stream="type:A", baselines=(),
            retain_trajectories=retention), artifact_directory=tmp_path / "evaluation",
    )
    assert result["evaluation_config"]["horizon"] == 4
    # Four slots, four steps: keep original raw sums and separately expose
    # the trainer's alive-cell-time mean (two slots are alive).
    assert result["primary_returns"] == pytest.approx([112] * 3)
    assert result["training_reward_means"]["per_type"]["A"] == pytest.approx([7] * 3)
    assert result["training_reward_means"]["global"] == pytest.approx([3] * 3)
    diagnostic = result["episode_diagnostics"]["terminal_outcome"]
    assert diagnostic["values"] == [0.25, None, 0.25]
    assert diagnostic["statistics"]["count"] == 2
    assert diagnostic["statistics"]["mean"] == 0.25
    assert diagnostic["missing_count"] == 1


def test_shaping_term_exclusion_changes_selection_only(tmp_path):
    from biomarl.train.symbolic_proposals.evaluate import evaluate_policy_in_process
    binding = _task_variant(tmp_path)
    result = evaluate_policy_in_process(
        resolved_runner=binding.resolved_runner, task_root=binding.task_root,
        policy_path=None, candidate_kind="noop", candidate_id="baseline-noop",
        context_digest="test", config=EvaluationConfig(
            episodes=1, num_envs=1, horizon=2, baselines=(),
            excluded_reward_terms=("proliferation",), retain_trajectories="none"),
        artifact_directory=tmp_path / "evaluation",
    )
    assert result["primary_returns"] == pytest.approx([0])
    assert result["global_returns"] == result["global_term_returns"]["proliferation"]
    assert result["selection_excluded_reward_terms"] == ["proliferation"]


def test_incumbent_feedback_survives_a_worse_latest_round():
    from biomarl.train.symbolic_proposals.refinement import _selected_feedback_records
    records = [
        {"round_id": f"round-{i}", "evaluation_id": f"eval-{i}", "policies": [
            {"candidate_id": f"candidate-{i}", "evaluation_result": {"primary_statistics": {"mean": score}}}
        ]} for i, score in enumerate((10, 3, 5))
    ]
    selected = _selected_feedback_records(records, scope="incumbent_and_latest")
    assert [record["round_id"] for record in selected] == ["round-0", "round-2"]


def test_refinement_resume_reuses_completed_calls_and_holds_out_final_scores(tmp_path, monkeypatch):
    from biomarl.train.symbolic_proposals import refinement
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="resume-loop")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_proposal_response(context), _proposal_response(context)])
    config = RefinementLoopConfig(
        rounds=2, heldout_episodes=2,
        proposal=ProposalConfig(prompt_shape="direct_from_context", max_repairs=0),
        validation=ValidationConfig(probe_batch_sizes=(1,)),
        evaluation=EvaluationConfig(episodes=1, num_envs=1, horizon=1, baselines=(), retain_trajectories="none"),
    )
    original = refinement.evaluate_sealed_proposals
    calls = []
    def fail_once(*args, **kwargs):
        calls.append(args[2].evaluation_id)
        if len(calls) == 1:
            raise RuntimeError("interrupted after model call and validation")
        return original(*args, **kwargs)
    monkeypatch.setattr(refinement, "evaluate_sealed_proposals", fail_once)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_symbolic_policy_refinement_loop(context, backend, LocalProcessBackend(), config,
            proposal_run=run, allow_nonisolated=True)
    loop = run_symbolic_policy_refinement_loop(context, backend, LocalProcessBackend(), config,
        proposal_run=run, allow_nonisolated=True, resume=True)
    assert len(backend.queries) == 2
    assert loop.heldout_evaluation is not None
    assert set(loop.heldout_evaluation.comparison["paired_reset_seeds"]).isdisjoint({0})
    assert "final-heldout" not in backend.queries[-1].prompt
    again = run_symbolic_policy_refinement_loop(context, backend, LocalProcessBackend(), config,
        proposal_run=run, allow_nonisolated=True, resume=True)
    assert len(backend.queries) == 2
    assert again.best_candidate == loop.best_candidate


def test_process_capture_stops_at_output_limit_and_timeout(tmp_path):
    import os
    from biomarl.train.symbolic_proposals.sandbox import _run_process
    common = dict(cwd=str(tmp_path), environment=dict(os.environ), stdin=None,
        stdout_limit=1024, stderr_limit=1024, backend="test", backend_version=None, isolation=False)
    output = _run_process([sys.executable, "-c", "import os; os.write(1, b'x' * 1000000)"], timeout=10, **common)
    assert output.classification == "resource_exhausted"
    assert output.stdout_truncated
    assert len(output.stdout) == 1024
    timeout = _run_process([sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.1, **common)
    assert timeout.classification == "timed_out"
    assert timeout.elapsed_seconds < 5


def test_source_snapshot_excludes_results_alternate_envs_and_history(tmp_path):
    from biomarl.train.symbolic_proposals.backends import _stage_full_workspace
    binding = _task_variant(tmp_path)
    source = tmp_path / "framework"
    for relative in ("biomarl/module.py", "tests/test_module.py", "docs/guide.md",
                     "docs/plans/results.md", "outputs/private.json", "notebook.md",
                     ".venv-alt/bin/python", ".codex/settings.json", "AGENTS.md"):
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative)
    (source / "biomarl/linked.py").symlink_to(source / "notebook.md")
    run = create_proposal_run(binding, proposal_run_id="clean-source")
    run = replace(run, binding=replace(binding, framework_root=source))
    call = run.root / "test-call"
    inputs = call / "inputs"
    inputs.mkdir(parents=True)
    staged = _stage_full_workspace(run, call, inputs)
    inventory = json.loads((inputs / "workspace-manifest.json").read_text())
    assert {record["path"] for record in inventory["framework_files"]} == {
        "biomarl/module.py", "tests/test_module.py", "docs/guide.md", "AGENTS.md"
    }
    assert (source / "outputs/private.json").read_text() == "outputs/private.json"
    assert not (staged / "framework/biomarl/linked.py").exists()


def test_partial_proposal_batch_replays_cached_first_call(tmp_path):
    binding = _task_variant(tmp_path)
    run = create_proposal_run(binding, proposal_run_id="partial-proposal")
    context = build_task_context(binding, proposal_run=run)
    backend = FakeProposalBackend([_proposal_response(context)])
    config = ProposalConfig(prompt_shape="direct_from_context", candidate_count=2)
    with pytest.raises(Exception):
        propose_symbolic_policies(context, backend=backend, config=config, proposal_run=run)
    first_response = run.candidate_root("000") / "calls/proposal-000/response.json"
    assert first_response.is_file()
    response_digest = digest_path(first_response)
    resumed_backend = FakeProposalBackend([_proposal_response(context)])
    batch = propose_symbolic_policies(context, backend=resumed_backend, config=config, proposal_run=run)
    assert len(batch.candidates) == 2
    assert len(resumed_backend.queries) == 1
    assert resumed_backend.queries[0].candidate_id == "001"
    assert digest_path(first_response) == response_digest
