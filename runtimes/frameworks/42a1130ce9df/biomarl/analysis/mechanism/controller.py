# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Small resumable controller: roles propose/judge; evaluators execute tests."""

from __future__ import annotations

import copy
import fcntl
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .contracts import (ASSESSMENT, CRITERIA, ROOT, SCHEMAS, condition_key, digest, implementation_identity, read_json,
                        rubric, unique, validate, validate_candidate,
                        validate_predictions, validate_test)
from .scoring import measure, score_candidate
from .diagnostic_contracts import (DiagnosticBudget, SCHEMAS as DIAGNOSTIC_SCHEMAS,
                                   validate_catalog, validate_plan, validate_result)


@dataclass(frozen=True)
class Budget:
    rounds: int = 4
    tests_per_suite: int = 12
    replicates: int = 2
    evaluations: int = 160  # candidate-test batches, including final evaluation
    role_calls: int = 40
    patience: int = 2
    min_improvement: float = 1.0
    min_samples: int = 8
    target_score: float | None = None
    stop_on_supported: bool = False

    def __post_init__(self):
        for name in ("rounds", "tests_per_suite", "replicates", "evaluations", "role_calls", "patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.min_samples) is not int or self.min_samples < 2 or not 0 <= self.min_improvement < 100:
            raise ValueError("Invalid sample count or improvement threshold")
        if self.target_score is not None and not 0 <= self.target_score <= 100:
            raise ValueError("target_score must be in [0,100]")
        if type(self.stop_on_supported) is not bool:
            raise ValueError("stop_on_supported must be boolean")


class BudgetExhausted(RuntimeError):
    pass


def write_once(path: Path, value: Any) -> None:
    """Atomic, append-only artifacts; reuse only identical existing content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable artifact changed: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


class MechanismLoop:
    """Roles implement ``run(request, directory) -> {output, audit}``.

    A file backend pauses at each role/evaluator request; command and Codex
    backends can run the same protocol automatically. No agent backend is passed
    to an evaluator. Only copied, explicit request contents enter role calls.
    """

    def __init__(self, root: str | Path, agents, evaluator):
        self.root = Path(root).resolve()
        self.agents, self.evaluator = agents, evaluator
        saved = read_json(self.root / "run.json")
        if saved["digest"] != digest(saved["contract"]):
            raise ValueError("Run contract digest mismatch")
        self.contract = saved["contract"]
        self.rubric = self.contract["rubric"]
        self.budget = Budget(**self.contract["budget"])
        self.diagnostic_budget = DiagnosticBudget(**self.contract.get("diagnostic_budget", {}))
        self._verify_records()

    @classmethod
    def create(cls, root: str | Path, *, reference_identity: str, context: dict,
               probes: dict, development_tests: list[dict], final_assessment: dict,
               agents, evaluator, budget: Budget | None = None,
               diagnostic_probes: dict | None = None,
               diagnostic_budget: DiagnosticBudget | None = None):
        budget = budget or Budget()
        diagnostic_budget = diagnostic_budget or DiagnosticBudget()
        diagnostic_probes = diagnostic_probes or {}
        if evaluator.describe().get("kind") == "codex":
            raise ValueError("A language-model backend cannot execute the evaluator role")
        if diagnostic_probes:
            validate_catalog(diagnostic_probes, probes)
        if not reference_identity or not context or not probes:
            raise ValueError("Reference identity, scientific context, and probes are required")
        validate(final_assessment, ASSESSMENT)
        tests = development_tests + final_assessment["tests"]
        unique(tests, "id")
        for test in tests:
            validate_test(test, probes)
        if not any(t["criterion"] == "fidelity" for t in development_tests):
            raise ValueError("Development requires a mandatory fidelity test")
        final = final_assessment["tests"]
        if not final or not any(t["criterion"] == "fidelity" for t in final):
            raise ValueError("Final evaluation requires fidelity coverage")
        if not any(t["predictive"] for t in final):
            raise ValueError("Final evaluation requires prospective predictions")
        if max(len(final), len(development_tests)) > budget.tests_per_suite:
            raise ValueError("Initial suites exceed the test budget")
        reserved = {t["family"] for t in final}
        if reserved & {t["family"] for t in development_tests}:
            raise ValueError("Final condition families must be held out from development")
        if {condition_key(t) for t in final} & {condition_key(t) for t in development_tests}:
            raise ValueError("Final conditions overlap development")
        if budget.evaluations < len(final) + len(development_tests) or budget.role_calls < 6:
            raise ValueError("Budget cannot cover an initial round and final evaluation")
        path = Path(root).resolve()
        if path.exists() and any(path.iterdir()):
            raise FileExistsError("Create a new run directory; use resume for an existing run")
        path.mkdir(parents=True, exist_ok=True)
        contract = {"version": 2, "reference_identity": reference_identity,
                    "implementation": implementation_identity(),
                    "context": context, "probes": probes, "development_tests": development_tests,
                    "final_assessment": final_assessment, "budget": asdict(budget),
                    "diagnostic_probes": diagnostic_probes,
                    "diagnostic_budget": asdict(diagnostic_budget),
                    "diagnostic_guidance": (ROOT / "diagnostics_README.md").read_text(),
                    "rubric": rubric(), "rubric_text": (ROOT / "rubric.md").read_text(),
                    "skills": {role: (ROOT / "skills" / f"mechanism-{role}" / "SKILL.md").read_text()
                               for role in ("explainer", "grader")},
                    "agents": agents.describe(), "evaluator": evaluator.describe()}
        write_once(path / "run.json", {"contract": contract, "digest": digest(contract)})
        return cls(path, agents, evaluator)

    def _verify_records(self):
        if self.contract.get("implementation") != implementation_identity():
            raise ValueError("Controller implementation changed; resume with the original code or create a new run")
        for path in sorted((self.root / "stages").glob("*/record.json")):
            record = read_json(path)
            request = read_json(path.parent / "request.json")
            result = read_json(path.parent / "result.json")
            if record != {"request_digest": digest(request), "result_digest": digest(result)}:
                raise ValueError(f"Stage artifact digest mismatch: {path.parent.name}")

    def _usage(self):
        role_calls = evaluations = 0
        for path in (self.root / "stages").glob("*/attempt-*.json"):
            attempt = read_json(path)
            role_calls += attempt["role_calls"]
            evaluations += attempt["evaluations"]
        return role_calls, evaluations

    def _diagnostic_usage(self):
        attempts = [read_json(p) for p in (self.root / "stages").glob("*/attempt-*.json")]
        return (sum(a.get("diagnostic_planning_calls", 0) for a in attempts),
                sum(a.get("diagnostic_requests", 0) for a in attempts))

    def _diagnostic_history(self, *, through_round=None):
        history = []
        for path in sorted((self.root / "stages").glob("round-*-diagnostic-*/record.json")):
            if through_round is not None and int(path.parent.name.split("-")[1]) > through_round:
                continue
            request = read_json(path.parent / "request.json")
            if request["mode"] == "diagnose":
                history.append({"query": request["input"]["query"],
                                "result": read_json(path.parent / "result.json")["output"]})
        return history

    def _call(self, key: str, mode: str, payload: dict, *, final: bool = False, validator=None):
        diagnostic = mode in DIAGNOSTIC_SCHEMAS
        evaluation = mode in {"evaluate", "diagnose"}
        if diagnostic and final:
            raise ValueError("Adaptive diagnostics are development-only")
        backend = self.evaluator if evaluation else self.agents
        if backend.describe() != self.contract["evaluator" if evaluation else "agents"]:
            raise ValueError("Backend identity changed; start a new run")
        stage = self.root / "stages" / key
        schema = (DIAGNOSTIC_SCHEMAS if diagnostic else SCHEMAS)[mode]
        request = {"version": 2, "mode": mode, "phase": "final" if final else "development",
                   "input": copy.deepcopy(payload), "response_schema": schema,
                   "probe_catalog": self.contract["probes"],
                   "reference_identity": self.contract["reference_identity"]}
        if not evaluation:
            role = "grader" if mode in {"assess", "judge", "diagnostic_plan"} else "explainer"
            request.update(rubric=self.rubric, rubric_text=self.contract["rubric_text"],
                           skill=self.contract["skills"][role],
                           access={"allowed": "Only this request and explicitly supplied context; synthetic calculations allowed.",
                                   "forbidden": "No environment rollout, target outcome lookup, other stages, final-store access, or evaluator invocation.",
                                   "enforcement": backend.describe().get("isolation", "local protocol boundary")})
            request["diagnostic_guidance"] = self.contract.get("diagnostic_guidance", "")
            if mode == "explain" and not final and self.contract["context"].get("policy_query_access"):
                request["access"]["allowed"] += (
                    " Neural-policy forward queries through the explicitly supplied policy_query_access "
                    "interface, only within its declared development domain; this does not authorize environmental rollouts.")
        write_once(stage / "request.json", request)
        if (stage / "record.json").exists():
            self._verify_records()
            output = read_json(stage / "result.json")["output"]
            if validator:
                validator(output)
            return output
        if (stage / "result.json").exists():
            # A crash between result publication and recording is recoverable.
            result = read_json(stage / "result.json")
            validate(result["output"], schema)
            if validator:
                validator(result["output"])
            write_once(stage / "record.json", {"request_digest": digest(request), "result_digest": digest(result)})
            return result["output"]
        if diagnostic and (self.root / "selection.json").exists():
            raise ValueError("No new diagnostic calls after final selection")
        roles, evaluations = self._usage()
        cost = len(payload["tests"]) if mode == "evaluate" else 0
        role_cost = int(not evaluation and not diagnostic)
        reserve_eval = 0 if final else len(self.contract["final_assessment"]["tests"])
        reserve_roles = 0 if final else 2
        if roles + role_cost + reserve_roles > self.budget.role_calls or evaluations + cost + reserve_eval > self.budget.evaluations:
            raise BudgetExhausted("Budget exhausted; final evaluation reserve preserved")
        plans, queries = self._diagnostic_usage()
        if (plans + int(mode == "diagnostic_plan") > self.diagnostic_budget.planning_calls or
                queries + int(mode == "diagnose") > self.diagnostic_budget.requests):
            raise BudgetExhausted("Separate diagnostic budget exhausted")
        # File mode can publish a pending request without consuming a call.
        if hasattr(backend, "prepare"):
            backend.prepare(request, stage)
        number = len(list(stage.glob("attempt-*.json")))
        write_once(stage / f"attempt-{number:03d}.json", {
            "role_calls": role_cost, "evaluations": cost,
            "diagnostic_planning_calls": int(mode == "diagnostic_plan"),
            "diagnostic_requests": int(mode == "diagnose")})
        result = backend.run(request, stage)
        if set(result) != {"output", "audit"} or not isinstance(result["audit"], dict):
            raise ValueError("Backend must return output and audit")
        validate(result["output"], schema)
        if validator:
            validator(result["output"])
        write_once(stage / "result.json", result)
        write_once(stage / "record.json", {"request_digest": digest(request), "result_digest": digest(result)})
        return result["output"]

    def _diagnostics(self, index, feedback):
        if (self.root / "selection.json").exists():
            return  # Resume finalization from sealed development evidence only.
        catalog = self.contract.get("diagnostic_probes", {})
        if not catalog:
            return
        key = f"round-{index:03d}-diagnostic-plan"
        prior = self.root / "stages" / key / "request.json"
        if prior.exists():
            max_requests = read_json(prior)["input"]["max_requests"]
        else:
            plans, queries = self._diagnostic_usage()
            if plans >= self.diagnostic_budget.planning_calls:
                return
            max_requests = min(self.diagnostic_budget.requests_per_round,
                               self.diagnostic_budget.requests - queries)
        if max_requests < 1:
            return
        candidates = feedback[-1]["candidates"] if feedback else []
        check = lambda value: validate_plan(
            value, catalog=catalog, probes=self.contract["probes"],
            final_tests=self.contract["final_assessment"]["tests"], candidates=candidates,
            budget=self.diagnostic_budget, max_requests=max_requests)
        try:
            plan = self._call(key, "diagnostic_plan", {
                "context": self.contract["context"], "feedback": feedback,
                "candidates": candidates, "diagnostic_probes": catalog,
                "development_tests": self.contract["development_tests"],
                "development_diagnostics": self._diagnostic_history(through_round=index - 1),
                "max_requests": max_requests, "limits": asdict(self.diagnostic_budget)}, validator=check)
            for i, query in enumerate(plan["queries"]):
                self._call(f"round-{index:03d}-diagnostic-{i:03d}", "diagnose", {
                    "query": query, "context": self.contract["context"],
                    "candidates": [c for c in candidates if c["id"] in query["candidate_ids"]],
                    "diagnostic_probe": catalog[query["probe"]],
                    "limits": asdict(self.diagnostic_budget)},
                    validator=lambda result, q=query: validate_result(
                        result, query=q, reference_identity=self.contract["reference_identity"],
                        budget=self.diagnostic_budget))
        except BudgetExhausted:
            # Diagnostics cannot consume the retained-suite or final budgets.
            # Record a durable stopping reason, including partially completed plans.
            write_once(self.root / "diagnostics" / f"round-{index:03d}-budget.json",
                       {"status": "budget_exhausted", "usage": list(self._diagnostic_usage())})

    def _candidate(self, index, feedback):
        self._diagnostics(index, feedback)
        value = self._call(f"round-{index:03d}-explain", "explain",
                           {"context": self.contract["context"], "feedback": feedback,
                            "development_diagnostics": self._diagnostic_history(through_round=index)},
                           validator=validate_candidate)
        validate_candidate(value)
        identity = digest(value)
        directory = self.root / "candidates" / identity.removeprefix("sha256:")
        write_once(directory / "candidate.json", value)
        source = directory / "policy.py"
        if source.exists() and source.read_text() != value["policy_source"]:
            raise ValueError("Sealed policy source changed")
        source.write_text(value["policy_source"])
        return {"id": identity, "candidate": value}

    def _assessment(self, index, candidates, feedback, retained):
        prior = self.root / "stages" / f"round-{index:03d}-assess" / "request.json"
        if prior.exists():
            max_tests = read_json(prior)["input"]["max_tests"]
        else:
            _, spent = self._usage()
            available = self.budget.evaluations - spent - len(self.contract["final_assessment"]["tests"])
            max_tests = min(self.budget.tests_per_suite, available // len(candidates))
        if max_tests < len(retained):
            raise BudgetExhausted("Cannot measure the retained suite and preserve final reserve")

        def check(proposed):
            validate(proposed, ASSESSMENT)
            unique(proposed["tests"], "id")
            tests = dict(unique(retained, "id"))
            final = self.contract["final_assessment"]["tests"]
            for test in proposed["tests"]:
                validate_test(test, self.contract["probes"])
                if test["family"] in {t["family"] for t in final} or condition_key(test) in {condition_key(t) for t in final}:
                    raise ValueError("Assessment overlaps reserved final conditions/families")
                if test["id"] in tests and tests[test["id"]] != test:
                    raise ValueError("Cannot redefine an existing assessment test")
                tests[test["id"]] = test
            if len(tests) > max_tests:
                raise ValueError("Assessment exceeds test budget; retain discovered failure regimes")

        proposed = self._call(f"round-{index:03d}-assess", "assess",
                              {"context": self.contract["context"], "probes": self.contract["probes"],
                               "candidates": candidates, "feedback": feedback,
                               "development_diagnostics": self._diagnostic_history(through_round=index),
                               "retained_tests": retained, "max_tests": max_tests}, validator=check)
        tests = dict(unique(retained, "id"))
        for test in proposed["tests"]:
            tests[test["id"]] = test
        return {"tests": list(tests.values()), "scientific_rationale": proposed["scientific_rationale"]}

    def _evaluate(self, key, candidates, assessment, fresh, *, final=False):
        # Even when exposed through another metric/probe, diagnosed families
        # cannot earn fresh development prediction credit. Diagnostics themselves
        # never count as scored evidence or replace retained tests.
        diagnostic_history = self._diagnostic_history(through_round=None if final else int(key.split("-")[1]))
        diagnosed = {t["family"] for h in diagnostic_history
                     for t in h["query"]["tests"]}
        diagnosed_parameters = {digest(json.loads(t["parameters_json"])) for h in diagnostic_history
                                for t in h["query"]["tests"]}
        exposed = {condition_key(t) for t in assessment["tests"] if t["family"] in diagnosed or
                   digest(json.loads(t["parameters_json"])) in diagnosed_parameters}
        if final and exposed:
            raise ValueError("Final evaluation contaminated by development diagnostics")
        fresh = fresh - exposed
        cache = self.root / "evaluations" / f"{key}.json"
        identity = digest({"candidates": candidates, "assessment": assessment,
                           "fresh": sorted(fresh), "final": final})
        if cache.exists():
            saved = read_json(cache)
            if saved["request_digest"] != identity or saved["digest"] != digest(saved["reports"]):
                raise ValueError("Evaluation publication changed")
            return saved["reports"]
        tests = assessment["tests"]
        commitments = []
        for i, candidate in enumerate(candidates):
            value = self._call(f"{key}-predict-{i}", "predict",
                               {"context": self.contract["context"], "candidate": candidate,
                                "assessment": assessment}, final=final,
                               validator=lambda value: validate_predictions(value, tests))
            validate_predictions(value, tests)
            commitments.append(value)
        # BOTH candidates' predictions are committed before either sees outcomes.
        batches = [[] for _ in candidates]
        reports = []
        for replicate in range(1 if final else self.budget.replicates):
            reports = []
            for i, candidate in enumerate(candidates):
                def check_batch(batch):
                    if batch["execution"]["reference_identity"] != self.contract["reference_identity"]:
                        raise ValueError("Evaluator used the wrong neural/reference policy")
                    measure(tests, [*batches[i], batch], commitments[i], fresh, self.rubric,
                            min_samples=self.budget.min_samples)

                batch = self._call(f"{key}-measure-{replicate}-{i}", "evaluate",
                                   {"candidate": candidate, "tests": tests, "replicate": replicate,
                                    "context": self.contract["context"]}, final=final, validator=check_batch)
                batches[i].append(batch)
            for i, candidate in enumerate(candidates):
                measured = measure(tests, batches[i], commitments[i], fresh, self.rubric,
                                   min_samples=self.budget.min_samples)
                if measured["admissible"]:
                    judgment = self._call(f"{key}-judge-{replicate}-{i}", "judge",
                                          {"context": self.contract["context"], "candidate": candidate,
                                           "assessment": assessment, "predictions": commitments[i],
                                           "development_diagnostics": diagnostic_history,
                                           "measurements": measured}, final=final,
                                          validator=lambda value: score_candidate(measured, value, self.rubric))
                else:
                    judgment = {"criteria": [{"criterion": name, "status": "untested", "level": 0,
                                              "evidence": [], "reason": "Admissibility failed before scientific grading.",
                                              "uncertainty": "Scientific claims were not evaluated.",
                                              "would_change_assessment": "Correct the reported interface/information violations."}
                                             for name in CRITERIA],
                                "scientific_defects": measured["admissibility_reasons"], "suggested_next_tests": []}
                score = score_candidate(measured, judgment, self.rubric)
                reports.append({"candidate_id": candidate["id"], "score": score,
                                "measurements": measured, "observations": batches[i],
                                "predictions": commitments[i]})
            if len(reports) < 2:
                break
            incumbent, challenger = [r["score"] for r in reports]
            uncertain_gain = challenger["score"] > incumbent["score"] + self.budget.min_improvement and not (
                challenger["measurement_interval"][0] > incumbent["measurement_interval"][1] + self.budget.min_improvement)
            if not uncertain_gain:
                break
            roles, evaluations = self._usage()
            if roles + 2 + 2 > self.budget.role_calls or evaluations + 2 * len(tests) + len(self.contract["final_assessment"]["tests"]) > self.budget.evaluations:
                break  # Keep incumbent on unresolved measurement uncertainty.
        write_once(cache, {"request_digest": identity, "reports": reports, "digest": digest(reports)})
        return reports

    def run(self):
        """Resume completed stages without repeating role calls or measurements."""
        with (self.root / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("Another controller is operating this run") from exc
            self._verify_records()
            return self._run_locked()

    def _run_locked(self):
        incumbent, feedback, stale = None, [], 0
        retained = self.contract["development_tests"]
        seen = {condition_key(t) for t in retained}
        reason = "round_budget"
        for index in range(self.budget.rounds):
            try:
                challenger = self._candidate(index, feedback)
                candidates = [incumbent, challenger] if incumbent and incumbent["id"] != challenger["id"] else [challenger]
                assessment = self._assessment(index, candidates, feedback, retained)
                fresh = {condition_key(t) for t in assessment["tests"]} - seen
                reports = self._evaluate(f"round-{index:03d}", candidates, assessment, fresh)
            except BudgetExhausted:
                if incumbent is None:
                    raise
                reason = "evaluation_or_role_budget"
                break
            if incumbent is None:
                incumbent, stale = challenger, 0
                decision = "initial_candidate"
            elif len(candidates) == 1:
                stale += 1
                decision = "unchanged_candidate"
            else:
                old, new = [r["score"] for r in reports]
                gain = new["measurement_interval"][0] - old["measurement_interval"][1]
                # Admissibility is a gate, not something the weighted score trades.
                replace = new["status"] != "invalid" and (old["status"] == "invalid" or gain > self.budget.min_improvement)
                if replace:
                    incumbent, stale, decision = challenger, 0, "replace_incumbent"
                else:
                    stale += 1
                    decision = "retain_incumbent"
            feedback.append({"round": index, "assessment": assessment, "reports": reports,
                             "candidates": candidates, "selected": incumbent["id"], "decision": decision})
            write_once(self.root / "rounds" / f"{index:03d}.json", feedback[-1])
            retained = assessment["tests"]
            seen |= {condition_key(t) for t in retained}
            selected_score = next(r["score"] for r in reports if r["candidate_id"] == incumbent["id"])
            if selected_score["status"] == "supported_mechanism" and (
                self.budget.stop_on_supported or (self.budget.target_score is not None
                    and selected_score["measurement_interval"][0] >= self.budget.target_score)
            ):
                reason = "evidence_target"
                break
            if stale >= self.budget.patience:
                reason = "no_meaningful_improvement"
                break
        if incumbent is None:
            raise ValueError("No candidate was evaluated")
        # Selection is durable BEFORE final challenges are sent to any role.
        selection = {"candidate": incumbent, "reason": reason, "development_rounds": len(feedback)}
        write_once(self.root / "selection.json", selection)
        final = self.contract["final_assessment"]
        if seen & {condition_key(t) for t in final["tests"]}:
            raise ValueError("Final evaluation is contaminated by development conditions")
        final_reports = self._evaluate("final", [incumbent], final,
                                       {condition_key(t) for t in final["tests"]}, final=True)
        result = {"selection": selection, "final": final_reports[0],
                  "usage": dict(zip(("role_calls", "evaluation_batches"), self._usage())),
                  "diagnostic_usage": dict(zip(("planning_calls", "requests"), self._diagnostic_usage())),
                  "development_diagnostics": self._diagnostic_history(),
                  "limitations": ["Local request separation is not an OS confidentiality boundary.",
                                  "Weights are provisional; human calibration remains necessary.",
                                  "Measurement intervals exclude grader uncertainty."],
                  "status": "complete"}
        write_once(self.root / "result.json", result)
        return result
