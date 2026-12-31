# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Bounded development experiments, separate from the scored test suite."""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import (INTEGER, STRINGS, TEST, TEXT, arr, canonical, condition_key,
                        enum, obj, unique, validate, validate_test)

ESTIMANDS = ("frozen_policy_dependence", "abstraction_sufficiency", "task_necessity")
QUERY = obj(
    id=TEXT, probe=TEXT, tests=arr(TEST), parameters_json=TEXT,
    candidate_ids=STRINGS, estimand=enum(*ESTIMANDS),
    hypothesis=TEXT, alternatives=STRINGS, expected_discrimination=TEXT,
)
PLAN = obj(queries=arr(QUERY), rationale=TEXT)
RESULT = obj(
    query_id=TEXT, reference_identity=TEXT, status=enum("measured", "unsupported"),
    records=arr(obj(kind=enum("action_labels", "function_map", "channel_errors", "divergence",
                              "intervention_response", "support", "other"),
                    data_json=TEXT, provenance=TEXT)),
    support=obj(assessment=enum("supported", "poor_overlap", "not_assessed", "not_applicable"),
                method=TEXT, independent_units=INTEGER, limitations=STRINGS),
    execution=obj(checks=STRINGS, randomness=TEXT, limitations=STRINGS),
)
SCHEMAS = {"diagnostic_plan": PLAN, "diagnose": RESULT}


@dataclass(frozen=True)
class DiagnosticBudget:
    requests_per_round: int = 3
    requests: int = 12
    planning_calls: int = 4
    conditions_per_request: int = 4
    records_per_request: int = 256
    response_bytes: int = 262144

    def __post_init__(self):
        for key, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"Diagnostic {key} must be a positive integer")


def parameters(value, schema):
    """Strict existing schema subset, plus bounds for registered numeric queries."""
    validate(value, schema, "diagnostic parameters")


def validate_catalog(catalog, probes):
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("Diagnostics require a nonempty evaluator-owned catalog")
    for name, spec in catalog.items():
        if not name or set(spec) != {"description", "parameters_schema", "allowed_probes", "estimands"}:
            raise ValueError("Diagnostic catalog requires description, parameters_schema, allowed_probes, estimands")
        if not spec["description"] or spec["parameters_schema"].get("type") != "object":
            raise ValueError("Diagnostics need a description and object parameter schema")
        if not spec["allowed_probes"] or set(spec["allowed_probes"]) - set(probes):
            raise ValueError("Diagnostic conditions must use registered scored probes")
        if not spec["estimands"] or set(spec["estimands"]) - set(ESTIMANDS):
            raise ValueError("Unknown diagnostic estimand")


def validate_plan(plan, *, catalog, probes, final_tests, candidates, budget, max_requests):
    import json

    validate(plan, PLAN)
    unique(plan["queries"], "id")
    if len(plan["queries"]) > max_requests:
        raise ValueError("Diagnostic plan exceeds its separate request budget")
    candidate_ids = {c["id"] for c in candidates}
    reserved_families = {t["family"] for t in final_tests}
    reserved_conditions = {condition_key(t) for t in final_tests}
    reserved_parameters = {canonical(json.loads(t["parameters_json"])) for t in final_tests}
    for query in plan["queries"]:
        if not query["id"] or query["probe"] not in catalog:
            raise ValueError("Diagnostic query must name a registered probe")
        spec = catalog[query["probe"]]
        if query["estimand"] not in spec["estimands"]:
            raise ValueError("Diagnostic estimand is not supported by this probe")
        if not 1 <= len(query["tests"]) <= budget.conditions_per_request:
            raise ValueError("Diagnostic query must declare its bounded conditions, including controls")
        unique(query["tests"], "id")
        if len(set(query["candidate_ids"])) != len(query["candidate_ids"]) or set(query["candidate_ids"]) - candidate_ids:
            raise ValueError("Diagnostic query names an unavailable candidate")
        if not query["hypothesis"].strip() or not query["expected_discrimination"].strip():
            raise ValueError("Diagnostics require a hypothesis and discriminating purpose")
        for test in query["tests"]:
            validate_test(test, probes, scored=False)
            if test["probe"] not in spec["allowed_probes"]:
                raise ValueError("Diagnostic condition is not supported by this probe")
            if (test["family"] in reserved_families or condition_key(test) in reserved_conditions or
                    canonical(json.loads(test["parameters_json"])) in reserved_parameters):
                raise ValueError("Diagnostic query overlaps reserved final conditions/families")
        parsed = json.loads(query["parameters_json"])
        canonical(parsed)
        parameters(parsed, spec["parameters_schema"])


def validate_result(result, *, query, reference_identity, budget):
    import json

    validate(result, RESULT)
    if result["query_id"] != query["id"] or result["reference_identity"] != reference_identity:
        raise ValueError("Diagnostic query/reference identity mismatch")
    if len(canonical(result).encode()) > budget.response_bytes or len(result["records"]) > budget.records_per_request:
        raise ValueError("Diagnostic evidence exceeds record/byte budget")
    if not result["execution"]["checks"] or not result["execution"]["randomness"].strip():
        raise ValueError("Diagnostic evaluator must report checks and randomness coupling")
    if result["support"]["independent_units"] < 0 or not result["support"]["method"].strip():
        raise ValueError("Diagnostic support needs a method and nonnegative independent-unit count")
    if result["status"] == "unsupported":
        if result["records"] or not result["execution"]["limitations"]:
            raise ValueError("Unsupported diagnostics require a reason and no fabricated evidence")
    elif not result["records"]:
        raise ValueError("Measured diagnostics require evidence records")
    if result["support"]["assessment"] in {"poor_overlap", "not_assessed"} and not result["support"]["limitations"]:
        raise ValueError("Unestablished support requires explicit limitations")
    for record in result["records"]:
        data = json.loads(record["data_json"])
        if not isinstance(data, dict) or not record["provenance"].strip():
            raise ValueError("Diagnostic records require an object and state/data provenance")
        canonical(data)
