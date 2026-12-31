# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Portable role schemas and validation for the mechanism loop.

These schemas deliberately contain only the small JSON-Schema subset validated
below. They are also passed to structured-output agent backends.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
CRITERIA = ("fidelity", "mesoscopic", "dynamics", "scope", "prediction", "parsimony")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical(value).encode()).hexdigest()


def read_json(path: str | Path) -> Any:
    def reject(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(Path(path).read_text(), parse_constant=reject)


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def arr(items):
    return {"type": "array", "items": items}


def enum(*values):
    return {"type": "string", "enum": list(values)}


TEXT = {"type": "string"}
NUMBER = {"type": "number"}
INTEGER = {"type": "integer"}
BOOL = {"type": "boolean"}
STRINGS = arr(TEXT)

# Arbitrary task-specific parameters are serialized JSON, keeping schemas strict
# for model providers while leaving their semantics to the trusted evaluator.
TEST = obj(
    id=TEXT, family=TEXT, probe=TEXT, parameters_json=TEXT,
    criterion=enum(*CRITERIA), kind=enum("ordinary", "intervention", "discrimination", "omission", "ablation"),
    metric=enum("paired_mae", "mean_difference", "wasserstein", "bernoulli", "quantity"),
    tolerance=NUMBER, predictive=BOOL, baseline=NUMBER, novelty=INTEGER,
    rationale=TEXT,
)
ASSESSMENT = obj(tests=arr(TEST), scientific_rationale=TEXT)
MATHEMATICAL_MODEL = obj(
    id=TEXT, level=enum("policy", "interaction", "system"),
    variables=arr(obj(symbol=TEXT, definition=TEXT, units=TEXT)),
    equations=STRINGS,
    parameters=arr(obj(symbol=TEXT, value_or_estimator=TEXT, source=TEXT, uncertainty=TEXT)),
    domain=TEXT, approximations=STRINGS, policy_specific_content=TEXT,
    status=enum("proposed", "supported", "unresolved"), limitations=STRINGS,
)
MODEL_LINK = obj(
    lower_model=TEXT, upper_model=TEXT, state_mapping=TEXT, parameter_derivation=TEXT,
    closure_assumptions=STRINGS, validity_domain=TEXT, quantitative_check=TEXT,
    unresolved=STRINGS,
)
CROSS_LEVEL_PREDICTION = obj(
    id=TEXT, low_level_change=TEXT, model_path=STRINGS, derivation=TEXT,
    high_level_observable=TEXT, quantitative_prediction=TEXT, uncertainty=TEXT, falsifier=TEXT,
)
CANDIDATE = obj(
    title=TEXT, policy_source=TEXT, policy_contract=TEXT,
    strategy=TEXT, within_type=TEXT, across_type=TEXT, population_dynamics=TEXT,
    states=arr(obj(id=TEXT, definition=TEXT, transitions=TEXT)),
    claims=arr(obj(id=TEXT, statement=TEXT, implementation_refs=STRINGS,
                   environmental_process=TEXT, falsifier=TEXT)),
    stability=TEXT, scope=TEXT,
    omissions=arr(obj(detail=TEXT, justification=TEXT, proposed_test=TEXT)),
    stochasticity=TEXT, assumptions=STRINGS, limitations=STRINGS,
    discovery_predictions=STRINGS,
    mathematical_models=arr(MATHEMATICAL_MODEL), model_links=arr(MODEL_LINK),
    cross_level_predictions=arr(CROSS_LEVEL_PREDICTION),
)
PREDICTIONS = obj(predictions=arr(obj(test_id=TEXT, value=NUMBER, derivation=TEXT,
                                      assumptions=STRINGS, falsifier=TEXT)))
JUDGMENT = obj(
    criteria=arr(obj(criterion=enum(*CRITERIA),
                     status=enum("untested", "supported", "mixed", "contradicted"),
                     level=INTEGER, evidence=STRINGS, reason=TEXT,
                     uncertainty=TEXT, would_change_assessment=TEXT)),
    scientific_defects=STRINGS, suggested_next_tests=STRINGS,
)
MEASUREMENTS = obj(
    admissibility=obj(passed=BOOL, reasons=STRINGS, checks=STRINGS),
    observations=arr(obj(test_id=TEXT, reference=arr(NUMBER), symbolic=arr(NUMBER),
                         notes=TEXT)),
    execution=obj(evaluator=TEXT, reference_identity=TEXT, randomness=TEXT,
                  independent_unit=TEXT, limitations=STRINGS),
)
SCHEMAS = {"explain": CANDIDATE, "assess": ASSESSMENT, "predict": PREDICTIONS,
           "judge": JUDGMENT, "evaluate": MEASUREMENTS}


def validate(value: Any, schema: dict, location: str = "response") -> None:
    kind = schema["type"]
    valid = {
        "object": isinstance(value, dict), "array": isinstance(value, list),
        "string": isinstance(value, str), "boolean": type(value) is bool,
        "integer": type(value) is int,
        "number": type(value) in (int, float) and math.isfinite(value),
    }[kind]
    if not valid:
        raise ValueError(f"{location} must be {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{location}: unexpected value {value!r}")
    if kind in {"number", "integer"} and not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
        raise ValueError(f"{location}: outside registered bounds")
    if kind == "array" and len(value) > schema.get("maxItems", math.inf):
        raise ValueError(f"{location}: array exceeds registered bounds")
    if kind == "object":
        fields = schema["properties"]
        if set(value) != set(fields):
            raise ValueError(f"{location}: missing/unknown fields: {set(value) ^ set(fields)}")
        for key, child in fields.items():
            validate(value[key], child, f"{location}.{key}")
    elif kind == "array":
        for i, child in enumerate(value):
            validate(child, schema["items"], f"{location}[{i}]")


def unique(records: list[dict], key: str) -> dict:
    result = {record[key]: record for record in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate {key}")
    return result


def condition_key(test: dict) -> str:
    """Renaming a previously seen experiment does not make it prospective."""
    return digest({"probe": test["probe"], "parameters": json.loads(test["parameters_json"])})


def validate_test(test: dict, probes: dict, *, scored: bool = True) -> None:
    validate(test, TEST, "test")
    if not test["id"] or not test["family"] or test["probe"] not in probes:
        raise ValueError("Tests require an id, family, and registered probe")
    spec = probes[test["probe"]]
    parameters = json.loads(test["parameters_json"])
    if not isinstance(parameters, dict):
        raise ValueError("parameters_json must encode an object")
    canonical(parameters)
    if "parameters_schema" in spec:
        validate(parameters, spec["parameters_schema"], "test parameters")
    if test["metric"] != spec["metric"] or test["tolerance"] != spec["tolerance"]:
        raise ValueError("The grader cannot change a probe's metric or tolerance")
    if test["criterion"] not in spec["criteria"]:
        raise ValueError("Probe is not registered for this criterion")
    if spec.get("fidelity_role") not in {None, "consequential", "functional_only"}:
        raise ValueError("Unknown fidelity_role; declare consequential or functional_only")
    if scored and test["criterion"] == "fidelity" and spec.get("fidelity_role") == "functional_only":
        raise ValueError("Functional-only nuisance probes cannot gate consequential fidelity; use diagnostics")
    if spec.get("fidelity_role") == "consequential" and not spec.get("consequence_basis", "").strip():
        raise ValueError("Consequential probes require an implementation/evidence basis")
    if not 0 <= test["novelty"] <= 4 or test["tolerance"] <= 0:
        raise ValueError("Invalid novelty/tolerance")
    if test["predictive"] != (test["metric"] in {"bernoulli", "quantity"}):
        raise ValueError("Prediction tests use bernoulli or quantity metrics")
    if test["metric"] == "bernoulli" and not 0 <= test["baseline"] <= 1:
        raise ValueError("Bernoulli baseline must be a probability")


def validate_candidate(value: dict) -> None:
    validate(value, CANDIDATE)
    # Compile only; executing candidate code belongs exclusively to the evaluator.
    compile(value["policy_source"], "policy.py", "exec")
    for key in ("title", "policy_contract", "strategy", "within_type", "across_type",
                "population_dynamics", "stability", "scope", "stochasticity"):
        if not value[key].strip():
            raise ValueError(f"Candidate requires {key}; justify inapplicability explicitly")
    unique(value["states"], "id")
    unique(value["claims"], "id")
    if not value["claims"]:
        raise ValueError("Candidate must make at least one falsifiable causal claim")
    models = unique(value["mathematical_models"], "id")
    if {m["level"] for m in models.values()} != {"policy", "interaction", "system"}:
        raise ValueError("Describe policy, interaction, and system mathematical models; mark unresolved levels explicitly")
    for model in models.values():
        if not all(model[k].strip() for k in ("id", "domain", "policy_specific_content")):
            raise ValueError("Models require identity, domain, and policy-specific content")
        unique(model["variables"], "symbol")
        unique(model["parameters"], "symbol")
        if model["status"] == "unresolved":
            if not model["limitations"]:
                raise ValueError("Unresolved models must identify missing knowledge")
        elif not model["variables"] or not model["equations"] or not all(x.strip() for x in model["equations"]):
            raise ValueError("Proposed/supported models require defined variables and equations")
    ranks = {"policy": 0, "interaction": 1, "system": 2}
    edges = set()
    for link in value["model_links"]:
        lower, upper = link["lower_model"], link["upper_model"]
        if lower not in models or upper not in models or ranks[models[upper]["level"]] != ranks[models[lower]["level"]] + 1:
            raise ValueError("Model links must join adjacent policy-to-interaction-to-system levels")
        if (lower, upper) in edges:
            raise ValueError("Duplicate model link")
        edges.add((lower, upper))
        if not all(link[k].strip() for k in ("state_mapping", "parameter_derivation", "validity_domain", "quantitative_check")):
            raise ValueError("Model links need derivations/checks or explicit descriptions of unresolved links")
    if not any((a, b) in edges and (b, c) in edges for a in models for b in models for c in models):
        raise ValueError("Connect the policy, interaction, and system models, identifying any unresolved derivation")
    unique(value["cross_level_predictions"], "id")
    for prediction in value["cross_level_predictions"]:
        path = prediction["model_path"]
        if (len(path) != 3 or any(x not in models for x in path) or
                [models[x]["level"] for x in path] != ["policy", "interaction", "system"] or
                any(edge not in edges for edge in zip(path, path[1:]))):
            raise ValueError("Cross-level predictions must follow a declared policy/interactions/system derivation path")
        if not all(prediction[k].strip() for k in ("id", "low_level_change", "derivation", "high_level_observable",
                                                  "quantitative_prediction", "uncertainty", "falsifier")):
            raise ValueError("Cross-level predictions require quantitative propagation and a falsifier")


def validate_predictions(value: dict, tests: list[dict]) -> None:
    validate(value, PREDICTIONS)
    predictions = unique(value["predictions"], "test_id")
    expected = {test["id"] for test in tests if test["predictive"]}
    if set(predictions) != expected:
        raise ValueError("Commit exactly one prediction for every predictive test")
    for test in tests:
        if not test["predictive"]:
            continue
        prediction = predictions[test["id"]]
        if test["metric"] == "bernoulli" and not 0 <= prediction["value"] <= 1:
            raise ValueError("Predicted probability outside [0, 1]")
        if not prediction["derivation"].strip() or not prediction["falsifier"].strip():
            raise ValueError("Predictions require a derivation and falsifier")


def rubric() -> dict:
    return read_json(ROOT / "rubric.json")


def implementation_identity() -> str:
    return digest({name: (ROOT / name).read_text() for name in
                   ("contracts.py", "scoring.py", "controller.py", "backends.py",
                    "diagnostic_contracts.py", "diagnostics.py")})
