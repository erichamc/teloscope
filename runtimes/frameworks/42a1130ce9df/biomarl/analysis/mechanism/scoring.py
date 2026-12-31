# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measurements and published score arithmetic, never inferred from prose."""

from __future__ import annotations

import numpy as np

from .contracts import CRITERIA, JUDGMENT, MEASUREMENTS, condition_key, unique, validate


def error_level(error: float, tolerance: float, rubric: dict) -> float:
    for level, bound in zip((4, 3, 2, 1), rubric["error_ratio_bounds"]):
        if error <= tolerance * bound:
            return float(level)
    return 0.0


def _distance(reference, symbolic, kind):
    if kind == "paired_mae":
        return float(np.mean(np.abs(reference - symbolic)))
    if kind == "mean_difference":
        return float(abs(np.mean(reference) - np.mean(symbolic)))
    if kind == "wasserstein":
        # Equal-size empirical distributions; units are the original observable.
        return float(np.mean(np.abs(np.sort(reference) - np.sort(symbolic))))
    raise ValueError(f"Not a discrepancy metric: {kind}")


def _prediction_skill(observed, prediction, baseline, scale):
    loss = float(np.mean(((observed - prediction) / scale) ** 2))
    baseline_loss = float(np.mean(((observed - baseline) / scale) ** 2))
    skill = (baseline_loss - loss) / baseline_loss if baseline_loss > 0 else 0.0
    return loss, baseline_loss, skill


def measure(tests: list[dict], batches: list[dict], predictions: dict,
            prospective: set[str], rubric: dict, *, bootstrap: int = 400,
            min_samples: int = 8) -> dict:
    """Bootstrap independent evaluator units, paired within each observation row.

    Evaluators must not flatten correlated cell/time samples into independent
    episodes. Report population/transition quantities per independent episode.
    Intervals describe measurement sampling, not grader or model uncertainty.
    """
    if not batches or bootstrap < 100 or min_samples < 2:
        raise ValueError("Measurements require batches, >=100 bootstrap draws, and >=2 units")
    expected = {t["id"] for t in tests}
    rows = {key: [] for key in expected}
    admissible = True
    reasons, execution = [], []
    for batch in batches:
        validate(batch, MEASUREMENTS)
        observations = unique(batch["observations"], "test_id")
        if batch["admissibility"]["passed"] and set(observations) != expected:
            raise ValueError("Evaluator must return every test exactly once")
        if set(observations) - expected:
            raise ValueError("Evaluator returned unknown observations")
        if not batch["admissibility"]["checks"]:
            raise ValueError("Evaluator must record which admissibility checks were performed")
        admissible &= batch["admissibility"]["passed"]
        reasons.extend(batch["admissibility"]["reasons"])
        execution.append(batch["execution"])
        for key, row in observations.items():
            rows[key].append(row)
    if not admissible:
        return {"admissible": False, "admissibility_reasons": reasons, "tests": {}, "execution": execution,
                "interval_meaning": "Scientific measurement skipped because admissibility failed"}
    prediction_map = unique(predictions["predictions"], "test_id")
    measured = {}
    rng = np.random.default_rng(0)  # Repeatable arithmetic; independent of rollout RNG.
    for test in tests:
        ref = np.asarray([x for r in rows[test["id"]] for x in r["reference"]], dtype=float)
        sym = np.asarray([x for r in rows[test["id"]] for x in r["symbolic"]], dtype=float)
        if len(ref) < min_samples or (not test["predictive"] and len(ref) != len(sym)):
            raise ValueError("Insufficient independent units or unmatched comparison arrays")
        if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(sym)):
            raise ValueError("Nonfinite evaluator observations")
        indices = rng.integers(0, len(ref), size=(bootstrap, len(ref)))
        record = {"test": test, "samples": len(ref), "reference_mean": float(ref.mean()),
                  "notes": [row["notes"] for row in rows[test["id"]]]}
        if test["predictive"]:
            if test["metric"] == "bernoulli" and not np.isin(ref, [0, 1]).all():
                raise ValueError("Bernoulli observations must be binary")
            prediction = prediction_map[test["id"]]["value"]
            scale = 1.0 if test["metric"] == "bernoulli" else test["tolerance"]
            loss, baseline_loss, skill = _prediction_skill(ref, prediction, test["baseline"], scale)
            skills = [_prediction_skill(ref[i], prediction, test["baseline"], scale)[2] for i in indices]
            skill_low, skill_high = np.quantile(skills, [0.025, 0.975])
            novelty = test["novelty"] if condition_key(test) in prospective else 0
            record.update(loss=loss, baseline_loss=baseline_loss, skill=skill,
                          prospective=condition_key(test) in prospective,
                          level=novelty * max(0, min(1, skill)),
                          lower=novelty * max(0, min(1, float(skill_low))),
                          upper=novelty * max(0, min(1, float(skill_high))))
        else:
            error = _distance(ref, sym, test["metric"])
            errors = [_distance(ref[i], sym[i], test["metric"]) for i in indices]
            lo, hi = [float(x) for x in np.quantile(errors, [0.025, 0.975])]
            record.update(error=error, error_interval=[lo, hi],
                          symbolic_mean=float(sym.mean()),
                          level=error_level(error, test["tolerance"], rubric),
                          lower=error_level(hi, test["tolerance"], rubric),
                          upper=error_level(lo, test["tolerance"], rubric))
        measured[test["id"]] = record
    return {"admissible": bool(admissible), "admissibility_reasons": reasons,
            "tests": measured, "execution": execution,
            "interval_meaning": "95% bootstrap measurement intervals; excludes grader uncertainty"}


def score_candidate(measurements: dict, judgment: dict, rubric: dict) -> dict:
    validate(judgment, JUDGMENT)
    judgments = unique(judgment["criteria"], "criterion")
    if set(judgments) != set(CRITERIA):
        raise ValueError("Grade every criterion exactly once")
    if set(rubric["weights"]) != set(CRITERIA) or sum(rubric["weights"].values()) != 100:
        raise ValueError("Rubric weights must cover all criteria and sum to 100")
    records = measurements["tests"]
    profile = {}
    qualifying = {"mesoscopic": {"intervention", "discrimination"},
                  "dynamics": {"intervention", "discrimination"},
                  "scope": {"omission", "discrimination"},
                  "parsimony": {"ablation", "discrimination"}}
    for name in CRITERIA:
        item = judgments[name]
        level = item["level"]
        if not 0 <= level <= 4:
            raise ValueError("Judgment levels must be integers from zero through four")
        if item["status"] in {"untested", "contradicted"} and level != 0:
            raise ValueError("Untested/contradicted criteria cannot earn positive credit")
        if any(ref not in records for ref in item["evidence"]):
            raise ValueError(f"Unknown measured evidence in {name}")
        evidence = [records[ref] for ref in set(item["evidence"])]
        relevant = [r for r in evidence if r["test"]["criterion"] == name]
        if level >= 2 and not relevant:
            raise ValueError(f"Level >=2 requires measured evidence for {name}")
        if level >= 3 and name in qualifying:
            relevant = [r for r in relevant if r["test"]["kind"] in qualifying[name]]
            if not relevant:
                raise ValueError(f"Level >=3 requires a relevant challenge for {name}")
        if level == 4 and name in qualifying:
            if len({condition_key(r["test"]) for r in relevant}) < 2:
                raise ValueError(f"Level 4 requires distinct discriminating conditions for {name}")
        lower = upper = float(level)
        if name in {"fidelity", "prediction"}:
            required = [r for r in records.values() if r["test"]["criterion"] == name
                        and (name != "prediction" or r["prospective"])]
            # Every registered fidelity test matters; no cherry-picking evidence.
            reduction = min if name == "fidelity" else lambda x: sum(x) / len(x)
            if required:
                level = min(level, reduction([r["level"] for r in required]))
                lower = min(lower, reduction([r["lower"] for r in required]))
                upper = min(upper, reduction([r["upper"] for r in required]))
            else:
                level = lower = upper = 0.0
        profile[name] = {**item, "awarded": float(level), "lower": lower, "upper": upper}
    scalar = sum(rubric["weights"][k] * profile[k]["awarded"] / 4 for k in CRITERIA)
    interval = [sum(rubric["weights"][k] * profile[k][edge] / 4 for k in CRITERIA)
                for edge in ("lower", "upper")]
    if not measurements["admissible"]:
        scalar, interval, status = 0.0, [0.0, 0.0], "invalid"
    elif all(profile[k]["lower"] >= floor for k, floor in rubric["supported_minima"].items()):
        status = "supported_mechanism"
    elif profile["fidelity"]["lower"] >= rubric["supported_minima"]["fidelity"]:
        status = "behavioral_surrogate"
    else:
        status = "insufficient_evidence"
    return {"rubric_version": rubric["version"], "profile": profile, "score": scalar,
            "measurement_interval": interval, "status": status,
            "scientific_defects": judgment["scientific_defects"],
            "suggested_next_tests": judgment["suggested_next_tests"],
            "calibration": rubric["calibration"]}
