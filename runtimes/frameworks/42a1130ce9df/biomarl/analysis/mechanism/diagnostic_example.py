# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Executable diagnostic capability for the offline two-type example.

This is a protocol/dataflow exercise, not biological evidence. Run with
``python -m biomarl.analysis.mechanism.diagnostic_example /tmp/diagnostic-demo``.
No live model calls, training, or HPC jobs are made.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .contracts import digest, obj
from .controller import Budget, MechanismLoop
from .diagnostics import action_errors, first_divergence
from .example import (POLICY, REFERENCE, ExampleAgents, ExampleEvaluator, candidate,
                      configuration)

CATALOG = {
    "trajectory_diagnosis": {
        "description": "Same-state A release/marker errors, signal divergence, and reference probability labels on reference/candidate trajectories; 8 episodes, at most 16 steps.",
        "allowed_probes": ["action", "rollout"],
        "estimands": ["abstraction_sufficiency"],
        "parameters_schema": obj(records={"type": "integer", "minimum": 2, "maximum": 32}),
    }
}


def _policy(source):
    namespace = {}
    exec(compile(source, "example-policy.py", "exec"), namespace)
    return namespace["policy"]


def _action_vector(policy, observation, seed):
    action = policy("A", observation, np.random.default_rng(seed))
    return [action["release"], action["marker"]]


def _trajectory(policy, initial, steps, episode):
    signal = initial
    signals, inputs, actions = [], [], []
    for step in range(steps):
        inputs.append(signal)
        outputs = [policy("A", signal, np.random.default_rng([episode, step, 0, cell])) for cell in range(8)]
        actions.append([[a["release"], a["marker"]] for a in outputs])
        a = np.mean([v["release"] for v in outputs])
        b = np.mean([policy("B", a, np.random.default_rng([episode, step, 1, cell]))["release"] for cell in range(8)])
        signal = float(np.clip(.8 * signal + .3 * a - .12 * b, 0, 1))
        signals.append([signal])
    return np.asarray(inputs), np.asarray(actions), np.asarray(signals)


class DiagnosticExampleEvaluator(ExampleEvaluator):
    def describe(self):
        return {**super().describe(), "diagnostics": digest(Path(__file__).read_text())}

    def run(self, request, directory):
        if request["mode"] != "diagnose":
            return super().run(request, directory)
        if request["phase"] != "development" or request["reference_identity"] != REFERENCE:
            raise ValueError("Example diagnostics require the development reference")
        query = request["input"]["query"]
        if query["probe"] != "trajectory_diagnosis":
            raise ValueError("Unregistered example diagnostic")
        n = json.loads(query["parameters_json"])["records"]
        if type(n) is not int or not 2 <= n <= 32:
            raise ValueError("Example diagnostic record count outside bounds")
        records = []
        reference = _policy(POLICY)
        # Trusted fixture candidates only; arbitrary-code execution is not a sandbox.
        candidates = request["input"]["candidates"]
        for test in query["tests"]:
            q = json.loads(test["parameters_json"])
            if (test["probe"] not in {"action", "rollout"} or set(q) != {"initial", "steps"} or
                    not 0 <= q["initial"] <= .7 or type(q["steps"]) is not int or not 1 <= q["steps"] <= 16):
                raise ValueError("Outside evaluator-owned development domain")
            ref = [_trajectory(reference, q["initial"], q["steps"], e) for e in range(8)]
            sources = [("reference", ref)]
            for c in candidates:
                symbolic = _policy(c["candidate"]["policy_source"])
                sym = [_trajectory(symbolic, q["initial"], q["steps"], e) for e in range(8)]
                sources.append((c["id"], sym))
                on_reference = np.asarray([[[_action_vector(symbolic, x, [e, t, 0, cell])
                                             for cell in range(8)] for t, x in enumerate(episode[0])]
                                           for e, episode in enumerate(ref)])
                error = action_errors(np.asarray([v[1] for v in ref]), on_reference,
                                      np.ones(on_reference.shape[:-1], dtype=bool),
                                      channels=["release", "marker"], consequential=["release"])
                records.append({"kind": "channel_errors", "data_json": json.dumps({"candidate_id": c["id"], **error}),
                                "provenance": f"{test['id']}: same reference states, episodes 0..7; addressed per-cell RNG"})
                divergence = first_divergence(np.asarray([v[2] for v in ref]), np.asarray([v[2] for v in sym]),
                                             observables=["signal"], tolerances=[.06])
                records.append({"kind": "divergence", "data_json": json.dumps({"candidate_id": c["id"], "events": divergence}),
                                "provenance": f"{test['id']}: paired autonomous trajectories, episodes 0..7"})
            for identity, traces in sources:
                # Stratify over episode/time, not arbitrary pooled late cell rows.
                selected = np.linspace(0, 8 * q["steps"] - 1, min(n, 8 * q["steps"]), dtype=int)
                for index in selected:
                    episode, step = divmod(int(index), q["steps"])
                    observation = float(traces[episode][0][step])
                    records.append({"kind": "action_labels", "data_json": json.dumps({
                        "source_policy": identity, "episode": episode, "step": step, "cell_type": "A",
                        "observation": observation, "reference_release_probability": float(np.clip(.2 + .6 * observation, 0, 1))}),
                        "provenance": f"{test['id']}: {identity} trajectory, episode {episode}, step {step}; fixed reference probability head"})
        return {"output": {
            "query_id": query["id"], "reference_identity": REFERENCE, "status": "measured", "records": records,
            "support": {"assessment": "not_assessed", "method": "Reference and candidate autonomous states; no training-density estimate",
                        "independent_units": 8, "limitations": ["Repeated state rows are correlated; candidate states need not follow reference occupancy."]},
            "execution": {"checks": ["Development parameter allowlist", "Reference identity", "Known per-cell policy interface"],
                          "randomness": "Generators indexed by episode, step, type, cell; no exogenous noise in fixture",
                          "limitations": ["Scripted synthetic reference and trusted policies; no biological claim."]}},
            "audit": {"actual_policy_execution": True, "model_calls": 0}}


class DiagnosticExampleAgents(ExampleAgents):
    def describe(self):
        return {**super().describe(), "diagnostics": digest(Path(__file__).read_text())}

    def run(self, request, directory):
        data = request["input"]
        if request["mode"] == "diagnostic_plan":
            queries = [{"id": "localize-and-label", "probe": "trajectory_diagnosis",
                        "tests": [data["development_tests"][0]], "parameters_json": '{"records": 16}',
                        "candidate_ids": [c["id"] for c in data["candidates"]],
                        "estimand": "abstraction_sufficiency", "hypothesis": "A response was compressed to a constant",
                        "alternatives": ["A marker mismatch is inconsequential"],
                        "expected_discrimination": "Locate consequential release error and label A response on actual states."}]
            return {"output": {"queries": queries, "rationale": "Use bounded evidence before further revision."}, "audit": {"scripted": True}}
        if request["mode"] == "explain" and data["feedback"]:
            labels = [json.loads(r["data_json"]) for h in data["development_diagnostics"]
                      for r in h["result"]["records"] if r["kind"] == "action_labels"]
            slope, intercept = np.polyfit([r["observation"] for r in labels],
                                         [r["reference_release_probability"] for r in labels], 1)
            output = candidate(good=bool(np.allclose([slope, intercept], [.6, .2])))
            output["assumptions"].append("Scripted fixture revision verified the affine A relationship from diagnostic labels.")
            return {"output": output, "audit": {"scripted": True, "diagnostic_label_rows": len(labels)}}
        return super().run(request, directory)


def run_demo(root):
    agents, evaluator = DiagnosticExampleAgents(), DiagnosticExampleEvaluator()
    loop = (MechanismLoop(root, agents, evaluator) if (Path(root) / "run.json").exists() else
            MechanismLoop.create(root, **configuration(), agents=agents, evaluator=evaluator,
                                 diagnostic_probes=CATALOG, budget=Budget(rounds=2)))
    return loop.run()


if __name__ == "__main__":
    import sys
    from .cli import summary
    print(json.dumps(summary(run_demo(Path(sys.argv[1])), Path(sys.argv[1])), indent=2))
