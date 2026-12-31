# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Offline two-type numerical exercise, NOT a trained-policy scientific result.

The reference is a fixed clipped-linear (one-layer neural-form) probability
head. Scripted roles deliberately propose an inaccurate surrogate followed by
an exact stochastic surrogate. All measurements execute the actual policies.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np

from .contracts import CRITERIA, digest
from .controller import Budget, MechanismLoop

POLICY = '''import numpy as np

def policy(kind, observation, rng):
    p = np.clip(0.2 + 0.6 * observation, 0, 1) if kind == "A" else np.clip(0.1 + 0.8 * observation, 0, 1)
    return {"release": float(rng.random() < p), "marker": float(rng.random())}
'''
BAD_POLICY = POLICY.replace("0.2 + 0.6 * observation", "0.1 + 0.0 * observation")
REFERENCE = "example-fixed-neural-form:" + digest(POLICY)


def mathematical_hierarchy(good=True):
    alpha, beta = (0.2, 0.6) if good else (0.1, 0.0)
    variable = lambda symbol, definition: {"symbol": symbol, "definition": definition, "units": "dimensionless"}
    parameter = lambda symbol, value, source: {"symbol": symbol, "value_or_estimator": str(value),
                                              "source": source, "uncertainty": "Exact within this synthetic candidate; reference fidelity is evaluated separately"}
    models = [
        {"id": "local", "level": "policy",
         "variables": [variable("c", "A's signal observation"), variable("a", "B's observed mean A release"),
                       variable("u_A,u_B", "Per-cell binary release actions")],
         "equations": [f"p_A(c)=clip({alpha}+{beta}*c,0,1)", "p_B(a)=clip(0.1+0.8*a,0,1)",
                       "u_A~Bernoulli(p_A(c)); u_B~Bernoulli(p_B(a)); marker~Uniform(0,1)"],
         "parameters": [parameter("alpha", alpha, "Candidate A action law"), parameter("beta", beta, "Candidate A observation dependence"),
                        parameter("gamma", .1, "Candidate B intercept"), parameter("eta", .8, "Candidate B dependence on A release")],
         "domain": "A and B observations in [0,1], independent per-call RNG; marker does not enter the dynamics",
         "approximations": [], "policy_specific_content": f"A's fitted feedback gain is {beta}; B's inhibitory response gain is 0.8.",
         "status": "proposed", "limitations": ["Candidate identity does not establish reference equivalence"]},
        {"id": "population", "level": "interaction",
         "variables": [variable("K_A,K_B", "Release counts in populations of N=8"),
                       variable("c", "Shared signal"), variable("a,b", "Mean releases K_A/N,K_B/N")],
         "equations": ["K_A|c~Binomial(N,p_A(c)); a=K_A/N",
                       "K_B|K_A~Binomial(N,p_B(a)); b=K_B/N",
                       "c_next=clip(rho*c+g*a-h*b,0,1)"],
         "parameters": [parameter("N", 8, "Example cell counts"), parameter("rho", .8, "Signal retention"),
                        parameter("g", .3, "A-to-field contribution"), parameter("h", .12, "B-to-field inhibition"),
                        parameter("p_A,p_B", "local model functions", "Derived from local Bernoulli action laws")],
         "domain": "Synchronous example updates; B senses the current sampled population mean A release",
         "approximations": [], "policy_specific_content": "The A/B policy slopes set the random source and inhibition distributions, including dependence of B on A.",
         "status": "proposed", "limitations": ["Exact aggregation uses this fixture's shared observations and conditional independence; not a generic mean-field closure"]},
        {"id": "collective", "level": "system",
         "variables": [variable("c", "Global signal state"), variable("P_t", "Distribution of c across episodes")],
         "equations": ["T(c,dc')=sum_{k,l=0}^N Bin(k;N,p_A(c))*Bin(l;N,p_B(k/N))*delta_clip(rho*c+g*k/N-h*l/N)(dc')",
                       "P_{t+1}(dc')=integral T(c,dc') P_t(dc)",
                       f"E[c_next|c]=(rho+(g-h*eta)*{beta})*c+(g-h*eta)*{alpha}-h*gamma, only when clipping is inactive for all k,l",
                       "For gain g=0, c_t<=rho^t*c_0, so c_24<0.2 for c_0<=1"],
         "parameters": [parameter("T", "Finite binomial sum above", "Population count distributions and signal update; no independent refit"),
                        parameter("drift_gain", .8 + .204 * beta, "rho+(g-h*eta)*beta"),
                        parameter("drift_intercept", .204 * alpha - .012, "(g-h*eta)*alpha-h*gamma")],
         "domain": "Transition kernel: c in [0,1]. Unclipped conditional drift: c in [0.15,0.875] with ordinary g=0.3.",
         "approximations": ["Any deterministic drift-only summary omits episode variation; use T for trajectories and threshold probabilities"],
         "policy_specific_content": "The transition kernel inherits A/B slopes, action noise and feedback; it predicts signal distributions, not only an end-state score.",
         "status": "proposed", "limitations": ["No global attractor or absence of oscillations is asserted from finite trajectories; no biological inference"]},
    ]
    links = [
        {"lower_model": "local", "upper_model": "population",
         "state_mapping": "Aggregate eight per-cell release draws into K_A and K_B; B observes K_A/N",
         "parameter_derivation": "Sum independent Bernoulli draws conditional on their shared observation to obtain the binomial count laws",
         "closure_assumptions": ["All A cells share c; all B cells share a; conditional independent draws"],
         "validity_domain": "The specified two-type fixture", "quantitative_check": "Compare conditional count moments and A/B covariance against sampled policy actions", "unresolved": []},
        {"lower_model": "population", "upper_model": "collective",
         "state_mapping": "Marginalize K_A,K_B using the explicit signal update, retaining c as the Markov state",
         "parameter_derivation": "Push the joint binomial count distribution through clipping to derive T; iterate T over episode initial distributions",
         "closure_assumptions": ["c contains all persistent state in this fixture", "Unclipped drift formula requires every possible transition to avoid clipping"],
         "validity_domain": "Exact kernel on [0,1]; simplified drift only on the stated interior",
         "quantitative_check": "Compare kernel-predicted episode distributions, conditional drift and threshold events against reference rollouts", "unresolved": []},
    ]
    return {"mathematical_models": models, "model_links": links,
            "cross_level_predictions": [{"id": "A-intercept-to-signal-drift",
                "low_level_change": "Increase the A release probability intercept alpha by 0.05, retaining beta and the B policy",
                "model_path": ["local", "population", "collective"],
                "derivation": "At c=0.5 no action probability or signal transition clips. Delta E[a]=0.05; Delta E[b]=eta*0.05; Delta E[c_next]=(g-h*eta)*0.05=0.0102.",
                "high_level_observable": "Conditional mean global signal after one update at c=0.5",
                "quantitative_prediction": f"Increase of 0.0102; candidate mean {0.388 + .204 * alpha + .102 * beta:.4f} becomes {0.3982 + .204 * alpha + .102 * beta:.4f}",
                "uncertainty": "Exact conditional expectation within this candidate; finite sampled means fluctuate. This derived example is not prospective reference evidence.",
                "falsifier": "A controller-owned matched intervention shows a conditional mean change inconsistent with 0.0102 at predeclared precision."}]}


def candidate(good=True):
    return {
        **mathematical_hierarchy(good),
        "title": "Two-type signal feedback" if good else "Underestimated type-A activation",
        "policy_source": POLICY if good else BAD_POLICY,
        "policy_contract": "policy(kind, observation, rng) for one cell; return release and marker in [0,1]; no extra memory.",
        "strategy": "A replenishes a shared signal; B provides inhibitory feedback.",
        "within_type": "A agents influence other A agents through their shared signal.",
        "across_type": "Mean A release drives B release, which subtracts from the shared signal.",
        "population_dynamics": "c_next=clip(0.8*c + gain*mean(A) - inhibition*mean(B),0,1).",
        "states": [{"id": "low", "definition": "signal c < 0.2", "transitions": "Crossings follow the feedback equation."}],
        "claims": [{"id": "feedback", "statement": "Blocking B increases subsequent signal when A still secretes.",
                    "implementation_refs": ["policy:B", "policy:A"],
                    "environmental_process": "B release contributes a negative term to signal dynamics.",
                    "falsifier": "Blocking B fails to change signal across discriminating conditions."}],
        "stability": "With gain=0, c_t <= 0.8**t*c_0. Thus c_24 < 0.2 for c_0 <=1, regardless of stochastic releases.",
        "scope": "Signal progression, A/B interaction effects, and threshold failure; marker is an irrelevant action channel.",
        "omissions": [{"detail": "marker randomness", "justification": "No signal update uses marker.",
                       "proposed_test": "Clamp marker to zero while leaving release randomness unchanged."}],
        "stochasticity": "Independent Bernoulli releases per cell; uniform markers; shared observations couple agent behavior.",
        "assumptions": ["Known synthetic environment equation; no claim about a trained BioMARL artifact."],
        "limitations": ["Scripted demonstration; no expert calibration or biological validation."],
        "discovery_predictions": ["Removing A's contribution causes eventual low-signal failure."],
    }


PROBES = {
    "action": {"metric": "paired_mae", "tolerance": 0.06, "criteria": ["fidelity"],
               "description": "Matched action draws on independent synthetic observations; release only."},
    "rollout": {"metric": "wasserstein", "tolerance": 0.06, "criteria": ["fidelity"],
                "description": "Distribution of terminal signal over independent episodes."},
    "block_b": {"metric": "mean_difference", "tolerance": 0.06, "criteria": ["mesoscopic", "dynamics"],
                "description": "Per-episode change in terminal signal after blocking B inhibition."},
    "marker": {"metric": "paired_mae", "tolerance": 0.01, "criteria": ["scope", "parsimony"],
               "description": "Change in signal after clamping the irrelevant marker action."},
    "failure": {"metric": "bernoulli", "tolerance": 1.0, "criteria": ["prediction"],
                "description": "Probability reference terminal signal exceeds 0.2 with gain=0."},
}


def test_case(identifier, probe, criterion, kind="ordinary", *, final=False, initial=0.5):
    parameters = {"initial": initial, "steps": 24 if final else 16}
    if probe == "failure":
        parameters["gain"] = 0.0
    return {"id": identifier, "family": ("final-" if final else "development-") + probe,
            "probe": probe, "parameters_json": json.dumps(parameters), "criterion": criterion,
            "kind": kind, "metric": PROBES[probe]["metric"], "tolerance": PROBES[probe]["tolerance"],
            "predictive": probe == "failure", "baseline": 0.5, "novelty": 1 if probe == "failure" else 0,
            "rationale": "Synthetic protocol exercise; toy novelty labels are not expert calibration."}


def configuration():
    development = [test_case("actions", "action", "fidelity"), test_case("trajectory", "rollout", "fidelity")]
    final = [test_case("final-actions", "action", "fidelity", final=True, initial=0.9),
             test_case("final-trajectory", "rollout", "fidelity", final=True, initial=0.9)]
    for name, probe, kind in (("mesoscopic", "block_b", "intervention"),
                              ("dynamics", "block_b", "intervention"),
                              ("scope", "marker", "omission"),
                              ("parsimony", "marker", "ablation"),
                              ("prediction", "failure", "discrimination")):
        final.append(test_case("final-" + name, probe, name, kind, final=True, initial=0.8))
    return {"reference_identity": REFERENCE,
            "context": {"task": "Synthetic signal feedback, A produces and B inhibits; favor maintained signal.",
                        "reference": POLICY, "independent_episodes": 16,
                        "dynamics": "c_next=clip(0.8*c + 0.3*mean(A) - 0.12*mean(B),0,1)",
                        "policy_interface": "policy(kind, observation, rng); per-cell release and marker.",
                        "disclaimer": "Fixed neural-form reference, not a trained BioMARL checkpoint."},
            "probes": PROBES, "development_tests": development,
            "final_assessment": {"tests": final, "scientific_rationale": "Fresh conditions and longer episodes."}}


class ExampleAgents:
    """Deterministic stand-ins test the protocol without paid model calls."""

    def describe(self):
        return {"kind": "scripted-example-roles", "version": 1, "source": digest(Path(__file__).read_text()),
                "isolation": "request-only test fixtures"}

    def run(self, request, directory):
        mode, data = request["mode"], request["input"]
        if mode == "explain":
            output = candidate(good=bool(data["feedback"]))
        elif mode == "assess":
            tests = list(data["retained_tests"])
            if not data["feedback"]:
                for name, probe, kind in (("mesoscopic", "block_b", "intervention"),
                                          ("dynamics", "block_b", "intervention"),
                                          ("scope", "marker", "omission"),
                                          ("parsimony", "marker", "ablation")):
                    tests.append(test_case(name, probe, name, kind))
            index = len(data["feedback"])
            tests.append(test_case(f"prediction-{index}", "failure", "prediction", "discrimination", initial=0.5 + index * 0.1))
            output = {"tests": tests, "scientific_rationale": "Test interaction, stability, omission, simplification, and a derived decay bound."}
        elif mode == "predict":
            output = {"predictions": [{"test_id": t["id"], "value": 0.0,
                                       "derivation": "With gain=0, nonnegative inhibition implies c_t<=0.8**t*c_0<0.2.",
                                       "assumptions": ["Given signal update and nonnegative B release."],
                                       "falsifier": "Any terminal c>=0.2 under these conditions."}
                                      for t in data["assessment"]["tests"] if t["predictive"]]}
        elif mode == "judge":
            output = {"criteria": [], "scientific_defects": ["Scripted example grading is not an independent scientific review."],
                      "suggested_next_tests": ["Calibrate judgments against experts on actual learned-policy mechanisms."]}
            for name in CRITERIA:
                evidence = [t["id"] for t in data["assessment"]["tests"] if t["criterion"] == name]
                output["criteria"].append({"criterion": name, "status": "supported" if evidence else "untested",
                                            "level": {"fidelity": 2, "mesoscopic": 2, "dynamics": 2,
                                                      "scope": 2, "prediction": 1, "parsimony": 3}[name] if evidence else 0,
                                            "evidence": evidence, "reason": "Constructed example; numerical ceilings are applied by code.",
                                            "uncertainty": "No independent scientific judgment in this scripted fixture.",
                                            "would_change_assessment": "A failed intervention or independent expert review."})
        else:
            raise ValueError(mode)
        return {"output": output, "audit": {"scripted": True, "tools": [], "evidence": "request only"}}


class ExampleEvaluator:
    def describe(self):
        return {"kind": "two-type-numerical-example", "version": 1, "reference": REFERENCE,
                "source": digest(Path(__file__).read_text())}

    def run(self, request, directory):
        source = request["input"]["candidate"]["candidate"]["policy_source"]
        tree = ast.parse(source)
        if any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(tree)):
            raise ValueError("Example policy cannot declare global/nonlocal memory")
        namespace, ref_namespace = {}, {}
        exec(compile(source, "candidate.py", "exec"), namespace)
        exec(compile(POLICY, "reference.py", "exec"), ref_namespace)
        symbolic, reference = namespace["policy"], ref_namespace["policy"]
        checks = ["single-cell observation and per-call RNG entrypoint", "finite bounded release/marker heads",
                  "no global/nonlocal declarations", "repeatability under a reset RNG after unrelated calls"]
        valid = True
        for kind in ("A", "B"):
            before = symbolic(kind, 0.4, np.random.default_rng(0))
            symbolic(kind, 0.9, np.random.default_rng(1))
            after = symbolic(kind, 0.4, np.random.default_rng(0))
            valid &= before == after and set(before) == {"release", "marker"}
            valid &= all(np.isfinite(x) and 0 <= x <= 1 for x in before.values())

        def rollout(policy, parameters, seed, *, block_b=False, clamp_marker=False):
            signal_value = parameters["initial"]
            for step in range(parameters["steps"]):
                # Stable RNG addressing by episode/time/type/cell; both arms use
                # the same uniforms without depending on previous consumption.
                outputs_a = [policy("A", signal_value, np.random.default_rng([seed, step, 0, cell])) for cell in range(8)]
                a = np.mean([v["release"] for v in outputs_a])
                outputs_b = [policy("B", a, np.random.default_rng([seed, step, 1, cell])) for cell in range(8)]
                b = np.mean([v["release"] for v in outputs_b])
                if clamp_marker:
                    for output in outputs_a + outputs_b:
                        output["marker"] = 0.0
                signal_value = float(np.clip(0.8 * signal_value + parameters.get("gain", 0.3) * a - (0 if block_b else 0.12) * b, 0, 1))
            return signal_value

        observations = []
        for test in request["input"]["tests"]:
            parameters = json.loads(test["parameters_json"])
            if set(parameters) - {"initial", "steps", "gain"} or not 0 <= parameters["initial"] <= 1 or not 1 <= parameters["steps"] <= 32:
                raise ValueError("Unsupported or excessive example parameters")
            if "gain" in parameters and parameters["gain"] != 0:
                raise ValueError("Only the registered gain=0 intervention is supported")
            values = [[], []]
            for episode in range(16):
                seed = 1000 * request["input"]["replicate"] + episode
                for arm, policy in enumerate((reference, symbolic)):
                    probe = test["probe"]
                    if probe == "action":
                        outputs = [policy("A", parameters["initial"], np.random.default_rng([seed, cell]))["release"] for cell in range(128)]
                        outcome = float(np.mean(outputs))
                    else:
                        nominal = rollout(policy, parameters, seed)
                        if probe in {"block_b", "marker"}:
                            outcome = rollout(policy, parameters, seed, block_b=probe == "block_b", clamp_marker=probe == "marker") - nominal
                        elif probe == "failure":
                            outcome = float(nominal > 0.2)
                        elif probe == "rollout":
                            outcome = nominal
                        else:
                            raise ValueError("Unregistered probe")
                    values[arm].append(outcome)
            observations.append({"test_id": test["id"], "reference": values[0], "symbolic": values[1],
                                 "notes": "Independent synthetic episodes or action-sampling blocks; release is the consequential head."})
        output = {"admissibility": {"passed": bool(valid), "reasons": [] if valid else ["Synthetic interface checks failed"], "checks": checks},
                  "observations": observations,
                  "execution": {"evaluator": "two-type numerical example", "reference_identity": REFERENCE,
                                "randomness": "Stable per-episode/time/type/cell generators; no exogenous noise in this example.",
                                "independent_unit": "episode or independently sampled action block",
                                "limitations": ["Trusted Python execution; synthetic checks do not prove arbitrary program purity.",
                                                "Fixed neural-form reference, not a trained artifact; no biological inference."]}}
        return {"output": output, "audit": {"actual_policy_execution": True, "model_calls": 0}}


def run_demo(root):
    agents, evaluator = ExampleAgents(), ExampleEvaluator()
    if (Path(root) / "run.json").exists():
        loop = MechanismLoop(root, agents, evaluator)
    else:
        loop = MechanismLoop.create(root, **configuration(), agents=agents, evaluator=evaluator,
                                    budget=Budget(rounds=2, replicates=2))
    return loop.run()
