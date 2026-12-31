# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2025.
# BioMARL Analysis Module scaffold.
# This is a stub scaffold generated to match the specification in `analysis_module_spec.md`.
# Functions include pseudocode and references in docstrings. Replace with concrete implementations.

from typing import Any, Callable, Dict
import re
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from .types import SindyModel, SymbolicModel

def fit_sindy(
    TF: np.ndarray,
    Rec: np.ndarray,
    dTF: np.ndarray,
    library: str = "hill+poly",
    lam: float = 1e-3,
) -> SindyModel:
    """
    Fit Sparse Identification of Nonlinear Dynamics (SINDy/SINDYc).
    
    Pseudocode:
    
    Expanded algorithmic steps:
      1. Given continuous-time trajectories x(t) with sampling Δt, estimate derivatives ẋ via total-variation regularized differentiation or Savitzky–Golay.
      2. Construct library Θ(X) with candidate nonlinearities: [1, X, X², ..., sin(X), cos(X), interaction terms] up to degree p.
      3. Solve sparse regression ẋ ≈ Θ(X) Ξ using sequentially thresholded least squares (STLSQ):
      4.   a) Initialize Ξ = (ΘᵀΘ)^{-1} Θᵀ ẋ (ridge if ill-conditioned).
      5.   b) Zero out coefficients |Ξ| < λ (per column).
      6.   c) Refit least squares on remaining terms per column; repeat until convergence.
      7. Select λ and library degree via K-fold CV on rollouts or derivative fit; prefer models with low AIC/BIC and stable rollouts.
      8. Return ODE rhs function f(x)=Θ(x)Ξ and diagnostics (sparsity, CV error).
    
    Implement this module using the pysindy python library.
    
    References:
      - Brunton, Proctor, Kutz (2016), "Discovering governing equations ... (SINDy)." PNAS 113(15). 
        https://www.pnas.org/doi/10.1073/pnas.1517384113
      - Brunton et al. (2016), "SINDYc" (with control). arXiv:1605.06682
    """
    import pysindy as ps  # Lazy import to avoid heavy dependency on module import.

    X = np.asarray(TF, dtype=np.float64)
    U = None if Rec is None else np.asarray(Rec, dtype=np.float64)
    X_dot = np.asarray(dTF, dtype=np.float64)

    if X.shape != X_dot.shape:
        raise ValueError("TF and dTF must share the same shape.")
    if U is not None and U.shape[0] != X.shape[0]:
        raise ValueError("Rec inputs must align with TF samples along the first axis.")

    feature_library = _build_sindy_library(ps, library)
    optimizer = ps.STLSQ(alpha=lam, threshold=lam)

    model = ps.SINDy(
        feature_library=feature_library,
        optimizer=optimizer,
        discrete_time=False,
    )

    fit_kwargs: Dict[str, Any] = {"x_dot": X_dot, "t": np.arange(X.shape[0], dtype=np.float64)}
    if U is not None and U.size:
        model.fit(X, u=U, **fit_kwargs)
        predict_fn = lambda x, u: model.predict(x, u=u)
    else:
        model.fit(X, **fit_kwargs)
        predict_fn = lambda x, u=None: model.predict(x)

    coeffs = model.coefficients()
    if coeffs.ndim == 1:
        coeffs = coeffs[:, None]
    equations = {f"TF_{i}": model.equations(i) for i in range(coeffs.shape[1])}
    params: Dict[str, Any] = {
        "library": library,
        "lam": float(lam),
        "sparsity": float(np.count_nonzero(coeffs) / coeffs.size) if coeffs.size else 0.0,
        "coefficients": coeffs.tolist(),
        "predict": predict_fn,
    }
    return SindyModel(equations=equations, params=params)


def fit_sr(X: np.ndarray, y: np.ndarray, constraints: Dict[str, Any] = None) -> SymbolicModel:
    """
    Fit symbolic regression using Kozax genetic programming to approximate head outputs.
    
    Pseudocode:
    
    Expanded algorithmic steps:
      1. Define search space of primitives (e.g., +, -, *, /, sin, exp, log, pow) and constraints (arity, domains).
      2. Split data into train/val; standardize feature scales.
      3. Initialize population of expression trees; loop over generations with variation operators (mutation, crossover) and simplification.
      4. Score individuals by fitness = 1 - R² (or task loss) with complexity penalty α·complexity; maintain Pareto front (loss vs complexity).
      5. Use deterministic crowding / tournament selection; periodically add gradient-based local optimization of constants (L-BFGS) for top individuals.
      6. Return best expression on validation set plus Pareto frontier and sympy-formatted expressions for readability.
    
      Implement this module using the kozax genetic programming library.
    
    References:
      - de Vries (2024), "kozax: Genetic programming in JAX" (project documentation).
    """
    from kozax.genetic_programming import GeneticProgramming
    from kozax.fitness_functions.SR_fitness_function import SymbolicRegressionFitnessFunction

    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Feature matrix and targets must align on the first axis.")

    constraints = constraints or {}
    population_size = int(constraints.get("population_size", 32))
    if population_size <= 0 or population_size % 2 != 0:
        raise ValueError("population_size must be a positive even integer for kozax.")
    num_generations = int(constraints.get("num_generations", 8))
    if num_generations <= 0:
        raise ValueError("num_generations must be positive.")
    num_populations = int(constraints.get("num_populations", 1))
    if num_populations <= 0:
        raise ValueError("num_populations must be positive.")

    raw_variable_names = constraints.get(
        "feature_names", [f"x{i}" for i in range(X_arr.shape[1])]
    )
    variable_names = [str(name) for name in raw_variable_names]
    if len(variable_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of input features.")

    def _sanitize(name: str) -> str:
        cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
        if not cleaned:
            cleaned = "x"
        if cleaned[0].isdigit():
            cleaned = f"x_{cleaned}"
        return cleaned

    alias_map: Dict[str, str] = {}
    sanitized_names = []
    base_counts: Dict[str, int] = {}
    for idx, name in enumerate(variable_names):
        base = _sanitize(name)
        count = base_counts.get(base, 0)
        candidate = base if count == 0 else f"{base}_{count}"
        while candidate in alias_map:
            count += 1
            candidate = f"{base}_{count}"
        base_counts[base] = count + 1
        alias_map[candidate] = name
        sanitized_names.append(candidate)

    operator_list = constraints.get("operator_list")
    if operator_list is None:
        operator_list = _build_default_operator_list()

    constant_method = constraints.get("constant_optimization_method", "gradient")
    if constant_method not in {"gradient", "evolution", None}:
        raise ValueError("constant_optimization_method must be 'gradient', 'evolution', or None.")
    optimize_elite = int(
        constraints.get("optimize_constants_elite", max(2, population_size // 2))
    )
    constant_steps = int(constraints.get("constant_optimization_steps", 5))
    start_constant = int(constraints.get("start_constant_optimization", 0))

    gp = GeneticProgramming(
        num_generations=num_generations,
        population_size=population_size,
        fitness_function=SymbolicRegressionFitnessFunction(),
        operator_list=operator_list,
        variable_list=[sanitized_names],
        layer_sizes=jnp.array([1]),
        num_populations=num_populations,
        max_init_depth=int(constraints.get("max_init_depth", 4)),
        max_nodes=int(constraints.get("max_nodes", 11)),
        device_type="cpu",
        complexity_objective=False,
        constant_sd=float(constraints.get("constant_sd", 1.0)),
        migration_period=max(2, int(constraints.get("migration_period", 4))),
        migration_size=int(constraints.get("migration_size", 4)),
        tournament_size=int(constraints.get("tournament_size", 3)),
        constant_optimization_method=constant_method,
        constant_optimization_steps=constant_steps,
        start_constant_optimization=start_constant,
        optimize_constants_elite=optimize_elite,
    )

    data = (
        jnp.asarray(X_arr, dtype=jnp.float32),
        jnp.asarray(y_arr, dtype=jnp.float32).reshape(-1, 1),
    )

    seed = int(constraints.get("seed", 0))
    key = jr.PRNGKey(seed)
    population = gp.initialize_population(key)

    best_candidate = None
    best_loss = float("inf")

    for generation in range(num_generations):
        key, eval_key, evolve_key = jr.split(key, 3)
        fitness, population = gp.evaluate_population(population, data, eval_key)
        fitness_np = np.asarray(jax.device_get(fitness))
        flat_idx = np.argmin(fitness_np)
        pop_idx = np.unravel_index(flat_idx, fitness_np.shape)
        candidate = population[pop_idx[0], pop_idx[1]]
        loss = float(fitness_np[pop_idx])
        if loss < best_loss:
            best_loss = loss
            best_candidate = candidate
        if generation < num_generations - 1:
            population = gp.evolve_population(population, fitness, evolve_key)

    if best_candidate is None:
        raise RuntimeError("kozax symbolic regression failed to produce a candidate.")

    expression_sanitized = str(gp.expression_to_string(best_candidate))
    expression = expression_sanitized
    for sanitized, original in sorted(alias_map.items(), key=lambda item: -len(item[0])):
        expression = expression.replace(sanitized, original)
    params = {
        "loss": best_loss,
        "backend": "kozax",
        "population_size": population_size,
        "num_generations": num_generations,
        "feature_aliases": alias_map,
        "sanitized_feature_names": sanitized_names,
        "raw_feature_names": variable_names,
        "expression_sanitized": expression_sanitized,
    }
    return SymbolicModel(expression=expression, params=params, score=best_loss)


def swapin_validate(env, adapter, circuit: Dict[str, Any], seed: int = 0) -> Dict[str, float]:
    """
    Swap-in validation: replace NN subgraph/heads with circuit and re‑evaluate.
    
    Pseudocode:
    
    Expanded algorithmic steps:
      1. Replace simulator/transition with learned dynamics f̂; keep policy/controller fixed.
      2. Roll out K episodes using identical initial seeds as baseline; log trajectories, rewards, and constraint violations.
      3. Compute metrics: return gap ΔJ, state RMSE vs ground truth, stability (Lyapunov proxy or spectral radius if linearized).
      4. Perform sensitivity: vary Δt and noise; check robustness of f̂ under distribution shift.
      5. Return pass/fail with metrics and example counterfactual trajectories.
    
      Modify adapter to bypass selected heads with circuit outputs.
      Roll out N episodes; compute action-KL vs original and reward delta.
      Return metrics with confidence intervals.
    
    References:
      - Matches validation in causal scrubbing literature and model replacement tests.
    """
    baseline_policy = _resolve_policy(adapter)
    circuit_policy = circuit.get("policy")
    if circuit_policy is None:
        raise KeyError("circuit must provide a 'policy' callable for swap-in validation.")
    circuit_policy = _resolve_policy(circuit_policy)

    baseline_trace = env.rollout(baseline_policy, seed=seed)
    circuit_trace = env.rollout(circuit_policy, seed=seed)

    base_probs = np.asarray(baseline_trace["probs"], dtype=np.float64)
    circ_probs = np.asarray(circuit_trace["probs"], dtype=np.float64)
    if base_probs.shape != circ_probs.shape:
        raise ValueError("Baseline and circuit probability traces must share the same shape.")

    mask = baseline_trace.get("mask")
    mask_arr = (
        np.asarray(mask, dtype=np.float64).reshape(-1)
        if mask is not None
        else np.ones(base_probs.shape[0], dtype=np.float64)
    )

    action_kl = _mean_kl(base_probs, circ_probs, mask_arr)

    base_rewards = np.asarray(baseline_trace.get("rewards", np.zeros(base_probs.shape[0])), dtype=np.float64)
    circ_rewards = np.asarray(circuit_trace.get("rewards", np.zeros(circ_probs.shape[0])), dtype=np.float64)
    reward_delta = float(np.sum(circ_rewards) - np.sum(base_rewards))

    return {"action_kl": action_kl, "reward_delta": reward_delta}


def _build_sindy_library(ps_module, library: str):
    if library == "hill+poly":
        poly = ps_module.PolynomialLibrary(degree=2, include_interaction=True)
        identity = ps_module.IdentityLibrary()
        return poly + identity
    if library == "poly1":
        return ps_module.PolynomialLibrary(degree=1, include_interaction=False)
    if library == "poly2":
        return ps_module.PolynomialLibrary(degree=2, include_interaction=True)
    return ps_module.IdentityLibrary()


def _resolve_policy(policy_like: Any) -> Callable[[np.ndarray], Dict[str, Any]]:
    if callable(policy_like):
        return policy_like
    if hasattr(policy_like, "policy") and callable(policy_like.policy):
        return policy_like.policy
    raise TypeError("Provided object cannot be interpreted as a policy callable.")


def _mean_kl(p: np.ndarray, q: np.ndarray, mask: np.ndarray) -> float:
    if p.shape != q.shape:
        raise ValueError("Probability tensors must have the same shape.")
    eps = 1e-12
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p /= p.sum(axis=-1, keepdims=True)
    q /= q.sum(axis=-1, keepdims=True)
    kl = np.sum(p * (np.log(p) - np.log(q)), axis=-1)
    if kl.ndim > 1:
        kl = np.mean(kl, axis=tuple(range(1, kl.ndim)))
    mask = mask.reshape(-1)
    if mask.size != kl.size:
        raise ValueError("Mask must align with the number of time steps.")
    if np.all(mask == 0):
        return 0.0
    return float(np.sum(mask * kl) / np.sum(mask))


def _build_default_operator_list():
    """Construct the default Kozax operator list with JAX primitives only."""
    return [
        ("+", lambda x, y: jnp.add(x, y), 2, 0.2),
        ("-", lambda x, y: jnp.subtract(x, y), 2, 0.1),
        ("*", lambda x, y: jnp.multiply(x, y), 2, 0.2),
        ("/", lambda x, y: jnp.divide(x, y), 2, 0.1),
        ("pow", lambda x, y: jnp.power(x, y), 2, 0.2),
    ]
