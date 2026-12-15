---
name: task-evaluator
description: Evaluate a BioMARL/Teloscope task definition for reward validity, learnability, provenance readiness, and alternatives. Use only when the user explicitly asks to evaluate, critique, audit, or recommend improvements; do not invoke during ordinary creation, variant editing, or launch.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Task Evaluator

## Explicit-only boundary (highest-priority contract)

This is an opt-in advisory review. Do not infer evaluation from a semantic
variant change, new baseline, or launch. It does not gate dev preparation,
canonicalization, or task completion, and it does not mutate the task unless
the user separately asks for implementation. Keep scientific findings separate
from mechanical provenance readiness; a dev task need not have canonical locks.

## Overview
Use this skill to evaluate whether a BioMARL task setup is likely to learn the intended behavior before launching large experiment cycles. Focus on reward correctness, configuration feasibility, and high-value alternative environment regimes.

## Inputs
- `TASK_ROOT` (recommended): task capsule root containing manifests, lock, configs, tests, and provider code.
- `FRAMEWORK_ROOT` (recommended): adjacent BioMARL checkout.
- `TASK_SPEC` (required): natural-language task objective, intended behaviors, and success conditions.
- `REWARD_SPEC` (optional): plain-language reward term descriptions or structured reward definitions.
- `EXPERIMENT_YAML` (optional): preferably `<TASK_ROOT>/configs/<variant>.yaml`.
- `HYDRA_CONFIG` (optional): `experiment=<name>` with override list/file.
- `RUNNER_COMMAND_FILE` (optional): task-owned launch request or retained history command.

At least one of `REWARD_SPEC`, `EXPERIMENT_YAML`, `HYDRA_CONFIG`, or `RUNNER_COMMAND_FILE` must be provided.

## Input Normalization
Normalize to the most concrete representation available before analysis.

### Path A: TASK_SPEC + REWARD_SPEC
1. Parse the task objective and success criteria.
2. Translate reward terms into explicit optimization targets, affected types, and expected behavioral direction.
3. Mark unknown implementation details as assumptions and carry them into the final risk section.

### Path B: TASK_SPEC + EXPERIMENT_YAML
1. Read the YAML directly.
2. Extract world, type, observables, actions, perturbations, and rewards.
3. Analyze using BioMARL config semantics plus any explicitly requested task provider. Run from the task's private environment when external rewards or Hydra choices are present.

### Path C: TASK_SPEC + Hydra-style config
Resolve the final effective config first:

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python <FRAMEWORK_ROOT>/scripts/validate_runner_config.py --config-dir <FRAMEWORK_ROOT>/configs --yaml experiment_file=<TASK_ROOT>/configs/<variant>.yaml <overrides>
```

This validates the runner config without importing the full training entrypoint, then prints the composed config YAML. Analyze the resulting `experiment` and `training` blocks, not only the base config.

### Path D: TASK_SPEC + runner command file
1. Parse the command file and extract `experiment=<name>` and all relevant overrides.
2. First validate the original launch command with:

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python <FRAMEWORK_ROOT>/scripts/prevalidate_hpc_runner_command.py --command "<RUN_COMMAND>"
```

3. Re-run the config-printing command from Path C using the extracted `experiment=<name>` and overrides.
4. Analyze the resulting configuration.

If both YAML and overrides are provided, prefer the resolved config representation.

Run validation commands with cwd set to `TASK_ROOT`. Use an absolute task path with `experiment_file=` when the validator is explicitly pointed at BioMARL's config directory. A packaged stable choice may instead use its namespaced `experiment=teloscope/<choice>`.

## Evaluation Workflow
Perform all three analyses below and keep conclusions tied to explicit evidence from input artifacts.

### 0. Capsule and Provenance Readiness
- Validate task identity and globally unique provider/config namespaces.
- Confirm `framework.lock.json` supplies every capability required by `task.yaml` and matches the adjacent framework under evaluation.
- Resolve the data manifest; stale digests and missing tracked inputs are blockers.
- Confirm task-specific code lives in the task package and generic environment extensions live in the recorded BioMARL clone rather than private monkeypatches.
- Confirm planned launches use task-owned environment/output roots and the installed `biomarl-train` entrypoint.

### 1. Reward Viability and Failure Modes
Assess whether optimization can plausibly produce the intended behavior.

- Check objective alignment between task goals and each reward term.
- Check global optimum directionality: would maximizing terms push toward desired behavior?
- Check unsupported or misaligned terms/fields/species/groups.
- Check sign/scope mistakes (individual vs global scope, penalties vs rewards).
- Identify likely reward hacks or degenerate policies that maximize reward without solving the biological intent.
- Flag brittle dependency chains where success depends on unobserved or weakly coupled intermediates.

### 2. Environment/Experiment Learnability
Assess whether the environment gives agents the minimal means to solve the task.

- Verify required actions are enabled (movement, proliferation/death, secretion/surface modulation, receptor control, transdifferentiation).
- Verify observability sufficiency for coordination pathways used by the task (field, gradient, contact, contactdir, self-state, population signals).
- Check contact density and interaction reach sanity relative to world size, initial counts, contact radius, and neighbor limits.
- Check movement and interaction scale sanity (e.g., vmax, dt, drag, world dimensions/boundaries, contact radius).
- Check whether perturbations or static actions dominate/erase policy signal.
- Distinguish strictly impossible tasks from merely difficult tasks.

When analyzing environment learnability, explicitly answer these sub-questions:

1. Internal state and persistence:
- Check whether the task requires agents to maintain internal state over time.
- Check whether the current configuration provides a persistence mechanism (agent-internal memory/state variables, persistent world fields, or population-level memory via other agents).
- If no direct internal persistence exists, assess whether the world or multi-agent interaction dynamics can act as a reliable persistent or semi-persistent memory substrate.

2. Biologically plausible constraints and reward shaping:
- Identify the most natural biological constraint that could simplify reward incentives for the task.
- Check whether current reward terms include those constraints (for example motion/energy costs or secretion/production costs) and whether weights are balanced against task-driving terms.
- Check schedule implications for these constraints (high early vs late, increasing over training vs constant) and whether the schedule matches exploration needs and realism goals.

3. Diffusion/decay signaling dynamics:
- Check whether configured diffusion and decay rates for secreted factors can saturate the environment over a rollout, especially given world size, secretion rates, and horizon.
- Assess whether saturation would erase temporal signaling information needed for the task and whether that harms the intended or possible communication channels.

4. Variability and robustness:
- Enumerate configuration and initialization variability sources (initial counts/positions, perturbations, stochastic births/deaths, mutations, exogenous functions).
- Judge whether each source improves generalizable learning robustness or destroys essential task information.
- Identify the boundary where variability shifts from beneficial robustness pressure to task impossibility.

5. Symmetry breaking and learning diversity:
- Check whether the environment is overly symmetric such that all trainable agents receive nearly identical observations and learning signals.
- Assess whether existing symmetry-breaking sources are sufficient (heterogeneous initialization, mutations, stochastic perturbations, exogenous fields, fixed untrainable helper types, boundary/geometry effects).
- If symmetry is likely to block specialization or role formation, propose minimal additional symmetry-breaking structures that preserve biological plausibility.

6. Initialization/reset-state viability:
- Analyze what information and structure is available at reset and whether it is sufficient for agents to transition into a task-solving steady state.
- Check whether initial field values, untrainable agents with static actions, or seeded heterogeneity are needed to bootstrap the intended policy behavior.
- Assess whether agents have adequate action authority to move from the initial state to a successful regime, or whether dynamics trap them in non-informative states.
- Evaluate whether reward burn-in should be used so policies can establish required state before being scored on steady-state objectives.

### 3. Alternative Qualitative Configurations
Propose multiple distinct setup regimes that could solve the task in different ways.

- Provide at least two qualitatively different environment regimes.
- Explain how each regime changes coordination strategy and biological interpretation.
- Identify critical experiment knobs to prioritize (density, mobility, contact radius, observables, reward term weights/permissivity/targets, perturbation intensity, environment size/grid scale).
- Prioritize regimes that preserve discovery freedom and avoid over-prescribing mechanism.

## Output Format
Return a narrative report with these exact section titles:

### Capsule and Provenance Assessment
Explain whether the task can be reproduced and launched from its isolated workspace, including manifest, lock, provider, and path blockers.

### Reward Assessment
Explain whether the reward design can drive the intended task, with likely failure modes and reward-hack risks.

### Learnability Assessment
Explain whether the environment and agent interfaces make the task solvable, including hard blockers vs soft difficulty factors.

### Alternative Environment Regimes
Describe at least two qualitatively distinct setup regimes, why they differ biologically, and what each tests.

### Prioritized Recommendations
Provide an ordered set of concrete changes (highest priority first) with brief rationale and expected impact.

### Open Risks / Unknowns
List assumptions, missing data, and unresolved risks that could change conclusions.

## Limitations and Escalation
- If only `TASK_SPEC` is provided and no reward/config details exist, return a provisional assessment and explicitly call out uncertainty.
- If reward semantics are ambiguous, state the ambiguity and provide branch-specific conclusions.
- If config details conflict with task requirements, explicitly mark impossible conditions and recommend the minimum required fixes.
- If evidence is insufficient to rank alternatives confidently, provide two or three targeted follow-up checks to reduce uncertainty before launch.
