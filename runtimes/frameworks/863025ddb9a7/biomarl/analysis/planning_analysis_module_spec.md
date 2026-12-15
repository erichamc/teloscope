# BioMARL Analysis Module — Condensed Specification

**Status:** Draft v0.1  
**Targets:** `BioPolicy` (decomposed N1–N5) and `GenericPolicy` (single-MLP actor–critic)  
**Purpose:** Recover *strategies* and *minimal approximate circuits* from a PPO‑trained policy network by analyzing (1) input–output behavior of each agent type and (2) inter‑agent dynamics. Output a compact report with key plots and exportable circuit specifications suitable for biological analogs.
**Implementation:** Jax. In some cases where an existing and robust library provides the necessary (and performant) functionality (ex: pysindy, pysr), use that library for the given module instead.
---

## 1) Scope & Goals

- **Goals**
  1. Determine the **main strategies** agents use to solve a task.
  2. Identify **environment and agent features** the task/policy is most sensitive to.
  3. Extract **minimal circuits** (sparse graphs/equations) that approximate the policy’s internal computations and action heads.
  4. Map those circuits to simple **programmable biological motifs** (sign‑consistent, Hill‑like forms), and validate in‑silico.

- **Out of scope (v0.1)**
  - Changing training; retraining for interpretability.
  - Wet‑lab procedures; we only export abstract circuit specs.

---

## 2) System Overview

The analysis module runs **offline** on saved rollouts. It can also **instrument** live policies to capture intermediate tensors. It exposes:

```
analysis/
  capture.py          # run-time tracing and dataset logging
  interventions.py    # systematic perturbations (obs/internal/action)
  attribution.py      # gradients, IG, permutation, Sobol, active subspaces
  patching.py         # activation/path patching; causal-scrubbing tests
  probes.py           # linear/nonlinear probes; RSA/CKA
  interagent.py       # influence, credit, information flow
  graph_infer.py      # DAG discovery, TE/Granger, NRI (opt)
  dynamics_fit.py     # SINDy & symbolic regression for heads/TF
  distill.py          # interpretable policy distillation (trees)
  report.py           # plot/render; assemble the report
```

All outputs are stored under `runs/<run_id>/` with a `config.yaml` for reproducibility.

---

## 3) Compatibility Targets

### 3.1 Common Policy Interface (CPI)

Both policies are accessed via a thin **adapter** exposing a CPI:

```python
class PolicyAdapter(Protocol):
    def apply(self, params, obs_vec, tf, rec_conc, population_vec=None, rng=None) -> Dict[str, Any]:
        # Returns dict with head params, samples, value, and any intermediates.
        ...
    def intermediates(self, params, obs_vec, tf, rec_conc, population_vec=None) -> Dict[str, Any]:
        # Returns a Common Intermediate Dict (CID) described below.
        ...
    def sample_actions(self, params, obs_vec, tf, rec_conc, population_vec=None, rng=None) -> Dict[str, Any]:
        # Samples per-head actions; returns components + packed vector + logp + entropy.
        ...
```

### 3.2 Common Intermediate Dict (CID)

The analysis code assumes a CID with these (optional) keys:

| Key | Shape | Meaning | BioPolicy Source | GenericPolicy Source |
|---|---:|---|---|---|
| `obs` | (B,O) | raw observation vector | input | input |
| `tf_pre` / `tf_post` | (B,K) | TF before/after N3 | N3 in/out | proxy: actor latent or provided TF input |
| `rec_conc` | (B,R) | receptor concentrations | input | input |
| `rec_act` | (B,R) | receptor activations | N2 out | N2 out |
| `n1_mu`, `n1_ls` | (B,Σrates) | lognormal params for all rate heads | N1 | actor heads (flat) |
| `n4_mu`, `n4_ls` | (B,move) | movement head params | N4 | actor heads (move slice) |
| `n5_mu`, `n5_ls` | (B,|F|) | endocytosis head params | N5 | actor heads (endo slice) |
| `value_latent`, `value` | (B,Hv)/(B,) | value features/value | ValueFn | ValueFn |
| `logp`, `entropy` | (B,1)/(B,1) | policy stats | packer | packer |
| `packed_action` | (B,A) | flat action vector | packer | packer |

**Graceful degradation:** If a key is unavailable for a given policy, the adapter returns an empty array and downstream analyses skip tests requiring it.

### 3.3 Adapters

- `BioPolicyAdapter`: returns N2/N3/N1/N4/N5 outputs using Flax’s `capture_intermediates`.
- `GenericPolicyAdapter`: returns heads and exposes the **actor latent** before head splits (used as a TF proxy).

---

## 4) Data Model & Storage

### 4.1 TraceSpec

```yaml
TraceSpec:
  tensors:
    - obs            # (B,O)
    - tf_pre         # (B,K)
    - tf_post        # (B,K)
    - rec_conc       # (B,R)
    - rec_act        # (B,R)
    - n1_mu, n1_ls   # (B,Σrates)
    - n4_mu, n4_ls   # (B,move)
    - n5_mu, n5_ls   # (B,|F|)
    - value, value_latent
    - packed_action, logp, entropy
    - reward, done, type_id, agent_id
    - population_pack  # per-step global features if available
```

### 4.2 File Layout

```
runs/<run_id>/
  config.yaml
  traces/episodes_*.npz      # batched per-episode arrays
  metrics/                   # JSON/NPZ metrics
  plots/                     # PNG/SVG/MP4
  report/report.md           # assembled report
  export/circuit_*.yaml      # minimal circuits per type
```

---

## 5) Core Capabilities (Methods)

### 5.1 Input→Action Importance (single agent, fixed neighbors)

- **Local**: Jacobians of expected action; **Integrated Gradients** to heads/value; **DeepLIFT** (optional).  
- **Global**: **Permutation importance** (channel/groups), **Sobol’ indices** (env + agent knobs), **Active Subspaces**.  
- **Counterfactual occlusion**: zero/mean occlude; **resample‑from‑dataset**; phantom fields (swap gradients).

### 5.2 Internal Mechanism Tests (future implementations)

- **Activation & path patching**: patch N2/N3 outputs or TF subsets from “clean” into “corrupted” runs; measure action/value restoration.  
- **Causal‑scrubbing style** tests: scrub equivalence classes implied by a hypothesized circuit and test reward/behavior preservation.  
- **Sparse Autoencoders (SAEs)** on TF/latents to derive monosemantic features; link to heads via regression and patching.  
- **Representational similarity** (RSA/CKA) across seeds/types.

### 5.3 Inter‑Agent Dynamics & Credit

- **Causal influence**: counterfactually intervene on agent *i*’s action logits and measure KL shift in neighbor *j*’s policy.  
- **Credit**: COMA‑style counterfactual advantages; **Shapley Q** approximations; **Difference rewards** as baselines.  
- **Information flow**: **Transfer Entropy** (optionally PID/O‑information) among agents/types over time.

### 5.4 Strategy Discovery

- Segment trajectories with K-means (future: gp-rsLDS or other similar state space models).  
- Label segments by preconditions (obs), head activations, influence signature; verify predictability from state (aux classifier).

### 5.5 Minimal Circuit Extraction

- **Within‑agent (N3/N1/N5)**: fit sparse models
  - **SINDy (with control)** for `dTF = f(TF, RecAct)` using Hill‑like libraries.
  - **Symbolic regression (PySR)** for heads (`rates`, `p_birth` and `p_death`, `endocytosis`, `movement`).  
- **Validation**: swap‑in circuit or patch predicted activations; require fidelity thresholds (see §8).

### 5.6 Interpretable Policy Distillation

- Decision‑tree policies (MAVIPER/diff‑trees) as coarse, readable surrogates; compare fidelity and feature splits to circuit edges.

---

## 6) Analysis Routine (Turn‑key Pipeline)

### 6.1 Entry Point

```
python -m analysis.run --config configs/analysis/<exp>.yaml --run_id <ID>
```

### 6.2 Inputs

- **Adapters**: `BioPolicyAdapter` or `GenericPolicyAdapter` bound to params. Take a network as input by loading a model saved using flax/orbax.  
- **Env**: rollout config (episodes, max_steps, seeds).  
- **TraceSpec**: which tensors to capture.  
- **Eval knobs**: env/agent parameter grids for sensitivity.  
- **Fitting opts**: sparsity penalties, libraries (Hill, poly), max tree depth, etc.

### 6.3 Steps (in order)

1. **Capture**: run rollouts; persist traces.  
2. **Performance summary**: reward/time, per-type counts, survival curves, policy-flow diagram (action heads) via `viz.networks.plot_policy_flow`.  
3. **Importance (I/O)**:
   - Local: IG to heads/value; saliency sanity checks.
   - Global: permutation bars by channel/group; Sobol’ indices for env/agent knobs; Active Subspace directions + partial‑dependence plots.
4. **Internal tests**:
   - Activation/path patching for N2/N3/TF subsets; measure action/value restoration.
   - (future implementations) SAE feature discovery; ablate/patch features to test necessity.
   - Causal‑scrubbing tests for candidate circuits.
5. **Inter‑agent**:
   - Influence heatmaps by distance/type; information‑flow (TE) graphs.
   - Credit curves (COMA/Shapley/D‑reward) per type and over time.
6. **Strategy discovery**:
   - Window embedding + K-means clustering → macro‑behaviors; transition diagram; per‑strategy signature cards.
7. **Circuit extraction**:
   - SINDy/NOTEARS/PySR fits; prune for sparsity & sign consistency.
   - **Swap‑in** validation or activation‑patch validation; record fidelity metrics.
8. **Distillation**:
   - Train decision‑tree policy on dataset; compare action‑KL and reward deltas.
9. **Report**:
   - Assemble plots + tables; export `report.md`/`report.html` and per‑type `export/circuit_*.yaml`.

### 6.4 Key Plots & Tables (minimum set)

- **Perf**: reward vs step; per‑type population over time.  
- **I/O importance**: 
  - IG bar charts (per head, per channel), permutation bars; Sobol’ stacked bars; partial‑dependence for top‑k features; Active‑Subspace scatter with contours.  
- **Internal**: 
  - Patching restoration curves; edge‑localization heatmaps; SAE feature activation histograms & ablation deltas.  
- **Inter‑agent**: 
  - Influence adjacency (by distance/type); TE graph; credit allocation timelines.  
- **Strategies**: 
  - UMAP/tSNE of windows colored by cluster; strategy transition diagram; per‑strategy signature cards (preconditions, heads, influence).  
- **Circuits**: 
  - Wiring diagrams (DAG), equation tables; predicted vs actual head outputs; swap‑in fidelity (action‑KL, reward Δ).  
- **Distillation**:
  - Tree depth vs fidelity; rules for top paths.

### 6.5 Outputs

- `plots/*.png|svg`  
- `metrics/*.json` (KL/action, reward deltas, CIs)  
- `export/circuit_<type>.yaml` (graph + equations + parameters)  
- `report/report.md` (+ optional HTML via pandoc)

---

## 7) APIs (sketches)

### 7.1 Capture

```python
class Tracer:
    def __init__(self, adapter: PolicyAdapter, trace_spec: TraceSpec): ...
    def rollout(self, env, params, rng, episodes: int, max_steps: int) -> "TraceDataset": ...
```

### 7.2 Attribution

```python
def integrated_gradients(adapter, params, batch, head: str, baseline, m: int=64) -> Dict[str, float]:
    # Aggregates IG per channel/group for a chosen head/value.
    ...
def permutation_importance(eval_fn, X, metric_fn, groups: Dict[str, slice], n_repeats=16): ...
def sobol_indices(eval_fn, param_space, N: int) -> Dict[str, float]: ...
def active_subspace(jac_fn, X, top_k=2): ...
```

### 7.3 Patching & Scrubbing

```python
def activation_patch(adapter, params, trace_clean, trace_corr, nodes: list, metric="action_kl") -> PatchResult: ...
def causal_scrub(adapter, params, hypothesis: "CircuitHypothesis", traces, metric="reward") -> TestResult: ...
```

### 7.4 Inter‑Agent

```python
def influence_kl(adapter, params, batch_states, i_idx, j_idx, mode="logit_intervene") -> float: ...
def coma_credit(critic, traj) -> Dict[int, float]: ...
def shapley_credit(team_return_fn, traj, approx="kernel_shap") -> Dict[int, float]: ...
def transfer_entropy(series_i, series_j, lag=1) -> float: ...
```

### 7.5 Circuit Fitting

```python
def fit_sindy(TF, Rec, dTF, library="hill+poly", lam=1e-3) -> "SindyModel": ...
def fit_notears(X, lambda1=0.01) -> "Dag": ...
def fit_pysr(X, y, constraints=None) -> "SymbolicModel": ...
def swapin_validate(env, adapter, circuit, seed) -> Dict[str, float]: ...
```

---

## 8) Metrics, Thresholds, and Reporting

- **Fidelity (per head)**: action **KL** ≤ 0.10 (median across states).  
- **Reward gap**: Δreturn ≥ −5% vs original policy (per seed, with 95% CI overlapping 0).  
- **Sparsity**: ≤ 2 parents per TF node on average; ≤ 3 terms per head equation.  
- **Stability**: circuit edges consistent (≥70%) across 3 seeds.  
- **Scrubbing**: hypothesis‑consistent scrubs retain ≥90% reward; violating scrubs degrade ≥10%.

Reports must include: methods, configs, seeds, CIs, and caveats (e.g., missing `rec_act` in `GenericPolicy`).

---

## 9) Performance & Reproducibility

- Batch all grads/Jacobians; shard across devices when available.  
- Use fixed RNG seeding per step.  
- Bootstrap CIs over episodes/seeds; persist `config.yaml` + `git_sha` in `runs/<run_id>/`.

---

## 10) Risks & Fallbacks

- **Missing intermediates (GenericPolicy):** fall back to I/O analyses; use *probes* to synthesize proxies (actor latent → TF proxy).  
- **Saliency pitfalls:** trust only when corroborated by counterfactuals/patching.  
- **Distribution shift in occlusion:** prefer resample‑from‑dataset baselines.

---

## 11) Minimal MVP

1. Tracer + adapters (BioPolicy and GenericPolicy).  
2. IG + permutation importance + simple occlusions.  
3. Activation patching at N2/N3 (BioPolicy) / latent (GenericPolicy).  
4. Basic influence‑KL and COMA‑style deltas.  
5. SINDy fit for `dTF` and PySR TF->head (BioPolicy) and obs->head (GenericPolicy) for each action head; swap‑in validation.  
6. Report assembly with the **Key Plots** list.

---

## 12) Glossary

- **R**: number of receptor channels; **K**: TF dimension; **F**: number of world fields; **D**: spatial components (0D/1D/2D); **A**: flat action dimension.  
- **Heads**: rate heads (N1), receptor activation (N2), TF update (N3), movement (N4), endocytosis (N5).  
- **CID**: Common Intermediate Dict shared by adapters.  
- **Swap‑in validation**: replace a NN subgraph or head with the fitted circuit and re‑evaluate.
