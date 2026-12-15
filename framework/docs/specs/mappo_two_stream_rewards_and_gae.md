ƒ# MAPPO Two-Stream Rewards + Two-Stream GAE (Individual + Global)

## Summary

Replace the current “single per-agent reward + single GAE/value head” MAPPO training setup with a **two-stream** design:

- **Individual stream**: per-agent reward `rI` with **GAE terminated when that agent dies** (or its slot is reused) and when an episode ends.
- **Global stream**: per-environment reward `rG` with a **truly env-level** critic `V_G_env` and env-level GAE that **terminates only on episode boundaries** (not on agent death).

Policy optimization uses **two separately-clipped PPO surrogates** combined by a user-controlled weight `wG ∈ [0,1]`. Critic losses are weighted independently using coefficients `c_I` and `c_G` (initially `c_I = c_G`) and **value normalization is maintained separately for the individual and global critics**, updated regardless of `wG`.

This change is motivated by environments where agents **proliferate and die**, making credit assignment brittle when global signals are mixed into per-agent rewards and when GAE does not explicitly terminate at death.

---

## Goals

- Provide two reward streams per step: `rI` (per-agent) and `rG` (per-env).
- Compute **two GAE streams** with different termination logic:
  - `advI/retI`: ends at agent death/slot reuse/episode end.
  - `advG/retG`: ends at episode end only.
- Add a **global, env-level value function** `V_G_env` producing one scalar per env per timestep.
- Maintain **separate ValueNorm** statistics:
  - `ValueNorm_I[type]` for individual value targets per type.
  - `ValueNorm_G` for global env-level value targets.
  - Updates are **independent of `wG`** (i.e., global stats still update even if `wG=0`).
- Use **separate critic coefficients** `c_I` and `c_G` (not tied to `wG`), with an initial default of `c_I = c_G`.
- Keep dead agents from corrupting individual advantages by ensuring **GAE termination at death**.

---

## Non-Goals

- Redesign the environment dynamics, slotting scheme, or agent lifecycle bookkeeping.
- Add centralized training across types beyond the global critic (types remain independently-parameterized actor-critics unless explicitly changed later).
- Prescribe a specific global feature set beyond the minimum needed to compute `V_G_env`.
- Tune hyperparameters or provide a “best” annealing schedule for `wG` (only define the interface and semantics).

---

## Current State (Relevant)

### Reward computation today

- The environment exposes `env._compute_rewards(state)` which returns a dict `{agent_name: reward_scalar}`.
- `biomarl/rewards/compose.py::compose_rewards(...)` mixes what are conceptually “global” and “individual” signals into a single scalar **per agent**.

### MAPPO training today

In `biomarl/train/mappo.py`:

- Per type `t`, rollouts store `rewards[t]` with shape `[T, E, N_t]`.
- MAPPO computes **one** GAE stream per type using:
  - `traj_t.rewards` (single scalar reward per slot)
  - one critic head `v` from the policy (`GenericPolicy.value_fn`)
  - a termination mask that currently does **not** represent “agent died” (it’s primarily episode reset / slot continuity).
- PPO uses one clipped surrogate with that single advantage.
- Value normalization is a single `ValueNormState` per type, tied to the single return stream.

---

## Proposed Design (High-Level)

We introduce two reward streams and two advantage streams:

1. **Individual stream** (per agent slot):
   - Reward: `rI[k,e,n]`
   - Critic: `V_I[k,e,n]` (existing per-agent critic head)
   - GAE: `advI[k,e,n]`, `retI[k,e,n]`
   - Termination: agent death, slot reuse, or episode end

2. **Global stream** (per environment):
   - Reward: `rG[k,e]`
   - Critic: `V_G_env[k,e]` (new, one scalar per env)
   - GAE: `advG[k,e]`, `retG[k,e]`
   - Termination: episode end only

Actor learning uses both streams simultaneously (weighted by `wG`), while both critics are trained independently with coefficients `c_I`, `c_G`, independent of `wG`.

---

## Notation and Shapes

To avoid collision with “type” naming:

- `k ∈ {0..T-1}` is the rollout time index (horizon step).
- `e ∈ {0..E-1}` is the vectorized environment index.
- `type ∈ Types_trainable` is an agent type string (e.g. `"predator"`).
- `n ∈ {0..N_type-1}` is the agent slot index for that type.

Tensors:

- Individual (per type):
  - `rI_type[k,e,n]`: individual rewards, shape `[T,E,N_type]`
  - `V_I_type[k,e,n]`: individual values, shape `[T,E,N_type]`
  - `advI_type[k,e,n]`, `retI_type[k,e,n]`: shape `[T,E,N_type]`
  - `alive_type[k,e,n]`: whether slot is alive at the start of step `k`, shape `[T,E,N_type]`
  - `life_id_type[k,e,n]`: slot lifecycle id, shape `[T,E,N_type]`
  - `alive_last_type[e,n]`, `life_id_last_type[e,n]`: bootstrap-time state at `k=T`

- Global (env-level, shared across all types):
  - `rG[k,e]`: global reward, shape `[T,E]`
  - `V_G_env[k,e]`: global env value, shape `[T,E]`
  - `advG[k,e]`, `retG[k,e]`: shape `[T,E]`
  - `done_env[k,e]`: episode boundary flag after the transition at step `k`, shape `[T,E]`
  - `V_G_last[e]`: bootstrap global value at `k=T`, shape `[E]`

---

## Environment Reward Interface

### Required outputs per transition

The training loop must have access to both:

1. Individual per-agent rewards (same granularity as today).
2. A global per-env reward `rG` that is **not defined per agent**.

### Proposed API

Keep `_compute_rewards` for individual, add `_compute_global_reward`

- `env._compute_rewards(state) -> dict`
- `env._compute_global_reward(state) -> scalar`

The implementation choice should prioritize JAX-compatibility (pure functions, vmappable, jit-friendly).

### Reward term scoping

To avoid reintroducing implicit mixing, reward composition should support declaring terms as:

- **individual**: contributes to `rI` only
- **global**: contributes to `rG` only

Broadcasting a global reward into every agent’s `rI` should be avoided.

---

## Episode Boundary Semantics (`done_env`)

The global stream (and any cross-episode bootstrapping) needs an explicit env-level termination signal:

- `done_env[k,e] = True` if the transition at step `k` ends the episode for env `e`.

**Fixed-horizon episodes (training from initial state only)**:

- Each update resets the environment to the initial state **before** collecting the rollout.
- Episodes **always terminate on the final timestep of the rollout horizon**.
- `done_env[k,e] = (k == T-1)` regardless of agent death.

This ensures that all training data comes from episodes that begin at the initial state, and both `advG` and
`advI` do not propagate across update boundaries.

---

## Global Critic (`V_G_env`) Specification

### Output

- `V_G_env[k,e]` is a scalar predicting the (discounted) global return from env state at `(k,e)`.
- Only **one** value per env per timestep is computed (not per agent, not per type).

### Inputs

At minimum, `V_G_env` must consume an env-level feature vector. Recommended minimal implementation:

- Use `env.population_pack(state)` (already present in training code paths) as the input feature vector per env.

Optionally extend with additional env-level summaries (fields, resources, etc.) if needed later.

### Parameterization and training state

- `V_G_env` has its own parameters and optimizer state (a separate TrainState from the per-type policies).
- `ValueNorm_G` is owned by the global critic state and updated from `retG`.

---

## Individual Critic (`V_I`) Specification

Per type, we retain an individual per-agent value function:

- `V_I_type[k,e,n]` predicts individual returns from that agent-slot’s observation (and any additional value inputs already used today, e.g. population features).
- `ValueNorm_I[type]` is maintained per type (as today), but now it is explicitly tied to the **individual** return stream `retI_type`.

If desired later, the individual and global critics can share a trunk; this spec does not require that.

---

## Two-Stream GAE

### Global GAE (env-level)

Define bootstrap values:

- `V_G_tp1[k,e] = V_G_env[k+1,e]` for `k < T-1`
- `V_G_tp1[T-1,e] = V_G_last[e]`

Define the not-done mask:

- `not_done_G[k,e] = 1 - done_env[k,e]`

Temporal-difference residual:

```
δG[k,e] = rG[k,e] + γ * not_done_G[k,e] * V_G_tp1[k,e] - V_G_env[k,e]
```

GAE recursion (backwards in time):

```
advG[k,e] = δG[k,e] + γ * λ * not_done_G[k,e] * advG[k+1,e]
retG[k,e] = advG[k,e] + V_G_env[k,e]
```

### Individual GAE (per type, per slot)

Define bootstrap values:

- `V_I_tp1[k,e,n] = V_I_type[k+1,e,n]` for `k < T-1`
- `V_I_tp1[T-1,e,n] = V_I_last_type[e,n]`

Define survival/continuity terms:

- `alive_tp1[k,e,n] = alive_type[k+1,e,n]` for `k < T-1`, else `alive_last_type[e,n]`
- `life_id_tp1[k,e,n] = life_id_type[k+1,e,n]` for `k < T-1`, else `life_id_last_type[e,n]`
- `continuity[k,e,n] = 1{ life_id_type[k,e,n] == life_id_tp1[k,e,n] }`
- `survive[k,e,n] = alive_tp1[k,e,n] * continuity[k,e,n]`

Define not-done mask:

- `not_done_I[k,e,n] = survive[k,e,n] * (1 - done_env[k,e])`

Temporal-difference residual:

```
δI[k,e,n] = rI_type[k,e,n] + γ * not_done_I[k,e,n] * V_I_tp1[k,e,n] - V_I_type[k,e,n]
```

GAE recursion (backwards in time):

```
advI_type[k,e,n] = δI[k,e,n] + γ * λ * not_done_I[k,e,n] * advI_type[k+1,e,n]
retI_type[k,e,n] = advI_type[k,e,n] + V_I_type[k,e,n]
```

This guarantees that **individual advantage does not propagate beyond agent death** (because `alive_tp1=0` implies `not_done_I=0`).

---

## Advantage Normalization

Advantage normalization is performed **separately** for the two streams due to different shapes and masks.

### Individual advantage normalization

For each type:

- Normalize `advI_type` over samples where `alive_type[k,e,n] = 1` (and optionally also where `mask_alive` is enabled).
- This matches the semantics “only alive actions should contribute”.

### Global advantage normalization

- Normalize `advG` over env-level samples `(k,e)`.
- Recommended mask: `maskG[k,e] = 1{ env has any alive agent at time k }` to avoid including “empty but about to reset” artifacts if they exist in the rollout collector.
  - If such artifacts do not exist (or are explicitly handled), `maskG = 1` is acceptable.

---

## Value Normalization (ValueNorm)

Maintain two ValueNorm streams:

1. **Individual ValueNorm per type**: `ValueNorm_I[type]`
2. **Global ValueNorm**: `ValueNorm_G`

### Update independence from `wG`

ValueNorm updates and critic training must be executed **regardless of `wG`**:

- Even if `wG = 0` (purely individual actor), still update `ValueNorm_G` and train `V_G_env` using `retG`.
- Even if `wG = 1` (purely global actor), still update `ValueNorm_I[type]` and train `V_I_type` using `retI_type`.

### Masks for updating normalization statistics

- For `ValueNorm_I[type]`: use `alive_type[k,e,n]` (or the configured “alive mask” convention) as the update mask.
- For `ValueNorm_G`: use `maskG[k,e]` (see above).

---

## PPO Objective (Two Surrogates, Separate Clipping)

Let:

- `logp_old[k,e,n]`: log-prob of sampled action under the behavior policy
- `logp_new[k,e,n]`: log-prob under the current policy
- `ratio[k,e,n] = exp(logp_new - logp_old)`
- `ratio_clip[k,e,n] = clip(ratio, 1-ε, 1+ε)`
- `maskA_type[k,e,n]`: actor mask (typically `alive_type[k,e,n]` if `mask_alive=True`, else `1`)

Broadcast global advantage to agent slots:

- `advG_bcast_type[k,e,n] = advG[k,e]`

(And always apply `maskA_type` when aggregating so dead slots do not contribute.)

Compute two PPO surrogates with **separate min/clipping**:

```
S_I[k,e,n] = min(ratio[k,e,n] * advI_type[k,e,n], ratio_clip[k,e,n] * advI_type[k,e,n])
S_G[k,e,n] = min(ratio[k,e,n] * advG_bcast_type[k,e,n], ratio_clip[k,e,n] * advG_bcast_type[k,e,n])
```

Combine with `wG ∈ [0,1]`:

```
L_actor_type = - (1 - wG) * E_masked[S_I] - wG * E_masked[S_G]
```

where `E_masked[·]` is the mean under `maskA_type` (sum divided by mask sum + eps).

Entropy regularization remains unchanged and is added as today.

---

## Critic Losses (Separate Coefficients `c_I`, `c_G`)

Critic losses are **not coupled to `wG`**.

### Individual critic loss (per type)

Use the existing value loss structure (optionally value-clipped), but applied to `V_I_type` vs `retI_type`.

Let `L_value_I_type` be that loss (masked by alive slots).

### Global critic loss (env-level)

Compute `L_value_G` over `(k,e)` samples using `V_G_env` vs `retG`.

This loss is **not per type**. It is computed once per update step.

### Coefficients

Introduce two independent coefficients:

- `c_I`: weight for the individual critic loss
- `c_G`: weight for the global critic loss

Initial default: `c_I = c_G` (start equal).

Total objective (conceptual):

```
L_total = Σ_type [ L_actor_type + c_I * L_value_I_type + L_entropy_type ]
          + c_G * L_value_G
```

Implementationally, this corresponds to:

- Updating each type’s policy/individual-critic parameters using that type’s gradients.
- Updating the global critic parameters using gradients from `L_value_G`.

---

## Configuration Surface (Proposed)

Add to the training config (e.g. `MAPPOConfig` and the YAML training defaults):

```yaml
# Two-stream toggle
use_two_stream_rewards: true

# Actor mixing
wG: 0.5
wG_schedule:
  enabled: false
  kind: linear  # or: cosine, sigmoid
  start: 0.0
  end: 1.0
  steps: 1_000_000
  # cosine uses a half-cosine ramp between start and end
  midpoint: 0.5   # optional sigmoid midpoint as a fraction of schedule progress
  steepness: 3.0 # optional sigmoid sharpness; larger is steeper

# Critic weights (independent of wG)
c_I: 0.5
c_G: 0.5  # start equal to c_I

# (Optional) separate value clipping for global critic
value_clip_eps_global: 0.2
value_clip_eps_individual: 0.2

# Normalization
use_value_normalization: true
normalize_advantages_individual: true
normalize_advantages_global: true
```

Backwards-compatibility mode:

- If `use_two_stream_rewards=false`, treat:
  - `rI = existing per-agent reward`
  - `rG = 0`
  - reduce to the previous single-stream behavior when `wG=0`.

---

## Logging / Diagnostics (Recommended)

Log separately for global and individual:

- Advantage mean/std (masked appropriately).
- ValueNorm running mean/variance for both streams.
- Critic losses `L_value_I_type` and `L_value_G`.
- Explained variance for both critics (global explained variance computed over `(k,e)`).
- Actor loss components:
  - `actor_loss_I_type`, `actor_loss_G_type`, and combined `actor_loss_type`.
- Effective `wG` (after scheduling).

---

## Test Plan (High-Value Coverage)

1. **GAE termination at death (individual stream)**:
   - Construct a rollout where an agent dies at `k+1` and has non-zero rewards afterward.
   - Verify `advI[k]` does not include contributions from `k+1..` once `alive_tp1=0`.

2. **Global stream independence from death**:
   - Create a rollout where an agent dies but global rewards continue.
   - Verify `advG` continues across that death (only stops at `done_env`).

3. **Broadcast semantics**:
   - Verify that `advG_bcast` matches `advG` for alive slots and is ignored for dead slots via masking.

4. **ValueNorm updates independent of wG**:
   - Run one update step with `wG=0` and confirm `ValueNorm_G` and `L_value_G` still update.
   - Run one update step with `wG=1` and confirm `ValueNorm_I[type]` and `L_value_I_type` still update.

---

## Migration Notes

- Environments and reward composition must be updated (or wrapped) to provide both `rI` and `rG`.
- Reward configs should be updated to explicitly mark reward terms as global vs individual, instead of implicitly mixing them into per-agent scalars.
- Existing runs can be reproduced by setting `use_two_stream_rewards=false` or by setting `wG=0` and defining `rI` to match the legacy reward.
