# `marl_env` Mechanics

## Overview

BioMARL is a config-first multi-agent reinforcement-learning framework: experiment
configuration selects a world, agent types, action and observation spaces,
perturbations, and rewards; policies then act in batched JAX rollouts that learners
use for optimization. `BioMAREnv` is the simulator boundary in that pipeline. It
turns configured mechanics and per-agent actions into the next biological and
physical state, then exposes observations, event snapshots, and reward/critic
signals to the task and training layers. Task-specific objectives and policy or
trainer architecture sit outside the mechanics described here.

This document is a source-aligned reference for that transition system and its
core mathematical formulations. Its contents progress from:

- the [source map](#source-map), [notation](#mathematical-conventions), and exact
  [per-step execution order](#per-step-composition);
- [state and initialization](#1-state-slots-and-initialization), [action
  constraints](#2-action-decoding-and-rate-constraints), [intracellular
  dynamics](#3-agent-internal-dynamical-system), [lifecycle
  events](#4-birth-death-differentiation-and-lineage), and [mutation
  mechanics](#5-mutation-mechanics);
- [physical movement](#6-physical-interaction-and-movement), [sensing and
  observations](#7-contact-sensing-field-sampling-and-observations), [field
  transport](#8-field-diffusion-decay-efflux-and-uptake), [perturbations and
  noise](#9-field-perturbations-and-field-noise), and [exogenous
  functions](#10-exogenous-field-functions);
- the [reward- and training-facing derived
  interfaces](#11-reward-and-training-facing-derived-interfaces) produced from
  simulator state.

Last reconciled on 2026-08-14 against `b7dc9f7`, including environment changes
after the prior 2026-07-28 revision at `370fa01`. The primary scope is simulator
state and transitions. Training-facing views derived by the environment are also
listed where they expose or summarize simulator state; policy and trainer
architecture remain outside the census.

## Source Map

- Environment adapter and step composition: `biomarl/envs/adapter/marl_env.py`
- Step execution planning: `biomarl/envs/adapter/execution_plan.py`
- State-dependent lifecycle action scoring: `biomarl/envs/core/action_scoring.py`
- State containers: `biomarl/envs/core/state.py`
- Biochemical update equations: `biomarl/envs/core/biochem_update.py`
- Field solvers and gradients: `biomarl/envs/core/fields.py`
- Contact reducers: `biomarl/envs/core/contacts.py`
- Neighbor geometry: `biomarl/envs/core/neighbors.py`
- Exogenous field functions and surface-density pseudo-fields:
  `biomarl/envs/core/exogenous.py`
- Config schema: `biomarl/config/schemas.py`
- Lifecycle timing helpers: `biomarl/utils/lifecycle.py`
- Reward signal planning: `biomarl/envs/adapter/reward_signals.py`
- Packed reward composition and provider registry:
  `biomarl/rewards/compose.py`, `biomarl/rewards/registry.py`
- Population-summary layouts: `biomarl/envs/adapter/population_features.py`
- Compact focal-agent critic features: `biomarl/envs/adapter/critic_features.py`

## Mathematical Conventions

The equations below use $n$ for the environment-step index and
$\Delta t$ for the environment or configured field-substep duration. For a
scalar $z$, define

$$
[z]_+ = \max(z,0),
\qquad
\operatorname{clip}(z;a,b)=\min(\max(z,a),b).
$$

The indicator $\mathbb{1}[P]$ is one when proposition $P$ is true and zero
otherwise. Agent indices are $i,j$, biochemical or field channels are $c$,
and spatial-grid indices are $\mathbf{g}$. For a $p$-dimensional spatial
world, let $L_d$ and $N_d$ be the physical length and grid count along axis
$d$. The physical voxel lengths are

$$
h_d=\frac{L_d}{N_d}.
$$

One-dimensional worlds use $h=h_1$. Two-dimensional worlds require equal
physical voxel lengths, $h_1=h_2=h$, although the world and grid need not be
square. The voxel measure is $V_h=h^p$; in 0D, $V_h=1$. A world-field value
$F_c(\mathbf g)$ is a concentration, so its integrated physical amount is

$$
M_c=V_h\sum_{\mathbf g\in\mathcal G}F_c(\mathbf g)
$$

in a spatial world and $M_c=F_c$ in 0D. Unless a different distribution is
written explicitly, all stochastic draws are independent conditional on the
environment PRNG state. Algebraically equivalent implementation details and
guards used only for numerical stability are intentionally omitted.

## Per-Step Composition

`step_core` composes one simulator step in this order:

1. Decode per-type action packs, apply lifecycle mutation pins and static
   overrides, apply persistent action-scale mutations, clamp rates/velocity,
   and apply optional machinery caps.
2. Apply spatial mechanics from active velocity plus contact forces.
3. Update surface ligands, secreted internal state, receptors, receptor
   activation storage, and TFs.
4. Deposit secreted efflux into fields and remove endocytosis uptake.
5. Apply policy death, policy birth, stem-mode differentiation births, and
   replacement differentiation.
6. Advance division/death timers and reset newborn/parent division timers.
7. Diffuse and decay fields, either once per env step or through configured
   field substeps.
8. Apply non-policy perturbations: susceptibility death, perturbation death,
   spontaneous births, perturbation proliferation, mutations, and transient
   population pulses, including optional one-shot lifecycle-mutant introduction.
9. Increment `step_idx`, apply exogenous field functions when not substepping,
   apply scheduled field perturbations, apply environment/spatial field noise,
   retain transition-event snapshots, and rebuild observation/reward caches.

## 1. State, Slots, And Initialization

| Component | Mechanics |
|---|---|
| Fixed-capacity populations | Each type has `max_agents` fixed slots. Alive slots are tracked by `alive`, `alive_count`, packed `alive_idx`, and a `FreeList` stack for recycled slots. |
| Lineage metadata | Each slot stores `life_id`, `clone_id`, and `parent_id`; mutation events start new clone IDs. |
| Initial alive count | Per type, reset samples from `[min_initial, max_initial]`, uses `init_count`, or defaults to zero-to-capacity rules. |
| Initial position | 0D gives empty coordinates. Spatial worlds support `uniform`, `point`, `box`, and 2D `annulus`, with random or equal spacing where applicable. A population can be apportioned across multiple weighted placement regions, and positions can be mirrored by configured symmetry axes. |
| Initial velocity | All velocities initialize to zero. |
| Cell radius | Resolved from biophysical constraints, explicit `physics.cell_radius`, or the spatial default $r=\tfrac12 r_{\rm contact}$. |
| Receptor initialization | Receptor concentration starts near 1.0 with uniform jitter in `[-0.1, 0.1]`. |
| TF initialization | Modes: `orthogonal_by_type`, `random_by_type`, `random_by_agent`, `maximally_spaced_by_agent`, and `proportional` to a reset-time field value. The maximally spaced mode samples a balanced Gaussian mixture around deterministic state means. |
| World field initialization | Per field: `zero`, `one`, `random`, `proportional` to live population fraction, or ranged scalar from `init_min/init_max` with optional integer sampling. |
| Numerical state precision | Surface, secreted, receptor, receptor-activation, and TF state initialize and update in FP32; biochemical mutation buffers use the same dtype. Spatial positions, velocities, active velocities, and cell radii also use FP32. The environment state dtype is not configurable. |
| Dead-slot zeroing | Numeric and mutation payloads are zeroed for dead slots; alive flags and freelist metadata carry slot availability. |

### Initialization equations

When a type supplies an inclusive initial-count interval, its live count is

$$
N_0 \sim \operatorname{DiscreteUniform}
\{N_{\min},N_{\min}+1,\ldots,N_{\max}\}.
$$

For uniform whole-world placement and random box placement, coordinates are
sampled as

$$
x_{i,d}\sim\mathcal U(0,L_d),
\qquad
x_{i,d}^{\rm box}\sim\mathcal U(\ell_d,h_d),
$$

while point placement sets $\mathbf x_i=\mathbf p$. A random 2D annulus uses
area-uniform radius and uniform angle,

$$
u_i\sim\mathcal U(0,1),
\qquad
r_i=\sqrt{r_{\min}^2+u_i(r_{\max}^2-r_{\min}^2)},
\qquad
\theta_i\sim\mathcal U(0,2\pi),
$$

$$
\mathbf x_i
=\mathbf c+r_i(\sin\theta_i,\cos\theta_i)
\pmod{\mathbf L}.
$$

Equal annulus spacing instead uses
$r_i=(r_{\min}+r_{\max})/2$ and $\theta_i=2\pi i/N$. Equal box spacing
places agents at cell centers of an aspect-ratio-matched regular grid.

For placement-region fractions $f_r$ with $\sum_r f_r=1$, the initial
allocation begins with

$$
\widetilde N_r=f_rN_0,
\qquad
N_r=\lfloor\widetilde N_r\rfloor,
$$

then assigns the remaining $N_0-\sum_rN_r$ slots to the regions with the
largest fractional remainders. A configured symmetry reflection along axis
$d$ applies one episode-level Bernoulli draw and, when selected, maps

$$
x_{i,d}'=L_d-x_{i,d}.
$$

Each receptor concentration is initialized independently as

$$
R_{i,c}(0)=1+\epsilon_{i,c},
\qquad
\epsilon_{i,c}\sim\mathcal U(-0.1,0.1).
$$

For a world field using proportional initialization, the uniform initial value
is four times the live fraction across all configured slots:

$$
F_c(\mathbf g,0)
=4\frac{\sum_t N_{t,0}}{\sum_t N_{t,\max}}.
$$

For proportional TF initialization from a uniform source field $F_s$, every
TF coordinate receives

$$
T_{i,k}(0)=\operatorname{clip}
\!\left(\frac{F_s(0)}{F_{s,\max}};0,1\right).
$$

For `orthogonal_by_type`, eligible types receive distinct standard-basis
vectors. `random_by_type` draws one vector uniformly from $[0,1]^{d_{\rm TF}}$
and broadcasts it across the type, whereas `random_by_agent` draws one such
vector independently per slot.

For `maximally_spaced_by_agent`, let $K>1$ be the requested number of states
and let $\mathbf r_1,\ldots,\mathbf r_K$ be centered raw state vectors. They
form a regular simplex when $K\le d_{\rm TF}+1$. When a simplex cannot fit,
the implementation uses equally spaced points for $d_{\rm TF}=1$ and a
deterministic symmetric real-Fourier embedding for $d_{\rm TF}>1$. Define

$$
A=\max_{j,k}|r_{j,k}|,
\qquad
\delta=\min_{j\ne\ell}\lVert\mathbf r_j-\mathbf r_\ell\rVert_2,
\qquad
\beta=\frac{1/2}{A+\delta/2}.
$$

The state means and agent samples are

$$
\boldsymbol\mu_j=\frac12\mathbf 1+\beta\mathbf r_j,
\qquad
\mathbf T_i(0)=\operatorname{clip}\!\left(
\boldsymbol\mu_{z_i}+\sigma_{\rm TF}\boldsymbol\xi_i;
\mathbf0,\mathbf1
\right),
\qquad
\boldsymbol\xi_i\sim\mathcal N(\mathbf0,I).
$$

A random permutation of the $K$ state labels is cycled across agents, so each
state receives either $\lfloor N/K\rfloor$ or $\lceil N/K\rceil$ samples.
For $K=1$, the sole mean is $\tfrac12\mathbf1$.

## 2. Action Decoding And Rate Constraints

| Component | Mechanics |
|---|---|
| Action head alignment | Action heads are decoded per type, aligned from configured channel lists into full surface/secreted/receptor arrays, and masked by `alive`. |
| Static action overrides | `static_actions` replaces configured channels. For untrainable, non-policy-driven types, all action heads are zero before static overrides. |
| Action-scale mutation | Persistent per-channel mutation values multiply aligned production, decay, release, receptor, and endocytosis rates after static overrides and before clipping or machinery limits. |
| Rate caps | Production, decay, secreted release, field endocytosis, and velocity are clipped to resolved per-type caps. |
| Velocity cap | Active velocity is clipped independently per coordinate to the resolved interval; this is not a vector-norm cap. |
| Random movement | When random movement is enabled, each active-velocity coordinate is sampled independently from a symmetric uniform interval determined by the movement scale and velocity cap. |
| Machinery soft caps | Optional production, secretion, and endocytosis capacities apply a Hill-like load scale to scoped rates. An optional `channels` list scopes both capacity and interference; unlisted rates pass through unchanged. |
| Production/secretion diversity interference | Scoped production or release rates receive a concentration penalty based on the squared fractional demand. Receptor production can share production capacity but is excluded from the production-diversity penalty. |
| Stress reporter | The reporter is the capacity-normalized effective production demand, clipped to the unit interval. It can overwrite one surface or secreted channel; a secreted reporter can also be released to a field at a fixed rate. |

### Action scaling, clipping, and machinery equations

For a channel with decoded rate $r_c$, static override $r_c^{\rm static}$,
static mask $s_c\in\{0,1\}$, action-scale mutation mask
$m_c\in\{0,1\}$, and stored mutation multiplier $a_c$, the value before
the ordinary rate cap is

$$
\widetilde r_c
=\left[s_c r_c^{\rm static}+(1-s_c)r_c\right]
 \left[m_c a_c+(1-m_c)\right],
\qquad
r_c^{\rm cap}=\operatorname{clip}(\widetilde r_c;0,r_{c,\max}).
$$

The velocity head is clipped componentwise,

$$
v^{\rm active}_{i,d}
=\operatorname{clip}(v^{\rm raw}_{i,d};-v_{\max},v_{\max}),
$$

whereas random movement replaces the raw head with

$$
v^{\rm raw}_{i,d}\sim
\mathcal U(-\rho v_{\max},\rho v_{\max}),
$$

with configured random-movement scale $\rho$.

Let $r_c\ge 0$ be the rates inside a machinery scope and let
$\gamma\ge0$ be the diversity-interference strength. For nonzero total
demand, the diversity factor is

$$
Q
=\frac{\sum_c r_c^2}
       {\left(\sum_c r_c\right)^2},
\qquad
d=Q^\gamma,
\qquad
\widehat r_c=d\,r_c.
$$

For production machinery, the sum defining $Q$ includes scoped surface and
secreted production but not receptor production. Receptor demand is still
included in the total load below. For secretion and endocytosis machinery,
$Q$ uses all scoped channels in that rate group.

With post-interference demand $S=\sum_c\widehat r_c+r_{\rm extra}$, capacity
$C>0$, and sharpness $h>0$, the shared machinery scale is

$$
g(S;C,h)=\left[1+\left(\frac{S}{C}\right)^h\right]^{-1/h}.
$$

Scoped rates become $r_c^{\rm eff}=g\widehat r_c$, an optional extra stress
release rate becomes $r_{\rm extra}^{\rm eff}=g r_{\rm extra}$, and unscoped
rates remain unchanged. The production-stress reporter is

$$
\sigma_{\rm stress}
=\operatorname{clip}\!\left(\frac{S_{\rm eff}}{C};0,1\right),
\qquad
S_{\rm eff}=
\begin{cases}
gS, & \text{production machinery enabled},\\
S, & \text{reporter enabled without the machinery cap}.
\end{cases}
$$

If that reporter is secreted at effective rate $r_{\rm stress}$, the amount
deposited during one update is

$$
A^{\rm stress}_i
=a_i\,\sigma_{{\rm stress},i}\,r_{{\rm stress},i}\,\Delta t,
$$

where $a_i\in\{0,1\}$ is the alive indicator.

## 3. Agent Internal Dynamical System

| Component | Mechanics |
|---|---|
| Surface ligand concentration | `update_surface` applies the exact solution of a linear production/decay ODE with nonnegative production and output. |
| Secreted internal concentration | `update_secreted_internal` treats release as an additional first-order loss, then integrates both the next internal concentration and the amount released over the same step. |
| Secreted field deposition | Released physical amount is scattered to the cell-centered interpolation stencil for mapped fields and divided by voxel measure to update field concentration; invalid channel-to-field mappings deposit zero. In 0D, deposits sum directly into scalar fields. |
| Receptor concentration | `update_receptors` uses the same first-order production/decay equation as surface ligands. |
| Receptor activation | `marl_env` stores `rec_act` from `internal_pack`; if directional activations arrive as `[N, R, D]`, the env averages over direction. Dead agents keep prior values until zeroed. |
| TF update from actions | If `tf_update_alpha > 0`, env reads `tf_dt` and `tf_sigma`, clips both by `alpha`, samples Gaussian noise when needed, and clips TFs to `[0, 1]`. |
| TF update from internal pack | If TF action update is disabled, `internal_pack["tf_next"]` can replace TFs when shape matches. |
| Mutation pinning | Surface, secreted, receptor, and TF values are enforced by mutation masks after their normal update. |
| Dead-agent masking | State updates are only applied to alive agents; dead slot payloads are zeroed after removals. |

### Intracellular update equations

Surface ligands and receptors use the same linear ODE,

$$
\frac{dx}{dt}=p-kx,
\qquad
p=[p_{\rm raw}]_+,
\qquad
k=k_{\rm decay}.
$$

Holding $p$ and $k$ constant during one step gives the exact update

$$
x_{n+1}
=\left[
x_n e^{-k\Delta t}
+\frac{p}{k}\left(1-e^{-k\Delta t}\right)
\right]_+.
$$

For a secreted intracellular pool $s$, let $r\ge0$ be the first-order
release rate and

$$
k=k_{\rm decay}+r,
\qquad
s_\infty=\frac{p}{k},
\qquad
z=k\Delta t.
$$

Its next internal concentration is

$$
s_{n+1}
=\left[s_n e^{-z}+s_\infty(1-e^{-z})\right]_+.
$$

The amount released during the step is the integrated flux

$$
A_{\rm rel}
=r\int_0^{\Delta t}s(t)\,dt
=r\Delta t\left(s_n\phi_1(z)+s_\infty\phi_2(z)\right),
$$

where

$$
\phi_1(z)=\frac{1-e^{-z}}{z},
\qquad
\phi_2(z)=1-\phi_1(z).
$$

When TF actions are enabled, the per-agent update is

$$
\delta_{i,k}=\operatorname{clip}
\!\left(\delta^{\rm raw}_{i,k};-\alpha,\alpha\right),
\qquad
\sigma_i=\operatorname{clip}
\!\left(\sigma_i^{\rm raw};0,\alpha\right),
$$

$$
T_{i,k}^{n+1}
=\operatorname{clip}
\!\left(T_{i,k}^n+\delta_{i,k}+\sigma_i\xi_{i,k};0,1\right),
\qquad
\xi_{i,k}\sim\mathcal N(0,1).
$$

Directional receptor activations supplied as $A_{i,c,d}$ are stored as

$$
\overline A_{i,c}=\frac{1}{D}\sum_{d=1}^{D}A_{i,c,d}.
$$

Finally, every persistent biochemical or TF pin is applied elementwise after
the ordinary update:

$$
x^{\rm pinned}_{i,c}
=m_{i,c}v_{i,c}+(1-m_{i,c})x^{\rm updated}_{i,c},
$$

where $m_{i,c}\in\{0,1\}$ is the mutation mask and $v_{i,c}$ is the stored
pinned value.

## 4. Birth, Death, Differentiation, And Lineage

| Component | Mechanics |
|---|---|
| Death refractory timer | `refractory_mask(elapsed, min_death_time)` gates policy death and perturbation `death_prob`. |
| Policy death | For an unpinned agent, env realizes death when the action exceeds one half, the agent is alive, and the death refractory time has elapsed. A lifecycle-mutated death pin is instead sampled as a Bernoulli probability on every eligible step. |
| Susceptibility death | Each local field or surface exposure is mapped through a sigmoid dose-response curve; channel probabilities combine as independent hazards. Current implementation applies alive-gated susceptibility death without the death refractory gate. |
| Perturbation death | `perturbations.death_prob` samples per-agent uniform random death, gated by `min_death_time`. |
| Division refractory timer | `refractory_mask(elapsed, min_division_time)` gates policy birth and perturbation proliferation. Parent and newborn division timers reset after realized birth. |
| Policy proliferation | For an unpinned agent, a birth action above one half plus capacity and refractory gating selects parent slots from the packed alive prefix. A lifecycle-mutated birth pin is instead sampled as a Bernoulli probability on every eligible step. |
| Perturbation proliferation | `perturbations.proliferation_prob` samples per-agent random proliferation, gated by division timer. |
| Same-type birth | Child slot is taken from freelist. Parent position is copied, child is displaced one parent radius in a random direction, velocity is copied, timers reset, and surface/secreted/receptor concentrations are split half-and-half between parent and child. TFs, receptor activations, mutation masks/values, and policy mutation state are copied. |
| Stem differentiation birth | For stem-enabled types, birth target is sampled categorically from normalized `p_differentiate` over `[self] + targets`; invalid all-zero probabilities fall back to self. |
| Cross-type birth | A different-type stem child is displaced one parent radius in a random direction, like a same-type division. Matching surface/secreted/receptor channel names can be split half from parent to child; nonmatching surface/secreted channels initialize to zero, and nonmatching receptors use the receptor jitter initializer. TFs use the target type's maximally spaced mixture when configured and otherwise sample uniformly in $[0,1]$. Child mutation buffers are reset; clone lineage ID is copied from parent. |
| Replacement differentiation | For non-stem differentiation, alive non-birth candidates sample target type from `p_differentiate`; if target is not self, a child is materialized at the source parent's exact position and the source slot is removed. No separate differentiation refractory timer is applied. |
| Spontaneous births | `spontaneous_births` can spawn up to a configured count when a per-step gate fires; spawned agents have fresh life/clone IDs, random positions, zeroed biochemical pools, receptor/TF defaults, and no parent ID. |
| Transient population pulse | Default `kind: size`: scheduled intervals sample a signed delta, clamp target alive count, randomly kill exact agents or spawn exact agents to reach target. `repeat=True` reschedules; `repeat=False` disables the pulse after its first firing. A one-shot introduction can apply configured lifecycle mutations to pulse-spawned agents in the same step. |
| Focal population pulse | `kind: disc` or `kind: rectangle` removes every live cell whose physical disc overlaps the configured 2-D region, including tangencies. Centers can be fixed or independently sampled per firing from `x_range`/`y_range`. Rectangles support rotation; both modes reuse pulse timing and slot cleanup, with no count clamp. See [configuration and geometry](focal_population_perturbations.md). |

### Lifecycle event equations

For elapsed lifecycle time $\tau_i$ and configured minimum time
$\tau_{\min}$, the refractory gate is

$$
g_i=\mathbb 1[\tau_i\ge\tau_{\min}].
$$

An unpinned policy lifecycle head is interpreted as the deterministic event

$$
e_i^{\rm policy}=\mathbb 1[p_i>0.5].
$$

A lifecycle-mutated head instead represents a probability:

$$
\widetilde p_i=\operatorname{clip}(p_i;0,1),
\qquad
e_i^{\rm pin}=\mathbb 1[u_i<\widetilde p_i],
\qquad
u_i\sim\mathcal U(0,1).
$$

Thus policy death and birth eligibility can be summarized as

$$
d_i=a_i\,g_i^{\rm death}\,e_i^{\rm death},
\qquad
b_i=a_i\,g_i^{\rm division}\,c_i\,e_i^{\rm birth},
$$

where $a_i$ is the alive indicator and $c_i$ is the available-capacity
gate. Perturbation death and proliferation replace $e_i$ with independent
Bernoulli draws using their configured probabilities. Susceptibility death is
not multiplied by $g_i^{\rm death}$.

For susceptibility channel $c$, exposure $x_{i,c}$, midpoint $m_c$, and
steepness $s_c$,

$$
p_{i,c}=\operatorname{sigmoid}\!\left(s_c(x_{i,c}-m_c)\right)
=\frac{1}{1+e^{-s_c(x_{i,c}-m_c)}}.
$$

Multiple susceptibility channels combine as

$$
p_i^{\rm sus}=1-\prod_c(1-p_{i,c}),
$$

after which death is sampled as a Bernoulli event for each alive agent.

Differentiation probabilities are normalized over self plus configured target
types. For nonnegative scores $q_{i,j}$,

$$
\pi_{i,j}=\frac{q_{i,j}}{\sum_k q_{i,k}}
$$

when the denominator is positive; an all-zero row is replaced by a one-hot
self-fate distribution. The target type is then sampled categorically from
$\boldsymbol\pi_i$.

For every biochemical channel shared by a parent and same-type child, division
implements an equal mass split,

$$
x_{\rm parent}^{\rm after}
=x_{\rm child}^{\rm after}
=\frac12 x_{\rm parent}^{\rm before}.
$$

Cross-type birth applies the same equation only to channels matched by name.

For a `kind: size` transient population pulse with sampled signed change $\Delta N$,

$$
N_{\rm target}
=\operatorname{clip}(N+\Delta N;N_{\min},N_{\max}),
$$

and the environment kills exactly $[N-N_{\rm target}]_+$ agents or spawns
exactly $[N_{\rm target}-N]_+$ agents.

## 5. Mutation Mechanics

| Component | Mechanics |
|---|---|
| Mutation event gating | For each mutation group, a global `per_step_prob` gate fires first; then per-agent/per-channel Bernoulli hits use `per_agent_prob`. Already-mutated channels are excluded unless `allow_remutation=True`. |
| Channel groups | Surface, secreted, receptors, and TF groups mutate selected configured channels. Surface/secreted/receptor sampled values are nonnegative; TF sampled values can use signed ranges. Separate groups cover observations, lifecycle probabilities, policy state, and action-rate scaling. |
| Mutation value modes | `knockout` pins to zero. `sampled` pins uniformly over runtime range or explicit bounds. `lower quintile` and `upper quintile` sample from the lower/upper 20% of that range. |
| Mutation timing | `initialized` applies at reset; `during` applies during every perturbation phase; `growth` applies only to newly born agents on their first alive step. `proliferation_only` also restricts to newborns. Lifecycle mutations additionally support `introduction`, applied only to agents spawned by a transient population pulse. |
| Persistent pinning | Mutated channel masks and pinned values persist across steps and override normal biochemical updates. Same-type births inherit these buffers. |
| Clone ID update | Any living agent with a new mutation receives a fresh `clone_id`. |
| Observation mutation | Selected observable features are clone-fixed multiplicative perturbations: Gaussian mode samples a delta scaled by feature scale; lognormal mode samples a mean-one positive gain with CV `scale / 2`; scale mode uses deterministic `scale - 1`. Observations are multiplied by `1 + delta`. Gaussian and scale modes clamp nonnegative; lognormal mode preserves sign. |
| Lifecycle mutation | Separate birth/death masks pin `p_birth` and `p_die` probabilities. Pinned values affect only policy-controlled lifecycle events; susceptibility death and other exogenous death/birth mechanisms remain active. Same-type children inherit the pins, while fresh and cross-type spawns reset them unless introduction timing applies. |
| Policy mutation state | Env stores `active`, random `seed`, and uniform `scale` in `[scale_min, scale_max]`; how this changes policy outputs is handled outside `marl_env`. |

### Mutation equations

For a mutation group, the global gate and an eligible agent-channel hit are

$$
G\sim\operatorname{Bernoulli}(p_{\rm step}),
\qquad
H_{i,c}
=G\,E_{i,c}\,
\mathbb 1[u_{i,c}<p_{\rm agent}],
\qquad
u_{i,c}\sim\mathcal U(0,1),
$$

where $E_{i,c}$ encodes timing, alive/newborn eligibility, configured
candidate channels, and the rule excluding an existing pin unless remutation
is allowed. For an eligible unmutated channel, the marginal hit probability is
$p_{\rm step}p_{\rm agent}$.

Lifecycle mutation differs only in granularity: one $H_i$ is sampled per
agent, and a hit installs all configured birth/death pins together. One-hot
channel mutation likewise samples one event per agent and then chooses one of
$K$ candidate channels uniformly:

$$
J_i\sim\operatorname{Categorical}
\!\left(\frac1K,\ldots,\frac1K\right),
\qquad
v_{i,c}=v_{\rm active}\,\mathbb 1[c=J_i].
$$

Without explicit bounds, the runtime interval for channel $c$ is the
alive-population range

$$
v_{\min,c}=\min_{i:a_i=1}x_{i,c},
\qquad
v_{\max,c}=\max_{i:a_i=1}x_{i,c},
$$

with a nonnegative lower endpoint for surface, secreted, and receptor state.
Configured minimum or maximum values replace the corresponding runtime
endpoint. For ordinary sampled mutation values on
$[v_{\min},v_{\max}]$,

$$
v=v_{\min}+u(v_{\max}-v_{\min}),
\qquad u\sim\mathcal U(0,1).
$$

The lower-quintile mode replaces the upper endpoint by
$v_{\min}+0.2(v_{\max}-v_{\min})$; the upper-quintile mode replaces the lower
endpoint by $v_{\max}-0.2(v_{\max}-v_{\min})$. Knockout sets $v=0$.

For an observation feature $y$, the persistent clone-fixed perturbation in Gaussian and scale modes is

$$
y'=\left[y(1+\delta)\right]_+,
$$

with either

$$
\delta\sim\mathcal N\!\left(0,\left(\frac{s}{2}\right)^2\right)
\quad\text{(Gaussian mode)},
\qquad
\delta=s-1
\quad\text{(scale mode)}.
$$

Lognormal mode instead uses a positive gain without clamping the observation:

$$
v=\log\!\left(1+\left(\frac{s}{2}\right)^2\right),
\qquad g=\exp\!\left(-\frac{v}{2}+\sqrt{v}\,\xi\right),
\qquad \xi\sim\mathcal N(0,1),
\qquad y'=yg.
$$

Thus $E[g]=1$ and $\mathrm{SD}(g)=s/2$ before finite-precision rounding.
For example, `feature_scales: {"field:secA": 0.4}` gives a gain CV of 20%,
with approximately 68% of gains between 0.80 and 1.20, not hard bounds.
Gains are sampled independently for each targeted cell/feature, stored as
`delta = g - 1`, and inherited on same-type division. Existing timing and
remutation settings apply. Zero scales disable features in both random modes;
zero in scale mode is a knockout. Lognormal mode preserves negative and zero
observations, although separately enabled `sensing_noise` retains its existing
nonnegative clamp. Float16 storage/observations can round extremely small gains
or outputs to zero or overflow extremely large ones; the analytic distribution
is not a guarantee beyond numerical representability.

To initialize every founder with inherited lognormal variation, put this under
each agent type (list every intended observable explicitly):

```yaml
perturbations:
  mutations:
    observations:
      mode: lognormal
      feature_scales:
        "field:secA": 0.4
      timing: initialized
      per_agent_prob: 1.0
      per_step_prob: 1.0
      allow_remutation: false
```

New action-scale mutations sample

$$
a=1+\sigma_a\xi,
\qquad \xi\sim\mathcal N(0,1),
$$

before the downstream rate is clipped nonnegative. Policy-mutation scale is
sampled as

$$
a_{\rm policy}\sim\mathcal U(a_{\min},a_{\max}).
$$

## 6. Physical Interaction And Movement

| Component | Mechanics |
|---|---|
| Spatial movement | Net velocity is active velocity plus the summed pairwise mechanics contribution. Position advances by one overdamped step and then applies the configured boundary. |
| Agent walls | For mobile cells, `clamp` and `reflect` keep centers in `[cell_radius, world_size - cell_radius]` per axis, using each cell's runtime radius. Clamp cancels outward normal velocity at the wall while preserving sliding and inward motion. Reflect mirrors overshoot (including multiple crossings) and reverses normal velocity. Reset and lifecycle placements are projected into these bounds. Wrap retains periodic center coordinates. |
| Stationary types | Stationary or dead agents have zero net velocity and retain position. |
| Neighbor geometry | A shared cache builds candidate pairs across all types. Exact dense geometry is used through 128 total agents and whenever a uniform-bin candidate row would be at least as wide as an all-pairs row; genuinely narrower larger cases use uniform bins. Pair reach is the sum of the two cell radii and `adhesion_pad`. |
| Repulsion | Geometric overlap contributes a negative pair strength along the unit displacement to the neighbor, pushing the focal cell away. |
| Adhesion | A linearly decreasing interaction weight contributes a positive pair strength along the unit displacement to the neighbor. |
| Surface-molecule mechanics | Optional adhesion and repulsion affinity matrices add mass-action pair scores from the two cells' surface-state vectors. |
| Combined force | Geometric and optional surface-dependent pair strengths multiply the pair unit vector and sum over neighbors. During physical overlap, baseline repulsion cannot be weakened by surface adhesion, and inward active motion is canceled. |
| 0D mechanics | No position or mechanics force is applied; velocity arrays are empty. |

Movement is overdamped: the next step recomputes velocity from its active action
and pair forces. A persistent outward command can therefore hold a cell at a
clamp wall; reflection does not create persistent inertial motion. The recorded
net velocity includes the wall response, while `active_vel` retains the
pre-mechanics command for action and energy accounting. Configured mobile cell
diameters must fit every non-wrap dimension. An exact fit fixes that coordinate
at the midpoint with zero normal velocity; an oversized externally edited
runtime radius also falls back to the midpoint because no feasible interval
exists. Field boundary conditions are independent of this agent-wall response.
Uniform reset and spontaneous births sample the admissible center interval
directly; other initial and parent-derived placements are projected into it.

`EnvState.cache` contains derived data. The public `step_core` rebuilds reusable
geometry before consuming externally supplied state, so direct position,
alive-mask, and cell-radius edits cannot preserve stale contacts. Code that
externally edits state and needs observations or rewards before another
transition should first call `env.rebuild_step_cache(state)`. Internally chained
training rollouts use `step_core_trusted`, whose explicit contract is that state
comes from `reset`, a prior environment step, or a manual cache rebuild.

### Geometry and movement equations

Let $\Delta\mathbf x_{ij}$ be the displacement from focal agent $i$ to
neighbor $j$, using the minimum-image displacement for a wrapped world. Define

$$
d_{ij}=\lVert\Delta\mathbf x_{ij}\rVert_2,
\qquad
\widehat{\mathbf d}_{ij}=\frac{\Delta\mathbf x_{ij}}{d_{ij}},
\qquad
\ell_{ij}=r_i+r_j+a,
$$

where $r_i,r_j$ are cell radii and $a$ is `adhesion_pad`. A pair belongs to
the physical interaction graph when $d_{ij}\le\ell_{ij}$. Its overlap and
adhesion weight are

$$
o_{ij}=[r_i+r_j-d_{ij}]_+,
\qquad
w_{ij}=\left[1-\frac{d_{ij}}{\ell_{ij}}\right]_+.
$$

Without molecule-dependent mechanics, the signed pair strength is

$$
q^{(0)}_{ij}=k_{\rm adh}w_{ij}-k_{\rm rep}o_{ij}.
$$

Positive $q_{ij}$ pulls $i$ toward $j$, while negative $q_{ij}$ pushes
it away. For surface-state vector $\mathbf s_i$, adhesion affinity matrix
$A$, repulsion affinity matrix $R$, and configured scales
$\alpha_{\rm adh},\alpha_{\rm rep}$, the molecule-dependent scores are

$$
m^{\rm adh}_{ij}
=\alpha_{\rm adh}\,\mathbf s_i^{\mathsf T}A\mathbf s_j,
\qquad
m^{\rm rep}_{ij}
=\alpha_{\rm rep}\,\mathbf s_i^{\mathsf T}R\mathbf s_j.
$$

These scores are constrained nonnegative and may be capped by a configured
maximum. Before the physical-overlap correction, the combined strength is

$$
q^{\rm raw}_{ij}
=q^{(0)}_{ij}
+m^{\rm adh}_{ij}w_{ij}
-m^{\rm rep}_{ij}o_{ij}.
$$

When baseline repulsion is enabled and $o_{ij}>0$, the environment applies

$$
q_{ij}
=\min(q^{\rm raw}_{ij},q^{(0)}_{ij})
-[\mathbf v_i^{\rm active}\!\cdot\widehat{\mathbf d}_{ij}]_+;
$$

otherwise $q_{ij}=q^{\rm raw}_{ij}$. The pair and total mechanics
contributions are

$$
\mathbf f_{ij}=q_{ij}\widehat{\mathbf d}_{ij},
\qquad
\mathbf f_i=\sum_{j\in\mathcal N_i}\mathbf f_{ij}.
$$

The overdamped state update is

$$
\mathbf v_i^{n+1}=\mathbf v_i^{\rm active}+\mathbf f_i,
\qquad
\mathbf x_i^{n+1}
=B\!\left(\mathbf x_i^n+\Delta t\,\mathbf v_i^{n+1}\right),
$$

where $B(\mathbf x)=\mathbf x\bmod\mathbf L$ for a wrapped world and
$B(\mathbf x)=\operatorname{clip}(\mathbf x;\mathbf0,\mathbf L)$ otherwise.
Dead or stationary agents instead have zero net velocity and unchanged
position.

## 7. Contact Sensing, Field Sampling, And Observations

| Component | Mechanics |
|---|---|
| Field samples | `field:<name>` uses cell-centered linear interpolation in 1D and bilinear interpolation in 2D. Wrapped stencils cross the periodic boundary; non-wrapped coordinates are clipped to the range of grid-cell centers. In 0D, each agent receives the scalar field value. |
| Field gradients | `grad:<name>:x/y` uses central differences divided by physical voxel length $h$, then bilinearly samples the grid gradient at each agent position. Wrap boundaries use periodic neighbors; non-wrap boundaries repeat the edge value. |
| 0D contact sensing | If `contact.radius > 0`, contact reducers operate over all other alive agents, excluding self. Reducers are `mean`, `sum`, `count`, `max`, and `quantile`. |
| Spatial contact exposure | Spatial contact observables use the shared geometry cache based on cell radii plus `adhesion_pad`. `mean` and `sum` use adhesion-weighted exposure; `count` counts masked neighbors; `max` and `quantile` use unweighted gathered neighbor values. |
| Directional contact | `contactdir:<surface>:<axis>` computes adhesion- and ligand-weighted unit direction, normalized by ligand-weighted exposure. |
| Surface exposure for susceptibility | 0D susceptibility sums other alive agents' surface ligands. Spatial susceptibility uses adhesion-weighted exposure, configured per channel as either the weighted mean or weighted sum. |
| Empty and quantile reductions | Cached-neighbor reductions return zeros for rows with no valid neighbors. Their quantile clips the requested level to the unit interval and uses each row's valid-neighbor count. |
| Sensing noise | Configured observable features receive multiplicative Gaussian noise and are then constrained nonnegative. Noise affects observations, not underlying state. |
| Supported observation strings | Current env code handles `field:*`, `grad:*:*`, `contact:*:*`, `contactdir:*:*`, `self:vel:*`, and `population:count`; unknown strings produce zeros. |

### Sampling and contact equations

Grid values reside at cell centers. For agent coordinate $x_{i,d}$, define the
continuous cell-centered grid coordinate

$$
q_{i,d}=\frac{x_{i,d}}{h}-\frac12.
$$

For a wrapped axis, let $\ell_{i,d}=\lfloor q_{i,d}\rfloor$ and
$\theta_{i,d}=q_{i,d}-\ell_{i,d}$, with the lower and upper indices reduced
modulo $N_d$. For a non-wrapped axis, first clip $q_{i,d}$ to
$[0,N_d-1]$, then form the same lower index and fraction, clipping the upper
index to $N_d-1$. The two one-dimensional weights are

$$
w_{i,d}(\ell_{i,d})=1-\theta_{i,d},
\qquad
w_{i,d}(\ell_{i,d}+1)=\theta_{i,d}.
$$

The spatial stencil $\mathcal S_i$ is the Cartesian product of these axis
stencils, and its multilinear weight is

$$
w_i(\mathbf g)=\prod_{d=1}^{p}w_{i,d}(g_d),
\qquad
\sum_{\mathbf g\in\mathcal S_i}w_i(\mathbf g)=1.
$$

Thus 1D sampling uses two grid values, 2D sampling uses four, and the sampled
concentration is

$$
\widehat F_{i,c}=\sum_{\mathbf g\in\mathcal S_i}
w_i(\mathbf g)F_c(\mathbf g).
$$

For a 2D field $F_c[y,x]$, central differences are

$$
(\nabla_yF_c)[y,x]
=\frac{F_c[y+1,x]-F_c[y-1,x]}{2h},
\qquad
(\nabla_xF_c)[y,x]
=\frac{F_c[y,x+1]-F_c[y,x-1]}{2h}.
$$

Neighbor indices wrap periodically or repeat the edge value according to the
world boundary. The reported gradient is the bilinear interpolation of these
grid gradients with the same $w_i(\mathbf g)$ used for field sampling, so its
units are concentration per world unit.

Let $\mathcal N_i$ be the valid neighbor set, $x_{j,c}$ a neighbor feature,
and $w_{ij}$ the adhesion weight from the physical geometry. Spatial contact
sum and mean are

$$
S_{i,c}=\sum_{j\in\mathcal N_i}w_{ij}x_{j,c},
\qquad
M_{i,c}=\frac{\sum_{j\in\mathcal N_i}w_{ij}x_{j,c}}
                   {\sum_{j\in\mathcal N_i}w_{ij}}.
$$

The count is $C_i=|\mathcal N_i|$. Spatial maximum and quantile use the
unweighted values $x_{j,c}$. If the sorted valid values are
$x_{i,c,(0)}\le\cdots\le x_{i,c,(C_i-1)}$, the cached-neighbor quantile is

$$
Q_{i,c}(q)=x_{i,c,(\lfloor\operatorname{clip}(q;0,1)(C_i-1)\rfloor)}.
$$

All of these reducers return zero for an empty neighbor set. In 0D, the sum,
mean, count, and maximum use all other alive agents with self excluded. The 0D
quantile currently ranks against the total fixed slot width rather than the
number of valid other-alive agents:

$$
r_{0\rm D}=\left\lfloor
\operatorname{clip}(q;0,1)(N_{\rm slots}-1)
\right\rfloor.
$$

It selects that rank from the sorted other-alive values; a rank beyond the
valid values reports zero.

Directional contact for channel $c$ is the ligand- and adhesion-weighted mean
unit direction

$$
\mathbf D_{i,c}
=\frac{\sum_{j\in\mathcal N_i}
             w_{ij}x_{j,c}\widehat{\mathbf d}_{ij}}
       {\sum_{j\in\mathcal N_i}w_{ij}x_{j,c}}.
$$

For a configured sensing-noise scale $s_c$, the reported observation is

$$
y'_{i,c}=\left[y_{i,c}(1+\eta_{i,c})\right]_+,
\qquad
\eta_{i,c}\sim\mathcal N\!\left(0,\left(\frac{s_c}{2}\right)^2\right).
$$

## 8. Field Diffusion, Decay, Efflux, And Uptake

| Component | Mechanics |
|---|---|
| Field state shape and units | 0D fields are `[F]`; 1D fields are `[F, W]`; 2D fields are `[F, H, W]`. Spatial field values are concentrations. Configured diffusion $D_c$ is in world-units squared per time and decay $\lambda_c$ is inverse time. The runtime derives $D_c^{\rm grid}=D_c/h^2$. |
| Explicit diffusion | Uses $D_c^{\rm grid}$ with the grid-index Laplacian, followed by exponential decay. Wrap boundaries roll neighbors; non-wrap boundaries repeat edge values. Environment initialization warns when a step exceeds the explicit CFL limit. |
| Spectral wrap solver | Periodic FFT solver multiplies each mode by $\exp[-\Delta t(D_c^{\rm grid}\mu+\lambda_c)]$. Requires `boundary='wrap'`. |
| Implicit LOD solver | Non-wrap no-flux solver uses $\alpha_c=D_c\Delta t/h^2$ in tridiagonal solves along each axis, then applies exponential decay. Rejects wrap boundary. |
| Spectral Neumann solver | Non-wrap no-flux solver uses DCT-II transforms and the modal multiplier $\exp[-\Delta t(D_c^{\rm grid}\mu+\lambda_c)]$. |
| 0D field decay | No diffusion; each field follows $F^{n+1}=F^n e^{-\lambda\Delta t}$. |
| Field substeps | Optional `field_solver.substep_duration` splits the environment step into equal substeps. Secreted internal dynamics, deposition, endocytosis, exogenous updates, and diffusion/decay use the substep duration $\Delta t_f$. |
| Efflux deposition | Secreted release and optional stress release are physical amounts. They are scattered with the cell-centered multilinear weights and divided by $V_h$ to update concentration. |
| Endocytosis uptake | Uptake demand is proportional to endocytosis rate, interpolated field concentration, alive state, and update duration. Demands are scattered with the same weights, limited by physical amount available in each voxel, and converted back to a concentration decrement. |
| Field decay accounting | `state.field_decay` stores the physical amount removed during the most recent environment step by basal decay, endocytosis, and scheduled field perturbations. Contributions are summed across configured field substeps, then the statistic resets on the next environment step. |
| Field efflux accounting | `state.field_efflux[type]` stores per-agent, per-field physical amounts deposited during the most recent step. |

### Field transport and exchange equations

For field channel $c$, the spatial solvers approximate the physical
diffusion-decay equation

$$
\frac{\partial F_c}{\partial t}
=D_c\nabla^2 F_c-\lambda_c F_c.
$$

Define the grid-index Laplacian

$$
(\mathcal L_{\rm grid}F_c)(\mathbf g)
=\sum_{d=1}^{p}\left[
F_c(\mathbf g-\mathbf e_d)+F_c(\mathbf g+\mathbf e_d)
-2F_c(\mathbf g)\right].
$$

The physical discrete Laplacian and the internally used diffusion coefficient
are

$$
\nabla_h^2F_c=\frac{1}{h^2}\mathcal L_{\rm grid}F_c,
\qquad
D_c^{\rm grid}=\frac{D_c}{h^2}.
$$

For fixed world geometry, physical coefficients, and source/sink amounts,
changing grid resolution therefore changes $h$, $D_c^{\rm grid}$, and $V_h$
automatically rather than changing the modeled physical parameters. Finite
grids still differ by discretization and interpolation error, and an
unresolved point release is not expected to have identical pointwise
concentration on different grids.

Periodic boundaries wrap neighbor indices; non-wrapped boundaries repeat the
edge value, giving a discrete no-flux boundary. The explicit solver applies

$$
F_c^{n+1}
=\left[F_c^n+D_c^{\rm grid}\Delta t\,
\mathcal L_{\rm grid}F_c^n\right]_+
 e^{-\lambda_c\Delta t}.
$$

Its dimensionless coefficient
$\alpha_c=D_c\Delta t/h^2=D_c^{\rm grid}\Delta t$ must satisfy

$$
\alpha_c\le\frac{1}{2p},
$$

which is $1/2$ in 1D and $1/4$ in 2D. The environment checks this condition
using the environment step or configured field-substep duration and emits a
runtime warning if it is exceeded.

For the periodic spectral solver, a mode with index vector $\mathbf k$ has
discrete Laplacian eigenvalue

$$
\mu_{\rm per}(\mathbf k)
=\sum_{d=1}^{p}
\left[2-2\cos\!\left(\frac{2\pi k_d}{N_d}\right)\right],
$$

and its Fourier coefficient evolves as

$$
\widehat F_c^{n+1}(\mathbf k)
=\widehat F_c^{n}(\mathbf k)
\exp\!\left[-\Delta t
\left(D_c^{\rm grid}\mu_{\rm per}(\mathbf k)+\lambda_c\right)\right].
$$

The spectral Neumann solver uses an orthonormal DCT-II and the corresponding
no-flux eigenvalues

$$
\mu_{\rm Neu}(\mathbf k)
=\sum_{d=1}^{p}
\left[2-2\cos\!\left(\frac{\pi k_d}{N_d}\right)\right],
$$

with the same modal exponential multiplier after replacing
$\mu_{\rm per}$ by $\mu_{\rm Neu}$.

For the implicit locally one-dimensional solver, define
$\alpha_c=D_c\Delta t/h^2$ and let $L_d^{\rm Neu}$ be the positive, discrete
negative-Laplacian matrix along axis $d$. Each axis is solved sequentially:

$$
\left(I+\alpha_c L_d^{\rm Neu}\right)F_c^{(d)}
=F_c^{(d-1)},
\qquad
F_c^{n+1}=F_c^{(p)}e^{-\lambda_c\Delta t}.
$$

In 0D, only decay remains:

$$
F_c^{n+1}=F_c^n e^{-\lambda_c\Delta t}.
$$

When field substeps are configured, $M=\Delta t_{\rm env}/\Delta t_f$
equal substeps repeat exogenous updates, secreted-pool release and deposition,
uptake, and field transport using $\Delta t_f$.

Let $w_i(\mathbf g)$ be the cell-centered multilinear stencil from Section 7.
A released physical amount $A_{i,c}^{\rm rel}$ is converted into a
concentration increment by scatter-add:

$$
F_c(\mathbf g)\leftarrow F_c(\mathbf g)
+\frac{1}{V_h}\sum_i a_iA_{i,c}^{\rm rel}w_i(\mathbf g).
$$

Because the stencil weights sum to one, this increases the integrated field
amount by $\sum_i a_iA_{i,c}^{\rm rel}$ independently of voxel size.

For endocytosis rate $k_{i,c}$, the agent-level demand and grid-level demand
are

$$
u_{i,c}=a_i k_{i,c}\widehat F_{i,c}\Delta t,
\qquad
U_c(\mathbf g)=\sum_i u_{i,c}w_i(\mathbf g).
$$

Here $u_{i,c}$ and $U_c$ are physical amounts. The amount actually removed
from a voxel is limited by its available physical amount:

$$
R_c(\mathbf g)=\min\!\left(
[U_c(\mathbf g)]_+,V_h[F_c(\mathbf g)]_+\right),
\qquad
F_c'(\mathbf g)=\left[
F_c(\mathbf g)-\frac{R_c(\mathbf g)}{V_h}
\right]_+.
$$

If $F_c^{\rm predecay}$ denotes the concentration after diffusion and before
the exponential decay factor, the basal-decay amount is

$$
B_c=V_h\sum_{\mathbf g}F_c^{\rm predecay}(\mathbf g)
\left(1-e^{-\lambda_c\Delta t}\right).
$$

Within an environment step, the decay statistic adds $B_c$,
$\sum_{\mathbf g}R_c(\mathbf g)$ from uptake, and any scheduled perturbation
loss, including contributions from every field substep. The efflux statistic
stores the per-agent physical amounts deposited during the same environment
step. Both statistics are replaced by the next step's values rather than
integrated over the episode.

## 9. Field Perturbations And Field Noise

| Component | Mechanics |
|---|---|
| Environment noise | After reset and after each step, configured fields receive resampled multiplicative clipped Gaussian noise with $\sigma=s/2$; a normalizer preserves the mean in expectation. |
| Spatial noise | At reset, each configured field receives one smoothed spatial multiplier fixed for the episode. White Gaussian noise is Gaussian-blurred, centered, RMS-normalized, scaled, clipped positive, and mean-normalized. The base field is recovered before dynamics and the multiplier is reapplied after dynamics. |
| Scheduled field perturbation | At random intervals in `[min, max]`, configured fields are multiplied by `field_scale`; the lost physical amount is added to `field_decay`. |

### Field-noise and perturbation equations

For nonzero environment-noise scale $s_c$, define $\sigma_c=s_c/2$ and sample
$\eta_c(\mathbf g)\sim\mathcal N(0,\sigma_c^2)$. The multiplicative factor is

$$
\mathcal M_c(\mathbf g)
=\frac{[1+\eta_c(\mathbf g)]_+}{Z_c},
\qquad
Z_c=\Phi\!\left(\frac{1}{\sigma_c}\right)
+\sigma_c\phi\!\left(\frac{1}{\sigma_c}\right),
$$

where $\Phi$ and $\phi$ are the standard-normal CDF and density. Because
$Z_c=\mathbb E\!\left([1+\eta_c]_+\right)$, this clipping preserves the field mean in
expectation:

$$
F_c'(\mathbf g)=F_c(\mathbf g)\mathcal M_c(\mathbf g),
\qquad
\mathbb E[\mathcal M_c]=1.
$$

Persistent spatial noise begins with white noise
$W_c(\mathbf g)\sim\mathcal N(0,1)$ and a circular Gaussian convolution
$S_c=K_c*W_c$. It is centered and RMS-normalized,

$$
Z_c(\mathbf g)
=\frac{S_c(\mathbf g)-\langle S_c\rangle}
{\sqrt{\left\langle
\left(S_c-\langle S_c\rangle\right)^2
\right\rangle}},
$$

then converted into a positive, unit-mean episode multiplier,

$$
P_c(\mathbf g)
=\frac{[1+s_cZ_c(\mathbf g)]_+}
       {\left\langle[1+s_cZ_c]_+\right\rangle},
\qquad
F_c^{\rm visible}(\mathbf g)=F_c^{\rm base}(\mathbf g)P_c(\mathbf g).
$$

For a scheduled field scale $q_c$, a firing event applies

$$
F_c'(\mathbf g)=q_cF_c(\mathbf g),
\qquad
L_c=(1-q_c)[M_c]_+,
$$

and adds the physical amount $L_c$ to the current step's field-loss statistic.

## 10. Exogenous Field Functions

| Function | Mechanics |
|---|---|
| Surface-density pseudo-field | Deposits selected surface-ligand values from all alive agents into their containing voxels and optionally applies a physical-scale Gaussian blur. Without occupancy normalization, it divides the local sum by voxel measure to return value per length or area; with occupancy normalization, it returns the local per-agent mean. In 0D it returns the mean across alive agents. A virtual source named `mutation:<type>:lifecycle` contributes one for agents of that type carrying any lifecycle pin and zero otherwise. |
| `time_signal` | Writes a scalar time function over the output field: `constant`, `linear`, `sine`, `sine_daily_noise`, or `random_steps`. |
| `abs_deviation` | Reduces input fields by `mean`, `sum`, `first`, `max`, or `min`, then returns `abs(base - target)`, where target is another input field or a time value. |
| `surface_density` | Reduces the computed surface-density pseudo-fields by `mean`, `sum`, `max`, or `min`. |
| `spatial_composition_deviation` | Normalizes nonnegative input channels locally and computes total-variation distance from a target composition, optionally mixed with a clipped relative total-density error. Zero-input locations use configured maximal stress by default. Targets may be fixed configured rows, a reset-randomized permutation of three vertical color bands, or reset-randomized spatially uniform Dirichlet mixtures. Random targets remain fixed within an episode and may be static, switch once, or interpolate between two distinct endpoints. |
| Exogenous output mode | Each exogenous function either `set`s or `add`s to configured output fields, with strict output-shape validation. |

### Exogenous-function equations

For selected surface-ligand value $v_{i,\ell}$, the unsmoothed deposited sum
per voxel is

$$
D_\ell(\mathbf g)
=\sum_i a_i v_{i,\ell}\,\mathbb 1[g_i=\mathbf g].
$$

The separable circular Gaussian kernel uses weights

$$
K_\sigma(m)
=\frac{\exp\!\left(-m^2/(2\sigma^2)\right)}
       {Z_K},
\qquad
Z_K=
\begin{cases}
\sum_r\exp\!\left(-r^2/(2\sigma^2)\right),
  & \text{kernel normalization enabled},\\
1, & \text{otherwise},
\end{cases}
$$

and the blurred deposited sum is
$\widetilde D_\ell=K_\sigma*D_\ell$. The Gaussian width is derived in world
units from the maximum resolved cell radius,
$\sigma_{\rm world}=r_{\max}s_\sigma$, then converted to grid units as
$\sigma_d=\sigma_{\rm world}/h_d$. Without occupancy normalization, the
surface-density pseudo-field is

$$
\rho_\ell(\mathbf g)=\frac{\widetilde D_\ell(\mathbf g)}{V_h}.
$$

If local occupancy normalization is enabled, division by $V_h$ is replaced by
the local blurred occupancy ratio

$$
\rho_\ell(\mathbf g)
=\frac{(K_\sigma*D_\ell)(\mathbf g)}
       {(K_\sigma*O)(\mathbf g)},
\qquad
O(\mathbf g)=\sum_i a_i\mathbb 1[g_i=\mathbf g],
$$

at occupied locations. In 0D, the pseudo-field is the alive-agent mean
$\rho_\ell=\sum_i a_iv_{i,\ell}/\sum_i a_i$.

With step index $n$, the deterministic `time_signal` modes are

$$
f_{\rm constant}(n)=c,
\qquad
f_{\rm linear}(n)=b+sn,
\qquad
f_{\rm sine}(n)=b+A\sin\!\left(\frac{2\pi n}{P}+\varphi\right).
$$

The daily-noise sine mode adds a uniform value held constant over each
interval of length $I$:

$$
f_{\rm daily}(n)
=b+A\sin\!\left(\frac{2\pi n}{P}+\varphi\right)
+s_\eta U_{\lfloor n/I\rfloor},
\qquad
U_j\sim\mathcal U(-\tfrac12,\tfrac12).
$$

For `random_steps`, values $V_j\sim\mathcal U(v_{\min},v_{\max})$ and
durations $I_j\sim\operatorname{DiscreteUniform}\{I_{\min},\ldots,I_{\max}\}$
are sampled once, and

$$
f_{\rm steps}(n)=V_{J(n)},
\qquad
C_j=\sum_{r=0}^{j}I_r,
\qquad
J(n)=\min\!\left(K-1,\sum_{j=0}^{K-1}\mathbb 1[n\ge C_j]\right).
$$

If $\mathcal R$ denotes the configured reduction across input fields,
`abs_deviation` returns

$$
E(\mathbf g)=
\left|\mathcal R\{F_c(\mathbf g)\}-T(\mathbf g,n)\right|,
$$

where $T$ is either another input field or a time signal. The
`surface_density` function applies its configured reduction directly to the
pseudo-fields $\rho_\ell$.

With `surface_density.params.zero_at_reset: true`, the function returns zero
at episode `step_idx == 0`, including the reset observation. Positive step
indices use the normal calculation, so the first post-action reward still
sees computed stress. The default is false. This gates only this function's
output; set mode replaces its field, while add mode contributes zero. Fractional
field-substep times greater than zero are not gated.

With `surface_density.params.absolute_deviation_target: T`, the adapter first
replaces each cell's surface value by its absolute deviation from `T`, before
voxel deposition and Gaussian smoothing. With occupancy normalization this is
`sum_i [K(x-x_i) * alive_i * abs(L_i-T)] / sum_i [K(x-x_i) * alive_i]`.
Thus opposite expression deviations cannot cancel. Raw means and transformed
values can be requested by separate functions using the same ligand. Omit the
parameter for the existing raw-surface behavior.


For spatial composition deviation, let

$$
X_c(\mathbf g)=[F_c(\mathbf g)]_+,
\qquad
M(\mathbf g)=\sum_cX_c(\mathbf g),
\qquad
p_c(\mathbf g)=\frac{X_c(\mathbf g)}{M(\mathbf g)}.
$$

Given target composition $\boldsymbol\tau(\mathbf g,n)$, the composition
stress is total-variation distance,

$$
E_{\rm comp}(\mathbf g)
=\frac12\sum_c\left|p_c(\mathbf g)-\tau_c(\mathbf g,n)\right|.
$$

For reset-randomized mixture targets, candidate endpoint compositions are
sampled as

$$
\boldsymbol\tau^{(r)}\sim\operatorname{Dirichlet}(\boldsymbol\alpha),
\qquad
d_{\rm TV}(\boldsymbol\tau^{(r)},\boldsymbol\tau^{(0)})
=\frac12\sum_c|\tau_c^{(r)}-\tau_c^{(0)}|.
$$

The second endpoint is selected to be separated from the first by the
configured total-variation threshold when the candidate set contains such an
endpoint. Permuted-band targets instead sample two distinct permutations of
the three configured band colors.

Zero-input locations receive the configured `zero_mass_value`. The optional
total-density stress and combined output are

$$
E_{\rm dens}(\mathbf g)
=\operatorname{clip}\!\left(
\frac{|M(\mathbf g)-M_*|}{M_*};0,1
\right),
$$

$$
E(\mathbf g)
=\operatorname{clip}\!\left(
w_{\rm comp}E_{\rm comp}(\mathbf g)
+w_{\rm dens}E_{\rm dens}(\mathbf g);0,1
\right).
$$

For an interpolating target schedule with horizon $H$, the target is

$$
w(n)=\operatorname{clip}\!\left(\frac{n}{H-1};0,1\right),
\qquad
\boldsymbol\tau(n)
=(1-w(n))\boldsymbol\tau^{(0)}+w(n)\boldsymbol\tau^{(1)}.
$$

Static schedules use $\boldsymbol\tau^{(0)}$ throughout; switch schedules
replace it with $\boldsymbol\tau^{(1)}$ at the configured step. An exogenous
output either replaces its destination, $F_{\rm out}'=E$, or adds to it,
$F_{\rm out}'=F_{\rm out}+E$.

## 11. Reward And Training-Facing Derived Interfaces

These interfaces summarize simulator state or expose transition applicability.
They can change learning signals or critic inputs, but do not themselves change
the environment transition described above.

| Component | Mechanics |
|---|---|
| Canonical packed rewards | Individual rewards are composed as dense per-type arrays. Public per-agent dictionaries are adapters over those packs; global reward remains a scalar stream. |
| Reward providers | `rewards.providers` resolves built-in or external provider registries before validation. A term's mapping key remains its instance/logging name, while optional `kind` selects its registered implementation and `params` carries provider-specific configuration. Registered signal requirements control which expensive field, gradient, contact, or previous-neighbor signals the environment builds. |
| Lifecycle reward snapshots | Reward signals expose current and pre-transition lifecycle-mutant masks. `EnvState.prev_lifecycle_mutant` stores the mask observed at the start of the transition; current masks include mutations applied during the transition. Signals also expose per-type live population fraction $N/N_{\max}$. |
| Population pack | The centralized population vector is FP32. For each type it contains live count, alive-only means and centered population variances of kinematics, biochemical state, biochemical mutation metadata, and selected numeric reward parameters, followed by initial live count. A shared tail stores each field's mean concentration, latest total physical efflux, and latest physical decay/removal. Layout metadata supplies stable slices. |
| Lifecycle applicability bits | `step_core_trusted_with_lifecycle_scores` can return compact birth, differentiation, and death bitfields for selected types. Bits describe state-dependent score applicability: refractory timers, capacity, lifecycle pins, eligible stem-birth events, and non-self replacement capacity. They gate training scores, not simulator actions. |
| Compact focal-agent features | The environment can build a fingerprinted, alive-masked pre-action feature specification and pack per type. Depending on enabled mechanics it includes boundary-aware position, scaled velocity, lifecycle progress, biochemical state, configured mutation masks/values, and per-neighbor-type contact count, mean distance, and mean direction. Raw slot/life/clone/parent identifiers and RNG state are deliberately omitted. |
| Compact contact geometry | Enabling compact spatial critic features monotonically requests distance and direction products from the shared physical neighbor cache before reset/JIT. Contact membership still uses cell radii plus `adhesion_pad`; no critic-specific neighbor graph is constructed. |

### Derived-interface equations

For one population type, let $a_i$ be the alive indicator and $z_i$ one
column of the per-agent feature matrix. The packed live count, alive-only mean,
and centered population variance are

$$
N=\sum_i a_i,
\qquad
\overline z=\frac{1}{N}\sum_i a_i z_i,
\qquad
\operatorname{Var}_{\rm pop}(z)
=\frac{1}{N}\sum_i a_i(z_i-\overline z)^2.
$$

The reward-facing live fraction is

$$
f_{\rm alive}=\frac{N}{N_{\max}}.
$$

For each field, the shared population-pack tail contains

$$
\overline F_c=\frac{1}{|\mathcal G|}\sum_{\mathbf g}F_c(\mathbf g),
\qquad
E_c^{\rm latest}=\sum_{t,i}A^{\rm efflux}_{t,i,c},
\qquad
L_c^{\rm latest}=L_{c,n}.
$$

Lifecycle score applicability is encoded as

$$
B_i
=1\,\mathbb 1[\text{birth score applies}]
+2\,\mathbb 1[\text{differentiation score applies}]
+4\,\mathbb 1[\text{death score applies}].
$$

If the three associated score components are $s_i^{\rm birth}$,
$s_i^{\rm diff}$, and $s_i^{\rm death}$, the packed score is

$$
s_i
=s_i^{\rm birth}\mathbb 1[B_i\mathbin{\&}1\ne0]
+s_i^{\rm diff}\mathbb 1[B_i\mathbin{\&}2\ne0]
+s_i^{\rm death}\mathbb 1[B_i\mathbin{\&}4\ne0].
$$

For compact critic features, a hard-boundary position coordinate and a wrapped
coordinate are encoded respectively as

$$
q_d^{\rm hard}=2\frac{\operatorname{clip}(x_d;0,L_d)}{L_d}-1,
$$

$$
\theta_d=2\pi\frac{x_d\bmod L_d}{L_d},
\qquad
q_d^{\rm wrap}=(\sin\theta_d,\cos\theta_d).
$$

Velocity and lifecycle progress are scaled as

$$
q_{v,d}=\frac{v_d}{v_{\max,d}},
\qquad
q_\tau=\operatorname{clip}\!\left(\frac{\tau}{\tau_{\min}};0,1\right).
$$

For focal agent $i$ and neighbors $\mathcal N_i^{(t)}$ of type $t$, compact
typed-contact features are

$$
q_{i,t}^{\rm count}=\frac{|\mathcal N_i^{(t)}|}{N_{t,\max}},
\qquad
q_{i,t}^{\rm dist}
=\frac{1}{R_{\max}|\mathcal N_i^{(t)}|}
\sum_{j\in\mathcal N_i^{(t)}}d_{ij},
$$

$$
\mathbf q_{i,t}^{\rm dir}
=\frac{1}{|\mathcal N_i^{(t)}|}
\sum_{j\in\mathcal N_i^{(t)}}\widehat{\mathbf d}_{ij}.
$$

Types with no valid neighbor contribute zeros for their distance and direction
features, and all compact features are zeroed for dead focal slots.
