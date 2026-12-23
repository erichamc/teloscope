# The simulated cell and its environment

This section states what the simulator does in one timestep, in the functional forms the code implements. Bracketed tags point to the code references at the end, whose line numbers refer to the archived build `aa3dea25…`. Eleven of the 18 survey checkpoints run that build. The other seven run six neighbouring builds, and "Build differences" lists what changes. None of those changes touches the store, deposition, uptake, transport or fate rules.

All 18 tasks use a 2-D world of side $L=10$, a $G\times G=64\times64$ field grid (spacing $h=L/G=0.156$, voxel area $\Delta V=h^2=0.0244$), a step $\Delta t=1$ h, no field substeps, and action caps of 1 h$^{-1}$ on every rate.

| Symbol | Meaning |
| --- | --- |
| $c_X(\mathbf{x},t)$, $c_j$ | extracellular field of ligand $X$ (amount per area); its value in voxel $j$ |
| $s_i$, $\sigma_i$ | intracellular secreted store and surface ligand of cell $i$ (amounts) |
| $p,\delta,r,e$ | production, intracellular decay, release and uptake actions |
| $\mathbf{v}_i$ | velocity action, capped at $v_{\max}$ |
| $w_{ij}$ | bilinear weight of cell $i$ on voxel $j$ ($\sum_j w_{ij}=1$, four voxels) |
| $D,\mu,\lambda$ | field diffusion, basal decay, screening length $\sqrt{D/\mu}$ |
| $r_i$, $\rho_{ij}$, $o_{ij}$ | cell radius; contact reach $r_i+r_j+\text{pad}$; overlap $\max(r_i+r_j-d_{ij},0)$ |
| $n_a(\mathbf{x},t)$ | density of cell type $a$ (cells per area) |

## 1. Order of operations

A step maps the state at $t$ to the state at $t+\Delta t$ in a fixed order [1a–1h]. First, every living cell is given an observation of the state at $t$, and the policy samples one action vector from it. Second, all cells move, under forces computed from the positions at $t$. Third, for each cell type in configuration order, the surface ligand and the secreted store are advanced over the step, the amount released is deposited at the cell's new position, and uptake then acts on the field that already contains that deposit. Fourth, policy deaths, policy divisions and differentiation are applied in that order, and the timers advance. Fifth, the whole field diffuses and decays for $\Delta t$. Sixth, non-policy events are applied (basal death and proliferation, susceptibility death, population pulses, mutations) and exogenous fields are written. The next observation is computed from this final state.

Three consequences matter later. Release decided at $t$ is first sensed at $t+\Delta t$, after one full transport step, so every sense-and-respond hop costs at least one step. Ligand is deposited and taken up at the cell's position after it has moved. A cell that dies in a step still releases during it, and a daughter first acts on the next step.

The policy input is the observation vector and a per-cell vector `tf`, which is constant in all 18 tasks (`tf_update_alpha = 0`, no receptors). A cell therefore does not sense its own stores, and the policy has no memory [1i].

## 2. Intracellular store, release and surface ligand

Rate actions are multiplied by the alive mask and clipped, $p\in[0,p_{\max}]$, $\delta\in[0,\delta_{\max}]$, $r\in[0,r_{\max}]$, $e\in[0,e_{\max}]$ [2a]. The caps come from the policy parameter `rate_cap` and equal 1 h$^{-1}$ in every surveyed task [2b]. The store obeys $\dot s=p-ks$ with the actions held constant over the step and

$$k=\max(\delta+r,\;k_{\min}),\qquad k_{\min}=10^{-2}\ \text{h}^{-1}.$$

The code applies the exact solution and the exact integral of the efflux $r\,s$ [2c]:

$$s(t+\Delta t)=s\,e^{-k\Delta t}+\frac{p}{k}\bigl(1-e^{-k\Delta t}\bigr),$$

$$R=r\,\Delta t\Bigl[s\,\varphi_1+\frac{p}{k}\,(1-\varphi_1)\Bigr],\qquad \varphi_1=\frac{1-e^{-k\Delta t}}{k\Delta t}.$$

$R$ is the amount released in the step. When $\delta+r<k_{\min}$ the clip removes store at rate $k_{\min}-\delta-r$ that the cell did not request; that loss is not released. The surface ligand follows the same linear step without efflux, $\sigma(t+\Delta t)=\sigma e^{-k_\sigma\Delta t}+(p_\sigma/k_\sigma)(1-e^{-k_\sigma\Delta t})$ with $k_\sigma=\max(\delta_\sigma,k_{\min})$ [2d]. Actions fixed by `static_actions` replace the policy's, and a store pinned by a mutation is reset to its pinned value after the update [2e].

## 3. Deposition

Voxel centres lie at $(j+\tfrac12)h$. For each axis the grid coordinate is $g=x/h-\tfrac12$, the lower index is $\lfloor g\rfloor$, and the two weights are $1-f$ and $f$ with $f=g-\lfloor g\rfloor$; the four product weights $w_{ij}$ sum to one [3a]. Indices wrap on a periodic world. On a walled world $g$ is clipped to $[0,G-1]$, so a cell within $h/2$ of a wall deposits into the edge voxel only. The released amount enters as concentration [3b],

$$c_j\leftarrow c_j+\frac{R_i\,w_{ij}}{\Delta V},\qquad \Delta V\sum_j\Delta c_j=R_i .$$

## 4. Uptake

The uptake action is a first-order clearance coefficient, not an absolute amount. Each cell demands the amount $U_i=e_i\,\tilde c(\mathbf{x}_i)\,\Delta t$, where $\tilde c$ is the field interpolated at the cell with the weights $w_{ij}$ [4a]. The demand is spread over the same four voxels, summed over cells, and capped by what each voxel holds [4b]:

$$m_j=\min\Bigl(\sum_i U_i\,w_{ij},\;c_j\,\Delta V\Bigr),\qquad c_j\leftarrow c_j-\frac{m_j}{\Delta V}.$$

Only the voxel content and the cap $e_{\max}$ limit uptake. The removed amount is added to a diagnostic total and never enters the cell's store: ligand taken up vanishes [4c].

The code treats the demand $e\,c\,\Delta t$ as an amount. The action $e$ is therefore a clearance rate in area per time, although it shares the cap of 1 with the rate constants in h$^{-1}$; the code does not say whether this is intended. The fraction of a voxel cleared in one step is $e\,\Delta t\,w_{ij}/\Delta V$, and because $\Delta V=0.0244$ uptake saturates far below the cap. For an isolated cell in a locally uniform field the amount removed is $\kappa(e)\,c\,\Delta t$ with

$$\kappa(e)=\frac{1}{\Delta t}\sum_j\min\bigl(e\,\Delta t\,w_{ij},\,\Delta V\bigr)\le\frac{4\Delta V}{\Delta t}=0.098 .$$

$\kappa=e$ only while $e\,\Delta t\max_j w_{ij}\le\Delta V$, that is for $e$ below 0.025 to 0.1 depending on where the cell sits within its voxel. At $e=1$ the cell empties its four voxels and $\kappa\approx0.09$ averaged over positions. Cells that share a voxel share its content.

## 5. Field transport

Transport is the exact exponential of the semi-discrete operator, applied once per step to every field [5a–5c]:

$$\mathbf{c}\leftarrow\max\!\bigl(0,\;e^{\Delta t\,(D\,\Delta_h-\mu)}\,\mathbf{c}\bigr),$$

where $\Delta_h$ is the five-point Laplacian on the grid. In mode space each mode is multiplied by

$$\exp\!\Bigl\{-\Delta t\Bigl[\frac{D}{h^2}\bigl(4-2\cos\theta_y-2\cos\theta_x\bigr)+\mu\Bigr]\Bigr\},$$

with $\theta=2\pi k/G$ for periodic worlds (`spectral_wrap`, Fourier modes) and $\theta=\pi k/G$ for walled worlds (`spectral_neumann`, cosine modes, no flux through the walls). For $qh\ll1$ the bracket tends to $Dq^2+\mu$, so the continuum limit is

$$\partial_t c=D\nabla^2c-\mu c+\text{sources}-\text{sinks},\qquad \lambda=\sqrt{D/\mu}.$$

The four secreted ligands have $(D,\mu)=(0.02,0.2)$, $(0.02,0.02)$, $(0.2,0.2)$, $(0.2,0.02)$, giving $\lambda=0.32,\,1.0,\,1.0,\,3.2$. Noisy migration instead gives the first ligand $(0.2,0.02)$. Exogenous cue fields have $D=\mu=0$ and are overwritten each step. `world.boundary` and `world.field_solver.method` select the solver: every periodic task uses `spectral_wrap` and every walled task `spectral_neumann`. The explicit and implicit solvers, and the `substep_duration` option that repeats store update, deposition, uptake and transport with actions and positions frozen, are not used by any of the 18 tasks [5d].

## 6. Sensing

`field:X:mean` is $\tilde c_X(\mathbf{x}_i)=\sum_j w_{ij}c_j$, the same bilinear stencil as deposition [6a]. `grad:X:x` and `grad:X:y` are central differences on the grid, $(c_{j+1}-c_{j-1})/(2h)$ along the axis, with periodic or edge-replicated neighbours, interpolated to the cell with $w_{ij}$ [6b]. They are in concentration per world length. Positions are stored as $(y,x)$: `x` is the second component and the second grid axis.

Contact features use the physical interaction geometry, not the configured `contact.radius`, which is read only in 0-D worlds [6c]. This is true in the archived build. The neighbours of cell $i$ are all other living cells of any type with $d_{ij}\le\rho_{ij}=r_i+r_j+\text{pad}$, each weighted by $\omega_{ij}=1-d_{ij}/\rho_{ij}$ [6d]. With $\sigma^X_j$ the neighbour's own surface ligand (zero for types lacking the channel),

$$\texttt{contact:}X\texttt{:sum}=\sum_j\omega_{ij}\,\sigma^X_j,\qquad \texttt{contactdir:}X=\frac{\sum_j\omega_{ij}\,\sigma^X_j\,\hat{\mathbf{u}}_{ij}}{\max\bigl(\sum_j\omega_{ij}\,\sigma^X_j,\;10^{-6}\bigr)},$$

where $\hat{\mathbf{u}}_{ij}$ points from $i$ to $j$ [6e]. The sum is not normalized; the direction is a ligand-weighted mean unit vector of norm at most one. Observations of dead slots are zero.

## 7. Movement

The velocity action is clipped component by component to $[-v_{\max},v_{\max}]$, so the speed can reach $\sqrt2\,v_{\max}$ [7a]. Pair forces use the geometry of the state at $t$. For each neighbour within reach the signed strength is

$$S_{ij}=k_{\text{adh}}\,\omega_{ij}-k_{\text{rep}}\,o_{ij}-\mathbb{1}[o_{ij}>0]\,\max(\mathbf{v}_i\!\cdot\!\hat{\mathbf{u}}_{ij},0),$$

and the update is overdamped with unit mobility [7b, 7c]:

$$\mathbf{x}_i(t+\Delta t)=\mathcal{B}\Bigl[\mathbf{x}_i+\Delta t\Bigl(\mathbf{v}_i+\sum_jS_{ij}\,\hat{\mathbf{u}}_{ij}\Bigr)\Bigr].$$

$\mathcal{B}$ wraps modulo $L$ on periodic worlds and clips the centre to $[r_i,L-r_i]$ on walled ones. The last term of $S_{ij}$ cancels the part of a cell's own active velocity directed into an overlapping neighbour; the neighbour is pushed only through $k_{\text{rep}}o_{ij}$. The surveyed tasks have $k_{\text{rep}}=0.3$, except Organizer election, whose cells are fixed and which has $k_{\text{rep}}=0$. All have $k_{\text{adh}}=0$, and surface-ligand mechanics is disabled. When enabled it adds $A_{ij}\omega_{ij}-B_{ij}o_{ij}$ with $A_{ij},B_{ij}=\min(\alpha\,\boldsymbol\sigma_i^{\!\top}M\boldsymbol\sigma_j,\text{cap})_+$; for overlapping pairs these terms can only add repulsion [7d]. The configured `physics.drag` is not read by the environment [7e]. Types with the velocity action disabled still move under pair forces; only `stationary` types are fixed. A type with `random_move_scale` $=\eta$ (the untrained type C of Immune surveillance) draws each velocity component uniformly from $\pm\eta v_{\max}$ every step [7a].

## 8. Fate events

The policy draws the division and death decisions. It samples $B\sim\text{Bernoulli}(b)$ and $Q\sim\text{Bernoulli}(q)$ from its logits and passes the 0/1 values as `p_birth` and `p_die` [8a]. The environment only thresholds them [8b]. A living cell dies if $Q>0.5$ and its death timer has reached `min_death_time` (zero in all tasks). A surviving cell divides if $B>0.5$, its division timer satisfies $\tau\ge T_{\min}$, and a free slot exists. The timer is tested before it advances, is zero for parent and daughter after a division, and otherwise grows by $\Delta t$ per step. Successive divisions of one cell are therefore at least $T_{\min}/\Delta t+1$ steps apart, and the mean interval at constant $b$ is $T_{\min}+\Delta t/b$ [8c]. Initial timers are uniform on $[0,T_{\min})$.

Each type has `max_agents` slots. If more parents qualify than slots remain, the first in the live-slot list divide and the others keep their timers [8d]. The daughter is placed one parent radius from the parent in a uniformly random direction, then wrapped or clipped into the world [8e]. Parent and daughter each keep half of every surface and secreted store; `tf`, clone identity and mutations are copied [8f]. A dead cell's slot is zeroed and recycled, and its stores vanish without entering the field [8g].

`p_differentiate` is a probability vector over target types, which the policy samples from a Dirichlet distribution; the environment normalizes it and draws one target per cell [8h]. In stem mode (`stem: true`) the draw sets the type of the daughter at division. A daughter of another type starts with empty stores, except that channels named in both types are halved between parent and daughter. In replacement mode (`stem: false`) every living cell that is not dividing draws a target each step. If the target is another type with a free slot, the cell is replaced at the same position by a cell of that type with empty surface and secreted stores and zero timers [8i].

Non-policy events follow field transport: susceptibility death with probability $1-\prod_m[1-\text{sigmoid}(\gamma_m(z_m-\theta_m))]$ over configured field or contact exposures $z_m$, basal death with per-step probability `death_prob`, and basal division with per-step probability `proliferation_prob` for cells past $T_{\min}$, realized like a policy division [8j].

## 9. Continuum limit

Let $n_a$ be the density of type $a$, $\bar s_{a}$ the mean store per cell, and $\bar\sigma_a$ the mean surface ligand. Treating each cell's actions as functions of its local observation, $p=\pi_p(\mathbf{o})$ and so on, the rules above give for each ligand

$$\partial_tc=D\nabla^2c-\mu c+\sum_an_a\,\langle r\,s\rangle_a-\sum_an_a\,\langle\kappa(e)\rangle_a\,c+J^{\text{exo}},$$

$$\partial_t(n_a\bar s_a)+\nabla\!\cdot(n_a\bar s_a\,\mathbf{u}_a)=n_a\bigl[\langle p\rangle_a-\langle k\,s\rangle_a\bigr]-\bigl(d_a+\textstyle\sum_bT_{a\to b}\bigr)\,n_a\bar s_a,$$

$$\partial_tn_a+\nabla\!\cdot(n_a\mathbf{u}_a)=(\beta_a-d_a)\,n_a+\sum_b\bigl(T_{b\to a}n_b-T_{a\to b}n_a\bigr),$$

$$\mathbf{u}_a=\langle\mathbf{v}\rangle_a-\tfrac{4\pi}{3}\,k_{\text{rep}}\,r^4\,\nabla n_{\text{tot}} .$$

Division conserves $n\bar s$ because stores are halved; death and replacement differentiation destroy it. The uptake sum holds while cells do not share voxels. The observation entering the response functions is $\mathbf{o}=(c,\nabla c,C,\hat{\mathbf{g}})$ with, for slowly varying densities and a common reach $\rho$,

$$C_X\simeq\frac{\pi\rho^2}{3}\sum_bn_b\bar\sigma^X_b,\qquad \hat{\mathbf{g}}_X\simeq\frac{\rho}{4}\,\nabla\ln\sum_bn_b\bar\sigma^X_b .$$

The rates are $\beta\simeq b/(\Delta t+b\,T_{\min})$ below capacity and zero at $N_a=N_{\max}$, $d\simeq q/\Delta t$ plus the basal and susceptibility terms, and $T_{a\to b}\simeq\langle\pi_{a\to b}\rangle/\Delta t$.

These equations rest on six approximations. Hourly decisions are treated as continuous rates, which needs $k\Delta t$, $\mu\Delta t$ and $q\Delta t$ small. With caps of 1 h$^{-1}$ the store does not satisfy this, and the exact maps of §2 should be kept where rates approach the cap. The release of a step enters as one lump before transport, which lowers a steady field by the factor $\mu\Delta t/(e^{\mu\Delta t}-1)$ (0.90 at $\mu=0.2$, 0.99 at $\mu=0.02$) and imposes the one-step delay of §1. The deposition, sensing and gradient stencils, $2h$ to $4h$ wide, are taken as points, which holds for $\lambda\ge1$ but is marginal for the ligand with $\lambda=0.32\approx2h$. Cells are points for transport, and their radius enters only contact and mechanics. Averages of nonlinear responses are replaced by responses to average observations, which neglects policy noise, pair correlations and the small cell numbers (at most 256 slots per type); the pressure term in $\mathbf{u}_a$ is the uncorrelated mean-field form of soft repulsion between cells of equal radius $r$ and does not describe jammed packings. The division timer is replaced by an effective rate, which ignores age structure.

## Build differences

Seven package builds serve the 18 checkpoints: the archived build (Cued aggregation, Group sizing, Partner sorting, Core–shell assembly, Noisy migration, Positional domains, Scale-invariant morphogen, Scale-dependent gradient, Population control, Traveling waves and Signal relay) and six others. The store, field, neighbour, contact, surface-mechanics and lifecycle modules are byte-identical across all seven, and the step function differs only as follows. The builds for Developmental zonation, Synchronized oscillation and Immune surveillance read `physics.contact_forces` and exempt a type from pair forces when it is false, which applies to type B of Immune surveillance only; the archived build has no such key. The two builds for Axis selection, Organizer election and Spot spacing do the same and encode observations as rotation invariants: the scalars of §6, the norm of each direction vector, and the pairwise dot and cross products of those vectors. They also clip the speed rather than each velocity component and read the velocity action in the frame of the strongest sensed direction, but none of these three tasks enables velocity. The build for Stem proportioning is older and clips positions to $[0,L]$ rather than $[r,L-r]$ on walled worlds; that task is periodic.

## Code references

The file names below refer to the original simulator package. See the corresponding modules under `framework/biomarl`.

- [1a] observation then step: `agents/policies/rollout.py:568`, `:737`
- [1b] action decoding, then mechanics before any chemistry: `env:7183-7191`
- [1c] per-type surface, store, deposition, uptake: `env:7193-7332`
- [1d] policy death, division, differentiation: `env:7428-7474`, `env:7528-7614`, `env:7635-7644`
- [1e] timers: `env:7646-7667`
- [1f] field transport: `env:7691`
- [1g] non-policy events, step index, exogenous fields: `env:7699-7707`, `env:6888-6902`
- [1h] cache for the next observation (field samples, gradients, geometry): `env:7735-7742`, `env:1724-1842`
- [1i] policy inputs: `agents/policies/biopolicy.py:1297-1306`, `:1041-1057`
- [2a] alive mask and clips: `env:6157`, `env:6272-6279`
- [2b] caps: `utils/biophysics.py:40-53`, `env:2404-2410`, `env:2613-2616`
- [2c] store and integrated release: `envs/core/biochem_update.py:4`, `:32-71`; call at `env:7256-7262`
- [2d] surface step: `envs/core/biochem_update.py:7-29`; call at `env:7227`
- [2e] static actions and pinning: `env:6225-6237`, `env:7229`, `env:7264`
- [3a] stencil: `env:1404-1441`
- [3b] deposition and voxel measure: `env:5963-6004`, `env:1904-1907`; call at `env:7272-7280`
- [4a] demand: `env:7323-7325`, sampling `env:6029-6063`
- [4b] removal and cap: `env:6065-6100`
- [4c] removed amount only logged: `env:7326-7332`
- [5a] solver dispatch and precomputed kernels: `env:6678-6735`, `env:6635-6667`
- [5b] periodic kernel: `envs/core/fields.py:11-19`, `:63-68`
- [5c] no-flux kernel: `envs/core/fields.py:30-36`, `:49-60`, `:88-96`; $D/h^2$ at `env:1907`
- [5d] solver and substep configuration, other solvers: `env:2873-2890`, `env:6737-6772`, `env:6904-7033`, `envs/core/fields.py:119-253`
- [6a] field value: `env:4469-4483`, `env:1491-1509`
- [6b] gradient: `envs/core/fields.py:283-298`, `env:1737-1741`, `env:4485-4495`
- [6c] reach from radii and pad; `contact.radius` only in 0-D: `env:3248-3258`, `env:4504`
- [6d] neighbour set and weight: `envs/core/neighbors.py:176-199`, `:343-367`
- [6e] contact sum and direction, axis order: `env:554-584`, `env:612-654`, `env:4497-4562`
- [7a] velocity clip and random movement: `env:6352-6371`
- [7b] pair strengths and forces: `env:6475-6535`
- [7c] position update and walls: `env:6537-6548`, `env:1452-1488`
- [7d] surface mechanics: `envs/core/surface_mechanics.py:13-58`, `env:6489-6522`
- [7e] `drag` declared and validated only: `config/schemas.py:472`, `utils/validate.py:1227`
- [8a] policy sampling of lifecycle and other heads: `agents/policies/biopolicy.py:1602-1647`, `:188-201`, `:255-265`
- [8b] thresholds and refractory test: `env:7429-7453`, `env:7547-7560`, `utils/lifecycle.py:36-39`
- [8c] timer update and initial phases: `env:7646-7667`, `env:3976-3994`
- [8d] capacity: `env:7534-7546`, `env:5137-5143`
- [8e] daughter placement: `env:5155-5165`
- [8f] store split and inheritance: `env:394-404`, `env:5170-5200`
- [8g] removal and zeroing: `env:5092-5118`, `env:5034-5090`, `env:7473-7474`
- [8h] Dirichlet sample, normalization, categorical draw: `agents/policies/biopolicy.py:1649-1653`, `env:5242-5251`, `env:5666-5669`
- [8i] stem and replacement differentiation: `env:5601-5735`, `env:5737-5820`, `env:5253-5392`, `env:2842-2868`, `envs/adapter/execution_plan.py:121-135`
- [8j] non-policy deaths and births: `env:7829-7843`, `env:7879-7921`, `env:6565-6633`

## Numerical checks

The numerical checks used the archived runtime with Traveling waves for the walled world, Cued aggregation for the periodic world and active movement, and Population control for fate events. Repeating the Traveling waves checks in the build used for Synchronized oscillation gave identical results. The store and release formulas of §2 matched the code to $2\times10^{-7}$ over 2000 random $(s,p,\delta,r)$, and matched an independent quadrature of $\dot s=p-ks$, $\dot R=rs$ to $3\times10^{-7}$; with $\delta=r=0$ a store of 2 fell to $2e^{-0.01}$ and nothing was released. After one full step from an empty field, the field total times $\Delta V$ equalled $\sum_iR_i\,e^{-\mu\Delta t}$ to a relative $2\times10^{-7}$ for all four ligands, which confirms mass-conserving deposition, the concentration units and that deposition precedes transport. For uptake from a uniform field, the removed amount equalled $e\,c\,\Delta t$ for $e\le0.02$ and doubled when $c$ doubled; at $e=0.1$ it was 0.75 of the demand and at $e=1$ it was $4\Delta V c=0.098c$, with the four voxels emptied. Setting $e=1$ for all cells left every store identical to the $e=0$ run. A cosine mode with indices $(2,3)$ on the walled grid was multiplied by 0.798019, 0.955402, 0.633671 and 0.758642 for the four ligands, equal to the discrete-Laplacian prediction of §5 to $10^{-6}$ and within 0.05% of $e^{-(Dq^2+\mu)\Delta t}$; Fourier modes on the periodic grid agreed with the discrete prediction likewise. At index 8 (wavelength 1.25) on the periodic grid the discrete and continuum factors for $D=0.2$ were 0.0067 and 0.0052. In a linear field the sensed value matched the field at the cell to $10^{-6}$ and the sensed gradient returned the imposed slopes with `x` on the second position component. Two cells with $r=0.5$, zero pad and configured `contact.radius` $=0.5$ at distance 0.8 gave a contact sum of $0.2\,\sigma_j$ and a unit direction; at distance 1.05 both were zero. An overlap of 0.2 displaced each cell by $k_{\text{rep}}\,o\,\Delta t=0.06$; an active velocity toward an overlapping neighbour was cancelled and one directed away was applied in full; a moving cell's deposit was centred on its post-move position. With `p_birth` $=1$ a cell with $T_{\min}=21$ divided at steps 1, 23 and 45; `p_birth` $=0.4$ produced no division; parent and daughter each held half the store and half the surface ligand, the daughter lay one radius away, and both timers were zero. With one free slot and two requesting parents, one divided. A cell given `p_die` $=1$ and `p_birth` $=1$ died without dividing, its store was zeroed, and the field total equalled that of the run in which it lived.
