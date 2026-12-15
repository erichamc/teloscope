# Can intermittent secretion leave a permanent false differentiation mark?

A spatially uniform strip in a Meinhardt branching model can be stable to small perturbations yet acquire a lasting differentiation mark after a burst of secretion noise. With four independently releasing sources per site, 68 of 256 strips acquired such a mark by the end of recovery. A local reduction of secretion when activator was abundant eliminated these marks in this sample. The same regulation suppressed the intended transverse instability at a nearby tip state. Both states had almost identical resting activator concentrations.

## The branching model

Meinhardt’s model for lines and nets lays down a succession of differentiated cells behind a moving activator peak. Guo and colleagues isolated its activator and inhibitor dynamics on a growing stalk. They found that stalk widening can admit a transverse mode that splits a tip peak, while longitudinal side branching has a different origin. In their full model a substrate field and a local bistable differentiation variable give the pattern a history. [Meinhardt (1976)](https://pubmed.ncbi.nlm.nih.gov/1010155/) · [Guo et al. (2014), especially Figs. 10, 11 and S2](https://doi.org/10.1371/journal.pone.0102718)

Following the published local reduction, hold substrate $S$ and background differentiation $Y$ fixed. The two evolving fields obey

$$
\partial_t A = c S A^2/H - \mu A + \rho_A Y + D_A\nabla^2 A,\qquad
\partial_t H = c S A^2 - \nu H + \rho_H Y + D_H\nabla^2 H.
$$

The Figure 10 parameters are $c=0.002$, $\mu=0.16$, $\nu=0.04$, $\rho_A=0.03$, $\rho_H=0.0001$, $D_A=0.02$ and $D_H=0.26$. The published stalk interior provides the first state $(S,Y)=(0.60,1)$. Two local states chosen for this assay at $S=0.35$ straddle the transverse instability. With $Y=0.27$ the uniform steady state is stable to every mode on the strip. With $Y=0.24$ the uniform mode is stable and the fastest spatial mode grows. Their respective resting activator values are 0.11186 and 0.11173. Each comparison starts both arms at exactly the same concentrations, with identical transport, autocatalysis, inhibition and source activity draws.

## The secretion challenge

At each of 32 fixed sites separated by 0.3 model length units, $N$ emitters independently release with probability one half in each unit of model time. Multiply the differentiated-cell activator secretion term $\rho_A Y$ by $2B/N$ for $B\sim\mathrm{Binomial}(N,1/2)$. The mean is one and its standard deviation is $1/\sqrt{N}$. The autocatalytic source, inhibitor dynamics and reflecting boundaries keep the published form. Varying $N$ changes the intermittency at fixed mean production. A site represents a local source compartment. The construction assigns no molecular copy number or cell density to either tissue.

The feedback arm further multiplies that same release term by $1/[1+g(A/A_*-1)]$, with $A_*$ the local uniform operating point. At $g=0$ this is the published constitutive source. The native checkpoint’s episode-averaged short-signal release fell from 0.17153 to 0.13075 in a one-hour, secretion-head-only doubling of the sensed level. Matching this single fold change gives $g=0.31189$ for this choice of response curve. It fixes an illustrative dimensionless gain. Molecular identity, feedback curvature, comparator kinetics and the duration of a release burst were never fit to the checkpoint. A separate control rescales the regulated release to preserve the published arm’s total at *every numerical step*, including its stochastic fluctuations. This uses global normalization as an experimental control. Checkpoint release measurements

### What the receivers remember

At every site a passive receiver follows the original commitment equation, $\dot z=0.008 A-0.1 z+z^2/(1+10z^2)$. Start the receiver on its low stable branch at $A_*$. At $A=0$, the intermediate unstable root is $z=(1-\sqrt{0.6})/2\simeq0.11270$. Crossing this root commits the receiver even if all future activator is removed. Holding $S,Y$ fixed prevents a switched receiver from changing its neighbors’ signals. This measures the capacity of the chemical disturbance to write a persistent mark. Simulating the full four-field feedback after such a mark is a separate test.

In the stable $Y=0.27$ strip, both noiseless arms stay uniform and all receivers remain uncommitted. Run the paired source challenge for 128 model time units, then give every site its ordinary mean activity for a further 128 units. The fields and receivers continue to evolve during recovery.

| Emitters per site | Published source, strips with a committed receiver by end of noise | Regulated source, by end of noise | Published source, by end of recovery | Regulated source, by end of recovery |
|---|---:|---:|---:|---:|
| 1 | 120/256 | 1/256 | 201/256 | 3/256 |
| 4 | 6/256 | 0/256 | 68/256 | 0/256 |
| 16 | 0/256 | 0/256 | 3/256 | 0/256 |
| 64 | 0/256 | 0/256 | 0/256 | 0/256 |

For four emitters the mean unregulated and regulated source fluxes during challenge were 1.0001 and 0.9973 times nominal. Enforcing identical total flux at every step again gave 0/256 regulated commitments at the end of recovery. Source intermittency can put the chemical trajectory on a path that commits a receiver after the noisy input has ended. Repeating all 256 four-emitter trials at half and quarter time step reproduced the same 6 and 68 published-source counts and both regulated zeros. The finite sample permits rare events in conditions with zero observed switches.

### The cost at a tip

Define contrast as the signed amplitude of $\cos(2\pi x/L)$ in $A/A_*$ on the strip. Positive amplitude means elevated activator at both ends. A stable strip starts exactly uniform. A tip strip starts with 2% positive activator contrast and uniform inhibitor. The profile is a chemical precursor to tip splitting in this assay. It measures neither a completed branch nor tissue connectivity.

| Local state and measurement | Published source | Regulated source |
|---|---:|---:|
| Mature stalk, four emitters, either-phase contrast reaches 10% during challenge | 54/256 | 10/256 |
| Stable near onset, four emitters, same criterion | 174/256 | 57/256 |
| Tip window, linear growth rate of transverse mode | +0.0099 | −0.0122 |
| Tip window, noiseless contrast after 128 units | 8.1% | 0.5% |
| Tip window, four emitters, intended phase exceeds 5% and is the dominant spatial mode at time 128 | 106/256 | 53/256 |

At just one emitter per site the same tip readout increased from 44/256 to 63/256 under regulation. At 64 emitters it fell from 173/256 to 0/256. A noisy profile can satisfy the spatial criterion even when its deterministic growth rate is negative. At $S=0.35$, a half-strength response preserves positive growth of the two-edge mode at $Y=0.230$ and $0.235$, and loses it at $0.240$. Both the operating state and the assay endpoint matter to the direction of the comparison.

The local linear prediction identifies how secretion regulation acts. It subtracts $g\rho_A Y/A_*$ from the activator diagonal of every spatial mode’s reaction–diffusion Jacobian. This reduces amplification of disturbances near onset and can remove positive growth of a transverse splitting mode. It has much less scope to improve a stable, densely sampled stalk. The near-onset compartment and the tip even have nearly identical resting $A$. The learned tissue’s additional broad-gradient fate response and gap-dependent motion could allow it to maintain local support while using other information to select outgrowth. That interpretation requires interventions on the moving tissue. This reduction tests the secretion tradeoff alone.

Traditional patterning models already address several of these phenomena. Stochastic Turing theory shows how noise can generate spatial order. A recent off-lattice implementation couples Gierer–Meinhardt kinetics to adhesion, physical cell interactions and stochastic division axes to grow filaments. The open comparison here concerns the particular feedbacks that preserve a protrusion’s attachment through individual births, deaths and rearrangements. [Butler & Goldenfeld (2011)](https://doi.org/10.1103/PhysRevE.84.011112) · [Kaity & Lobo (2026)](https://doi.org/10.1016/j.jtbi.2025.112354)

## Reproduction

Run `python feedback_meinhardt.py` from this directory with NumPy and SciPy. The analysis checks the equilibrium, analytic Jacobian, reflecting-boundary eigenmode, covariance equation and measured spatial coefficient against independent calculations. The JSON includes paired event gains and losses, thresholds of 5%, 10% and 20%, source-count and gain sensitivity, and temporal integration checks. Linear predictions use the exact one-unit propagator for the finite-difference strip with a held random source. The nonlinear runs use explicit Euler steps of 0.125 model time units and shared source realizations across arms. [Executable analysis](feedback_meinhardt.py) · Full numerical results
