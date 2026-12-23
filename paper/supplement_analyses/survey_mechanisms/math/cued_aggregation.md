# Cued aggregation

Twenty-four mobile cells in a periodic world of side $L=10$ must gather while a uniform external cue is high and scatter while it is low. The cue steps to a new level between 0 and 1 every 48 to 80 h. The extracted mechanism is chemotaxis toward ligands that every cell releases, with a sign and strength that the cue sets, plus a drift that carries lone cells across the tissue until a group captures them. It is a Keller–Segel system with two ligands of different range, a switchable sign and a common drift. The symbolic rule described here was revised to match the responses of the neural policy. Panel letters refer to the task page of Fig. S_survey_mechanisms. Lengths are in world units (a cell is 0.5 across), times in hours. "Neighbors" is the task's count of other cells within 0.85, averaged over cells.

## The cell

A cell senses the cue $u$, the local level $c$ of ligand C, and the local gradients $\nabla C$ and $\nabla D$, once per hour. Steering is proportional to the gradient up to a top speed. Write

$$T(\mathbf g;\chi,V)=V\tanh\!\left(\frac{\chi|\mathbf g|}{V}\right)\frac{\mathbf g}{|\mathbf g|},$$

which is $\chi\mathbf g$ for small gradients and has size $V$ for steep ones. The symbolic policy steers with

$$\mathbf s=\begin{cases} T\big(\nabla C;\ \chi_C\,(2u-1)\,d(c),\ V\big), & u\ge 0.5\\[4pt] -T(\nabla D;\ 0.062,\ 0.09)-T(\nabla C;\ 0.057,\ 0.035), & u<0.5\end{cases}\qquad d(c)=\frac{1}{1+(c/2)^2},$$

with $\chi_C=0.39$ and $V=0.13$ per hour, and moves at

$$\mathbf v=\left(1-\frac{|\mathbf s|}{V}\right)\mathbf b+\mathbf s+\boldsymbol\xi .$$

Here $\mathbf b$ is a fixed drift of size $b=0.08$ per hour, the same vector for every cell, and $\boldsymbol\xi$ is a normal jitter of standard deviation $\sigma=0.016$ per axis. Each velocity component is clipped at 0.146. The terms are the numbered interactions of the page. The cue sets the sign of steering at 0.5 and the strength of the climb above it (interaction 2). At high cue the cell climbs the C gradient (3), with a sensitivity that falls as local C rises (4). At low cue it descends the D gradient and, more weakly, the C gradient (5). A cell that senses little gradient drifts, and steering replaces the drift (6). Synthesis is set so that each cell releases

$$q_C=0.55,\qquad q_D=0.33\ \text{per hour}$$

at any cue (interaction 1). Store decay 0.4 and export 0.6 per hour are the same for both ligands.

Every constant was read from the neural policy's responses on recorded cell states (panels C–H). The two policies compare as follows.

- **Release.** The neural policy releases C at 0.49, 0.58 and 0.68 per hour at cue 0, 0.5 and 1, and D at 0.37, 0.35 and 0.25 (C). The rule uses one rate for each. The neural policy also releases ligands A and B (0.14 to 0.26 per hour), which the rule lacks.
- **Cue.** Neural steering along a C gradient of 0.2 changes sign at $u\approx0.45$ and then rises in proportion to the cue: 0.005, 0.024 and 0.052 per hour at $u=0.5$, 0.7 and 1. The rule gives 0, 0.019 and 0.045 (D). The neural descent of D persists up to $u\approx0.6$, so the net response to a neighbor changes sign near 0.5.
- **C at high cue.** On high-cue states the neural policy climbs a C gradient of 0.2 at 0.019 per hour and one of 1.5 at 0.110. The rule gives 0.022 and 0.106 (E). The neural policy does not climb D there ($-0.001$ and $-0.021$ per hour). The rule has no response to D at high cue.
- **Local C.** At cue 1 the neural climb of a gradient of 0.1 is 0.029, 0.027, 0.016 and 0.005 per hour at $c=0$, 1, 2 and 4. The rule gives 0.038, 0.031, 0.019 and 0.008 (F).
- **Low cue.** The neural policy descends a D gradient of 0.1 at 0.0062 per hour and one of 1.5 at 0.076. The rule gives 0.0062 and 0.070. It descends a C gradient of 0.1 at 0.0055 per hour and one of 0.7 at 0.033 (rule 0.0056 and 0.028). Above a C gradient of about 1.2 the neural policy climbs C instead ($+0.023$ at 1.5), which the rule does not (G).
- **Drift.** With no C or D gradient the neural policy commands 0.073 per hour at cue 1 and 0.089 at cue 0, in nearly the same direction. The rule uses the mean of the two vectors. An imposed C gradient of 0.45 lowers the neural drift to 0.049 per hour and one of 1.5 to 0.031. The rule gives 0.030 and 0.005 (H). The spread of the sampled neural velocity is 0.016 per axis.

Cuts in 24 worlds show that each term matters in the neural tissue (I–N, 95% intervals of the paired change in neighbors on high-cue plateaus unless stated). Stopping C release: $-2.18$ $[-2.51,-1.84]$ (rule $-2.09$). Inverting the cue at the motor reverses the behavior: 0.59 neighbors at high cue and 3.85 at low (rule 0.00 and 2.88). Hiding the C gradient from the motor: $-3.14$ $[-3.59,-2.69]$ (rule $-2.09$). Reading local C as zero: $+0.57$ $[0.19,0.94]$ (rule $+0.21$ $[0.14,0.29]$). Hiding the D gradient leaves 2.49 neighbors 8 h after the cue falls, against 0.73 ($+1.77$, $[1.44,2.10]$; rule $+1.68$). Removing the drift: $-0.22$ $[-0.41,-0.03]$ on the worlds' own cue schedules and $-0.29$ $[-0.43,-0.15]$ under the imposed cue of panel P (rule $-0.24$ and $-0.60$). The grading by the cue matters too. When the neural motor reads the cue as 0 or 1, plateaus with a cue between 0.5 and 0.65 hold 4.06 neighbors in place of 2.24 ($+1.82$, $[0.93,2.71]$; rule $+1.84$, $[1.42,2.26]$).

## The medium

Released ligand diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu c+\text{sources}$, with $D_c=0.2$ for both ligands, $\mu_C=0.2$ and $\mu_D=0.02$ per hour. C therefore lives 5 h and reaches $\lambda_C=\sqrt{D_c/\mu_C}=1$, and D lives 50 h and reaches $\lambda_D=3.2$. The mean spacing of 24 cells in the world is about 2, so a cell's C reaches its nearest neighbors and its D reaches several shells of them. A resident cell that releases $q$ per hour makes the steady field

$$c(r)=\frac{q}{2\pi D_c}\,K_0\!\left(\frac r\lambda\right),\qquad |\nabla c|(r)=\frac{q}{2\pi D_c\lambda}\,K_1\!\left(\frac r\lambda\right),$$

with $K_0,K_1$ modified Bessel functions. At distances 1, 2 and 3 the C gradient is 0.26, 0.061 and 0.018 and the D gradient is 0.24, 0.10 and 0.055. Putting these into the steering law gives the speed one cell imparts to a neighbor: 0.076, 0.021 and 0.006 per hour toward it at cue 1, and 0.029, 0.010 and 0.004 per hour away from it at low cue. Attraction is short-ranged and repulsion long-ranged. A group of four draws a cell in at 0.126, 0.072 and 0.024 per hour from the same distances.

With cell density $n=N/L^2=0.24$, release in hourly lumps gives uniform levels $\bar c=nq\,e^{-\mu}/(1-e^{-\mu})$, that is 0.60 for C and 3.92 for D. The symbolic tissue has 0.60 and 3.88 (D is still filling at 200 h), and the neural tissue 0.63 and 3.80.

## Gathering and scattering

**Continuum form.** For a cell density $n(\mathbf x,t)$ the rule and the medium give

$$\partial_t n=D_m\nabla^2n-\nabla\!\cdot\!\big(n\,\mathbf v\big),\qquad \partial_tC=D_c\nabla^2C-\mu_CC+q_Cn,\qquad \partial_tD=D_c\nabla^2D-\mu_DD+q_Dn,$$

with random motility $D_m=\sigma^2/2=1.3\times10^{-4}$. A uniform drift moves every cell alike, so in the frame that moves with the cells the linear problem about the uniform state keeps its form (the fields then carry an advection term, which we neglect here and treat below, and steering lowers the drift by $|\mathbf s|/V$, which we also neglect). A density mode of wavenumber $k$ grows at a rate $s$ that solves

$$s+D_mk^2=n\,k^2\left[\frac{q_C\chi_C^{\rm eff}}{s+\mu_C+D_ck^2}+\frac{q_D\chi_D^{\rm eff}}{s+\mu_D+D_ck^2}\right].$$

At high cue $\chi_C^{\rm eff}=\chi_C(2u-1)\,d(\bar c)$ and $\chi_D^{\rm eff}=0$. At $u=1$ this is 0.35 and every mode is unstable. The growth rate rises from 0.055 per hour for the longest wave ($k=2\pi/L$) to 0.19 per hour at the mean cell spacing (2.0) and 0.21 at a wavelength of 1.25, with the limit $nq_C\chi_C^{\rm eff}/D_c=0.23$ per hour. Small groups therefore form first and then merge. The rates scale with $2u-1$: at $u=0.75$ they are half as large (0.03 to 0.11 per hour) and at $u=0.55$ a tenth (0.006 to 0.02 per hour). At low cue $\chi_C^{\rm eff}=-0.057$ and $\chi_D^{\rm eff}=-0.062$, every mode decays at 0.05 to 0.07 per hour, and the uniform state is stable.

The rule therefore predicts that the tissue gathers for any cue above 0.5, slowly just above it. Under a constant cue the reduced model has 0 neighbors up to 0.45, 0.4 at 0.5, 3.3 at 0.55, 4.3 at 0.6 and 4.6 to 4.7 from 0.7 (hours 128 to 256). The symbolic tissue has 0.5, 3.3, 4.3 and 4.6 to 4.7, and the neural tissue 0.6, 4.7, 4.9 and 4.8 to 5.3 (panel Q). On the worlds' own schedules, where a plateau lasts 48 to 80 h, the grading shows directly: plateaus with a cue of 0.5 to 0.65, 0.65 to 0.8 and above 0.8 hold 1.7, 2.6 and 2.9 neighbors in the symbolic tissue and 2.2, 3.7 and 4.1 in the neural tissue.

**Particle form.** The tissue has only 24 cells and gradients soon exceed the linear range, so the predictions on the page come from the particle form of the same system. Point cells with a hard core of one diameter move by the symbolic rule. The fields are the exact solution of the diffusion equation for the cells' past positions, carried as $25\times25$ Fourier coefficients with no grid. The order within an hour follows the simulator (sense, move, release, one hour of transport). No parameter is fitted. This model reproduces the symbolic tissue closely in every condition (panels O–T), which shows that grid stencils play no part in the rule's behavior. Contact mechanics do. Without the hard core the model packs its groups to a spacing of 0.05 instead of 0.45, counts 6.0 high-cue neighbors instead of 3.3, and takes 11.7 h instead of 3.8 h to lose half of them when the cue falls.

**Drift and capture.** A lone cell moves through the C it has released. A cell that moves at speed $w$ leaves hourly deposits behind it. It senses before it moves and releases after it moves, so a deposit that has spread for $j$ hours lies $w(j-1)$ behind it, and the summed gradient at the cell is

$$g_w=\sum_{j\ge1}\frac{w(j-1)}{2D_cj}\,\frac{q_C}{4\pi D_cj}\,e^{-w^2(j-1)^2/4D_cj-\mu_Cj},$$

which is 0.022 at $w=0.069$. At high cue the cell climbs this wake, so its own trail holds it back. Its speed solves $w=(1-s/V)\,b-s$ with $s=V\tanh(\chi_C d(c)\,g_w/V)$, which gives $w=0.069$ per hour at cue 1 and 0.073 at cue 0.8. Cells in a group sense steep gradients, so $|\mathbf s|$ reaches about $0.8\,V$ in the model. Steering then removes most of the drift, and the group barely moves. In the tissue under the imposed cue of panel P, lone cells move at 0.064 (reduced model), 0.066 (symbolic) and 0.085 per hour (neural), and cells with three or more neighbors at 0.003, 0.003 and 0.015. At low cue a lone cell descends its own wake of D and C, which pushes it forward, and the same balance gives 0.082 per hour. The tissue has 0.073 (model and symbolic) and 0.125 (neural).

A lone cell therefore sweeps past the groups. A group of $m$ cells captures it where the pull exceeds the drift that the pull leaves, $s(r)\ge(1-s(r)/V)\,b$, that is where $s\ge bV/(V+b)=0.050$ per hour. With the kernel above this gives a capture radius $R_m$ of 1.3, 1.8, 2.4 and 2.9 for $m=1$, 2, 4 and 8. A lone cell meets groups of number density $n_g$ at the rate $2R_mwn_g$. With five groups in the world ($n_g=0.05$), $R_4=2.4$ and $w=0.06$ this is 0.014 per hour, so a lone cell is swept up within about 70 h, the length of a plateau. Drift also displaces cells during scattering, which leaves a less regular arrangement and a larger seed for the next gathering (below). The reduced model predicts that neighbors at the end of a high phase rise with the scale of the drift: 2.8, 3.1, 3.3 and 3.7 at 0, 0.5, 1 and 1.5 times the native drift. The symbolic tissue has 2.8, 3.1, 3.4 and 3.7, and the neural tissue 3.7, 3.8, 4.0 and 4.4 (panel O). The slope agrees. The neural tissue holds 0.6 to 0.9 more neighbors at every scale.

**Scattering.** When the cue falls, cells in a group sit 0.46 apart and sense gradients of about $g_D=0.67$ and $g_C=0.76$. The rule moves them down both at

$$v_s=0.09\tanh\!\frac{0.062\,g_D}{0.09}+0.035\tanh\!\frac{0.057\,g_C}{0.035}=0.039+0.030=0.068\ \text{per hour}.$$

Two neighbors stop counting once they are 0.85 apart. They separate at between $v_s$ and $2v_s$, so half the neighbors are lost after 3 to 6 h. The reduced model gives 3.8 h, the symbolic tissue 3.9 h and the neural tissue 3.8 h (panel P). D lives much longer than this, so the D field is nearly frozen while cells scatter. Scaling the velocity command by $\sigma_v$ should then scale the time as $t_{1/2}(\sigma_v)=t_{1/2}(1)/\sigma_v$, which is 15.4, 7.7 and 5.1 h at 0.25, 0.5 and 0.75 times the native speed. The reduced model gives 17.6, 8.5 and 5.4 h, the symbolic tissue 17.9, 8.7 and 5.4 h, and the neural tissue 12.2, 6.9 and 4.8 h (panel R). Scaling the D gradient that the motor reads by $\alpha$ changes only the first term of $v_s$, so $t_{1/2}(\alpha)=t_{1/2}(1)\,v_s(1)/v_s(\alpha)$: 7.7, 6.5, 5.2, 2.8 and 2.3 h at $\alpha=0.1$, 0.25, 0.5, 2 and 4. The reduced model gives 7.5, 6.3, 5.0, 3.0 and 2.5 h and the neural tissue 7.6, 5.2, 4.4, 3.0 and 2.5 h (panel S). With no D gradient at all, the C term alone scatters the symbolic tissue in 8.7 h and leaves 0.04 neighbors. The neural tissue then takes 8.2 h and keeps 0.3 neighbors.

**Spacing after scattering.** Mutual repulsion through D drives cells toward a triangular lattice of spacing $(2/\sqrt3)^{1/2}n^{-1/2}=2.19$. Random placement has a mean nearest-neighbor distance of $1/(2\sqrt n)=1.02$. Repulsion weakens in proportion to the remaining gradient, so the lattice is approached slowly, and drift and jitter disturb it. After about 57 h of low cue the nearest-neighbor distance is 1.66 in the reduced model and the symbolic tissue and 1.58 in the neural tissue. Without drift it is 1.69, 1.67 and 1.69. When the cue rises again a cell senses C and D gradients of 0.044 and 0.066 in the symbolic tissue and 0.046 and 0.075 in the neural tissue (medians).

**Gathering.** Two isolated cells a distance $r_0$ apart close at $2v(r)$, so they meet after $\int_{0.5}^{r_0}dr/2v(r)$: 2.6 h from $r_0=1$, 7 h from 1.5, 16 h from 2 and 63 h from 3 (cue 1). Within a high-cue plateau of 48 to 80 h, cells capture partners within about 2.5 to 3, a few times $\lambda_C$. From a random start, where the nearest neighbor is 1.0 away, pairs form within hours and then merge. The reduced model reaches half of its 64 h neighbor count after 15.4 h (symbolic 15.5 h) and holds 3.6 neighbors (3.7) at 64 h. After a scattering phase the model needs 28.0 h (symbolic 28.3 h) and reaches 3.1 neighbors (3.1) in 4.9 groups (5.1). The neural tissue is faster and gathers further in both cases: 12.5 h and 4.2 neighbors from a random start, 20.4 h and 3.9 neighbors in 3.9 groups after scattering (panel P). On the worlds' own cue schedules it has 3.56 high-cue neighbors against 2.26 for the symbolic tissue and 2.28 for the reduced model.

**Gain of the C gradient.** Steering levels off at the top speed, so the model predicts that gathering rises with the size of the C gradient and then levels off: 0.9, 1.9, 2.9, 3.3, 3.4 and 3.2 neighbors at 0.1, 0.25, 0.5, 1, 2 and 4 times the native gradient. The symbolic tissue has 0.9, 1.9, 3.0, 3.4, 3.3 and 3.1 and the neural tissue 0.9, 1.7, 3.3, 4.0, 4.1 and 4.6 (panel T). The three agree up to half the native gain. Above it the neural tissue keeps rising.

## Limits of the reduction

The reduced model follows the symbolic rule, and it shares the rule's shortfalls against the neural tissue. The revised rule closes about two thirds of the earlier gap under the imposed cue (3.4 neighbors against 4.0, where the previous rule had 2.1) and about a fifth of it on the worlds' own schedules (2.3 against 3.6, previously 1.9). Gathering is still slower: 15.5 against 12.5 h from a random start and 28.3 against 20.4 h after scattering. Four properties of the neural policy that the rule omits bear on this.

- **The first hours.** On states from the first 3 h of an episode, before ligand has accumulated, the neural cell climbs C at 1.24 per unit gradient at cue 1 and D at 0.35. On states from 3 to 6 h the values are 0.42 and 0.04, and from 6 to 12 h 0.24 and 0.00. The rule gives 0.38, 0.32 and 0.25 for C on the same states. The neural sensitivity falls as the cell's own ligand B accumulates: setting B to 4 on the earliest states lowers it to 0.28. The rule has no ligand B. The neural tissue therefore starts faster (1.35 neighbors after 4 h, where the rule has 0.93).
- **D at high cue.** On first-day states the neural cell climbs a D gradient of 0.1 at 0.0067 per hour when local C is zero and at 0.0023 when it is 1. The previous rule had this pull. The revised rule omits it because the neural tissue does not use it: hiding the D gradient from the motor while the cue is high changed high-cue neighbors by $+0.23$ $[-0.04,0.51]$ on the worlds' own schedules and by $-0.04$ $[-0.18,0.10]$ under the imposed cue. The pull would help if C did not damp it. Reading the D gradient as if local C were zero added 0.48 neighbors $[0.17,0.80]$ on the worlds' own schedules, and this is most of what reading local C as zero adds in the neural tissue ($+0.57$, against $+0.21$ in the rule). The neural cell also descends steep D gradients at high cue (E), so quadrupling the D gradient at the motor cuts its high-cue neighbors from 4.0 to 1.5. The rule goes from 3.4 to 3.0.
- **Release.** The neural cell raises its C release with the cue. Holding its secretion at the low-cue setting slowed gathering from a random start from 12.5 to 15.8 h and changed high-cue neighbors by $-0.15$ $[-0.43,0.12]$.
- **Packing.** Neural cells in a group sit 0.42 apart and those of the rule 0.46. The neural cell climbs steep C gradients at any cue, so at four times the native C gradient its cells fail to scatter (2.6 neighbors at low cue). The rule and the model scatter fully there.

One difference has no identified cause in the responses we probed. Scattering at a quarter of the native speed takes 12.2 h in the neural tissue and 17.9 h in the symbolic tissue. The neural motor also reads ligands A and B: hiding both from it slows scattering from 3.8 to 5.6 h (interval 5.1 to 6.2 h, from resampling worlds) and leaves 0.33 neighbors at low cue. We did not resolve that response.

The continuum equations describe the sign and rate of the instability. They do not give group size, which for 24 cells is set by how far partners can be captured and swept up within a plateau.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Lowest constant cue that gathers | 0.55 | 0.55 | 0.55 |
| Neighbors at a constant cue of 0.55, hours 128–256 | 3.3 | 3.3 | 4.7 |
| Neighbors at a constant cue of 0.7 or more | 4.6 to 4.7 | 4.6 to 4.7 | 4.8 to 5.3 |
| Scatter half-time (h) | 3.8 | 3.9 | 3.8 |
| Scatter half-time at 0.25 × motor speed (h) | 17.6 | 17.9 | 12.2 |
| Scatter half-time at 0.1 × D gradient (h) | 7.5 | 7.6 | 7.6 |
| Nearest-neighbor distance after scattering | 1.66 | 1.66 | 1.58 |
| Speed of a lone cell at high cue (per h) | 0.064 | 0.066 | 0.085 |
| Gather half-time from a random start (h) | 15.4 | 15.5 | 12.5 |
| Gather half-time after scattering (h) | 28.0 | 28.3 | 20.4 |
| Neighbors at the end of a high phase | 3.3 | 3.4 | 4.0 |
| The same without drift | 2.8 | 2.8 | 3.7 |
| The same with the C gradient hidden from the motor | 0.2 | 0.3 | 0.5 |
| Groups after 64 h of high cue | 4.7 | 4.8 | 3.9 |
