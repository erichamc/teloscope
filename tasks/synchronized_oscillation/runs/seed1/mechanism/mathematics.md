# Synchronized oscillation

A fixed sheet of 104 cells must release ligand A together about every 12 h. The extracted mechanism is a relaxation oscillator built from two ligands with different ranges. A is short-range and reports each cell's own recent output. D is long-range, switches A synthesis off, and is cleared by uptake. Because every cell reads nearly the same D, the sheet switches as one. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the local extracellular levels $A$ and $D$ once per hour and sets production, release and uptake rates for the next hour. The symbolic policy is

$$p_A=\sigma\!\big[40\,(\theta-D)+3.4\,\xi\big],\qquad p_D=0.75\,\sigma\!\big[0.9\,(A-6.6)-4.6\,(D-\theta)\big],$$

$$r_D=0.85\,\sigma\!\big[0.9\,(A-5.1)\big],\qquad e_D=0.62\,\sigma\!\big[3\,(2.2-A)\big],$$

with $\theta=1.42$, $\sigma$ the logistic function and $\xi$ a standard normal draw per cell-hour. Here $p_A$ and $p_D$ are synthesis rates, $r_D$ is the rate of release from the D store and $e_D$ is the D uptake rate. A is released at $r_A=1$ per hour, the D store is degraded at $\delta_D=0.2$ per hour, and all other outputs are zero. Four interactions carry the rule: D switches A synthesis off (interaction 1), A raises D synthesis and opens D release (2), D lowers D synthesis (3), and A closes D uptake (4). At low D ($D=1.1$) D synthesis is half-maximal at $A=5.0$, close to the level that opens release, so the cell makes and releases D only while its own A is high. Stores follow the simulator's exact update. For a store $s$ with production $p$ and total loss $k=\delta+r$ held for one hour,

$$s'=s\,e^{-k}+\frac{p}{k}\,(1-e^{-k}),\qquad q=r\left[s\,\frac{1-e^{-k}}{k}+\frac{p}{k}\Big(1-\frac{1-e^{-k}}{k}\Big)\right],$$

where $q$ is the amount released during the hour. With $r_A=1$ and synthesis off, the A store and its release fall by $e^{-1}$ each hour.

The constants of $p_D$, $r_D$, $e_D$ and $\delta_D$ were fitted to the neural policy's mean actions on 2,000 recorded cell states with sensed A and D replaced over a grid. The A synthesis switch was calibrated earlier on the same policy. The neural policy shows each response (panels C to G). The root-mean-square difference between the two mean responses, as a fraction of the range of the neural response, is 0.02 for A synthesis against D, 0.05 for D synthesis against A, 0.04 for D release against A, 0.03 for D synthesis against D and 0.05 for D uptake against A.

Hiding one sensed level from one action, in closed loop, tests whether the interaction matters (panels I to M). The action reads the median level, $A=3.76$ or $D=1.42$, and every other action reads the real one. With D hidden from A synthesis the pulses stop in both policies (pulse size 0.11 neural, 0.07 symbolic, against 0.91 and 0.96 intact). With A hidden from D synthesis they stop as well (0.11 and 0.15). With D hidden from D synthesis the pulses persist and the period lengthens from 12.0 to 13.8 h in the neural sheet and from 11.9 to 14.3 h in the symbolic sheet. With A hidden from D uptake the pulses shrink to 0.49 and 0.61. Removing uptake shrinks them to 0.35 and 0.42 (H). With A hidden from D release the neural pulses shrink to 0.42 and the symbolic pulses do not (0.96, panel K).

## The medium

Released ligand is deposited on the grid cells under the releasing cell, then diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$ (Section 1 gives the exact hourly step), with $(D_A,\mu_A)=(0.02,0.2)$ and $(D_D,\mu_D)=(0.2,0.02)$ in units of length² per hour and per hour. The screening lengths $\lambda=\sqrt{D_c/\mu_c}$ are 0.32 for A and 3.2 for D, against a cell spacing of 1 and a sheet of side $L=10$. The level a cell senses is therefore a sum over past releases,

$$A_i(t)=\sum_{\tau\ge1}\Big[K^{\rm own}_A(\tau)\,q_{A,i}(t-\tau)+K^{\rm rest}_A(\tau)\,\bar q_A(t-\tau)\Big],$$

where $K(\tau)$ is the Green's function of diffusion and decay on the simulation grid, read back through the sensing stencil (panel O). For A the kernel is autocrine: $K^{\rm own}_A=3.02,\,1.29,\,0.72,\dots$ per unit released one, two and three hours earlier, and the rest of the sheet contributes less than 0.12 at any lag. For D the sheet mean dominates. A unit released by every cell is sensed as $K^{\rm all}_D(\tau)=n\,e^{-\mu_D\tau}$ with density $n=1.04$ cells per unit area, of which the cell's own release supplies $K^{\rm own}_D=0.43,\,0.23,\,0.16,\dots$

Uptake is limited by supply. A cell with uptake rate $e$ requests $e\,c$ from the grid cells under it and cannot remove more than they hold, so it clears an area

$$U(e)=\Big\langle\sum_{k=1}^{4}\min(e\,w_k,\,h^2)\Big\rangle,$$

where $w_k$ are its four stencil weights, $h^2=0.0244$ is the area of a grid cell and the average is over cell positions. $U\simeq e$ for $e\lesssim0.02$ and saturates at $0.09$ for $e\gtrsim0.5$. Write $g_i=q_{D,i}-U(e_{D,i})\,D_i$ for the net amount of D that cell $i$ adds in an hour. The sheet-mean inhibitor then obeys the hourly map

$$\bar D'=\big[\bar D+n\,\langle g\rangle\big]e^{-\mu_D},\qquad D_i=\bar D+\sum_{\tau\ge1}K^{\rm own}_D(\tau)\,\big[g_i-\langle g\rangle\big](t-\tau).$$

The sheet mean already contains every cell's contribution, so a cell reads in addition only the footprint of the amount by which its own release and removal differed from the average. The simulator applies uptake after the hour's deposit, so a cell that releases and takes up the same ligand in one hour removes part of its own fresh deposit. Under this rule a cell releases D while its A is above about 5 and takes D up while its A is below about 2, so the two do not overlap and the map neglects that effect. Applied to the recorded replays, the A kernel explains 99.8% of the variance of sensed A in the neural sheet. One step of the D map has a root-mean-square error of 0.027 against a swing of 0.67 in the neural sheet, and 0.009 against 0.83 in the symbolic sheet.

## The sheet

**A relaxation cycle.** Write the cycle as four legs (panel P). With $D<\theta$, synthesis is on, the store fills and sensed A passes 5.1 after $\tau_1\approx4$ h. The cell then makes and releases D, and D rises to $\theta$ in $\tau_2\approx2$ h, at a rate $n\,q_D\approx0.2$ per hour. With $D>\theta$, A synthesis stops, the A store drains by $e^{-1}$ per hour and sensed A falls below 2.2 after $\tau_3\approx4.5$ h. During this leg D overshoots to $D_{\max}\approx1.85$, because the D stores keep releasing while A is high, and D synthesis falls as D rises (interaction 3), which limits the overshoot. Uptake opens as A falls and returns D to $\theta$,

$$T\simeq\tau_1+\tau_2+\tau_3+\frac{1}{\mu_D+n\,U(e_D)}\,\ln\frac{D_3}{\theta},$$

where $D_3\approx1.7$ is the level when A passes 2.2. At full uptake the last term is about 2 h and $T\approx12$ h. The period is insensitive to uptake strength while uptake is supply-limited ($U$ saturated) and lengthens once $n\,U$ falls toward $\mu_D$. A population of 104 model cells that follow the rule, read their own A through $K_A$ and share $\bar D$ has a period of 12.1 h (neural 12.0 h, symbolic sheet 11.9 h, panels P and Q). The model is not fitted to either sheet. The footprint term changes its period by less than 0.1 h. Sensed D swings between 1.08 and 1.85 in the model, 1.06 and 1.86 in the symbolic sheet and 1.12 and 1.75 in the neural sheet (5th and 95th percentiles).

Scaling the uptake command of the neural policy gives periods of 17.3, 14.0, 12.6 and 12.0 h at 0, 0.05, 0.25 and 1 times the native rate. The model gives 15.3, 14.3, 12.9 and 12.1 h and the symbolic sheet 15.7, 14.1, 12.7 and 11.9 h (panel R). The three agree to within 0.5 h down to one twentieth of the native uptake. With no uptake the neural sheet is slower by 1.6 h. The model also reproduces the cuts. With D hidden from D synthesis its period is 14.6 h (symbolic 14.3 h, neural 13.8 h). With A hidden from D synthesis its pulse size falls to 0.23, and with A hidden from D uptake to 0.69.

**Synchrony.** D averages over the whole sheet within a cycle, since $\lambda_D\approx L/3$ and the slowest non-uniform mode of a reflecting sheet relaxes at $D_D\pi^2/L^2=0.020$ per hour. Two halves that differ in phase by $\psi$ differ in D, and exchange of D pulls the late half forward. Resolving D along one axis of the sheet in the same model (ten slabs with reflecting ends) and starting the halves 4 h apart gives a lag of 3.6 h that falls to 1.5 h after 60 h and 0.9 h after 120 h, a rate of 0.014 per hour. With D reflected at the midline the lag stays near 4 h. In transplants of the simulated sheets (panel N, 12 worlds) the lag 60 to 72 h later is 1.5 h in the neural sheet and 1.3 h in the symbolic sheet with D shared, and 4.0 and 4.3 h with D blocked. In the audit's separate challenge the neural sheet recovers from 3.8 to 1.2 h in 60 h (0.020 per hour) and holds 4.0 h when D is blocked (panel S). The model therefore predicts which ligand carries phase and the recovery rate to within about a third.

## Limits of the reduction

The reduction treats A as autocrine and D as a sheet mean plus a footprint, and takes the symbolic responses as given. The symbolic rule omits responses of the neural policy that the probes show. D lowers D release and raises D uptake. A release dips to about 0.4 when A is near 2 and D is above $\theta$. A raises the D level at which A synthesis switches, from 1.35 at $A=2$ to 1.52 at $A=6$. In closed loop, on eight further worlds, hiding the input from each of these actions changes the period of the neural sheet by 0.4 to 1.4 h and leaves the rhythm in place. A rule with the last response added reproduced that cut. It lengthened the native period to 13.1 h and the period without uptake to 22.5 h, against 12.0 and 17.3 h in the neural sheet, so it was not adopted.

Three differences in the tissue remain. With A hidden from D release the neural pulses shrink and the symbolic pulses do not (panel K). In the rule, D synthesis still follows A, so the store fills only during a pulse and a constant slow release keeps the rhythm. Without uptake the neural sheet is slower than the rule by 1.6 h. The neural sheet is less regular than the symbolic sheet (pulse size 0.91 against 0.96). Its actions also vary with inputs that the rule does not read: gradients, contacts and the levels of two other ligands. With those inputs held at their medians the neural sheet has a pulse size of 0.97 and a period of 12.3 h. The phase calculation uses one spatial dimension and a common donor state, so it does not describe wave-like patterns within a half.

| Quantity | Reduced model | Symbolic sheet | Neural sheet |
|---|---:|---:|---:|
| Period (h) | 12.1 | 11.9 | 12.0 |
| Period without uptake (h) | 15.3 | 15.7 | 17.3 |
| Period with D hidden from D synthesis (h) | 14.6 | 14.3 | 13.8 |
| Pulse size with D hidden from A synthesis (A/h) | 0.08 | 0.07 | 0.11 |
| Pulse size with A hidden from D synthesis (A/h) | 0.23 | 0.15 | 0.11 |
| Pulse size with A hidden from D release (A/h) | 0.98 | 0.96 | 0.42 |
| Pulse size with A hidden from D uptake (A/h) | 0.69 | 0.61 | 0.49 |
| Lag 60 h after a 4 h offset, D shared (h) | 1.5 | 1.3 | 1.5 |
| The same with D blocked (h) | 4.1 | 4.3 | 4.0 |
