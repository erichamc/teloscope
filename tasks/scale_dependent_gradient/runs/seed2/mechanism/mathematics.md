# Scale-dependent gradient

A sheet of cells grows from a wall into a closed chamber. Ten stationary source cells line the wall, and the growing cells divide without control by the policy until 90 are present. The score asks for a straight profile of ligand A, from 1 at the source cells to 0 at the furthest growing cell, at every sheet length. A has a range of 0.32 length units, less than one cell spacing, so no single source can supply the profile. The extracted mechanism uses a second, long-range ligand D as a position cue. The growing cells make D, the wall makes D highest at the wall, and each cell sets its A release from the D level and D slope that it senses. A lowers its own release, and a slowly accumulating ligand B tells the cells how old the sheet is. The symbolic rule of this section is an earlier rule with its gains set from the probed responses of the trained policy. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the local levels $A$, $B$, $C$, $D$ and the slope $D_x=\partial D/\partial x$ along the growth axis $x$, which is negative where D falls away from the wall. It has no velocity, division or death action. The symbolic policy sets a release per hour for each ligand. For a growing cell,

$$q_A = 0.081 + 0.027\,(\tilde D-10.2) + 0.045\,(D_x+1) - 0.154\,(A-0.73) + 0.021\,(C-1.1) ,$$

$$q_D = 0.159 + 0.0215\,(\tilde D-10.2) + 0.074\,(D_x+1) - 0.069\,(A-0.73) + 0.45\,\varepsilon ,$$

$$\tilde D=\max(D,\,7),\qquad \varepsilon=\frac{1}{1+(B/4)^2},\qquad q_B=0.225,\qquad q_C=0.19+0.42\,\varepsilon .$$

Each release is clipped to $[0,p]$ with store production $p=(0.7,\,0.5,\,0.8,\,0.8)$ for A to D. The rule sets the release rate $r=q/p$ and the store decay $1-r$, so every store loses one per hour in total and sits at $s=p$. The amount released in an hour is then $q$ ([simulator section](../../../../../paper/supplement_analyses/survey_mechanisms/math/00_simulator.md), §2). The terms are the numbered interactions of the page: the D level above a threshold of 7 raises D release (interaction 1) and A release (2), a steeper fall of D lowers both (3), A lowers A release (4) and D release (5), and B lowers D release (6). The wall (7) and the source cells (8) enter through the medium. B is released at a constant rate and is long-lived, so it accumulates as the sheet ages. $\varepsilon$ falls from 1 to 0.08 during growth and acts as a clock: while B is low, a cell releases more D and C. C is released mostly by young cells and adds to A release. A source cell follows

$$q_A^{S}=0.130-0.09\,(A-1.2)+0.035\,\varepsilon,\qquad q_D^{S}=0.095+\frac{0.26}{1+D^2},\qquad q_B^{S}=0.04,\qquad q_C^{S}=0.27 .$$

**Calibration.** The gains were set from the neural policy and not from the task score. The neural release was probed on 2,000 recorded states of growing cells (hours 96 to 256) with one sensed input replaced by each value of a grid (panels C to G). Each gain of the rule gives its mean release, probed in the same way, the slope of the neural response over the natural range of the input. The two intercepts give the rule the mean release of the neural policy on the same states (0.082 A and 0.199 D per hour). The coefficients for A and for D in $q_A$ are larger than the probed slopes because release is clipped at zero in part of the states. The threshold is the mean of two fits of a floor and a ramp to the neural D responses (6.75 for A release and 7.5 for D release). The amplitude 0.45 gives the rule the mean D release of the neural policy on recorded young states (hours 16 to 48). Panels C to G therefore show a fit. The tests of the rule are the closed-loop panels H to R.

| Response of a growing cell, slope over the natural range | Symbolic rule | Neural policy |
|---|---:|---:|
| D release per unit D | 0.0215 | 0.0215 |
| A release per unit D | 0.024 | 0.024 |
| A release per unit D slope | 0.045 | 0.043 |
| D release per unit D slope | 0.074 | 0.071 |
| A release per unit A | −0.122 | −0.119 |
| D release per unit A | −0.069 | −0.068 |
| D release per unit B, mature cells (B from 8 to 15) | −0.0083 | −0.0081 |
| D release per unit B, young cells (B from 1 to 6) | −0.058 | −0.013 |
| A release per unit C | 0.021 | 0.021 |
| A release per unit B (B from 0 to 16) | 0 | 0.0002 |

Three features of the earlier rule are absent because the neural policy does not show them. Its slope terms acted relative to C, as $D_x/(C+0.2)$. The neural slope response does not change with C: for A release it is 0.046 per unit slope at $C=0.6$ and 0.049 at $C=2.6$, and for D release 0.078 and 0.067. Two terms raised A release in a young sheet, and the neural A release does not respond to B. A second way to measure a gain is to shift one input by a small step on every recorded state and average the change of release. These local gains are −0.149 (neural) and −0.151 (rule) for A release per unit A, 0.021 and 0.023 for A release per unit D, and 0.017 and 0.018 for D release per unit D.

Young cells depart from the rule. On recorded states of hours 16 to 48 the neural policy releases 0.40 D and 0.070 A per hour, and the rule 0.40 and 0.055. The neural A release of a young cell rises with D at 0.013 per unit down to $D=0$, where the rule is flat below the threshold. Its D release falls with A at −0.22 per unit, three times the gain of the rule, and falls with B four times less steeply than the rule's clock term. Below $D=2$ the neural D release also rises again (0.17 at $D=0$ against 0.13 at $D=5$ in mature states), which the rule lacks. The neural source cells respond to A at −0.09 per unit, as the rule does.

A uniform pulse tests the gains in the tissue. A dose $\delta$ added to every grid cell changes the release of $N=90$ growing cells by $N g\,\delta$ in the next hour. For $+0.4$ A this gives $-90\times0.154\times0.4=-5.5$ A per hour and $-2.5$ D per hour. The symbolic sheet gives −5.1 and −2.5. The neural sheet changes its commanded release by −3.9 and −3.4, and its release within the hour by −2.9 and −2.8, because its stores take about an hour to follow the commanded rates. For $+3$ D the rule gives $+7.3$ A and $+5.8$ D per hour (symbolic sheet 7.1 and 5.7, neural commanded 5.3 and 4.9, released 3.2 and 3.5). After the A pulse the A release of the neural sheet changes less than its local gains predict ($-3.9$ against $-5.4$), because more of its cells sit near zero A release: a cell in the outer seventh of the sheet releases 0.02 A per hour in the neural sheet and 0.044 in the symbolic sheet.

## The medium

Released ligand is deposited under the cell, and then diffuses and decays with no flux through the walls of the chamber of side $W=10$. The four ligands have $(D_c,\mu_c)=(0.02,0.2)$, $(0.02,0.02)$, $(0.2,0.2)$ and $(0.2,0.02)$ in length² per hour and per hour, so their ranges $\lambda=\sqrt{D_c/\mu_c}$ are 0.32 (A), 1.0 (B), 1.0 (C) and 3.2 (D). The growth axis is the only direction along which the tissue varies, so the reduced model follows the fields averaged across the sheet width,

$$\partial_t \bar c = D_c\,\partial_x^2 \bar c-\mu_c\,\bar c+n(x,t)\,q_c(x,t)+q_c^{S}\,\delta(x-x_S),\qquad \partial_x\bar c=0\ \text{at}\ x=0,\,W,$$

where $n$ is the density of growing cells per unit area and $x_S=0.5$ is the line of source cells, one per unit width. The model applies this equation in the simulator's hourly form (deposit, then one hour of transport on the 64-point grid). Cell positions are an input. Growth and packing do not depend on the policy, and the recorded positions of the neural and symbolic replays are identical. The sheet reaches lengths 2, 4 and 7 at hours 22, 50 and 167 with 18, 67 and 90 cells. In the final 128 h it covers $0<x<7.7$ with $n=1.33$.

**A is read mostly by the cell that released it.** Because $\lambda_A$ is shorter than the cell spacing, a steady release $q$ per cell gives a width-averaged level $\bar A=\kappa\,n\,q$, with $\kappa=e^{-\mu_A}/(1-e^{-\mu_A})=4.52$ h for hourly deposits. A cell sits on its own deposit and reads more than the average,

$$A_i(t)=\bar A(x_i,t)+E\sum_{\tau\ge1}k(\tau)\,q_{A,i}(t-\tau),$$

where the kernel is the Green's function of diffusion and decay on the two-dimensional grid for the recorded positions, minus its width average. Its shares by lag are $k=0.70,\,0.18,\,0.06,\dots$ and its total is $E=2.7$ h per unit area in the mature sheet (3.2 to 3.8 in the first 30 h, 2.2 when the sheet is most crowded, near 67 h). The reading per unit release is therefore $G=\kappa n+E=8.7$ h per unit area, and the ratio of the sensed to the width-averaged A is $1+E/\kappa n=1.45$. The replays give 1.42 (symbolic) and 1.38 (neural). The same Green's function gives the variation of A across the width, a variance of 0.012 in the mature sheet (symbolic 0.012, neural 0.010), which the task's error includes.

**B is read where it is released.** B has the diffusion constant of A, so a cell also reads more B than the width average, by 8% in the mature sheet. The clock term makes D release sensitive to this difference. B is released at a constant rate, so its field does not depend on any decision. The model computes it once per world in two dimensions from the recorded positions, and a cell reads it at its own position. C and D vary little across the width: their sensed values are within 1% and 0.4% of the width average.

## The gradient across the sheet

**A follows release.** Away from the two ends, $\bar A(x)=\kappa\,n(x)\,q_A(x)$ smoothed over $\lambda_A$. Write the A release without its feedback as $q^{o}(x)$, the sum of the D-dependent and basal terms of the rule, and scale the feedback by a factor $s$ ($s=1$ is the rule). With $A_i=G\,q_A$,

$$q_A=q^{o}-s\,g\,(G\,q_A-A_0)\quad\Longrightarrow\quad q_A(x)=\frac{q^{o}(x)+s\,g\,A_0}{1+s\,g\,G},\qquad \bar A(x)=\kappa\,n\,q_A(x),$$

with $g=0.154$ and $A_0=0.73$. The feedback divides the range of A release by $1+gG=2.3$ and pulls the profile toward $A_0$. The shape of the profile comes from $q^{o}$, that is, from the D level and slope along the sheet. If the A release decision reads the tissue-mean D level and slope, $q^{o}$ is nearly constant and A is flat between the two ends: the drop of A from 15–35% to 65–85% of the sheet length falls from 0.37 to 0.06 in the model, from 0.37 to 0.06 in the symbolic sheet and from 0.50 to 0.17 in the neural sheet (panel L; the target is 0.5).

**The wall and the cells grade D.** A sheet of uniform sources between reflecting walls is already graded, because D released near the wall is reflected back and D released near the growing edge spreads into the empty chamber. For a uniform release per area $nq$ on $a<x<b$, the solution of $D_D\bar d''-\mu_D\bar d=-nq\,\mathbf 1_{[a,b]}$ with no flux at $0$ and $W$ gives

$$\bar d(a)-\bar d(b)=\frac{nq}{\mu_D\sinh(W/\lambda)}\Big[\cosh\tfrac{a}{\lambda}\Big(\sinh\tfrac{W-a}{\lambda}-\sinh\tfrac{W-b}{\lambda}\Big)-\cosh\tfrac{W-b}{\lambda}\Big(\sinh\tfrac{b}{\lambda}-\sinh\tfrac{a}{\lambda}\Big)\Big],$$

with $\lambda=3.16$. For a seven-unit sheet releasing 18 D per hour this is $+2.67$ at $[0.5,7.5]$ and $-2.67$ at the mirror position $[2.5,9.5]$. The audit imposed that release on the neural tissue and found $+4.01$ and $-2.75$ (12 worlds). With the recorded cell density, which is highest in the first cell rows, a uniform release at the model's mean of 0.21 per cell gives a D difference between the source cells and the far edge of 4.8.

The cells then amplify this difference. Linearize the rule at the mature state, above the threshold, and eliminate A through its local balance. Inside the sheet,

$$D_D\,\bar d''+n\,g_x\,\bar d'-(\mu_D-n\,g_d)\,\bar d+n\,q_0=0,$$

with $g_d=0.0146$, $g_x=0.062$ and $q_0=0.110$ (without the A coupling, 0.0215 and 0.074). The level response offsets $n g_d=0.0194$ of the decay $\mu_D=0.02$ per hour, so inside the sheet D is close to self-sustaining. Without interaction 5, which lowers D release where A is high, $n g_d=0.029$ would exceed the decay and D would grow until release reached its bounds. The slope response acts as a drift of D toward the wall at $n g_x=0.083$ length units per hour, three times the diffusive speed $D_D/\ell=0.026$ across a sheet of length $\ell=7.7$. The homogeneous solutions $e^{rx}$ have $r=\big[-n g_x\pm\sqrt{(n g_x)^2+4D_D(\mu_D-n g_d)}\,\big]/2D_D$, that is, lengths of 133 and 2.4 units. The slow mode is far longer than the sheet, so the level of D is not held down by decay inside the sheet alone. In this solution about half of the input is balanced by the slope response, which lowers release where D falls, and a quarter each by net decay inside the sheet and by decay in the part of the chamber that has no cells. D falls almost linearly from the wall to the edge instead of over the passive 3.2 units. Solving this equation on the grid with the recorded density gives a D difference of 7.6. The full model, which keeps the threshold and the bounds, gives 6.5, the symbolic sheet 6.5 and the neural sheet 7.9 (final 128 h). When the D release decision reads the tissue-mean D level and slope, the difference falls to 4.4 (model), 4.4 (symbolic) and 5.3 (neural), close to the passive value.

**The D difference grows with the sheet.** The sheet makes its own D, so the cue extends as far as the sheet does, and the total D release grows with the number of cells. The chamber-mean D rises from 1.25 at length 2 to 8.9 at length 7 in the model (symbolic 1.19 to 8.9, neural 1.28 to 8.6). The D difference between the source cells and the far edge rises with it up to length 6 and is slightly smaller at length 7 (panel K):

| Sheet length | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| D difference, reduced model | 1.07 | 2.39 | 4.07 | 6.09 | 7.03 | 6.72 |
| D difference, symbolic sheet | 1.05 | 2.37 | 4.02 | 6.07 | 7.07 | 6.74 |
| D difference, neural sheet | 0.64 | 2.22 | 4.77 | 8.18 | 8.89 | 8.05 |
| With D release blind to D, reduced model | 1.02 | 2.19 | 3.51 | 4.73 | 5.02 | 4.58 |
| With D release blind to D, symbolic sheet | 1.01 | 2.18 | 3.51 | 4.73 | 5.06 | 4.61 |
| With D release blind to D, neural sheet | 0.57 | 1.93 | 4.05 | 6.95 | 7.21 | 5.62 |

This cut hides both the level and the slope of D from D release. Interactions 1 and 3 together contribute little in a short sheet and about 30% of the D difference at length 7, where the long mode of the linearized equation has room to act.

**The profile depends on the sheet length.** The rule reads the D level against the fixed reference 10.2, and only above the threshold of 7. In a short sheet D is below the threshold, so position comes from the D slope alone, and the amount of A released is set by C and by the A feedback. The model predicts an A profile that falls too early in a short sheet and is closest to the target near length 5 (panels M to O):

| Sheet length | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| Profile error, reduced model | 0.206 | 0.200 | 0.152 | 0.098 | 0.105 | 0.126 |
| Profile error, symbolic sheet | 0.213 | 0.208 | 0.157 | 0.098 | 0.106 | 0.127 |
| Profile error, neural sheet | 0.167 | 0.139 | 0.101 | 0.082 | 0.089 | 0.107 |
| Half-fall position, reduced model | 0.21 | 0.29 | 0.35 | 0.41 | 0.39 | 0.38 |
| Half-fall position, symbolic sheet | 0.21 | 0.28 | 0.33 | 0.41 | 0.38 | 0.38 |
| Half-fall position, neural sheet | 0.28 | 0.40 | 0.48 | 0.47 | 0.45 | 0.43 |

The half-fall position is the fraction of the sheet length at which A first reaches the mean of its two end values (0.5 for the target). The neural sheet has the same dependence on length with a smaller error at every length, and keeps the half-fall position nearer 0.5.

**The clock.** A young sheet releases more D because B is low (interaction 6). When the A and D release decisions read the B level of an old sheet, 13.3, at every age, the chamber-mean D at length 2 falls from 1.25 to 0.73 in the model (symbolic 1.19 to 0.69, neural 1.28 to 1.02). The task scores fall from 0.679 to 0.608, from 0.670 to 0.596 and from 0.749 to 0.685. The loss comes at different sheet lengths (panel H). The error added at lengths 2 to 7 is 0.004, 0.001, 0.010, 0.050, 0.057 and 0.022 in the model, 0.003, −0.001, 0.006, 0.051, 0.058 and 0.022 in the symbolic sheet, and 0.084, 0.073, 0.040, 0.022, 0.018 and 0.007 in the neural sheet. In the rule the early D matters once D crosses the threshold, near length 5: without the clock the sheet reaches that length with too little D for the level response. In the neural policy a young cell raises A release with D from $D=0$, so the early D shapes the profile from the start.

**Feedback gain.** Scaling the A reading of the A release decision, $A\to A_0+s\,(A-A_0)$, changes the divisor $1+sgG$. In the model the profile error over the final 128 h is 0.21, 0.14, 0.14 and 0.16 at $s=0$, 0.5, 1 and 2, with a minimum of 0.13 near $s=0.75$ (panel Q). The symbolic sheet gives 0.22, 0.14, 0.14 and 0.16. The neural sheet gives 0.26, 0.13, 0.11 and 0.14. Removing the A feedback is the most damaging cut of a single interaction in both policies (task score 0.39 symbolic, 0.42 neural). With the feedback held, A falls by 0.75 (symbolic) and 0.98 (neural) across the middle of the sheet, where the target falls by 0.5, and the feedback compresses that range. The earlier rule had half the gain for A release per unit D and lost only 0.01 of error in this cut.

**Relaxation of an A pulse.** After a uniform dose $z_0$, the excess $z$ of the width-averaged A inside the sheet obeys $\dot z=-\mu_A z-n\,s g\,a$, where $a$ is the excess that a cell reads. A cell that lowers its release also lowers its own autocrine reading, $a=z-E\,s g\,a$, so

$$\dot z=-\Big(\mu_A+\frac{n\,s\,g}{1+s\,g\,E}\Big)z .$$

The feedback adds 0.144 per hour to the decay rate of 0.2 per hour. The sheet covers a fraction $\phi=0.66$ of the chamber, and outside it the dose decays passively, so the chamber-mean excess is $z_0\,[\phi\,e^{-(\mu_A+\gamma)t}+(1-\phi)\,e^{-\mu_A t}]$ with $\gamma=n s g/(1+sgE)$. For $z_0=0.4$ and $t=5$ h this gives 0.097, and 0.147 with the reading held. The hourly model gives 0.091 and 0.138, the symbolic sheet 0.091 and 0.138, and the neural sheet 0.098 and 0.145. Across feedback scales of 0, 0.5, 1 and 2 the model gives 0.138, 0.106, 0.091 and 0.080, the symbolic sheet the same to 0.001, and the neural sheet 0.145, 0.113, 0.098 and 0.083 (panel P). The neural pulse decays a little more slowly because its edge cells are near zero release. A D pulse of 3 lingers because of interaction 1: after 20 h the excess is 2.61 in the model, 2.61 in the symbolic sheet and 2.48 in the neural sheet, against 2.01 for passive decay.

**Position in the chamber.** Holding a seven-unit sheet with its source cells 0.5, 1, 1.5, 2 and 2.5 units from the wall changes which end is nearer a wall. The model, run on the positions recorded in those replays, gives D differences of 6.7, 5.4, 3.8, 2.1 and −3.7 over the final 32 h. The symbolic sheet gives 6.7, 5.4, 3.8, 2.0 and −3.7 and the neural sheet 7.8, 6.9, 5.5, 2.2 and −4.4 (panels I and R, interaction 7). At 2.5 units the far edge touches the opposite wall, D is highest there, the rule reads the edge as the wall end, and A at the edge rises from 0.10 to 0.95 (model), from 0.10 to 0.97 (symbolic) and from 0.05 to 1.03 (neural). The profile depends on where the sheet sits and not only on its length.

**Source cells.** At the wall end the growing cells alone do not reach the target of 1. Removing A release from the source cells lowers A at the source line from 1.13 to 0.64 in the model, from 1.14 to 0.58 in the symbolic sheet and from 1.07 to 0.51 in the neural sheet (panel J, interaction 8). Their D release is not needed: the neural score is 0.749 with it and 0.748 without, and the symbolic score 0.670 and 0.679.

## Limits of the reduction

The model takes cell positions from the replays and does not describe growth or packing. It treats stores as steady, which ignores the halving of stores at division. It gives every cell at one position along the axis the same width-averaged C and D, and computes the autocrine kernel of A for uniform release. With these approximations it reproduces the symbolic sheet: the scores are 0.679 and 0.670.

The neural policy departs from the rule and from the model in these ways.

1. It reads the slope of B. B falls steeply beyond the last cells, and the neural policy releases less D and less A where B falls (0.025 D and 0.0125 A per hour per unit of B slope, which ranges from −4.6 at the growing edge to 2.2 at the wall, 5th and 95th percentiles). When the D release decision reads the tissue-mean B slope, the neural score falls from 0.749 to 0.645, its D release rises from 17.6 to 21.9 per hour, and its D difference falls from 7.9 to 6.9. The rule has no such term and does not change. In development a rule with this term at the probed gain held less D, and cuts of interaction 1 then raised its score where they lower the neural score, so the term was left out.
2. Its D difference is larger (7.9 against 6.5), its profile is closer to the target at every length (score 0.749 against 0.670, half-fall position 0.43 against 0.35), and A at its growing edge is lower (0.035 against 0.09). After translation to the far wall its D difference reverses further (−4.4 against −3.7).
3. Its young cells respond to D below the threshold and to A more steeply (see The cell), so the clock matters in a short neural sheet and in a longer symbolic sheet.
4. It takes more position information from B and C: giving every cell the tissue-mean B and C readings lowers the neural score to 0.670 and the symbolic score to 0.634.
5. It makes surface ligands and reads contact. When the A and D release decisions of growing cells read the mean contact, the neural score falls from 0.746 to 0.719 (12 worlds, seeds 79301 to 79312). The rule makes no surface ligand.

In closed loop the slope reading matters less than the level reading, except at D release in the symbolic sheet: flattening only the slope lowers the neural score to 0.71 at A release and 0.69 at D release (symbolic 0.63 and 0.59), and flattening only the level lowers it to 0.58 and 0.66 (symbolic 0.52 and 0.62). Interaction 5 is present in both policies but has little effect on the profile: giving the D release decision the tissue-mean A reading, which keeps the feedback of the mean level, lowers the neural score by 0.011 and leaves the symbolic score at 0.670. C is the one part of the rule that the page does not draw. Reading C at its level in an old sheet, 1.1, at every age lowers the score to 0.732 (neural), 0.661 (symbolic) and 0.670 (model).

| Quantity | Reduced model | Symbolic sheet | Neural sheet |
|---|---:|---:|---:|
| Task score | 0.679 | 0.670 | 0.749 |
| Profile error, final 128 h | 0.135 | 0.136 | 0.112 |
| Profile error at length 2 | 0.21 | 0.21 | 0.17 |
| Profile error at length 5 | 0.10 | 0.10 | 0.08 |
| Error added at length 2 and at length 5 with B read at its old level | 0.00, 0.05 | 0.00, 0.05 | 0.08, 0.02 |
| A at source cells and at far edge | 1.13, 0.09 | 1.14, 0.09 | 1.07, 0.03 |
| D difference, source cells minus far edge | 6.5 | 6.5 | 7.9 |
| The same with D release blind to D | 4.4 | 4.4 | 5.3 |
| Mid-sheet A drop with A release blind to D | 0.06 | 0.06 | 0.17 |
| Excess A 5 h after a pulse of 0.4 | 0.091 | 0.091 | 0.098 |
| The same with the A reading held | 0.138 | 0.138 | 0.145 |
| Profile error with the A reading held | 0.21 | 0.22 | 0.26 |
| D difference with source cells 2.5 units from the wall | −3.7 | −3.7 | −4.4 |
| A at source cells without source A release | 0.64 | 0.58 | 0.51 |
