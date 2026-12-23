# Traveling waves

A fixed sheet of 104 cells must send pulses of ligand A across the sheet as a plane wave, with a crest about every 12 h. The extracted mechanism is a store that each cell loads and then exports, gated by two signals. Local A, which reports the cell's own recent output, restrains loading and promotes export. The slope of the longer-range ligand D, read along one fixed axis of the sheet, raises both steps. Each pulse releases D, so D is higher on the side from which a crest approaches, and that slope fires the next cells. A cell with a flat D field settles to steady release. The wave is therefore a property of the coupled sheet: the uniform state is unstable to plane waves that travel one way along the read axis. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the extracellular levels and gradients of its ligands once per hour, and sets loading, release and uptake rates for the next hour. Loading is synthesis into an internal store, and export is release from it. It has no clock and does not sense its stores. The symbolic policy reads the levels $A$ and $D$, and the D gradient through one projection,

$$g=\hat{\mathbf n}\cdot\nabla D,\qquad \hat{\mathbf n}=(0.556,\,-0.831)\ \text{in (vertical, horizontal) sheet coordinates}.$$

We call $s=\hat{\mathbf n}\cdot\mathbf x$ the position along the wave axis and the direction of increasing $s$ upstream, so $g>0$ means that D is higher upstream. With $\sigma$ the logistic function, the rule is

$$h=\frac{A-5}{6.5},\qquad p_A=\sigma\big[6\,(1.15\,g-h+0.30)\big],\qquad r_A=\sigma\big[4\,(0.85\,g+h-0.05)\big],\qquad \delta_A=0.002,$$

$$p_D=0.43,\qquad \delta_D=0.08,\qquad r_D=\sigma\big[2.5\,(A-6)\big],\qquad e_D=0.04\,\sigma\big[2\,(D-7.2)\big].$$

Here $p$ is the loading rate of a store (amount per hour), $r$ the release rate constant, $\delta$ the loss rate of the store and $e$ the uptake rate. All other outputs are zero. Five interactions carry the rule: A lowers A loading (interaction 1), A raises A export (2), high A opens D export (3), and the D slope raises A loading (4) and A export (5). An earlier version of the rule also exported a third ligand, C, when A was scarce, and counted C above 0.84 as extra A. The neural policy shows no such threshold (below), and the rule now neither makes nor reads C. Each store follows the simulator's exact hourly update. For a store $S$ with production $p$ and total loss $k=\delta+r$,

$$S'=S\,e^{-k}+\frac{p}{k}\,(1-e^{-k}),\qquad q=r\left[S\,\frac{1-e^{-k}}{k}+\frac{p}{k}\Big(1-\frac{1-e^{-k}}{k}\Big)\right],$$

where $q$ is the amount released during the hour. Because $\delta_A$ is negligible, everything a cell loads is eventually released, and a cell can release more in one hour than it can load in one hour.

The neural policy shows the same responses with different shapes (mean action over 2,000 recorded cell states with one input replaced). Its A loading falls from 1.0 to 0.51 as sensed A rises from 0 to 12 (rule 0.89 to 0.27, panel C) and rises from 0.07 to 1.0 with the slope cue, half-maximal near $g=-0.35$ (rule near $-0.2$, panel I). Its A export rises with the slope from 0.09 to 0.64 (rule 0.01 to 1.0, panel K). Against sensed A its export is lowest (0.32) at $A=4$ and rises on both sides, to 0.74 at $A=12$ and 0.77 at $A=0$ (panel E). The rule has only the rising branch. Its D export rises by degrees from 0.1 to 0.59 with A, half-maximal near $A=7$, where the rule switches from 0 to 1 at $A=6$ (panel G). The neural policy also raises D loading with the slope cue (0.19 to 0.79) and lowers D uptake with it (0.15 to 0.01), which the rule omits.

The neural policy handles a third ligand, C, which the rule omits. It exports C when A is scarce (export rate 0.59 at $A=0$, 0.10 above $A=8$) and responds to sensed C smoothly and weakly: over $C$ from 0 to 1.6, a range wider than the 0.2 to 0.7 that cells meet, its A export rises from 0.34 to 0.52 (panel M) and its A loading from 0.64 to 0.84. There is no threshold.

Closed-loop cuts on 12 matched worlds test each interaction (paired mean and 95% interval for the neural policy, the deterministic symbolic value in parentheses). Hiding the D slope from A loading shortens the period by 1.43 h [1.30, 1.55] (2.25 h, panel J). Hiding it from A export lengthens the period by 1.41 h [1.27, 1.56] (1.35 h, panel L). With both hidden the symbolic wave stops, and the neural sheet keeps a weak wave of wavelength 2.9 units and directed power 0.44 (intact 0.89). The audit traced this remainder to the gradient of A, which the rule does not read. Holding the A reading of A export at 5.35 shortens the period by 1.53 h [1.43, 1.62] (2.40 h, panel F). Holding the A reading of A loading lengthens it by 0.40 h [0.25, 0.55] (1.80 h, panel D), so local A weighs less on neural loading than on the loading of the rule. Holding the A level read by D loading, store loss, export and uptake stops the symbolic wave (directed power 0.80 to 0.01) and lowers the neural power only from 0.89 to 0.63. Setting the A gradient to zero at the same actions as well lowers it to 0.35 and the task score from 0.54 to 0.16 (panel H). That is the level of the wave that remains when the D slope is hidden from both A gates (0.44). The neural D release therefore reads the A pulse through its gradient as well as its level, and interaction 3 holds in the neural policy in this broader form. Directed power is the share of the 12 h rhythm of A release that forms a plane wave traveling one way. Holding the C reading of A loading, A export and the D store at 0.4 lengthens the neural period by 0.25 h [0.17, 0.33] in the intact sheet and by 0.20 h [0.07, 0.33] with A loading at 60% (panel N). The earlier rule needed its C threshold at 60% loading (6.6 h). The neural policy does not, which is why the rule now omits C.

## The medium

Released ligand is deposited on the grid cells under the releasing cell, then diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, with $(D_c,\mu_c)=(0.02,0.2)$ for A and $(0.2,0.02)$ for D, in length² per hour and per hour. The screening lengths are 0.32 and 3.2, against a cell spacing of 1 and a walled sheet of side 10 holding $n=1.04$ cells per unit area.

**A is autocrine.** The level a cell senses is a sum over its own past releases, with a small share from its four lattice neighbors,

$$A_i(t)=\sum_{\tau\ge1}\Big[K^{\rm own}_A(\tau)\,q_{A,i}(t-\tau)+K^{\rm rest}_A(\tau)\,\langle q_A\rangle_{\rm nn}(t-\tau)\Big],$$

where $K$ is the Green's function of diffusion and decay on the simulation grid, read back through the sensing stencil. $K^{\rm own}_A=3.02,\,1.29,\,0.72,\,0.45,\dots$ per unit released one, two, three and four hours earlier (total 6.5), and $K^{\rm rest}_A$ totals 0.97. Applied to recorded replays this sum explains 98.6% of the variance of sensed A in the neural sheet and 98.7% in the symbolic sheet.

**Uptake skims the cell's own deposit.** Uptake acts after deposition and before transport, on a field that still holds the cell's fresh release in the four grid cells under it. One unit of release raises the level at the cell by $K_0=\langle\sum_j w_j^2\rangle/\Delta V=16.2$ before transport, where $w_j$ are the stencil weights and $\Delta V=0.0244$ the area of a grid cell. A cell with a small uptake rate $e$ therefore removes $e\,(c+K_0q)$, and its net contribution to the medium is

$$q^{\rm net}=q-e\,(c+K_0\,q).$$

The rule's D uptake, 0.016 at the uniform state and at most 0.04, removes 26 to 65% of each D release. One step of the sheet-mean D balance with this term has a root-mean-square error of 0.009 on the symbolic replay, against 0.088 without it. The neural policy commands larger uptake rates, at which uptake is limited by supply, and the linear expression does not describe it.

**D is a continuum field.** Its range exceeds the cell spacing, so it obeys the hourly map

$$D'=e^{(D_D\nabla^2-\mu_D)\,\Delta t}\big[D+n\,q^{\rm net}_D\big],\qquad \Delta t=1\ \text{h},$$

with no flux through the walls, and the slope cue is $g=\hat{\mathbf n}\cdot\nabla D$. The reduced model is a continuum of cells that follow the rule, read A through the kernel and share D through this map. It has no fitted parameter.

## The traveling wave

**A cell alone does not cycle.** With a flat D field the model has a uniform steady state: $A^*=5.7$, $p_A=0.77$, $r_A=0.55$, a release of 0.76 per hour, $r_D=0.30$ and $D^*=7.0$. Perturbations that are uniform across the sheet decay by a factor 0.90 per hour while ringing with a period of 9.0 h. This agrees with the cuts: hiding the slope from both gates, or hiding A from the D store, returns the symbolic sheet to steady release within about 40 h of the start (panel Q). One cell is not a clock. The neural cell keeps pulsing under the same cut, through the A gradient route.

**The uniform sheet is unstable to waves in one direction.** Linearize about the uniform state and follow a perturbation $\propto e^{iks}z^t$ on an unbounded sheet. With hats for the perturbations,

$$\hat S'=0.575\,\hat S-0.289\,\hat A+0.058\,\hat g,\qquad \hat q=0.424\,\hat S+0.123\,\hat A+1.18\,\hat g,$$

$$\hat S_D'=0.682\,\hat S_D-0.493\,\hat A,\qquad n\,\hat q^{\rm net}_D=0.192\,\hat S_D+0.393\,\hat A-0.269\,\hat D,$$

$$\hat A(t)=\sum_{\tau\ge1}\Big[K^{\rm own}_A(\tau)+K^{\rm rest}_A(\tau)\,\tfrac12\big(\cos 0.556k+\cos 0.831k\big)\Big]\hat q(t-\tau),$$

$$\hat D'=e^{-(D_Dk^2+\mu_D)}\big[\hat D+n\,\hat q^{\rm net}_D\big],\qquad \hat g=ik\,\hat D .$$

The first line is the A store and its release (interactions 1, 2, 4 and 5), the second the D store and the net D source (interaction 3 and uptake), and the last the medium. The coefficients are derivatives of the rule and the store update at the uniform state. The largest multiplier $z(k)$ exceeds one for every wavelength between 2 and 60 units (panel R). It peaks at $|z|=1.59$ per hour for

$$\lambda^*=4.5\ \text{units},\qquad T^*=\frac{2\pi}{\arg z}=9.7\ \text{h}.$$

The factor $i$ in $\hat g=ik\hat D$ sets the direction. For a wave that travels toward lower $s$ the slope leads the local D level by a quarter cycle, so D left by cells that have just fired upstream raises both gates of a cell before its own pulse. For the opposite direction the slope lags and closes the gates. Only the first is amplified ($k\arg z>0$). Ripples that travel upstream have multipliers of at most 0.92 and die out, as uniform perturbations do (grey curve in panel R). Crests therefore travel downstream, along $-\hat{\mathbf n}$, in both simulated policies and in the model (panel S).

**Wavelength at onset.** D diffusivity enters the linear problem only through $x=D_Dk^2$, the rate at which diffusion flattens the D pattern. The fastest-growing wave has $x^*=0.40$ per hour for every diffusivity tested, so

$$\lambda^*=2\pi\sqrt{D_D/x^*}=9.9\sqrt{D_D}.$$

The value of $x^*$ is close to the one at which D released with the rhythm of the wave casts the steepest slope. For release oscillating at $\theta=2\pi/T^*$ per hour the slope per unit release is proportional to

$$\sqrt{x/D_D}\;\frac{e^{-x}}{\big|e^{i\theta}-(1-\ell)\,e^{-x-\mu_D}\big|},$$

with $\ell=0.27$ the hourly loss of D to uptake. A long wave has a shallow slope and a short wave is erased by diffusion within the hour. The expression peaks at $x=0.38$. The onset wavelength is thus about ten times the distance $\sqrt{D_D\,\Delta t}$ that D spreads in one decision interval (grey line in panel W).

**The saturated wave.** Integrating the reduced model on the $10\times10$ walled sheet for 192 h from empty stores, as in the task, gives a plane wave of period 12.4 h and wavelength 5.9 units, traveling at 0.48 units per hour (symbolic sheet 12.4 h, 5.8 units, 0.47 units per hour; neural sheet 11.9 h, 5.0 units, 0.42 units per hour; panels S to U). The period exceeds the onset value because a full discharge empties the store. The cycle has three legs (panels O and P). During export the positive slope ahead of the crest opens the gate (interaction 5) and the released A opens it further (2): a model cell releases 2.5 units in the peak hour and empties its store within three hours. During rest, sensed A reaches 10 and stays above 5 for about five hours (1), and the slope cue is negative, near $-0.4$, from four hours after the peak until two hours before the next (4), so loading is low for about four hours. During loading the store refills from 0.4 to 4.1 at 0.6 to 0.75 per hour over about six hours. Loading, export and rest add up to the period. A cell releases $\langle p_A\rangle T=8.5$ units per cycle in the symbolic sheet and 8.3 in the neural sheet.

**Two gates, opposite shifts of the period.** The negative slope behind a crest lowers the logit of loading by $6\times1.15\times0.4=2.8$, which delays refilling. Without the slope at loading the store refills sooner and the period shortens: to 10.3 h in the model, 10.15 h in the symbolic sheet and 10.5 h in the neural sheet (panel T). At export, the positive slope ahead of a crest opens the gate before the cell's own A would. Without it the gate waits for the cell's own leak and the period lengthens: to 13.9 h in the model, 13.75 h in the symbolic sheet and 13.3 h in the neural sheet. The linear theory gives the same signs (8.2 and 12.4 h against 9.7 h). Holding the A reading has the opposite effects. At export it shortens the period (10.0 h in the model and in the symbolic sheet, 10.4 h in the neural sheet), and at loading it lengthens it (14.9 h in the model, 14.2 h in the symbolic sheet, 12.3 h in the neural sheet).

**Wavelength on the sheet.** The same model on a line 40 units long, far from its ends, gives 4.6 units and 11.65 h. On the square, a rule that read the slope along a side would give 5.0 units. The oblique read axis and the walls lengthen the wave to 5.9 units. The symbolic sheet gives 5.8 units. The neural wavelength, 5.0 units, is shorter by 0.9 units. Under the cuts the model's wavelength changes little (5.5 units without the slope at loading, 6.2 without it at export; symbolic 5.6 and 5.6), while the neural wave shortens to 3.9 and 4.5 units (panel U). The model does not predict this shortening.

**The steepness of D export sets part of the wavelength.** The rule exports D through a switch, while the neural D export rises by degrees and levels off at 0.6 (panel G). A variant of the rule with the graded export $r_D=0.6\,\sigma(A-7)$, whose ceiling and midpoint are read from the neural response, gives a symbolic sheet of 5.4 units intact and 4.7 and 4.9 units under the two cuts, at an unchanged period of 12.4 h. Across the D diffusivities of panel W its wavelengths are 4.0, 4.7, 5.4, 6.2 and 7.7 units, close to the neural values. With the steepness of the neural response itself, 0.8 per unit of A, one development world gave 4.9 units and 11.8 h, the neural values. The graded export therefore accounts for much of the difference in wavelength. It was not adopted, because the wave of the variant is weaker than the wave of the rule where the neural wave is stronger (directed power 0.73, rule 0.80, neural 0.89; native directed power of the reward 0.44, 0.54, 0.68; task score 0.429, 0.447, 0.556), and with the steepness 0.8 the wave stops when A is hidden from A export, where the neural wave persists. The neural policy keeps a strong wave with a graded export because it also loads more D and takes up less D while the slope is positive: its slope cue swings between $-1.1$ and $1.2$, against $-0.45$ and $0.75$ in the rule (panel P). Those responses are individually dispensable in the neural sheet (hiding the D slope from the D store changes its period by 0.3 h and its wavelength by 0.2 units), so the rule does not include them.

**Wavelength against D diffusivity.** Changing the D diffusivity of the medium from 0.05 to 0.4 while keeping both policies fixed gives wavelengths of 3.6, 4.5, 5.9, 7.5 and 9.0 units in the model at 0.05, 0.1, 0.2, 0.3 and 0.4, against 4.0, 5.1, 5.8, 7.2 and 8.9 in the symbolic sheet and 4.1, 4.3, 5.0, 6.1 and 6.8 in the neural sheet (panel W). All three rise with diffusivity. From 0.1 to 0.4 the model's wavelength doubles, as the onset law predicts, the symbolic wavelength grows 1.74-fold and the neural wavelength 1.58-fold. The period falls with diffusivity in all three: from 13.9 to 11.5 h in the model, 15.4 to 11.5 h in the symbolic sheet and 14.4 to 11.8 h in the neural sheet.

**Recovery from an imposed spacing.** Forcing a plane wave of spacing 3 or 8 units for 72 h and then releasing the cells tests whether the spacing is selected. In the model the two wavelengths converge from 3.1 and 8.0 to 5.6 and 6.1 units within 108 h, and the difference between the two wavenumbers decays with a time constant of 41 h. The symbolic sheet reaches 5.6 and 5.8 units (34 h) and the neural sheet 5.0 and 5.4 units (42 h, panel V). The audit of the trained policy estimated 46 h from local cycle rates.

**Reduced supply.** The task never lowers the supply of A. Scaling A loading by a factor $f$ from hour 0 separates the rule from the neural policy (panels X to Z). A pulse of the rule ignites through the cell's own A (interaction 2), which needs a full store, and its D export needs $A>6$, so pulses keep their size: a cell of the symbolic sheet releases 8.5 units per pulse at $f=1$ and between 8.6 and 9.3 units for $f$ from 0.9 to 0.5. The store then needs longer to load, and with a pulse of fixed size $Q$ the period is

$$T(f)\simeq\frac{Q}{f\,\langle p_A\rangle},$$

which grows as supply falls. The model gives 13.5, 14.8, 16.8, 18.7 and 24.0 h at $f=0.9$ to 0.5, and the symbolic sheet 13.3, 14.65, 16.15, 17.8 and 20.35 h. The wave lengthens with it, to 11.4 units in the model and 11.65 in the symbolic sheet at $f=0.6$. The neural sheet does the opposite. Its period falls to 11.3, 10.8, 10.3, 9.8 and 9.6 h, its pulses shrink from 8.3 to 5.3 units at $f=0.6$, and its wavelength stays between 4.3 and 5.1 units. The rule therefore does not describe the neural policy at reduced supply. Two cuts at 60% loading (from hour 72, where the neural period is 9.9 h) trace part of the neural speed-up to responses that the rule lacks: hiding the D slope from D loading, store loss, export and uptake lengthens the neural period by 1.3 h [1.1, 1.4], and holding the A level at the same actions by 1.3 h [1.0, 1.6]. Holding its C reading adds 0.2 h. The rise of neural export at low A is not the route: with the A reading of export bounded below at 4, the period at 60% loading is 9.5 h.

## Limits of the reduction

The reduction treats A as autocrine and D as a continuum field, and takes the symbolic responses as given. It reproduces the symbolic sheet and therefore inherits the rule's departures from the neural policy. The neural policy has a low-A branch of export, a graded D export, D release that also reads the A gradient, D loading and uptake that follow the D slope, and a route through the A gradient that sustains a short wave when the D slope is hidden. The graded export was tested in the rule and accounts for much of the shorter neural wavelength and of its weaker dependence on D diffusivity, at the cost of a weaker wave. The other responses were not tested in the rule. At reduced supply the rule and the model slow and lengthen their wave, while the neural wave speeds up and keeps its wavelength, so the rule fails there. The neural policy also makes and weakly reads a third ligand, C, which the rule omits. The linear theory gives the direction, the existence of the wave and the scaling of its wavelength with diffusivity, but the growth rate of 1.59 per hour is far from onset and the saturated period and wavelength require the nonlinear model. The effect of the walls on the wavelength was computed and not derived. The fixed read axis is taken from the rule, which copied it from the trained policy. The model does not explain why training chose that axis.

| Quantity | Reduced model | Symbolic sheet | Neural sheet |
|---|---:|---:|---:|
| Period (h) | 12.4 | 12.4 | 11.9 |
| Wavelength (units) | 5.9 | 5.8 | 5.0 |
| Crest speed (units per h) | 0.48 | 0.47 | 0.42 |
| Period, slope hidden at A loading (h) | 10.3 | 10.15 | 10.5 |
| Period, slope hidden at A export (h) | 13.9 | 13.75 | 13.3 |
| Wavelength, slope hidden at A loading | 5.5 | 5.6 | 3.9 |
| Wavelength, slope hidden at A export | 6.2 | 5.6 | 4.5 |
| Period, A held at A loading (h) | 14.9 | 14.2 | 12.3 |
| Period, A held at A export (h) | 10.0 | 10.0 | 10.4 |
| Slope hidden at both gates | no wave | no wave | weak wave, 2.9 units |
| Directed power, A level hidden from D release | no wave | 0.01 | 0.63 |
| The same with the A gradient also hidden | no wave | 0.01 | 0.35 |
| Wavelength at D diffusivity 0.1 and 0.4 | 4.5, 9.0 | 5.1, 8.9 | 4.3, 6.8 |
| Period at D diffusivity 0.1 and 0.4 (h) | 13.2, 11.5 | 13.75, 11.5 | 12.7, 11.8 |
| Decay time of an imposed spacing (h) | 41 | 34 | 42 |
| Period at 80% and 60% A supply (h) | 14.8, 18.7 | 14.65, 17.8 | 10.8, 9.8 |
| Wavelength at 80% and 60% A supply | 7.8, 11.4 | 8.3, 11.65 | 4.6, 4.3 |
| A released per pulse at full and 60% supply | | 8.5, 8.9 | 8.3, 5.3 |
| Onset on an unbounded sheet (linear theory) | 4.5 units, 9.7 h | | |
