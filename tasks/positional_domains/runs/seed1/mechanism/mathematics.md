# Positional domains

A sheet of 91 cells must hold extracellular ligand A on its left third, B on its middle third and C on its right third for 256 h. A linear cue D marks position during the first 64 h only. The extracted mechanism is a three-way switch whose memory is the extracellular field. The cue is read once, in the first hour, while the medium is empty. From then on a cell follows the ligand that leads around it: it spares that ligand and takes up the two others. A and B are made only where they lead. C is made by every cell, so uptake alone confines it to its band. Two further terms act at the B and C bands. B can lead only where C rises toward the right, and A that reaches a C cell can recruit it unless the cell reads a C slope. The symbolic policy is the rule revised against the evidence of the task page, [aligned_positional_domains.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_positional_domains.py). Panel letters refer to the task page of Fig. S_survey_mechanisms. Lengths are in simulator units: the tissue spans $x=2.1$ to $5.9$ along the patterning axis and a cell is $0.39$ wide.

## The cell

Once per hour a cell senses the local levels $a$, $b$, $c$ of A, B and C, the axial slope $s=\partial_x c$ of C, and the cue $D$. It then runs one program $j^*\in\{A,B,C\}$ for the hour. In the symbolic policy the program is chosen as follows.

While the medium is empty and the cue is present ($a+b+c<0.2$ and $D>0.1$), the cue level picks the program (interaction 1):

$$j^*=A\ \text{if}\ D>\theta_A=\tfrac{2}{3},\qquad j^*=B\ \text{if}\ \theta_B=\tfrac{8}{15}<D\le\theta_A,\qquad j^*=C\ \text{otherwise}.$$

The medium is empty at the first decision only. One hour of release leaves a summed level of at least 0.4 around every cell.

At every later decision the leading ligand wins (interaction 2), and B may compete only where C rises (interaction 5):

$$j^*=\arg\max\big\{a,\ \ b\,\mathbb{1}[s>s_{\min}],\ \ c\big\},\qquad s_{\min}=0.025 .$$

A cell whose leading ligand is C runs program A for the hour with probability (interaction 6)

$$P_{C\to A}=\frac{1}{6}\,\frac{a}{a+0.1\,c+4\,|s|}.$$

The program sets uptake, and the release of A and B. A cell takes up the two ligands that are not its program at $e=0.65$ and takes up none of its own (interaction 4). If its program is A or B it synthesizes that ligand toward a set level, $p_{j^*}=k_{j^*}\,(c^{\circ}-c_{j^*})$ clipped to $[0,1]$ with $c^{\circ}=1.12$ and $k_A=k_B=0.22$ per hour, and releases at $r=1$ per hour. It does not make the other of the two and degrades that store at $\delta=1$ per hour. Every cell makes and releases C (interaction 3):

$$p_C=k_C\,(c^{\circ}-c)\ \ \text{if}\ j^*=C,\qquad p_C=q_0=0.2\ \ \text{otherwise},\qquad k_C=0.48\ \text{h}^{-1},\quad r_C=1,\quad \delta_C=0 .$$

A store loses at total rate 1 per hour in every case, so the simulator's exact hourly update is

$$S'=S\,e^{-1}+p\,(1-e^{-1}),\qquad q=S\,(1-e^{-1})+p\,e^{-1},$$

with $S$ the store and $q$ the amount released in the hour. At steady state $S=q=p$. A cell that starts making A or B with an empty store releases $q=p\,e^{-1}$ in its first hour. The two policies divide a store's turnover differently between release and decay, so they are compared by the steady release $q^{\rm ss}=p\,r/(\delta+r)$ that the commanded rates sustain.

Two clauses of this rule were revised to follow the neural policy. The earlier rule read the cue for as long as it was present and made C only where C led ([record](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_positional_domains.md)).

*The cue is read once.* At the first decision the neural release of A rises from 0.19 per hour at $D=0.45$ to 0.48 at $D=0.70$, the release of B is 0.66 at $D=0.60$ and 0.12 at $D=0.45$, and uptake spares the selected ligand (A uptake falls from 0.41 to 0.00 across $D=0.67$, B uptake from 0.24 to 0.01 across $D=0.52$) (panel C). The symbolic release steps from 0 to 0.25 at the two thresholds. The neural policy reads the cue only in an empty medium. When the levels that a cell senses one hour later are written into its first-hour inputs at a fraction, the effect of the cue on A release falls from 0.29 with nothing written in to 0.12 at a summed level of 0.17 and to 0.03 at 0.42 (panel E). Half of the effect is lost at 0.15. The rule reads the cue below a summed level of 0.2, and any limit below 0.4 gives the same tissue. From hour 1 no neural action changes by more than 0.05 when $D$ is varied from 0.35 to 0.85, and no symbolic action by more than 0.001. Lowering the sensed cue by 0.08 at hour 0 only moves the A to B boundary from 3.29 to 2.62 in the neural tissue and from 3.26 to 2.42 in the symbolic tissue. Lowering it from hour 1 to 63 leaves the boundary at 3.28 and 3.26 (panel D). A cue shown for the first hour only gives the neural tissue a score of 0.862, against 0.868 with the full cue, and leaves the symbolic score at 0.865.

*Every cell releases C.* Gross C release is 0.20, 0.17 and 0.21 per cell-hour in the left, middle and right bands of the neural tissue and 0.20, 0.20 and 0.14 in the symbolic tissue (panel F). The fixed rate $q_0$ is the neural release outside the C band. At the first decision the neural C release is about 0.4 for $D$ up to 0.65 and 0.25 above, so C is released at every cue level from the start (panel C). Without uptake the C of all cells stays in the medium. Both tissues then turn to C, and only the right third remains correct (29% of cells in both, panel H).

The neural policy shows the remaining interactions, with these differences.

*A is released in two bands.* Neural cells release 0.07, 0.06 and 0.02 A per cell-hour in the left, middle and right bands, where the rule releases 0.05, 0 and 0 (panel F). In left-band cells the neural A release is 0.17 with A hidden, 0.10 at $a=0.8$ and 0.01 at $a=1.6$. The symbolic release is 0 with A hidden, because another ligand then leads, and follows the set level above that (0.15 at $a=0.4$, 0.07 at $a=0.8$, 0 above $c^\circ$). Both policies lower release as the level approaches the set level. Only the rule requires A to lead. In the neural policy the dependence of a band on its own ligand runs through uptake: as sensed A rises from 0 to 1.6, left-band cells raise B uptake from 0.47 to 0.76 and C uptake from 0.06 to 0.84 (panel G). Hiding A, B or C from every cell after the cue leaves 0%, 5% and 0% of that band correct in the neural tissue, from 96%, 94% and 95% (symbolic 0% each). With A hidden the neural middle band stays 93% correct and the symbolic middle band is lost.

*The slope acts through uptake and A release.* In middle cells the neural B uptake falls from 0.26 at $s=-0.6$ to 0.10 at $s=0$ and 0.04 at $s=0.6$, where the symbolic rule steps from 0.65 to 0.05 at $s_{\min}$ (panel I). Hiding the slope from every cell after the cue leaves 4% of middle cells correct (symbolic 0%, panel J). In right-band cells that A has reached, the neural A release falls from 0.10 per hour at $s=0$ to 0.05 at $s=0.6$ and the symbolic mean from 0.03 to 0.003 (panel K). With the slope hidden from all cells the right band falls to 28% correct (symbolic 30%). It stays at 92% (symbolic 91%) when only middle cells are blinded, and at 95% (symbolic 100%) when all cells are blinded and middle cells release no A (panel L).

## The medium

Released ligand is deposited under the releasing cell, then diffuses and decays, $\partial_t c_j=D_j\nabla^2c_j-\mu_jc_j$, with $(D,\mu)=(0.02,0.2)$ for A, $(0.02,0.02)$ for B and $(0.2,0.2)$ for C, in length² per hour and per hour. The free screening lengths $\sqrt{D/\mu}$ are 0.32, 1.0 and 1.0. Cells touch on a hexagonal lattice of spacing $d=0.393$, so the density is $\rho=2/(\sqrt3\,d^2)=7.46$ cells per unit area. They move by about 0.1 at most in 256 h. The cue is $D(x)=1-x/L$ with $L=10$ for the first 64 h.

Uptake is limited by supply. A cell with rate $e$ requests $e\,\tilde c$ from the four grid cells under it, with $\tilde c$ the level it senses, and cannot remove more than they hold. It therefore clears an area $\kappa(e)=\langle\sum_k\min(e\,w_k,h^2)\rangle$ per hour, with $w_k$ its stencil weights and $h^2=0.0244$ the area of a grid cell. At $e=0.65$, $\kappa=0.089$. Cells that take a ligand up remove the fraction

$$\phi=\rho\,\kappa(e)=0.66\ \text{per hour},\qquad \mu_u=-\ln(1-\phi)=1.09\ \text{h}^{-1},$$

which exceeds every decay rate. Replaying the uptake rule on the simulated lattice removes 0.57 of the C in the middle band per hour.

Uptake acts after deposition, on the same four grid cells. A cell that releases $q$ and takes that ligand up raises the level it senses by $q\sum_kw_k^2/h^2$ and requests $e$ times that level, so it removes the fraction

$$\sigma(e)=\Big\langle\min\Big(1,\ \frac{e\sum_kw_k^2}{h^2}\Big)\Big\rangle$$

of its own release within the hour. Since $\sum_kw_k^2\ge\tfrac14$, $\sigma=1$ for $e\ge0.1$. At the native rate the C that a cell outside the C band releases never reaches the medium. Only C cells are net sources, and the gross release $q_0$ of the others is a cycle that uptake closes.

Let $f_j(x)$ be the fraction of cells at $x$ that run program $j$. The coarse-grained field along the axis obeys the hourly map

$$c_j'=\mathcal{T}_j\Big[\big(c_j+\rho\,Q_j\big)\big(1-\phi\,(1-f_j)\big)\Big],\qquad \mathcal{T}_j=e^{D_j\partial_x^2-\mu_j},$$

with net release $Q_A=f_Aq_A$, $Q_B=f_Bq_B$ and $Q_C=f_Cq_C+(1-f_C)(1-\sigma)\,q_0$. Its continuum limit is $\partial_tc_j=D_j\partial_x^2c_j-[\mu_j+\mu_u(1-f_j)]\,c_j+\rho Q_j$. The reduced model iterates this map on the simulator's grid spacing with the store update and the program rule of the previous section, from the empty medium, for a uniform density between $x=2.12$ and $5.88$. It has no fitted parameter.

## Three self-sustaining bands

**Boundaries.** At the first hour a cell's program changes where $D(x)+\Delta$ crosses a threshold, with $\Delta$ an offset added to the sensed cue:

$$x_{AB}=L\,(1-\theta_A+\Delta)=3.33+10\,\Delta,\qquad x_{BC}=L\,(1-\theta_B+\Delta)=4.67+10\,\Delta .$$

The leading ligand changes at 3.26 and 4.67 in the symbolic tissue and at 3.31 and 4.64 in the neural tissue at 224 to 255 h (panel M). The model gives 3.26 and 4.51, and moves them by 9.8 and 10.9 per unit offset. Its B to C boundary sits one grid column (0.16) to the left: after the first hour the model C band, which loses nothing across the axis, already holds 0.52 at the last B column, against 0.45 of B, and that column changes program at hour 1. With $\Delta$ between $-0.08$ and $0.08$ the boundaries move by 10.7 and 11.7 per unit offset in the symbolic tissue and by 9.2 and 6.6 in the neural tissue (panel N). The neural B to C boundary follows the cue less than predicted.

**Levels.** Inside a band the store is at steady state, $q=k(c^\circ-c)$, and a uniform source $\rho q$ per hour sustains the level $\rho q/(e^{\mu}-1)$. The fixed point is

$$c^*=c^{\circ}\,\frac{g}{1+g},\qquad g=\frac{\rho\,k}{e^{\mu}-1},$$

with $g=7.4$, $81$ and $16$, so $c^*=0.99$, $1.11$ and $1.05$ for A, B and C. Because $g\gg1$ the level is set by the set point and is insensitive to losses at the band edges. The peak levels are 0.99, 1.11 and 1.03 in the model, 0.99, 1.11 and 0.96 in the symbolic tissue, and 1.02, 1.06 and 1.04 in the neural tissue (panel M). A deviation from $c^*$ changes the source by $-\rho k$ per unit level and hour, with $\rho k=1.6$, $1.6$ and $3.6$ h$^{-1}$, so a level is restored within a few hours, once the stores have turned over. In 16 worlds a 35% dilution of all three fields at hour 128 left deficits of about 0.23, 0.30 and 0.17. Eight hours later they were below 0.01 in the neural tissue and at most 0.03 in the symbolic tissue, which overshoots first.

**Reach.** In a neighboring band a ligand has no net source and is taken up, so it falls off as $e^{-|x-x_b|/\ell_j}$ with

$$\ell_j=\sqrt{\frac{D_j}{\mu_j+\mu_u}}=0.12,\ 0.13,\ 0.39\quad\text{for A, B, C}.$$

A and B end within half a cell of their band. C reaches about one cell into the middle band, and that tail is the C slope that middle cells read. One hourly transport step spreads C by $\sqrt{2D_C}=0.63$ before uptake acts, so close to its source the C profile is shallower than $\ell_C$. Lines fitted to the logarithm of the profiles give 0.13, 0.14 and 0.56 in the model, 0.14, 0.16 and 0.48 in the symbolic tissue, and 0.15, 0.16 and 0.47 in the neural tissue. The recorded slope in the neural middle band is 0.15 to 0.69 (10th to 90th percentile), far above $s_{\min}$.

**Persistence.** A boundary can move only if the invading ligand comes to lead at the first cell of the neighboring band. That cell sits about $d/2$ inside its band, where the invader has fallen to roughly $\tfrac12e^{-d/2\ell}\approx0.1$ of its plateau for A and B, against an own level above 0.5. Every boundary position is therefore stationary once the levels have settled, and the tissue keeps the positions written in the first hour. The model boundaries move by less than $10^{-3}$ between hours 64 and 256. In the symbolic tissue they move by 0.00. In the neural tissue the A to B boundary moves by $+0.02$ and the B to C boundary by $-0.09$ (12 worlds). The first hours are less safe. A band has not reached its level when the cue is last read, so a cell at a boundary can change program, and 96% of symbolic cells end correct (neural 95%). The earlier rule, which followed the cue for 64 h, kept 100%.

**Dependence on uptake.** Every cell releases C, so the pattern needs each cell outside the C band to remove its own C. Multiplying the uptake rate by a factor $u$ after the cue lowers that removal to $\sigma(0.65\,u)$: 1 for $u\ge0.2$, 0.94 at $u=0.1$, 0.36 at 0.03 and 0.12 at 0.01. Below $u\approx0.1$ a cell outside the C band becomes a net source of $\rho\,(1-\sigma)\,q_0$ per hour, C comes to lead there, the cell then spares C, and C takes the tissue. The model keeps the three bands for $u\ge0.1$ and is all C for $u\le0.06$. The symbolic tissue keeps 96% of cells correct for $u\ge0.1$ and 29% for $u\le0.03$. The neural tissue keeps 95% at $u=0.5$, 90% at 0.3, 79% at 0.2, 81% at 0.1 and 29% for $u\le0.03$ (panel O). The transition lies between 0.03 and 0.1 in all three. The earlier rule, in which only C cells made C, kept its bands down to $u=0.01$. With uptake off the model and the symbolic tissue hold C at the set level everywhere (1.0 in the left band). The neural tissue fills to 3.1 there, since its release of C has no ceiling.

**Collapse when the slope is hidden.** With $s$ read as zero, B cannot lead. Each middle cell then compares A with C and the middle band divides where $a=c$. C wins most of the band at first, because cells that turn to C already hold a full C store: the division lies at $x=3.21$ in the model and 3.30 in the symbolic tissue two hours after the cue ends, and at 3.57 in the neural tissue. The B band is lost at once in the model and the symbolic tissue. In the neural tissue it fades slowly, half lost at hour 80 and nine tenths at hour 151, since neural cells raise B uptake only to 0.10 and B decays at 0.02 per hour (panel Q).

The A domain then advances into the C domain by recruitment. In the limit where recruitment enters as its mean rate, the front does not move: the fraction $P_{C\to A}\le\tfrac16$ of cells that make A is outweighed by the fraction that takes it up, and the model front stays at 3.25. Advance is a single-cell event. A cell that runs A for an hour releases $q=p\,e^{-1}\approx0.09$ under itself and clears C there. A is short-range, so the cell senses its own deposit in the next hour, which raises its $P_{C\to A}$ and so favors a run of A hours that ends with A leading. The reduced model keeps this by drawing recruitment once per grid column and hour. Its front then advances at 0.013 per hour between hours 80 and 160, against 0.015 in the symbolic tissue and 0.019 in the neural tissue (panel P). The symbolic and neural fronts reach the C band and accelerate through it. The C band falls below 50% correct at hour 168 in the symbolic tissue and 163 in the neural tissue (medians of 12 worlds). The model front starts further left and slows as C rises ahead of it, so the model C band is still 88% correct at hour 200 and falls below 50% in 9 of 24 runs. When middle cells release no A the model front cannot pass them and the C band stays 100% correct (symbolic 100%, neural 95%).

## Limits of the reduction

The model is one-dimensional. It ignores the curved rim of the disc, so its C band fills faster in the first hour and its B to C boundary lies one grid column to the left. It draws recruitment for a whole column of cells, which represents the single-cell event crudely: the model reproduces the order of the collapse and the speed of the front in the middle band within 30%, and not the loss of the C band by hour 170. It reproduces the symbolic tissue within 0.07 in level and 0.08 in reach, and gives the uptake needed to hold the bands within a factor of two.

The neural policy departs from the revised rule, and so from the model, in these ways. It releases A in the left and middle bands alike, and keeps releasing A when A is hidden, where the rule releases A only where A leads (panel F). Making A in every cell of the rule was tested and not adopted: the right band then falls to A 20 h after the slope is hidden, against 100 h in the neural tissue. With A hidden the neural tissue loses only its A band, and the rule loses the B band as well. Its release of C has no set level, so C rises to 3 to 4 without uptake where the rule stops near 1. Its programs are graded: B uptake falls smoothly with the slope (panel I) and its bands recover fully only above an uptake factor of 0.3. Its B to C boundary follows a cue offset with slope 6.6 where the thresholds give 10, and drifts by 0.09 after the cue. A cue raised by 0.08 at the first hour leaves the neural tissue with a thin C band, which the rule loses. The recruitment constants of the symbolic rule (1/6, 0.1 and 4) were chosen during its development on tissues with the slope hidden, so the agreement of the neural collapse time with the symbolic tissue is a consistency check and not an independent prediction.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| A to B, B to C boundary (position) | 3.26, 4.51 | 3.26, 4.67 | 3.31, 4.64 |
| Boundary shift per unit cue offset | 9.8, 10.9 | 10.7, 11.7 | 9.2, 6.6 |
| A to B boundary, cue lowered by 0.08 at hour 0, from hour 1 | 2.47, 3.26 | 2.42, 3.26 | 2.62, 3.28 |
| Boundary drift, hours 64 to 256 | 0.00, 0.00 | 0.00, 0.00 | +0.02, −0.09 |
| Peak level of A, B, C | 0.99, 1.11, 1.03 | 0.99, 1.11, 0.96 | 1.02, 1.06, 1.04 |
| Reach of A, B, C into the next band | 0.13, 0.14, 0.56 | 0.14, 0.16, 0.48 | 0.15, 0.16, 0.47 |
| Gross C release, left, middle, right (per cell-hour) | 0.20, 0.20, set level | 0.20, 0.20, 0.14 | 0.20, 0.17, 0.21 |
| Correct cells with uptake off (%) | 33 | 29 | 29 |
| Uptake factor at which C takes the tissue | 0.06 to 0.1 | 0.03 to 0.1 | 0.03 to 0.1 |
| Division of the middle band, slope hidden (position) | 3.21 | 3.30 | 3.57 |
| Front speed, slope hidden (per hour) | 0.013 | 0.015 | 0.019 |
| Hour at which the C band is half lost | above 255 in 15 of 24 runs | 168 | 163 |
| C band correct with middle A release blocked (%) | 100 | 100 | 95 |
