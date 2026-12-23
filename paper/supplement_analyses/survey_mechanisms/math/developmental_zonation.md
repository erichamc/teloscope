# Developmental zonation

Five to ten basal stems beside a fixed row of base cells must build about 90 terminal cells of two fates, with the far fate making up 20%, 50% and 80% of the near, middle and far thirds of the tissue. The extracted mechanism is a timer. The broad ligand D accumulates as terminal cells accumulate. Rising D shifts the daughters of basal stems from the near fate to the far fate and stops their division. Growth meanwhile carries the stems away from the base, so the order of birth becomes an order in space. A small mobile lineage leaves the tissue, divides where the local ligand B is still low, and fills the far end. Panel letters refer to the task page of Fig. S_survey_mechanisms. The far and near fates are the cell types A and B of the task configuration. Here the letters B and D name ligands only. The symbolic policy is the rule after its alignment with the trained policy. Its constants are fits to the actions of the trained policy on recorded states, and none was set against the task score.

## The cell

A stem senses the extracellular levels $B$ and $D$, the slope $B'=\partial_x B$ along the axis $x$ that runs from the base to the far wall, and the surface contact $C$ with its neighbors. It decides once per hour. A stem that divided less than $T=12$ h ago cannot divide.

**Basal stem.** In the symbolic policy a ready stem divides with probability

$$b(D,C)=\sigma\!\Big[\frac{6.8-2.9\,C-D}{1.0}\Big]$$

per hour, with $\sigma$ the logistic function (interaction 3). D stops division, and contact lowers the D level at which it stops: division is halved at $D=6.8-2.9\,C$, which is 5.1 at the contact of 0.6 that stems sense while the tissue grows. The daughter is a mobile stem with probability $m=0.085$ and otherwise a terminal cell, which takes the far fate with probability

$$a(D,B,B')=\sigma\big[-1.94+0.77\,D-0.36\,B-0.59\,B'\big]$$

and the near fate otherwise. D raises $a$ (interaction 2). B lowers it, and so does a B level that rises away from the base (interaction 1). The basal stem itself never changes type.

**Mobile stem.** A mobile stem moves away from the base at $v=0.21$ per hour whatever it senses (interaction 4). Across the tissue it moves at $-0.15\tanh(\partial_yD/0.3)+0.04\,\xi$ per hour, limited to $\pm0.25$, with $\xi$ a standard normal draw. When ready it divides with probability

$$b_m(D,B)=\sigma\!\Big[\frac{4.3+0.065\,D^2-B}{1.5}\Big],$$

so it divides where the B around it is below $B_m(D)=4.3+0.065\,D^2$, a level that D raises from 4.6 at $D=2$ to 10.8 at $D=10$ (interaction 5). Its daughter is a mobile stem, a far-fate cell or a near-fate cell with probabilities $\rho=0.20$, 0.65 and 0.15. It dies with probability $1-(1-0.13\,\sigma[(D-11.5)/1.1])(1-0.3\,\sigma[(C-1.6)/0.15])$ per hour, which approaches 0.13 once D exceeds about 13 (interaction 6).

**Release.** Every cell releases B and D from stores with a turnover of 1 per hour, so its hourly release follows its synthesis within about two hours. The release per cell and hour, $q$, changes linearly with sensed D between $D=2$ and $D=14$. For B it goes from 0.31 to 0.10 (base cells), 0.47 to 0.26 (basal stems), 0.13 to 0.56 (mobile stems), 0.25 to 0.35 (far-fate cells) and 0.33 to 0.31 (near-fate cells). For D it goes from 0.23 to 0.22, 0.18 to 0.29, 0.11 throughout, 0.19 to 0.26 and 0.20 to 0.28. In the simulated tissues the terminal cells release D at 0.19 per hour in hours 8 to 64 and 0.27 after hour 256 in both policies, and basal stems release B at 0.44 and 0.26 (neural) and 0.43 and 0.27 (symbolic, 24 worlds each).

**The neural policy.** The responses of the neural policy and of the rule agree for every numbered interaction. On the recorded states in which basal stems still divide (sensed D below 9), the far-fate share of the neural policy is 0.07, 0.26, 0.58 and 0.79 at $D=0,3,6,9$ (rule 0.06, 0.27, 0.59, 0.85, panel E), 0.88, 0.67, 0.41 and 0.19 at $B=0,6,12,18$ (rule 0.85, 0.68, 0.42, 0.17, panel C) and 0.73, 0.41 and 0.15 at $B'=-6,-3,0$ (rule 0.77, 0.41, 0.14). On the same states its division is half-maximal at $D=6.2$ with contact set to 0.2 and at $D=3.9$ with contact set to 1 (rule 6.2 and 3.9, panel G), and falls from 0.80 to 0.11 as contact rises from 0 to 1.6 (rule 0.71 to 0.22). The trained cells carry two surface ligands, and a contact probe or cut sets both readings. Neural mobile stems divide with probability 1.00, 0.56 and 0.01 at $B=0,8,16$ (rule 0.99, 0.50, 0.01), and their division is half-maximal at $B=5.1$ with D set to 2 and at $B=11.4$ with D set to 10 (rule 4.6 and 10.8, panel J). They die at up to 0.13 per hour at high D (rule 0.13, panel K).

Closed-loop cuts in 12 matched worlds confirm each interaction. When only the fate choice reads $B=2$, the far-fate share of the near zone rises from 0.22 to 0.76 (symbolic 0.28 to 0.76, panel D). When it reads $D=1$, the share of the middle zone falls from 0.51 to 0.15 (symbolic 0.55 to 0.18, panel F). When it reads no slope, that share falls to 0.20 (symbolic 0.23). When only the division decision reads $D=5$, the tissue grows from 86 cells to the simulator's limit of 160 (symbolic 90 to 138, panel H). When the division of basal stems reads no contact, the tissue gains 13 cells (symbolic 5). When the division of mobile stems reads $B=16$, they make 12 terminal cells in place of 26 (symbolic 4 in place of 32). When it reads $B=2$ they make 36 (symbolic 50), and when it reads $D=1$ they make 21 (symbolic 19). Stopping the outward motion of mobile stems lowers the cell count of the far zone from 30.6 to 24.1, and removing the mobile lineage lowers it to 19.3 (symbolic 32.6, 25.5, 17.9, panel I).

## The tissue

**Ligands.** Released ligand diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, between reflecting walls, with $(D_B,\mu_B)=(0.02,0.02)$ and $(D_D,\mu_D)=(0.2,0.02)$ in units of length² per hour and per hour. The ranges $\lambda=\sqrt{D_c/\mu_c}$ are 1.0 for B and 3.2 for D in a world of side $L=10$. Both ligands live $1/\mu=50$ h, which is the memory of the timer. Averaging across the width of the tissue leaves one coordinate,

$$\partial_t\bar c=D_c\,\partial_x^2\bar c-\mu_c\,\bar c+\frac{1}{L}\sum_i q_i\,\delta(x-x_i),$$

which the model integrates on the simulator's grid in hourly steps. A full tissue of density $n\approx1.1$ per unit area gives $B\approx n q_B/\mu_B\approx18$, and 88 terminal cells give $D\approx(88\times0.265+10\times0.22+7.6\times0.29)/(\mu_D L^2)=13.9$. The simulated tissues hold $B$ of 16 to 18 away from the base (14 to 15 at the far end) and $D$ of 14.1 (neural) and 14.3 (symbolic) at the stems.

D does not mix across the tissue within its lifetime, because its range is a third of the world. A thin layer of sources at distance $x_s$ from the base wall makes, at its own position, the level

$$g(x_s)=\frac{L}{\lambda_D}\,\frac{\cosh(x_s/\lambda_D)\,\cosh((L-x_s)/\lambda_D)}{\sinh(L/\lambda_D)}$$

times the well-mixed level, which is 2.2, 2.0 and 1.9 for $x_s=1.5$, 2 and 2.5. While the tissue is thin the stems therefore read about twice the D that the cell number alone would give.

B is short-range, so a cell sits at the peak of its own deposit, which the width average smooths away. A deposit spreads as a Gaussian of squared width $s_\tau=4D_B\tau+0.02$ after $\tau$ hours. The smooth field already contains the same release spread over the cell's territory of area $1/n$. The excess that the cell reads per unit of hourly release is

$$E_B(n)=\sum_{\tau\ge1}e^{-\mu_B\tau}\Big[\frac{1}{\pi s_\tau}-n\big(1-e^{-1/(\pi n s_\tau)}\big)\Big]=4.2\quad\text{at }n=1.3 .$$

A basal stem therefore reads $\bar B+q_B E_B$, which is 2.0 above the smooth field early ($q_B=0.47$) and 1.1 late. In the simulated tissues the stems read 1.8 more than the width average at their position during hours 8 to 64 (both policies, 24 worlds). After 128 h the difference is within 0.3. A mobile stem that crawls at speed $v$ leaves each deposit $v\tau$ behind and reads $\sum_\tau e^{-\mu_B\tau}e^{-(v\tau)^2/s_\tau}/(\pi s_\tau)=3.1$ per unit of release, or 0.4 at its early release of 0.13. The same sums for D add at most about 0.1 to the level a cell reads and are neglected.

Because the field is linear in its sources, the B at a stem can be divided among the cells that released it, by carrying the recorded release of each cell type through the transport step separately. In the neural world of panel A a basal stem reads 4.5, 9.8, 14.6 and 16.4 at 8, 32, 64 and 511 h. Its own deposit supplies 4.1, 5.3, 5.4 and 4.2 of that (90%, 55%, 37% and 26%), terminal cells 0.03, 2.3, 5.6 and 10.6 (1%, 23%, 39% and 64%), the other basal stems 0.3, 1.5, 1.9 and 1.5 (6 to 15%) and base cells 0.1, 0.7, 1.0 and 0.1 (at most 7%). In the same world under the symbolic policy the stem's own deposit supplies 90%, 56%, 40% and 23%, terminal cells 2%, 21%, 39% and 69%, and base cells at most 9%. The stem's own deposit is thus the largest single source during the first 32 h and a minority afterwards. Along the axis, the width-averaged B is highest at the row of basal stems through 64 h (13.3 at $x=1.3$ against 12.5 at the base row, 24 neural worlds). Later the maximum lies inside the tissue: 18.3 at $x=3.0$ at 256 h and 17.7 at $x=5.1$ at 511 h, against 13.9 and 9.8 at the base row (symbolic 18.0 at 3.0 and 17.8 at 4.9, against 12.3 and 10.9).

**Packing.** Cells are discs of diameter 1 that repel in proportion to their overlap, with rate constant $k=0.3$ per hour. Discs touch without overlap at hexagonal close packing, $n_0=2/\sqrt3=1.155$ per unit area. At higher density the six neighbors of a cell sit at spacing $\ell=\sqrt{n_0/n}<1$ and each overlaps it by $1-\ell$. The contact a cell senses is the summed overlap,

$$C(n)=6\,\big(1-\sqrt{n_0/n}\big),$$

which is 0.35, 0.74 and 1.06 at $n=1.3$, 1.5 and 1.7. In a density gradient the pushes of the six neighbors no longer cancel. Counting only the change in spacing gives approximately (6 to 18% below the full sum at $n=1.3$ to 1.7) a drift down the gradient,

$$u=-\tfrac34\,k\,n_0\,\frac{\partial_x n}{n^2},\qquad n\,u=-\kappa\,\partial_x\ln n,\qquad \kappa=\tfrac34 k\,n_0=0.26,$$

for $n>n_0$, and no drift below close packing. Terminal cells and basal stems ride this flow. The base cells are fixed and act as a wall at $x=1$. At each division the daughter appears half a diameter from its parent in a random direction, and repulsion then moves each by a quarter diameter, which spreads the stems along the axis. A mobile stem crawls on top of the flow, but the simulator cancels the part of a cell's own velocity that points into an overlapping neighbor. The model takes the chance that the way is free as $1-n/n_0$, so that the crawling speed is $v\,(1-n/n_0)$ and vanishes in packed tissue. In the symbolic world of panel A, mobile stems away from the far wall advance by 0.21, 0.06 and 0.005 per hour where the density of cells within one diameter is below 0.6, between 0.6 and $n_0$, and above $n_0$ (mean densities 0.32, 0.87 and 1.6). The expression gives 0.15, 0.05 and zero.

## From birth order to zones

The reduced model follows each stem with its division timer through this one-dimensional tissue, with the terminal cells of the two fates as densities. It has no fitted parameter. Its results are averages over tissues that start with the same numbers of basal stems as the simulated worlds (5 to 10, mean $N_s=7.6$).

**Growth.** While D is low every ready stem divides, so each stem divides once per $T+1=13$ h. The first divisions are spread evenly over one cycle, so by time $t$ a stem has divided $t/13$ times on average, and the terminal cells from basal stems number

$$N(t)\simeq(1-m)\,N_s\,\frac{t}{13},$$

or 34 at 64 h. Basal stems have made 32 in the model and the symbolic tissue and 33 in the neural tissue by then. The mobile lineage adds 3 to 5, for totals of 36 in the model, 37 in the symbolic tissue and 38 in the neural tissue (panel N).

**The timer.** D at the stems rises as cells accumulate (panel L). For a well-mixed tissue that grows at $r=(1-m)N_s/13=0.54$ cells per hour,

$$\frac{d\bar D}{dt}=-\mu_D \bar D+\frac{q_D N+Q_0}{L^2},\qquad \bar D(t)=\frac{q_D r}{\mu_D L^2}\Big[t-\frac{1-e^{-\mu_D t}}{\mu_D}\Big]+D_0\big(1-e^{-\mu_D t}\big),$$

with $q_D=0.20$ for terminal cells at low D, $Q_0=3.8$ per hour from base cells and stems, and $D_0=Q_0/\mu_DL^2=1.9$. D lags the cell number by the ligand lifetime. The stems read $g\bar D$ with $g\approx2$, which reaches the level 5.1 that halves division at $t^*=57$ h. The one-dimensional model reaches it at 63 h and both simulated tissues at 61 h. D at the stems reaches 9 at 139 h in the model, 124 h in the symbolic tissue and 123 h in the neural tissue.

The far-fate probability passes one half at

$$D_{1/2}=\frac{1.94+0.36\,B+0.59\,B'}{0.77}\approx6.4$$

for the values at the stems at 64 h ($B=12.9$, $B'=-2.8$). The fate switch and the brake therefore overlap: a stem that senses the brake level of 5.1 gives the far fate to 26% of its terminal daughters, and the stems that still divide at higher D give it to most. The output of far-fate cells per basal stem,

$$J_{\rm far}(D)=\frac{b}{1+T\,b}\,(1-m)\,a,$$

first rises with D through $a$ and then falls through $b$. This is the two-signed effect of D on far-fate output. Measured as births per stem in the growing tissues, it peaks near $D=5$ in all three: at 2.3 per 100 h in the model, 2.4 in the symbolic tissue and 2.1 in the neural tissue (panel M).

**Position.** Division inserts daughters beside the stems and the pressure of the packed tissue moves stems and progeny outward. The stems start at $x=1.35$ and end at 3.7 in the model, 3.5 in the symbolic tissue and 3.7 in the neural tissue. Near-fate daughters are born early, while the stems are at $x\approx2.0$ (model 2.2), and far-fate daughters later, at $x=3.2$ in the symbolic and 3.4 in the neural tissue (model 3.8). Mobile stems that are born at the edge of the packed tissue escape it and cross the open space at speed $v$. There B is low, so they divide. Their daughters are born at $x=8.0$ in the symbolic and 7.6 in the neural tissue (model 7.6). The far-fate shares of the three zones follow (panel O): 0.25, 0.50 and 0.69 in the model, 0.27, 0.52 and 0.75 in the symbolic tissue, and 0.20, 0.51 and 0.75 in the neural tissue, against targets of 0.2, 0.5 and 0.8. The model places 22, 34 and 31 cells in the three zones (symbolic 24, 33, 32, neural 24, 31, 32). Without the mobile lineage the model leaves 21 cells in the far zone with a far-fate share of 0.59 (symbolic 18 and 0.63, neural 19 and 0.59). The timer alone thus makes a graded tissue, and the mobile stems top up the far end.

**Final count.** The count is the sum of two lineages. Basal stems grow the tissue at full rate until $t^*$ and then make more cells while D climbs through the width $w=1.0$ of the brake at the rate $\dot D^*$. Integrating the division rate $b/(1+Tb)$ over the closing brake gives $(w/13)\ln 14$ divisions per stem and unit of $\dot D^*$, so that

$$N_{\rm basal}\simeq(1-m)\,N_s\Big[\frac{t^*}{13}+\frac{w\,\ln 14}{13\,\dot D^*}\Big].$$

With $t^*=63$ h and $\dot D^*=0.065$ per hour, the values of the one-dimensional model, this is 55 cells. The model makes 62, the symbolic tissue 57 and the neural tissue 58. The brake does not define a set point: the tissue stops because D keeps rising for a ligand lifetime after the cells that make it were born.

The basal divisions also found $m/(1-m)\times N_{\rm basal}\approx5.4$ mobile stems (model 5.5, symbolic 5.6, neural 5.7). If a mobile stem divides $k$ times before it stops or dies, and each division adds a mobile stem with probability $\rho$, the lineage of one founder holds $1/(1-\rho k)$ stems and makes

$$\frac{(1-\rho)\,k}{1-\rho k}$$

terminal cells. The simulated lineages make 5.9 (symbolic) and 5.2 (neural) terminal cells per founder, which corresponds to about $k=3$ divisions per stem in both. The stop is set by B: every daughter that stays within a cell diameter adds $q_B\,K_0(1/\lambda_B)/(2\pi D_B)=0.3\times3.4=1.0$ to the B that the stem reads, and the stem's own deposit adds about 1.0 once it is packed in, so the level $B_m\approx5.9$ at $D=4.9$ is reached after at most five divisions. The advancing tissue adds to B and brings the stop earlier. The mobile lineage makes 25 terminal cells in the model, 33 in the symbolic tissue and 30 in the neural tissue. Together the two lineages give 88 cells in the model, 90 in the symbolic tissue and 87 in the neural tissue.

Multiplying the D synthesis of terminal cells by $s$ shortens the timer. With $g\bar D(t^*)=5.1$ and $q_D\to s\,q_D$ the growth phase ends at $t^*=78$, 67, 57, 49 and 42 h for $s=0.5$, 0.7, 1, 1.4 and 2, and the estimate above gives 66, 55, 45, 38 and 32 basal daughters. The one-dimensional model makes 104, 81, 64, 45 and 33. The estimate holds at high output and falls short at low output, where the larger tissue spreads its D sources and $g$ falls below 2. The mobile lineage is not braked by D and adds 18 to 28 cells at every $s$ in the model (symbolic 22 to 32, neural 21 to 26). The final counts are 122, 106, 88, 73 and 55 in the model, 122, 109, 90, 72 and 58 in the symbolic tissue and 129, 116, 86, 74 and 65 in the neural tissue (panel P). Tissues that start with five or ten basal stems end with the same count (neural 86 and 86, symbolic 90 and 86, model 86 and 89): fewer stems grow the tissue more slowly, D rises more slowly, and they divide for longer.

**Removal and washout.** Removing half of the terminal cells at 256 h halves the main source of D, but the field holds its memory for $1/\mu_D=50$ h, so division resumes slowly. By 320 h the count has risen from 41 to 53 in the model, from 44 to 55 in the symbolic and from 41 to 51 in the neural tissue, and by 512 h to 81, 78 and 69 (panel Q). Setting the D field to zero as well reopens division at once: 78, 81 and 88 cells at 320 h and 92, 94 and 100 at 512 h, more than the intact tissue. The cells regrown after washout are born at low D and take the near fate. The far-fate share of the middle zone, 0.49, 0.55 and 0.51 in intact tissues, stays at 0.54, 0.59 and 0.54 when D is kept and falls to 0.23, 0.26 and 0.21 after washout (panel R). The summed deviation of the six zone counts from their targets is larger after removal with washout than after removal alone in 11 of 12 neural and 7 of 12 symbolic worlds. One field controls number and composition, so restoring one by resetting the field spoils the other.

## Limits of the reduction

The model averages across the tissue width, treats packed cells as a compressed hexagonal lattice, and takes the symbolic responses as given. Its mobile lineage makes 25 cells against 33 in the symbolic tissue, so the far zone is short of far-fate cells (share 0.69 against 0.75), and its D at the stems reaches 9 fifteen hours late. The lateral motion of mobile stems, the gradients across the width and the limit of 80 cells per fate are not in the model. Conditions that reach that limit (panel H, and D output of 0.5 and 0.7 in panel P) are compared only qualitatively.

The rule still departs from the neural policy in these respects. The far-fate share of the near zone is 0.27 against 0.20, with no difference in the probed fate response that explains it. Neural basal stems divide more where B is high (0.40 at $B=0$ and 0.85 at $B=24$ on the states in which they divide). The rule has no such term, because hiding B from their division changes the neural tissue by 3 cells or fewer (−2.8, 95% interval −6.4 to 0.8), whereas a rule with the fitted term loses 16 basal daughters under the same cut. Neural basal stems renew themselves in 1 to 2% of divisions, so their number rises from 7.6 to 8.7, and from 8 to 24 when the division decision reads $D=5$, which is why the neural tissue outgrows the symbolic one in panel H. Hiding contact from basal division adds 13 cells to the neural tissue and 5 to the symbolic one. Neural mobile stems shift their daughters toward self-renewal as D rises (0.30 at $D=0$, 0.60 at $D=12$, rule 0.20) and slow down where B is low (0.10 per hour at $B=0$, 0.22 above $B=12$, rule 0.21). The cuts on mobile-stem division act in the same direction in both policies and about twice as strongly in the rule. After removal of half the cells the symbolic tissue regrows to 78 cells and the neural tissue to 69.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Terminal cells at 64 h | 36 | 37 | 38 |
| Final terminal cells | 88 | 90 | 87 |
| Time at which D at the stems reaches 5.1 (h) | 63 | 61 | 61 |
| Time at which D at the stems reaches 9 (h) | 139 | 124 | 123 |
| D at the stems at which far-fate output peaks | 5 | 5 | 5 |
| Final position of basal stems | 3.7 | 3.5 | 3.7 |
| Far-fate share, near, middle and far zone | 0.25, 0.50, 0.69 | 0.27, 0.52, 0.75 | 0.20, 0.51, 0.75 |
| Terminal cells from basal stems | 62 | 57 | 58 |
| Terminal cells from mobile stems | 25 | 33 | 30 |
| Final cells at D output × 0.7, 1.4, 2 | 106, 73, 55 | 109, 72, 58 | 116, 74, 65 |
| Cells 64 h after removal of half, D kept | 53 | 55 | 51 |
| The same with D washed out | 78 | 81 | 88 |
| Far-fate share of the middle zone after removal, D kept and washed out | 0.54, 0.23 | 0.59, 0.26 | 0.54, 0.21 |
| Cells in the far zone without mobile stems | 21 | 18 | 19 |
