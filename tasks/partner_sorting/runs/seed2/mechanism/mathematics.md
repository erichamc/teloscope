# Partner sorting

Sixteen cells of each of two types start mixed on a periodic sheet of side 10. Each cell must gather with its own type and keep clear of the other. The extracted mechanism is differential chemotaxis with a gain that falls as a cell joins a group. Each type releases its own attractant and climbs it, so like cells collect. Surface contact and the level of the attractant lower the gain of all steering, which sets how tightly a group packs and how readily it answers a distant group. A shared short-range ligand A repels every cell weakly. Cyan cells back away from the attractant of mauve cells along one axis of the sheet, and each type keeps a fixed heading. Together these two hold the cyan group at a fixed distance to one side of the mauve group. Panel letters refer to the task page of Fig. S_survey_mechanisms. Cell types are named by their colors in the drawing: cyan (type A in the simulator, orange in the rollouts) and mauve (type B, blue in the rollouts). Lengths are in sheet units and a cell has radius $r=0.25$. Vectors are written (vertical, horizontal) = $(y,x)$, with $y$ downward in the rollouts.

## The cell

A cell senses, once per hour, the level and gradient of each secreted ligand and the amount of three surface ligands on its neighbors. It sets a velocity and its secretion rates for the next hour. The symbolic policy commands

$$\mathbf v=v_{\max}\tanh\!\Big\{G(S,L)\,\big[\nabla L-a\,\nabla A-b\,\partial_xD\,\hat{\mathbf x}\big]+\mathbf h\Big\},\qquad G(S,L)=\frac{k}{1+S/S_0+L/L_0},$$

where the hyperbolic tangent acts on each component and $v_{\max}=5/24=0.208$ per hour. $L$ is the cell's own attractant (C for cyan cells, D for mauve cells), $S$ is the sensed contact and $G$ is the steering gain. Both types have $k=4.6$ and $S_0=0.64$. Cyan cells have $L_0=2.4$, $a=0.11$, $b=0.95$ and $\mathbf h=(-0.33,-0.67)$. Mauve cells have $L_0=8$, $a=0.05$, $b=0$ and $\mathbf h=(-0.36,0.28)$. The six numbered interactions are the terms: the climb $\nabla L$ (1), the division of all steering by contact (2), avoidance of A (3), avoidance of the horizontal D gradient by cyan cells (4), the heading $\mathbf h$ (5), and the division of all steering by the level of the own attractant (6).

Secretion is constant. A cell produces its attractant at $p=1$ per hour, degrades the store at $\delta=0.2$ and releases it at $\rho=0.8$ per hour. It produces A at $p=0.25$ with $\delta=0.2$ and $\rho=0.5$. At steady state the amount released per hour is

$$q=\frac{\rho\,p}{\delta+\rho},\qquad q_L=0.80,\qquad q_A=0.179 .$$

Each cell makes each surface ligand at 1 per hour and turns it over at 0.8 per hour, so it holds $\sigma=1.25$ units. The sensed contact is the mean of the three contact amounts, $S_i=\sigma\sum_j(1-d_{ij}/\ell)_+$, with $d_{ij}$ the distance between centers and $\ell=2r+0.417=0.917$ the contact reach.

Every constant was set from responses of the neural policy and none from the task score. $k$, $S_0$ and $L_0$ are the least-squares fit to the steering gain of the neural policy, probed on all 4,096 states of one recorded world. $a$ and $b$ are the probed ratios of the response to the A gradient and to the horizontal D gradient over the response to the own gradient. $\mathbf h$ is the least-squares constant on the commands of the same states with the other constants fixed. $\sigma$ and $q_L$ are the amounts the neural policy holds and releases. On those recorded states the rule reproduces 92% of the variance of the neural command for cyan cells and 90% for mauve cells (hours 1 to 255). The agreement is lowest in the first three hours (34% and 60%), when the neural heading differs.

- **Climb (1).** Steering along the own gradient is 0.094 per hour at a gradient of 1 (symbolic 0.101) and saturates toward $v_{\max}$ in both (panel C). Hiding the own gradient from movement reduces the largest like group from 92% to 15% of its type (symbolic 88% to 21%, panel I).
- **Contact (2).** At the recorded gradient, steering falls from 0.212 to 0.130 per hour as $S$ rises from 0 to 9 (symbolic 0.249 to 0.135, panel D). For a cell with no other signal the gain falls from 3.8 to 0.27 (symbolic 4.6 to 0.31). In the rule contact divides the response to every gradient alike. Steering away from the recorded A gradient is too weak to show this and stays between 0.011 and 0.008 per hour when contact is multiplied by 0 to 4 (symbolic 0.007 to 0.010). Halving the contact read by movement changes the spacing of like neighbors by −0.015 and doubling it by +0.023 (symbolic −0.016 and +0.019, panel J).
- **Avoidance of A (3).** At an A gradient of 4 cyan cells steer at −0.019 per hour (symbolic −0.019) and mauve cells at −0.0025 (symbolic −0.005, panel E). Hiding the A gradient after hour 48 changes the share of joined group pairs by −7 points [−16, 2] in the neural tissue and −2 [−8, 4] in the symbolic tissue (panel K). In 64 archived worlds the neural change is −6.9 points [−10.5, −3.3].
- **Avoidance of D (4).** With the D gradient along $x$ at 1.6, cyan cells steer at −0.084 per hour along $x$ (symbolic −0.085). With the same gradient along $y$ they steer at +0.002 along $y$ (symbolic 0, panel F). Hiding D from cyan movement lowers the like share of nearby neighbors from 98.4% to 94.3% (symbolic 97.2% to 93.2%, panel L). Hiding the $x$ component alone gives 95.5% in the neural tissue and hiding the $y$ component alone gives 98.6%.
- **Heading (5).** With every direction hidden, the command on recorded states is $(-0.079,-0.151)$ for neural cyan cells and $(-0.058,0.053)$ for neural mauve cells, against $(-0.066,-0.122)$ and $(-0.072,0.057)$ for the rule (panel G). The headings are fixed in the axes of the sheet. The task gives no directional cue, so they are a property of this trained checkpoint. Removing the undirected part of the command inside the speed cap leaves the score unchanged (−0.003 [−0.021, 0.015] neural, −0.006 [−0.041, 0.029] symbolic) and moves the types apart: the distance to the nearest unlike cell rises by 0.23 [−0.05, 0.51] in the neural tissue and by 0.89 [0.53, 1.25] in the symbolic tissue (panel M).
- **Level (6).** For a cell with no contact and no other signal, the gain falls from 3.8 to 1.0 over the recorded range of levels (symbolic 4.6 to 1.4, panel H). On the recorded states the gain of cyan cells is 3.4 in hours 1 to 3, 1.9 in hours 4 to 23, 1.1 in hours 24 to 47 and 0.62 afterward (symbolic 3.2, 1.7, 1.1 and 0.63). In a group the divisor is dominated by contact, so hiding the level from movement after hour 48 changes the spacing by +0.001 [−0.003, 0.006] in the neural tissue and −0.010 [−0.013, −0.007] in the symbolic tissue (panel N).

The neural policy also samples its command, with a standard deviation of 0.003 per component. It releases its attractant at 0.89 (cyan) and 0.85 (mauve) per hour in the first day and 0.79 and 0.69 after hour 128, releases about 0.1 per hour of the other type's attractant, and holds 1.24 units of each surface ligand.

## The medium

Each ligand obeys $\partial_t c=D\nabla^2c-\mu c$ plus the release of the cells, with $(D,\mu)=(0.02,0.2)$ for A, $(0.2,0.2)$ for C and $(0.2,0.02)$ for D, in length² per hour and per hour. The screening lengths $\lambda=\sqrt{D/\mu}$ are 0.32, 1.0 and 3.2. Cells in groups jostle by about 0.14 per hour but drift by only about 0.01 per hour, and C and A relax in $1/\mu=5$ h, so the fields are replaced by their steady states around the present positions. The level and gradient that cell $i$ senses are then sums over cells,

$$L_i=q_L\sum_{j}G_L(d_{ij}),\qquad \nabla L_i=q_L\sum_{j\ne i}\Gamma_L(d_{ij})\,\hat{\mathbf u}_{ij},$$

with $\hat{\mathbf u}_{ij}$ the unit vector from $i$ to $j$, the sum running over the cells that make the ligand, and $G_L(0)$ the level a cell senses from its own release. For point cells in a continuous medium that release once per hour,

$$G_L(d)=\frac{\phi}{2\pi D}K_0(d/\lambda),\qquad \Gamma_L(d)=\frac{\phi}{2\pi D\lambda}K_1(d/\lambda),\qquad \phi=\frac{\mu}{e^{\mu}-1}.$$

In the simulator a release is sensed only after one hour of transport, which spreads it over $\sqrt{2D\cdot1\,\mathrm h}=0.63$ for C and D and 0.2 for A. The kernels computed on the simulation grid (panel O, shown multiplied by $q$) are smooth within that distance and approach the continuum forms beyond it. The gradients of C and D are about half the continuum value at 0.63 and agree with it to within 5% from about 1.2 on, and that of A agrees to within about 15% beyond 0.5. $\Gamma_C$ rises as $1.07\,d$, peaks at 0.46 at $d=0.72$ and falls to 0.11 at $d=2$ and 0.03 at $d=3$. $\Gamma_D$ peaks at 0.68 at $d=0.78$ and is still 0.29 at $d=2$ and 0.15 at $d=3$. $\Gamma_A$ peaks at 11.7 at $d=0.24$ and falls to 0.03 at $d=2$. The own levels are $G_C(0)=0.68$, $G_D(0)=1.68$ and $G_A(0)=6.6$ per unit released.

Three consequences follow. The attractant of a group smaller than the smoothing length is a single bump, so each member senses a gradient that points at the group's center and grows with its distance from the center. Avoidance of A acts between neighbors only. D reaches across the sheet, so a mauve group is sensed by every cyan cell.

Movement follows the simulator's contact rule. With overlap $o_{ij}=(2r-d_{ij})_+$ and $\kappa=0.3$ per hour,

$$\mathbf x_i'=\mathbf x_i+\mathbf v_i-\sum_{j:\,o_{ij}>0}\big[\kappa\,o_{ij}+(\mathbf v_i\cdot\hat{\mathbf u}_{ij})_+\big]\hat{\mathbf u}_{ij}.$$

A cell is pushed out of an overlap and cannot drive itself into one. It can step into a neighbor only across an open gap.

The reduced model is 32 particles that start at random in the central 8 × 8 region, as in the task, sense through these kernels, follow the symbolic rule and move by the contact rule. It has no fitted parameter.

## Sorting, packing, merger and stand-off

**Sorting.** A lone cell senses its own release at the level $L_1=q_LG_L(0)$, which is 0.54 for cyan and 1.34 for mauve cells, so its gain is $G_1=k/(1+L_1/L_0)=3.8$ and 3.9. From the mixed state the rule is linear in the gradients, and a density wave of one type with wavenumber $p$ grows at the rate

$$\omega(p)=v_{\max}\,\chi\,G_1\,n_0\,p^2\left[\frac{q_L}{\mu_L+D_Lp^2}-\frac{a\,q_A}{\mu_A+D_Ap^2}\right],\qquad \chi=\tfrac12\big(\operatorname{sech}^2h_y+\operatorname{sech}^2h_x\big),$$

with $n_0=0.16$ cells of each type per unit area and $\chi$ the slope of the speed cap at the heading (0.78 for cyan, 0.90 for mauve cells). The bracket is positive at every $p$, so like cells collect at every scale and no group size is selected. With the fields at steady state, as the particle form takes them, the fastest wave has wavelength 1.6 for cyan cells ($\omega=0.31$ per hour) and 3.1 for mauve cells ($\omega=0.45$ per hour). Neighbors therefore pair within a few hours. As a cell gains neighbors its gain falls sixfold, from 3.8 to about 0.65, so the rest of the time course is the slow merger of groups. The particles bring the mean distance between like cells from 3.69 to 1.91 at 48 h and 1.16 at 255 h. The neural tissue gives 3.68, 2.32 and 1.11 and the symbolic tissue 3.68, 2.48 and 1.29 (panel P). The distance falls halfway after 26 h in the particles, 45 h in the neural tissue and 48 h in the symbolic tissue. The particles are faster early because their fields are already at steady state, whereas D takes $1/\mu_D=50$ h to build.

**Packing.** In a group every cell is commanded toward the center. The contact rule is homogeneous of degree one in the commands and the overlaps: multiplying every command and every overlap by the same factor multiplies every displacement by that factor. While the pattern of touching neighbors is unchanged, the overlaps therefore scale with the commanded speed, and the distance $a_{\mathrm{nn}}$ from a cell to its nearest like cell obeys

$$a_{\mathrm{nn}}=2r-\tau\,w,\qquad w=\big\langle|\mathbf v|\big\rangle .$$

$\tau$ is the overlap of nearest neighbors per unit of commanded speed, a time. It is a property of the contact rule. A packed group whose cells are commanded toward its center at a fixed speed gives $\tau=0.83$ h for 16 cells and 0.66 h for 8. Contact enters through the command. With the mean state of a cell in a group of the particle model ($S=3.1$ and 3.2, $L=4.6$ and 15.6, $|\nabla L|=2.4$ and 4.1 for cyan and mauve cells, and a mean gain over those cells of $G=0.65$ and 0.63) and the heading and both avoidances neglected,

$$w(c)\simeq v_{\max}\tanh\!\big[G(cS,L)\,|\nabla L|\big]$$

for contact multiplied by $c$. This gives $w=0.21$, 0.20, 0.17 and 0.12 per hour at $c=0$, 1, 2 and 4. The particles, which keep every term, give 0.25, 0.21, 0.18 and 0.14. More contact lowers the gain, takes the command out of saturation and widens the group. The particles predict a spacing of 0.319, 0.331, 0.346, 0.366 and 0.396 at $c=0$, 0.5, 1, 2 and 4. The symbolic tissue gives 0.323, 0.336, 0.352, 0.371 and 0.400 and the neural tissue 0.339, 0.342, 0.357, 0.380 and 0.411 (panel Q, contact multiplied from hour 48 in 24 worlds). The neural tissue flattens below $c=0.5$, as its response to contact does at low contact (panel D). Across the six factors the ratio $(2r-a_{\mathrm{nn}})/w$ is 0.76 to 0.78 h in the neural tissue, 0.70 to 0.75 h in the symbolic tissue and 0.71 to 0.76 h in the particles (panel R).

**Merger.** At hour 48 the two largest groups of each type are identified, and the share of their cross-group cell pairs that later lie in one group is measured over hours 128 to 255. Contact divides the response to every gradient, including the attractant of a distant group. Read out on recorded states, the response of a cell to an extra own gradient of 0.3 falls from 0.061 to 0.030 per unit gradient as contact is multiplied by 0 to 4 (symbolic 0.062 to 0.033). More contact should therefore keep groups apart. In the particles, multiplying contact by 0.5, 2 and 4 changes the joined share by −0.1, −6.2 and −6.4 points. The symbolic tissue gives +9.4 [0.7, 18.1], −2.7 [−13.5, 8.0] and −8.8 [−20.2, 2.5] points. The neural tissue gives +2.1 [−4.4, 8.6], −4.8 [−9.9, 0.2] and −22.3 [−36.0, −8.7] points (panel S). The 64 archived worlds give +4.8 [2.0, 7.5] and −6.8 [−11.7, −1.8] points for the neural tissue at halved and doubled contact. All three join less at doubled and fourfold contact. At halved contact both tissues join more and the particles do not change. The neural tissue loses more at fourfold contact than the rule predicts.

Avoidance of A contributes little. Particles without it after hour 48 join 8.3 points [0.9, 15.6] fewer pairs. The neural tissue loses 7 points [−2, 16] and the symbolic tissue 2 points [−4, 8].

**Stand-off.** D from the mauve group reaches every cyan cell. Within a cyan group the gradients of C point at the center and cancel in the mean, and the commands are placed symmetrically about the shift that the D gradient and the heading add along $x$. The group therefore stops where the two cancel,

$$G\,b\,|\partial_xD|=|h_x|,\qquad |\partial_xD|=\frac{0.67}{0.65\times0.95}=1.09 .$$

The cyan heading points toward $-x$, so the group runs that way around the periodic sheet until it meets the D gradient of the mauve group, and settles on the $+x$ side of it. The mean horizontal D gradient at the cyan cells of the particle model is 1.12. For 16 mauve cells at one point and a cyan group level with them, the gradient computed on the periodic grid equals 1.09 at a horizontal distance of 3.65. An offset in $y$ lowers the horizontal gradient at a given distance and brings the group closer. The median horizontal offset of the cyan center from the mauve center over hours 128 to 255 is 3.3 in the particles, 3.3 in the neural tissue and 3.0 in the symbolic tissue, and it is positive in all 24 worlds of both tissues (panel T). The offset lies within 1 of 3.65 in 92% of neural worlds, 75% of symbolic worlds and 81% of particle runs.

Three interventions test the balance. Without avoidance of D the offset scatters over the sheet (mean 0.0 in the particles, the neural tissue and the symbolic tissue), and the like share of neighbors falls by 4.3, 4.1 and 4.0 points. Without the headings the particles move to the far side of the sheet and the distance to the nearest unlike cell rises by 1.06. It rises by 0.89 in the symbolic tissue and by 0.23 in the neural tissue. More contact lowers $G$, so a larger D gradient is needed and the group stops closer: the mean offset is 3.0, 2.3 and 1.6 in the particles at $c=1$, 2 and 4, and falls by 0.30 and 0.93 in the neural tissue and by 0.25 and 1.23 in the symbolic tissue.

## Limits of the reduction

The reduction freezes the fields at their steady states. D relaxes in 50 h, slower than aggregation, so the particles converge too fast in the first two days, and a moving cell's own trail is ignored. The packing time $\tau$ is computed numerically. It depends on group size and on how the command varies across the group. The closed forms for $w(c)$ and for the stand-off neglect the other terms of the rule and the extent of the groups.

The rule departs from the neural policy in five ways. First, the symbolic tissue performs the task less well. Its score is 0.607 against 0.643 (paired difference −0.037 [−0.069, −0.005], 24 worlds), its like groups merge less completely (late like-pair distance 1.43 against 1.24, joined pairs 65% against 77%) and its like share of neighbors is 97.2% against 98.4%. No response of the cell that was probed accounts for this. Second, the neural heading is not constant. Its argument along $x$ for cyan cells grows from −0.42 in hours 1 to 3 to −0.92 after hour 48, and before any signal the command points elsewhere, $(0.137,-0.080)$. It reads the level of the own attractant: hiding that level from neural movement scatters the stand-off and raises the distance to the nearest unlike cell by 0.96, against 0.20 in the symbolic tissue. Without headings the neural cyan group settles 2.7 to the $-x$ side of the mauve group, which the rule does not reproduce. Third, the additive divisor is an approximation. With contact set to zero at the recorded level the neural steering is 0.212 per hour and the symbolic steering 0.249 (panel D). Fourth, the release of attractant by the neural policy falls during the episode, and each neural type releases a little of the other type's attractant. Fifth, neural mauve cells turn weakly from C. Hiding C from their movement changes the score by +0.015 [−0.003, 0.033], so the rule omits it.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Like-pair distance at 48 h | 1.91 | 2.48 | 2.32 |
| Like-pair distance, hours 128–255 | 1.26 | 1.43 | 1.24 |
| Time to fall halfway (h) | 26 | 48 | 45 |
| Largest like group (% of type) | 93 | 88 | 92 |
| Spacing at real contact | 0.346 | 0.352 | 0.357 |
| Spacing at contact × 0.5 | 0.331 | 0.336 | 0.342 |
| Spacing at contact × 2 | 0.366 | 0.371 | 0.380 |
| Spacing at contact × 4 | 0.396 | 0.400 | 0.411 |
| Overlap per unit command, $\tau$ (h) | 0.83 (packed group of 16) | 0.70–0.75 | 0.76–0.78 |
| Joined pairs at contact × 2 (change, points) | −6.2 | −2.7 | −4.8 |
| Joined pairs at contact × 4 (change, points) | −6.4 | −8.8 | −22.3 |
| Joined pairs, A hidden (change, points) | −8.3 | −1.9 | −7.2 |
| Horizontal offset of cyan from mauve (median) | 3.3 (3.65 for level groups) | 3.0 | 3.3 |
| Like share of neighbors, D hidden from cyan (change, points) | −4.3 | −4.0 | −4.1 |
| Nearest unlike cell, headings removed (change) | +1.06 | +0.89 | +0.23 |
