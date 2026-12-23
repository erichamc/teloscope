# Group sizing

About 40 motile cells in a periodic square of side 10 are rewarded when each has six cells, itself included, within 0.83 and no others within 1.67. The extracted mechanism is recruitment that limits itself. Every cell releases three attractants: A, which reaches only the cells it touches, C, which stays within its group, and D, which spreads across the tissue. Cells climb all three gradients. The levels of C and D close a gate on the release of C and D, so a cell in a crowd releases less, and the levels of both ligands settle near the gate threshold whatever the release strength. The pull of a group then grows more slowly than the group. Recruitment is restrained but not stopped: in both policies and in the reduced model, neighborhoods grow past six. The symbolic policy is an earlier rule with its motor refitted to the trained policy and ligand A added. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the local levels of A, C and D and their gradients once per hour. The symbolic policy combines the levels of C and D into one crowding variable and a gate,

$$z=\frac12\Big(\frac{C}{1.1}+\frac{D}{2}\Big),\qquad h=\frac{1}{1+(z/0.95)^4}.$$

The gate sets synthesis $p$, store turnover $k$ and export $r$ of C and D (per hour),

$$p_C=0.07+0.90h,\quad k_C=0.52-0.38h,\quad r_C=0.03+0.82h,$$

$$p_D=0.02+0.83h^{1.25},\quad k_D=0.68-0.43h,\quad r_D=0.015+0.69h^{1.5}.$$

A store with constant commands settles at $p/(k+r)$ and then releases

$$q=\frac{p\,r}{k+r}$$

per hour (interactions 1 and 3). An open gate ($h=1$) gives $q_C=0.83$ and $q_D=0.63$, a half-open gate gives 0.30 and 0.13, and a closed gate gives less than 0.004. A is released with constant commands $p_A=0.25$, $k_A=0.53$, $r_A=0.29$, so $q_A=0.088$ per hour. The motor command is

$$\mathbf v=0.2\,G\,\frac{\mathbf u}{0.4+|\mathbf u|},\qquad \mathbf u=\nabla D+\nabla C+0.1\,\nabla A,\qquad G=\frac{1}{1+(z/1.3)^4},$$

with each component clipped at 0.146 length per hour. Cells climb the summed gradient (interaction 2) with a speed that is half-maximal at $|\mathbf u|=0.4$ per length, and slow as $C$ and $D$ rise (interaction 4). The rule has no random motion.

**How the motor was set.** The velocity command of the neural policy has a part with fixed directions: with all directional inputs at zero it commands a drift along fixed axes, 0.06 length per hour on average over recorded states, at a speed that depends on the sensed levels, and its response to some gradients is rotated. Averaging the command over the eight symmetries of the square (rotate or reflect the directional inputs, apply the inverse to the command) removes that part. In closed loop the averaged motor leaves the tissue unchanged: 10.4 cells within 1.67 against 10.2 (difference 0.2 [−0.8, 1.2], 12 worlds). The averaged command is therefore the motor that the rule describes. The neural policy also makes two surface ligands and reads contact, and the rule makes none, so a cell of the rule always reads zero contact. The five motor constants were fitted by least squares to the averaged neural command with zero contact on 3,000 recorded cell states. The fit gives weights 0.11 for $\nabla A$ and 0.95 for $\nabla C$ relative to $\nabla D$, top speed 0.195, half-saturation 0.42 and brake threshold 1.30 ($R^2=0.972$). The rule uses the rounded values above ($R^2=0.970$, 0.934 without the A term). No constant was set from a tissue or from the task score.

**How the neural policy compares.** For a free cell the neural climbing speed is 0.029 length per hour at a D gradient of 0.1 and 0.101 at 0.8, and the rule gives 0.030 and 0.098 (panel D). The C gradient gives the same curve in both (panel E). Up an A gradient of 1 the neural speed is 0.031 and the rule's 0.030. Above a gradient of 2 the neural response levels off at 0.042, and the rule's continues to 0.063 at 3 (panel F). At a D gradient of 0.3 the neural speed is 0.062, 0.085, 0.067 and 0.020 for sensed C of 0, 0.6, 1.1 and 2.4, and the rule gives 0.084, 0.075, 0.062 and 0.026 (panel K): the neural climb peaks near C = 0.6 and the rule's falls throughout. The chemistry agrees. The steady release of D against sensed C stays within 0.03 of the rule over the probed range, and the release of C against sensed D within 0.11 (panels H, I). The neural release of A is 0.07 to 0.11 per hour over the probed levels of A, C and D.

Three responses of the neural policy are not in the rule. A cell that touches others climbs at about half the speed of a free cell (0.037 against 0.069 at a D gradient of 0.3) and moves away from its contacts. Raising sensed A from 0 to 3 lowers its release of C from 0.37 to 0.15 and of D from 0.14 to 0.05. Its climb is fastest near A = 1.4 (0.077 at a D gradient of 0.3) and slower at A = 0 (0.046) and A = 3 (0.049). In closed loop none of the three changes the neighborhood by more than about 1.5 cells: hiding contact from the motor changes it by +1.1 [0.1, 2.0] cells (−0.2 [−0.9, 0.5] with the averaged motor), holding the A level read by release at 1.1 by +0.3 [0.0, 0.6], and holding the A level read by the motor by +1.5 [0.6, 2.4] (+0.2 [0.0, 0.4] with the averaged motor).

**Closed-loop cuts.** Stopping all release leaves cells scattered in both policies (4.5 and 4.5 cells within 1.67, against 10.2 and 11.3 intact; panel C). Stopping C and D alone scatters the symbolic tissue (5.0) but not the neural one (9.2, and 7.1 with the averaged motor). Stopping A release adds 4.2 [2.7, 5.8] cells to the neural neighborhood. That effect needs the fixed-direction part of the neural motor: with the averaged motor it is 0.4 [0.0, 0.7], and in the rule 0.4 [−0.2, 1.0]. Hiding the A gradient from the motor adds 2.1 [1.2, 2.9] cells in the neural policy, 1.0 [−0.3, 2.1] with the averaged motor and 0.5 [−0.1, 1.2] in the rule. Hiding both the C and the D gradient lowers the count to 6.9 and 4.9, while hiding either one changes it by less than one cell in the neural policy and by 0.6 and 1.9 cells in the rule (panel G). Holding the levels read by the release commands at $C=1.1$ and $D=2$ adds 2.9 [1.8, 4.1] cells in the neural policy and 2.0 [0.7, 3.2] in the rule (panel J). Holding the levels read by the motor adds 0.4 and 0.2, within the spread of worlds (panel L).

## The medium

A diffuses at 0.02 length² per hour and C and D at $D_c=0.2$. A and C decay at $\mu=0.2$ and D at $\mu_D=0.02$ per hour, so the ranges $\lambda=\sqrt{D_c/\mu}$ are 0.32, 1.0 and 3.2 against a cell diameter of 0.5 and a world of side $L=10$. A cell deposits its hourly release at its position, and the deposit is sensed after 1, 2, … whole hours of diffusion and decay. The level at displacement $\mathbf x$ from a cell that releases one unit per hour is therefore a sum of heat kernels on the periodic world,

$$K(\mathbf x)=\sum_{\tau\ge1}e^{-\mu\tau}\sum_{\mathbf m\in\mathbb Z^2}\frac{\exp\!\big(-|\mathbf x+L\mathbf m|^2/4D_c\tau\big)}{4\pi D_c\tau}=\frac{1}{L^2}\sum_{\mathbf k}\frac{f_{\mathbf k}}{1-f_{\mathbf k}}\,e^{i\mathbf k\cdot\mathbf x},\qquad f_{\mathbf k}=e^{-(D_c k^2+\mu)}.$$

In an unbounded medium the value at the releasing cell is $K(0)=-\ln(1-e^{-\mu})/4\pi D_c$, which is 0.68 for C and 6.8 for A. The range of A is two spacings of the simulator's lattice (64 points per side, spacing 0.16), so the reduced model takes $f_{\mathbf k}$ from the lattice Laplacian and includes the simulator's bilinear deposit and sensing stencils and its central-difference gradient, averaged over the position of the cell relative to the lattice. This changes $K_A$ by up to 7% within 1.0 of the source and $K_C$ and $K_D$ by less than 1%. Panel M shows the three kernels. $K_A=6.6,\ 1.96,\ 0.24,\ 0.008$ at distances 0, 0.45, 1 and 2: A reports the cell itself and the cells it touches. A lone cell senses $A=q_AK_A(0)=0.58$, and each neighbor at 0.45 adds 0.17. $K_C=0.68,\ 0.58,\ 0.33,\ 0.09,\ 0.03$ at distances 0, 0.45, 1, 2 and 3: C reports the cell's own group. $K_D=1.68,\ 1.53,\ 1.17,\ 0.72,\ 0.51$ at the same distances and never falls below 0.30 anywhere in the world, whose mean of $K_D$ is $1/[L^2(e^{\mu_D}-1)]=0.495$: D reports the whole tissue. The mean D field obeys the mass balance

$$\bar D'=\Big(\bar D+\frac{1}{L^2}\sum_j q_{D,j}\Big)e^{-\mu_D},\qquad \bar D_\infty=\frac{N\,\bar q_D}{L^2\,(e^{\mu_D}-1)}=19.8\,\bar q_D\ \text{ for } N=40.$$

With cells at positions $\mathbf x_i$, the fields they sense and the release rates fix each other,

$$C_i=\sum_j K_C(\mathbf x_i-\mathbf x_j)\,q_C(z_j),\qquad D_i=\sum_j K_D(\mathbf x_i-\mathbf x_j)\,q_D(z_j),\qquad z_j=\frac12\Big(\frac{C_j}{1.1}+\frac{D_j}{2}\Big),$$

and $A_i=q_A\sum_jK_A(\mathbf x_i-\mathbf x_j)$. The gradients follow from $\nabla K$. This is the reduced model: the symbolic rule with stores and fields in steady state around the cells' current positions. It has no free parameter. For cells held in compact groups of $N$ (hexagonal packing at spacing 0.45, all 40 cells in such groups), it gives the sensed levels and release of the symbolic policy to within 5%, and of the neural policy to within 25%, except for the A level of single cells, which is 34% too low:

| Cells per group | C, model | C, symbolic | C, neural | D release per cell, model | symbolic | neural | A, model | A, symbolic | A, neural |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.58 | 0.58 | 0.72 | 0.138 | 0.139 | 0.130 | 0.60 | 0.60 | 0.91 |
| 4 | 0.80 | 0.80 | 0.89 | 0.113 | 0.115 | 0.111 | 1.03 | 1.00 | 1.11 |
| 8 | 1.02 | 1.03 | 1.11 | 0.090 | 0.093 | 0.080 | 1.30 | 1.26 | 1.22 |
| 20 | 1.32 | 1.33 | 1.33 | 0.062 | 0.064 | 0.054 | 1.63 | 1.59 | 1.40 |

## Self-limited recruitment

**The fields sit at the gate threshold.** Release is a steep function of $z$, and the fields are proportional to release. The fixed point therefore lies where the gate is partly closed, $z\approx1$, for a wide range of release strengths. With the C and D export commands multiplied by a factor between 0.25 and 1.5, the model gives sensed D from 1.86 to 2.30. The symbolic tissue gives 1.88 to 2.33 and the neural tissue 1.76 to 2.12. If the release commands instead read $sC$ and $sD$, the gate input $sz$ is what settles, and the true D level scales nearly as $1/s$. C falls less than in proportion (1.58, 1.12 and 0.68 in the model at $s=0.5$, 1 and 2). For $s=0.5,\ 1,\ 2$ the model gives sensed D of 4.34, 2.19 and 1.11, the symbolic tissue 4.35, 2.22 and 1.11, and the neural tissue 4.04, 2.03 and 0.98 (panel P). The gate input moves only from 0.90 to 1.18 over this fourfold change.

**Release per cell falls as a group fills.** D is nearly uniform, so cells of all groups share one D level, and C distinguishes them: a cell in a larger group senses more C, has a higher $z$ and releases less. In the freely moving tissue the D release of a whole group, $Q_D(N)=N\,q_D$, rises from 0.28 for a lone cell to 0.71 at six cells and 0.96 at twelve in the model. The symbolic tissue gives 0.26, 0.71 and 1.03, and the neural tissue 0.30, 0.62 and 0.94 (panel N). Twelve cells release three to four times what one cell does.

**The pull of a group grows more slowly still.** A cell at distance $r$ from a group senses gradients $Q_X(N)\,|K_X'(r)|$. For four held groups of $N$ cells, the summed C and D gradient 2.0 from a group rises from 0.17 to 0.45 between $N=1$ and 10. The steering saturates and the brake $G$ falls as levels rise, so the model's inward speed rises only from 0.059 to 0.102 length per hour. The symbolic policy gives 0.060 to 0.104 and the neural policy, with its command averaged over the symmetries of the square, 0.068 to 0.108 (panel O). A group of ten pulls 1.7 times as hard as one cell. At 2.5 from a group of one to eight cells the three give 0.033 to 0.061, 0.034 to 0.062 and 0.033 to 0.060. Without the averaging the neural test cell also drifts along its fixed axes, which lowers the measured pull in the one direction tested to 0.027 to 0.077 at 2.0. Between two held groups whose centres are 2.0 apart, the mean velocity command of the members toward the other group falls with size in all three: 0.040, 0.037 and 0.035 for groups of 4, 6 and 8 in the model, 0.044, 0.040 and 0.037 in the symbolic policy, and 0.023, 0.017 and 0.016 in the neural policy, whose touching cells climb at half speed.

**Neighborhoods keep growing.** Letting the cells of the reduced model move gives a closed system in the positions alone,

$$\mathbf x_i(t+1)=\mathbf x_i(t)+\mathbf v\big(C_i,D_i,\nabla C_i,\nabla D_i,\nabla A_i\big)+\text{contact forces},$$

with the fields above, the mass balance for $\bar D$, and the simulator's soft repulsion between overlapping cells. Started from the same 12 worlds, it gives 6.0, 8.4, 10.1 and 12.5 cells within 1.67 at 8, 48, 128 and 224–255 h. The symbolic tissue gives 5.7, 8.0, 9.5 and 11.3, and the neural tissue 5.7, 8.1, 9.1 and 10.2 (panel Q). The count within 0.83 reaches 6.0, 5.6 and 5.8. No tissue stops at the target: cells have about six close neighbors, and groups continue to approach and merge. Because the fields are buffered, the model predicts that the neighborhood does not depend on release strength (11.8 to 12.6 for factors 0.25 to 1.5), as in the symbolic tissue (11.2 to 12.0) and the neural tissue (10.2 to 10.8, panel R). With the gate bypassed (release fixed at its value for $C=1.1$, $D=2$), the model gains 2.2 cells [1.1, 3.2], the symbolic tissue 2.0 [0.7, 3.2] and the neural tissue 2.9 [1.8, 4.1]. With A release stopped, which in the rule removes only the A gradient, the model changes by −0.1 [−1.0, 0.7] cells and the symbolic tissue by +0.4 [−0.2, 1.0].

## Limits of the reduction

The reduction treats stores and fields as settled within the hour. The store settles in one to two hours and C in five, but the first ten hours, when the gate closes for the first time, are not resolved. The model follows the symbolic tissue to within 0.9 cells until 128 h and overestimates its final neighborhood by 1.2 cells and the neural one by 2.3. The cause of the late excess was not identified.

The symbolic rule describes the neural motor after two reductions that leave the neural tissue unchanged: its command is averaged over the symmetries of the square, and contact is ignored. Two cuts of the unreduced neural policy therefore have no counterpart in the rule. Stopping A release adds 4.2 cells to the neural neighborhood through the fixed-direction drift, which sensed A holds in check, against 0.4 in the rule. And the neural policy still gathers without C and D (9.2 cells within 1.67, 7.1 with the averaged motor), where the rule's cells stay scattered (5.0). The rule's weak climb of the A gradient is not sufficient for that. The brake (interaction 4) is present in both policies, and bypassing it changes the neighborhood by less than one cell in either. Neither policy accomplishes the task as scored: the outer neighborhood holds 10 to 11 cells where the target is six.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Sensed D (224–255 h) | 2.19 | 2.22 | 2.03 |
| Sensed C | 1.12 | 1.08 | 1.11 |
| D release per cell (per h) | 0.082 | 0.085 | 0.082 |
| Sensed D with readings × 0.5, × 2 | 4.34, 1.11 | 4.35, 1.11 | 4.04, 0.98 |
| D release of a group of 1, 6, 12 cells (per h) | 0.28, 0.71, 0.96 | 0.26, 0.71, 1.03 | 0.30, 0.62, 0.94 |
| Inward speed 2.0 from a held group of 1, 10 cells (length/h) | 0.059, 0.102 | 0.060, 0.104 | 0.068, 0.108 (averaged motor) |
| Cells within 0.83 (224–255 h) | 6.0 | 5.6 | 5.8 |
| Cells within 1.67 at 48 h, 128 h | 8.4, 10.1 | 8.0, 9.5 | 8.1, 9.1 |
| Cells within 1.67 (224–255 h) | 12.5 | 11.3 | 10.2 |
| The same with release × 0.25 | 12.5 | 12.0 | 10.5 |
| Added cells within 1.67 with the gate bypassed | 2.2 | 2.0 | 2.9 |
