# Stem proportioning

One to five stem cells must build about 48 cells of each of two terminal fates and hold them there, while terminal cells are lost at 0.5% per hour. The extracted mechanism is a lineage with three feedbacks that differ in range and in speed. Every cell secretes ligands B, C and D. B is short-range and raises the probability that a stem divides. D is long-range and lowers it. C is short-range, is cleared ten times faster than the other two, and also lowers it. As the tissue grows, B and C at a stem saturate, because only cells within about two lengths contribute, while D rises with every cell added anywhere. Division therefore stops at a definite tissue size. B and D follow the cell number with a lag of about a day and C within hours, so C is what lets the tissue respond quickly when cells are lost. The two fates are chosen by a fair coin, so their proportion is not regulated and an imbalance relaxes only by turnover. Panel letters refer to the task page of Fig. S_survey_mechanisms. The task configuration names the terminal cell types A and B. They are called fate 1 and fate 2 here, because letters name ligands.

## The cell

A stem senses the local levels $B$, $C$ and $D$ once per hour. The symbolic policy commands division with probability

$$b(B,C,D)=\sigma\!\left[\frac{4.4+0.235\,B-D-0.9\,C}{0.28+0.007\,B}\right],$$

with $\sigma$ the logistic function (interactions 1 to 3). Half of the stems divide when $D=4.4+0.235\,B-0.9\,C$, so one unit of B offsets 0.235 units of D and one unit of C counts as 0.9 units of D. The daughter of a division is a stem with probability

$$s(D)=0.05+\frac{0.75}{1+(D/2.6)^3}$$

(interaction 4), and otherwise takes fate 1 or fate 2 with probability $(1-s)/2$ each, whatever the stem senses (interaction 5). Stems never command death. Every cell synthesizes, degrades and exports B, C and D at fixed rates $p$, $\delta$ and $r$ that are interpolated between a low-D and a high-D set by the maturity $m=\min[\max((D-2)/10,0),1]$. A store reaches its steady state within about an hour ($\delta+r\approx1$ per hour), where the cell releases $q=p\,r/(r+\delta)$ per hour. The rule gives

| Release per cell per hour | $q_B$, $D\le2$ | $q_B$, $D\ge12$ | $q_C$, $D\le2$ | $q_C$, $D\ge12$ | $q_D$, $D\le2$ | $q_D$, $D\ge12$ |
|---|---:|---:|---:|---:|---:|---:|
| Stem | 0.397 | 0.421 | 0.307 | 0.248 | 0.303 | 0.278 |
| Fate 1 | 0.520 | 0.316 | 0.216 | 0.164 | 0.308 | 0.211 |
| Fate 2 | 0.382 | 0.325 | 0.275 | 0.250 | 0.191 | 0.158 |

so the supply of a terminal cell falls by a tenth to two fifths as D rises (interaction 6).

**Where the numbers come from.** The exchange rate 0.235 was measured in the audit's bath assay of the neural policy. The other division constants are a least-squares fit of $b$ to the division probability of the neural policy on 72,000 recorded stem states in which B, C and D were each replaced by the value of another recorded state (fit 4.38, 0.92, 0.275 and 0.007). The supply rates are the mean native commands of each cell type in hours 0 to 63 and 256 to 511 of 12 recorded worlds. An earlier version of the rule had no C and divided with probability $\sigma[(2.35+0.235B-D)/(0.50+0.006B)]$. It reproduced the measurements of the page except those that involve C and the recovery after a loss, which took 65 h. At the C of mature tissue (1.95) the present threshold is $2.6+0.235B$.

The neural policy shows all six interactions. Its division probability follows $b$ within 0.03 at every probed B, 0.05 at every probed D and 0.06 at every probed C (panels C to E). In the bath assay of the audit, the D level at which half the stems divide is 3.10, 4.65, 8.19, 12.10 and 16.39 at imposed B of 0, 10, 25, 40 and 60. The rule, applied to recorded mature stems with the same B and D, gives 2.55, 4.91, 8.45, 11.97 and 16.66 (F). Adding 10 B at hour 160 raises the fraction of stems that command division from 0.53 to 0.99, adding 2.35 D lowers it to 0.00, and adding both leaves 0.52 (G; symbolic 0.70, 0.99, 0.03, 0.68). Hiding B from the division command leaves 21 terminal cells, hiding D gives 143, one below the capacity, and hiding C gives 127 (H; symbolic 17, 143 and 117). When half of the terminal cells are removed, the neural tissue regains half of the loss in 39 h. If the division command reads $C=2$ from the hour of the loss, it needs 59 h (I; symbolic 53 and 72 h). The probability of a stem daughter falls from 0.71 at $D=0$ to 0.14 at $D=6$ in founding stems, against 0.80 and 0.11 in the rule (J), and holding the D read by the daughter choice at 13 leaves 6.1 stems at 64 h instead of 12 (K; symbolic 4.3). The probability of fate 1 among terminal daughters stays between 0.495 and 0.501 while fate 1 exceeds fate 2 by −15 to +20 cells (L). The mean supply of a terminal cell falls from 0.47 to 0.26 for B, from 0.25 to 0.19 for C and from 0.24 to 0.16 for D as sensed D rises from 0 to 20 (M; rule 0.45 to 0.32, 0.25 to 0.21 and 0.25 to 0.18). Stopping D release by terminal cells drives the tissue to capacity, and stopping C release by all cells gives 127 cells (N; symbolic 117).

The neural policy also has responses that the rule omits. It reads two more fast inhibitors of division, the contact with neighbors and a fourth ligand that stays within a third of a length of its source. Hiding that ligand from division adds 16 cells and hiding contact adds 1 (6 worlds). Holding either alone after a loss does not slow recovery, and holding both together with C lengthens it to 79 h. Its stem-daughter probability depends on B (0.61 at $B=0$ and 0.47 at $B=60$ in founding stems). Its supply rises with sensed B: a stem releases 0.09 B per hour at $B=0$ and 0.41 at $B=30$, and a fate-1 cell 0.14 and 0.33. With B release by terminal cells stopped, the neural tissue holds 57 cells and the symbolic tissue 35.

## The medium

Released ligand diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, on a periodic square of side $L=10$. The coefficients are

| Ligand | $D_c$ (length² per hour) | $\mu_c$ (per hour) | Range $\sqrt{D_c/\mu_c}$ | Lifetime $1/\mu_c$ (h) |
|---|---:|---:|---:|---:|
| B | 0.02 | 0.02 | 1.0 | 50 |
| C | 0.2 | 0.2 | 1.0 | 5 |
| D | 0.2 | 0.02 | 3.2 | 50 |

against a cell diameter of 0.5. A cell that releases $q$ per hour is sensed at distance $r$ at the steady level $q\,G(r)$, where in the plane

$$G(r)\simeq\frac{1}{2\pi D_c}\,K_0\!\left(\frac{r}{\lambda}\right),\qquad \frac{1}{L^2}\int G\,d^2r=\frac{e^{-\mu_c}}{L^2\,(1-e^{-\mu_c})},$$

which is 0.495 for B and D and 0.045 for C. The model uses the kernel computed on the simulation grid, with hourly release, the deposition and sensing stencils and the periodic images:

| Level per unit release | Own cell | Touching ($r=0.5$) | $r=1$ | $r=2$ | $r=5$ |
|---|---:|---:|---:|---:|---:|
| $G_B$ | 15.3 | 7.4 | 3.4 | 0.9 | 0.04 |
| $G_C$ | 0.68 | 0.56 | 0.33 | 0.09 | 0.004 |
| $G_D$ | 1.68 | 1.50 | 1.17 | 0.72 | 0.36 |

A touching neighbor contributes 15 times the well-stirred share of B, 12 times that of C and 3 times that of D: B and C report the neighborhood and D the whole tissue. The level at stem $i$ is the sum over all cells,

$$B_i=\sum_j q_{B,j}\,G_B(r_{ij}),\qquad C_i=\sum_j q_{C,j}\,G_C(r_{ij}),\qquad D_i=\sum_j q_{D,j}\,G_D(r_{ij}).$$

Applied to 12 recorded native worlds of the neural policy, with each cell's $q$ taken from its recorded rates, these sums reproduce the mean level sensed by mature stems within 1% for the three ligands and explain 83% (B), 83% (C) and 75% (D) of its variance among stems. A level follows its sources at the rate $\mu_c$. Resolving the same kernels in time, half of the steady level at a stem has arrived 25 h (B), 3 h (C) or 27 h (D) after the sources appear, and 90% after 94, 10 and 106 h. The model applies these lag weights $w(\tau)$ to the history of the sources.

## The tissue

**Lineage.** At most 12 stems exist. A stem that divides waits 12 h and then succeeds in an hour with probability $b$ if a slot is free for the daughter. Once the stem pool is full a stem daughter finds no slot, the clock is not reset, and the stem tries again, so a terminal daughter appears with probability $b(1-s)$ per eligible hour. With $T$ terminal cells and loss rate $\delta_T=0.005$ per hour,

$$\frac{dT}{dt}=J-\delta_T\,T,\qquad J=\sum_{i=1}^{12}\frac{1}{12+1/[\,b_i\,(1-s_i)\,]},$$

and $J$ cannot exceed $12/13=0.92$ cells per hour.

**Geometry.** The sums over neighbors depend on where cells sit, which is set by mechanics (a daughter is placed next to its parent and cells only repel) and not by the policy. The model replaces them by the kernel summed over the other cells of a tissue of $N$ cells, seen from a stem,

$$\Phi_B(N)=a_B\big(1-e^{-(N-1)/n_B}\big),\qquad \Phi_X(N)=g_X\,(N-1)+a_X\big(1-e^{-(N-1)/n_X}\big)\quad (X=C,D),$$

with $a_B=105$, $n_B=37$, $g_C=0.045$, $a_C=4.2$, $n_C=16$, $g_D=0.495$, $a_D=11.2$ and $n_D=21.9$. $\Phi_B$ saturates because cells beyond a few lengths add almost nothing. $\Phi_C$ nearly saturates for the same reason, since its well-stirred share is small. $\Phi_D$ keeps a term proportional to $N$ because every cell adds the well-stirred share. Stems differ in how deep they sit in a colony: $\Phi_B$ varies among stems with a coefficient of variation of 0.24, a stem keeps its place (correlation 0.86 over 96 h), and its C and D sums deviate by 0.98 and 0.34 times as much. A colony keeps its footprint when cells are lost, so after a loss the curves are evaluated at the largest $N$ reached and multiplied by the fraction of cells that remain. These numbers and two rules are calibrated on cell positions in the 12 recorded native worlds (root-mean-square residual 15 for $\Phi_B$, 1.4 for $\Phi_C$ and 4.3 for $\Phi_D$ across worlds and hours). No count, level or response of either policy enters the calibration. The levels at stem $i$ are then

$$X_i=q_{X}^{S}\,G_X(0)+(1+\beta_X\eta_i)\,\bar q_X\,\Phi_X,\qquad \beta_B=1,\ \beta_C=0.98,\ \beta_D=0.34,$$

with $q^S$ the release of a stem, $\bar q$ the mean release of the other cells, $\eta_i$ the place of the stem, and the lag weights applied to the second term. A stem reads $0.42\times15.3=6.5$ units of its own B and 0.17 units of its own C.

## The set point and its shifts

**Balance.** At steady state output equals loss, $J(T^*)=\delta_T T^*$. Holding 96 cells needs 0.48 daughters per hour, that is $b(1-s)=0.077$ per eligible hour, so stems sit on the inhibited side of the half-division line. With the geometry curves the balance is at $T^*=98$, where the mean stem reads $B=39.4$, $C=2.1$ and $D=13.0$ and the mean division probability is 0.12. The stochastic model, with lagging levels and footprints, holds 92 terminal cells over hours 384 to 511 (neural 95, symbolic 92, 12 worlds; 95 and 92 in 24 worlds). The simulated stems read $B=34.8$, $C=1.81$, $D=12.1$ (neural) and 33.6, 1.75, 12.1 (symbolic), and command division with probability 0.09 and 0.10.

The range of B is essential. If all ligands were well stirred, each added cell would add $0.235\,q_B\times0.495=0.037$ to the promoting term, $q_D\times0.495=0.091$ to D and $0.9\,q_C\times0.045=0.008$ through C, and the same model settles at 63 cells. Locality multiplies the B that a stem receives from its colony about twofold at the set point (39 against 18) and lets it rise early, when few cells exist. Panel O shows the two sides of the division rule against tissue size. The local drive $4.4+0.235B-0.9C$ levels off near 11.8, because B and C both saturate, while D rises by 0.09 per cell. The tissue settles where D exceeds the local drive by about 1.3.

**Shift with the gain of an input.** Multiply the D read by the division command by $\gamma_D$, the B by $\gamma_B$ or the C by $\gamma_C$. The drive becomes $4.4+0.235\,\gamma_BB-\gamma_DD-0.9\,\gamma_CC$, and to first order

$$\frac{dT^*}{d\gamma_D}\simeq-\frac{D^*}{\kappa},\qquad\frac{dT^*}{d\gamma_B}\simeq\frac{0.235\,B^*}{\kappa},\qquad\frac{dT^*}{d\gamma_C}\simeq-\frac{0.9\,C^*}{\kappa},\qquad\kappa=\frac{d}{dT}\big(D+0.9\,C-0.235\,B\big)\approx0.09\ \text{per cell},$$

about $-15$, $+10$ and $-2$ cells per 10% of gain. The stochastic model gives 107 and 79 cells at $\gamma_D=0.9$ and 1.1 (neural 117 and 79, symbolic 113 and 76), 64 and 43 at 1.25 and 1.5 (neural 59 and 37, symbolic 58 and 38), and 82 and 102 at $\gamma_B=0.9$ and 1.1 (neural 82 and 110, symbolic 80 and 104), 43 at $\gamma_B=0.5$ (41 and 43) and 116 at 1.25 (130 and 124) (panel Q). For C it gives 111, 101 and 83 cells at $\gamma_C=0$, 0.5 and 1.5 (neural 127, 110 and 82, symbolic 117, 104 and 81). The model predicts the direction and curvature of every branch, and for gains within 10% of native its shifts are a fifth to a third smaller than those of the simulated tissues. The cause is visible in panel O. In mature neural tissues B at stems still rises by 0.12 per cell between 79 and 117 cells, where the calibrated curve, measured on growing colonies, rises by 0.03, and D rises by 0.07 per cell against 0.09. The simulated $\kappa$ is therefore near 0.05 and the set point more sensitive.

**Approach.** While D is low, $s\approx0.8$ and $b\approx1$, so the stem pool grows 1.8-fold every 13 h and is full by hour 64 (model 11.7 stems, neural 12.0, symbolic 11.8). The pool then delivers up to 0.92 terminal cells per hour. The model holds 26, 68 and 97 terminal cells at 64, 128 and 192 h (neural 24, 68, 93; symbolic 25, 67, 95; panel P). Because B and D lag their sources by about a day, growth overshoots: the model peaks at 103 cells, the symbolic tissue at 103 and the neural tissue at 99. With levels that follow their sources at once the model peaks at 96.

**Recovery.** Removing half of the terminal cells at hour 256 halves the sources. B and D then decay toward their new levels over days, and their changes oppose each other in the drive. C follows within hours. In the 16 h after the loss the neural stems read $C=1.46$ in place of 2.09, $D=11.8$ in place of 12.9 and $B=36.8$ in place of 39.6. The drive $0.235B-D-0.9C$ rises by 1.0 D units, of which C gives 0.56, and the fraction of stems that command division rises from 0.08 to 0.53. The symbolic stems read 1.44, 11.7 and 35.5 and their commands rise from 0.13 to 0.40. The model reads 1.50, 11.9 and 35.9, with commands from 0.13 to 0.34. The model regains half of the loss in 57 h, the symbolic tissue in 53 h and the neural tissue in 39 h, where the fastest recovery the lineage allows, with every ready stem dividing (0.92 per hour) and losses continuing, takes about 38 h. The neural tissue therefore recovers at close to the maximum rate. After 96 h the model holds 87 cells, the symbolic tissue 89 and the neural tissue 93 (panel R). With the C reading held at 2 the three need 78, 72 and 59 h (panel I): the fast inhibitor shortens recovery by about 20 h in each. The remaining 14 h between the neural and symbolic tissues is one of the larger disagreements on the page.

**Fate proportion.** Terminal daughters are marked independently with probability one half, so the difference between the two fates is a sum of independent signs over the living cells: its variance equals $T$ and its root-mean-square is $\sqrt{96}=9.8$ cells (model 9.6; neural 8.3 and symbolic 8.3 over hours 256 to 511 of 24 worlds). Nothing senses the difference, so an imposed gap $I_0$ decays only as the marked cells die, $I(t)=I_0e^{-\delta_T t}$, with a half-life of 139 h. Worlds that lost 24 cells of one fate or of the other start 48 cells apart, and are 25 and 16 cells apart after 120 and 240 h (neural; symbolic 25 and 15; predicted 26 and 15; panel S).

**A balanced ripple.** Add $10\,[1+\cos kx]$ of B and $2.35\,[1+\cos kx]$ of D with $k=4\pi/L$. The two cancel in the drive at every position. Each cosine then decays at $\mu+D_ck^2$, that is 0.05 per hour for B and 0.34 per hour for D, so after $t$ hours a stem at phase $kx$ has gained

$$\Delta(0.235B-D)=2.35\,e^{-\mu t}\big[e^{-D_Bk^2t}-e^{-D_Dk^2t}\big]\cos kx .$$

Averaged over crests ($\cos kx>0.5$) this peaks at 1.2 D units after 7 h. Applying the division rule to the native readings of the same stems plus the remaining ripples predicts a change in the dividing fraction of $+0.31$ at crests and $-0.32$ at troughs between 8 and 11 h, decaying over two days. The symbolic tissue gives $+0.29$ and $-0.33$ and the neural tissue $+0.41$ and $-0.23$ (panel T). The neural response is larger at crests and smaller at troughs than the rule predicts.

## Limits of the reduction

The reduction describes where cells sit by three curves measured on growing native colonies. Mature tissue is looser: at 96 cells the curves give $B=39.3$, $C=2.07$ and $D=12.9$, and the simulated stems read 5 units less B, 0.3 less C and 0.8 less D. The rule omits contact and the fourth ligand, which act with C as fast inhibitors in the neural policy, and its response to C is shallower within a cell (a logit slope of 1.6 per unit against 2.3). These are the likely reasons why the neural tissue still recovers faster and gains more cells when C is hidden (127 against 117; model 111). The rule also omits the B dependence of renewal and of supply in the neural policy, which is the likely reason why the neural tissue holds more cells when B is scarce (21 against 17 with B hidden from division, 57 against 35 without B from terminal cells; model 13 and 36). During growth the symbolic stems divide more readily than the neural stems (0.70 against 0.53 of them command division at hour 160). The model treats the levels at a stem through one set of lag weights per ligand and does not resolve the field within a colony.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Terminal cells, hours 384–511 | 92 | 92 | 95 |
| The same with all ligands well stirred | 63 | | |
| Peak during growth (cells) | 103 | 103 | 99 |
| Stems at 64 h | 11.7 | 11.8 | 12.0 |
| Stems at 64 h, daughter choice reads D = 13 | 4.3 | 4.3 | 6.1 |
| Terminal cells, D reading × 0.9, × 1.1 | 107, 79 | 113, 76 | 117, 79 |
| Terminal cells, B reading × 0.9, × 1.1 | 82, 102 | 80, 104 | 82, 110 |
| Terminal cells, C reading × 0.5, × 1.5 | 101, 83 | 104, 81 | 110, 82 |
| Terminal cells, B hidden from division | 13 | 17 | 21 |
| Terminal cells, C hidden from division | 111 | 117 | 127 |
| Terminal cells, no B from terminal cells | 36 | 35 | 57 |
| Terminal cells, no D from terminal cells | 141 | 141 | 142 |
| Terminal cells, no C from any cell | 111 | 117 | 127 |
| Time to regain half of a 50% loss (h) | 57 | 53 | 39 |
| The same with the C read by division held at 2 (h) | 78 | 72 | 59 |
| Root-mean-square fate difference (cells) | 9.6 | 8.3 | 8.3 |
| Fate gap 120 h after a 48-cell gap (cells) | 26 | 25 | 25 |
| Change in dividing fraction at ripple crests, 8–11 h | +0.31 | +0.29 | +0.41 |
