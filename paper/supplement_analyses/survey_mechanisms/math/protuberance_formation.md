# Rod growth

Sixteen cells must grow into one long, connected rod in a world that holds at most 128 cells and offers no directional cue. The trained policy fills the world with a round colony, removes about two thirds of it in a pulse of death near hour 138, and keeps the elongated remnant alive by continued death and division. The extracted mechanism has two parts. Two ligands of different range and lifetime decide when cells may die: broad, long-lived D accumulates with the colony and permits death, and short-lived C from neighbors opposes it. The gradients of the two most local ligands decide which cells die: a steep A gradient marks a cell whose neighbors lie on one side, a steep B gradient offsets it, and the turn from the A gradient to the B gradient separates cells that die from cells that divide. A cell divides where its A gradient points along a steep B gradient, and a high B level holds division back. Panel letters refer to the two sheets of the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses once per hour the levels $A,B,C,D$ of four ligands, the sizes $a,b,c,g$ of their gradients, every dot and cross product among those gradients and two contact vectors, and the total of its contacts. It sets production of the four ligands, proposes division and decides death. Write $\sigma$ for the logistic function, $\mathbf a=\nabla A$, $\mathbf b=\nabla B$, $\mathbf g=\nabla D$, $\mathbf u\times\mathbf v=u_xv_y-u_yv_x$, and $\varepsilon\in[0,1]$ for the size of the contact-weighted mean bearing to neighbors (contact imbalance, set to 1 for a cell without contact, for which $I=1$). The symbolic policy computes

$$m=\sigma\!\Big(\frac{B-8C-3}{2}\Big),\qquad q=\sigma\!\Big(\frac{D-3.8C-2}{0.75}\Big),\qquad G=\sigma\!\Big(\frac{D-10.5}{1.5}\Big),$$

$$L=b-7g+5,\qquad H=\mathbf a\times\mathbf b-2\,\mathbf b\times\mathbf g ,$$

$$F=0.65\,m\,q\;\sigma\!\Big(\frac{0.32H-0.75L}{0.8}\Big)\Big[0.08+0.92\,\sigma\!\Big(\frac{\varepsilon-0.5}{0.13}\Big)\Big]\Big[0.08+0.92\,\sigma\!\Big(\frac{a-3}{0.55}\Big)\Big],$$

$$S=0.46\,m\,q\;\sigma\!\Big(\frac{a-0.22\,b-2.05}{0.32}\Big),$$

$$p_{\rm die}=G\,\min(1,\;F+S+0.22\,I\,m),\qquad p_{\rm div}=\sigma\big(0.12\,\mathbf a\cdot\mathbf b-0.071\,\mathbf b\cdot\mathbf g+0.115\,b-0.103\,B-0.256\big).$$

Production commands are $0.54+0.15u$, $0.43-0.15u$, $0.50-0.09u$ for A, B and C with $u=\tanh(H/10)$, and $0.49+0.09\tanh(\hat{\mathbf c}\cdot\mathbf g-0.5)$ for D with $\hat{\mathbf c}$ the contact bearing, each multiplied by $f+(1-f)\,\sigma(2(B-2.3))$ with $f=(0.035,0.20,0.04,0.10)$. Release and loss of every store are 0.5 per hour. A division proposal takes effect once 21 h have passed since the cell last divided and a slot is free.

Seven interactions carry the rule. D permits death through $G$ and $q$ (interaction 1). C opposes death through $q$ and $m$ (2). A steep A gradient raises death through the last factor of $F$ and through $S$ (3). A steep B gradient offsets it: $S$ compares $a$ with $0.22\,b+2.05$, and $L$ grows with $b$ (4). The turn from $\mathbf a$ to $\mathbf b$ raises death through $H$ when it is positive (5). In the frame of the rollouts, where the vertical coordinate increases downward, a positive $\mathbf a\times\mathbf b$ is a clockwise turn. An A gradient along a steep B gradient raises division (6): $\mathbf a\cdot\mathbf b$ is the size of the B gradient times the component of the A gradient along it. A high B level lowers division (7). The division decision also falls where the D gradient points along the B gradient.

The five constants of $p_{\rm div}$ were fitted to the neural policy. Its division proposal is an exact probability, and a logistic function of $\mathbf a\cdot\mathbf b$, $\mathbf b\cdot\mathbf g$, $b$ and $B$ was fitted to it by maximum likelihood on 80,000 states: 20,000 recorded states from each of the neural tissue and the tissue of the previous symbolic rule (12 worlds, hours 24 to 255), and the same states with every level multiplied by a factor between 0.8 and 1.2, every gradient size by a factor between 0.7 and 1.4, and the B, C and D gradients turned by angles with a standard deviation of 40°. The logistic explains 88% of the deviance of the neural probability on the recorded states of either tissue and 70% and 63% on the perturbed states. The death decision and the production commands are those of the earlier extraction and were not refitted: the same procedure applied to death explains 13% of the deviance on recorded neural states with six terms, and a tissue that follows it loses the rod.

Each interaction was measured on the neural policy by replacing one sensed input on 6,000 recorded cell states and reading the exact probabilities of its two fate decisions (panels C–I), and by changing that input at one decision for a whole episode in 12 matched worlds (panels J–P).

| Interaction | Neural response | Symbolic response | Closed-loop cut, neural | Symbolic |
|---|---|---|---|---|
| 1. D permits death | death 0.14, 1.8, 39 and 93% per hour at $D=6,10,16,22$ | 0.02, 0.75, 2.9, 3.1% | D halved at death: 128 cells late against 59 | 128 against 36 |
| 2. C opposes death | 17% at $C=0.5$, 0.4% at $C=6$ | 4.0%, 0% | C halved at death: 34 cells at 128 h against 127 | 59 against 119 |
| 3. Steep A raises death | 1.2% at $a=1$, 17% at $a=7$ | 0.5%, 24% | links and edges exchange $a$: death 1.2 and 3.5% become 4.7 and 2.4% | not run |
| 4. Steep B offsets it | $b=4$: 16 to 51% over $a=0$ to 7. $b=16$: 1.0 to 18% | half-rise at $a=2.9$ and at $a=5.6$ | $b$ times 0.5, 1, 2 at death: 28, 59, 72 cells late | 46, 36, 112 |
| 5. Clockwise turn raises death | 0.7% at −105°, 62% at +90° | 0.8%, 5.5% | turn removed at death: aspect 1.36 against 1.89, 90 cells against 59 | 1.49 against 1.80, 67 cells against 36 |
| 6. A along a steep B permits division | proposal 0.5% at $a=0$, 73% at $a=7$. 8% at a turn of −135°, 63% at +30° | 5%, 69%. 6% at −135°, 53% at 0° | alignment removed at division: 0.51 births per hour against 1.36 | 0.42 against 1.10 |
| 7. B level opposes division | proposal 72% at $B=8$, 25% at $B=44$ | 63%, 23% | $B$ times 0.5, 1, 2 at division: colony full at 85, 96, 114 h | 69, 70, 86 h |

Shuffling the A gradient size among cells with equal neighbor counts at the death decision from hour 160 raised link deaths from 1.12 to 1.92% per hour in the neural tissue and from 1.89 to 2.80% in the symbolic tissue, and lowered the share of cells in the largest connected group from 92.9 to 87.3% and from 88.2 to 74.3% (panel Q, 24 worlds, hours 160 to 223). Shuffling the A level changed link deaths to 1.25% and left the symbolic tissue unchanged, since the rule does not read the A level.

The two policies agree in the sign of all seven responses and in the direction of all cuts. For division they also agree in size: over the seven sensed inputs with a neural range above 10 percentage points, the root-mean-square difference between the symbolic and neural proposals is 5 to 36% of the neural range. Three differences remain in division. The neural proposal peaks where the B gradient lies 30° clockwise of the A gradient, and the symbolic one where they are aligned. The neural proposal rises with the D level (36 to 60% over $D=4$ to 24) and falls with the C level (47 to 33% over $C=0.5$ to 6), and the rule reads neither. In the symbolic tissue the B level at division matters less than in the neural tissue (panel P), because nearly every cell that is free to divide already proposes.

For death the policies differ in size and in three further respects. The neural response to D does not level off, and its response to the turn is ten times larger. The neural policy lowers death as the B level rises (56% at $B=8$, 0.6% at $B=44$) and as the A level rises (18% at $A=0$, 0.9% at $A=8$). The symbolic rule raises death with the B level through $m$ and does not read the A level. The neural policy reads contact imbalance weakly (death 2.4 to 3.6% over $\varepsilon=0$ to 1, symbolic 0.9 to 2.6%). In both policies a steep D gradient raises death, as $L$ prescribes, and a D gradient along the B gradient lowers division (proposal 55 to 23% over $g=0$ to 5 in the neural policy, 53 to 20% in the symbolic). The B-level term of death, the contact gate, the D-gradient terms and the dependence of production on the turn are therefore not drawn in panel B.

## The medium

Each ligand obeys $\partial_tc=D_c\nabla^2c-\mu_cc$ plus the hourly deposits of the cells. The four ligands differ in range $\lambda=\sqrt{D_c/\mu_c}$ and lifetime $1/\mu_c$:

| Ligand | $D_c$ (length² per h) | $\mu_c$ (per h) | $\lambda$ (cell diameters) | Lifetime (h) |
|---|---:|---:|---:|---:|
| A | 0.02 | 0.2 | 0.63 | 5 |
| B | 0.02 | 0.02 | 2.0 | 50 |
| C | 0.2 | 0.2 | 2.0 | 5 |
| D | 0.2 | 0.02 | 6.3 | 50 |

A store with production $p$ and total loss $k=1$ per hour settles at $p$ and releases $q=p/2$ per hour, so the rule's nominal A release is $q_A=0.27$. A cell that releases $q$ every hour builds the steady field $q\,K(d)$, where $K(d)=\sum_{\tau\ge1}G_\tau(d)$ sums the hourly propagator of the simulation grid, read through the sensing stencil. For A, $K_A(0)=6.59$, $K_A(s)=1.92$ and $-K_A'(s)=7.55$ per length unit at the cell spacing $s=0.45$ (the median nearest-neighbor distance of the simulated colonies at 128 cells, 0.46 neural and 0.43 symbolic). The A that a cell reads falls 3.4-fold over one spacing, so A reports the nearest neighbors only. A cell therefore reads

$$A_i=\sum_jq_j\,K_A(d_{ij}),\qquad \nabla A_i=\sum_{j\ne i}q_j\,\big|K_A'(d_{ij})\big|\;\hat{\mathbf u}_{ij},$$

with $\hat{\mathbf u}_{ij}$ the unit vector toward neighbor $j$. A cell's own deposit adds to the level but not to the gradient, because the deposition and gradient stencils are antisymmetric about the cell. On a lattice of equal sources the reading reduces to two numbers of the neighborhood, the count $n$ of neighbors and the resultant $\mathbf R=\sum_j\hat{\mathbf u}_{ij}$ of their bearings:

$$A=q_A\,[K_A(0)+n\,K_A(s)],\qquad |\nabla A|=q_A\,|K_A'(s)|\;|\mathbf R| .$$

Neighbors on opposite sides cancel in $\mathbf R$. For the four neighborhoods of panel U the lattice sums give (level, gradient size) = (2.8, 3.5) for an end with two neighbors on one side, (3.9, 3.5) for an edge with four, (4.9, 0.1) for an interior cell with six and (2.8, 0.05) for a link between two opposite neighbors. The medians in the neural tissue at 160–255 h are (2.9, 3.0), (3.3, 2.9), (3.9, 1.2) and (3.3, 1.7), and in the symbolic tissue (2.7, 3.3), (3.3, 3.6), (4.4, 1.8) and (3.5, 2.3). The order of the four classes is as predicted, and exposed cells read the predicted gradient to within 20%. Cancellation is partial: interior cells and links read gradients of 1.2 to 2.3 where the complete lattice gives none, because spacing is irregular, release varies between cells (coefficient of variation near 0.5 in the neural tissue) and links by topology often have a third neighbor. Across all cells the gradient size rises by 1.05 (neural) and 0.95 (symbolic) per unit of $|\mathbf R|$, half of the lattice value $q_A|K_A'(s)|=2.0$. The measured A release, 0.22 per hour in the neural and 0.23 in the symbolic tissue, is below the nominal 0.27.

D is the opposite limit. With $\lambda_D$ of six cell diameters every cell reads nearly the whole colony, $D_i\approx q_D\sum_jK_D(d_{ij})$ with $K_D$ between 1.7 at the source and 0.5 at three length units, and the field follows the cell count with a 50 h memory. C has the range of B and the lifetime of A, so it reports the number of cells within about two diameters over the last 5 h.

## From a round colony to a rod

**Growth.** A cell that proposes division with probability $\beta$ per hour divides every $T+1/\beta$ hours on average, with $T=21$ h. The exponential growth rate $r$ of such a population solves the renewal condition

$$2\,e^{-rT}\,\frac{\beta\,e^{-r}}{1-(1-\beta)\,e^{-r}}=1 .$$

Here $\beta$ is the proposal rate of cells that are free to divide. In the symbolic tissue such cells propose at $\beta=0.39$ per hour over hours 16 to 80, which gives $r=0.0295$ per hour and 70 h from 16 to 128 cells. The symbolic tissue and the lattice colony reach 127 cells at hour 71 (panel W). In the neural tissue such cells propose at 0.07 per hour, which gives 101 h, against 96 h simulated. The difference does not lie in the division decision. Evaluated on the recorded states of the symbolic tissue, the neural policy would propose at 0.35 per hour in cells that are free to divide (the rule: 0.38), and on its own states the rule would propose at 0.13 (the neural policy: 0.07). It lies in the fields. In the neural tissue the cells that are free to divide read an A gradient of 1.2, against 2.9 in the symbolic tissue, whose source rule builds steeper A gradients inside the colony. Cells that have just divided propose at about 0.64 per hour in both tissues and cannot act on it.

**The pulse.** The license $q$ opens when $D$ exceeds $3.8C+2$. The colony means of the symbolic tissue reach that line near hour 96 ($D=16.8$, $C=3.9$), 25 h after the colony fills, and deaths begin then. A death then lowers C at its neighbors within the 5 h lifetime of C, while D keeps its value for 50 h, so $D-3.8C$ rises at the neighbors and the same death steepens their A gradient. Death therefore spreads from where it starts. In the neural tissue, removing six cells on one side raised deaths 6–15 h later to 11.8% per cell-hour near the wound against 1.8% on the opposite side, with C at 3.2 against 3.7 and D at 16.6 against 17.4 (panel S). The pulse ends when the smaller colony no longer sustains D above the gate at 10.5. The late tissues hold D near that value: 10.6 in the neural tissue with 60 cells and 10.6 in the symbolic tissue with 41.

**The reduced model.** To follow these steps without the mechanics of the simulator, cells are placed on a hexagonal lattice of spacing $s$. Each hour every cell reads the four fields through the simulator's stencils, applies the symbolic rule, updates its stores and deposits its release, and the fields diffuse and decay as in the simulator. A daughter takes a random neighboring site and shoves the row beyond it outward. No parameter of the model is fitted to either tissue. The lattice colony fills the world at hour 71 (symbolic tissue 71, neural tissue 96), prunes to 41 cells (neural 41, symbolic 28, means of the per-world minima) and holds 55 cells over hours 193–256 (neural 60, symbolic 41). Its strongest 12 h of death are centered at hour 132, against 139 in the neural and 134 in the symbolic tissue (panel W). Its death rate by neighbor count at 160–255 h is 3.0, 3.4, 4.4, 2.6, 0.6 and 0.2% per hour for one to six neighbors, against 4.9, 3.8, 2.2, 0.7, 0.2 and 0.3% in the neural tissue and 5.7, 4.9, 3.8, 1.2, 0.4 and 0.3% in the symbolic tissue (panel V). All three spare surrounded cells. The model does not reproduce the monotonic rise toward isolated cells, because on a complete lattice a cell with one or two neighbors reads a smaller resultant than a cell with three.

**Relations with a parameter.** Multiplying the D reading of the death decision by $\gamma$ shifts the colony size at which pruning starts and stops. The lattice colony keeps 126 cells at $\gamma=0.75$ and holds 68, 57, 39 and 28 cells at $\gamma=0.9,1,1.1,1.25$. The symbolic tissue holds 106 at 0.75 and 57, 36, 34 and 24. The neural tissue holds 128 at 0.75 and 76, 59, 35 and 22 (panel Y). Multiplying the A gradient read at death by $\gamma$ gives 128, 127, 57, 58 and 50 cells in the lattice colony at $\gamma=0,0.5,1,1.5,2$, against 128, 127, 36, 39 and 33 in the symbolic and 117, 97, 59, 38 and 28 in the neural tissue (panel Y). The neural tissue still prunes without the A gradient, which the rule and the model do not: its death decision also reads the D level, the turn and the B gradient strongly enough to act alone. Above $\gamma=1$ the model and the symbolic tissue stop falling, because a colony pruned to 5 or 10 cells regrows before hour 193. Multiplying the B gradient by 0.5, 1 and 2 gives 72, 57 and 127 cells in the model, 46, 36 and 112 in the symbolic and 28, 59 and 72 in the neural tissue. Only the neural tissue is monotonic here, for the same reason.

**Shape.** Let $\mathsf M=\sum_i\mathbf r_i\mathbf r_i^{\!\top}$ be the second-moment tensor of the $n$ cell positions about their centroid and $\mathbf e=(M_{xx}-M_{yy},\,2M_{xy})/\mathrm{tr}\,\mathsf M$ its anisotropy, a vector of length $E$ whose angle is twice that of the long axis. Removing a cell at distance $r$ and angle $\varphi$ from the long axis changes the anisotropy along that axis by

$$\delta E=-\frac{1}{n}\,\frac{r^2}{\langle r^2\rangle}\,\big(\cos2\varphi-E\big)+O(n^{-2}),$$

and adding a cell changes it by the opposite amount. Deaths that fall on cells at random leave $E$ unchanged on average, since $\langle r^2(\cos2\varphi-E)\rangle=0$. Deaths raise $E$ only if they select cells beside the axis. With a per-capita death rate $\delta(t)$ and a selectivity $\bar s=-\langle (r^2/\langle r^2\rangle)(\cos2\varphi-E)\rangle_{\rm dying}$,

$$\frac{dE}{dt}=\delta\,\bar s_{\rm deaths}-\beta\,\bar s_{\rm births}+\text{motion}.$$

Two references bound $\bar s$. Random deaths give 0. Uniform erosion of the periphery of an ellipse with half-axes $a>b$ conserves $a-b$, which gives $\bar s=E/2$ for small $E$ and raises an initial $E\approx0.05$ only to about 0.08 while the colony falls from 128 to 45 cells. Over hours 112–160 the neural tissue accumulates 1.82 deaths per cell and gains 0.705 in anisotropy from deaths along the axis present at hour 160, a selectivity of 0.39. Motion contributes −0.039 and births −0.041 (panel Z). The symbolic tissue gains 0.620 from deaths ($\bar s=0.33$), −0.048 from motion and +0.013 from births. The lattice colony gains 0.464 from deaths ($\bar s=0.29$), and with its deaths reassigned at random 0.224 ($\bar s=0.08$). In the neural tissue the same reassignment at matched counts lowers the death contribution from 0.752 to 0.178 and the late aspect from 1.99 to 1.13 (panel R, 20 worlds). The anisotropy is therefore made by deaths that are far more selective than peripheral erosion, and births and motion relax it slightly.

The selectivity comes from the spread of death and from the turn. Removing the turn at the death decision lowers the neural aspect from 1.89 to 1.36 (panel N), and adding D on two opposite sides of the colony at hour 112 sets the axis across them in 20 of 20 worlds (panel T). The lattice colony reaches an aspect of 1.48 over hours 193–256 against 1.95 in the neural and 1.94 in the symbolic tissue (panel X).

## Limits of the reduction

The lattice colony has no mechanics. In the simulator the colony is compressed to a spacing of 0.45 against a cell diameter of 0.5, and survivors relax into the gaps left by deaths. On the lattice the gaps stay, the remnant breaks into pieces (51% of cells in the largest group, against 94% neural and 82% symbolic), and its extent ratio stays low. The spacing is taken from the simulated tissues and is the only measured input. The model runs the symbolic rule in the fields of the symbolic sources, so it inherits their differences from the neural policy: the neural tissue fills the world 25 h later, keeps pruning without the A gradient, and reads the B level at death with the opposite sign. The symbolic tissue itself prunes deeper than the neural tissue (28 against 41 cells), regrows less (41 against 60 cells late) and sheds more fragments (82 against 94% of cells in the largest group). Its division decision is the neural one to within the fit, so these differences come from the death rule and the source rule, which the earlier extraction fixed and which resisted refitting: the neural death decision is close to all or none, and no compact function tried reproduced it on both recorded and perturbed states. The idealized lattice sums overstate the contrast between exposed and flanked cells by a factor of two in gradient per unit of neighbor imbalance. Neither the rule nor the model predicts which direction the axis takes in a given world. The audit found that the direction is not set by the shape of the colony before the pulse.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Hour at which the colony reaches 127 cells | 71 (renewal estimate 70) | 71 | 96 |
| Center of the death pulse (h) | 132 | 134 | 139 |
| Smallest colony after the pulse (cells) | 41 | 28 | 41 |
| Cells, 193–256 h | 55 | 41 | 60 |
| Cells with the D reading at death times 0.9 / 1.1 | 68 / 39 | 57 / 34 | 76 / 35 |
| Cells with the A gradient at death times 0.5 / 1.5 | 127 / 58 | 127 / 39 | 97 / 38 |
| A gradient size at an edge / at a link | 3.5 / 0.05 (lattice sums) | 3.6 / 2.3 | 2.9 / 1.7 |
| Death per hour at an edge / at a link, 160–255 h (%) | 5.8 / 1.3 | 5.7 / 1.5 | 4.0 / 1.1 |
| Anisotropy from deaths, 112–160 h | 0.46 | 0.62 | 0.71 |
| Long / short axis, 193–256 h | 1.48 | 1.94 | 1.95 |
| Cells in the largest group, 193–256 h (%) | 51 | 82 | 94 |
