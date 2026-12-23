# Core–shell assembly

Sixteen core cells and sixteen shell cells start mixed in one disc. The core cells must gather at the center and the shell cells must surround them evenly. The symbolic rule places the shell where a pull balances two pushes. All cells make a long-range ligand, D, that pulls shell cells in. Core cells make a medium-range ligand, C, that pushes them out. A third, short-range ligand, A, reports each cell's presence. Shell cells move down its slope in every direction, away from the core and from their neighbors, and the level that a shell cell reads sets a drift that all shell cells share: none when A is near 3.1, one way when A is lower, the opposite way when A is higher. The rule on this page was revised toward the trained policy in three places: the drift is two-sided, the A slope is read in every direction, and the gain on the C slope is lowered to keep the ring in place. Panel letters refer to the task page of Fig. S_survey_mechanisms. Lengths are in world units (cell diameter 0.5, periodic world of side $L=10$) and times in hours.

## The cell

A cell senses the level and the gradient of each ligand at its position once per hour and sets a velocity $\mathbf v$ for the next hour, with each component limited to $\pm v_{\max}=0.171$. Vectors are written $(y,x)$. Write $J$ for a quarter turn, $\boldsymbol\xi$ for a standard normal draw per cell-hour, and $[\cdot]$ for the component limit.

A core cell climbs C and carries a constant travel bias,

$$\mathbf v_{\rm core}=\big[\,0.12\,\nabla C-0.02\,J\nabla C+(0.14,\,0)+0.01\,\boldsymbol\xi\,\big].$$

A shell cell first forms $\mathbf n=\nabla C/\sqrt{|\nabla C|^2+(0.2D)^2}$ and $\kappa=|\mathbf n|^2$, which is near one where the C gradient is clear, and then

$$\mathbf v_0=\big[\,0.18\,\{2\,\mathbf n(\mathbf n\!\cdot\!\nabla D)+(1-2\kappa)\nabla D\}-0.145\,\nabla C+0.02\,J\nabla C+(0.04,\,0)+0.01\,\boldsymbol\xi\,\big],$$

$$\mathbf v_{\rm shell}=\big[\,\mathbf v_0+\mathbf w\,s(A)-0.015\,\nabla A\,\big],\qquad s(A)={\rm clip}\!\Big(\frac{3.1-A}{2.84},\,-1,\,1\Big),\qquad \mathbf w=(0.048,\,0.038).$$

Splitting $\nabla D$ along the unit vector $\hat{\mathbf c}$ of $\nabla C$ and across it gives $0.18\{(\nabla D\!\cdot\!\hat{\mathbf c})\hat{\mathbf c}+(1-2\kappa)(\nabla D\!\cdot\!\hat{\mathbf t})\hat{\mathbf t}\}$. The shell cell therefore climbs D along the radial axis with gain 0.18 whatever $\kappa$ is (interaction 3), descends C with gain 0.145 (interaction 2), and for $\kappa>\tfrac12$ descends D along the ring. The term $\mathbf w\,s(A)$ is a drift of fixed direction in the world, the same for every shell cell. It is zero at $A=3.1$, reaches $|\mathbf w|=0.061$ per hour when the cell reads no A, and reverses when A exceeds 3.1 (interaction 4). The last term moves the cell down the A slope in every direction with gain 0.015 (interaction 5). The quarter-turn terms make the shell circle the core one way and the core cells the other. Both policies show them: on the recorded states, after the mean command of all cells is subtracted, the mean command along the ring is 0.018 per hour for neural shell cells and 0.015 for the rule, and −0.018 and −0.016 for core cells.

Production, store decay and release are constant. With decay and release both 0.5 per hour a store settles at its production rate and half of the production is released: core cells release C, D and A at 0.5, 0.15 and 0.195 per hour, and shell cells release D and A at 0.15 and 0.38.

**What the revision changed.** The previous rule had $s(A)={\rm clip}(\cdot,-0.25,1)$, a term $-0.035\,\mathbf g/(1+|\mathbf g|)$ with $\mathbf g$ the part of $\nabla A$ along the ring, and a gain of 0.16 on $\nabla C$. The floor of $s$ was removed because the neural drift is linear in A from 0 to 6. The A term now reads the whole slope because the neural shell moves down A outward as well as along the ring. Its gain, 0.015, is the outward gain of the neural policy at the recorded states (central difference of $\pm0.5$ in the slope; along the ring the same measure gives 0.019, and least squares over the whole probed range gives 0.016 and 0.017). The A slope then supplies part of the outward push at the ring, $0.015\times1.21$ per hour where the C slope is 1.25 (slopes sensed by shell cells in the previous symbolic tissue), so the C gain was lowered by $0.015\times1.21/1.25=0.015$ to keep the ring where it was. No constant was adjusted after the rule was run.

The neural policy was probed on 2,000 recorded cell states by replacing one input and reading the mean movement along the same direction (panels C, E, F, H, J, K). Gains are slopes of the response for inputs between −1 and 1.

| Response | Symbolic rule (same probe) | Neural policy |
|---|---:|---:|
| Core speed per unit C slope (1) | 0.096 | 0.023 |
| Shell speed per unit C slope (2) | −0.091 | −0.006 |
| Shell speed per unit D slope, radial (3) | 0.107 | 0.021 |
| Shell speed per unit D slope, along the ring | −0.075 | 0.022 |
| Drift added when A falls from 3 to 0 (4) | (0.046, 0.037) | (0.047, 0.041) |
| Drift added when A rises from 3 to 6 (4) | (−0.050, −0.039) | (−0.076, −0.033) |
| Shell speed per unit A slope, radial (5) | −0.015 | −0.019 |
| Shell speed per unit A slope, along the ring (5) | −0.015 | −0.020 |

The rule's entries for C and D are below its coefficients because the probe averages over recorded states and the velocity limit. In both policies 98% or more of the change with the A level is common to all shell cells. Over the probed range the root-mean-square difference between the rule and the neural response, divided by the range of the neural response, fell with the revision from 0.15 to 0.04 for the drift against the A level, from 0.33 to 0.07 for the outward response to the A slope and from 0.16 to 0.05 for the response along the ring. For the C and D slopes it barely changes: 0.9 (core, C), 5.3 (shell, C, from 5.8), 1.5 (shell, D radial) and 1.4 (shell, D along the ring). The neural shell barely responds to the C slope and climbs D in every direction with a fifth of the rule's gain. It also reads the level and the gradient of a fourth ligand, B, which the rule does not contain. Neural core cells release A, B, C and D at 0.19, 0.10, 0.30 and 0.15 per hour and neural shell cells at 0.38, 0.17, 0.27 and 0.10, so in the neural tissue C is not specific to the core.

Closed-loop cuts from hour 96 in 12 matched worlds give the weight of each response (panels D, G, I, L, M; differences with 95% intervals over hours 144–191).

- **Core, C slope (1).** Hiding it raises the core radius from 0.75 to 0.81 in the neural tissue (+0.06 [0.02, 0.10]) and from 0.66 to 1.06 in the symbolic tissue. Neural core cells also climb D with a similar gain (0.018 to 0.024 per unit slope). Hiding the D slope alone does nothing to the neural core, and hiding both loosens it to 0.97 (+0.22 [0.17, 0.27]). The rule's core reads C only.
- **Shell, C slope (2).** Hiding it leaves the neural shell in place (radius 1.91 to 1.88) and collapses the symbolic shell onto the core (1.83 to 1.09).
- **Shell, D slope (3).** Hiding it frees both shells (neural 1.91 to 2.96, symbolic 1.83 to 4.67).
- **A level (4).** Hiding it moves the neural shell 5.22 units relative to the core in 96 h against 0.92 intact (+4.30 [3.82, 4.78], 12 of 12 worlds) and leaves 19% of the shell in the ring band. The symbolic shell travels 3.26 against 0.17 and keeps 18%. With the previous rule it travelled 1.68 and kept 84%. Fixing the level at 3.1 keeps both shells (travel 1.27 and 0.23). Holding it at 5 moves the neural shell 9.43 and the symbolic shell 1.04 (previous rule 0.32).
- **A slope (5).** Hiding it shrinks the neural ring from 1.91 to 1.75 (−0.17 [−0.22, −0.11]) and the symbolic ring from 1.83 to 1.58 (−0.25 [−0.27, −0.22]). The previous rule gave no change. The filled ring sectors fall from 12.5 to 11.4 of 16 in the neural tissue (−1.1 [−1.7, −0.5]) and rise from 13.6 to 14.2 in the symbolic tissue, where the tighter ring is the more even.
- **B (outside the rule).** Hiding the B slope moves the neural shell out to 3.05 and does nothing to the symbolic shell. Giving every neural shell cell the mean B level of the shell, or the mean B slope, loosens the ring to 2.87 and 2.62, and closing the B release of all cells leaves the shell 10.5 units behind the core. Closing the C release of neural shell cells changes nothing (radius 1.89).

## The medium

Released ligand is deposited under the cell, then diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, with $(D_c,\mu_c)=(0.02,0.2)$ for A, $(0.2,0.2)$ for C and $(0.2,0.02)$ for D. The ranges $\lambda=\sqrt{D_c/\mu_c}$ are 0.32, 1.0 and 3.2. For a fixed source that releases $q$ per hour the sensed field is the hourly propagator summed over past hours. On the simulation grid each Fourier mode is multiplied by $f=e^{-(D_c\Lambda+\mu_c)}$ per hour, with $\Lambda$ the eigenvalue of the grid Laplacian, so the steady field is the deposit times $f/(1-f)$. All fields below are computed in this way, with the simulator's deposition and sensing stencils.

**The core as a source.** Sixteen cells packed at one cell diameter cover an area $16\cdot\tfrac{\sqrt3}{2}\,0.5^2=3.46$, a disc of radius $a=1.05$ with mean cell distance $2a/3=0.70$ from the center (symbolic tissue 0.66, neural 0.75). Outside a uniform disc that releases $Q$ per hour the continuum solution is

$$c(r)=\frac{Q\,\ell}{2\pi D_c}\,\frac{2I_1(a/\lambda)}{a/\lambda}\,K_0(r/\lambda),\qquad -\partial_r c=\frac{Q\,\ell}{2\pi D_c\lambda}\,\frac{2I_1(a/\lambda)}{a/\lambda}\,K_1(r/\lambda),$$

with $I_1,K_0,K_1$ modified Bessel functions and $\ell=\mu_c/(e^{\mu_c}-1)$ the loss from releasing in one lump per hour (0.90 for C). For C, $Q=8$ and the slope at $r=1.82$ is 1.17 by this formula and 1.24 on the grid. D is sourced by the core and by the shell ($Q=2.4$ each) and its range is a third of the world, so periodic images matter and only the grid value is used: the D slope at the ring is 1.07 and the levels there are $C=1.04$ and $D=3.69$. In the simulated symbolic tissue C is 2.46 and 0.82 at $r=1$ and 2 (grid model 2.45 and 0.83) and D is 4.42 and 3.38 (model 4.54 and 3.50).

**A at a shell cell.** A released by a resting cell is read back by that cell at 6.70 per unit released per hour, because $\lambda_A$ is two grid cells. A shell cell on the ring therefore reads 2.55 from itself, 0.52 from the other shell cells and 0.12 from the core, 3.19 in all (symbolic tissue 3.39, neural 3.08). The rule's set point of 3.1 is this level, so $s\approx-0.03$ and the drift is switched off in the intact ring. At rest a cell's own A has no slope. The A slope at a ring cell is that of the core and of its neighbors, which sit slightly inward of its tangent: 0.84 toward the center.

**The trail of a moving cell.** A cell that moves leaves its A behind. At speed $v$ it reads less of its own A (6.22 and 5.00 per unit released at 0.05 and 0.10 per hour) and a slope that points back along its path, of size $\sigma v$ with $\sigma=54$ per unit speed for slow motion (50 at 0.05 per hour and 40 at 0.10). Moving down this slope adds $0.015\,\sigma v=0.81\,v$ in the direction of travel. A velocity $v_{\rm ext}$ set by all other terms therefore becomes

$$v=\frac{v_{\rm ext}}{1-0.015\,\sigma}\approx5\,v_{\rm ext}\quad(\text{slow motion}),\qquad 2.5\,v_{\rm ext}\ \text{at}\ 0.1\ \text{per hour}.$$

The trail does not move a cell that is at rest, but it makes every slow displacement faster. The gain 0.015 is below $1/\sigma=0.019$, at which a cell would keep moving on its own trail. The neural gains are close to this value (0.015 to 0.020, depending on the direction and on the measure).

## The ring

The reduced model keeps the cell rule and the medium and removes the rest. The core is a fixed packed disc. Sixteen point shell cells follow $\mathbf v_{\rm shell}$ in the fields of the core and of their own past releases. There are no contacts, the core does not move, and the two travel biases are left out, so the model lives in the frame of the core. No parameter is fitted to either tissue. Evaluated on the recorded states of the probe, the model's copy of the rule reproduces the rule to 0.0003 in the mean command.

**Radius.** Around the core all three gradients point inward, so the radial velocity of a shell cell at distance $r$ is the push down C and down A minus the pull up D,

$$v_r(r)=0.145\,|\partial_rC|+0.015\,|\partial_rA|-0.18\,|\partial_rD|.$$

C is steep near the core and gone beyond a few $\lambda_C$, A is gone within one cell diameter of the core, and D falls slowly, so the pushes exceed the pull inside a radius $r^*$ and the pull wins outside (panel N). They balance at $r^*=1.82$, where the pull is 0.193 per hour, the push down C 0.180 and the push down A 0.013. The simulated ring radius is 1.83 in the symbolic tissue and 1.91 in the neural tissue. The balance is stable with stiffness $k=-\partial_rv_r=0.18$ per hour for one cell among resting neighbors. After the shell is placed at 1.3 the model radius is 1.64 and 1.79 after 8 and 24 h (symbolic 1.63 and 1.77, neural 1.62 and 1.81). After it is placed at 3.0 the model gives 2.46, 1.97 and 1.80 after 8, 24 and 48 h, the symbolic tissue 2.57, 2.11 and 1.89, and the neural tissue 2.77, 2.60 and 2.64 (panel O). The neural shell does not complete the return from outside.

**Without the A slope.** If shell movement does not read the A slope, the balance is between C and D alone and the model ring settles at 1.61. The symbolic ring shrinks to 1.58 and the neural ring to 1.75 (panel L). The shift is larger than the stiffness of one cell would give ($0.013/0.18=0.07$) because the whole shell moves and carries its own D with it.

**Dependence on a gain.** If shell movement reads the D slope multiplied by $\gamma$, the balance becomes $0.145|\partial_rC|+0.015|\partial_rA|=0.18\,\gamma\,|\partial_rD|$. Because $r^*$ is the crossing of two large and nearly parallel curves, it moves by nearly two units per $e$-fold of $\gamma$. The model gives 3.09, 1.80 and 0.90 for $\gamma=0.5$, 1 and 2. The last value lies inside the core, which the model can enter because it has no contacts. The symbolic tissue gives 3.82, 1.83 and 1.14, the last with the shell pressed on the core. The neural tissue gives 2.31, 1.91 and 1.75 (panel P). The direction is as predicted and the neural ring is three to five times less sensitive, as expected from a policy that does not set its radius by the difference of two large terms. Scaling the C slope by 0.5 and 2 moves the symbolic ring to 1.18 and 3.42 (model 1.36 and 3.11) and the neural ring to 1.90 and 2.01.

**Hold against a common drift.** Add a velocity $u$ to every shell cell. The cell on the downstream side of the core stays bound only if some $r>r^*$ satisfies $v_r(r)+u=0$, that is, if

$$u<u_c=\max_{r>r^*}\big(0.18\,|\partial_rD|-0.145\,|\partial_rC|-0.015\,|\partial_rA|\big)=0.092\ \text{per hour},$$

reached at $r=2.75$. In the model the whole shell stays in the ring band (1.1 to 2.8) up to $u=0.07$, 93% at 0.08 and 52% at 0.09. Half is lost at 0.090 in the model, 0.067 in the symbolic tissue and 0.039 in the neural tissue (panel R). The symbolic tissue falls short of $u_c$ because its cells are never at rest: they circle the core and jostle, and the trail amplifies each excursion. With the previous rule, which read the A slope only along the ring, the tissue held to 0.086. The neural value follows from its gain: the largest pull that its D response can give on the same D slope is $0.021\times1.07=0.022$ per hour, a quarter of the rule's $u_c$.

**The drift that A sets.** The displacement $\mathbf x$ of the shell relative to the core obeys

$$\dot{\mathbf x}=\mathbf w\,s(A)-\mathbf F(\mathbf x),$$

where $\mathbf F$ is the mean restoring velocity of the ring, bounded by $u_c$. With A read, $s\approx-0.03$ and the forcing is 0.002 per hour: the model shell travels 0.02 in 96 h (symbolic 0.17, neural 0.92). If movement reads a level $A_h$ in place of the real one, the forcing is $|\mathbf w|\,|3.1-A_h|/2.84$ and at most $|\mathbf w|$, the same on both sides of 3.1. The model travels 2.61, 1.52, 0.68 and 0.13 in 96 h for $A_h=0$, 1, 2 and 3, and 0.40 and 1.16 for 4 and 5 (panel Q). The symbolic tissue gives 3.26, 2.23, 0.93, 0.23 (at 3.1), 0.43 and 1.04. The neural tissue gives 5.22, 2.90, 1.20, 1.27 (at 3.1), 3.07 and 9.43. The model and the symbolic tissue have their minimum near 3 and the neural tissue near 2.5 (1.03), and all three rise on both sides. With the A level hidden the forcing, 0.061 per hour, is below $u_c$, so a shell at rest would stay bound at the radius where $v_r=-0.061$, which is 2.2. The model shell keeps 72% of its cells in the band and the symbolic shell 18%, as few as the neural shell (19%). The neural shell is lost because its drift, 0.063 per hour, is three times its largest pull. Above the set point the rule is too weak: at $A_h=5$ its forcing is 0.041 per hour, the shell is displaced by 1.04 and 98% of it stays in the band, while the neural shell travels 9.43 and keeps 41%.

**Spacing.** Moving down A and down D along the ring moves a cell away from crowded arcs. After the shell is turned into two 120° arcs, the model fills 15.5 of 16 sectors after 24 h, from 12.0. The symbolic tissue goes from 10.8 to 13.6 in 24 h and the neural tissue from 10.3 to 10.9 in 24 h and 12.2 in 48 h (panel S). Each returns to its own intact level (model 15.6, symbolic 13.6, neural 12.5). Without the A slope the model fills 13.4 sectors after 24 h and 14.1 at rest, because the rule also descends D along the ring. The neural policy climbs D along the ring, so A is its only measured spacing cue, and hiding the A slope after the gaps are opened costs it 1.5 sectors [1.1, 2.0]. In the symbolic tissue the same cut adds 0.6 sectors, because the ring tightens.

## Limits of the reduction

The model has no contacts, a fixed core and no travel. It therefore cannot describe a shell pressed on the core, the assembly from the mixed start (at hour 96 the symbolic core is still loose, with radius above 0.9, in 3 of 12 worlds and the neural core in none), or the travel of the tissue (0.021 per hour symbolic, 0.053 neural). It is more even than either tissue (15.6 sectors against 13.6 and 12.5). Its cells rest unless pushed, so it holds the shell better than the symbolic tissue under a drift (half lost at 0.090 against 0.067) and when the A level is hidden.

The larger gap is between the rule and the neural policy, and the revision did not close it. The rule still assigns the outward push to the C slope with a gain 14 times the neural one, and its inward pull is five times too strong. Three kinds of rule that worked more like the neural policy were tested on six development worlds and did not assemble the tissue: shell gains of the neural size with the A slope as the only push (task score 0.07 to 0.30, against 0.393 for the rule, 0.385 before its revision and 0.403 for the neural policy), the same with a shell travel speed that rises with the B level as in the neural policy (0.06 to 0.19), and a D gain of 0.04 to 0.09 in every direction with the C push removed (0.07 to 0.23). The neural shell is held by a D pull of about 0.02 per hour, kept off the core by its response to the A slope, and kept with the travelling core by responses to the level and the slope of B, a slowly decaying ligand that marks where the tissue has been. The rule has no B. This explains what still differs: the neural shell is lost at a drift of 0.04 where the rule holds to 0.07, it does not return from a radius of 3, its radius is insensitive to gains, and too much A removes it where the rule only displaces the shell. The rule predicts the ring radius, the direction of every response that it contains except the response to D along the ring, that the A level must stay near 3 to keep the shell on the core, and that the A slope holds the ring out.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Ring radius | 1.82 | 1.83 | 1.91 |
| Ring radius with the A slope hidden | 1.61 | 1.58 | 1.75 |
| A level at a shell cell | 3.19 | 3.39 | 3.08 |
| Radius 24 h after the shell is placed at 3.0 | 1.97 | 2.11 | 2.60 |
| Ring radius with the D slope read at half strength | 3.09 | 3.82 | 2.31 |
| Shell travel in 96 h, A level read | 0.02 | 0.17 | 0.92 |
| Shell travel in 96 h, A level hidden | 2.61 | 3.26 | 5.22 |
| Shell travel in 96 h, A level held at 5 | 1.16 | 1.04 | 9.43 |
| Added drift that removes half of the shell (per hour) | 0.090 | 0.067 | 0.039 |
| Ring sectors filled, of 16 | 15.6 | 13.6 | 12.5 |
| Sectors filled 24 h after gaps are opened | 15.5 | 13.6 | 10.9 |
