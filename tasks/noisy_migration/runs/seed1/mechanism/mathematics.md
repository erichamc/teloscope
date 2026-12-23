# Noisy migration

Thirty-two motile cells start in a disc of radius 1.75 at the middle of a walled square of side 10. They must gather within 2 length units of a fixed emitter of ligand A that lies 3.5 to 4 units away. Every reading of A is multiplied by noise, so the local slope of A gives almost no direction. The extracted mechanism turns the level of A, which a cell can read, into the net release of two cell-made ligands, B and D. Release escapes from the cells nearest the source and is taken back by the others, so B and D are highest toward the source, and every cell climbs them. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the levels and gradients of A, B and D once per hour, and the direction of its contacts. Its source evidence is the level of A plus the change of A over one grid spacing $\ell=10/64$,

$$h=A+\ell\,|\nabla A| .$$

Two saturating switches compare $h$ with a threshold that rises with D,

$$F_B=\frac{x_B^{2.66}}{1+x_B^{2.66}},\quad x_B=\frac{h+0.217+0.124\,B}{0.266+0.765\,D},\qquad F_D=\frac{x_D^{1.53}}{1+x_D^{1.53}},\quad x_D=\frac{h+0.002}{0.243+0.405\,D},$$

and set the uptake commands of the two ligands,

$$e_B=\sigma\!\Big[0.64-4.89\,F_B-1.05\,\frac{B}{1+B}+1.59\,\xi_B\Big],\qquad e_D=\sigma\big[-0.77-3.62\,F_D+2.57\,\xi_D\big],$$

with $\sigma$ the logistic function and $\xi$ standard normal draws per cell-hour. The commands are spread over three decades, so the useful summary is the probability that a command is below a level $e^{*}$, $P_X=\Phi\big[(\operatorname{logit}e^{*}-\eta_X)/\sigma_X\big]$, where $\eta_X$ is the bracket without its noise term and $\sigma_X$ is 1.59 or 2.57. The page calls uptake closed when $e<0.06$. Source evidence closes uptake (interaction 1), D reopens it (2) and B closes its own uptake (3).

Every cell makes and releases B and D all the time. Synthesis $p$, store decay $\delta$ and release $r$ depend on the same switches and slightly on B and D themselves, and a store at steady state releases $q=p\,r/(\delta+r)$ per hour: 0.22 to 0.47 for B and 0.27 to 0.48 for D as the switches go from 0 to 1 (at $B=D=0$). Every cell also takes up A with a fixed command $e_A=0.45$ (interaction 4). The velocity command is

$$\mathbf v=v_0\left[\frac{\nabla D}{0.025+|\nabla D|}+0.65\,\frac{\nabla B}{0.10+|\nabla B|}\right]-0.04\,\hat{\mathbf g}_{\rm contact},\qquad |\mathbf v|\le v_0=0.15,$$

so a cell moves up D and B (interaction 6) and turns away from contacts. The first two terms saturate at gradients far below those in the tissue (0.2 for D, 0.8 for B), so the symbolic cell reads the direction of a gradient and not its size.

The neural policy shows the same responses (panels C, D, E, H). Its B uptake is closed in 1% of recorded cell states at $h=0$ and in 71% at $h=3$ (symbolic 3% and 79%). Raising D from 0 to 3 lowers that share from 39% to 2% (53% to 3%), and raising B from 0 to 4 raises it from 5% to 37% (7% to 37%). Its D uptake is closed more often at rest (37% against 23% at $h=0$). Its steering is graded: the velocity along an imposed D gradient $g$ follows $v_0\,1.07\,g/(0.64+|g|)$, a half-saturation 25 times that of the symbolic rule, and its response to a B gradient is a fifth (small gradients) to a third (0.6 per length) as large. This response holds along one axis of the arena only: at a gradient of 0.6 per length the velocity along x changes by 0.077 per hour and the velocity along y by 0.010 (panel H). In closed loop, hiding A from the two uptake commands lowers the share of cells near the source from 84% to 5% (panel I), holding the D reading of uptake at 0.15 or 1.9 lowers it to 14% or 47% (J), and hiding the D gradient from steering lowers it to 19% (N). Hiding only the x component of that gradient gives 21%, and hiding only the y component leaves 83%. Removing interaction 3 leaves it at 83% (K), and hiding the B gradient leaves it at 84%. Interaction 3 and steering on B are therefore present but not needed by the neural policy. The symbolic tissue differs in two respects. It still reaches 72% without the D gradient, because its B term alone saturates, and it loses the same share whichever component of the D gradient is hidden (61% and 60%). The limits below take up the axis.

## The medium

Ligands diffuse and decay on a 64 by 64 grid, $\partial_t c=D_c\nabla^2c-\mu_c c$, with $(D,\mu)=(0.2,0.02)$ for A and D and $(0.02,0.02)$ for B, in length² per hour and per hour. A and D spread $\lambda=\sqrt{D/\mu}=3.2$ and B spreads 1.0, slowly: B crosses the group of radius $R\approx1.5$ in $R^2/D_B\approx110$ h and D in 11 h.

**The cue.** The emitter releases $Q=0.98$ per hour. In an unbounded medium at steady state $A(r)=\frac{Q}{2\pi D_A}K_0(r/\lambda)$, which is 0.25 at the starting distance of 3.75 and 0.57 at $r=2$, and takes about $r^2/4D_A=18$ h to reach the cells. After every transport step each grid cell of A is multiplied by $\max(1+\varepsilon,0)/1.083$ with $\varepsilon$ standard normal, and the visible field carries a second, fixed factor of the same size. The sensed gradient is a difference over two grid cells, so it is dominated by this noise. It points toward the source with a mean cosine of 0.10 in the neural tissue (0.15 symbolic, 0.11 model), against 0.51 and 0.49 for the sensed gradients of B and D (panel Q), and its size is proportional to the local level. The second term of $h$ therefore adds $0.85\,A$ on average, and $h\approx1.85\,A$ is a positive, noisy reading of the level alone.

**Supply-limited uptake.** A cell deposits its release $q$ on the four grid cells under it with bilinear weights $w_k$, then requests $e\,\tilde c$ from the same grid cells, where $\tilde c$ is the level it reads after its own deposit, and no grid cell gives more than it holds. With ambient level $c$ and grid-cell area $\Delta V=0.0244$, the share removed from grid cell $k$ is

$$f_k=\min\!\Big(1,\ \frac{e\,w_k\,\tilde c}{c\,\Delta V+q\,w_k}\Big),\qquad \tilde c=c+\frac{q}{\Delta V}\sum_k w_k^2 .$$

The fresh deposit dominates $\tilde c$, so $f_k\approx\min(1,e\sum_kw_k^2/\Delta V)$: a command above 0.024 to 0.098, depending on where the cell sits on the grid, empties all four grid cells. Averaged over positions, the share of its own release that a cell takes back is $\rho(e)=\langle\sum_kw_kf_k\rangle$, which is 0.5 at $e=0.028$, 0.88 at $e=0.06$ and 0.99 at $e=0.094$ (panel O), and the area of ambient field that it clears is $\kappa(e)=\langle\sum_kf_k\rangle\Delta V\le4\Delta V=0.098$ per hour. The net release of a cell is

$$s=q\,[1-\rho(e)]-\kappa(e)\,c ,$$

and the relay fields obey $\partial_tc=D_c\nabla^2c-\mu_cc+n\,\langle s\rangle$ with $n$ the cell density. A cell with open uptake is a sink of fixed area whatever its command, and a cell with closed uptake is a source of strength $q$. The decision that matters is which of the two a cell is.

**Uptake of A.** With $e_A=0.45$ a cell clears 0.086 per hour on average over its positions on the grid, close to the limit of 0.098, and 32 cells clear up to 2.8 area units per hour, more than decay removes from the whole world ($\mu_A L^2=2$). The cells nearest the source shade the others. Source evidence in the nearest third of the cells is 6.2 times that in the farthest third in the symbolic tissue and 7.7 times in the neural tissue. Without uptake of A the ratios are 2.5 and 3.1 (panel F), close to the 2.1 that $K_0$ gives across the group.

## The group climbs its own relay

The reduced model holds the 32 cells as a close-packed disc with one cell diameter (0.5) between neighbors, which gives $R=1.48$ (symbolic tissue 1.43). Each cell follows the symbolic chemistry on the simulation grid, with the noise on A and the capped uptake above. The disc moves as one body. Its only degree of freedom is its position, and no parameter is fitted.

**Where release escapes (interaction 5).** Source evidence falls from 0.45 in the front third of the disc to 0.085 in the rear third. The front third then releases a net 0.046 of D and 0.021 of B per cell-hour and the rear third 0.009 and 0.000. The symbolic tissue gives 0.044 and 0.019 against 0.008 and $-0.001$, and the neural tissue 0.059 and 0.039 against 0.041 and 0.001 (panel G). The neural policy patterns B about twice as strongly as the rule does and D less.

**The gradient across the group.** D equilibrates across the group within 11 h, so inside a disc with net release $s=\bar s+s'x$ per cell, where $x$ points to the source, $D_D\nabla^2c=-n(\bar s+s'x)$ and

$$c=c_0-\frac{n\bar s}{4D_D}\,r^2+\frac{n s'}{8D_D}\,(2R^2-r^2)\,x,\qquad n=\frac{N}{\pi R^2}.$$

The first term pulls every cell toward the middle of the group. The second is a common slope toward the source, with mean $N s'/(8\pi D_D)$ over the disc. The inward slope at the edge is $N\bar s/(2\pi R D_D)$, so their ratio is

$$\Gamma=\frac{s'R}{4\bar s},$$

one quarter of the fractional change of net release from the middle of the group to its edge. With $s'=0.023$ per cell-hour per length the formula gives a common slope of 0.146. The model tissue has 0.097, the symbolic tissue 0.091 and the neural tissue 0.041 (formula 0.045). The formula neglects decay and the delay of a moving group. Along the line to the source, sensed D rises from 0.38 at the rear to 0.77 at the front in the model and from 0.38 to 0.72 in the symbolic tissue. The neural tissue holds more D and a shallower rise, 0.81 to 1.03 (panel P). B, which barely spreads, rises 30-fold or more from rear to front in all three.

**Recapture sets the speed.** Because steering saturates, a cell's command depends on the direction of its gradient, and hence on $\Gamma$ and not on how much ligand is released. Recapture makes the group nearly neutral: the mean net release $\bar s=0.023$ is a twelfth of the gross release $q=0.29$, while the front to rear difference survives, so $\Gamma=0.36$. With uptake removed every cell is a source, $\bar s=q$, the inward slope grows tenfold and $\Gamma=0.004$. The mean command toward the source then falls from 0.069 to 0.001 per hour in the model (symbolic tissue 0.067 to 0.000).

**Contact and speed.** In the simulator a cell's velocity toward an overlapping neighbor is cancelled. For a cell with $z$ overlapping neighbors placed evenly around it, the share of a command that survives is $1-z/4$. Cells pulled inward pack until that share vanishes, at $z\approx4$ in the interior, and edge cells, with neighbors on one side, keep about half of a command along the edge. The group therefore moves at

$$V=T\,\langle v_x\rangle,\qquad T\approx\tfrac12 f_{\rm edge}=0.28,$$

with $f_{\rm edge}=18/32$ the share of edge cells in the disc. In the symbolic tissue interior cells have 3.3 overlapping neighbors and pass 18% of their command, edge cells have 1.8 and pass 58%, and $T=0.33$. The neural group is looser (radius 2.2, $T=0.63$) and its commands are smaller (0.046 per hour). The predicted speed is $0.28\times0.069=0.019$ per hour. Between hours 32 and 96 the median distance to the source falls at 0.020 per hour in the model, 0.023 in the symbolic tissue and 0.026 in the neural tissue (panel R).

**Arrival.** Half of the cells are within 2 units when the median distance, 3.9 at the start, has fallen by 1.9. With an onset of about 16 h while A arrives, $t_{1/2}\approx16+1.9/V=111$ h for $V=0.020$ per hour. The model run gives 111 h, the symbolic tissue 102 h and the neural tissue 73 h. The neural group leaves earlier and strings out. It ends with 84% of cells near the source, against 98% for the symbolic tissue and 95% for the model.

**Tests.** Multiplying the reading of A by 0.5 to 8 changes the share closed, but D rises with it (0.43 to 1.49 in the model) and moves the switch, so $\Gamma$ stays between 0.25 and 0.39 and arrival is predicted to hold over this 16-fold range and to fail below about one quarter of the native reading. The symbolic and neural tissues do so (panel T). Multiplying the B and D uptake commands by less than 0.03 leaves every command below the level that recaptures, and arrival fails in all three. At 0.1 the model gives 55%, the neural tissue 53% and the symbolic tissue 13% (panel S). Stronger uptake is predicted to matter little, because uptake is already supply-limited. The symbolic tissue agrees (100% at 10 times). The neural tissue does not: 61% at 3 times and 21% at 10 times. Stronger uptake lowers the level and the slope of D (model, 0.097 to 0.048 at 10 times), which the saturating rule ignores and graded steering does not. The same model with the neural policy's measured steering response and transmission (both calibrated on native data, panel H and $T=0.63$) gives 72% and 31% (blue dotted line in S). Swapping uptake commands among cells, hiding A from uptake and removing uptake of A are predicted to give 0%, 7% and 57%. The symbolic tissue gives 5%, 5% and 59% and the neural tissue 17%, 5% and 71%.

## Limits of the reduction

The disc is rigid, so the model has no stragglers and no change of shape. The transmission $T$ is a mean-field estimate and is 16% below the symbolic tissue's. The contact term of the velocity is omitted. Removing the contact direction from the neural policy changed its score by 0.001 in the audit. The model underestimates the cost of fixing the D reading of uptake at 0.15: it predicts 79%, against 48% in the symbolic tissue and 14% in the neural tissue. In the neural tissue the D slope reverses under this cut, which the model does not reproduce. The model inherits the saturating steering of the symbolic rule and so misses the neural policy's loss of arrival under stronger uptake and under an 8-fold reading (66%). Without the D gradient the symbolic tissue keeps 72% of its cells near the source, because B is available. The model keeps 30% and the neural tissue 19%, so the model underestimates what the B gradient can do alone.

**Steering along one axis.** The rule steers on the D gradient along both axes of the arena. The neural policy steers on it along x only (panels H, N). Its velocity along y follows the number of cells it touches and the level of D. With every direction hidden, a cell that touches no other cell commands $+0.034$ per hour along y and a cell that touches others $-0.064$, and hiding the contact sum from steering leaves 58% of cells near the source. The y component of the D gradient acts through D uptake instead. The share of D uptake commands below 0.06 falls from 78% to 15% as an imposed y gradient goes from $-0.6$ to $+0.6$ per length (x gradient: 41% and 38%), a wider range than source evidence gives (37% to 74%, panel C). Hiding the y gradient from the two uptake commands leaves 69%, and hiding the y gradients of B and D from all chemistry leaves 53%. Without the D gradient the median position of the neural group shifts by 2.7 length units toward $+y$ and 1.3 toward $-x$ between hours 16 and 96. The shift toward $+y$ occurs wherever the source lies. The same drift accounts for the cells that the neural tissue loses. In unchanged worlds 13.5% of neural cells end farther than 2 units from the source, 94% of these never came within 1.5 units, and 94% end on the $+y$ side of the source. The symbolic tissue loses none.

**Revisions that were tested.** Three revisions of the rule were tested on 12 other worlds and rejected. Graded steering fitted to the neural command along x, $\mathbf v=v_0\tanh(1.13\,\nabla D+0.12\,\nabla B-0.48\,\hat{\mathbf g}_{\rm contact})$ on each axis, fails under 10 times stronger uptake (35%) and without the D gradient (18%), as the neural tissue does (21% and 16%). But half of its cells arrive only after 144 h, against 69 h in the neural tissue and 107 h under the rule in those worlds, and its tissue depends on the contact term (24% without the contact direction, neural 88%). With the contact gain of the rule, which the probed contact response supports, 56% of cells are near the source and half-arrival takes 176 h. Refitting the D uptake switch to the neural response raises the D level to that of the neural tissue (0.88 against 0.91) but reopens B uptake, so B is lost (level 0.06 against 0.69) and 69% of cells are near the source. Copying the neural motor (the D gradient along x, contact and D level along y), with or without the y gradient on D uptake, leaves 11 to 15%. The rule moves fast for reasons that the neural policy lacks (saturating steering, the B gradient), and the neural policy moves fast for reasons that the rule lacks. Correcting the first without the second leaves a slow tissue, so the rule is kept.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Cells near the source, hours 129–256 (%) | 95 | 98 | 84 |
| Time for half of the cells to be near (h) | 111 | 102 | 73 |
| Speed of the group, hours 32–96 (per h) | 0.020 | 0.023 | 0.026 |
| Mean command toward the source (per h) | 0.069 | 0.067 | 0.046 |
| Share of the command that moves the group | 0.28 | 0.33 | 0.63 |
| Net release of D, front and rear third (per cell-hour) | 0.046, 0.009 | 0.044, 0.008 | 0.059, 0.041 |
| Common slope of D toward the source | 0.097 | 0.091 | 0.041 |
| Cosine to the source of the sensed gradient of A, B, D | 0.11, 0.35, 0.61 | 0.15, 0.37, 0.59 | 0.10, 0.51, 0.49 |
| Near the source with the A reading × 0.25 and × 8 (%) | 41, 95 | 41, 90 | 50, 66 |
| Near the source with B, D uptake × 0.1 and × 10 (%) | 55, 92 | 13, 100 | 53, 21 |
| Near the source without uptake of A (%) | 57 | 59 | 71 |
| Near the source with uptake commands swapped among cells (%) | 0 | 5 | 17 |
| Near the source with uptake reading D = 0.15 (%) | 79 | 48 | 14 |
| Near the source with the y, x component of the D gradient hidden from steering (%) | not modeled | 61, 60 | 83, 21 |
