# Axis selection

A disk of 37 identical, fixed cells must make extracellular A high on one side and low on the other, and hold that pole. No side is marked at the start. The extracted mechanism is a release switch with three couplings of different reach. A stays near its source and reinforces release. C is released with A, spreads over the whole disk and restrains release. Cells whose switch is off display a surface marker, and the share of a cell's neighbors that display it restrains that cell. A fourth ligand, D, is shared by the tissue and sets how steeply the switch responds, and so when the pole forms. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses once per hour the local levels $A$, $C$ and $D$, and the contact sums $U$ and $V$ of two surface markers on the cells it touches. It sets production, degradation and release rates for the next hour. The symbolic policy is

$$f=\frac{V}{2\,U},\qquad F(D)=1+1.4\,\frac{D^{3}}{1.1^{3}+D^{3}}\,\frac{1}{1+(D/4)^{4}},$$

$$a=\sigma\!\big[\,0.8\,F(D)\,\big(A-1.9\,C+2.52\,(1-2f)\big)+(0.28+e^{-D})\,\xi\,\big],$$

$$p_A=p_C=0.14+P\,(0.36\,F(D)\,a-0.12),\qquad P=0.25+0.75\,\big[L+(1-L)\,e^{-A/0.4}\big],\qquad L=\sigma[10\,(D-0.5)],$$

$$p_D=0.001+0.48\,\sigma[6\,(0.55-A)]+0.35\,L,\qquad p_U=0.5,\qquad p_V=1-a,$$

with $\sigma$ the logistic function and $\xi$ a standard normal draw per cell-hour. The activity $a$ is the state of the switch. The first marker is produced at the constant rate $p_U$ and the second at $p_V$, and both decay at 1 per hour. All release rates are 1 per hour, the D store is degraded at 1 per hour, and all other outputs are zero. In the first hour, when no marker is yet displayed, the contact term $2.52\,(1-2f)$ is zero.

The terms are the five interactions of the drawing. A raises the release of A and C (interaction 1). C lowers it with weight 1.9 (2). Every cell shows the first marker at the same level, so $U$ counts the neighbors, and a cell shows the second marker when its switch is off, so $f$ is the share of the neighbors' surface in the inactive state. That share lowers release with weight $2\times2.52$ (3). $F(D)$ multiplies both the drive of the switch and the release of an active cell (4). It equals 1 without D, peaks at 2.14 near $D=2.2$ and returns to 1.16 at $D=6.7$. D is produced fastest while A is below 0.55, and above $D=0.5$ it sustains its own production (5). $P$ lets a first excess of A be amplified before D has risen, and afterwards makes the contrast of release depend on D.

Stores and markers follow the simulator's exact hourly update. A store $s$ with production $p$ and total loss $k$ becomes $s'=s\,e^{-k}+(p/k)(1-e^{-k})$ and releases $q=s\,\varphi+(p/k)(1-\varphi)$ with $\varphi=(1-e^{-k})/k$. For A and C, $k=1$, so $q=0.632\,s+0.368\,p$. For D, $k=2$ and $\varphi=0.432$. A marker level follows $\sigma'=0.368\,\sigma+0.632\,p_\sigma$. At steady state a cell displays 0.5 of the first marker and $1-a$ of the second, so $f=1-\langle a\rangle$ and $2.52\,(1-2f)=2.52\,(2\langle a\rangle-1)$ over the cells it touches: the contact term pulls a cell toward the state of its neighbors.

The neural policy shows the five interactions with different strengths, and a sixth that the rule lacks. The values below are mean commands over cell-hours 2 to 24 of each policy's own tissue, with one input replaced. The two policies display their markers at different levels (the neural readings reach 9.8 for the second marker and 1.2 for the first, the symbolic readings 1.0 and 0.52), so a contact reading is given as a share of its largest value in that policy's tissue.

| Response | Neural | Symbolic | Panel |
|---|---|---|---|
| A release against sensed A, 0 to 8 | 0.00 to 0.46 per h | 0.03 to 0.66 | C |
| A release against sensed C, 0 to 3 | 0.30 to 0.21 | 0.39 to 0.12 | D |
| A release against the inactive marker in contact, 0 to its largest value | 0.45 to 0.04 | 0.62 to 0.05 | E |
| A release against the first marker in contact, 0.1 of its largest value to all of it | 0.27 to 0.32 | 0.06 to 0.26 | |
| Slope of A release on A (between 1 and 6) at D = 0, 2, 10 | 0.053, 0.084, 0.054 | 0.012, 0.134, 0.052 | F |
| D release against sensed A, 0 to 8 | 0.63 to 0.03 | 0.41 to 0.18, a step at 0.55 | G |
| D release against sensed D, 0, 1.2, 10 | 0.11, 0.22, 0.10 | 0.02, 0.19, 0.19 | |
| Level of the inactive marker at D = 3, 8, 10, relative to D = 0 | 3.1, 3.4, 3.4 | 1.1, 1.0, 1.0 | H |
| Level of the first marker against sensed A, 0 to 8 | 0.98 to 1.88 | 0.5 throughout | |

In the neural policy the first marker hardly reports the state of the cell (its level varies less than twofold with A, where the second falls from 24.7 to 4.4), and release hardly depends on it. D raises the display of the inactive marker 3.4-fold, which the rule does not do. The neural response to C is shallower and its D window is lower, with a peak 1.6 times the slope at high D where the rule has 2.6 times.

Cutting each input in the tissue has the same effect in both policies with two exceptions (panels I to N, 24 matched worlds, late pole contrast in field units, neural then symbolic). Giving every cell the tissue-mean A removes the pole (2.81 to 0.23, 3.99 to 0.06). The tissue-mean C leaves it (3.34, 5.83), and C fixed at 1.5 removes it (0.04, 0.01). The tissue-mean reading of the inactive marker removes it (0.20, 0.07). Blocking D release in hours 0 to 7 lowers the early contrast from 4.3 to 1.3 and from 4.1 to 0.1, and a D pulse without direction at hour 8 restores 2.4 and 2.9. When the D commands read $D=0$, D stays below 0.4 and no pole lasts (0.25, 0.14). When they read $A=0$, D over hours 8 to 24 rises from 4.3 to 6.4 and from 3.9 to 7.9. The exceptions are these. The tissue-mean reading of the first marker leaves the neural pole (2.60) and removes the symbolic one (0.30): the rule needs the neighbor count and the neural policy does not. When only the marker commands read half the D, the neural late contrast rises from 2.81 to 6.03, and the symbolic one does not rise (3.24 against 3.99).

## The medium

The cells sit on a hexagonal lattice of spacing 0.49 within a radius of 1.47, in a periodic world of side 10 with a field grid of spacing $h=0.156$. Released ligand is deposited on the four grid cells under the releasing cell, then diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, with $(D_c,\mu_c)=(0.02,0.2)$ for A, $(0.2,0.2)$ for C and $(0.2,0.02)$ for D, in length² per hour and per hour. The screening lengths $\sqrt{D_c/\mu_c}$ are 0.32, 1.0 and 3.2: less than one cell spacing for A, two spacings for C, and more than the tissue for D. Because nothing is taken up, the level a cell senses is a sum over past releases,

$$A_i(t)=\sum_{\tau\ge1}\sum_j K_A(\tau)_{ij}\,q_j(t-\tau),\qquad C_i(t)=\sum_{\tau\ge1}\sum_j K_C(\tau)_{ij}\,q_j(t-\tau),$$

where $K(\tau)$ is the Green's function of deposition, $\tau$ hours of diffusion and decay on the grid, and sensing. A cell reads its own A at 3.11, 1.30 and 0.72 per unit released one, two and three hours earlier. The steady sums $G=\sum_\tau K(\tau)$ are 6.59 for a cell's own A, 1.64 from each touching neighbor and 0.41 from a second neighbor. For C they are 0.68, 0.56 and 0.40. If every cell releases one unit per hour, a cell senses $g_A=17.9$ of A and $g_C=9.34$ of C on average, so

$$g_A-1.9\,g_C=0.10 .$$

The weight of C in the rule cancels A for uniform release. D is read as a tissue mean, $\bar D(t)=\sum_{\tau\ge1}k_D(\tau)\,\bar q_D(t-\tau)$ with $k_D=3.25,\,2.62,\,2.19,\dots$ per unit released by every cell. Contact couples cells closer than 0.6 with weight $\omega_{ij}=1-d_{ij}/0.6$, which is 0.18 for touching cells. A cell has six such neighbors inside the disk and three or four at the rim. $U_i=\sum_j\omega_{ij}\sigma^{u}_j$ and $V_i=\sum_j\omega_{ij}\sigma^{v}_j$, and $W$ denotes $\omega$ with rows normalized to one, so that $\langle a\rangle_i=\sum_jW_{ij}a_j$.

Applied to the recorded replays, the kernels explain 99.9% of the variance of sensed A and C in the neural tissue. The tissue-mean D computed from the release history differs from the sensed mean by 0.9% (root mean square), and sensed D varies across cells by 15% of its mean (9% in the symbolic tissue).

## From a uniform disk to one pole

**Which patterns the feedback amplifies.** Take a uniform tissue with activity $\bar a$ and add a small pattern $v_i$. It changes release by $0.36\,F P\,v$ and the inactive share of the neighbors by $-Wv$. After one round (release, spread, sensing, response) the pattern returns as $Tv$ with

$$T=\beta\,\big[\,0.36\,F P\,(G_A-1.9\,G_C)+5.04\,W\,\big],\qquad \beta=\frac{0.8\,F\,\bar a(1-\bar a)}{\sqrt{1+\pi n^{2}/8}},$$

where $5.04=2\times2.52$ and the square root is the softening of the logistic slope by the rule's noise, whose amplitude $n=0.28+e^{-D}$ is 0.28 in the mature tissue. For the mature tissue ($F=1$, $P=1$, $\bar a=1/2$) this is $0.071\,(G_A-1.9\,G_C)+0.99\,W$. A pattern grows if its eigenvalue of $T$ exceeds 1. The eigenvectors on the disk are ordered by their number of poles (panel O).

| Feedback | Uniform | One pole | Two poles | Three poles |
|---|---:|---:|---:|---:|
| A alone | 1.34 | 1.08 | 0.84 | 0.68 |
| A and C | 0.00 | 0.62 | 0.64 | 0.58 |
| A, C and contact | 1.22 | 1.44 | 1.36 | 1.14 |

Each coupling removes one kind of pattern. A alone favors the uniform pattern, in which all cells switch together. C removes exactly that pattern, because it spreads: the eigenvalues of $G_C$ are 9.64 for the uniform pattern, 3.88 for one pole and 1.57 for two, against 18.8, 15.2 and 11.9 for $G_A$. Contact favors smooth patterns, with leading eigenvalues of $W$ of 1, 0.90, 0.73 and 0.56 for zero to three poles. The pattern that escapes C and is smooth enough for contact is one pole, whose two modes have gains of 1.44 and lie 93% within the two tissue coordinates. The uniform pattern, two poles and three poles also have gains above 1. The linear analysis ranks one pole first and does not exclude the others.

Three predictions follow and hold in both tissues. Without differences in the contact reading every gain is below 1 at maturity, and no pole lasts (panel R at zero, late contrast 0.06 in the model, 0.05 in the symbolic tissue and 0.14 in the neural tissue). With C held fixed the table becomes that of A and contact, 2.32, 1.96, 1.57 and 1.23, the uniform pattern wins, and all cells take one state. In the symbolic tissue they all release 0.46 per hour at $C=0$ and 0.03 at $C=1.5$, and the neural tissue also has no pole in either case (panel J). With every cell reading the tissue-mean C, only the uniform pattern is restrained and one pole has a gain of 1.96. The pole then forms sooner and purer in the model and the symbolic tissue (onset 6 and 7 h, dipole share 0.94 and 0.93 against 0.59 and 0.67) and is kept in the neural tissue (late contrast 3.34 against 2.81). C acts through its level in the tissue and not through its local differences.

Scaling each cell's contact differences by $\kappa$ gives a one-pole gain that rises from 0.62 at $\kappa=0$ to 1.44 at $\kappa=1$ at maturity, slightly faster than linearly, and crosses 1 near $\kappa=0.49$. This is a lower bound for keeping a pole. The late contrast at $\kappa=0.5$, 0.75, 1 and 1.5 is 0.4, 3.3, 3.6 and 4.8 in the model, 0.1, 2.5, 4.0 and 3.4 in the symbolic tissue and 0.4, 1.2, 2.8 and 7.7 in the neural tissue (panel R). The model loses the pole between 0.5 and 0.75. At 0.75 the late contrast is below 2 in 8 of 24 worlds in the model, 13 in the symbolic tissue and 21 in the neural tissue, so most neural worlds lose the pole between 0.75 and 1. The neural contrast keeps rising above $\kappa=1$, where the rule saturates.

**How fast a pattern grows.** A pattern that grows by a factor $g$ per hour is passed on with delays. A store or a marker transfers it with $\eta(g)=0.632/(g-0.368)$, release with $\rho(g)=0.368+0.632\,\eta(g)$, and the medium with $\hat G(g)=\sum_\tau g^{-\tau}K(\tau)$. The growth factor is the $g$ at which the leading eigenvalue of

$$T(g)=\beta\,\big[\,0.36\,F P\,\rho(g)\,(\hat G_A(g)-1.9\,\hat G_C(g))+5.04\,\eta(g)\,W\,\big]$$

equals 1. At maturity it is 1.13 per hour for one pole, 1.12 for two poles, 1.07 for the uniform pattern and 1.05 for three poles. Near the peak of $F$ ($F=2.13$ at $D=2$, with $\bar a=0.4$) and the noise of that hour, $n=0.42$, it is 1.78, 1.84, 1.75 and 1.75. D therefore decides the pace. In the model, $\bar D$ is 0.43, 1.1, 1.65 and 2.0 before decisions 1 to 4, $F$ is 1.08, 1.69, 2.05 and 2.13, and the one-pole growth factor is 1.12, 1.50, 1.63 and 1.50 (with $P=1$, which slightly overstates the first). All low-order patterns grow at nearly the same rate while D passes through its window. The seed is the first hour's noise: with all inputs zero, $a=\sigma(1.28\,\xi)$ has a standard deviation of 0.25, and the first moment of the released A over 37 cells is $0.368\times0.36\times0.25\times\sqrt{2/37}=0.008$. The first hour's asymmetry in the symbolic tissue has this size (root mean square 0.008; neural tissue 0.002). The median asymmetry grows per hour, between hours 1 and 4, by 1.83 in the neural tissue, 1.89 in the symbolic tissue and 1.76 in the model (panel P). The linear factors of 1.5 to 1.6 are lower because the rise of $F$ also multiplies the release of the pattern already present, and each hour adds noise. The asymmetry reaches about 0.1 at hour 8 and levels off between 0.13 and 0.16 after 10 to 12 h. The contrast of the A field reaches 2 only at 8 to 9 h (median onset 9 h neural, 8.5 h symbolic, 7.5 h model, panel Q), after A has accumulated over its lifetime of 5 h and the active cells have gathered on one side. The linear analysis gives the growth and not this onset time.

**D sets the timing.** While A is below 0.55 every cell produces D at 0.48 per hour, and above $\bar D=0.5$ production sustains itself at 0.35. $\bar D$ passes through the window of $F$ between hours 2 and 8 and settles at 6.7, where $F=1.16$. If D release is blocked for the first eight hours, A has by then closed the first source and D is too low for the second, so $L\approx0$, $P\approx0.25$ and $F\approx1$: the contrast of release is cut to a quarter and no pattern grows until D has crept up. The median onset is then 129 h in the model, 126 h in the symbolic tissue and 56 h in the neural tissue, where 14 of 24 worlds form a pole. A pulse of D without direction at hour 8, sensed at 3.1, restarts the sequence, with onset at 16, 13.5 and 15.5 h (panel L). Multiplying the D reading of the switch by $k$ moves the window in time. The early contrast (hours 8 to 24) at $k=0.25$, 0.5, 1, 2 and 4 is 2.2, 4.2, 4.1, 2.4 and 1.6 in the model, 1.8, 3.8, 4.1, 2.4 and 1.5 in the symbolic tissue and 3.0, 4.3, 4.3, 2.0 and 0.6 in the neural tissue (panel S). All three form the pole fastest when D is read at about its real scale. Giving every cell the tissue-mean D changes nothing in the model and little in the symbolic tissue, because D carries no direction.

**The saturated pole.** Once cells saturate, the tissue consists of an active domain releasing $q_{\rm on}=0.02+0.36\,F(\bar D)$ per hour and an inactive one releasing 0.02. Contact penalizes the boundary between them, and the shortest boundary across a disk is a straight front. A cell on the active side of the front and its counterpart on the inactive side have opposite contact terms, so the front moves until $A-1.9\,C$ on its two sides is equal and opposite. For a straight front that leaves a fraction $\phi$ of the cells active, $(G_A-1.9\,G_C)$ applied to the domain gives $+3.83$ on the active side and $-2.49$ on the inactive side at $\phi=0.41$, $+3.19$ and $-3.17$ at $\phi=0.49$, and $+2.10$ and $-3.92$ at $\phi=0.59$. The front rests at $\phi=0.49$ whatever the value of $F$: C stops the active domain at half the tissue. The A field of such a half disk has a pole contrast of $\Gamma=15.0$ per unit of release, so

$$\text{pole contrast}\simeq0.36\,F(\bar D)\,\Gamma=6.3\quad\text{at }\bar D=6.6 .$$

The median late contrast is 5.4 in the model and 5.5 in the symbolic tissue, and 5.5 in both among worlds with a pole. The estimate is high because the front is not sharp. In worlds that keep a pole 0.48 of the model cells are active and 0.45 of the symbolic cells are strong sources (they release more than half as much as the strongest cell). The same expression predicts how the contrast depends on the D reading: 11.1, 10.3, 6.3, 5.5 and 5.4 at $k=0.25$, 0.5, 1, 2 and 4, against medians of 11.1, 8.9, 5.4, 4.4 and 4.2 in the model and 10.6, 9.4, 5.5, 4.1 and 4.0 in the symbolic tissue. The neural tissue has 6.4, 7.9, 2.5, 4.5 and 0.1. It gains contrast when D is read lower, as predicted, and loses the pole when D is read four times higher, which the rule does not.

## Limits of the reduction

The reduced model keeps all 37 cells and the full kernels, and removes only the simulator and the spatial variation of D. Its agreement with the symbolic tissue tests the description of the medium. The explanation rests on the gain table, the growth factor and the front balance. These rank one pole first without excluding other patterns, give the growth in the first hours without the onset time, and overestimate the saturated contrast by about 15%. In the model and in both tissues about a third of the worlds end without a lasting pole (late contrast below 2 in 8 of 24 model worlds, 7 symbolic and 7 neural), as expected when the uniform pattern also has a gain above 1.

The neural policy departs from the rule in these respects.

- Its pole weakens with time. The median contrast peaks at 5.4 near hour 22 and falls to 2.1 by hour 192, while the symbolic tissue holds 5.4 (panel Q). In the rule the pole outlasts the peak of D because A, C and contact alone give one pole a gain above 1.
- The weakening acts through the markers. In the neural policy D raises the display of the inactive marker 3.4-fold (panel H), so inactive neighbors weigh more as D accumulates. When only its marker commands read half the D, its late contrast is 6.03 against 2.81 and 0.58 of its cells stay strong sources (panel N). When only its release commands read half the D, the pole is lost (0.62). The rule has no such term. A term of this kind with the probed shape (a rise at low D) stops the rule from forming a pole, and a later rise chosen to spare pole formation made the rule lose the pole when D is read at twice its level and when contact differences are scaled by 0.75. The term was therefore not adopted.
- In worlds that keep a pole a quarter of its cells (0.25) are strong sources, against 0.45 in the symbolic tissue and 0.49 for the front balance.
- It does not need the first marker. With that marker read as a tissue mean its late contrast is 2.6. The rule then has 0.30, because a cell at the rim has fewer neighbors and the rule corrects for that with the count.
- Its response to C is shallower, and its D window is lower and is followed by a loss of the pole when D is read four times higher.
- Its contrast rises to 7.7 when contact differences are scaled by 1.5. The rule saturates (3.4, model 4.8).
- It releases soluble B, a local and long-lived ligand that the rule does not use. With the B reading held at zero the onset is unchanged (10 h, 23 of 24 worlds), late A release rises from 0.12 to 0.77 per cell-hour and the dipole share falls from 0.85 to 0.34. B restrains late release. Hiding it does not stop the decline of the pole (late contrast 2.2).
- It needs D to rise together with A at the start. With the D reading held at 0.3, 1 or 2.5 from the first hour it releases almost no A, while the rule forms poles at held readings of 1 to 8 with onsets of 12.5, 11.5, 23 and 32 h (model 12, 11, 22 and 29 h).
- It recovers sooner from the D blockade (56 h against 126 h) but in fewer worlds, and it loses late contrast when every cell reads the tissue-mean D (1.6 against 2.8), which the rule does not (3.6 against 4.0).
- When its D commands read $A=0$, onset is delayed to 20.5 h and the late contrast falls to 0.9. The rule tolerates this (11 h, 3.0).

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Median onset of a pole (h) | 7.5 | 8.5 | 9 |
| Growth of release asymmetry per hour, hours 1 to 4 (linear analysis 1.5 to 1.6) | 1.76 | 1.89 | 1.83 |
| Late pole contrast, median of worlds (front balance 6.3) | 5.4 | 5.5 | 2.5 |
| Late pole contrast, mean of worlds | 3.6 | 4.0 | 2.8 |
| Fraction of cells active or strong sources, worlds with a pole (front balance 0.49) | 0.48 | 0.45 | 0.25 |
| Late contrast, tissue-mean reading of the inactive marker | 0.05 | 0.07 | 0.20 |
| Late contrast, tissue-mean reading of the first marker | 1.3 | 0.30 | 2.60 |
| Late contrast, contact differences × 0.75 | 3.3 | 2.5 | 1.2 |
| Late contrast, contact differences × 1.5 | 4.8 | 3.4 | 7.7 |
| Late contrast, tissue-mean C | 5.7 | 5.8 | 3.3 |
| Late contrast, C fixed at 1.5 | 0.01 | 0.01 | 0.04 |
| Onset with D blocked in hours 0 to 7 (h) | 129 | 126 | 56 |
| Onset with D blocked, then a pulse at hour 8 (h) | 16 | 13.5 | 15.5 |
| Early contrast at D reading × 0.25, × 1, × 4 | 2.2, 4.1, 1.6 | 1.8, 4.1, 1.5 | 3.0, 4.3, 0.6 |
| Late contrast at D reading × 0.5 (mean) | 6.4 | 6.5 | 6.7 |
| Late contrast, only the marker commands read D × 0.5 | 3.2 | 3.2 | 6.0 |
