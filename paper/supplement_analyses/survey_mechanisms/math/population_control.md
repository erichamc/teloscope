# Population control

A colony that starts from 1 to 48 cells must grow to 64 cells and hold that number while 0 to 24 cells are added or removed every 64 to 96 h. The extracted mechanism counts cells with two secreted ligands of different lifetime and decides who dies from what each cell senses at its own site. Every cell releases the long-lived, broad ligand D and the short-lived ligand C, so both rise with the census. D and C stop division. D also triggers death, and C adds to it, at a level that is low for a newcomer and high for a cell that has sat on its own A and B for a day. The symbolic policy is the revised rule, which differs from the registered one in the C term at death. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell senses the local levels and slopes of A, B, C and D and its contact $H$, the surface ligand of the cells it overlaps weighted by the overlap. Once per hour it sets the synthesis $p_X$, store decay $\delta_X$ and release rate $r_X$ of each ligand and draws a division and a death command. Each store follows the simulator's exact hourly update with $k=\delta+r$,

$$s'=s\,e^{-k}+\frac{p}{k}\,(1-e^{-k}),\qquad R=r\left[s\,\frac{1-e^{-k}}{k}+\frac{p}{k}\Big(1-\frac{1-e^{-k}}{k}\Big)\right],$$

where $R$ is the amount released in the hour. At constant rates the release settles at $q=p\,r/(\delta+r)$ per hour. A cell does not sense its stores, and division halves them.

**Sources.** The symbolic policy sets the twelve store rates as a clipped linear function of 14 features of $A$, $B$, $C$, $D$ and $H$. In a mature colony a resident releases $q_A=0.22$, $q_B=0.23$, $q_C=0.060$ and $q_D=0.157$ per hour. The D rates depend on sensed D (interaction 5). In cells of the first 42 h, raising sensed D from 0 to 6 lowers the release rate $r_D$ from 0.54 to 0.23 per hour and the store decay $\delta_D$ from 0.64 to 0.24 per hour, and raises synthesis $p_D$ from 0.29 to 0.39. In mature cells $r_D$ stays near 0.35 and $p_D$ rises from 0.09 to 0.40. A founding cell that senses little D therefore exports its store about twice as fast as it would at the mature D level of 4.9.

**Division** (interaction 2). A cell whose 21 h clock has run commands division with probability

$$b=\sigma\!\left[\frac{2.18+0.215\,B-D}{0.19}+3-20.67\,C\right]=\sigma\!\left[\frac{\theta_b-S}{w}\right],\qquad S\equiv D-0.215\,B+3.93\,C,$$

with $\theta_b=2.75$, $w=0.19$ and $\sigma$ the logistic function. $S$ is the quantity the division brake reads. D and C raise it and B lowers it. A cell can divide at most once per 22 h.

**Death** (interactions 3 and 4). A cell commands its own death with probability

$$h=\sigma\!\left[\frac{Z-\theta}{0.16}\right],\qquad Z\equiv D+2.0\,(C-0.16),$$

$$\theta=5.03+0.32\,(A-0.62)+0.32\,(B-6.29)-\big[P(H)-1.15\big]+Q-0.62,$$

with $P(H)=1.66\,H/(0.40+H)$ and $Q=\lVert 0.278\,\nabla A+0.118\,\nabla B\rVert$. $Z$ is the death signal: D, plus two units for each unit of C above 0.16, the level a daughter senses in a mature colony. A and B at the cell and their slopes raise the threshold $\theta$, and contact lowers it. Every cell also dies at the task's basal rate of 0.005 per hour. The C term was added after the probes of panel F. Its gain is the maximum-likelihood value for the neural death commands with sensed C replaced, and the other constants are those of the registered rule.

**The neural policy** has every one of these responses (panels C to H). Division falls to half at $D=4.09$ (symbolic 3.86). It is steeper in C than the symbolic rule: at $C=0$ the neural policy divides with probability 0.84 and the rule with 0.24. Raising sensed B from 3 to 12 raises the division probability of cells free to divide from 0 to 0.41 (symbolic 0.30), and hiding B from division lowers the late census from 63.7 to 51.9 cells (symbolic 63.9 to 48.4). The page does not give this response a panel. Daughters at their first decision reach half-maximal death at $D=5.17$ (symbolic 5.28) and cells older than 24 h at $D=6.94$ (symbolic 6.55). Raising a daughter's sensed C from 0 to 0.8 raises her death probability from 0.01 to 0.90 (symbolic 0.01 to 0.86), and that of a cell older than 24 h from 0 to 0.10 (symbolic 0.17). Raising a daughter's sensed B from 3 to 11 lowers her death probability from 0.83 to 0 (symbolic 0.74 to 0). The release rate of founding cells falls from 0.51 to 0.19 per hour as sensed D rises from 0 to 6 (symbolic 0.54 to 0.23). In 16 matched worlds, hiding D or C from the division decision alone raises births from 0.54 to 2.50 or 2.40 per hour (panel J; symbolic 0.52 to 2.64 or 1.79), hiding D from the death decision abolishes programmed death and hiding C lowers it from 0.25 to 0.12 per hour (K; symbolic 0.22 to 0 and 0.08), hiding A at death raises programmed deaths to 0.81 per hour and hiding contact lowers them to 0.13 (L; symbolic 0.64 and 0.08), and stopping D release lets the colony grow to 123 of the 128 cells the world holds (I; symbolic 119).

## The medium

Released ligand is deposited under the cell, then diffuses and decays, $\partial_t c=D_c\nabla^2c-\mu_c c$, on a periodic sheet of side $L=10$. The four ligands have $(D_c,\mu_c)=(0.02,0.2)$, $(0.02,0.02)$, $(0.2,0.2)$ and $(0.2,0.02)$ for A, B, C and D, in length² per hour and per hour. Their ranges $\sqrt{D_c/\mu_c}$ are 0.32, 1, 1 and 3.2 against a cell diameter of 1, and their lifetimes $1/\mu_c$ are 5 h for A and C and 50 h for B and D. There is no uptake and cells do not migrate.

**The sheet mean** of each ligand obeys an exact hourly map, because transport conserves the mean on a periodic sheet,

$$\bar X'=\Big[\bar X+\frac{1}{L^2}\sum_i R_{X,i}\Big]e^{-\mu_X},\qquad \bar X\to m_X\,q_X\,N,\quad m_X=\frac{e^{-\mu_X}}{L^2\,(1-e^{-\mu_X})} .$$

$m_X$ is 0.495 for B and D and 0.045 for A and C. The map reproduces every recorded hour of both tissues to within $5\times10^{-6}$. D therefore integrates the census over the last 50 h and C over the last 5 h (interaction 1).

**What a cell senses** is its own past release, read through the kernel $K_X(\tau)$ of diffusion and decay on the simulation grid, plus a share of the sheet mean,

$$X_i(t)=\sum_{\tau\ge1}K_X(\tau)\,R_{X,i}(t-\tau)+c_X\,\bar X\,\frac{N-1}{N} .$$

A cell that releases at a steady rate senses $P_X=\sum_\tau K_X=6.6$, 15.3, 0.68 and 1.68 per unit rate for A, B, C and D. The share $c_X$ is less than one because no other cell sits within one diameter. For cells scattered at random outside that distance, with those that would lie inside held at one diameter, $c_X=0.28$, 0.82, 0.90 and 0.99. Cells that had stayed 60 h at their site in the neural replays give 0.25, 0.74, 0.83 and 0.96. In a colony of 64 the cell's own release supplies 89% of its A and 37% of its B but only 21% of its C and 5% of its D (panel N). A and B are site signals, and B takes 50 h to build. C and D are colony signals.

**A newcomer** lacks the site signals. A daughter is born half a diameter from her mother. There she senses 24% of the mother's A and 48% of her B, on a steep slope, and overlaps the mother by half a diameter. Soft repulsion then separates the pair to one diameter, with the overlap falling to 0.4 of its value each hour, and moves the mother 0.25 off her own footprint. An added cell lands at a random position with empty stores. In the neural replays a daughter at her first decision senses $A=0.61$, $B=6.5$ and $H=0.89$, and a resident senses $A=1.60$, $B=8.2$ and $H=0.05$. The rule gives these $\theta=5.2$ and $\theta=6.5$. Both sense nearly the same D (4.4 and 4.8) and C (0.16 and 0.19), so nearly the same death signal $Z$. The colony holds $Z$ (4.4 for daughters, 4.8 for residents) a little below the newcomer threshold and far below the resident threshold, so fluctuations put a newcomer at risk and not a resident: 8% of daughters and 38% of added cells command death at their first decision, against 0.06% of residents per hour (symbolic tissue 12%, 23% and 0.05%).

## The colony: a set point for the census

The reduced model is a colony of cells that follow the symbolic rule and sense as described in the last section, with the task's clock, basal death, capacity and imposed changes. It contains no fitted parameter. Its steady state can be written in closed form.

**Set point.** Take $N$ identical residents with no contact. Each senses $X=q_X\,[P_X+c_X m_X (N-1)]$, so the brake reads

$$S(N)=S_0+s_N\,(N-1),\qquad s_N=c_Dm_Dq_D-0.215\,c_Bm_Bq_B+3.93\,c_Cm_Cq_C,$$

$$S_0=P_Dq_D-0.215\,P_Bq_B+3.93\,P_Cq_C .$$

Division balances loss when $f\,b=\ell$, with $f\approx0.8$ the fraction of cells whose clock has run and $\ell=0.005$ per hour the basal loss,

$$N^{*}=1+\frac{\theta_b+w\ln(f/\ell-1)-S_0}{s_N} .$$

The release rates $q_X$ follow from the rule at the levels the residents sense, which closes the calculation. It gives $q=(0.24,0.25,0.055,0.161)$, $s_N=0.078-0.022+0.009=0.065$ per cell, $S_0=-0.41$, $S^{*}=3.71$ and $N^{*}=64.1$. The late census is 63.7 in the neural tissue, 63.9 in the symbolic tissue and 64.8 in the simulated model colony. Residents of the neural tissue sense $S=4.77-0.215\times8.25+3.93\times0.186=3.73$. The set point is insensitive to the loss rate. At fixed release rates the census would move by $w/s_N=2.9$ cells per $e$-fold of $\ell$. The rates readjust and steepen the dependence of $S$ on $N$, so it moves by about 1.5, and doubling the loss lowers $N^{*}$ to 63.0. D contributes most of the slope $s_N$. B offsets about a quarter of it, and it contributes the negative offset $S_0$ through each cell's own B, so a cell on a long-held site divides at a higher D.

**D supply.** Multiplying D synthesis by $\sigma_D$ scales $q_D$, and the other rates adjust through the rule. The closed form gives 98, 95, 77, 55, 48 and 39 cells at 0.25, 0.5, 0.75, 1.25, 1.5 and 2 times the native synthesis (panel P). The symbolic tissue holds 90, 82, 73, 56, 50 and 40 cells and the neural tissue 81, 72, 69, 59, 53 and 47. The census falls with supply more slowly than $1/\sigma_D$ because C takes over the brake when D is scarce: at a quarter of the supply the model's residents sense $C=0.68$, against 0.18 natively. The neural census changes less than the rule predicts at both ends of the range.

**No D, and no D brake.** Without D release nothing restrains division or triggers death in the model, which fills the sheet (127 of 128 cells; neural 123, symbolic 119, panel I). With D hidden from division alone, every cell divides when its clock has run, so births rise to $N/22\text{ h}=2.9$ per hour for 64 cells. The neural tissue gives 2.50 and the symbolic tissue 2.64 births per hour, programmed deaths rise to 2.21 and 2.35 per hour, and the census stays at 63.2 and 67.5 (panels J and R). Death at the newcomer threshold alone holds the census, with five times the turnover. The model colony reproduces this state, with 62.7 cells, 2.39 births and 2.02 programmed deaths per hour. It needs the C term to do so. C follows the census within 5 h, so the death signal rises as soon as the colony overshoots. With D alone at death the model colony overshot, D then exceeded the resident threshold, and the census collapsed to a late mean of 46 cells.

**Founding.** While the colony grows, D lags the census by up to 50 h, so the brake engages late. Early release limits the lag: holding the release decision at the mature D reading lowers the D output of founding cells and raises the peak census before the first imposed change from 3.5 to 10.4 cells above 64 in the neural tissue and from 5.1 to 8.1 in the symbolic tissue (panel M). C at death acts in the same phase. At 24 h a colony of 40 cells senses $C=0.4$, twice the mature level, while D is still near 1. In its densest clusters $Z$ then exceeds the threshold of the least protected cells. Programmed death removes 6.4 cells per neural world and 5.6 per symbolic world in the first 64 h, and 0.1 and 0.2 with C hidden at death, which raises the overshoot to 5.1 and 6.2 cells. The model colony reproduces the mean approach to the set point for the first 20 h and then overshoots it, reaching 72 cells at 92 h, when the mean neural colony holds 63 (panel O). Its mean peak is 19 cells above 64, and 21 with the release held. It has 0.4 early deaths per world, because each of its cells senses the colony mean of C and D and it has no dense clusters. The model therefore predicts the direction and about half the size of the effect of early release in the symbolic tissue, and overestimates the overshoot itself fourfold.

**Disturbances.** Changes of at least 8 cells imposed on an established colony (at least 56 cells) were followed for 32 h (panel Q). After an addition of 14 cells on average, the neural tissue removes 5.8 of them in the first hour and 12.5 within 5 h, and the symbolic tissue 4.5 and 10.5. Both are within one cell of their starting census after 12 h. The model colony removes 9.8 in the first hour, the added cells that land in contact with a resident, then holds the remaining 4 for 12 h and falls 6 cells below its starting census by 32 h. After a removal of 16 cells the neural tissue regains half of them in 8 h and the symbolic tissue in 13 h. The model colony needs 15 h and then exceeds its starting census by 5 cells at 32 h, which neither tissue does. A colony below 56 cells keeps most added cells: over all additions, including those into founding colonies, the neural tissue still holds 8 of 16 added cells after 8 h.

## Limits of the reduction

The reduction keeps each cell's own site and replaces every other cell by the sheet mean. That is accurate for the steady state, where it gives the census, the level of the brake signal and the dependence on D supply. It fails for transients, in three ways. First, division is a steep function of $S$ ($w=0.19$, against $S^{*}=3.7$), and cells of the tissue differ in what they sense from their neighbors. The cells with the lowest $S$ respond first, so the tissue starts to refill a gap within hours, before the sheet mean has moved. Second, contact in the model relaxes freely, to 0.4 of its value each hour. In the tissue a daughter is pushed into third cells and stays in contact for several hours (her contact falls from 0.89 at birth to 0.32 at 3 h, where the overlap of a free pair would fall to 6% of its first value), so crowded newcomers keep dying after the first hour and at a lower D. Third, cells of the tissue are displaced by their neighbors' divisions and sense less of their own B than a stationary cell (8.2 against 10.2 at the set point), which the model colony does not capture. The neural policy departs from the symbolic rule in degree: its division is steeper in D and in C (a width near 0.13 against 0.19, and 0.84 against 0.24 at $C=0$), its residents tolerate more D, its response to hidden A at death is larger, and its census is less sensitive to D supply. Division constants taken from the neural responses were tested. They bring the births freed by hiding C close to the neural value, but the colony then settles 0.07 lower in D, and because death is steep in D its programmed deaths fall by half. The registered division rule was kept.

| Quantity | Reduced model | Symbolic tissue | Neural tissue |
|---|---:|---:|---:|
| Late census (cells) | 64.1 closed form, 64.8 colony | 63.9 | 63.7 |
| Brake signal $S$ at the set point | 3.71 | 3.72 | 3.73 |
| Census at 0.5 and 2 times the D supply | 95, 39 | 82, 40 | 72, 47 |
| Census without D release | 127 | 119 | 123 |
| Births per hour, native | 0.46 | 0.52 | 0.54 |
| Programmed deaths per hour, native | 0.15 | 0.22 | 0.25 |
| Births per hour, D hidden at division | 2.9 closed form, 2.4 colony | 2.64 | 2.50 |
| Census, D hidden at division | 62.7 | 67.5 | 63.2 |
| Census, D hidden at death | 66.9 | 65.7 | 66.8 |
| Programmed deaths per hour, C hidden at death | 0.10 | 0.08 | 0.12 |
| Census, B hidden at division | 48.2 | 48.4 | 51.9 |
| Programmed deaths in the first 64 h (cells) | 0.4 | 5.6 | 6.4 |
| Peak above 64 before the first change (cells) | 19 | 5.1 | 3.5 |
| The same with release held at the mature reading | 21 | 8.1 | 10.4 |
| Cells lost in the first hour after adding 14 | 9.8 | 4.5 | 5.8 |
| Cells lost within 5 h after adding 14 | 10.2 | 10.5 | 12.5 |
| Hours to regain half of 16 removed cells | 15 | 13 | 8 |
