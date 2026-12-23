# Spot spacing

A fixed sheet of 127 cells must hold as many spots as possible with no two spots touching. The extracted mechanism is a competition for sites that is settled by seniority. Each cell displays a contact marker of its fate, and the marker grows with the time the cell has held that fate. A non-spot claims the spot fate unless a neighbor displays spot marker. A spot withdraws when a neighbor displays much spot marker, so of two touching spots the newer one leaves. Marker on non-spot neighbors, which is scarce in a young sheet and ample in an old one, acts three times: it protects a spot that has no spot neighbor, it raises the spot marker needed to evict a spot, and it speeds the claim of a free non-spot. On the contact graph of the sheet these rules overfill the sheet, prune it within two hours, and refill it to a jammed pattern of about 33 isolated spots, which rare withdrawals then pack slightly tighter. The symbolic policy of this section is the rule revised against the probed responses of the neural policy. Panel letters refer to the task page of Fig. S_survey_mechanisms.

## The cell

A cell touches the cells within a reach $\rho=0.81$ of its center and reads two sums over them once per hour,

$$a_i=\sum_{j\sim i}w_{ij}\,\sigma^{\rm N}_j,\qquad b_i=\sum_{j\sim i}w_{ij}\,\sigma^{\rm S}_j,\qquad w_{ij}=1-\frac{d_{ij}}{\rho},$$

where $\sigma^{\rm N}_j$ and $\sigma^{\rm S}_j$ are the non-spot and spot markers displayed by neighbor $j$ and $d_{ij}$ is the distance between centers. The cell then draws its fate for the next hour. The symbolic policy sets two probabilities. A non-spot claims the spot fate with probability

$$c(a,b)=\begin{cases}c_0(a)=0.25+0.25\,\dfrac{a^{2}}{4.8^{2}+a^{2}}, & b<0.1\\[2mm] \varepsilon=0.0013, & b\ge 0.1,\end{cases}$$

and a spot withdraws with probability

$$q(a,b)=q_0(a)+\big[q_{\max}-q_0(a)\big]\frac{b^{n}}{K(a)^{n}+b^{n}},\qquad q_0(a)=0.0014+\frac{0.1625}{1+(a/1.1)^{1.5}},\qquad K(a)=0.68+0.009\,a,$$

with $n=3.19$ and $q_{\max}=0.994$. All secretion is zero. The six interactions of panel B are the terms of these two functions: spot marker stops a claim (interaction 1, the step in $c$), spot marker makes a spot withdraw (2, the Hill term), the reading grows with the neighbor's tenure (3, through $\sigma^{\rm S}$, next section), non-spot marker lowers the withdrawal of a spot with no spot neighbor (4, the term $q_0$), non-spot marker raises the half-point of eviction (5, the term $K$), and non-spot marker speeds the claim of a free non-spot (6, the term $c_0$).

The neural policy shows the six interactions. The constants of $q_0$, $K$ and $c_0$ were set from its probed responses (panels E, H and J), so those panels test the form of each function and not its scale. The exception is the amplitude of $q_0$, which was kept from the earlier rule because it matches panel I. The other interventions and all tissue quantities are tests.

- **Claim (C, D).** In the simulated sheets a non-spot whose reading is the first that a new spot gives ($0<b<0.5$) claims at 0.41% per hour under the neural policy (1,188 cell-hours) and at 0.13% under the rule. With the spot reading replaced on 2,000 recorded states of non-spots beside a spot, the mean neural claim falls from 0.18 to 0.002 per hour and is halved at $b=1.0$. That mean mixes two kinds of state. Where the spot marker comes from one side (370 states), the neural claim is 0.7% per hour even at $b=0.01$. Where spots lie on opposite sides (608 states), it is 0.47 per hour at $b=0.01$. The neural policy therefore detects a spot neighbor through the direction of the spot marker as well as through its amount. The rule reads only the amount, and its step at 0.1 lies below every reading that a spot neighbor gives (0.33 or more), so the two agree in the sheet and differ in panel C up to $b\approx2$, because the probed states include cells with spots on several sides. Hiding the spot reading from the claim leaves 12.4 isolated spots of 33.4 in the neural sheet and 8.3 of 33.9 in the symbolic sheet.
- **Withdrawal beside a spot (E, F).** The neural response rises to 0.99, from 0.13 in a young sheet and 0.02 in an old one. Its half-point is $b_{1/2}=0.69$ on states with $a<5$ (482 states, young sheet) and $1.83$ on states with $a>100$ (85 states, old sheet). The rule gives 0.69 and 1.72 on the same states. With both readings replaced on 1,000 recorded states, the neural half-point is 0.57, 0.80, 1.37 and 2.20 at $a=0$, 13, 80 and 150, and the rule gives 0.61, 0.81, 1.41 and 2.04. Hiding the spot reading from withdrawal leaves 4.1 isolated spots in the neural sheet and 6.0 in the symbolic sheet.
- **Seniority (G).** In 48 archived encounters of a new and an old spot in 12 neural worlds, the old spot withdraws with probability 0.14% and the new one with 99.3%. Giving each cell the other's marker for one decision reverses this to 99.3% and 0.14%. The rule gives 0.16% and 99.3% on the same spot readings with $a=100$. After four forced claims beside each of 48 old spots, 44 kept their fate under the neural policy.
- **Protection of a lone spot (H, I).** The neural withdrawal probability of a spot with no spot neighbor falls from 0.127 at $a=0$ to 0.0015, and is halved at $a=1.7$. It keeps a tail: 0.017 at $a=5$, 0.006 at $a=13$ and 0.003 at $a=22$. The rule gives 0.017, 0.005 and 0.003. At $a=0$ the rule gives 0.164. Hiding the reading raises the loss of lone spots from 0.13% to 16.2% per hour in the neural sheet and from 0.16% to 15.9% in the symbolic sheet, which is why the rule keeps the larger value.
- **Faster claims (J).** The neural claim of a non-spot with no spot neighbor rises from 0.23 to 0.50 per hour as the non-spot reading grows, half-way at $a=5.0$ (2,000 recorded states). The rule rises from 0.25 to 0.50, half-way at 4.8. Hiding the reading from claims lowers the claims of free cells after hour 128 from 0.55 to 0.32 per hour in the neural sheet and from 0.47 to 0.26 in the symbolic sheet.

The neural policy also releases secreted ligands, and the symbolic policy does not. Setting every release to zero changes the number of isolated spots in the neural sheet by $-0.7$ (95% interval $-1.4$ to $-0.1$, 12 worlds).

## The tissue

**Contact graph.** The cells start on a hexagonal disc of six rings: 127 sites, 342 contacts, 91 sites with six neighbors, 30 with four and 6 with three. No cell moves by itself. The initial spacing $d=0.513$ is less than a cell diameter (0.54), and repulsion relaxes it to 0.540 by hour 128, so the contact weight falls from $w=0.367$ to $0.333$. Second neighbors lie at $\sqrt3\,d\ge0.89>\rho$ and never touch. Every reading is therefore a sum over nearest neighbors with one common weight.

**Marker clock.** The task, not the policy, sets the markers. A cell produces the marker of its fate at one unit per hour and loses it only through the simulator's floor on turnover, $k_{\min}=0.01$ per hour. A cell that changes fate starts with no marker. A cell that has held its fate for $\tau$ hours therefore displays

$$\sigma(\tau)=100\,\big(1-e^{-\tau/100}\big)\approx\tau .$$

Four consequences carry the mechanism.

1. *A new spot is invisible for one hour.* A cell that claims at decision $t$ displays nothing at $t+1$ and $\sigma(1)=1.0$ at $t+2$. Its neighbors read $b=w\,\sigma(1)=0.36\ge0.1$ only from $t+2$, so a free site and its free neighbors each get two chances to claim before any of them is blocked.
2. *Readings are asymmetric.* Of two touching spots with tenures $\tau_{\rm old}>\tau_{\rm new}$, the new one reads $w\,\sigma(\tau_{\rm old})$ and the old one reads $w\,\sigma(\tau_{\rm new})$. The Hill term makes the new one withdraw first.
3. *The non-spot reading measures the age of the neighborhood.* A cell with $k$ non-spot neighbors of tenure $\tau$ reads $a=k\,w\,\sigma(\tau)$: about 2.4 at the third decision, 40 after a day and 148 late in the episode. A young sheet therefore evicts at a small spot reading ($K=0.70$) and claims at a low rate ($c_0=0.30$). An old sheet evicts only at a large one ($K=2.0$) and refills at the high rate ($c_0=0.50$).
4. *Protection is saturated in an old sheet.* A lone spot after hour 32 reads $a$ between 50 and 169 (5th to 95th percentile, bar in panel H), so $q_0$ is 0.0019 to 0.0015 per hour.

**Reduced model.** The two response functions, the graph and the clock define a Markov chain on the fate and tenure of each site. The only measured input is the spacing $d(t)$, which is the same in every world and does not depend on the policy. The model is simulated on 2,000 sheets (600 to 1,000 for the scans of panels P and Q). No parameter is fitted to a tissue.

## Spots that do not touch

**Overshoot.** All cells start as non-spots with no marker and claim with probability $c_0(0)=0.25$ at the first decision. At the second decision the new spots are still invisible. A cell with six neighbors reads $a_1=6\times0.75\,w\,\sigma(1)=1.63$ from those that stayed non-spots, so a non-spot claims with $c_0(a_1)=0.276$ and a new spot, whose protection is still weak, withdraws with $q_0(a_1)=0.059$. The number of spots at hour 2 is

$$N_2=127\,\big[c_0(0)\,(1-q_0(a_1))+(1-c_0(0))\,c_0(a_1)\big]=56.1 .$$

The model has 55.6 spots at hour 2 and 3.1 isolated. The symbolic sheet has 55.4 and 3.3, and the neural sheet 54.5 and 3.7 (panel K).

**Pruning.** A spot that touches $m$ spots of age $\tau$ reads $b\approx m\,w\,\tau$ and withdraws with probability one half once

$$\tau_{1/2}=\frac{K(a)}{m\,w}.$$

At hour 2 a spot touches $m=0.44\times5.4=2.4$ spots on average and reads $a=2.4$, so $K=0.70$ and $\tau_{1/2}=0.8$ h: touching spots leave as soon as they see each other. At the third decision a spot that sees $m=1$, 2, 3 or 4 spots of its own age withdraws with probability 0.14, 0.54, 0.80 or 0.91. Two touching spots of equal age withdraw independently, both in the same hour with probability $q^2$, so pruning overshoots. The model falls from 55.6 spots at hour 2 to 44.4 at hour 3 and 28.0 at hour 4, the symbolic sheet to 44.3 and 27.9, and the neural sheet to 38.0 and 28.7. All three have their fewest spots at hour 4. The neural sheet loses more spots in the first of the two hours, because at equal summed reading it withdraws sooner when spot marker comes from several sides (half-point 0.21 against 0.98 from one side, on states with $a<5$), which the rule does not read.

Free sites then claim again at $c_0\approx0.3$ to 0.4, again with one invisible hour, so some new spots touch and a second, smaller round of pruning follows. The model and the symbolic sheet rise to 36.1 and 36.5 spots at hour 7 before settling at 33. The neural sheet rises to 33.1 without this rebound. Its free cells claim more slowly when their neighbors have just changed fate (0.13 per hour at $0<a<1$, 297 cell-hours, against 0.25 in the rule).

**The same sheet held old (L).** If every spot that reads spot marker is given $a=100$, the reading of an old sheet, the half-point becomes $K=1.58$ and $\tau_{1/2}=1.8$ h. The model then has 57.3 spots at hour 3 and its fewest at hour 6. The symbolic sheet has 57.9 and the neural sheet 54.1 spots at hour 3 (from 45.1 and 38.9 intact, 12 worlds), and both have their fewest at hour 6. The number of isolated spots after hour 128 does not change (neural $+0.0\pm0.8$, symbolic $-0.1\pm1.0$). Interaction 5 therefore sets when the sheet is pruned, not what pattern it reaches.

**The jammed pattern.** A spot that survives pruning is older than every later claimant beside it. Such a claimant reads $w\,\sigma(\tau_{\rm old})$, which exceeds $K$ within a few hours, and leaves. Later claims can therefore succeed only on sites with no spot neighbor, and the sheet converges to a pattern in which no two spots touch and every non-spot touches a spot. On this graph such patterns hold between 22 and 43 spots. Which one is reached depends on the order of claims. If sites claimed one at a time in random order and never withdrew, the sheet would hold $32.0\pm1.5$ spots (mean and standard deviation over orders), a density of 0.252. The same filling on an unbounded lattice gives 0.231. The disc is denser because its rim sites have fewer neighbors. The model has 32.5 isolated spots in hours 25–32, the symbolic sheet $32.6\pm0.6$ and the neural sheet $32.5\pm0.7$ (95% intervals, 24 worlds, panel M). Parallel claims followed by pruning therefore reach nearly the same number as one-by-one filling.

**Spacing.** The fraction of sites at each lattice distance from a spot that are themselves spots is 0 at distance 1, peaks at $\sqrt3$, falls below the mean density of 0.27 at 2 and $\sqrt7$, and is slightly above it at 3 (panel N). The model gives 0.48, 0.25, 0.18 and 0.31 at distances $\sqrt3$, 2, $\sqrt7$ and 3. The symbolic sheet gives 0.48, 0.26, 0.18 and 0.30, and the neural sheet 0.49, 0.24, 0.18 and 0.31.

**How long a spot stays isolated.** In the jammed pattern every non-spot touches a spot and claims at the rare rate $\varepsilon$. An isolated spot with $k$ neighbors stays isolated for another hour if it does not withdraw and none of its neighbors claims, so the fraction that stays isolated without a break for $t$ hours is

$$S(t)=\Big\langle\big[(1-q_0)(1-\varepsilon)^{k}\big]^{t}\Big\rangle,$$

averaged over the spots of the pattern (mean $k=5.2$), with $q_0=0.0015$ at the late reading $a=148$. This gives $S(32)=0.77$, and $(1-q_0)^{32}=0.953$ when claims beside spots are blocked. The symbolic sheet gives 0.76 and 0.948. The neural sheet gives 0.72 and 0.957 (panel O). Its lower intact value follows from its higher rate of claims beside a spot: with 0.0019 in place of $\varepsilon$ the formula gives 0.69. A claim beside a spot rarely costs the old spot its fate. The claimant reads $w\,\sigma\ge9$ beside a spot older than 32 h and withdraws with probability 0.986 or more at its first decision, so the conflict lasts 1.01 h. At that decision the old spot does not yet see the claimant. Only if the claimant survives it does the old spot read 0.33 and withdraw with probability 0.006. Counting all late conflicts, including those beside younger spots, the mean duration is 1.27 h in the model, 1.21 h in the symbolic sheet and 1.15 h in the neural sheet, and every old neighbor keeps its fate in 93.8%, 94.8% and 95.6% of them.

**Withdrawal packs the pattern.** When an isolated spot $i$ withdraws, it frees itself and those neighbors that touch no other spot. If $i$ or a freed neighbor that touches all the others claims next, the number of spots is restored. If two freed neighbors that do not touch each other claim, the number rises by one. It cannot fall, and the reverse step needs two withdrawals at once. Rare withdrawals therefore ratchet the number upward. The model rises from 32.5 isolated spots in hours 25–32 to 33.6 in hours 193–256. The symbolic sheet rises by $1.1\pm0.4$ and the neural sheet by $0.9\pm0.5$ (panel M). With the lone withdrawal set to zero the model stays at 32.6, the symbolic sheet at 33.3 and the neural sheet at 32.0.

Each withdrawal also costs time. In an old sheet the site waits $1/c_0=2$ h for a claim, and the new spot may share its invisible hour with a second claimant, so a withdrawal removes an isolated spot for $T_r\approx3$ h. When withdrawals are frequent the neighbors are young, $c_0$ falls toward 0.25 and $T_r$ rises toward 5 h. With a lone withdrawal rate $q_0$ imposed for the whole episode,

$$N_{\rm iso}(q_0)\approx\frac{N_J+\Delta(q_0)}{1+q_0\,T_r},$$

where $N_J=32.5$ is the jammed number and $\Delta$ the gain from packing, which grows with $q_0$ and saturates. The number therefore has a maximum. The model gives 32.6 at $q_0=0$, a maximum of 34.7 at 1.1 to 1.7% per hour, 32.1 at 5%, 21.1 at 15% and 11.0 at 40% (the formula with $N_J+\Delta=35$ gives 21.1 at 15% for $T_r=4.4$ h). Imposing the rate on spots with no spot neighbor gives 33.3, 35.0, 34.8, 32.4, 21.5 and 11.0 in the symbolic sheet at 0, 0.5, 1.5, 5, 15 and 40% per hour, and 32.0, 34.0, 34.3, 32.0, 22.0 and 12.0 in the neural sheet (panel P). The rule's own rate of 0.15% per hour is below the maximum.

The refill time depends on interaction 6. With the non-spot reading also hidden from claims, free cells claim at 0.25 per hour, $T_r$ is 5 h throughout, and the model predicts 28.5 isolated spots at 5% per hour and 18.9 at 15%. The symbolic sheet gives 29.0 and 19.3, and the neural sheet 29.1 and 19.7 (open circles in panel P, a loss of $2.9\pm1.5$ and $2.3\pm0.7$ spots from the neural sheet with intact claims). In the undisturbed sheet, where withdrawals are rare, hiding the reading from claims changes the number by $-0.8\pm0.8$ in both sheets.

**Weakening the protection.** Multiplying the non-spot reading of spots by $s$ raises $q_0$ and lowers $K$ toward their values in a young sheet. Because $a$ is 50 to 170 and $q_0$ falls off as a power of $a$, the lone withdrawal rises gradually: the model predicts 33.8 isolated spots at $s=0.5$, 35.5 at 0.1, a maximum of 35.9 at $s=0.055$ where turnover packs the pattern fastest, 34.1 at 0.03, 22.2 at 0.01 and 19.2 at $s=0$ (panel Q). The symbolic sheet gives 33.9, 33.5, 34.0, 35.3, 34.4, 22.8 and 19.2 at $s=1$, 0.5, 0.25, 0.1, 0.03, 0.01 and 0. The neural sheet gives 33.4, 33.8, 34.1, 35.4, 36.4, 27.0 and 20.3. The two sheets agree down to $s=0.1$, where lone spots are lost at 0.53% (symbolic) and 0.50% (neural) per hour. Below that the neural sheet keeps more spots. Its lone spots are lost at 2.4% per hour at $s=0.03$ and 8.5% at $s=0.01$, against 3.1% and 12.5% in the symbolic sheet.

## Limits of the reduction

The model takes the symbolic response functions as given. They follow the neural responses in the two sums $a$ and $b$, and the neural policy also reads the direction of each marker. Three differences follow. First, the neural policy blocks a claim whenever spot marker comes from one side, whatever its amount, so its response to the amount alone (panel C) is graded where the rule has a step. Second, it evicts sooner when spot marker comes from several sides, so it loses 5 more spots than the rule in the first hour of pruning. Third, at the smallest readings ($a<1$, neighbors that have just changed fate) it claims more slowly and withdraws less than the rule, so it shows no rebound after pruning and keeps more spots when protection is cut to 1% or 3%. An old spot that reads a one-hour-old spot beside it ($b=0.33$) withdraws with 6% under the neural policy (96 cell-hours) and 0.7% under the rule. The neural policy also claims beside a spot at 0.19% per hour, against 0.15% in the symbolic sheet, which shortens unbroken isolation (0.72 against 0.76 over 32 h). Setting $\varepsilon$ to the 0.20% that the neural policy shows on recorded states overshoots (0.67 on 12 development worlds, with 0.51 touching pairs against 0.39), so $\varepsilon$ was left unchanged. The model treats every contact as equal and ignores the released ligands, which change the neural count by less than one spot. It does not predict which of the many jammed patterns forms, only its statistics. The largest pattern on this graph holds 43 spots. Neither policy approaches it within an episode, since packing proceeds by about one spot per 200 h.

| Quantity | Reduced model | Symbolic sheet | Neural sheet |
|---|---:|---:|---:|
| Spots at hour 2 | 55.6 | 55.4 | 54.5 |
| Spots at hour 3 | 44.4 | 44.3 | 38.0 |
| Hour of fewest spots after pruning | 4 | 4 | 4 |
| The same with spots held at the reading of an old sheet | 6 | 6 | 6 |
| Spots at hour 7 | 36.1 | 36.5 | 33.1 |
| Isolated spots, hours 25–32 | 32.5 | 32.6 | 32.5 |
| Isolated spots, hours 129–256 | 33.4 | 33.6 | 33.3 |
| Rise from hours 25–32 to 193–256 | 1.0 | 1.1 | 0.9 |
| Fraction of sites at distance $\sqrt3$ from a spot that are spots | 0.48 | 0.48 | 0.49 |
| Isolation unbroken for 32 h | 0.77 | 0.76 | 0.72 |
| The same with claims beside spots blocked | 0.953 | 0.948 | 0.957 |
| Duration of a late conflict (h) | 1.27 | 1.21 | 1.15 |
| Isolated spots, lone withdrawal 0, 1.5, 15% per hour | 32.6, 34.7, 21.1 | 33.3, 34.8, 21.5 | 32.0, 34.3, 22.0 |
| The same at 5 and 15% with claims blind to non-spot marker | 28.5, 18.9 | 29.0, 19.3 | 29.1, 19.7 |
| Isolated spots, non-spot reading × 0.1, × 0.03, × 0 | 35.5, 34.1, 19.2 | 35.3, 34.4, 19.2 | 35.4, 36.4, 20.3 |
