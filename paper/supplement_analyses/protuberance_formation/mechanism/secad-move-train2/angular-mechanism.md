# How cells keep a long bud alive and attached

**A cell at the end of the bud needs two things.** It must survive long enough to divide, and living cells behind it must keep a path to the base. Both depend on which neighbors supply a short-range signal. The learned cells also sense a second signal that spreads ten times farther. Comparing the directions of the two gradients lets cells with similar amounts of support have very different chances of surviving. This spatial choice matters even when we restore the expected number of deaths to its ordinary value every hour. The outer population can then renew itself while neighboring stalk cells remain available to carry it.

The [executable equations](extension-policy.md) specify one reconstruction. The interactive guide and paired replays show cells growing from a flat sheet. All results in this account are for the simulated two-signal policy used in the requested movie. Native cell mechanics, cell-cycle times, reward, capacity and field kinetics are shared across controllers.

## How the sheet picks a site

The twenty growing founders divide as their cell cycles permit. Differences in the timing and placement of divisions create small thickness fluctuations along the sheet. The short signal pulls cells toward close neighbors. The broader signal drives cells away from a larger region behind them. In a steady, locally straight band of thickness \(w\), the edge gradient produced by uniformly distributed sources of strength \(q\) is proportional to \(q[1-\exp(-w/\ell)]/\sqrt{Dk}\), where \(\ell=\sqrt{D/k}\). Let \(F(w)\) be outward steering from the broad gradient minus inward steering from the short one. Then \(F'(w)\delta w\) gives the change in steering of a slightly thicker patch. With strong close attraction and stronger integrated long-range repulsion, a bump first has a restoring drive. Division can take it past the point where \(F'\) changes sign. The stronger outward drive there amplifies an existing thickness difference. Local attraction draws nearby cells after the tip. The two diffusion lengths are 0.316 and 3.162 world units, compared with a 0.5-unit cell diameter. The band calculation explains a local transition. Bud number and spacing depend on lateral competition and the developing field geometry. [Band calculation and limits](robust-growth.md)

## Why an established tip can run out of cells

In 39 established buds, the original actor requested division throughout the tissue. In the next 24 hours, 67% of mothers were in the sheet and 6.6% in the uppermost distal unit. An apex cell was modestly more likely to divide than a stalk cell and much less likely to die. Lower mortality accounted for 78% of the apex's local reproductive advantage over the stalk. Blocking division anywhere above depth four reduced six-unit extension from 28/39 to 1/39, even though the buds still spent 93% of their remaining time above the 4.05 threshold. Movement from below and division near the tip both supplied the outer population. Spatial map, checkpoint readouts and paired regional interventions

Count the attached cells at depth greater than four world units from the basal row. Two cells can be part of the same attachment path when their centers are at most 0.55 units apart. For these distal cells,

\[
\Delta N=B-D+J_{\rm daughter}+J_{\rm move}+J_{\rm attach}.
\]

Here \(B\) counts realized new daughters of distal mothers, \(D\) counts actual deaths, and the three signed fluxes account for daughter placement, movement across the depth boundary and changes of attachment. Depth is used only by the observer. A simulated cell cannot read its position in the tissue.

On 64 fresh starts, 58 learned buds and 54 earlier symbolic buds reached an excess height of 4.05. In the following 24 hours the learned outer population admitted 2.80 daughters and lost 1.44 cells per 100 distal cell-hours. In the earlier symbolic tissue the corresponding rates were 2.22 and 3.34. Local net reproduction therefore changed sign, from +1.36 to −1.12 per 100 cell-hours. About 77% of this difference came from mortality. The earlier tissue can bring cells outward, yet keeps too few of them alive to build the next generation. Replacing just the outer cells’ death response with the earlier one abolished six-unit growth in all 58 learned buds, down from 29. The reciprocal exchange restored it in 12 of 54 earlier symbolic buds, up from zero. These are swaps between controllers at a shared established state. Exact cell-identity accounting and held-out controls

## What the cell can read in the two gradients

Fix the two concentrations and the two gradient lengths. The remaining information is the angle between the directions in which the two concentrations increase. For an identified learned cell at depth 5.38 with three neighbors, the observed separation was about 24°. Its hourly death probability was 0.18%. Rotating the gradients to a right angle while preserving both levels and both steepnesses raised its risk to 97.5%. This is a controlled comparison at one chemical state. The angle that signals danger changes with the other inputs. In exploratory tests mirror averaging retained high growth. A narrower fate readout using only the signed short slope along the broad gradient, \(u=\nabla a\cdot\nabla d/|\nabla d|\), also retained much collective growth despite missing parts of individual cells’ angular response curves. Single-cell response curves and alternatives

One can decompose any such death rule without selecting a parametric curve. Holding concentrations implicit, write its hourly death log odds as \(L(g,b,\theta)\). Define

\[
L_{\rm sep}=L(g,0)+L(0,b)-L(0,0),\qquad
\bar L=\frac1{2\pi}\int_0^{2\pi}L(g,b,\phi)\,d\phi .
\]
\[
L=L_{\rm sep}+\underbrace{(\bar L-L_{\rm sep})}_{\text{joint effect of the two strengths}}+
\underbrace{(L-\bar L)}_{\text{effect of their actual directions}} .
\]

We removed each term independently. For a target expected death count \(M=\sum_{i\,\mathrm{alive}}\sigma(L_i)\), a common offset \(\lambda\) was chosen so that \(\sum_i\sigma(L_i^{\rm altered}+\lambda)=M\) on each fork’s own current tissue. Only the experimental control gets this tissue-wide information. Each cell still samples a death event with its assigned probability.

| Learned tissue on 48 new starts | Time with a tall attached bud | Runs reaching six |
|---|---:|---:|
| Ordinary | 44.5% | 20/48 |
| Remove the angle effect and restore the expected death count | 16.9% | 0/48 |
| Remove the joint-strength effect and restore the expected death count | 42.4% | 27/48 |

The two terms serve distinguishable functions. Joint sensing of strength protects the tissue against excessive total turnover. Correcting aggregate mortality could substitute for that contribution in this test. Bearing assigns death risk to particular cells. A common correction left the directional deletion with a 27.6-point loss of tall time, 95% paired interval 19.9–34.8 points. The curve at one right angle illustrates a capacity of the policy; the surgery establishes a requirement for *some* spatially selective use of bearing. Preregistered experiment and uncertainty

## How secretion closes the feedback

A cell that secretes short signal changes the probability that it and a near neighbor will live and subsequently supply more signal. The amount available to each recipient has the form \(a_i(t)=\sum_{j,s<t}K_a(x_i(t)-x_j(s),t-s)J_j(s)\), where \(J_j\) is actual mass exported from a finite intracellular store and \(K_a\) is the native diffusion-and-decay propagator. Thus equal total secretion can yield different survival landscapes. In 12 development starts, an exposed tip cell received roughly half its short concentration from its own secretion history. Neighbor contributions, self supply and physical displacement all enter this reading. Direct reconstruction of field histories

A second analysis followed each emitter’s lifetime flux as cells moved and slots were reused. In 5,351 attached distal cell-hours following first establishment, about 41% of the short reading was self-derived. With all signals present the mean expected hourly death risk was 1.3%. Recomputing only the focal cell’s fate after removing its own short signal raised the risk to 22.8%. Removing the other growing cells’ short contributions while preserving its own raised it to 62.9%. This identifies an immediate self-survival feedback and a larger contribution from mutual support in these neighborhoods. It does not show that the cell estimates its own contribution, or establish the final bud height after a chronic secretion change. Emitter-resolved counterfactuals

The wider signal affects the short-source response to a local shortage. When we weakened that information, changing each sender’s share mattered more than changing the total. On 48 paired starts, giving altered senders the ordinary total yielded 4.0% tall time in the learned tissue and 7.8% in the full reconstruction. Keeping ordinary sender shares with the disrupted total restored 38.9% and 44.4%, compared with their intact 44.9% and 46.0%. An earlier source reduction even showed a larger mean fall in cellular secretion after cue withdrawal while sending support to the wrong cells. This explains why matching a mean cellular dose response can give the wrong collective response. Learned sender exchanges · Reconstructed sender exchanges · Coarse versus fine source substitution

## Why sparing more cells can shorten the bud

A living cell can extend the attached tissue only while there is a surviving path back to the base. For a fixed path \(P\), given the present fields and independent within-hour mortality draws, survival of every cell on that path has probability \(\prod_{i\in P}(1-\mu_i)\). Neighbor rearrangements, births and alternative paths enter at the next mechanical update. This simple path calculation explains why exchanging two cells’ risks can alter connectivity at the same expected death count. The full simulator tests the consequence.

Starting from 58 established learned buds, shuffling the actual hourly death decisions among the outer cells left on average about three attached outer cells, compared with twenty under ordinary control. Shuffling within the stalk instead left about twenty outer cells alive but detached. Protecting *every* outer cell raised six-unit attainment from 29/58 to 51/58. Detached cells then accumulated, the surrounding sheet rose, and time with a tall attached protrusion fell from 89.5% to 57.2%. A high excursion and sustained selective extension put different demands on a controller. Matched-death and blanket-protection experiments

Contact also contributes to forward progress. At a high crest the leading cell can command inward motion, meet cells behind it and still move outward. Giving growing cells the ability to drive into one another while leaving adhesion and passive repulsion active eliminated tall growth in all 48 tested development starts. In a check using simultaneous contact constraints, learned buds still reached six in 20/48, the same as under native contact mechanics. Contact resistance supports growth in both the learned and earlier symbolic tissue. Mechanical forks

## How a cell can recognize a vulnerable link on a fixed lattice

Remove one stalk cell and count how many other cells lose every path to the base. This defines the cell's structural importance in the present bud. A narrow bridge can have few neighbors and an unusually balanced arrangement. A neighbor on either side adds to the short concentration while their gradients partly cancel. At an exposed end, similarly few neighbors lie on one side and their gradients reinforce. In a crowded interior, many neighbors can also cancel one another's gradients, but their concentration is higher. Reading both quantities distinguishes these three neighborhoods.

In the matched-death lattice model, a rule using only short concentration and gradient magnitude assigns each cell a probability of being such a link. A higher estimate lowers its death odds. With a three-cell-wide stalk the rule ranked essential cells with ROC AUC 0.973. At three expected deaths per 100 living cell-hours, 100% of buds reached row 20 with this protection and 23% reached it under uniform risk (240 starts per condition, rounded). The reported success of the hand-written rule that directly spares existing links was 85%. The local rule also changes how risk is distributed among the remaining cells. Supplied lattice model · Figure and equations

On the lattice the same immediate neighbors provide contacts and dominate the short signal. The moving cells can rearrange, secrete from finite stores and sense previous deposits. Their contact cutoff (0.55 units) also extends beyond the short signal's characteristic length (0.316 units). The learned matched-death intervention above establishes a role for the relative gradient direction in long extension. A held-out moving-tissue test now measures what those two short readings recover.

## Short-signal protection in the moving stalk

A score trained on 42 established moving buds identified essential stalk cells in 83 separately established test buds with ROC area 0.769 (95% interval 0.757–0.779). Average precision was 0.396 at a prevalence of 0.174. Among cells from the same tissue and hour the ROC area was 0.775. A shallow gradient often marked a link when the short concentration was intermediate. The most short-depleted bin had relatively few links.

Keeping each hour’s realized stalk death count fixed on the current tissue, uniform allocation gave zero of 83 buds at six units. Sparing the cells with the highest short-signal scores gave 28, and intact learned allocation gave 43. Corresponding fractions of post-fork hours tall were 5.8%, 74.1% and 88.9%. Short-signal protection reduced the fraction of stalk deaths that hit essential cells from 13.5% under uniform allocation to 5.2%. It recovered much of the extension while falling short of the intact learned policy.

Sparing true instantaneous links first drove their share of deaths down to 0.4%, yet only seven buds reached six. In a follow-up, we held fixed the short-signal rule’s death count within each of the true essential and nonessential classes at every hour. Shuffling which cells died within each class yielded three high buds. Allocating deaths among cells with the same current structural label also matters. The two-input score was tested inside a stalk-wide death reassignment experiment with the learned motion and secretion rules in operation. Moving-tissue experiment and uncertainty · Short-only replay panel

## What does adding long-signal level and steepness contribute?

On 84 newly established moving buds, adding both secD readings to the secA protection score raised link ROC area from 0.7577 to 0.7602. Average precision rose from 0.3650 to 0.3739. At matched hourly stalk deaths the four-input rule kept buds tall for 81.5% of the remaining time, up from 74.8% for the original short-only score (paired gain 6.7 points, 95% interval 2.8–10.7). Six-unit extension went from 33/84 to 38/84, with a paired difference interval spanning zero.

Most of the extra persistence could be recovered with just the short readings at replay. Within each short-signal bin we averaged the four-input score over the local long readings in the training data. This revised short-only table gave 80.6% time tall and 37/84 six-unit buds on the new cohort. Using the cell's actual long readings added 0.9 points of time tall (−2.4 to +4.2). The earlier cohort gave a similar 0.2-point difference. The long level and gradient magnitude carry a little extra information about instantaneous links. A reproducible extension advantage from reading them at the moment of stalk death remains unresolved. The angle between gradients is a separate input, and other learned actions still sense both fields throughout these replays. Definitions, two cohorts and matched controls

## Can these functions generate long, persistent buds from a flat sheet?

The full autonomous reconstruction uses two common gain normalizations and two stages of 40 saturating terms to turn the six local chemical readings into biochemical rates, steering gains and mortality. Mortality averages the log odds for a neighborhood and its mirror image. Division has a constant hourly propensity of 0.8 when cells are eligible. The 40 terms in each stage are numerical effective responses obtained from the identified checkpoint through analytic derivative modes. This is a larger model than the simple hand-written rule. The evidence identifies requirements on the functions; it does not identify 80 independently necessary processes or a unique molecular pathway. [Complete equations and coefficient export](extension-policy.md) · Matched-cell reconstruction from the written specification

Both the full law and the four-scalar signed-axis restriction ran in the original 256-hour task on the same 384 new starts. All six primary paired 90% intervals for the full law lay within the original tolerance bands. The difference in six-unit incidence was +4.4 percentage points [−1.6,+10.2], in tall time +0.2 points [−2.0,+2.4], in average excess height −0.015 units [−0.122,+0.093], and in task score +0.0020 [−0.003,+0.007]. These intervals allow meaningful differences in rare events, including the direction of the six-unit difference. Frozen criteria · Outcomes and paired uncertainty

| Outcome | Learned | Full directional law | Four-scalar death rule |
|---|---:|---:|---:|
| Ever at excess height 4.05 | 343/384 | 329/384 | 382/384 |
| At least 24 consecutive tall hours | 313/384 | 306/384 | 294/384 |
| Ever at excess height six | 171/384 | 188/384 | 156/384 |
| Time tall | 43.3% | 43.4% | 41.5% |
| Mean official task score | 0.283 | 0.285 | 0.263 |
| Time tall with quarter broad information for short secretion | 1.2% | 3.0% | 4.8% |
| Time tall with that information removed | 1.8% | 4.8% | 8.8% |

In 48 matched model starts, erasing the bearing from death at the ordinary expected count lowered tall time from 38.8% to 14.8% and six-unit attainment from 17/48 to zero. Removing the strength interaction at the same expected count gave 44.0% tall time and 22/48 at six. Thus the reconstructed policy preserves the directional failure and the substitution by correcting overall turnover. The four-scalar rule also lost all high extensions when direction was removed. It initiates moderate buds more readily, has a lower native score, and its survival response can differ sharply at individual orientations. Its success shows that a signed comparison along one gradient can suffice for much of the task. Matched-count tests for both reconstructions

Earlier reductions delimit the result. A purely hand-written local rule combined short deprivation with an extreme co-aligned-gradient death threshold. It reached six on 10/96 fresh starts, compared with 41/96 learned, and sustained a tall bud on 26/96. Two normalized stages of 32 terms restored sustained growth (317/384 versus 322/384 on a separate cohort) but still underproduced six-unit peaks (143/384 versus 192/384). We retained its original failed equivalence test. In identical already-established tissues, restoring higher-resolution source responses increased the remaining time spent above six by 4.2 percentage points [1.2, 7.2], and restoring higher-resolution fate responses alone added 2.9 points [0.3, 5.6]. The movement-only effect was smaller and unresolved. The extra extension did not require a general increase in short secretion or outward motor drive. Increasing the shared response resolution to 40 terms per stage, while keeping fixed basal outputs, constant division and mirror symmetry, restored the tail in the final comparison. Matched established-bud exchanges The smaller model already reproduced the selective loss of growth after scrambling the angle. This gives an upper bound on the response complexity needed by these constructions. 32-term confirmation · Earlier hand-rule comparison · Growth and cellular response figure

## What could generalize

Short-range activation and longer-range inhibition can select the sites of pattern formation. A separate problem arises when the tissue that carries the pattern comprises dividing and dying mobile cells. An extending peak then needs positive net reproduction at its outer end and surviving paths through its stalk. These conditions can fail separately, with an intact-looking chemical pattern or a tissue-wide turnover rate close to ordinary. This gives a concrete way to challenge continuum descriptions of morphogenesis by adding mobile sources and testing both distal renewal and path survival. The study did not establish a universal instability, or a noise advantage over a calibrated Gierer–Meinhardt model. [Gierer and Meinhardt, 1972](https://pure.mpg.de/pubman/faces/ViewItemOverviewPage.jsp?itemId=item_3489341)

Competition for local survival factors has experimental precedent in the developing optic nerve, and collective cell rearrangement has been observed during mammary branching. The simulated prediction is more specific: preserving the total amount of survival support or the total death rate can leave a branch fragile if support and death risk are allocated to different neighbors. Testing that prediction in an organism would require measuring local signals, cell fates and attachment together. These biological examples do not identify a molecular counterpart of the learned angle response. [Barres et al., 1992](https://pubmed.ncbi.nlm.nih.gov/1623522/) · [Ewald et al., 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2773823/)
