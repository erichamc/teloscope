# How does surface contact affect partner sorting?

Cells move up the gradient of the recruitant their own type secretes. When several neighbors come into contact, their surface markers reduce the receiving cell’s response to that gradient. This lets ordinary overlap forces hold cells farther apart. A constitutive basal heading and avoidance of a short-range soluble cue still move the groups. The contact rule reproduces the neural change in local packing. Its response to doubling contact predicts the wrong direction for merger of established groups.

[Executable rule](sorting_contact.py) · Neural evidence for the interaction · [Prior rule and source-selective tests](sorting.md) · Survey PDF, pages 1, 4 and 6

## The change to the controller

At each hourly decision, take the mean $S$ of the local contact amounts for surfA, surfB and surfC. Both cell types synthesize each marker at one unit/h and turn it over at 1/h. The simulator computes the amounts from neighbors within 0.917 length units. A cell diameter is 0.5. Surface-dependent mechanical forces are disabled in this task. Equal production and weighting approximate the approximately additive effects of the three neural inputs. Their separate expression dynamics have not been reconstructed.

Let $L$ be the preferred recruitant, $O$ the opposite type’s recruitant and $R$ the shared short-range secA signal. In simulator (vertical, horizontal) coordinates the command is

$$
v=\frac{5}{24}\tanh\!\left(\frac{h+2\,[g(S)\nabla L-b\nabla O-0.25\nabla R]}{1+(L/K)^{1.4}}\right),\qquad
g(S)=\frac{1.5}{1+S/3}.
$$

The componentwise speed cap is 5/24 length units/h. A secretes and follows C, with $h=(.64,-.40)$, $b=.4$ and $K=3$. B secretes and follows D, with $h=(-.48,.30)$, $b=0$ and $K=8$. Each cell synthesizes one unit of its recruitant and .25 units of secA per hour. All four soluble channels use internal decay .2/h and release .5/h. The other soluble production rates are zero. The rule is deterministic and memoryless given the observations. The standard reset and simulator supply the initial cells, chemical stores and periodic physics. The previous controller produced no surface markers and used a preferred-gradient gain of one.

In a compact group with an inward preferred gradient, $g'(S)<0$ predicts that raising contact exposure reduces inward drive while the opposing overlap force persists. A larger local spacing can then balance the two. This predicts the sign of the spacing change without fitting a spacing curve. For two distinct groups, the relevant quantity is the difference in their members’ mean velocities projected on the line joining their centers. The local balance does not determine that relative velocity. The simulation tests both consequences below.

## Held-out test

We chose the rule on 12 development worlds and froze it before the 64 confirmation worlds. Each controller then ran for 256 hours on each reset. At hour 48 we branched each tissue, halving or doubling all three contact amounts at the movement decision, or hiding the secA gradient there. Each branch retains the physical fields, contact bearings and other action heads. Each ran autonomously thereafter. Positions through hour 48, preceding commands and rewards matched exactly within each controller and world. All tracked cells remained alive with fixed identities. This comparison uses one trained checkpoint. Frozen choices and criteria · World and type measurements · World-level estimates and intervals

| Sensed contact | Neural spacing | Previous spacing | Revised spacing |
|---|---:|---:|---:|
| Half | .3432 | .3482 | .3495 |
| Intact | .3572 | .3482 | .3654 |
| Double | .3809 | .3482 | .3873 |

Spacing is the distance to the nearest cell of the same type, averaged over cells and hours 128–255. The mean absolute difference from the three neural dose means fell from .0156 to .0069 length units. The new model still gives .0082 too much ordinary spacing. The paired half-contact change was −.0159 [−.0175, −.0144] symbolic and −.0141 [−.0151, −.0130] neural. Doubling gave +.0219 [.0204, .0234] and +.0237 [.0222, .0252], respectively. Brackets are pointwise 95% Student intervals across reset worlds.

As a trajectory check, we followed A0 and its hour-48 nearest A neighbor on the first held-out reset using native replays. At hours 8, 48, 52 and 128, cell 14 was 6.18, .40, .53 and .95 units from neural A0. In the revised tissue, cell 12 was 2.82, .43, .35 and .53 units from A0. A0's mean sensed marker rose from zero at hour 8 to 3.56 neural and 1.80 symbolic by hour 48. The contact response is a population prediction. Individual neighbors can exchange positions within groups.

## Group merger

At hour 48 we identified each type’s two largest connected groups if both contained at least three cells. An edge joins like cells less than .92 units apart. A sustained merger requires at least 75% of each original group to share a connected component for four consecutive hours. Late cross-group connectivity measures the fraction of cell pairs, one from each original group, connected during hours 128–255. Group membership at the fork is fixed within each controller.

| Motor intervention from hour 48 | Sustained joins, neural | Previous | Revised | Connectivity change, neural | Previous | Revised |
|---|---:|---:|---:|---:|---:|---:|
| Intact | 83/96 | 88/101 | 82/98 | — | — | — |
| Half contact | 85/96 | 88/101 | 83/98 | +4.8 pp | 0 | −2.9 pp |
| Double contact | 74/96 | 88/101 | 95/98 | −6.8 pp | 0 | +12.1 pp |
| Hide secA gradient | 77/96 | 78/101 | 65/98 | −6.9 pp | −18.6 pp | −22.3 pp |

Ordinary connectivity was 75.7% neural, 78.3% previous and 76.2% revised. The counts pool eligible type-specific group pairs. The connectivity estimates weight each world equally, averaging its eligible types first. The neural policy supplied 62 eligible worlds and each symbolic policy supplied 64. Doubling contact changed connectivity by −6.8 percentage points [−11.8, −1.8] neural and +12.1 [+5.9, +18.3] revised. Restricting to the 83 reset/type combinations eligible in all three controllers (62 worlds) gave a revised-minus-neural difference in this effect of +18.8 points [+10.4, +27.1]. These matched reset/type combinations can still have different group members.

The divergence was visible soon after intervention. Across eligible group pairs, mean four-hour closure of the original group centers fell from .119 to .103 units under doubled contact in the network and rose from .133 to .152 in the revised rule. Contact attenuation alone therefore does not explain how the neural tissue moves whole groups together. Hiding secA also cost the revised model more connectivity than it cost either comparator.

## Assessment and reproduction

The compact controller met the frozen task-score and local-spacing criteria. The 64-world intact scores were .644 neural, .649 previous and .652 revised. The revised-minus-neural paired difference was +.0075 [−.0123, +.0272]. Late mean distance across all like-type pairs was 1.236 neural, 1.202 previous and 1.227 revised. On the separate 24 original survey worlds, the updated score was .640 versus .643 neural and .662 previous. Local packing, the mathematical sign prediction and the causal spacing response passed. The merger response failed the directional test. The model also retained excess neighbor purity (99.7% versus 98.1% neural on the fresh intact worlds). Independent reconstruction from this specification is unverified.

From the BioMARL root, the following commands recreate the held-out comparison with the registered checkpoint runtime. The survey directory's replay builder recreates its separate 24-world cohort.

```sh
study=paper/supplement_analyses/survey_mechanisms/refinements
raw=analysis_outputs/survey_mechanism_refinements/contact/confirm
for arm in network previous contact
do
    .venv/bin/python "$study/sorting_cues/run.py" --contact-study --controller "$arm" --start 84201 --worlds 64 --out "$raw/$arm"
done
.venv/bin/python "$study/sorting_contact_results.py" "$raw"
```
