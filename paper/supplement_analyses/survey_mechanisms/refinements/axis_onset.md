# How quickly does a pole establish?

On 48 matched resets of the original scalar axis-selection task, the neural policy established a pole at a median of **9 h**, the preceding symbolic controller at **34.5 h**, and the corrected controller at **8 h**. Both the network and the correction established poles in 40 of 48 worlds by hour 24. The improvement came from recruiting groups of high-release cells during the first few hours. The correction still misses some late weakening of the neural pole. [Current controller](axis_onset.py) · [Preceding controller](axis.py) · Prospective design

!Hourly contrast, cumulative fraction established, and full episode

Contrast is the native high-to-low A concentration difference across the tissue. Each curve in the outer panels is the hourly mean across 48 worlds with a pointwise 95% Student interval. The middle panel counts a world from the first of three consecutive hours at or above two field units, using the full record to verify the following two hours. Worlds with no sustained crossing remain in the denominator. Vector figure · Per-world results

## Where the delay originated

The first asymmetry in A was already larger in the preceding rule. Its mean hour-one contrast was .072 versus .013 neural, and its cells sensed more D before the third decision (1.10 versus .14). By hour nine, however, the network's directed A release exceeded the preceding rule's by almost sevenfold (.109 versus .016). This measure is the length of the spatial first moment of integrated A release per cell. A sheet can release a large amount of A and still have a small moment if opposite sides contribute equally.

The difference is visible in neighbors. In the first confirmation world, corrected cells 29 and 30 released .098 and .044 units in hour one. They reached .562 and .537 in hour five and .776 and .779 in hour nine. The same cells in the preceding controller reached only .290 and .285 in hour nine. The most active neural cell at hour nine and its most active contact neighbor, cells 26 and 27, went from .009 each to .954 and .927. These pairs illustrate the source-rich side, chosen by the hour-nine maximum in each controller. A shared reset can polarize along different directions under different policies.

## Local correction

A cell senses local A, C and D and its contacts with two complementary surface markers. A promotes further release, C spreads farther and opposes it, and adjacent cells favor matching marker states. During D accumulation the same imbalance produces a sharper switch between source-rich and source-poor neighbors, and active cells have a wider secretion range. As D rises further the additional feedback subsides. This permits fast early growth with the previous maintenance dynamics as the high-D limit. The symbolic D dependence is a proposed implementation of this transient amplification.

For the native hourly update, define the multiplier

$$
F(D)=1+1.4\,\frac{D^3}{1.1^3+D^3}\,\frac{1}{1+(D/4)^4}.
$$

With neighboring marker totals U,V, let m=(U−V)/max(U+V,10⁻⁶). The source activity is σ[0.8 F(D)(A−1.9C+2.52m)+(0.28+exp(−D))ξ], with an independent standard normal ξ per cell and decision. Both markers are produced at complementary levels s and 1−s, taking s equal to activity when contact markers are present and to σ(2η) otherwise, with an independent standard normal η. Both surface decay coefficients are one. Let L=σ[10(D−0.50)] and P=.25+.75[L+(1−L)exp(−A/.4)]. The hourly synthesis rates for A and C are equal at .14+P(.02+.36 F(D) activity−.14). D synthesis is .001+.48σ[6(.55−A)]+.35L. Soluble B synthesis is zero. All four export coefficients equal one, with internal decay one for D and zero for the other stores. The native simulator starts with empty stores and integrates export, deposition, diffusion and decay. The change adds one gain and two D scales with fixed Hill powers. Cells use neither a tissue coordinate nor an episode clock. [Executable specification](axis_onset.py)

## From released A to a growing pole

On the fixed cell sheet the directional field is approximately the sum of the directional contributions of earlier A packets. For packet age k in hours the passive propagation kernel is bilinear deposition, followed by exp[−k(0.2 I−0.02 Δ)] on the periodic mesh, bilinear readout, and projection onto centered cell coordinates. Applying these known kernels to the measured flux history predicts the first-day field moment with relative RMS vector errors of 1.8% neural, 1.9% previous and 1.9% corrected, pooled across worlds. This is conditional on realized release. Using just the first packet predicted a mean hour-nine moment of .00040 neural and .0021 corrected, while their observed moments were .818 and .840. Thus the seed can select a side, but later releases on that side supply nearly all of the measurable field dipole. [Calculation](axis_onset_analysis.py)

For a causal test, each hour from 2 through 12 we randomly reassigned the complete A synthesis, internal decay and release commands among cells. Cells retained their stores, the first packet was preserved exactly, and each subsequent step retained that step's set of A commands. The network's mean directional flux over hours 5–12 fell from .084 to .021, and its mean contrast over hours 8–24 fell from 4.04 to .56. The corrected rule fell from .081 to .005 and from 3.81 to .075. This tests the need for spatially coordinated follow-on release in both systems. The corrected rule is more vulnerable to redistribution.

## What generalized

| Ordinary behavior | Neural | Previous symbolic | Corrected symbolic |
|---|---:|---:|---:|
| Median sustained onset (h) | 9 | 34.5 | 8 |
| Worlds established by hour 24 | 40/48 | 10/48 | 40/48 |
| Worlds ever established, through hour 192 | 44/48 | 40/48 | 48/48 |
| Hour-nine contrast | 2.54 | .53 | 2.59 |
| Mean contrast over hours 8–24 | 4.04 | .91 | 3.81 |
| First-day hourly mean curve RMS error vs neural | — | 2.70 | .32 |
| Mean contrast over hours 97–192 | 3.19 | 3.25 | 3.98 |
| Late dipole share (%) | 84.9 | 74.4 | 67.7 |
| Full-episode native score | .605 | .530 | .480 |

The original survey controller, an earlier version than the preceding rule in the table, also reached median onset at 9 h on these resets. Its late contrast averaged 1.92 and its early-to-late direction cosine was .40. The timing deficit addressed here arose in the refinement that improved maintenance.

The early contrast gain over the previous rule was +2.90 field units (paired 95% interval +2.35 to +3.45). Keeping only the wider source range gave median onset at 15 h and early contrast 2.19. Keeping only the steeper response gave onset at 19 h and early contrast 1.64. These selective removals use the same D window and otherwise identical controller. Both changes contribute.

The corrected rule followed the imposed first A bias in 41/48 worlds and pointed away from the imposed surface-B bias in 48/48, versus 48/48 for both neural challenges. Blocking D release through the first eight decisions lowered corrected score from .480 to .172 and neural score from .605 to .319. Adding a directionless D pulse at hour eight restored scores to .533 and .671. Corrected ordinary early-to-late direction cosine was .85 versus .88 neural. Under D blockade the two systems diverged more strongly. No corrected world established by hour 24 versus 15 neural worlds, and the corrected rule eventually produced late contrast of at least one in 45 worlds versus 23 neural worlds.

**Assessment.** The frozen onset, early curve, mean late contrast, score, signed-bias and D blockade/rescue criteria passed. The local mechanism is compact, the conditional field model accounts for the early directional field, and the physical shuffle and two deletions support the proposed amplification process. The precise neural transfer law remains unresolved. Late contrast averages mask differences in pole shape and failure. The corrected pole was less nearly dipolar and the paired score change against the preceding rule was −.050 (95% interval −.144 to +.045). Independent implementation from the specification remains unverified.

## Replay settings

The development families used resets starting at 81001. The fresh cohort used 81101–81148 throughout, one registered checkpoint and a full native 192-hour episode per reset and condition. The previous rule is available as arm `induction`. Its historical output folders use its original label `refined`. The axis replay now selects the corrected law for `refined`.

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

```sh
study=paper/supplement_analyses/survey_mechanisms/refinements
raw=analysis_outputs/survey_mechanism_refinements/onset_confirmation
python3 "$study/replay.py" 009 network induction refined base_response base_source survey --start 81101 --worlds 48 --out "$raw"
for condition in initial_Aplus initial_Bplus D_off_early D_rescue8 redistribute_A
do
    python3 "$study/replay.py" 009 network refined --start 81101 --worlds 48 --condition "$condition" --out "$raw"
done
PYTHONPATH=. .venv/bin/python "$study/axis_onset_analysis.py" "$raw"
```

The analysis checks each ledger against the full hourly native reward and expected reset IDs. It checks that redistribution preserved the first hour’s per-cell A release and contrast. [Development alternatives](onset_development.py)
