# How do separate groups of like-type cells come together?

This study documents the basal-heading rule. The subsequent [contact-dependent rule and 64-world test](sorting_contact.md) supplies the current survey results.

The previous symbolic tissue formed pure local groups, but those groups often remained apart. In the revised rule, cells have a type-specific basal heading when little recruitant is present. A cells emit and follow C, B cells emit and follow D, and A also avoids D. Both types turn away from the steeper, shorter-range field of shared secA. A rising level of the cell's own recruitant attenuates both its basal motion and its chemical steering. Small groups can move and join while their members continue to follow one another. The developmental headings are a compact representation of this checkpoint's directional bias. [Executable controller](sorting.py)

## What changed in the tissue

The table uses 48 fresh matched resets of the same trained checkpoint. Each arm ran through the full 256 hours with the native physics and reward. The world is the replicate for the ordinary means and paired intervals.

| Outcome | Neural | Previous symbolic | Revised symbolic |
|---|---:|---:|---:|
| Episode score | .649 | .591 | .663 |
| Like-pair separation, hours 16–48 (length units) | 2.73 | 3.07 | 2.83 |
| Late like-pair separation (length units) | 1.22 | 1.55 | 1.12 |
| Largest connected group (% of own type) | 92.3 | 85.4 | 94.7 |
| Nearest like neighbor (length units) | .357 | .353 | .347 |
| Like-type share of nearby neighbors (%) | 98.20 | 99.67 | 99.76 |

Relative to the previous rule, the score gain was .072 (paired 95% Student interval .050 to .094), pair separation fell by .430 units (.255 to .605) and largest-group membership rose by 9.3 percentage points (5.4 to 13.3). The nearest like neighbor moved only .006 units closer, about 1% of a cell diameter. The primary change was bringing different groups together. The revised-minus-neural score difference was .013 (−.009 to .036) and the distance difference was −.099 (−.260 to .063). These are precision estimates for this checkpoint. World and group measurements

In the original 24 survey worlds, the score rose from .579 to .662, versus .643 neural. Late like-pair separation fell from 1.71 to 1.07, versus 1.24 neural. These figures describe the basal-heading revision before the addition of contact-dependent attraction. Survey PDF, pages 1, 4 and 6 · Matched survey outcomes

## Diagnosis and selection

In development reset 82201, A0 and its two nearest A neighbors at hour 8 belonged to a three-cell group in both tissues. At hours 24, 48 and 96, the neural group containing A0 had grown to 6, 15 and 16 cells. The previous symbolic group reached 6, 11 and 11. The same neighbors stayed close as additional groups failed to join. The first 10 development resets showed weaker early transport in the previous rule, especially for A. The neural cells already moved with opposite type-specific mean headings at reset, when no signal gradients were present. The previous deterministic rule stood still.

On the same 10 resets, doubling chemotactic sensitivity on its own gave a late pair separation of 1.74, versus 1.93 previous and 1.33 neural. Stronger short-range avoidance alone gave 1.21 and adding a basal drift alone gave 1.39. Further development on 18 resets tested a shared repulsion coefficient and omission of B's weaker cross-avoidance term, informed by the existing source-selective checkpoint experiments. The candidate was frozen before confirmation. In fresh reset 82301, A0 and its initially closest A neighbor, cell 2, began .96 units apart. At hour 8 their separation was .48 neural and .50 in each symbolic rule. At hour 64 the corresponding separations were .57, .50 revised and .41 previous. Local capture occurred in all three. [Development alternatives](sorting_development.py) · Source-resolved neural comparisons

## Neural contact and soluble cues

A subsequent neural study found that all three surface-ligand amounts regulate local packing by weakening preferred-recruitant steering. Type B also turns away from secB. The added directional cues gave little additional merger loss once secA was masked on the tested worlds. Cue reversals, contact-dose interventions and source tracing

## Local law and group motion

Let L be the preferred recruitant, O the other type's recruitant, and R the shared repellent secA. The commanded velocity in world units per hour is

$$
v=\frac{5}{24}\tanh\!\left(\frac{h+2(\nabla L-b\nabla O-0.25\nabla R)}{1+(L/K)^{1.4}}\right).
$$

The hyperbolic tangent acts on each component. In simulator (vertical, horizontal) coordinates, A uses h=(.64,−.40), b=.4, K=3 and B uses h=(−.48,.30), b=0, K=8. Per hour each cell synthesizes .25 units of R and one unit of L. Other synthesis is zero. The four internal decay coefficients are .2/h and export coefficients .5/h. Surface synthesis is zero and surface decay coefficients are one. There is no added motor noise. The archived simulator supplies the empty initial stores, one-hour decisions, periodic transport, native mechanics and randomized reset positions. The passive ranges of R, C and D are .316, 1 and 3.16 world units. These physical scales, together with local production, supply distinct repulsion and recruitment gradients. The cell does not read group identity, size or position.

For a compact group with fixed members, summing displacements cancels pairwise internal overlap forces. If contacts with outsiders are weak, its instantaneous centroid velocity is approximately its members' mean motor command. Two separately moving groups then close along their center-to-center line at the projection of the difference between those mean commands. A spatially uniform velocity added to both groups would leave their separation unchanged. Here the local gain, gradients and motor saturation can give different groups different velocities. We tested the approximation using only the hour-48 commands to advance each center four hours with minimum-image periodic distances. Among eligible intact pairs the predicted sign of closure agreed in 66/74 neural and 67/72 revised pairs. Mean absolute distance-change error was .146 neural and .151 revised, versus .178 and .168 for stationary centers. The modest magnitude improvement limits this constant-velocity approximation to a short forecast. [Group forecast and connectivity calculation](sorting_measures.py)

## Which interactions mattered?

- **Two selective deletions.** Removing basal headings raised late like-pair separation from 1.12 to 1.33. Restoring only the previous weaker repulsion raised it to 1.39. The paired increases were .208 [.060, .356] and .267 [.146, .388] units. Replacing the headings with zero leaves a functional sorting mechanism. The measured improvement establishes their contribution in the revised controller. The checkpoint's own zero-field heading was observed, and its necessity was not independently tested.
- **Recruitment.** Hiding the preferred gradient solely from movement reduced the late largest group from 92% to 14% neural and 95% to 11% revised. The revised tissue lost more purity, falling to 64%, versus 91% neural. Earlier neural source-tracing separated like-peer recruitment from the cell's own trail. This shared perturbation masks their sum.
- **Merger.** At hour 48, freeze the memberships of the two largest components of each type if each contains at least three cells (edges connect centers less than .92 length units apart). In each later hour, count a union when one component contains at least three quarters of the members of each original group. A sustained union lasts at least four hours. Masking all secA gradient reads after hour 48, with concentrations and fields still present, reduced sustained unions from 63/74 to 61/74 neural and from 66/72 to 52/72 revised. Fixed cohort membership across the branches was verified. For each eligible world we also averaged the late fraction of cross-group pairs connected, weighting its eligible types equally. The paired loss was .055 [.008, .102] neural in 47 worlds and .213 [.106, .319] revised in 46. The all-source cut reaches all gradient-reading heads. The earlier neural experiment separately identified like-peer secA at the motor. Neural source and recipient tests

**Assessment.** The frozen score, separation, purity, packing and connectivity criteria passed. The ordinary trajectory, selective removals and matched perturbations support a compact functional account of recruitment and merger. The four-hour center forecast captured approach direction more accurately than displacement magnitude. The revised ordinary tissue still over-segregated and its early centroid speed averaged .070 versus .038 neural. The short-range deletion and preferred-gradient deletion both exposed excessive reliance on those signals. The static gain also understates mature B's residual steering in the concentration challenge. Independent reconstruction is unverified.

## Replay settings

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

The development series starts at reset 82201. Confirmation uses exactly 82301–82348, with 16 fixed cells per population on the ten-unit torus. Purity and global pair distance are the native survey endpoints over post-step hours 129–256. Graph and nearest-neighbor measurements use observations at hours 128–255. The hour-48 graph is defined before the next action. The measurement script checks the native reward ledger, fixed identities, identical pre-intervention paths, and actual erasure of the delayed signal. The per-type CSV repeats whole-world outcomes on its A and B rows. Average within each seed before computing paired intervals.

```sh
study=paper/supplement_analyses/survey_mechanisms/refinements
raw=analysis_outputs/survey_mechanism_refinements/sorting_confirmation
python3 "$study/replay.py" 003 network survey previous_sorting no_bias weaker_repulsion --start 82301 --worlds 48 --out "$raw"
for condition in no_preferred short_after48
do
    python3 "$study/replay.py" 003 network previous_sorting --start 82301 --worlds 48 --condition "$condition" --out "$raw"
done
.venv/bin/python "$study/sorting_measures.py" "$raw" --previous-arm previous_sorting
```

[Original-world replay builder](../refined_replays.py)
