# Seed 14 bilateral sensing-KO model with uptake disabled

**Mechanism.** A and B each release a reporter into the common medium. A cell divides when its own reporter is scarce relative to its partner's, provided it can still detect some of its own reporter. A surplus cell can die. These two responses change the mixture of reporters and bring the culture back toward parity. A missing own reporter shuts division off, so a blind founder can persist without gaining the large proliferative advantage of a healthy minority cell. The KO-trained B receiver also largely suspends death when the partner reporter disappears. Increasing A's effective secretion makes the same A population appear more abundant, shifting the feedback equilibrium toward fewer A cells.

## Reading the observations

The reference is `constraints-distinct2-ab-ko-e0-t0-seed14`, run `ek56vuj0`, the seed-14 bilateral KO member of the November distinct-producer screen. The native field and receiver assays use four donor replicates per composition. They use the recorded physical parameters. These assays initialize fixed type identities and a well-mixed, empty medium. No cell senses counts, ancestry, external gain or experimental time.

- Two discovery seeds (939100 and 939101) were observed from each of 16:16, 8:24 and 24:8. All six mixed cultures reached parity by hour 96. In the first 8:24 culture the A and B signals rose from 0,0 to 2.03,5.48 by hour 1. The next step produced one A daughter and lost six B cells. A founder 6 divided, giving daughter 32; B founder 8 disappeared and the blind A founder 0 survived without dividing. By hour 8 counts were 11:11 and concentrations were 5.14,5.09. In the reciprocal start there were two B division requests and twelve A death requests at hour 1. The final census was 10:10. The paired ordinary 16:16 culture had no requests at the same early times. In this zero-dimensional environment, all three founders experience the same external medium. The record of these episodes includes pre-step cell IDs, mutation masks, genealogy and action requests as well as realized divisions.
- A death-only response could recover the starting ratio but misses the new minority-lineage daughters. An absolute, own-concentration-only controller would apply different growth drives to balanced cultures of different sizes. A pure, ungated relative comparator would encourage division of a cell whose own input was zero. In the archived single-cell interventions the learned A/B receivers made division requests of about 0.006%/0.004% at zero own input. Both cells requested substantial growth at half-normal own input. The reduced mechanism uses both findings. Their quantitative amplitudes and absolute-dose dependence differ between the types.
- The first model produced excessive death in sparse cultures. An absent-partner assay distinguished the types. Partner-blind A had about a 42% death request whereas B remained near rest. This, and the native trajectories' smaller losses among surplus B cells, motivated bounded loss and a B-specific gate. `contract.md` records the sequence and evaluation criteria.

## Local controller and population reduction

Use a one-hour time step, capacity 32 per type, physical medium concentrations L_A,L_B and retention h=exp(−1). Each hour the field update is L_i' = h(L_i + q_i N_i). The q vector is the effective amount reaching the medium per cell per hour **before** environmental decay, (0.8067046, 0.7846925). It follows from the physical identity q_i = (exp(1)−1) L_i*/16, using the four balanced 16:16 donors' late mean L*=(7.5117326,7.306764). In 96 other fixed-census cultures (all replicate contexts outside 16:16) the mean absolute relative reporter error was 2.9% for A and 5.0% for B. The native rule writes constant store-release commands q_i/(1−q_i), alongside the saved fixed production and intracellular decay. The simulator's realized output retains store transients. The deterministic closure uses the donor-calibrated effective release.

Normalize the cell's **perceived** own and partner fields by their respective L*. Call the results u,v. Define scarcity d=(v−u)/max(u+v,10⁻⁷). Define the detection gate G(x)=min(1,4x) for x≥0. With [x]₊=max(x,0), the native local model issues independent Bernoulli requests with hourly probabilities

- Both types divide with probability G(u) min(1, 2[d−0.04]₊).
- A dies with probability min(0.4, 0.7[−d−0.04]₊).
- B dies with probability G(v) min(0.3, 0.7[−d−0.04]₊).

In the deterministic model each newborn and dividing parent enters refractory age zero. Age advances hourly up to the mature class at 22 h. Initially distribute cells uniformly over refractory ages 0–21, reproducing the native random initial clock. Update fields from current counts, let cells die according to the local rule, and divide mature survivors with the specified probability, capped by available slots. Expectation-valued age classes carry the memory of recent regrowth. The rule permits no extra immigration, uptake or counting. The 0.04 deadband, low-signal gate and rate bounds are coarse mechanistic approximations, independently adjustable from the measured source and clock. Their exact values are not identified. For intact cells at fixed partner 1×, the own-signal division window rises for small positive u, declines as u approaches balance, and is zero at either blindness or balance.

For positive populations with both gates open and nearly equilibrated fields, u_A/u_B ≈ f N_A/N_B when A source is multiplied by f. At f N_A>N_B, A experiences relative excess and B relative scarcity, driving log(N_A/N_B) down. Equality gives the central fraction x_A ≈ 1/(1+f), widened into a band by the deadband. Age-structured population simulation tests the finite-time version. This argument does not specify total tissue size. At very low counts the deterministic mean can include fractional survivors and can miss a stochastic loss of the last cell.

## Tuning evidence

The sweep uses 120 hours, 1,024 initial A,B pairs with 1–32 cells per type, and an initially empty medium. Multiply the effective A output by qA_fold; all other controller parameters are held fixed. Occupancy counts hours 0 through 119. The final fractions are measured after the 120th update. The native validation scales only fresh A signal delivered to the medium, using the native per-cell efflux and physical decay. The 120 h native tuning test uses ordinary sensing. Training and challenge validation restore inherited KO sensing.

| A output fold | Model grid mean A fraction at 120 h | Fresh learned circuit, 12:12 start, mean A fraction hours 89–120 | Coexistence at 120 h |
|---:|---:|---:|---:|
| 0.25 | 0.797 | 0.800 | 6/6 |
| 0.5 | 0.665 | 0.667 | 6/6 |
| 1 | 0.499 | 0.500 | 6/6 |
| 2 | 0.335 | 0.337 | 6/6 |
| 4 | 0.204 | 0.200 | 6/6 |

Fresh seeds 26320–26325 also cover 16:16, 8:24 and 24:8. The start-specific deterministic fraction was within 0.07 of the corresponding mean learned-culture late fraction in 19/20 groups. The greatest discrepancy was 0.0724 for 24:8 at 2× (one A extinction among six). Learned circuits retained both types in 118/120 tuning cultures, versus 114/120 for the substitute in the simulator. The stochastic native and reduced circuits both follow the predicted ordering. Native failures constrain the high-gain and strongly imbalanced cases. The six matched clean/KO study seeds 26310–26315 were run in a first round. The two different populations represented by the first and second columns of the table should be identified if the figure overlays them.

## Original task, mutant selection and limits

On eight fresh original-training episodes, including native pulse timing and original mutation exposure, the substitute earned mean hourly terminal-update global reward 0.440 against 0.413 for the learned controller. Mean late absolute A-fraction error was 0.196 versus 0.190. Five of eight cultures of each controller kept both types throughout. Late population averaged 21.54 versus 25.78. Pulses can remove the last cell of a type. These results passed the relative reward, fraction and survival criteria; both fell below the initial absolute seven-of-eight survival target. Reward was evaluated at the original end-of-training reward schedule and averaged over the 512 h evaluation episode.

In the separate 512 h balanced-start KO challenge all eight learned and all eight reduced cultures coexisted. No marked founder cohort reached 90% of either type. Median over cultures of the larger within-type marked fraction was 0.201 in the learned and 0.200 in the reduced circuit. Unmasking division at zero own signal in the reduced circuit increased this median to 0.656 and the late mean census from 29.88 to 63.75. None of the eight ablated cultures crossed 90%, so the prespecified takeover prediction failed. This intervention shows that the gate restrains mutant expansion in this substitute. It does not establish that the gate alone explains the clean-trained circuit's endpoint takeover rate. The model uses identical division response shapes for A and B, while the learned amplitudes differ. Independent reconstruction/acceptance has not been performed.

## Files and array definitions

`model.py` regenerates `tuning.npz`. The native comparisons with the learned circuit were run in the archived environment of the checkpoint. That program and its per-seed records are not included, and the results are summarized above.

- `support[k,a-1,b-1]` counts nearest-integer occupancy on positive count tiles. Counts below 0.5 are excluded and their visits counted in `occupancy_outside_positive_bins`. At 2× and 4×, 32 and 53 of 1,024 starts end below 0.5 in either type. The continuous fractional endpoints remain in `final_counts` and `final_fraction`.
- `qA_fold[k]`, `final_fraction[k,start_a-1,start_b-1]` and `mean_final_fraction[k]` describe the fold and day-five endpoint.
- The native tuning record retained every seed, terminal counts of both types and the number of late hours with defined fraction, including type loss. The validation record includes all original training and 512 h challenge outcomes. Published receiver curves are separately generated from actual checkpoint responses.

The functional account, executable local rule, field calibration, training-performance agreement and tuning direction are supported. Absolute survival and one point of the prespecified numerical tuning tolerance failed. Direct own-KO suppression is supported by the receiver interventions. Gate ablation increased marked expansion, with the strong takeover prediction contradicted. Individual neural implementation, dose-response asymmetry outside the fit-free approximation, and independent reconstruction remain unverified.
