# Executing the high-extension controller

Use [extension_policy.py](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/extension_policy.py) and [extension_coefficients.json](extension_coefficients.json) together. The Python file uses JAX and NumPy. Both callable policies receive only the six local chemical observations, the action random key and the fixed cell type. The same original environment supplies all physical and lifecycle updates.

The ordered observations, the two symmetric normalizations, all nine effector outputs, the exact random streams and the cellular stock equations are specified in [the operational equations](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/angular-policy.md). For this version insert the new coefficient table in those equations. It retains **40** saturating chemical response terms at each of two stages of the growing cell. The standalone table contains 4,293 numerical entries, including the symmetric metrics, output weights and eight noise scales. The basal controls and division propensity are unchanged across the two resolution experiments. These numerical terms implement an effective response law. Their coefficients do not specify a molecular circuit.

- **Full directional law** (`actions`). Compute the death log odds both for the actual relative gradient bearing and for its mirror image and average the two log odds. This retains dependence on the unsigned angle at the measured concentrations and gradient strengths.
- **Signed-axis restriction** (`axial_actions`). Keep the concentrations and broad gradient unchanged. When the broad gradient has length \(b>10^{-8}\), let \(u=m/b\), the signed slope of the short signal along the broad gradient. Evaluate the death potential at \((a,d,|u|,b,m,0)\). This makes fate a function of four independent scalars \((a,d,b,u)\), where \(m=bu\). At weaker broad gradient use the original short steepness and zero cross product. Use the ordinary unprojected chemical readings for secretion and movement. The cellular and tissue tests distinguish recovering collective behavior from reproducing every single-cell rotation curve.

From the mechanism directory with the archived task interpreter, run the ordinary public command:

```sh
python replay.py --actor symbolic --seeds 3 33600 33601 --full --out /tmp/secad-extension
```

Choose `--actor axial` for the four-scalar fate restriction, `--actor bearing` for the frozen 32-term reduction, and `--actor contrast` for the earlier hand-specified relative-contrast rule. The `algebraic` option uses the independent, uncompressed finite equations for both cell types as a numerical reference. That reference is algebraically equivalent to the checkpoint in exact arithmetic. Rounding at cell contacts or stochastic decisions can make the ensuing microscopic trajectories diverge. Exact port and matched-cell verification

The biological results, the populations on which parameters were developed, and the prespecified unseen-rollout comparisons are recorded in the [mechanistic account](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/angular-mechanism.md) and final evaluation contract.
