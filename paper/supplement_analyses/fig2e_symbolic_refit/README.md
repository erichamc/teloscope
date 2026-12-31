# Figure 1O symbolic refit

The replacement PDF and PNG show the first of eight simulated cultures for each scale. The other seven cultures are included in the numerical check below. Each point is a post-transition count at its elapsed hour, with all 350 transitions retained.

## Fit and assay

The generator loads the naive policy ([run 3c3qu818](../../../tasks/population_size/runs/naive)) and fixes the target input at 12. It evaluates the saved actor directly at 641 cytokine concentrations from 0 to 64, sampled densely up to 4. An independent reset and the 640 intervening concentrations supply the held-out responses. These checks apply to the target-12 slice.

Each action head is fit separately by least squares. BIC selects a constant, one Hill term, or the sum of two Hill terms. In [fit.json](fit.json), each list starts with the intercept and then contains triples of gain, midpoint, and slope. A term equals gain times sigmoid(slope times log(cytokine / midpoint)), with a numerical floor at zero input. The native symbolic adapter bounds lifecycle probabilities to [0, 1]. For the k sweep, every fitted proliferation and death midpoint is multiplied by k. The secretion and receptor parameters retain their fitted values.

The archived rollout settings give 256 slots, 350 hourly decisions, seed 1, eight cultures per scale and an integer pulse in [−10, 10] at step 200. The first post-pulse point is at elapsed hour 201. The original pulse rule clips the resulting count into [1, 24]. Thus all scaled cultures above 34 immediately fall to 24, even if they contained hundreds of cells. The earlier 20× and 30× settings both reached the 256-cell capacity in at least one culture. The displayed 14× and 18× settings stay below capacity in all eight cultures of both models.

## Validation

Held-out RMSE in probability units was 0.00363 for proliferation and 0.00632 for death. The scaled neural control uses the saved actor directly, evaluating proliferation and death with cytokine divided by k and other outputs with the original cytokine. At k = 1 this is the unmodified checkpoint. Both model and control use the native environment clock, division refractory period and perturbation. Stochastic samples can differ between policies.

| k | Symbolic mean cells | Neural control mean cells |
|---:|---:|---:|
| 1× | 11.5 | 12.0 |
| 5× | 62.0 | 64.6 |
| 10× | 124.5 | 129.5 |
| 14× | 173.8 | 182.8 |
| 18× | 223.7 | 231.1 |

Means cover the final 32 hours over eight cultures. The refit and direct neural control both recover at high k after the pulse. The exact cause of the archived fit’s persistent low counts has not been isolated.

[fit.json](fit.json) is the published fit and is kept as saved data. [refit.py](refit.py) is the program that made it, and is a record of the fit. It uses the program of the original simulations, which is not included. [replays.npz](replays.npz) stores all 350 hourly counts for both policies as scale × culture × time arrays and holds the checkpoint responses on the validation grid.

[replay.py](replay.py) reads the saved coefficients, fits nothing, and writes replays.npz again from the [naive policy](../../../tasks/population_size/runs/naive) with the framework of this repository. Every array equals the saved one.

```sh
uv run --locked --group paper python paper/supplement_analyses/fig2e_symbolic_refit/replay.py
```
