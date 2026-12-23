# Organizer election

*Symmetry breaking*

Each of two separate rings of identical cells learns to elect a single B organizer and to keep it.

## Task

**Initial state and perturbations.** 18 A cells occupy each of two rings.

**Cells.** Both types learn, and cells can switch between A and B. They sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release and uptake of each signal, the display of each surface ligand and the switch of fate. Cells do not move.

**Reward.**

$$R_g = P + w\,Q$$

$P$ averages the persistence of a single organizer over the rings. A ring loses credit in the step in which its organizer is replaced. $Q$ gives local credit for sparse, retained organizers, and its weight $w$ falls from 1 to 0 over the first 512 updates.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/organizer_election_paper.yaml`](configs/organizer_election_paper.yaml), which must be run with [the framework version that trained them](../../runtimes/README.md#train-organizer-election). This version includes the position history that the reward requires. The default configuration, [`configs/organizer_election_basic_environment.yaml`](configs/organizer_election_basic_environment.yaml), differs in the encoding of directional inputs and in the update of the transcription factor state.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/seed0) and [2](runs/seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/organizer_election/runs/seed1 --output organizer_election.mp4
uv run --locked python scripts/retrain.py tasks/organizer_election/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU.
