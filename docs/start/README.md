# Your first Teloscope experiment

**How do cells know when to stop dividing?** Imagine a stirred flask. Each cell can sense a target number and a shared signal. No cell gets to read the actual number of cells in the flask. Can the population reach its target and recover when cells disappear?

| Before training | With the bundled rule (512 updates) |
| --- | --- |
| ![The untrained population drops from 14 to zero and fails to recover](population-untrained.png) | ![The trained population settles near nine, falls to one at hour 201, then recovers](population-trained.png) |

Read the blue line from left to right. Both groups start at 14 cells. The dashed line marks the target of nine. The black triangles mark perturbations at hours 200 and 400, when the simulation adds or removes cells. In the trained group, only one cell is left just after hour 200. Follow its descendants as the population climbs back toward nine.

These are two replays with the same starting conditions (seed 7). The example on the right had 512 training updates. You’ll train your own rule for 128. Prefer a movie? [Watch cells move toward a signal](#watch-cells-move).

## Ask an agent to run it

Open the folder containing `framework`, `tasks`, `runtimes` and `paper` in a coding assistant with access to your files and terminal. Ask **“How do I get started?”** You can add **“I have a GPU”** or **“Can you help me use my cluster?”** at any time. Ask **“Train my own cells for 128 updates”** when you’re ready to go beyond the bundled example. The [tour instructions](../../framework/.agents/skills/tour/SKILL.md) tell the assistant how to run the comparison and show your own results. The [compute guide](../compute.md) covers local GPUs, remote hosts and Slurm.

## Run it yourself

### Open the folder

Download and extract the complete Teloscope source or clone it with Git. If you've already opened the folder in an editor, choose its **New Terminal** command. A terminal is a window where you paste a command and press Return. Run one line at a time and wait for the prompt to come back.

- **Mac** — Open Terminal. Type `cd` followed by a space, drag the extracted Teloscope folder into the window and press Return.
- **Linux** — Open the folder in your file manager and choose **Open in Terminal**.
- **Windows** — Open the folder in File Explorer, type `powershell` in the address bar and press Enter. The tour has been tested on macOS. Windows setup remains unverified.

Type `ls`. Look for `framework`, `tasks`, `runtimes`, `paper` and `uv.lock` together. Stay in that folder throughout the tour.

### Install and look around

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if `uv --version` is unrecognized, then reopen the terminal in the same folder. The first setup needs an internet connection. The locked versions install into a folder called `.venv`. No separate Python activation or tracking account is needed.

```sh
uv sync --locked
uv run --locked biomarl-example machine
uv run --locked biomarl-example list
```

### Compare two populations

```sh
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

In your Teloscope folder, open `runs` → `examples` → `population_size`. Compare `untrained.png` and `trained.png` with the plots above. The cells share one compartment, so the useful picture is a graph of their number over time. The bundled rule can produce a version warning. See [replay checks](../../runtimes/README.md#what-the-checks-establish).

### What can one cell do?

```sh
uv run --locked biomarl-example check population_size
```

Open the [commented task file](../../framework/examples/population_size/population_size.yaml) next to the output. A cell can make and release the shared signal, divide or die. It must wait at least 16 hours between divisions. After the first 50 hours the group scores highest when its count matches the target. Training adjusts the rule each cell uses to turn what it senses into actions.

### Train your own rule

No tracking account is needed. The examples leave Weights & Biases (W&B) off even if you’re signed in. You can [turn on tracking for a run](#optional-experiment-tracking).

```sh
uv run --locked biomarl-example train population_size --updates 128
```

Allow about 11 minutes on a 14-core Apple M4 Pro laptop. [See one measured result](../../framework/examples/population_size/README.md#how-much-does-the-first-training-run-help). One update means practicing across 128 simulated populations, each for 512 hours, then adjusting the rule. The first update includes compilation. Watch the group score and time estimate. For a shorter check, replace `--updates 128` with `--quick` (40 updates).

**Run the `biomarl-animate` line printed at the end of training.** Open `population.png` in the new run folder, usually under `runs/artifacts/`. It shows your rule with the same starting conditions as the first two plots. The `watch` command always uses the bundled example.

Look at the average distance from the target printed below the plot command. Smaller is better. Also look at what happens after hour 200. How far did the population fall, and how long did it take to get back within one cell of the target? A short training run can give a different result from the bundled rule.

### Change one thing

What if each cell had to wait twice as long between divisions? Start with a copy.

```sh
uv run --locked biomarl-example copy population_size my_task.yaml
```

Open `my_task.yaml` in a plain-text editor. Change `min_division_time: 16.0` to `min_division_time: 32.0`, update the comment on that line and save.

```sh
uv run --locked biomarl-example check my_task.yaml
uv run --locked biomarl-example preview my_task.yaml --steps 512 --seed 7
```

Look for `division (at least 32 hours apart)`. The plot in `runs/previews/` shows untrained cells. When you’re ready for a second training run, use the same number of updates as before.

```sh
uv run --locked biomarl-example train population_size --task-file my_task.yaml --updates 128
```

Run the newly printed `biomarl-animate` line. Compare **your two training runs**. The cells learned separately under different division limits. For another comparison, repeat both replay commands with `--seed 11` in place of `--seed 7` and add `--output original-11.png` and `--output slower-11.png` respectively.

### Optional experiment tracking

You can skip this section. To try tracking, ask your agent **“Record this run with W&B offline”** or **“Help me log this run to my W&B project.”** The choice applies to that training command. Leave the extra settings off the next command to return to the default.

**Save a W&B history without signing in.** This records metrics on the training machine. You can leave the run there and ignore the suggestion to sync it.

```sh
uv run --locked biomarl-example train population_size --updates 128 logging=wandb logging.wandb.mode=offline
```

**Share a run online.** W&B receives training metrics and configuration, which can include file paths. Choose a project where you’re comfortable sharing that information. If you haven’t signed in on this computer, run the first line yourself in a private terminal. Keep your key out of chat and project files. Replace `teloscope-tour` with your project name.

```sh
uv run --locked wandb login
uv run --locked biomarl-example train population_size --updates 128 logging=wandb logging.wandb.project=teloscope-tour
```

If you request online tracking and the trainer finds no login, it prints a notice and continues locally. When W&B is active, the policy is usually under `wandb/`. Use the `biomarl-animate` line printed by this run to replay it.

### Watch cells move

Ask **“Show me Find the source”** for the [movement example](../../framework/examples/find_the_source/README.md). An orange cell releases a signal. Can the blue cells follow it? Each strip shows the start, halfway point and end of the same 96-hour challenge.

| Before training | With the bundled rule |
| --- | --- |
| ![Blue cells drift away from the source](untrained.png) | ![Blue cells gather around the orange source](trained.png) |

```sh
uv run --locked biomarl-example watch find_the_source --untrained
uv run --locked biomarl-example watch find_the_source
```

Play `untrained.mp4` and `trained.mp4` in `runs/examples/find_the_source/`. For a short training run, use `uv run --locked biomarl-example train find_the_source --quick` and follow the printed replay command.

### Next steps

**How do the cells count each other?** The paper answers this for the same task by asking how likely a cell is to divide or die at each level of the shared signal ([Figure 1J–M](../../paper/main_figures/figure1/figure1.png)). The level at which the two balance rises in proportion to the target, which is how the population finds its size. [The paper as a guide](../../README.md#the-paper-as-a-guide) follows this circuit to its equations. Ask your agent **“Take me through one circuit in the paper, from the task to the equations”**, or **“Do my own cells work the same way?”**

Explore the [population size experiments in Figures 1 and 2](../../tasks/population_size/README.md), try [Noisy migration](../../tasks/noisy_migration/README.md) from Figure 4, or ask your agent to [set up more compute](../compute.md). If you get stuck, share the command and the last lines of its output with your agent or see [first-run help](../../framework/.agents/skills/tour/references/troubleshooting.md).
