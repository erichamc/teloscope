# First-run problems seen so far

Each entry gives the symptom, the cause and what to do. They were found by
installing and running from fresh clones on an Apple-silicon laptop. Linux
with an NVIDIA GPU, Windows and Colab have not been tested through this tour;
say so if the person is on one of them, and report what you find.

## Install

- **`uv: command not found`.** uv is not installed. Point to
  https://docs.astral.sh/uv/getting-started/installation/ and ask before
  installing.
- **Wrong folder or missing workspace member.** Locate the Teloscope root
  containing `framework/`, `tasks/` and `uv.lock`. The root `pyproject.toml`
  lists members explicitly. Check the named member against the checkout.
  Restore missing files from the same revision. Avoid changing the lockfile,
  inventing a new package or moving research folders to repair an incomplete download.
- **A skill link does not work in a ZIP checkout.** Open the physical file
  `framework/.agents/skills/tour/SKILL.md` and use scripts in that folder.
- **`biomarl-example: command not found` after pulling new code.** Run
  `uv sync --locked` again so the new command is installed, or use
  `uv run --locked python -m biomarl.example_cli ...`.
- **`biomarl-example` reports no examples folder.** The examples ship with the
  source checkout, not with a wheel. Work from a clone.

## Training

- **"Nothing to train in ...".** The task file gives its cells no learned
  control. The `core_0d_minimal`, `core_1d_minimal` and `core_2d_minimal`
  experiments are simulator fixtures and stop this way by design. Train a
  starter example instead.
- **"[train] Note: ... defines no reward terms".** The run will exercise the
  training loop but has nothing to improve. Fine for a smoke test, useless
  for seeing learning.
- **"... task.yaml is not a task-package manifest".** A file called
  `task.yaml` sits in the task file's folder or a folder above it. Rename the
  task file or move it.
- **The first round takes many seconds, later ones are fast.** The first round
  includes compiling the simulation. The progress line says so.
- **Lines mentioning `libtpu.so`, "Unable to initialize backend 'tpu'", or
  long `[absl][INFO]` lines about checkpoints.** Harmless start-up and saving
  chatter from JAX and the checkpoint library. `biomarl-example train` hides
  it (add `--verbose` to see everything); `biomarl-train` shows it.
- **A Weights & Biases login prompt appears.** The starter commands default
  to `logging=off`. Check the actual command for overrides. For a saved
  `runner_config_file`, inspect the file itself before launching. It takes
  precedence over command-line `logging=off` and `run.steps`. Prepare a new
  config with `logging.wandb.enabled` set to `false` if needed. Preserve
  the original. Never paste credentials into chat.
- **W&B was skipped or there’s no dashboard.** Check the training output.
  Without a login on the worker, online tracking normally prints a notice and
  training continues locally. Offline runs stay on the training machine.
  Use the path printed by training to replay the policy. See “Optional
  experiment tracking” in `docs/start/README.md` for both choices.
- **"compute.device=gpu was requested, but JAX exposed no GPU device".** The
  environment has the CPU build of JAX, or no supported GPU. On the allocated worker use
  `.venv-gpu/bin/biomarl-example machine` and the checks in `docs/compute.md`.
  For a dedicated host or starter job use the same environment throughout.
  Macs use the CPU for this tour.
- **Hydra reports `mismatched input '='`.** Several `name=value` settings were
  passed as one shell word, typically from an unquoted variable in zsh. Write
  the settings out as separate words.
- **A setting seems to be ignored.** Check the spelling against
  `framework/examples/<name>/example.yaml`, and remember that `runner_config_file`
  ignores command-line settings (above).

## Pictures

- **"This task is well mixed ... no movie to draw".** Expected for a 0-D
  task. `biomarl-animate` writes a plot of cell numbers over time instead
  (`population.png` in the run folder, or the name given by `--output` with a
  `.png` ending).
- **The movie is a few pixels across.** Without `--pixels`, `biomarl-animate`
  makes the movie as many pixels wide as the world is wide in its own units,
  so a 10-unit world gives a 10-pixel movie. Pass `--pixels 512`.
  `biomarl-example watch` and `preview` do this already.
- **"RuntimeWarning: os.fork() was called ... will likely lead to a
  deadlock".** Printed by JAX when `biomarl-animate` starts the movie encoder.
  The movie is written normally. `biomarl-example watch` and `preview` hide
  it.
- **"exact artifact replay compatibility was not established".** The run was
  made with a different build of the code than the one replaying it. For the
  rules included with the starter examples this is expected, and
  `framework/tests/test_examples.py` checks that they still behave as recorded. For a
  person's own older run, the picture is a best effort; retrain to be sure.
- **A replay cannot find a task package.** For a published run, use its
  original `tasks/<task>/runs/<run>` path from the Teloscope root and check
  `runtimes/README.md`. For a personal run, locate the exact trained task
  and pass `--task-root` if requested. Leave packaged manifests in place.
- **The plot or movie looks unchanged after training.** `watch` shows the shipped
  example. Run the `biomarl-animate` line from the relevant training output.
- **The person has no video player handy, or you need to see the movie.**
  `uv run --locked python framework/.agents/skills/tour/scripts/movie_frames.py <movie.mp4>`
  writes a strip of frames as one PNG.

## Results

- **The score rose but the behaviour is not the intended one.** Look for the
  cheap route (a fixed direction, a constant output, dying or dividing as fast
  as allowed). Compare with untrained cells, vary the seed, and randomise what
  the cells should be responding to.
- **The score did not move in a quick run.** See step 6 of the recipe in
  `task_files.md`.
- **Results differ between two machines or two installs.** Check that both
  used `uv sync --locked` with the checked-in `uv.lock` (same JAX version), the same
  seed and the same settings.
