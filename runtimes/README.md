# Choosing a runtime

Each task’s `framework.lock.json` describes its current framework. A run’s `run.yaml` separately records the framework source, installed package and task source reported at training time. Three legacy runs lack a framework source digest.

| Runs | Code used in this checkout |
| --- | --- |
| 381 | The current framework and task. Loading permits the historical framework digest to differ. |
| 37 Protuberance formation runs | Three archived framework versions with the corresponding task providers. |
| 3 Organizer election runs | One archived framework version that includes the position history required by the reward. |

[The runtime index](index.json) binds each exception to local source. The distributed Python files carry a Teloscope attribution header. The dispatcher removes only that exact header in a separate cached copy, checks the resulting bytes against the original source and task digests, builds the framework into a separate cache, checks its installed package against training metadata and starts a fresh Python process. It shares the locked workspace dependencies. The first build may need network access for build tools. Set `BIOMARL_RUNTIME_CACHE` to choose another cache directory.

The public task packages, provider names and saved configuration references use the names in the figures. A provider fingerprint includes module paths and source bytes, so renaming a module changes it. Where needed, `original_provider_digests` preserves the training fingerprints, and the released metadata describes the named providers used here. The three old growth frameworks import their original task module. A local alias binds those imports to the verified Protuberance formation sources inside the archived process.

The public task copy can differ from the launch capsule after renaming and removal of private deployment metadata. The published task digest in the runtime index checks the code distributed here. The original recorded task digest remains in the training identity.

## Train Organizer election

From the repository root, use the selected run to choose the historical code. The following command starts a fresh one-update training run on the published task. Its reward uses the archived position history.

```sh
uv run --locked biomarl-runtime train tasks/organizer_election/runs/seed1 \
  experiment_file=tasks/organizer_election/configs/organizer_election_paper.yaml \
  logging=off run.steps=1 training.use_two_stream_rewards=true \
  training.global_credit_mode=agent_life_gae training.agent_global_critic_input_profile=compact_state training.horizon=192
```

To repeat a published training run with all of its saved settings, use `scripts/retrain.py`. It selects the archived version in the same way.

```sh
uv run --locked python scripts/retrain.py tasks/organizer_election/runs/seed1
```

## Analyze or animate a run

```sh
run=tasks/protuberance_formation/runs/anchor-newreward-h256-seed0
uv run --locked biomarl-runtime check "$run"
uv run --locked biomarl-animate "$run" --steps 24 --backend cpu --output growth.mp4
uv run --locked biomarl-runtime script "$run" analysis.py "$run"
```

The last command runs your own script, passing its arguments unchanged. Run only trusted scripts. Package selection isolates imports and does not sandbox Python.

## What the checks establish

[The inventory](inventory.json) hashes each public run record and its exported metadata and configs. Each run also records weight hashes and the hashes of the original JSON before path redaction. The release checker validates these files, verifies task locks, and loads parameters under the selected code. For the 40 archived runs, the loader requires strict replay compatibility. For the other runs, successful loading establishes compatibility with the current reader.

The paper has [97 numerical references](../paper/supplement_analyses/survey_task_grid/replays.json) from 54 runs. Replaying compares array names, shapes, dtypes and values against the stored hashes. This is a narrower test than reproducing training or every behavior of every policy.

## Framework versions used for training

[teloscope-historical-frameworks.zip](teloscope-historical-frameworks.zip) holds the source of 14 further framework versions, with which 377 of the runs were trained. Its `index.json` covers all 19 recorded versions, including the five in [frameworks/](frameworks), and lists the runs trained with each. The archive is a record of the training code. The commands above do not use it.
