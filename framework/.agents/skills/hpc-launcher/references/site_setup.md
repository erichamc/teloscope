# Set up a Teloscope cluster from a laptop

Work from the **Teloscope root** throughout this page. Start with the person's goal. A single training test can use [the ordinary Slurm job](../../../../../docs/compute.md#slurm-cluster). Use this guide for a reusable remote workflow with packaged research tasks. A dedicated GPU server without Slurm uses the [remote GPU path](../../../../../docs/compute.md#remote-gpu).

## Fill in the site once

1. Read the user's answers and check for an existing `framework/configs/local_config.yaml`. Reuse known values. Ask only for missing information, beginning with the site documentation, SSH alias and approved working directory. Establish whether the person wants guidance, local preparation, or an actual launch. Never ask them to paste credentials or MFA codes.
2. Confirm with the site how the login node reaches Slurm and how workers see shared storage. Identify the partition, billing account if required, QoS, GPU request format, time and memory limits, optional constraint, modules and supported driver. Check whether the login node permits controller execution and dependency installs. The first build needs access to the locked dependencies or a populated cache. Use the simple allocated-worker flow if the controller cannot run here.
3. For a new site, copy `framework/configs/local_config.example.yaml` to the ignored `framework/configs/local_config.yaml`. Preserve existing settings and switch to a separate file under `runs/sites/` for a second site. Check the chosen file with `git check-ignore`. Fill in the user's actual values locally. Keep site details out of shared skills and tracked templates. Settings can be corrected later when the user changes machines.
4. Under `hpc`, use `username@host-or-alias` for `ssh_host` so the poller can identify the remote user. Set the remote Teloscope root, absolute uv and controller Python executables, target platform and Python version. A remote root `uv sync --locked` can provide the controller Python at `.venv/bin/python` on a permitted setup node. Verify its dependencies and paths. Set narrow writable capsule, environment and output roots on shared storage. Keep the base store and uv cache on the same filesystem. Verify the staging directory in the generated SSH command. The current launcher assumes a writable `/home/username` for that path. If the site uses a different layout, use the single-job route until staging is configured appropriately. Never infer a home path from the person's local username.
5. Record confirmed preferences under `onboarding`. This section guides the agent. It is **not applied automatically**. Reconcile it with the current request and translate it into `--resource` arguments below. Use `partition`, `qos`, `timeout_min`, `gpu_type`, `device` and `num_envs` directly. Use `hydra.launcher.account`, `hydra.launcher.constraint`, `hydra.launcher.cpus_per_task` and `hydra.launcher.additional_parameters.mem` for those fields. Omit unset values. Check the resulting overrides, including the default memory request and effective GPU count. On another visit or if the user changes an answer, update only the relevant local preferences and recreate the plan. Avoid editing existing scientific or deployment records.

## Can this cluster use the batch launcher?

- The example below uses a Slurm partition accepting `gpu:1` with **CUDA 13 compatible workers**. `gpu_type=generic` avoids a site-specific availability probe. With `device=gpu`, this planner defaults to CUDA 13 for a generic request. `gpus_per_node=null` leaves just the GRES request.
- A named GPU request needs both a supported mapping in `framework/biomarl/utils/project_env.py` and the site's `~/gpu_available_for_account.py` on the controller. That optional program must return the “By type” table read by `_parse_gpu_probe_output`. A standard Slurm installation may lack it. Do not invent a GPU name, install a substitute, or silently change the requested hardware.
- Compare `remote.accelerator` in the plan with the confirmed GPU and driver. A generic request on a mixed fleet can be unsuitable. If the site needs CUDA 12, lacks a matching probe, or uses another scheduler, use the explicit GPU environment with a site-approved job or interactive allocation in `docs/compute.md`. The preference `cuda_extra` by itself does not change a deployment.
- The starter test uses one device and one update. Report the effective resource request and any unresolved assumptions. Never equate a generated plan with a successful submission.

## Prepare a plan locally

For a first example use a new working directory under `runs/` and the included Cued aggregation task. These commands write local files only. If the directory already exists, use a fresh name throughout to avoid replacing an earlier file. The first command asks Hydra for the complete training configuration. The experiment YAML alone lacks the runner settings, and saved paper runs may contain the original online logging preferences.

```sh
mkdir -p runs/first-cluster
uv run --locked biomarl-train experiment=teloscope/cued_aggregation logging=off run.steps=1 --cfg job --resolve > runs/first-cluster/runner.yaml
```

Inspect the resolved configuration. Require the desired training length, device and logging policy in the final variant. For onboarding, keep `logging.wandb.enabled` false unless the person requested tracking. For offline W&B, replace `logging=off` above with `logging=wandb logging.wandb.mode=offline` **before** saving the file. For online tracking, confirm the project and worker access as described in `docs/compute.md`. A saved `runner_config_file` takes precedence over later command-line logging settings.

Substitute the confirmed partition and other site resources. Here `gpu` is an example partition name.

```sh
uv run --locked biomarl-experiment --task-root tasks/cued_aggregation continue \
  --framework-root framework --parent "resolved-config:$PWD/runs/first-cluster/runner.yaml" \
  --label first_gpu --override compute.device=gpu \
  --resource device=gpu --resource gpu_type=generic --resource gpus_per_node=null \
  --resource num_envs=1 --resource partition=gpu --resource timeout_min=10 \
  --resource hydra.launcher.cpus_per_task=2 --resource hydra.launcher.additional_parameters.mem=8GB
```

Read `status` and `preflight.blockers`. Continue only on `ready`. Use the returned `variant_id` in place of `VARIANT_ID` below. Keep the profile path explicit across preparation and polling.

```sh
uv run --locked biomarl-experiment --task-root tasks/cued_aggregation verify --framework-root framework --variant VARIANT_ID
uv run --locked biomarl-experiment --task-root tasks/cued_aggregation deploy-hpc --variant VARIANT_ID --framework-root framework --local-config framework/configs/local_config.yaml
```

Review the generated request, deployment ID, four transport commands, exact remote paths, accelerator and planned registry. Keep local paths and deployment records out of public commits. **Stop here for a setup or planning request.** Show the user what was checked and what will consume resources.

For an authorized submission, follow the launcher skill's transport procedure. Use the returned `finalize_command` with the workspace executable, preserving the deployment ID and quoting local paths containing spaces. Give the poller the selected config path, exact fetched registry, task, submission and output roots. Keep the profile that was used for this submission even if the next job uses a different site.
