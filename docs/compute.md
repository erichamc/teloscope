# Train on a GPU or a cluster

Ask an agent with the Teloscope folder open **“Help me use the GPU I have access to.”** Tell it whether that means this computer, a remote machine or a university cluster. If you know the name of the system or have its user guide, share that. Keep passwords, private keys and login codes out of chat.

The [local tour](../framework/examples/README.md) works on a CPU and is the default. You can start here directly. The first compute check trains **Population size control** for one update, enough to check that the GPU can run the trainer and save a result. Learning takes more practice.

| Where you can train | Ask your agent | Start here |
| --- | --- | --- |
| Linux workstation with an NVIDIA card | “Check this GPU and try one training update.” | [Local GPU](#local-nvidia-gpu) |
| Dedicated remote machine | “I have an SSH login to a GPU machine. Help me run the example there.” | [Remote GPU](#remote-gpu) |
| University or shared cluster | “Help me set up my cluster. Show me the job before submitting.” | [Slurm](#slurm-cluster) |
| Multiple research runs from a laptop | “Prepare a batch plan for this task on my cluster.” | [Remote launcher](#remote-launcher-for-research-tasks) |

## Before connecting

The agent should use answers already given. Establish where training is allowed, which machine holds the checkout and where results should go. A login node is for access and permitted setup. Use a compute allocation for simulation. Ask for the site's scheduler instructions if the system is unfamiliar. For a scheduler other than Slurm, use the site's allocation procedure and the GPU steps inside that allocation.

Keep a local tour local unless the person selects another machine. Before a transfer, remote install, job submission or paid allocation, establish authorization for that action. Show the destination, files, resource request and time limit. A request for setup alone ends with a checked plan. Never provision a rental as a side effect. Cluster accounts and quotas are site-specific.

## Tracking on the training machine

The starter GPU and Slurm commands print progress and save results without a W&B login. For [optional tracking](start/README.md#optional-experiment-tracking), add the same settings to the `train` command on the worker. Offline mode works without a login. For online runs, check that the site allows outbound access and use its approved way to make credentials available to the job. Keep keys out of scripts, profiles and chat. Signing in on your laptop alone does not sign in a remote worker.

## Local NVIDIA GPU

Run these commands from the Teloscope root on the **training machine**. Use the same procedure in an interactive GPU allocation. Start with `nvidia-smi` and the site's supported GPU and driver versions. A GPU used for rendering does not establish that training can use it.

Choose one extra. [JAX's Linux requirements](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu) give these minimums for the NVIDIA wheels. Check your site for additional constraints.

| Extra | NVIDIA driver | Compute capability |
| --- | --- | --- |
| `cuda12` | 525 or newer | 5.2 or newer |
| `cuda13` | 580 or newer | 7.5 or newer |

The workspace locks both alternatives for Python 3.11 or later. The example below uses Python 3.13 and CUDA 12. Substitute `cuda13` for a compatible system. Use a [separate uv environment](https://docs.astral.sh/uv/concepts/projects/config/#project-environment-path) so switching back to the CPU tour leaves the GPU install intact. On a cluster do the download step once where the site permits it, on storage available to workers.

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --all-packages --python 3.13 --extra cuda12
```

On the GPU machine or allocated worker, run

```bash
.venv-gpu/bin/biomarl-example machine
.venv-gpu/bin/biomarl-example train population_size --gpu --updates 1
```

Look for `gpu` in the JAX devices, a completed update and the saved artifact path. The trainer refuses CPU fallback with `--gpu`. Check the allocation, driver, GPU visibility and selected environment if it fails. If installation fails on a worker with no internet, prepare the environment on a compatible host with shared storage or use the site's package mirror. Consult the site before changing driver or module settings.

For the [128-update tour](start/README.md#train-your-own-rule), run `.venv-gpu/bin/biomarl-example train population_size --gpu --updates 128`. Replay the saved rule to see `population.png`. For an installed paper task, try `.venv-gpu/bin/biomarl-train experiment=teloscope/cued_aggregation logging=off compute.device=gpu run.steps=1`. Keep using binaries under `.venv-gpu/bin/`, including `biomarl-animate` with the training command's printed run path and arguments. Plain `uv run` uses the default workspace environment.

## Remote GPU

Use a machine the person already controls or has been allocated. Check whether SSH opens a dedicated worker or a login node. If it is a login node, follow [Slurm](#slurm-cluster) or the site's scheduler guide. For a dedicated worker:

1. Use the person's existing SSH alias and authentication. Confirm the approved project directory, free space, GPU access and whether storage survives shutdown.
2. Open the same Teloscope revision there. For a published checkout, clone it on the host. For local changes, agree on a clean source transfer to a fresh directory. Omit virtual environments, credentials, local settings and personal outputs. Keep the distributed `tasks/*/runs/` and example weights.
3. Run the [GPU steps](#local-nvidia-gpu) there. Check the saved summary and weights on that host. For longer runs use the site's persistent session or job service.
4. Record the host and exact run path. If requested, copy the selected run folder into a new local folder under `runs/` and use the printed replay arguments locally. Show the result and distinguish remote training from local rendering. Confirm outputs are safe before ending a temporary allocation.

## Slurm cluster

Get the approved account, partition, GPU request syntax, time and memory limits, optional QoS, shared work directory and any required modules from the user or site documentation. Reuse the person's settings on subsequent visits. Check if an interactive GPU allocation is already active. If so, run the GPU steps there without requesting a second job.

For batch-only access, prepare `.venv-gpu` once at the shared checkout as above. Read [the starter job](../scripts/first_gpu_job.sh). It requests one node, one GPU, two CPU cores, 8 GB and ten minutes. Match the site's GPU directive, account, partition and limits before using it. Submit from the Teloscope root. Only use one GPU request syntax. If editing the script, save a personal copy under `runs/` and use that same path for both checks and submission.

```bash
bash -n scripts/first_gpu_job.sh
sbatch --test-only scripts/first_gpu_job.sh
```

Apply any required site flags such as `--partition` and `--account` only to `sbatch`, before the script path. [Slurm's test mode](https://slurm.schedmd.com/sbatch.html#OPT_test-only) checks the request without submitting it. It cannot verify the worker environment. If unsupported, report the syntax check separately.

With authorization for this job, repeat the reviewed `sbatch` command without `--test-only`. Record the returned job ID and submission directory. Follow that ID with `squeue -j JOB_ID` and, if available, `sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed`. Read `teloscope-first-JOB_ID.log` in the submission directory. It prints the unique job directory under `runs/first-gpu/`. Confirm the final state, GPU training update and `runner_summary.json` with a saved artifact. A job disappearing from the queue alone is inconclusive.

For the full tour exercise, replace `--updates 1` with `--updates 128` in a personal copy of the script and review the time limit again. This simple job has a Slurm ID and log. The batch launcher below uses a different record.

## Remote launcher for research tasks

Ask the [HPC launcher](../framework/.agents/skills/hpc-launcher/SKILL.md) to configure a reusable site and prepare a plan from your laptop. It can stage individual task variants or batches and hand a registry to the [poller](../framework/.agents/skills/hpc-poller/SKILL.md). It requires a compatible Slurm site. Use the [site setup and worked example](../framework/.agents/skills/hpc-launcher/references/site_setup.md) to check compatibility before submission. The local tour, a dedicated GPU and the single Slurm example use no launcher profile.

## What has been checked

Both CUDA dependency sets resolve from the lock. The starter script passed a shell syntax check and rejected a CPU-only worker. A remote batch plan was generated locally against a sample profile. These checks did not run a physical NVIDIA GPU or submit a job. Verify the environment on the user's worker before claiming it is ready.
