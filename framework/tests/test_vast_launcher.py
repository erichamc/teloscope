# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from hydra.core.utils import JobStatus, JobReturn

from hydra_plugins.hydra_vast_launcher.vast_launcher import VastLauncher


class DummyLauncher(VastLauncher):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen_chunks = []

    def _run_chunk(self, chunk):
        self.seen_chunks.append([job.seq_idx for job in chunk])
        results = []
        for job in chunk:
            ret = JobReturn(overrides=job.overrides)
            ret.status = JobStatus.COMPLETED
            ret.return_value = None
            results.append((job.seq_idx, ret))
        return results


def test_append_overrides_bash_command():
    launcher = VastLauncher(
        image="ghcr.io/example/biomarl:main",
        command=["bash", "-lc", "python scripts/runner.py"],
    )
    result = launcher._append_overrides(
        ["bash", "-lc", "python scripts/runner.py"],
        ["run.seed=0", "training.horizon=256"],
    )
    assert result[0] == "bash"
    assert result[1] == "-lc"
    assert "run.seed=0" in result[2]
    assert "training.horizon=256" in result[2]


def test_launch_chunks_jobs():
    launcher = DummyLauncher(
        image="ghcr.io/example/biomarl:main",
        command=["python", "scripts/runner.py"],
        jobs_per_instance=2,
        max_instance_count=1,
    )
    job_overrides = [[f"run.seed={idx}"] for idx in range(5)]
    results = launcher.launch(job_overrides, initial_job_idx=0)
    assert len(results) == 5
    assert all(ret.status == JobStatus.COMPLETED for ret in results)
    assert len(launcher.seen_chunks) == 3
    assert all(len(chunk) <= 2 for chunk in launcher.seen_chunks)


def test_offer_query_uses_dph_and_region_eq():
    launcher = VastLauncher(
        image="ghcr.io/example/biomarl:main",
        region="US",
        max_price_per_hour=2.5,
    )
    query = launcher._build_offer_query()
    assert "dph<=" in query
    assert "geolocation=US" in query


def test_offer_query_quotes_region_list_and_normalizes_gpu():
    launcher = VastLauncher(
        image="ghcr.io/example/biomarl:main",
        region="US,CA",
        gpu_type="RTX 4090",
    )
    query = launcher._build_offer_query()
    assert "gpu_name=RTX_4090" in query
    assert "geolocation in ['US','CA']" in query
