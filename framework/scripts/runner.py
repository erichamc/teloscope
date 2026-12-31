# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compatibility wrapper for the installed :mod:`biomarl.runner` entrypoint."""

from __future__ import annotations

if __name__ == "__main__":  # pragma: no cover
    # Preserve the source-tree config path while using the same lightweight
    # task boundary as the installed entrypoint.
    import hydra
    from omegaconf import DictConfig

    from biomarl.submit import run_training_task

    @hydra.main(version_base=None, config_path="../configs", config_name="runner")
    def _source_hydra_main(cfg: DictConfig) -> None:
        run_training_task(cfg)

    _source_hydra_main()
else:
    # Preserve import-time monkeypatching and private helper access used by
    # historical source-tree callers while keeping one implementation module.
    import sys
    from biomarl import runner as _runner

    sys.modules[__name__] = _runner
