# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Regenerate Figures 1, 3 and 4 from their scientific inputs, then assemble their PDFs."""
import argparse
import os
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", choices=["1", "3", "4"], nargs="+")
    parser.add_argument("--pdf-python", default=sys.executable,
                        help="Python with pypdf, pypdfium2 and reportlab")
    args = parser.parse_args()
    for number in args.figures:
        if number == "4":
            subprocess.run([sys.executable, HERE / "figure4/generate.py"], check=True)
            continue
        layout = import_module(f"figure{number}.manuscript")
        with TemporaryDirectory(prefix=f"figure{number}-native-") as tmp:
            parts = Path(tmp)
            for script, *options in layout.generators(parts):
                # The IJ schematic imports the mechanism grid from the BioMARL checkout.
                # Archived simulators must resolve BioMARL through their own interpreter.
                env = {**os.environ, "MPLBACKEND": "Agg"}
                if str(script).endswith("population_size/schematics.py"):
                    repo = HERE.parents[1]
                    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
                print(f"Figure {number}: {script}", flush=True)
                subprocess.run([sys.executable, HERE / script, *options], check=True, env=env)
            subprocess.run([args.pdf_python, HERE / "manuscript_pdf.py", number,
                            "--native-parts", parts], check=True)


if __name__ == "__main__":
    main()
