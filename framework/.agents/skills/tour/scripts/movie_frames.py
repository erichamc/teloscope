#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Lay evenly spaced frames of a movie side by side in one PNG.

Usage
-----
python .agents/skills/tour/scripts/movie_frames.py runs/examples/find_the_source/trained.mp4 --frames 5

Writes ``<movie stem>_frames.png`` next to the movie (or ``--output``). An
agent can read the PNG to see what happened; a person without a video player
gets the start, middle and end at a glance. Time runs left to right.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def frame_strip(movie: Path, count: int, gap: int = 8) -> tuple[np.ndarray, list[int], int]:
    frames = [np.asarray(frame)[..., :3] for frame in imageio.get_reader(str(movie))]
    if not frames:
        raise SystemExit(f"{movie} holds no frames.")
    count = max(1, min(int(count), len(frames)))
    picks = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, count)})
    height = frames[0].shape[0]
    spacer = np.full((height, gap, 3), 255, dtype=np.uint8)
    pieces: list[np.ndarray] = []
    for index in picks:
        if pieces:
            pieces.append(spacer)
        pieces.append(frames[index].astype(np.uint8))
    return np.concatenate(pieces, axis=1), picks, len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("movie", type=Path)
    parser.add_argument("--frames", type=int, default=5, help="How many frames to show (default 5).")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    strip, picks, total = frame_strip(args.movie, args.frames)
    output = args.output or args.movie.with_name(f"{args.movie.stem}_frames.png")
    imageio.imwrite(output, strip)
    print(f"Wrote {output}: frames {', '.join(str(i) for i in picks)} of {total} (0 is the start), left to right.")


if __name__ == "__main__":
    main()
