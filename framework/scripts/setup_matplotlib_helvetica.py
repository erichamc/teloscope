#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Convert macOS Helvetica TTC faces to TTF and register them with Matplotlib."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from fontTools.ttLib import TTCollection


DEFAULT_SOURCE = Path("/System/Library/Fonts/Helvetica.ttc")
FACE_FILENAMES = {
    "Helvetica": "Helvetica-Regular.ttf",
    "Helvetica Bold": "Helvetica-Bold.ttf",
    "Helvetica Oblique": "Helvetica-Oblique.ttf",
    "Helvetica Bold Oblique": "Helvetica-BoldOblique.ttf",
    "Helvetica Light": "Helvetica-Light.ttf",
    "Helvetica Light Oblique": "Helvetica-LightOblique.ttf",
}


def _font_name(font, name_id: int) -> str:
    for name in font["name"].names:
        if name.nameID != name_id:
            continue
        try:
            value = name.toUnicode()
        except UnicodeDecodeError:
            continue
        if value:
            return value
    return ""


def _output_dir() -> Path:
    return Path(matplotlib.get_cachedir()) / "fonts" / "ttf"


def _cache_file() -> Path:
    return Path(matplotlib.get_cachedir()) / f"fontlist-v{font_manager.FontManager.__version__}.json"


def convert_helvetica_faces(source: Path, output_dir: Path) -> list[Path]:
    if not source.exists():
        raise FileNotFoundError(f"Helvetica TTC source does not exist: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    converted: list[Path] = []
    collection = TTCollection(str(source))
    for font in collection.fonts:
        full_name = _font_name(font, 4)
        filename = FACE_FILENAMES.get(full_name)
        if filename is None:
            continue
        output_path = output_dir / filename
        font.save(output_path)
        converted.append(output_path)

    if not converted:
        raise RuntimeError(f"No Helvetica faces were extracted from {source}")
    return converted


def refresh_matplotlib_font_cache(font_paths: Iterable[Path]) -> None:
    manager = font_manager._load_fontmanager(try_read_cache=False)
    font_manager.fontManager = manager
    font_manager.findfont = manager.findfont
    for font_path in font_paths:
        manager.addfont(str(font_path))
    font_manager.json_dump(manager, _cache_file())


def verify_bold_helvetica() -> Path:
    prop = FontProperties(family="Helvetica", weight="bold")
    resolved = Path(font_manager.fontManager.findfont(prop, fallback_to_default=False))
    if not resolved.name.startswith("Helvetica-Bold"):
        raise RuntimeError(
            "Matplotlib did not resolve bold Helvetica to the converted TTF; "
            f"resolved {resolved}"
        )
    return resolved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract macOS Helvetica TTC faces into Matplotlib's cache directory "
            "and refresh fontlist-v*.json so bold Helvetica resolves correctly."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Source TTC file. Default: {DEFAULT_SOURCE}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_output_dir(),
        help="Directory for converted TTF files. Default: Matplotlib cache/fonts/ttf.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    converted = convert_helvetica_faces(args.source, args.output_dir)
    refresh_matplotlib_font_cache(converted)
    resolved = verify_bold_helvetica()

    print(f"Converted {len(converted)} Helvetica faces:")
    for path in converted:
        print(f"  {path}")
    print(f"Refreshed Matplotlib font cache: {_cache_file()}")
    print(f"Bold Helvetica resolves to: {resolved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
