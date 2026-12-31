#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Say whether it is time to ask the user about starring Teloscope on GitHub.

    python3 scripts/star_prompt.py setup   # after the first example has been shown
    python3 scripts/star_prompt.py use     # after each later piece of work with Teloscope
    python3 scripts/star_prompt.py stop    # the user said yes, or asked not to be asked again

Prints ASK or SKIP. It says ASK at most twice in a checkout: at setup, and once more after several uses.
It never contacts GitHub. The counts are in .teloscope/star.json, which git ignores.
"""

import json
import os
from pathlib import Path
import sys

STATE = Path(__file__).resolve().parents[1] / ".teloscope/star.json"
USES_BEFORE_SECOND_ASK = 5


def decide(event, state):
    """The answer to print, and the state to save."""
    state = {"asked": 0, "uses": 0, "stopped": False, **state}
    ask = False
    if event == "stop":
        state["stopped"] = True
    elif event == "setup":
        ask = not state["stopped"] and state["asked"] == 0
        state["asked"] = max(state["asked"], 1)
    elif event == "use":
        state["uses"] += 1
        ask = not state["stopped"] and state["asked"] < 2 and state["uses"] >= USES_BEFORE_SECOND_ASK
        if ask:
            state["asked"] = 2
    return "ASK" if ask else "SKIP", state


def main(argv):
    if len(argv) != 1 or argv[0] not in ("setup", "use", "stop"):
        print(__doc__)
        return 2
    if os.environ.get("CI"):
        print("SKIP")
        return 0
    try:
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        answer, state = decide(argv[0], state)
        STATE.parent.mkdir(exist_ok=True)
        STATE.write_text(json.dumps(state) + "\n")
    except (OSError, ValueError):
        answer = "SKIP"  # Without a record of earlier questions, do not ask.
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
