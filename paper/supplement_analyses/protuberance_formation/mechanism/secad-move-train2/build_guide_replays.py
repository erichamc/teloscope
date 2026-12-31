# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Refresh the offline replay bank in mechanism-guide.html with the archived task runtime."""
import base64
import json

import numpy as np

from confirm import CENTERS, dx, secondary, sector, summary
from movie import neighbors
from replay import HERE, build


def pack_frames(rollout, rival, primary):
    """Group by exact sector membership, then quantize positions for display only."""
    packed = bytearray()
    for t in range(257):
        positions = (rollout["before"][t, rollout["prev"][t]] if t < 256
                     else rollout["pos"][-1, rollout["alive"][-1]])
        y, x = positions.T
        raised = 9.75 - y > 1.25
        in_primary = raised & (abs(dx(x, primary)) < 1.25)
        in_rival = np.zeros_like(raised) if rival is None else raised & (abs(dx(x, rival)) < 1.25)
        order = np.argsort(np.where(in_rival, 0, np.where(in_primary, 1, 2)), kind="stable")
        packed.extend((len(positions), int(in_rival.sum()), int(in_primary.sum())))
        xy = np.column_stack((x, y))[order]
        packed.extend(np.rint(xy * (255 / 10)).clip(0, 255).astype(np.uint8).tobytes())
    return base64.b64encode(packed).decode("ascii")


def cell_samples(rollout, first, hours, basal):
    live = np.flatnonzero(rollout["prev"][first])
    if not len(live):
        return {}
    ids = rollout["life"][first, live]
    height = 9.75 - rollout["before"][first, live, 0]
    if basal:
        focal = 0 if 0 in ids else ids[np.argmin(abs(height))]
    else:
        focal = ids[np.argmax(height)]
    rows = {}
    for hour in hours:
        found = np.flatnonzero(rollout["prev"][hour] & (rollout["life"][hour] == focal))
        if len(found):
            rows[hour] = neighbors(rollout, hour, found[0])[:int(rollout["prev"][hour].sum())]
    return rows


def load_confirmations(actor):
    path = HERE / "evidence/final" / f"{actor}.json"
    return {row["seed"]: row for row in json.loads(path.read_text())}


def verify_native(rollout, row):
    for name, value in summary(rollout).items():
        np.testing.assert_allclose(value, row["native"][name], rtol=1e-6, atol=1e-6)


def generate():
    reference = build("reference", True, local_challenge=True)
    symbolic = build("symbolic", True, local_challenge=True)
    ref_results = load_confirmations("reference")
    sym_results = load_confirmations("symbolic")
    movie = json.loads((HERE / "evidence/movie.json").read_text())
    result = {}
    for seed in [3, *sorted(ref_results)]:
        native = reference(seed, "native", 0, 256)
        model = symbolic(seed, "native", 0, 256)
        if seed == 3:
            rival, primary = 1.1, 6.7
        else:
            verify_native(native, ref_results[seed])
            verify_native(model, sym_results[seed])
            counts = [sector(native, 96, x).sum() for x in CENTERS]
            primary = float(CENTERS[np.argmax(counts)])
            rival = secondary(native)
            assert rival == ref_results[seed].get("rescue", {}).get("center")
        item = dict(primary=primary, rival=rival, reference=pack_frames(native, rival, primary),
                    symbolic=pack_frames(model, rival, primary),
                    cells=dict(tip=cell_samples(native, 100, (100, 104, 108, 112), False),
                               base=cell_samples(native, 60, (60, 65, 70, 75, 80), True)))
        if rival is not None:
            protected = reference(seed, "protect_rival", 96, 128, rival)
            for field in ("before", "prev", "life"):
                np.testing.assert_array_equal(native[field][:97], protected[field][:97])
            item["rescue"] = pack_frames(protected, rival, primary)
            if seed == 3:
                for condition, roll in (("native", native), ("protect_rival", protected)):
                    for x in (primary, rival):
                        assert [int(sector(roll, t, x).sum()) for t in range(256)] == movie[condition]["counts"][str(x)]
            else:
                assert [int(sector(protected, t, rival).sum()) for t in (128,160,192)] == ref_results[seed]["rescue"]["protected"]
        result[seed] = item
    return result


if __name__ == "__main__":
    bank = generate()
    page = HERE / "mechanism-guide.html"
    prefix = '<script id="frames" type="application/json">'
    beginning, rest = page.read_text().split(prefix, 1)
    _, ending = rest.split("</script>", 1)
    page.write_text(beginning + prefix + json.dumps(bank, separators=(",", ":")) + "</script>" + ending)
    print(f"Embedded {len(bank)} seeds and {sum('rescue' in seed for seed in bank.values())} paired rescue runs.")
