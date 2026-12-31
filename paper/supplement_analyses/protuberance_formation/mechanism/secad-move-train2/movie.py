# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Trace the recorded movie, two comparison episodes and the rival-bud rescue."""
import json
from pathlib import Path
import numpy as np
from confirm import sector, dx
from replay import build, HERE


def patch_budget(r, c, start=96,end=128):
    births = deaths = incoming = outgoing = 0
    for t in range(start,end):
        pre = r["life"][t,r["prev"][t]]
        post = r["life"][t+1,r["prev"][t+1]]
        s = set(map(int,r["life"][t,sector(r,t,c)]))
        u = set(map(int,r["life"][t+1,sector(r,t+1,c)]))
        births += len(u-set(post).intersection(pre))
        deaths += len(s-set(post))
        incoming += len((u-s).intersection(pre))
        outgoing += len((s-u).intersection(post))
    change = int(sector(r,end,c).sum()-sector(r,start,c).sum())
    assert change == births-deaths+incoming-outgoing
    return dict(births=births,deaths=deaths,incoming=incoming,outgoing=outgoing,change=change)


def neighbors(r,t,slot):
    pos = r["before"][t]
    dist = np.linalg.norm(dx(pos,pos[slot]),axis=1)
    ix = np.argsort(np.where(r["prev"][t],dist,np.inf))[:3]
    return [dict(life=int(r["life"][t,i]), yx=pos[i].tolist(), fields=r["obs"][t,i,:2].tolist(),
                 grad_norms=r["obs"][t,i,2:4].tolist(), dot=float(r["obs"][t,i,4]),
                 flux=r["flux"][t,i].tolist(), motor_yx=r["vel"][t,i].tolist(),
                 death=bool(r["death"][t,i])) for i in ix]


def main():
    run = build("reference",True,local_challenge=True)
    native = run(3,"native",0,256)
    out = {}
    for key in ("native","protect_rival","protect_winner"):
        r = native if key=="native" else run(3,key,96,128)
        np.testing.assert_array_equal(r["before"][:97],native["before"][:97])
        out[key] = dict(score=float(r["reward"].mean(dtype=float)),peak=float(r["height"].max()),
            peak_time=int(r["height"].argmax()+1), counts={str(c):[int(sector(r,t,c).sum()) for t in range(256)]
            for c in (1.1,6.7)}, budget={str(c):patch_budget(r,c) for c in (1.1,6.7)})
    times=(48,64,80,96,112,128,180,240)
    out["snapshots"] = {str(t):native["before"][t,native["prev"][t]].tolist() for t in times}
    out["neighborhoods"] = {}
    for seed in (3,0,11):
        r = native if seed==3 else run(seed,"native",0,256)
        tip = int(np.argmax(np.where(r["prev"][100],9.75-r["before"][100,:,0],-1)))
        life = r["life"][100,tip]
        samples = {}
        for t in (60,65,70,75,80,100,104,108,112):
            ids = np.flatnonzero(r["prev"][t] & (r["life"][t]==(0 if t<100 else life)))
            if len(ids):
                samples[str(t)] = neighbors(r,t,ids[0])
        out["neighborhoods"][str(seed)] = samples
    live = native["prev"]
    dot = native["obs"][...,4]
    out["source"] = dict(mean_flux=native["flux"][live].mean(0).tolist(),
        by_alignment={str(lo):native["flux"][live & (dot>=lo) & (dot<hi)].mean(0).tolist()
                      for lo,hi in ((-100,0),(0,5),(5,15),(15,22),(22,100))})
    out["source_controls"] = {}
    for name in ("no_Base_secA","no_Base_secD","no_adhA","no_birth"):
        out["source_controls"][name] = []
        for seed in (0,1,3,11):
            r = run(seed,name,0,256)
            out["source_controls"][name].append([seed,float(r["reward"].mean()),
                                                float(r["height"].max()),int(r["alive"][-1].sum())])
    # Reuse one compiled graph for the three pure steering alternatives and shuffles.
    challenge = build("reference",False,extra_interventions=True)
    out["alternatives"] = {}
    for condition in ("native","mix_death","mix_secretion","up_A","down_D","difference"):
        rows=[]
        for seed in (3,0,11,1):
            r=challenge(seed,condition,0,256)
            rows.append([seed,float(r["reward"].mean()),float(r["height"].max()),int(r["alive"][-1].sum())])
        out["alternatives"][condition]=rows
    (HERE/"evidence").mkdir(exist_ok=True)
    (HERE/"evidence/movie.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__ == "__main__":
    main()
