# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Seed-level means and paired, episode-bootstrap intervals for the shape tests."""
import json
from pathlib import Path
import numpy as np

FOLDER=Path(__file__).resolve().parent/'evidence/shape'


def estimate(values,rng):
    v=np.asarray(values,float)
    lo,hi=np.quantile(rng.choice(v,(10000,len(v)),replace=True).mean(1),[.025,.975])
    return [len(v),float(v.mean()),float(lo),float(hi)]


def report(actor):
    rng=np.random.default_rng(102)
    rows=[r for r in json.loads((FOLDER/f"{actor}.json").read_text()) if r['seed']!=3]
    eligible=[r for r in rows if 'native' in r]
    def effects(base,vals):
        return dict(mean=estimate(vals,rng),delta=estimate(np.asarray(vals)-base,rng))
    early={c:effects(np.array([r['early']['native'] for r in rows]),[r['early'][c] for r in rows])
           for c in rows[0]['early']}
    tip_sides={zone:[estimate([r['native'][zone][i] for r in eligible if r['native'][zone] is not None],rng)
                     for i in range(4)] for zone in ('tip','sides')}
    late={}
    for cond in ('native','no_lateral_motor','no_vertical_motor','no_death','no_birth','protect_core','protect_shoulders'):
        late[cond]={k:effects(np.array([r['native']['late'][k] for r in eligible]),[r[cond]['late'][k] for r in eligible])
                    for k in ('height','width','occupied','cells')}
    balance=json.loads((FOLDER/f'{actor}-balance.json').read_text())
    dosage=json.loads((FOLDER/f'{actor}-sensing.json').read_text())
    sensing={name:{k:effects(np.array([row['native'][k] for row in dosage]),[row[name][k] for row in dosage])
                    for k in ('width','height')} for name in ('boost_shoulder_A_fate','boost_core_A_fate')}
    return dict(sensing=sensing,early=early,late=late,motion=tip_sides,
                balance={k:estimate([r['terms'][i] for r in balance if r['terms']],rng)
                         for i,k in enumerate(('survivors','birth','entry','death','exit','motor','recenter','net'))})


if __name__=='__main__':
    out={a:report(a) for a in ('reference','symbolic')}
    (FOLDER/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    for a,r in out.items():
        print(a,'early',[(k,round(v['mean'][1],2)) for k,v in r['early'].items()])
        print('surface',[(z,[round(v[1],3) for v in vs]) for z,vs in r['motion'].items()])
        for k,v in r['late'].items():
            print(k,[(name, np.round(v[name]['delta'][1:],2).tolist(),round(v[name]['mean'][1],2)) for name in ('width','height')])
        print('balance',[(k,round(v[1],4)) for k,v in r['balance'].items()])
