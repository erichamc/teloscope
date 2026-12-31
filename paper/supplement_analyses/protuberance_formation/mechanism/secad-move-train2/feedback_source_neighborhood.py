# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Extract the observed one-sender demonstration displayed in the source plate."""
import json

import numpy as np

from feedback_source_transport import NAMES, intervene
from replay import HERE, build


def main():
    sim=build("reference",True,shape_challenge=True,action_intervention=intervene,intervention_names=NAMES)
    base=sim(1641,"native",0,256)
    other=sim(1641,"one_poor_weak",48,49)
    t=48
    live=base["prev"][t]
    changed=np.flatnonzero(np.any(base["action"][t]!=other["action"][t],axis=1))
    assert len(changed)==1
    i=changed.item()
    later=base["prev"][t+1] & live & (base["life"][t+1]==base["life"][t])
    later[i]=False
    def relative(time):
        d=base["before"][time]-base["before"][time,i]
        return np.stack(((d[:,1]+5)%10-5,-d[:,0]),axis=1)
    nearest=np.argmin(np.where(later,np.linalg.norm(relative(t+1),axis=1),np.inf))
    obs=base["obs"][t,i]
    assert obs[3]>obs[2]
    axis=base["axis_xy"][t,i]
    direction=[float(axis[0]),float(-axis[1])]
    evidence=dict(seed=1641,hour=t,id=base["life"][t,live].tolist(),
        relative_position=relative(t)[live].tolist(),long_readings=base["obs"][t,live,1].tolist(),
        sender=int(base["life"][t,i]),receiver=int(base["life"][t+1,nearest]),long_direction=direction,
        delta_q=float(other["flux"][t,i,0]-base["flux"][t,i,0]),
        delta_a=float(other["obs"][t+1,nearest,0]-base["obs"][t+1,nearest,0]),
        distance=float(np.linalg.norm(relative(t+1)[nearest])))
    assert evidence["sender"]==102 and evidence["receiver"]==62
    (HERE/"evidence/feedback-source-neighborhood.json").write_text(json.dumps(evidence,indent=1)+"\n")


if __name__=="__main__":
    main()
