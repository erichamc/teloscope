# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Test the signed fate prediction at fixed tissue geometry and shared noise."""
import argparse
import json
import numpy as np
from replay import build,HERE
from policy import slope_gain


def test(actor,seeds):
    run=build(actor,True,concentration_challenge=True)
    result=[]
    for seed in seeds:
        native=run(seed,"native",0,256)
        row={"seed":seed}
        t=96
        a,d,ga,gd,dot,cross=native["obs"][t].T
        live=native["prev"][t]
        # For gD -> gD/2 both the gradient norm and dot halve.
        slope_term=np.asarray(slope_gain(d))*dot - np.sqrt(10.)*gd
        branch=np.where(slope_term>0,1,0)
        for cond in ("boost_A_fate","halve_D_fate","halve_grad_D"):
            tr=run(seed,cond,t,t+1)
            np.testing.assert_array_equal(native["before"][:t+1],tr["before"][:t+1])
            prior=native["death"][t]
            after=tr["death"][t]
            case={}
            for label,region in (("all",live),("slope_protects",live&(branch==0)),
                                 ("alignment_dominates",live&(branch==1))):
                case[label]=[int(region.sum()),int((prior&region).sum()),int((after&region).sum())]
            z=9.75-native["before"][t,:,0]
            case["new_death_depth"]=z[after&~prior].tolist()
            case["rescued_depth"]=z[prior&~after].tolist()
            row[cond]=case
        result.append(row)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("actor",choices=("reference","symbolic"))
    cli.add_argument("--seeds",type=int,nargs="+",required=True)
    cli.add_argument("--out",type=str,default="final")
    args=cli.parse_args()
    folder=HERE/"evidence"/args.out
    folder.mkdir(exist_ok=True,parents=True)
    (folder/f"{args.actor}-fate.json").write_text(json.dumps(test(args.actor,args.seeds),indent=2)+"\n")
