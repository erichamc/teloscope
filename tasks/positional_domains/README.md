# Positional domains

The canonical survey uses the extracellular three-band objective, width 0.25 and training seed 1. The [training record](runs/seed1/run.yaml) links this run to its original configuration and the [mathematical treatment](runs/seed1/mechanism/mathematics.md) describes the mechanism.

## Historical configurations

Independent fixed-population BioMARL capsule for learning four ordered,
alternating secA on/off positional domains from a broad source cue.

The `configs/positional_domains_coarse_persistent.yaml` choice keeps the baseline macroscopic
footprint while using a complete-shell 91-cell tissue and the versioned `_v3`
reward with recoverable episode-level secA pattern persistence.

The replacement `configs/positional_domains_three_zone_flag_simple_persistent.yaml`
choice uses 91 tissue cells and three direct output zones: secA, secB, and secC
are each high in one different zone and low elsewhere. An exogenous secD
gradient is present for steps 0--63 of the 256-step episode and exactly zero
from step 64 onward. Semantic-v4 rewards current one-hot flag quality multiplied
by a smooth penalty for output-state changes, with no acquisition gate or
stored target snapshot.
