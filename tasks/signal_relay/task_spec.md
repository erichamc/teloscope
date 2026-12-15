# Signal relay

Cells in a sheet learn to transmit a sequence of fieldX pulses from the left border to the right border. The rightmost cells should reproduce that sequence through secA secretion. The objective rewards fidelity and speed. A fixed-delay comparison is described below.

## Design and sensitive components

The task supplies the cue and episode-level reward providers. The environment uses hourly steps, a 104-cell sheet, passive mechanics, local field and contact observations, four signaling channels and two surfaces.

Six distinct 12-step unit fieldX pulses: sample six distinct sorted integers
from 0..66 and add 12*i, producing nonoverlapping pulses with at least one
quiet step between them and last offset <=138. Resample from episode exo_key.
A set-mode nondiffusing fieldX stripe x<1 reaches leftmost cells only.
Right-border cells x>=9 are selected from each pre-action compact critic
position; verify passive movement preserves ten-cell border membership.
Cue schedule and target stay inaccessible to actors beyond local fieldX.

Actual secretion is reconstructed with the existing biochemical integrator
and pre-action intracellular state, as in the earlier signaling task. Target secretion is
0.5 simulator amount/hour during pulses and zero otherwise. Average squared
normalized error across output cells, balance on/off durations equally, and
use fidelity F=1-4*balanced_MSE. Thus exact replay scores 1; the best constant
half-amplitude output scores 0, silence and sustained full output score -1.
No clipping hides overshoot. Signal relay chooses ONE common integer lag 0..54
maximizing F-lag/108 (up to 0.5 cost), resolving ties toward shorter delay.
The delayed relay variant uses lag 36 without speed penalty. This is whole-episode alignment;
assign its additive sample contributions before GAE, explicitly using the
complete rollout to choose the fast lag. No individual reward terms.
Validate/reset-only full 192-step trajectories; no crossing episode boundaries.

Retain numeric rate caps 1 and no production constraint, movement, births,
death, differentiation, mutations or extra noise. Passive forces remain.
Longer credit settings gamma/global gamma .99, lambda .98; 1024 updates,
64 environments, horizon192, minibatch16384, one seed/task. H200 placement is
separate deployment metadata, normal QoS 240 minutes as in recent sheet jobs.
No prescribed excitable kinetics; successful output alone does not prove an
excitable rather than diffusive strategy, which requires later assessment.


## Mechanical validation and scale

Ten task tests passed across the paired capsules, including installed provider
and Hydra discovery, manifest inputs, source/package/runner equivalence,
1,000 unique six-pulse schedules, JIT objective controls, the full 192-step
cue-observation trace, actual efflux reconstruction, and one real MAPPO update
per task. Individual rewards stayed unchanged at zero; episode hook replacement
is idempotent and rejects shifted/cross-boundary rollouts.

The 104-cell sheet retains the requested prior geometry: nominal disk area
fraction .8168, grid spacing .15625, and maximum passive displacement .3354.
Ten cells remain on each border for the entire episode. Native sampling maps
position component 0 to field spatial axis 0; the cue stripe follows that
runtime convention. secA/C half-lives are 3.466 h, secB/D 34.657 h. Spectral
diffusion coefficients are in grid units: sqrt(D/decay) is .316, 1, 1, 3.162
voxels for secA/B/C/D. These retain the sheet signaling repertoire; they do
not establish trained relay or excitability.

Analysis: run `analysis/analyze_signal_relay_environment.py` using the
BioMARL uv environment with this task package installed. Results are retained
in `analysis/outputs/environment.json`. Perfect replay scores 1 before the
fast-task delay cost; constant half-amplitude and half-participating exact
replay score 0, silence/full constant output -1, and random output about -.3.
The fixed delay has no penalty for its required 36 h.

Assumptions chosen for this baseline: exactly six pulses, a minimum one-hour
off interval, 0.5 secretion-rate target for unit cue amplitude, one shared
fast lag in 0..54 h with cost lag/108, and full-episode alignment followed by
additive per-sample global credit. There is no training success claim.
