# Scale-invariant morphogen

This specification describes the default configuration, `teloscope/scale_invariant_morphogen`. The published policies were trained with `teloscope/scale_invariant_morphogen_paper`, and the [README](README.md) describes the differences.

## Biological question

Can one homogeneous local cell policy maintain a fixed-size signaling domain while the surrounding tissue grows? The assay begins with one cell at the center of a two-dimensional field. Every living cell undergoes an environment-imposed division attempt with probability `0.1` per step until the population reaches 64. The policy cannot regulate proliferation, death, or movement. Its task is to maintain a compact central secA-expression spot containing seven cells despite the changing population size and contact graph.

This is scale invariance in cell-count space: the target domain remains seven cells rather than expanding in proportion to the tissue.

## Success criteria

Expression is the realized per-step secA efflux deposited by a cell, normalized by `0.5` and clipped to `[0,1]`. Ambient secA concentration is an observation and communication medium, not the scored expression label.

A deterministic evaluation episode uses the same 256-step horizon and birth process as training. A policy succeeds when, on at least 60 of the final 64 frames and on the final frame:

- exactly seven living cells have normalized secA efflux at least `0.5`;
- every expressing cell lies within `0.85` world units of `[5,5]` under wrapped distance;
- the expressing cells' wrapped centroid is within `0.25` world units of `[5,5]`;
- no non-expressing cell has normalized efflux above `0.15`;
- the living population has reached the 64-cell capacity; and
- all positions, fields, observations, actions, and rewards remain finite.

Success requires at least 80% success over 30 fixed evaluation seeds. The hard evaluator remains authoritative; training reward alone is not scientific success.

## Environment and mechanisms

- World: 2-D, size `10 x 10`, grid `64 x 64`, wrapped boundary, all reset symmetries.
- Initial condition: one `A` cell exactly at `[5,5]`; capacity 64.
- Mechanics: cell radius `0.25`, `stationary:false`, `vmax:0`, learned velocity disabled, passive repulsion `0.30`, no adhesion or surface mechanics.
- Lifecycle: learned proliferation and death disabled; perturbation proliferation probability `0.1` per living cell per step; perturbation death zero.
- Intracellular state: `tf_dim:2`, `orthogonal_by_type`, no `tf_zero`, no TF updates.
- Contact interface: `surfA` and `surfB`; both support learned production and decay and are observed by `sum` plus `contactdir` in x and y.
- Secreted interface: every cell may produce, decay, and release secA through secD and observes each field's local mean and x/y gradient. Endocytosis is disabled.
- Fields: secA `(D=0.02, decay=0.20)`, secB `(0.02,0.02)`, secC `(0.20,0.20)`, and secD `(0.20,0.02)`.
- Noise and external cues: none.
- Physical production constraint: none; ordinary numeric action caps are `1.0`.

The actor never observes position, field center, population count, capacity, life ID, birth events, reward components, or target membership. The centered reset supplies the only initial absolute reference. Agents may use inherited state, local contact geometry, surface dialogue, and secreted-field means/gradients to preserve that reference during growth.

## Reward

There is exactly one global term, `fixed_central_seca_spot_v1`, with weight `1.0`. For activity `p_i`, living count `N`, and target `T=min(7,N)`:

```text
mass        = sum_i p_i
q_count     = 1 / (1 + ((abs(mass-T))/2)^2)
ambiguity   = sum_i p_i(1-p_i) / max(T,1)
q_binary    = exp(-4*ambiguity)
```

Wrapped positions are measured relative to `[5,5]`. `q_zone` penalizes expressed mass outside radius `0.85` with width `0.50`; `q_centroid` penalizes displacement of the activity-weighted centroid with the same width. The central factor is their geometric mean, and the reward is

```text
reward = q_count * q_binary * sqrt(q_zone*q_centroid).
```

The attainable target makes all currently living cells the desired expressers before seven cells exist. Once seven exist, the target remains seven. The reward does not name a lineage, rank cells by distance, reward any particular surface/field mechanism, or penalize production. A plausible reward hack is diffuse fractional release whose total mass is seven; `q_binary` is included specifically to suppress it. Hard threshold, radius, centroid, and persistence gates reject residual versions of that hack.

## Training parent

The runner uses MAPPO, two-stream plumbing with a global-only environmental term, `global_credit_mode: agent_life_gae`, compact global critic input, `gamma=0.9`, `lambda=0.95`, fixed `wG=1.0`, horizon 256, 64 environments, minibatch 8192, seed 0, and 1,024 updates. Entropy decays linearly from `0.002` to zero; learning rate decays from `5e-4` to `5e-6`.

## Interpretation and limits

Success shows that a local policy can preserve an absolute seven-cell expression scale during population expansion in this synthetic tissue. It does not establish a molecular pathway, robustness to tissue translation, scale invariance under different division rates or capacities, or active mechanical recentering. Because agents cannot move, passive birth and repulsion dynamics must leave cells near the original center for the phenotype to remain physically attainable; this is checked before launch.
