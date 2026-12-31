# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Population control: the quorum rule with the short-lived signal C added to the death decision.

The rule, in words. Every cell stores and releases four ligands. D is broad and lasts 50 h, C lasts 5 h, and
both rise with the number of cells. A and B stay near the cell that made them. Sensed D and C stop division
and B at the cell's own site favors it. A cell dies when D plus twice its C exceeds a threshold. A and B at
the cell's site and their slopes raise that threshold and contact with other cells lowers it, so daughters
and added cells die before residents. Low D speeds D release, so a founding colony builds D early.

    store rates      twelve rates (synthesis, store decay and release of A-D) from the registered 14-term
                     table of sensed A, B, C, D and contact (quorum_fit.json), unchanged
    division         sigmoid[(2.18 + 0.215 B - D)/0.19 + 3 - 20.67 C], unchanged
    death            sigmoid[(D + 2.0 (C - 0.16) - theta)/0.16]
    theta            5.034 + 0.32 (A - 0.62) + 0.32 (B - 6.292) - [1.66 H/(0.40 + H) - 1.15] + Q - 0.618,
                     with H the contact and Q = |0.278 grad A + 0.118 grad B|, unchanged

One change from the previous rule (feedback/quorum.py with the lifecycle heads of feedback/lineage.py), which
had no C at death.

C adds to D at death. In the neural policy, raising the C sensed by a daughter at her first decision from 0
to 0.4 raises her death probability from 0.01 to 0.47 (previous rule 0.06 throughout). Hiding C from the
death decision alone in 16 neural worlds lowers programmed deaths from 0.25 to 0.12 per hour, removes the
deaths of the first 64 h (6.4 to 0.1 per world) and raises the founding overshoot from 3.5 to 5.1 cells. The
gain 2.0 is the maximum-likelihood value for the neural death commands when sensed C alone is replaced
(2.1 with eight classes of recorded cells and C up to 0.9, the other constants held), rounded. The reference
0.16 is the C that daughters sense at their first decision in a mature colony, the cells on which the
thresholds of the previous rule were measured, so the rule is unchanged for them.

Tested and not adopted: new constants for division from the same probes (a steeper response, width 0.13, and
a larger weight on C, 4.7 D per C or 8.1 C/(C + 0.95)). They bring the births freed by hiding C from 1.10 to
1.7 or 2.2 per hour (neural 1.91) but lower the D level of the colony by 0.07 and halve programmed death,
which the previous rule reproduces. See aligned_population_control.md.
"""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp

# Fixed coefficients of the fitted quorum rule, copied without rounding.
TABLE = jnp.asarray([
    [
        0.5206248204752137,
        0.5952367700373858,
        0.18107134510687667,
        0.09380054255773712,
        0.4174089111810851,
        0.25459302173680987,
        0.34492155151398557,
        0.5075659465405364,
        0.5868156989341708,
        0.5297206380424417,
        0.3752249609867199,
        0.26759059986131134
    ],
    [
        -0.0018289878381208594,
        -0.01107417025225573,
        0.09948791166460118,
        0.10354791446503907,
        0.003395415809558103,
        0.13342232964638667,
        0.09241313884238424,
        0.063933687420237,
        -0.029442837301851,
        0.013314442794302704,
        0.1073091282270613,
        0.14333578820606657
    ],
    [
        0.26094760722616595,
        0.24374939011064467,
        0.010476349817647413,
        -0.00028115371822732464,
        0.23658874958748466,
        0.19114123184928802,
        0.28931269162047063,
        0.2366255783367689,
        0.2347135367747474,
        0.2933124146927704,
        0.13515470875491006,
        0.12213126444628036
    ],
    [
        -0.11229337044817142,
        -0.1968148928300915,
        0.10334541856312741,
        0.08049736492384657,
        -0.006256163462481262,
        0.021482839532044898,
        -0.15941866993944073,
        -0.007008207977557273,
        -0.08200087073188053,
        -0.14132934853887355,
        0.16557801414420745,
        0.08460120745969635
    ],
    [
        -0.08512631929375038,
        -0.14797730785005753,
        -0.16378310145983258,
        -0.25564955577764953,
        -0.21373369902995895,
        -0.28499814068878815,
        -0.27020398319393857,
        -0.2959481135126728,
        -0.10472169488823271,
        -0.20073580259336837,
        -0.3220318017182289,
        -0.3317684436400817
    ],
    [
        -0.1004480627130655,
        -0.21004151198604748,
        0.2182666623274859,
        0.22436320166629936,
        -0.019695480935268846,
        0.17960460998705435,
        -0.0763382292700377,
        0.01019472556675801,
        -0.18474865424956946,
        -0.06065085768216064,
        0.18129994326271934,
        0.17927780789226452
    ],
    [
        -0.09564439141004827,
        -0.0858752229284407,
        -0.04187061365267253,
        0.015954235666754423,
        -0.07046230164269027,
        -0.08285462167515777,
        -0.05545761291806092,
        -0.08450889982547764,
        -0.08730653261274553,
        -0.10630081495888506,
        -0.08287496509728991,
        -0.06627072910779311
    ],
    [
        0.1500773207063045,
        0.1620930910179928,
        0.18034044230557936,
        0.39355583897311275,
        0.3216369298544488,
        0.4849918556822705,
        0.3745502215289125,
        0.3476992456075399,
        0.17566318256854874,
        0.2782408793465506,
        0.44607934764081075,
        0.3901409680659869
    ],
    [
        0.06514900081649526,
        0.05242797806402297,
        0.04453340082699353,
        0.06309635411001813,
        0.08958692633452323,
        0.11676248132259219,
        0.09875875023002667,
        0.09691428706550823,
        0.06340368311581286,
        0.08087814121513968,
        0.08535480128037816,
        0.0795628116061079
    ],
    [
        -0.03539126461638067,
        0.009732974479190698,
        0.01504329747212071,
        -0.12787990983463002,
        -0.06417286007293595,
        -0.13663582076555505,
        -0.03439349418007521,
        -0.03922692794134998,
        0.024530039238420873,
        0.008041673832686691,
        -0.1412063219605821,
        -0.035734685807658116
    ],
    [
        0.023411415591676244,
        0.03989214672798759,
        0.0017153630333263906,
        -0.0074281094005296195,
        0.013778043899091767,
        0.020430965459496735,
        0.02067042798229623,
        0.02741112063642644,
        0.02179036904322456,
        0.04970251679749681,
        0.014079270528219941,
        0.025791025790193798
    ],
    [
        -0.028674389118966147,
        -0.04134338251324625,
        -0.044557024314339756,
        -0.010386355595636132,
        -0.041025490130467836,
        -0.06229298714858452,
        -0.05034130616846581,
        -0.06635206134116046,
        -0.037420650743619666,
        -0.06837411477331556,
        -0.0647546871989172,
        -0.056196206975492276
    ],
    [
        -0.06349436682016465,
        -0.09580720063519492,
        0.020833763169834374,
        0.10603889586652952,
        0.03692866539811122,
        0.0759973252975774,
        -0.03659584318044257,
        0.0037444094817176963,
        -0.05925669096827219,
        -0.057514540312396355,
        0.0705420020502734,
        0.0971130726992413
    ],
    [
        0.0465489645639382,
        0.053115559870615205,
        0.02433770626007186,
        0.010480650968921944,
        0.053469256062233864,
        0.06406874512874969,
        0.05967938975703492,
        0.051681823571986675,
        0.025119459477649167,
        0.08117180489284419,
        0.04055158828555929,
        0.0550231719011094
    ]
])
DEATH_C, DEATH_C_REFERENCE = 2.0, .16


def store_rates(a, b, c, d, contact):
    """Synthesis, store decay and release of A-D (twelve rates), as feedback/quorum.py."""
    c, d = jnp.minimum(c, .75), jnp.minimum(d, 5.)
    near_a, near_b = a/(a + 1.), b/(b + 3.)
    maturity = jax.nn.sigmoid((b - 6.)/1.2)
    features = jnp.column_stack((jnp.ones_like(a), near_a, near_b, contact/(contact + .45), maturity, c, d,
                                 maturity*c, maturity*d, near_a*c, near_a*d, c*d, c/(c + .15), d*(5. - d)/6.25))
    return jnp.clip(features @ TABLE, .015, .98)


def division(b, c, d):
    return jax.nn.sigmoid((2.18 + .215*b - d)/.19 + 3. - 20.67*c)


def death(a, b, c, d, contact, slope):
    theta = 5.034 + .32*(a - .62) + .32*(b - 6.292) - (1.66*contact/(.40 + contact) - 1.15) + slope - .618
    return jax.nn.sigmoid((d + DEATH_C*(c - DEATH_C_REFERENCE) - theta)/.16)


def actions(cell_type, obs, tf, rec, key):
    a, b, c, d = (jnp.maximum(obs[:, i], 0.) for i in (6, 9, 12, 15))
    contact = jnp.maximum(obs[:, 0] + obs[:, 3], 0.)
    slope = jnp.linalg.norm(.278*obs[:, 7:9] + .118*obs[:, 10:12], axis=1)
    rates = store_rates(a, b, c, d, contact)
    birth_key, death_key = jax.random.split(key)
    draw = lambda k, p: jax.random.bernoulli(k, p)[:, None].astype(jnp.float32)
    tile = lambda values: jnp.tile(jnp.asarray(values, dtype=obs.dtype), (len(obs), 1))
    return dict(surf_prod=tile([.44, .30]), surf_decay=tile([.47, .39]),
                sec_prod=rates[:, :4], sec_decay=rates[:, 4:8], sec_release=rates[:, 8:12],
                p_birth=draw(birth_key, division(b, obs[:, 12], d)),
                p_die=draw(death_key, death(a, b, c, d, contact, slope)))
