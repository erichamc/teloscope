# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of organizer election and the measurements drawn on its page.

Level 1, the cell (refinements/aligned_organizer_election.py). A non-organizer claims with probability
c(D) = 0.0014 + 0.005/(1 + D/0.09) per hour, takes D up at 0.43, makes surface ligand at 0.5 per hour and loses it
at k = 0.55 - 0.43 S[(D + 2.6 g + 1.9 n - 1.47)/0.58], where g is the D slope, n the one-sidedness of its contact
and S the logistic function. An organizer synthesizes D at 0.48 per hour, releases its store at 0.8 per hour,
carries no surface ligand and withdraws with probability q = S[(g - 0.007 - 0.50 C)/0.020], where C is the surface
ligand on the two cells it touches.

Level 2, the medium. For a given set of organizers the D field and the surface ligand of every cell follow
deterministic hourly maps: deposition, uptake by non-organizers (capped by what each grid cell holds), diffusion
and decay on the simulation grid, and first-order turnover of the surface ligand. The maps are iterated for a lone
organizer at each place of a ring from its first hour, for a newcomer joining an incumbent, and for a niche after
its organizer withdrew. They give what every cell reads in each case.

Level 3, the niche. Each niche is a chain on four states: empty, one organizer, a fresh tie and a settled pair
(two organizers that have both outlasted SETTLE hours together). Its rates follow from levels 1 and 2: filling of a
vacant niche, loss of a lone organizer and arrival of a rival from the readings around one organizer, and the fate
of a tie from the readings of an incumbent and a newcomer. The rates are averaged over the 18 places of a ring,
the age of the organizer and the state of the other niche. The chain is started from an empty niche and run for
the 192 hours of an episode, as the simulated tissues are. Its stationary state is reported separately.

Nothing here is fitted to either simulated tissue. Run after pages/tools/sim.py has written the replays and the
probe (see the page docstring): writes pages/data/014.json and pages/data/014_worlds.csv.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/014"
SEEDS = range(67201, 67225)
SIDE, GRID = 10., 64
STEP = SIDE/GRID
VOXEL = STEP**2
DIFFUSION, DECAY = .2, .02                        # D: length^2/h and 1/h
SOURCE, RELEASE, BASAL = .48, .8, .005            # organizer synthesis, release rate of the store, basal synthesis
UPTAKE = .43                                      # uptake coefficient of non-organizers (organizers take none up)
MAKE = .5                                         # surface-ligand synthesis of non-organizers
RADIUS = 1.38
REACH = 1 - 2*RADIUS*np.sin(np.pi/18)/.5          # weight of a touching neighbor in the contact sum (0.041)
TURN = np.cos(np.deg2rad(160.))                   # cosine of the angle between the directions to the two neighbors
HELD = .27                                        # contact of an established organizer, used by the hold cut
EVEN = .25                                        # one-sidedness read by a cell made blind to its neighbors
BURN, AGES, TIE_HOURS, VACANT_HOURS = 150, 200, 60, 80
SETTLE, EPISODE = 12, 192                          # hours after which a tie counts as a settled pair; episode length
AGE_GRID = np.array([1, 2, 4, 8, 16, 40, 100])
ANGLE = 2*np.pi*np.arange(18)/18
PLACES = np.concatenate([np.column_stack([c + RADIUS*np.sin(ANGLE), 5. + RADIUS*np.cos(ANGLE)]) for c in (2.5, 7.5)])
OTHER = 18 + 4                                    # place of the other niche's organizer when it has one


# Level 1: the cell ---------------------------------------------------------------------------------------------

def claim(level):
    return .0014 + .005/(1 + level/.09)


def quit(slope, contact, gain=1., hold=None):
    """Withdrawal probability per hour. gain multiplies the slope that is read, hold replaces the contact."""
    contact = contact if hold is None else hold
    return expit((gain*slope - .007 - .50*contact)/.020)


def decay(level, slope, onesided, blind=False):
    """Decay of the surface ligand of a non-organizer. A blind cell reads no D and even contact."""
    if blind:
        level, slope, onesided = 0.*level, 0.*slope, np.minimum(onesided, EVEN)
    return .55 - .43*expit((level + 2.6*slope + 1.9*onesided - 1.47)/.58)


def schedule(hours, source=SOURCE, rate=RELEASE):
    """D released in each hour by a cell that became an organizer with an empty store."""
    store, out = 0., []
    fade = np.exp(-rate)
    share = (1 - fade)/rate
    for _ in range(hours):
        out.append(rate*(store*share + source/rate*(1 - share)))
        store = store*fade + source/rate*(1 - fade)
    return np.array(out)


# Level 2: the medium -------------------------------------------------------------------------------------------

def stencil(positions):
    """Grid indices and bilinear weights of each cell on the four grid cells under it: three arrays (4, cells)."""
    g = positions/STEP - .5
    low = np.floor(g).astype(int)
    f = g - low
    marks = [((low[:, 0] + dy) % GRID, (low[:, 1] + dx) % GRID,
              (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1])) for dy in (0, 1) for dx in (0, 1)]
    return tuple(np.stack([m[i] for m in marks]) for i in range(3))


IY, IX, W = stencil(PLACES)
_k = 2*np.pi*np.arange(GRID)/GRID
_FACTOR = np.exp(-(DIFFUSION/VOXEL*(4 - 2*np.cos(_k)[:, None] - 2*np.cos(_k)[None, :GRID//2 + 1]) + DECAY))


def sense(field):
    """D level and the two components of the D gradient at every place, for fields of shape (batch, grid, grid)."""
    gy = (np.roll(field, -1, 1) - np.roll(field, 1, 1))/(2*STEP)
    gx = (np.roll(field, -1, 2) - np.roll(field, 1, 2))/(2*STEP)
    return np.stack([(W[None]*f[:, IY, IX]).sum(axis=1) for f in (field, gy, gx)], axis=-1)


def advance(field, release, organizer, uptake=UPTAKE):
    """One simulator hour of the D field. Non-organizers deposit and take up, then organizers deposit, then the
    field diffuses and decays. Uptake demands uptake x local level and is capped by what each grid cell holds."""
    field = field.copy()
    field[:, IY, IX] += (np.where(organizer, 0., release)[:, None]*W[None])/VOXEL
    local = np.where(organizer, 0., (W[None]*field[:, IY, IX]).sum(axis=1))
    field[:, IY, IX] -= np.minimum(uptake*local[:, None]*W[None], field[:, IY, IX]*VOXEL)/VOXEL
    field[:, IY, IX] += (np.where(organizer, release, 0.)[:, None]*W[None])/VOXEL
    return np.maximum(fft.irfft2(fft.rfft2(field)*_FACTOR, s=(GRID, GRID)), 0)


def touch(surface):
    """Contact sum and one-sidedness of contact for every cell, from the surface ligand of its two ring neighbors."""
    ring = surface.reshape(len(surface), 2, 18)
    a, b = np.roll(ring, 1, axis=2), np.roll(ring, -1, axis=2)
    total = a + b
    lean = np.sqrt(np.maximum(a*a + b*b + 2*a*b*TURN, 0.))/np.maximum(total, 1e-6/REACH)
    return (REACH*total).reshape(len(surface), 36), lean.reshape(len(surface), 36)


def slope(read):
    return np.hypot(read[..., 1], read[..., 2])


class Tissue:
    """Deterministic state of a batch of two-niche tissues: D field, surface ligand, D store and fate of each cell."""

    def __init__(self, batch, source=1., blind=False, uptake=UPTAKE):
        self.field = np.zeros((batch, GRID, GRID))
        self.surface, self.store = np.zeros((batch, 36)), np.zeros((batch, 36))
        self.organizer = np.zeros((batch, 36), bool)
        self.source, self.blind, self.uptake = source, blind, uptake

    def copy(self, repeat=1):
        new = Tissue.__new__(Tissue)
        for key in ("field", "surface", "store", "organizer"):
            setattr(new, key, np.repeat(getattr(self, key), repeat, axis=0))
        new.source, new.blind, new.uptake = self.source, self.blind, self.uptake
        return new

    def switch(self, rows, places, to_organizer):
        """A cell that changes fate starts with empty stores."""
        self.organizer[rows, places] = to_organizer
        self.surface[rows, places] = 0.
        self.store[rows, places] = 0.

    def step(self):
        """Advance one hour. Returns what every cell read at the start of the hour: D level, D slope, contact sum
        and one-sidedness of contact, each of shape (batch, 36)."""
        read = sense(self.field)
        level, steep = read[..., 0], slope(read)
        contact, lean = touch(self.surface)
        k = decay(level, steep, lean, self.blind)
        self.surface = np.where(self.organizer, 0., self.surface*np.exp(-k) + MAKE/k*(1 - np.exp(-k)))
        make = np.where(self.organizer, SOURCE*self.source, BASAL)
        fade = np.exp(-RELEASE)
        share = (1 - fade)/RELEASE
        release = RELEASE*(self.store*share + make/RELEASE*(1 - share))
        self.store = self.store*fade + make/RELEASE*(1 - fade)
        self.field = advance(self.field, release, self.organizer, self.uptake)
        return level, steep, contact, lean


def scenarios(source=1., blind=False, uptake=UPTAKE):
    """What cells read in the three situations of a niche, for the two states of the other niche (case 0, empty;
    case 1, an established organizer). Places are those of the first ring.

    lone   an organizer at place j in its a-th hour, in a niche that was empty before
    tie    a newcomer at place m in its b-th hour beside an incumbent at j that was AGE_GRID[n] hours old when the
           newcomer claimed
    vacant a niche t hours after its lone organizer at j withdrew at the age AGE_GRID[n]
    """
    ring = np.arange(18)
    start = Tissue(2, source, blind, uptake)
    start.switch(1, OTHER, True)
    for _ in range(BURN):
        start.step()
    empty = np.stack(start.step()[:1])[0][:, :18]                                # D level in an empty niche
    base = start.copy(18)                                                        # row = case*18 + j
    rows = np.arange(36)
    base.switch(rows, np.tile(ring, 2), True)
    lone = np.zeros((4, 2, 18, AGES, 18))                                        # reading, case, j, age - 1, place
    snaps = {}
    for a in range(1, AGES + 1):
        out = np.stack(base.step())[..., :18]
        lone[:, :, :, a - 1] = out.reshape(4, 2, 18, 18)
        if a in AGE_GRID:
            snaps[a] = base.copy()
    others = np.array([[m for m in ring if m != j] for j in ring])               # j, 17
    tie = np.zeros((2, 4, 2, len(AGE_GRID), 18, 17, TIE_HOURS))                  # who (old, new), reading, case, n, j, m, b
    vacant = np.zeros((2, len(AGE_GRID), 18, VACANT_HOURS, 18))                  # case, n, j, t - 1, place: D level
    for n, a in enumerate(AGE_GRID):
        pair = snaps[a].copy(17)                                                 # row = (case*18 + j)*17 + m
        j_of, m_of = np.tile(np.repeat(ring, 17), 2), np.tile(others.ravel(), 2)
        pair.switch(np.arange(len(j_of)), m_of, True)
        for b in range(TIE_HOURS):
            out = np.stack(pair.step())
            tie[0, :, :, n, :, :, b] = out[:, np.arange(len(j_of)), j_of].reshape(4, 2, 18, 17)
            tie[1, :, :, n, :, :, b] = out[:, np.arange(len(j_of)), m_of].reshape(4, 2, 18, 17)
        gone = snaps[a].copy()
        gone.switch(rows, np.tile(ring, 2), False)
        for t in range(VACANT_HOURS):
            vacant[:, n, :, t] = gone.step()[0][:, :18].reshape(2, 18, 18)
    return dict(lone=lone, tie=tie, vacant=vacant, empty=empty, others=others)


# Level 3: the niche --------------------------------------------------------------------------------------------

def rates(medium, gain=1., hold=None, occupied=.8):
    """Hazards of the niche chain. occupied is the probability that the other niche holds an established organizer.

    Returns per-age hazards of a lone organizer, the fate of ties by the age of the incumbent, the hazards of a
    settled pair, the filling rate, and tie statistics pooled over the ties of a stationary niche."""
    lone, tie, vacant, empty, others = (medium[k] for k in ("lone", "tie", "vacant", "empty", "others"))
    ring = np.arange(18)
    weight = np.array([1 - occupied, occupied])
    start = claim(empty)
    start = weight[:, None]*start/start.sum(axis=1, keepdims=True)               # case, j: where an organizer arises

    # One organizer at place j in its a-th hour.
    at_self = lone[:, :, ring, :, ring].transpose(1, 2, 0, 3)                    # reading, case, j, age - 1
    lose = quit(at_self[1], at_self[2], gain, hold)                              # case, j, a
    claims = claim(lone[0])                                                      # case, j, a, place
    claims[:, ring, :, ring] = 0.
    challenge = 1 - np.prod(1 - claims, axis=-1)                                 # case, j, a
    grid_of_age = np.abs(np.log(np.arange(1, AGES + 1)[:, None]/AGE_GRID[None])).argmin(axis=1)
    where = np.take_along_axis(claims[:, :, AGE_GRID - 1], others[None, :, None, :], axis=-1).transpose(0, 2, 1, 3)
    where = where/where.sum(axis=-1, keepdims=True)                              # case, n, j, m: where the rival arises

    # A tie: incumbent at j, newcomer at m in its b-th hour.
    q_old = quit(tie[0, 1], tie[0, 2], gain, hold)                               # case, n, j, m, b
    q_new = quit(tie[1, 1], tie[1, 2], gain, hold)
    ends = 1 - (1 - q_old)*(1 - q_new)
    to_keep, to_swap, to_none = q_new*(1 - q_old), q_old*(1 - q_new), q_old*q_new
    alive = np.concatenate([np.ones(ends.shape[:-1] + (1,)), np.cumprod(1 - ends, axis=-1)[..., :-1]], axis=-1)
    closed = alive.copy()
    closed[..., -1] /= ends[..., -1]                 # close the sum with the hazards of the last hour
    hours = closed.sum(axis=-1)
    keep, swap, both = ((closed*x).sum(axis=-1) for x in (to_keep, to_swap, to_none))

    out = dict(first=float(1 - (1 - claim(0.))**18), grid_of_age=grid_of_age, start=start, lose=lose, challenge=challenge,
               contact=at_self[2], slope=at_self[1], level=at_self[0])
    # Ties by the state of the other niche, the age of the incumbent and its place: hazards of ending within SETTLE
    # hours (incumbent kept, newcomer kept, none left) and of becoming a settled pair, per hour of the fresh tie.
    per_tie = lambda x: (where[..., None]*x).sum(axis=3)                          # case, n, j, b
    fresh = slice(0, SETTLE)
    time = per_tie(alive)[..., fresh].sum(axis=-1)
    out["fresh"] = dict(keep=per_tie(alive*to_keep)[..., fresh].sum(axis=-1)/time,
                        swap=per_tie(alive*to_swap)[..., fresh].sum(axis=-1)/time,
                        none=per_tie(alive*to_none)[..., fresh].sum(axis=-1)/time, settle=per_tie(alive)[..., SETTLE]/time)
    began = start[:, None, :, None]*challenge[:, :, AGE_GRID - 1].transpose(0, 2, 1)[..., None]*where     # case, n, j, m
    out["kept_by_age"] = ((began*keep).sum(axis=(0, 2, 3))/(began*(keep + swap)).sum(axis=(0, 2, 3)))

    # Tie statistics pooled over the ties of a stationary niche: a lone organizer survives an hour unless it
    # withdraws or loses a tie.
    stay = (where*keep).sum(axis=-1).transpose(0, 2, 1)[:, :, grid_of_age]       # case, j, a
    leave = lose + challenge*(1 - stay)
    survive = np.concatenate([np.ones((2, 18, 1)), np.cumprod(1 - leave, axis=-1)[..., :-1]], axis=-1)
    survive[..., -1] /= leave[..., -1]               # organizers older than the last age
    hours_at = start[:, :, None]*survive
    hours_at /= hours_at.sum()                       # share of lone organizer-hours by case, place and age
    tie_weight = np.stack([(hours_at*challenge)[..., grid_of_age == n].sum(axis=-1) for n in range(len(AGE_GRID))],
                          axis=1)[..., None]*where                               # case, n, j, m
    total = (tie_weight*hours).sum()
    weigh = lambda x: (tie_weight[..., None]*x).sum(axis=(0, 1, 2, 3))            # by hour of the tie
    late = slice(SETTLE, None)
    out.update(kept=float((tie_weight*keep).sum()/(tie_weight*(keep + swap)).sum()), tie_hours=float(total/tie_weight.sum()),
               first_hour_newcomer=float((tie_weight*q_new[..., 0]).sum()/tie_weight.sum()),
               first_hour_incumbent=float((tie_weight*q_old[..., 0]).sum()/tie_weight.sum()),
               open_by_hour=(weigh(alive)/tie_weight.sum()).tolist(),
               settled_share=float(weigh(alive)[SETTLE]/tie_weight.sum()),
               repair_settled=float(weigh(closed*(to_keep + to_swap))[late].sum()/weigh(closed)[late].sum()),
               collapse_settled=float(weigh(closed*to_none)[late].sum()/weigh(closed)[late].sum()))
    apart = np.minimum(np.abs(ring[:, None] - others), 18 - np.abs(ring[:, None] - others))      # j, m
    by = lambda x, mask: float((tie_weight*x)[..., mask].sum())
    one = np.ones(hours.shape)
    early = alive[..., :SETTLE]
    done = (early*ends[..., :SETTLE]).sum(axis=-1)                               # share of ties that end within SETTLE hours
    spent = (early*ends[..., :SETTLE]*np.arange(1, SETTLE + 1)).sum(axis=-1)     # their hours
    out["by_distance"] = dict(distance=list(range(1, 10)),
                              kept=[by(keep, apart == d)/by(keep + swap, apart == d) for d in range(1, 10)],
                              hours=[by(hours, apart == d)/by(one, apart == d) for d in range(1, 10)],
                              settled=[1 - by(done, apart == d)/by(one, apart == d) for d in range(1, 10)],
                              hours_if_short=[by(spent, apart == d)/by(done, apart == d) for d in range(1, 10)],
                              share=[by(one, apart == d)/float(tie_weight.sum()) for d in range(1, 10)],
                              first_hour=[by(q_new[..., 0], apart == d)/by(one, apart == d) for d in range(1, 10)])

    # A vacant niche after a lone organizer withdrew.
    hazard = 1 - np.prod(1 - claim(vacant), axis=-1)                             # case, n, j, t
    waiting = np.concatenate([np.ones(hazard.shape[:3] + (1,)), np.cumprod(1 - hazard, axis=-1)], axis=-1)
    wait = waiting[..., :-1].sum(axis=-1) + waiting[..., -1]/hazard[..., -1]     # mean hours vacant
    left = np.stack([(hours_at*lose)[..., grid_of_age == n].sum(axis=-1) for n in range(len(AGE_GRID))], axis=1)
    out["fill"] = float(left.sum()/(left*wait).sum())
    return out


def solve(medium, gain=1., hold=None, hours=EPISODE, steady=4000):
    """The niche chain run for one episode from a niche that was never occupied, with the other niche occupied as
    often as this one. A niche is empty, holds a lone organizer (followed by place and by hour of tenure, so that
    organizers at places with a steep background slope are lost early), a fresh tie (by place and age of the
    incumbent) or a settled pair. Returns the shares of niche-hours, the rates per hour at risk and tie statistics.
    The stationary shares are those after `steady` hours."""
    occupied = .8
    for _ in range(6):
        rate = rates(medium, gain, hold, occupied)
        start, lose, challenge, fresh, bins = (rate[k] for k in ("start", "lose", "challenge", "fresh", "grid_of_age"))
        ages = lose.shape[-1]
        onto = np.eye(len(AGE_GRID))[bins]                                       # age -> age bin of the incumbent
        back = np.minimum(AGE_GRID + SETTLE//2, ages) - 1                        # tenure hour of an incumbent after a tie
        new, empty, pair = 1., 0., 0.
        lone, tied = np.zeros(lose.shape), np.zeros(fresh["keep"].shape)         # (case, j, a) and (case, n, j)
        course, events = [], []
        for hour in range(steady):
            if hour == hours:
                occupied = 1 - np.mean([c[0] for c in course])
            lost, rival = lone*lose, lone*challenge
            keep, swap, none, settle = (tied*fresh[k] for k in ("keep", "swap", "none", "settle"))
            mend, fail = pair*rate["repair_settled"], pair*rate["collapse_settled"]
            filled = new*rate["first"] + empty*rate["fill"]
            if hour < hours:
                events.append([filled, new + empty, rival.sum(), lost.sum(), lone.sum(), keep.sum() + swap.sum() + mend,
                               tied.sum() + pair, keep.sum() + swap.sum(), settle.sum(), tied.sum()])
            stay = lone - lost - rival
            lone = np.concatenate([np.zeros(stay.shape[:2] + (1,)), stay[..., :-1]], axis=-1)
            lone[..., -1] += stay[..., -1]
            lone[..., 0] += filled*start
            lone[..., SETTLE//2 - 1] += swap.sum()*start
            lone[..., -1] += mend*start
            np.add.at(lone, (slice(None), slice(None), back), keep.transpose(0, 2, 1))
            tied = tied - keep - swap - none - settle + (rival @ onto).transpose(0, 2, 1)
            new, empty, pair = new*(1 - rate["first"]), empty*(1 - rate["fill"]) + lost.sum() + none.sum() + fail, pair - mend - fail + settle.sum()
            course.append([new + empty, lone.sum(), tied.sum(), pair])
    course, events = np.array(course), np.array(events).sum(axis=0)
    during = course[:hours]
    by_bin = lambda x: [float((start[:, :, None]*x)[..., bins == n].sum()/(bins == n).sum()) for n in range(len(AGE_GRID))]
    out = {k: v for k, v in rate.items() if isinstance(v, (float, list, dict)) and k != "fresh"}
    out.update(
        share=[float(during[:, 0].mean()), float(during[:, 1].mean()), float(during[:, 2:].sum(axis=1).mean())],
        settled=float(during[:, 3].mean()), stationary=[float(course[-1, 0]), float(course[-1, 1]), float(course[-1, 2:].sum())],
        one_by_hour=during[:, 1].tolist(), crowded_by_hour=during[:, 2:].sum(axis=1).tolist(),
        fill=float(events[0]/events[1]), fill_after_loss=rate["fill"], challenge=float(events[2]/events[4]),
        loss=float(events[3]/events[4]), repair=float(events[5]/events[6]), repair_fresh=float(events[7]/events[9]),
        settle=float(events[8]/events[9]),
        by_age=dict(age=AGE_GRID.tolist(), kept=rate["kept_by_age"].tolist(),
                    **{name: by_bin(rate[name]) for name in ("lose", "challenge", "contact", "slope", "level")}),
        contact_by_hour=(start[:, :, None]*rate["contact"]).sum(axis=(0, 1))[:100].tolist())
    return out


# Measurements on the replays -----------------------------------------------------------------------------------

def place(pos):
    ring = (pos[..., 0] > 5.).astype(int)
    angle = np.arctan2(pos[..., 0] - np.where(ring, 7.5, 2.5), pos[..., 1] - 5.)
    return ring*18 + np.round(angle/(2*np.pi/18)).astype(int) % 18


def load(arm, condition, seed, folder=None):
    """One world by place: organizer life (-1 for a non-organizer), readings (D level, D slope), D rates, release,
    and, where recorded, contact (two sums), its one-sidedness and the surface ligand held."""
    with np.load((folder or RAW)/f"{arm}-{condition}-{seed}.npz") as z:
        d = {k: z[k] for k in z.files if not k.endswith(("_obs", "_act", "_tf"))}
    hours = len(d["B_alive"])
    out = dict(life=np.full((hours, 36), -1), read=np.zeros((hours, 36, 2)), rates=np.zeros((hours, 36, 5)),
               flux=np.zeros((hours, 36)), after=d["ring_n"], score=float(d["score"]))
    extra = {"touch": "touch", "lean": "lean", "surface": "surface"} if "B_touch" in d else {}
    out.update({name: np.zeros((hours, 36, 2)) for name in extra})
    for kind in "AB":
        t, slot = np.nonzero(d[f"{kind}_alive"])
        where = place(d[f"{kind}_pos"][t, slot])
        assert np.abs(d[f"{kind}_pos"][t, slot] - PLACES[where]).max() < 1e-4
        out["read"][t, where] = d[f"{kind}_read"][t, slot]
        out["rates"][t, where] = d[f"{kind}_rates"][t, slot]
        out["flux"][t, where] = d[f"{kind}_flux"][t, slot]
        for name, key in extra.items():
            out[name][t, where] = d[f"{kind}_{key}"][t, slot]
        if kind == "B":
            out["life"][t, where] = d["B_id"][t, slot]
    return out


def measure(run):
    """Occupancy, transition counts and ties of one world. Counts are (events, hours at risk)."""
    life = run["life"]
    hours = len(life)
    before = np.stack([(life[:, :18] >= 0).sum(1), (life[:, 18:] >= 0).sum(1)], axis=1)
    after = run["after"]
    assert (before[1:] == after[:-1]).all()
    pair = lambda a, b: (int((a & b).sum()), int(a.sum()))
    out = dict(score=run["score"], vacant=float((after == 0).mean()), one=float((after == 1).mean()),
               crowded=float((after > 1).mean()),
               first=float(np.mean([np.argmax(after[:, r] > 0) + 1 if (after[:, r] > 0).any() else hours for r in range(2)])),
               fill=pair(before == 0, after > 0), challenge=pair(before == 1, after > 1),
               repair=pair(before > 1, after == 1), loss=pair(before == 1, after == 0),
               one_by_hour=(after == 1).mean(axis=1))
    # Columns of profile: D level, D slope, surface ligand held, count. Of lone: contact, withdrawal, count.
    ties, profile, claims, lone = [], np.zeros((10, 4)), np.zeros((10, 2)), np.zeros((len(AGE_GRID), 3))
    spells = []
    for ring in range(2):
        o = life[:, ring*18:(ring + 1)*18]
        n = before[:, ring]
        read = run["read"][:, ring*18:(ring + 1)*18]
        held = run["surface"][:, ring*18:(ring + 1)*18].mean(axis=-1) if "surface" in run else np.zeros(o.shape)
        contact = run["touch"][:, ring*18:(ring + 1)*18].mean(axis=-1) if "touch" in run else np.zeros(o.shape)
        age = np.zeros((hours, 18), int)
        for t in range(hours):
            same = (o[t] == o[t - 1]) if t else np.zeros(18, bool)
            age[t] = np.where(o[t] >= 0, np.where(same, age[t - 1] + 1, 1), 0)
        t = 0
        while t < hours:                                       # crowded spells and how long they last
            if n[t] >= 2:
                end = t
                while end < hours and n[end] >= 2:
                    end += 1
                spells.append(end - t)
                t = end
            else:
                t += 1
        for t in range(hours - 1):
            if n[t] != 1:
                continue
            j = np.flatnonzero(o[t] >= 0)[0]
            apart = np.minimum(np.abs(np.arange(18) - j), 18 - np.abs(np.arange(18) - j))
            bin_ = np.abs(np.log(age[t, j]/AGE_GRID)).argmin()
            lone[bin_] += (contact[t, j], run["rates"][t, ring*18 + j, 4], 1.)
            if age[t, j] >= 20:                                # profile around an established lone organizer
                np.add.at(profile, apart, np.column_stack([read[t], held[t], np.ones(18)]))
            new = (o[t + 1] >= 0) & (o[t] < 0)
            np.add.at(claims, apart, np.column_stack([new, o[t] < 0]))
            if n[t + 1] == 2 and o[t + 1, j] == o[t, j]:       # a tie begins at t + 1
                m = np.flatnonzero(new)[0]
                end = t + 1
                while end < hours and n[end] >= 2:
                    end += 1
                if end >= hours:
                    outcome = "open"
                elif n[end] == 0:
                    outcome = "empty"
                else:
                    outcome = "incumbent" if o[end, j] == o[t, j] else "other"
                ties.append(dict(age=int(age[t, j]), distance=int(apart[m]), hours=end - t - 1, outcome=outcome,
                                 newcomer=float(run["rates"][t + 1, ring*18 + m, 4]),
                                 incumbent=float(run["rates"][t + 1, ring*18 + j, 4])))
    out.update(ties=ties, profile=profile, claims=claims, lone=lone, spells=spells)
    return out


def collect():
    """World summaries for every condition, and pooled native measurements for both arms."""
    rows, native = [], {}
    conditions = sorted({p.name.split("-")[1] for p in RAW.glob("*-*-*.npz")})
    for arm in ("neural", "symbolic"):
        for condition in conditions:
            for seed in SEEDS:
                if not (RAW/f"{arm}-{condition}-{seed}.npz").exists():
                    continue
                m = measure(load(arm, condition, seed))
                done = [t for t in m["ties"] if t["outcome"] in ("incumbent", "other")]
                rows.append(dict(arm=arm, condition=condition, seed=seed,
                                 **{k: m[k] for k in ("score", "vacant", "one", "crowded", "first")},
                                 **{f"{k}_{part}": m[k][i] for k in ("fill", "challenge", "repair", "loss")
                                    for i, part in enumerate(("events", "hours"))},
                                 ties=len(m["ties"]), resolved=len(done),
                                 kept=sum(t["outcome"] == "incumbent" for t in done),
                                 tie_hours=sum(t["hours"] for t in m["ties"] if t["outcome"] != "open"),
                                 ties_ended=sum(t["outcome"] != "open" for t in m["ties"])))
                if condition == "native":
                    native.setdefault(arm, []).append(m)
    return pd.DataFrame(rows), native


def pooled(native):
    """Native measurements pooled over worlds: profile around an organizer, claims by distance, ties, time course."""
    out = {}
    for arm, worlds in native.items():
        profile = sum(w["profile"] for w in worlds)
        claims = sum(w["claims"] for w in worlds)
        lone = sum(w["lone"] for w in worlds)
        spells = np.array([s for w in worlds for s in w["spells"]])
        ties = [t for w in worlds for t in w["ties"]]
        done = [t for t in ties if t["outcome"] in ("incumbent", "other")]
        ended = [t for t in ties if t["outcome"] != "open"]
        groups = [(1, 2), (3, 4), (5, 6), (7, 9)]
        ages = [(1, 3), (4, 8), (9, 20), (21, 400)]
        out[arm] = dict(
            level=(profile[:, 0]/profile[:, 3]).tolist(), slope=(profile[:, 1]/profile[:, 3]).tolist(),
            surface=(profile[:, 2]/profile[:, 3]).tolist(),
            contact_by_age=(lone[:, 0]/lone[:, 2]).tolist(), loss_by_age=(lone[:, 1]/lone[:, 2]).tolist(),
            lone_hours_by_age=lone[:, 2].tolist(),
            crowded_hours_in_long_spells=float(spells[spells > 20].sum()/max(1, spells.sum())),
            claim_by_distance=(claims[1:, 0]/claims[1:, 1]).tolist(), claim_counts=claims[1:, 0].tolist(),
            ties=len(ties), outcomes={k: sum(t["outcome"] == k for t in ties) for k in ("incumbent", "other", "empty", "open")},
            first_hour=dict(newcomer=float(np.mean([t["newcomer"] for t in ties])),
                            incumbent=float(np.mean([t["incumbent"] for t in ties]))),
            by_distance=dict(group=groups,
                             kept=[float(np.mean([t["outcome"] == "incumbent" for t in done if a <= t["distance"] <= b])) for a, b in groups],
                             n=[sum(a <= t["distance"] <= b for t in done) for a, b in groups],
                             hours=[float(np.mean([t["hours"] for t in ended if a <= t["distance"] <= b])) for a, b in groups],
                             hours_sem=[float(np.std([t["hours"] for t in ended if a <= t["distance"] <= b], ddof=1)
                                              / np.sqrt(sum(a <= t["distance"] <= b for t in ended))) for a, b in groups],
                             first_hour=[float(np.mean([t["newcomer"] for t in ties if a <= t["distance"] <= b])) for a, b in groups],
                             share=[float(np.mean([a <= t["distance"] <= b for t in ties])) for a, b in groups]),
            by_age=dict(group=ages,
                        kept=[float(np.mean([t["outcome"] == "incumbent" for t in done if a <= t["age"] <= b])) for a, b in ages],
                        n=[sum(a <= t["age"] <= b for t in done) for a, b in ages]),
            one_by_hour=np.mean([w["one_by_hour"] for w in worlds], axis=0).tolist(),
            one_by_day=[np.asarray(w["one_by_hour"]).reshape(-1, 24).mean(axis=1).tolist() for w in worlds])
        out[arm]["by_distance"]["mean_distance"] = [float(np.mean([t["distance"] for t in ended if a <= t["distance"] <= b])) for a, b in groups]
    return out


def check_medium():
    """The model's hourly maps against one replay of the symbolic policy: the D level and slope every cell reads,
    its contact sum, the one-sidedness of its contact and the surface ligand it holds. Largest absolute errors."""
    run = load("symbolic", "native", 67201)
    state = Tissue(1)
    worst = dict(level=0., slope=0., contact=0., onesided=0., surface=0.)
    for t in range(len(run["flux"])):
        organizer = run["life"][t] >= 0
        changed = organizer != state.organizer[0]
        state.switch(0, np.flatnonzero(changed), organizer[changed])
        held = state.surface[0].copy()
        level, steep, contact, lean = (x[0] for x in state.step())
        for name, got, want in (("level", level, run["read"][t, :, 0]), ("slope", steep, run["read"][t, :, 1]),
                                ("contact", contact, run["touch"][t].mean(axis=-1)),
                                ("onesided", lean, run["lean"][t, :, 0]), ("surface", held, run["surface"][t].mean(axis=-1))):
            worst[name] = max(worst[name], float(np.abs(got - want).max()))
    return worst


def nrms(model, target):
    """Root-mean-square difference between two responses, in units of the range of the target."""
    model, target = np.asarray(model, float), np.asarray(target, float)
    return float(np.sqrt(np.mean((model - target)**2))/(target.max() - target.min()))


def by_input(x, y, edges):
    """Mean of y in bins of x (bins with fewer than 20 states dropped)."""
    index = np.digitize(x, edges)
    keep = [i for i in range(1, len(edges)) if (index == i).sum() >= 20]
    return np.array([x[index == i].mean() for i in keep]), np.array([y[index == i].mean() for i in keep])


def responses(probe):
    """Responses of both policies drawn on the page, and their alignment (rule against trained policy)."""
    switch, surface = 21, slice(2, 4)
    out = dict(level=probe["grid_level"].tolist(), slope=probe["grid_slope"].tolist(),
               contact=probe["grid_contact"].tolist(), lean=probe["grid_lean"].tolist(),
               fixed_level=probe["fixed_level"].tolist(), fixed_contact=probe["fixed_contact"].tolist())
    for arm in ("neural", "symbolic"):
        for name in ("claim_by_level", "claim_by_slope", "quit_by_slope", "quit_by_slope_level", "quit_by_level",
                     "quit_by_contact", "quit_by_slope_contact"):
            out[f"{arm}_{name}"] = probe[f"{arm}_{name}"][..., switch].tolist()
        for name in ("claim_by_level", "claim_by_slope", "keep_by_lean"):
            out[f"{arm}_decay_{name.split('_', 1)[1]}"] = probe[f"{arm}_{name}"][..., surface].mean(axis=-1).tolist()
        out[f"{arm}_uptake_by_level"] = probe[f"{arm}_claim_by_level"][..., 19].tolist()
        out[f"{arm}_beside"] = {name: dict(decay=float(probe[f"{arm}_beside_{name}"][:, 2:4].mean()),
                                           decay_sem=float(probe[f"{arm}_beside_{name}"][:, 2:4].mean(axis=1).std(ddof=1)
                                                           / np.sqrt(len(probe[f"{arm}_beside_{name}"]))),
                                           synthesis=float(probe[f"{arm}_beside_{name}"][:, :2].mean()),
                                           uptake=float(probe[f"{arm}_beside_{name}"][:, 4].mean()),
                                           claim=float(probe[f"{arm}_beside_{name}"][:, 5].mean()))
                                    for name in ("far", "young", "old")}
    out["beside_inputs"] = {name: probe[f"beside_{name}"].mean(axis=0).tolist() for name in ("far", "young", "old")}
    out["states"] = dict(non_organizer=int(len(probe["natural_A"])), organizer=int(len(probe["natural_B"])),
                         beside=int(len(probe["beside_far"])))
    out["natural_B"] = np.quantile(probe["natural_B"], [.1, .5, .9], axis=0).tolist()
    out["natural_A"] = np.quantile(probe["natural_A"], [.1, .5, .9], axis=0).tolist()

    # Responses over the states the trained tissue visits: mean action in bins of one sensed input.
    a, b = probe["natural_A"], probe["natural_B"]
    recorded = {}
    for arm in ("neural", "symbolic"):
        act_a, act_b = probe[f"{arm}_states_A"], probe[f"{arm}_states_B"]
        recorded[arm] = dict(
            claim_by_level=by_input(a[:, 0], act_a[:, switch], np.r_[0, .03, .06, .1, .15, .2, .3, .4, .5, 1.]),
            decay_by_level=by_input(a[:, 0], act_a[:, surface].mean(axis=1), np.r_[0, .03, .06, .1, .15, .2, .3, .4, .5, 1.]),
            quit_by_slope=by_input(b[:, 1], act_b, np.r_[0, .015, .03, .045, .06, .08, .12, 1.]),
            quit_by_contact=by_input(b[:, 2:4].mean(axis=1), act_b, np.r_[0, .1, .14, .18, .22, .26, .3, 1.]))
    out["recorded"] = {arm: {k: [v[0].tolist(), v[1].tolist()] for k, v in d.items()} for arm, d in recorded.items()}

    def state_rms(key):
        return nrms(recorded["symbolic"][key][1], recorded["neural"][key][1])

    in_range = lambda grid, low, high: (probe[grid] >= low - 1e-9) & (probe[grid] <= high + 1e-9)
    seen = in_range("grid_contact", .05, .4)         # contact sums that organizers read (1st to 99th percentile)
    one = lambda name, col, mask=slice(None): nrms(np.asarray(probe[f"symbolic_{name}"])[..., col][mask],
                                                   np.asarray(probe[f"neural_{name}"])[..., col][mask])
    mean_decay = lambda name: nrms(probe[f"symbolic_{name}"][..., surface].mean(axis=-1),
                                   probe[f"neural_{name}"][..., surface].mean(axis=-1))
    situations = lambda arm: [out[f"{arm}_beside"][k]["decay"] for k in ("far", "young", "old")]
    out["alignment"] = {
        "claim against D level, other inputs as recorded": one("claim_by_level", switch),
        "claim by D level, recorded states": state_rms("claim_by_level"),
        "withdrawal against D slope, other inputs as recorded": one("quit_by_slope", switch),
        "withdrawal by D slope, recorded states": state_rms("quit_by_slope"),
        "withdrawal against D slope at four D levels": one("quit_by_slope_level", switch),
        "withdrawal against D level, other inputs as recorded": float(np.sqrt(np.mean(
            (probe["symbolic_quit_by_level"][:, switch] - probe["neural_quit_by_level"][:, switch])**2))),
        "withdrawal against contact (0.05 to 0.4), other inputs as recorded": one("quit_by_contact", switch, seen),
        "withdrawal by contact, recorded states": state_rms("quit_by_contact"),
        "withdrawal against D slope at three contacts": one("quit_by_slope_contact", switch),
        "surface decay against D level, other inputs as recorded": mean_decay("claim_by_level"),
        "surface decay against D slope, other inputs as recorded": mean_decay("claim_by_slope"),
        "surface decay against one-sided contact, other inputs as recorded": mean_decay("keep_by_lean"),
        "surface decay by D level, recorded states": state_rms("decay_by_level"),
        "surface decay far from, beside a young and beside an old organizer": nrms(situations("symbolic"), situations("neural")),
        "D uptake of non-organizers against D level": one("claim_by_level", 19),
    }
    return out


def contest(probe):
    far = probe["contest_apart"] >= 3
    return dict(
        ties=int(len(far)), far=int(far.sum()),
        columns=["mean, all ties", "standard error", "mean, ties three or more places apart"],
        **{f"{arm}_{who}": {g: [float(probe[f"{arm}_{who}_with_{g}"].mean()),
                                float(probe[f"{arm}_{who}_with_{g}"].std(ddof=1)/np.sqrt(len(far))),
                                float(probe[f"{arm}_{who}_with_{g}"][far].mean())]
                            for g in ("none", "level", "slope", "contact", "touch", "ligand_B")}
           for arm in ("neural", "symbolic") for who in ("newcomer", "incumbent")})


def main():
    data = {}
    # Open-loop responses ---------------------------------------------------------------------------------------
    probe = np.load(RAW/"probe.npz")
    data["dose"] = responses(probe)
    data["contest"] = contest(probe)

    # Closed-loop replays ---------------------------------------------------------------------------------------
    worlds, native = collect()
    worlds.to_csv(HERE.parent/"data/014_worlds.csv", index=False)
    keys = ["score", "vacant", "one", "crowded", "first", "fill_events", "fill_hours", "challenge_events",
            "challenge_hours", "repair_events", "repair_hours", "loss_events", "loss_hours", "ties", "resolved", "kept",
            "tie_hours", "ties_ended", "seed"]
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}
    data["native"] = pooled(native)
    # Mean rates of the neural policy, for the departures stated in the notes.
    acts = {}
    for kind in "AB":
        rows = []
        for seed in SEEDS:
            with np.load(RAW/f"neural-native-{seed}.npz") as z:
                rows.append(z[f"{kind}_rates"][z[f"{kind}_alive"]])
        acts[kind] = np.concatenate(rows).mean(axis=0).tolist()
    data["neural_rates"] = dict(order=["synthesis", "store decay", "release", "uptake", "switch"], **acts)

    # The medium -----------------------------------------------------------------------------------------------
    medium = scenarios()
    ring = np.arange(18)
    apart = np.minimum(np.abs(ring[:, None] - ring[None]), 18 - np.abs(ring[:, None] - ring[None]))
    old = medium["lone"][:, :, :, 59:].mean(axis=3)                             # reading, case, j, place: 60 h and older
    data["medium"] = dict(
        check=check_medium(), distance=list(range(10)), reach=float(REACH), resting_onesidedness=float(np.sqrt(2 + 2*TURN)/2),
        release=schedule(12).tolist(),
        empty_level=medium["empty"].mean(axis=1).tolist(),
        **{name: [[float(old[i, case][apart == d].mean()) for d in range(10)] for case in range(2)]
           for i, name in enumerate(("level", "slope", "contact", "onesided"))},
        own_level_by_age=medium["lone"][0][:, ring, :, ring].mean(axis=(0, 1))[[0, 1, 4, 9, 19, 49, 99, 199]].tolist(),
        own_contact_by_age=medium["lone"][2][:, ring, :, ring].mean(axis=(0, 1))[[0, 1, 4, 9, 19, 49, 99, 199]].tolist(),
        far_level_by_age=np.mean([medium["lone"][0][:, j, :, (j + 9) % 18] for j in ring], axis=(0, 1))[[1, 4, 9, 19, 49, 99, 199]].tolist(),
        vacant_far_level=np.mean([medium["vacant"][:, -1, j, :, (j + 9) % 18] for j in ring], axis=(0, 1))[[0, 4, 9, 19, 39]].tolist())

    # The niche chain ---------------------------------------------------------------------------------------------
    base = solve(medium)
    data["model"] = dict(base, hours_to_first=1/base["first"])
    occupied = 1 - base["share"][0]
    mix = lambda rows: [(1 - occupied)*a + occupied*b for a, b in zip(*rows)]
    for name in ("level", "slope", "contact"):
        data["medium"][f"{name}_total"] = mix(data["medium"][name])
    # The surface ligand held around an established organizer: each cell's contact reads its two neighbors.
    steady = Tissue(1)
    steady.switch(0, [0, OTHER], True)
    for _ in range(BURN):
        steady.step()
    data["medium"]["surface"] = [float(np.mean([steady.surface[0, d], steady.surface[0, (18 - d) % 18]])) for d in range(10)]
    gains = np.r_[0., .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.]
    scan = [solve(medium, g) for g in gains]
    data["gain_scan"] = dict(gain=gains.tolist(), **{k: [s[k] for s in scan] for k in ("fill", "loss", "challenge", "repair", "kept", "settled_share")},
                             share=[s["share"] for s in scan])
    sources = np.r_[0., .5, 1., 1.5, 2.]
    scaled = [base if s == 1. else solve(scenarios(source=s)) for s in sources]
    data["source_scan"] = dict(source=sources.tolist(), share=[s["share"] for s in scaled],
                               **{k: [s[k] for s in scaled] for k in ("fill", "loss", "challenge", "repair")})
    # Cuts of the contact route: neighbors that cannot tell an organizer, and contact held at an incumbent's value.
    cuts = dict(native=base, keep_blind=solve(scenarios(blind=True)), quit_hold_contact=solve(medium, hold=HELD))
    data["cuts"] = {name: {k: cut[k] for k in ("share", "stationary", "fill", "loss", "challenge", "repair", "kept")}
                    for name, cut in cuts.items()}
    (HERE.parent/"data/014.json").write_text(json.dumps(data, indent=1) + "\n")

    def rate(arm, condition, name):
        w = data["worlds"][f"{arm}/{condition}"]
        return sum(w[f"{name}_events"])/max(1, sum(w[f"{name}_hours"]))

    print("medium", {k: np.round(v, 3) for k, v in data["medium"].items() if k != "check"}, data["medium"]["check"])
    print("model", {k: np.round(v, 3) for k, v in base.items() if not isinstance(v, (dict, list))}, np.round(base["share"], 3),
          np.round(base["stationary"], 3), base["by_distance"], base["by_age"])
    for arm in ("neural", "symbolic"):
        for condition in sorted({k.split("/")[1] for k in data["worlds"] if k.startswith(arm)}):
            w = data["worlds"][f"{arm}/{condition}"]
            print(f"{arm:8s} {condition:18s} n={len(w['seed'])} score {np.mean(w['score']):.3f} vacant {np.mean(w['vacant']):.3f} "
                  f"one {np.mean(w['one']):.3f} crowded {np.mean(w['crowded']):.3f} first {np.mean(w['first']):.1f} | "
                  + " ".join(f"{n} {rate(arm, condition, n):.3f}" for n in ("fill", "challenge", "repair", "loss"))
                  + f" | kept {sum(w['kept'])}/{sum(w['resolved'])} tie h {sum(w['tie_hours'])/max(1, sum(w['ties_ended'])):.1f}")
    print("gain scan", [(g, np.round(s["share"], 3).tolist()) for g, s in zip(gains, scan)])
    print("source scan", [(g, np.round(s["share"], 3).tolist()) for g, s in zip(sources, scaled)])
    print("cuts", {k: np.round(v["share"], 3).tolist() for k, v in data["cuts"].items()})
    print("native", {arm: {k: v for k, v in d.items() if k not in ("one_by_hour", "one_by_day")} for arm, d in data["native"].items()})
    print("contest", data["contest"])
    print("alignment", json.dumps(data["dose"]["alignment"], indent=1))


if __name__ == "__main__":
    main()
