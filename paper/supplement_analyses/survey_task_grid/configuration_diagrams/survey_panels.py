# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reader-facing descriptions of the pinned survey objectives and reward providers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Panel:
    initialization: str
    objective: str
    reward: str
    definitions: str
    caption: str
    perturbation: str = ""
    individual: str = ""


MEAN = r"\mathrm{mean}(R_i)"
PANELS = {
    "001": Panel("24 A cells scattered uniformly.",
                 "Cluster at high cue and disperse at low cue.", MEAN,
                 "c is the cue, k the distance-weighted neighbor count, and v the active speed.",
                 "A possible cue sequence and response.",
                 "Cue level changes within [0, 1] every 48–80 h.",
                 r"c(1-e^{-k/1.5})+(1-c)e^{-k/0.25}-0.005v^2"),
    "002": Panel("36–42 A cells scattered uniformly.", "Assemble separate groups of six.", MEAN,
                 "a and b are soft counts, including self, within the inner and outer radii (0.83 and 1.67).",
                 "Six groups of six after a possible pulse.",
                 "One pulse of −6 to +6 cells at 112–144 h, limited to 36–48 living cells.",
                 r"e^{-(|a-6|+|b-6|)/3}"),
    "009": Panel("37 A cells in a central hexagonal patch.", "Establish one axis of secA polarity.",
                 r"A\,C\,P\,(1+B)/2",
                 "A is profile alignment, C pole contrast, P single-axis purity, and B pole proximity to the boundary. Scoring starts at step 16.",
                 "Red shows local secA concentration."),
    "014": Panel("18 A cells on each of two rings.", "Maintain one B organizer on each ring.",
                 r"\mathbf{1}_{\rm exact}\,\mathbf{1}_{\rm retained}",
                 "Exact means one B per ring. The first exact pair earns 1. A change of organizer identity earns 0 on that frame.",
                 "Each ring retains one organizer."),
    "003": Panel("16 A and 16 B cells mixed in the same box.", "Form separate clusters of A and B.", MEAN,
                 "C is mean same-type closeness. S and O are same- and other-type counts weighted by surface gap.",
                 "A and B form separate compact groups.", individual=r"C\,S/(S+O+10^{-6})"),
    "004": Panel("16 A and 16 B cells mixed in a central disk.", "Enclose an A core with a B shell.",
                 r"G", "G combines radial order, interface contact, shell coverage and uniformity, connectivity, compactness and core filling. h is local credit and v is active speed.",
                 "B surrounds the compact A core.", individual=r"G(0.35+0.65h_i)-0.004v_i^2"),
    "017": Panel("127 A cells on a central hexagonal patch.", "Maintain many isolated B cells among A cells.",
                 r"(n_{\rm spot}-0.05n_{\rm lost})/127",
                 "A spot is a B cell with A neighbors only and at least one neighbor. Lost spots count qualifying B cells that switch fate.",
                 "Each B spot has only A neighbors."),
    "102": Panel("16 A cells in a central disk of radius 1.", "Grow one long, connected rod.", r"G\,A\,L\,C^2",
                 "G = living cell count / 24.\n"
                 "A = rod length / (5 × rod width).\n"
                 "L = rod length / (0.9 × world span along the rod axis).\n"
                 "G, A and L are each capped at 1.\n"
                 "C = fraction of living cells in the largest connected group. "
                 "Cells link when their centers are ≤ 0.55 units apart.\n"
                 "R = 0 with fewer than two living cells.",
                 "The rod may grow in any direction."),
    "109": Panel("32 A cells in a central disk. One emitter starts 3.5–4 units from the center.",
                 "Approach the source of the noisy secA signal.", r"\mathrm{mean}_i(e^{-d_i/2})",
                 "d is the distance from an A cell to the emitter.",
                 "The emitter stays at its initial position.",
                 "The secA field has environmental and spatial noise."),
    "020": Panel("91 tissue cells in a hexagonal patch.", "Maintain three extracellular marker bands.",
                 r"\mathrm{mean}(m_i)\,e^{-2f}",
                 "mᵢ = exp(−MSEᵢ / 0.25) compares local A/B/C concentrations with the zone target. fᵢ and f measure threshold crossings per cell and across the tissue.",
                 "Red, blue and green mark secA, B and C output.",
                 "A linear secD gradient is withdrawn after 64 h.",r"m_i\,e^{-2f_i}"),
    "023": Panel("1–6 A cells in the central unit square.", "Maintain a fixed central secA domain as cells grow.",
                 r"e^{-4E}", "E averages field errors inside and outside a central disk of radius 0.85. Target levels are 1 inside and 0 outside.",
                 "Red marks the fixed-radius secA target.",
                 "A divides stochastically (p = 0.1 per eligible step)."),
    "104": Panel("10 source cells (S) at the left edge and 5–10 A cells on the adjacent line.",
                 "Scale the secA gradient to the growing tissue.",r"1/(1+E/0.2^2)",
                 "E is mean squared field error against a linear decline from 1 at the source to 0 at the farthest A cell.",
                 "Red intensity shows the secA gradient.",
                 "A divides stochastically (p = 0.25 per eligible step)."),
    "025": Panel("1–5 stem cells (SC) scattered uniformly.", "Maintain 48 A cells and 48 B cells.",
                 r"[(1+u^2)(1+b^2)]^{-1}",
                 "u = (A + B − 96)/16 and b = (A − B)/16, where A and B are differentiated cell counts.",
                 "Both differentiated fates approach 48 cells.",
                 "Each differentiated cell dies with probability 0.005 per step."),
    "032": Panel("1–48 A cells scattered uniformly.", "Return the population to 64 after disturbances.",
                 r"e^{-|N_A-64|/8}", "N counts living A cells.",
                 "Example pulse removes 20 cells.",
                 "Pulses of up to ±24 cells every 64–96 h. Background death probability is 0.005 per step."),
    "101": Panel("10 stromal cells (S) and 5–10 stem cells (SC1) on adjacent lines at the left edge.",
                 "Build three zones with distinct A:B ratios.",r"\mathrm{mean}_z(Q_z)-0.5P_s-0.5P_c",
                 "Each zone targets 30 cells, with A fractions 0.2, 0.5 and 0.8 from left to right. Q scores count and composition. The penalties measure residual stems and crowding.",
                 "A increases from left to right across zones."),
    "123": Panel("100 host cells (A) on a lattice, 10–16 surveillance cells (B) at random, and zero C cells.",
                 "Clear C cells while preserving host cells.",r"2(1-N_C/256)+e^{-|N_A-100|/8}",
                 "N counts living cells of each type. Dᵢ counts neighboring C deaths for a B cell and vᵢ is its active speed.",
                 "The C population returns to zero after entry.",
                 "1–3 C cells enter once at 48–72 h. A and C can divide stochastically.",
                 r"D_i-0.01v_i^2"),
    "105": Panel("104 A cells in a sheet (100 grid sites plus four interior cells).",
                 "Oscillate secA release in phase every 12 h.",r"0.5Q_g+0.2S_g+0.3P_g",
                 "Q measures cycle quality, S phase agreement and P persistence across cycles. Individual agreement uses neighbors. Global agreement spans the sheet.",
                 "Two cells peak at the same phase.",individual=r"0.5Q_i+0.2S_i+0.3P_i"),
    "108": Panel("104 A cells in a sheet (100 grid sites plus four interior cells).",
                 "Propagate a traveling wave of secA release.",r"0.2Q_g+0.5W_g+0.3P_g",
                 "Q measures 12 h cycle quality and P persistence. W measures directed wave power globally and local phase agreement with the selected wave individually.",
                 "Two sites peak in sequence.",individual=r"0.2Q_i+0.5W_i+0.3P_i"),
    "110": Panel("104 A cells in a sheet (100 grid sites plus four interior cells).",
                 "Relay the input pulses to the opposite edge.",r"F_g(t)-F_g(t-1)/0.99",
                 "F rewards cue-on versus cue-off release, coverage and short delay (≤24 h). Each cell has its own score. The global score uses mean output at the far edge.",
                 "An example cue and delayed far-edge output.",
                 "Two fieldX pulses at the input edge over 96 h.",
                 r"F_i(t)-F_i(t-1)/0.99"),
}
