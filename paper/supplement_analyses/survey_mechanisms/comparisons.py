# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Primary-literature comparisons.

For each task: the published principle that its literature design implements, the identifying
citations (label and link), the tested interaction that the learned circuit adds to that design,
the design principle that the addition suggests, and the evidence for it (what removing the
interaction does to the tissue). Page 21 prints all but the added interaction, which is kept here
as the record of what each design principle rests on.

Every citation was checked against its PubMed record or publisher page (authors, year, title, and
that the principle line is a fair statement of the paper). The first citation of a task is the paper
that its literature design implements. A second one, where given, states the same principle in a
natural or experimental system (seven added on 2026-11-30). An added interaction is in the final
symbolic rule, was shown by the trained neural policy, and is absent from the literature design.
Every evidence line is a closed-loop test on the trained neural policy on matched worlds, recorded
in pages/data and shown on the task page: the named input is hidden from the named decision, or the
named action is held. The design principles are interpretations of one trained policy per task. These
are functional analogies.

Page 21 prints the tasks of atlas.ENDPOINTS. The entries for rod growth (102) are kept as a record and are
not printed. Its evidence line is the one exception to the rule above: the tissue's own births and deaths
replayed with the dying cells drawn at random.
"""

DOI = "https://doi.org/"

PRECEDENTS = {
    "001": ("Attraction to one secreted field, repulsion from another",
            (("Keller & Segel, 1970", DOI + "10.1016/0022-5193(70)90092-5"),
             ("Phillips & Gomer, 2012", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3390837/"),),
            "High local C weakens the climb up C",
            "Saturating attraction, a receptor law: gradient sensitivity falls as local attractant rises, "
            "which curbs further gathering",
            "Without it cells gain neighbors (3.6 to 4.1) and the score falls slightly (0.639 to 0.612)"),
    "002": ("Extracellular counting factor regulates group size",
            (("Brock & Gomer, 1999", DOI + "10.1101/gad.13.15.1960"),
             ("Roisin-Bouffay et al., 2000", DOI + "10.1016/S1097-2765(05)00082-1"),),
            "Both signals suppress their own supply",
            "Self-limited recruitment: cells in a crowd release less attractant, so a group's pull grows "
            "more slowly than the group",
            "Release blind to crowding: neighborhoods gain 2.9 cells, score 0.26 to 0.19"),
    "003": ("Two populations sort by differential chemotaxis",
            (("Painter, 2009", DOI + "10.1007/s11538-009-9396-8"),),
            "Contact lowers the gain of all steering",
            "Contact gain control: touching neighbors divide the gain of all steering, so a packed group "
            "presses inward less and sits wider",
            "Without it like cells sit 0.34 apart, not 0.36. The score does not change"),
    "004": ("Differential adhesion sorts cells to core and shell",
            (("Armstrong et al., 2006", DOI + "10.1016/j.jtbi.2006.05.030"),
             ("Foty & Steinberg, 2005", DOI + "10.1016/j.ydbio.2004.11.012"),),
            "Own A level sets a drift shared by shell cells",
            "Self-sensing gates a drift: a shell cell reading the usual level of its own ligand stays "
            "with the core, and drifts off otherwise",
            "Own A read as zero: 19% of shell cells stay in the ring, not 93%. Held at its usual level: "
            "no cost"),
    "109": ("Cells relay an external source through an attractant",
            (("Long et al., 2017", DOI + "10.1038/s41598-017-13183-9"),
             ("Afonso et al., 2012", DOI + "10.1016/j.devcel.2012.02.003"),),
            "Source evidence closes uptake of B and D",
            "Direction by removal: all cells secrete the attractant; cells with weak source evidence take "
            "it up, so it peaks toward the source",
            "Uptake blind to the cue: 5% of cells reach the source, against 84%"),
    "009": ("Local activation with broader inhibition",
            (("Gierer & Meinhardt, 1972", DOI + "10.1007/BF00289234"),),
            "Inactive-neighbor contact lowers release; D sets the switch gain",
            "Contact spread of the off state joins inactive cells into one domain; a slow shared signal "
            "sets switch gain and times the break",
            "Contact flattened: late contrast 2.8 to 0.2. Early D blocked: onset 56 h, not 9 h"),
    "014": ("Local organizer activity and broader inhibition",
            (("Gierer & Meinhardt, 1972", DOI + "10.1007/BF00289234"),
             ("Technau et al., 2000", DOI + "10.1073/pnas.97.22.12127"),),
            "A steep slope ousts newcomers; neighbor contact holds incumbents",
            "Compete by slope, not level: an organizer on another's flank reads a steep slope and yields, "
            "and neighbors hold the incumbent",
            "Slope hidden: crowded niches clear 13 times more slowly. Contact cut: lone organizers "
            "withdraw 4 times more often"),
    "017": ("Contact-mediated lateral inhibition spaces fates",
            (("Collier et al., 1996", DOI + "10.1006/jtbi.1996.0233"),),
            "A separate non-spot contact signal stabilizes spots",
            "Mutual support: non-spot neighbors signal back to hold a lone spot, which in this circuit "
            "reverts without them",
            "Support hidden: lone spots revert 100 times more often and 20 isolated spots remain, not 33"),
    "102": ("A localized excitable region drives elongation",
            (("Anand et al., 2023", DOI + "10.1016/j.cell.2022.12.043"),),
            "Selective death, read from local gradient geometry",
            "Shape by pruning: fill the space, then let death spread from exposed cells to their "
            "neighbors; the cells spared form the rod",
            "The same deaths placed at random leave a round colony (long to short axis 1.99 to 1.13)"),
    "020": ("Positional information assigns regional identity",
            (("Wolpert, 1969", DOI + "10.1016/S0022-5193(69)80016-0"),),
            "Uptake of the other ligands and the C slope hold the bands",
            "Memory by clearing rivals: after a transient cue each band takes up the other bands' "
            "ligands, so its own ligand keeps the lead",
            "Uptake off: correct cells 95% to 29%. C slope hidden: middle band 94% to 4%"),
    "023": ("Edge loss of a secreted inhibitor locates a domain",
            (("Etoc et al., 2016", DOI + "10.1016/j.devcel.2016.09.016"),),
            "D raises B and D release; low A drives refilling",
            "Autoinduced helpers: one helper signal turns on both above a critical colony size; output "
            "holds a set level by feedback",
            "Relay hidden: A covers the colony (patch radius 1.3 to 3.1). Washout: core refills to 0.75 "
            "in 1 h, 0.19 without the feedback"),
    "104": ("Feedback adjusts a morphogen profile during growth",
            (("Ben-Zvi & Barkai, 2010", DOI + "10.1073/pnas.0912734107"),
             ("Ben-Zvi et al., 2011", DOI + "10.1016/j.cub.2011.07.015"),),
            "A lowers A release in growing cells",
            "Local output feedback: each growing cell releases less output where output is high, which "
            "compresses the profile toward the target",
            "Without it the error of the A profile more than doubles (0.11 to 0.26)"),
    "025": ("Lineage size feeds back on stem self-renewal",
            (("Lander et al., 2009", DOI + "10.1371/journal.pbio.1000015"),
             ("Saiz et al., 2020", DOI + "10.7554/eLife.56079"),),
            "A short-range promoter and a fast local inhibitor",
            "Two ranges, two timescales: a local promoter permits division, a broad slow inhibitor counts "
            "the tissue, a fast local one reports loss",
            "Promoter hidden: 21 terminal cells, not 95. Fast inhibitor held: half of a 50% loss returns "
            "in 59 h, not 39 h"),
    "032": ("A quorum signal sets the cell death rate",
            (("You et al., 2004", DOI + "10.1038/nature02491"),),
            "A regulated store releases inhibitor early",
            "Early quorum signal: cells release the inhibitor fastest while it is scarce, which offsets "
            "its slow build-up and cuts overshoot",
            "Release as if mature: a founding colony overshoots by 10.4 cells, not 3.5"),
    "101": ("Spatial feedback from descendants organizes lineages",
            (("Chou et al., 2010", DOI + "10.1016/j.bpj.2010.09.034"),),
            "One progeny signal brakes division and sets fate",
            "A progeny signal as timer: it turns later daughters to the far fate and ends division, while "
            "growth carries the stems outward",
            "D held low at the fate choice: far fate in the middle zone 51% to 15%"),
    "105": ("A shared chemical couples local oscillators",
            (("Danino et al., 2010", DOI + "10.1038/nature08753"),),
            "Cells take up the inhibitor once output falls",
            "Gated clearance: cells take up the shared inhibitor only after their output falls, restoring "
            "full pulses and shortening the cycle",
            "Without uptake the period lengthens from 12.0 to 17.3 h and pulses shrink"),
    "108": ("Coupled oscillators with graded frequency make waves",
            (("Morelli et al., 2009", DOI + "10.2976/1.3027088"),),
            "One D slope raises both A loading and A export",
            "A wave fired by its own wake: each pulse leaves a longer-range signal behind, and its slope "
            "drives both loading and export in the cells ahead",
            "Slope hidden at both steps: score 0.54 to 0.20. Hidden at one step: the period shifts 1.4 h, "
            "shorter at loading, longer at export"),
    "110": ("Regenerative diffusive signaling propagates activity",
            (("Dieterle et al., 2020", DOI + "10.7554/eLife.61771"),
             ("Shaffer, 1975", DOI + "10.1038/255549a0"),),
            "A from the row ahead closes a cell's A export",
            "Handover ends a pulse: a cell fires while the signal is higher behind than ahead, and stops "
            "once the next row has fired",
            "Rows ahead silenced: a row releases for 40 h, not 13 h"),
    "123": ("Target engagement recruits searching cells",
            (("Galeano Niño et al., 2020", DOI + "10.7554/eLife.56554"),
             ("Lämmermann et al., 2013", DOI + "10.1038/nature12175"),),
            "Contact-triggered pursuit; healthy contact disarms",
            "Arm on target, restrain on self: target contact drives pursuit and killing ligand, and healthy "
            "contact lowers the killing ligand",
            "No pursuit: no world clears its targets. No restraint: 138 healthy cells lost per world, not "
            "4.5"),
}

# Further published principles that each learned circuit draws on, listed on page 21 under the
# principle of its literature design: (statement with the system it was shown in, citations).
# Each paper was checked against its PubMed abstract and its DOI record (six entries added 2026-11-30;
# the proposals that were not added, and why, are in the README under the further references). How close each one is to
# the learned mechanism is graded in the README ("Design principles of page 21 and their published
# relatives").
HILLEN = ("Hillen & Painter, 2009", DOI + "10.1007/s00285-008-0201-3")
STRICKLAND = ("Strickland et al., 2024", DOI + "10.1016/j.devcel.2024.06.003")
BECSKEI = ("Becskei & Serrano, 2000", DOI + "10.1038/35014651")

RELATED = {
    "001": (("Sensitivity falls as attractant rises (receptor law)", (HILLEN,)),),
    "002": (("A brake on attractant production (neutrophils)", (STRICKLAND,)),
            ("High attractant arrests swarming cells (neutrophils)",
             (("Kienle et al., 2021", DOI + "10.1126/science.abe7729"),))),
    "003": (("Sensitivity falls with cell density (volume filling)", (HILLEN,)),
            ("Contact inhibition of locomotion (neural crest)",
             (("Carmona-Fontaine et al., 2008", DOI + "10.1038/nature07441"),))),
    "004": (("Secrete-and-sense cells read mostly themselves (yeast)",
             (("Youk & Lim, 2014", DOI + "10.1126/science.1242782"),)),
            ("A cell's own ligand directs it under flow (tumor cells)",
             (("Shields et al., 2007", DOI + "10.1016/j.ccr.2007.04.020"),))),
    "109": (("Uptake by the group writes its gradient (zebrafish)",
             (("Donà et al., 2013", DOI + "10.1038/nature12635"),)),
            ("Attractant breakdown makes a gradient (Dictyostelium)",
             (("Tweedy et al., 2020", DOI + "10.1126/science.aay9792"),)),
            # Groups that pool noisy readings; each shares one element (checked 2026-11-30).
            ("Paracrine averaging cuts gradient noise and size (wound)",
             (("Handly et al., 2015", DOI + "10.7554/eLife.09652"),)),
            ("Secreted messengers sharpen level sensing (theory)",
             (("Fancher & Mugler, 2017", DOI + "10.1103/PhysRevLett.118.078101"),)),
            ("Cells exchanging a reporter read shallow gradients (mammary epithelium)",
             (("Ellison et al., 2016", DOI + "10.1073/pnas.1516503113"),
              ("Mugler et al., 2016", DOI + "10.1073/pnas.1509597112"))),
            ("Cells sensing only the level steer their cluster (theory)",
             (("Camley et al., 2016", DOI + "10.1103/PhysRevLett.116.098101"),))),
    "009": (("Contact spreads a state: lateral induction (inner ear)",
             (("Hartman et al., 2010", DOI + "10.1073/pnas.1002827107"),)),),
    "014": (("Cells respond to differences between neighbors (Drosophila disc)",
             (("Adachi-Yamada & O’Connor, 2002", DOI + "10.1006/dbio.2002.0821"),
              ("Rogulja & Irvine, 2005", DOI + "10.1016/j.cell.2005.08.030"),
              ("Willecke et al., 2008", DOI + "10.1073/pnas.0805201105"))),
            ("Niche cells retain signalling stem cells (Drosophila ovary)",
             (("Ward et al., 2006", DOI + "10.1016/j.cub.2006.10.022"),)),
            ("Relative Notch activity decides a fate (Drosophila)",
             (("Heitzler & Simpson, 1991", DOI + "10.1016/0092-8674(91)90263-X"),))),
    "017": (("Two fates support each other (Arabidopsis root)",
             (("Savage et al., 2008", DOI + "10.1371/journal.pbio.0060235"),)),
            ("Birth order biases a fate decision (C. elegans)",
             (("Karp & Greenwald, 2003", DOI + "10.1101/gad.1160803"),))),
    "102": (("Death signal with local rescue (embryo cavitation)",
             (("Coucouvanis & Martin, 1995", DOI + "10.1016/0092-8674(95)90169-8"),)),
            ("Cells die unless other cells signal survival",
             (("Raff, 1992", DOI + "10.1038/356397a0"),))),
    "020": (("Community effect: induction needs like neighbors (Xenopus)",
             (("Gurdon, 1988", DOI + "10.1038/336772a0"),)),),
    "023": (("A quorum signal induces its own synthesis (bacteria)",
             (("Fuqua et al., 1994", DOI + "10.1128/jb.176.2.269-275.1994"),)),
            ("Negative autoregulation narrows variability (E. coli)", (BECSKEI,))),
    "104": (("Negative autoregulation narrows variability (E. coli)", (BECSKEI,)),),
    "025": (("Diffusible positive and negative feedback on stem cells",
             (("Kunche et al., 2016", DOI + "10.1371/journal.pcbi.1004814"),)),
            ("A short-range signal restores fate proportions (ES cells)",
             (("Raina et al., 2021", DOI + "10.1242/dev.199926"),))),
    "032": (("Negative autoregulation speeds response (E. coli)",
             (("Rosenfeld et al., 2002", DOI + "10.1016/s0022-2836(02)00994-4"),)),),
    "101": (("Progeny signals time fate switches (mouse cortex, retina)",
             (("Seuntjens et al., 2009", DOI + "10.1038/nn.2409"),
              ("Wang et al., 2005", DOI + "10.1242/dev.02096"))),),
    "105": (("Coupling keeps cell clocks in step (zebrafish somites, mouse SCN)",
             (("Jiang et al., 2000", DOI + "10.1038/35044091"),
              ("Liu et al., 2007", DOI + "10.1016/j.cell.2007.02.047"))),),
    "108": (("Trigger waves carry a front through an excitable medium",
             (("Gelens et al., 2014", DOI + "10.1091/mbc.E14-08-1306"),
              ("De Simone et al., 2021", DOI + "10.1038/s41586-020-03085-8"))),),
    "110": (("An intrinsic inhibitor ends the relay (neutrophils)", (STRICKLAND,)),),
    "123": (("Missing self: NK cells kill cells lacking self markers",
             (("Kärre et al., 1986", DOI + "10.1038/319675a0"),)),),
}
assert set(RELATED) == set(PRECEDENTS)
