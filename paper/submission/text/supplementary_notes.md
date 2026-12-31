<!--
Text of the Supplementary Information outside the mechanisms. A block starts at a line "=== name ===". build.py renders the blocks as
Markdown and fills in the cross-references {note:N}, {note:3.k}, {fig:N.k}, {figs:N.1-N.18} and {ed:N}. A reference with no
target stops the build. The legends and derivations of Supplementary Note 3 are in supplement_analyses/survey_mechanisms
(pages/LEGEND.md, task_legends.md and math/). The block "works" has one line per work: the citation as
survey_mechanisms/comparisons.py prints it, a bar and the reference.
-->

=== title ===
De novo discovery of multicellular circuits

=== authors ===
Ethan Richman and Michael B. Elowitz

=== front ===
This file contains Supplementary Tables 1 to 3, Supplementary Notes 1 to 3 and Supplementary References. The tables accompany the Methods. Each note treats the 18 tasks of the survey in **Fig. 4**, and a task has the same number in all three notes: Supplementary Figs. 1.*k*, 2.*k* and 3.*k* give the configuration, the rollouts and the mechanism of task *k*.

=== generated ===
The text of this file was written with AI language model assistance and reviewed by the authors (see “Use of language models” in the Methods).

=== tables ===
Supplementary Tables 1 to 3 accompany the Methods. They give the symbols used there, and the definitions and training settings of the population size, cell type ratio and protuberance tasks of **Figs. 1–3**.

=== note1 ===
Each of the 18 survey tasks of **Fig. 4A** is defined by the cell types it contains, the ligands and actions available to each type, the starting state, the events imposed during a simulation and the reward. {figs:1.1-1.18} give these settings for each task, together with the training settings of the policy pictured in **Fig. 4A**. The capabilities, imposed cues and ligand transport of all tasks are compared in {ed:6}A, B.

=== legend1 ===
Each figure gives the configuration of one task and the training settings of the policy pictured in **Fig. 4A**. The family of the task is named at the upper right. **Intended behavior**, an illustration of the objective that the reward scores, drawn as a target arrangement or as a time course. **Diagram**, the cell types of the task with the actions available to them (italic verbs), the ligands they can secrete (secA to secD) and the surface ligands they express. NPC marks a cell type that is not controlled by a trained policy. The diffusion and decay coefficients of each secreted ligand are listed beneath the diagram, with arrow length indicating their relative size. **Initialization**, **Perturbation** and **Objective**, the starting state of a simulation, the events imposed during it and the goal of the task. **Individual** and **Global reward**, the reward of a single cell and the reward shared by all cells, with their symbols defined beneath. **Channel table**, for each cell type, the ligands it can release, sense by level, sense by gradient and take up, the surface ligands it expresses and those it senses by contact. **Training configuration**, the settings of the training run that produced the pictured policy (**Methods**). All 18 policies completed 1,024 updates with four PPO epochs per update. A pair of values gives the start and target of a linear schedule, with the length of the schedule in updates in parentheses. The configured minibatch is a target size, and the available samples are divided into whole minibatches. Network widths give the units in successive hidden layers. The individual critic estimates the return of a cell from its own reward, the cell global critic estimates the global return for one cell, and the world critic estimates the global return for the simulation. The global actor weight is the fraction of the actor loss assigned to the global reward.

=== note2 ===
{figs:2.1-2.18} show, for each task, how the trained policies behave over time, how their scores compare with those of untrained policies, and how the outcome of the policy pictured in **Fig. 4A** varies across starting worlds. The scores of all tasks are compared in {ed:6}C.

=== legend2 ===
**A**, Behavior over time. One full simulation from each of three independently trained policies, all started from the same world. Blue, orange and green, the lowest, middle and highest training seed. Gray shading, periods in which an external cue is applied. Vertical broken lines, imposed population events. Horizontal broken lines, targets. The plotted quantity is defined in the legend of each figure. **B**, Scores of untrained (open markers) and trained (filled markers) policies for each training seed, divided by an analytical upper bound on the reward of the task (dashed line at 1). Physical and information constraints can place the bound out of reach. Markers, mean across the parallel simulations of the first training batch, collected before any policy update (untrained), and of the final training batch (trained). Whiskers, 95% confidence intervals (Student’s *t*). The axis limits are the same in every figure. **C**, Outcomes of the policy pictured in **Fig. 4A** across 24 independent starting worlds, as empirical cumulative distributions. Left, task score of the episode, on the scale of the reward and not divided by the bound. Right, a task-specific outcome in its own units, named in the legend of each figure. A vertical rise marks worlds with the same outcome. **D**, Three simulations of the policy pictured in **Fig. 4A**, started from different worlds (rows). The nine columns run from the start to the end of the episode in eighths of its length, with the time in hours above each column. Cells and ligand fields are rendered as in **Fig. 4A**, and the three rows share the field scales of the simulation shown there. A varies the training seed in one starting world, whereas D varies the starting world for one training seed.

=== note3 ===
Supplementary Notes 3.1 to 3.18 give the mechanism extracted from the trained policy of each survey task. Each opens with a figure ({figs:3.1-3.18}) that shows the trained neural policy beside the symbolic policy extracted from it, the complete cell rule, the evidence for each of its interactions and the tissue-level predictions that follow from it. The figure is followed by its legend and by a mathematical treatment of the mechanism. {note:3.0} describes the simulated cell and its environment, on which all the treatments rest. The scores, tissue behaviors and responses of the symbolic policies are compared with those of the neural policies across all tasks in {ed:7}, and the published principles related to each mechanism are collected in {ed:10}.

=== relay ===
For this task the score in C was computed with a different evaluator from that in B, and the two are not comparable (pictured policy, 0.115 of the bound in B across 64 worlds and 0.271 on the reward scale in C across 24 worlds).

=== measurements ===
<!-- One line per task: the quantity plotted in A, as "Label on the y axis: definition". build.py checks the
     label against the figure. The outcome on the right of C is read from s_survey_rollouts/selected_worlds.csv. -->
Cued aggregation | Cluster size: size of the connected cluster that a cell belongs to, averaged over cells. Cells within 0.85 world units of each other are connected.
Group sizing | Cells nearby: mean number of living cells within the inner radius (0.83 units, solid lines) and within the outer radius (1.67 units, broken lines) of a cell, counting the cell itself. The reward sets the same target of six cells at both radii.
Partner sorting | Type purity: fraction of cells whose nearest living neighbor is of the same type.
Core–shell assembly | Radial gap: mean distance of shell (B) cells from the common center of the cells, minus that of core (A) cells, in world units.
Noisy migration | Cue distance: mean distance from the living A cells to the nearest emitter, in world units.
Axis selection | Polarity: displacement of the secA-weighted center from the center of the A cells, divided by the distance of the farthest cell from that center.
Organizer election | Organizers: number of living organizer (B) cells. The target is two.
Spot spacing | Isolated B: number of B cells with no other B cell within two B cell radii plus the contact margin of the task.
Positional domains | Domain match: fraction of living tissue cells at which the highest of the secA, secB and secC concentrations is the one assigned to that third of the tissue, reaches 0.5 target units and exceeds both of the others.
Scale-invariant morphogen | Pattern RMSE: root-mean-square error of the secA field against the central target disc, weighted equally inside and outside the disc and divided by the target concentration.
Scale-dependent gradient | Gradient RMSE: root-mean-square error of the secA field against the linear target profile of the task, which runs from the source cells to the farthest A cell.
Stem proportioning | A fraction: living A cells as a fraction of living A and B cells, excluding stem cells. The target is 0.5.
Population control | Cell count: number of living A cells. The target is 64.
Developmental zonation | Zone error: sum of the absolute errors in the numbers of A and B cells in the three zones, divided by the total target number of differentiated cells.
Synchronized oscillation | Mean secA: mean extracellular secA concentration across the world.
Traveling waves | Local secA: mean extracellular secA concentration within a disc of radius 0.5 at the center of the world.
Signal relay | Distal secA: mean extracellular secA concentration in the quarter of the world farthest from the pulsed boundary.
Immune surveillance | Pathogens: number of living type C cells, the targets that the task must clear.

=== references ===
The published principles in {figs:3.1-3.18} and {ed:10} are cited by author and year. The works cited there that are not in the reference list of the main text are given here, in alphabetical order.

=== works ===
Adachi-Yamada & O’Connor, 2002 | Adachi-Yamada, T. & O’Connor, M. B. Morphogenetic apoptosis: a mechanism for correcting discontinuities in morphogen gradients. *Dev. Biol.* **251**, 74–90 (2002).
Afonso et al., 2012 | Afonso, P. V. *et al.* LTB<sub>4</sub> is a signal-relay molecule during neutrophil chemotaxis. *Dev. Cell* **22**, 1079–1091 (2012).
Armstrong et al., 2006 | Armstrong, N. J., Painter, K. J. & Sherratt, J. A. A continuum approach to modelling cell–cell adhesion. *J. Theor. Biol.* **243**, 98–113 (2006).
Becskei & Serrano, 2000 | Becskei, A. & Serrano, L. Engineering stability in gene networks by autoregulation. *Nature* **405**, 590–593 (2000).
Ben-Zvi & Barkai, 2010 | Ben-Zvi, D. & Barkai, N. Scaling of morphogen gradients by an expansion-repression integral feedback control. *Proc. Natl. Acad. Sci. U. S. A.* **107**, 6924–6929 (2010).
Brock & Gomer, 1999 | Brock, D. A. & Gomer, R. H. A cell-counting factor regulating structure size in *Dictyostelium*. *Genes Dev.* **13**, 1960–1969 (1999).
Camley et al., 2016 | Camley, B. A., Zimmermann, J., Levine, H. & Rappel, W.-J. Emergent collective chemotaxis without single-cell gradient sensing. *Phys. Rev. Lett.* **116**, 098101 (2016).
Carmona-Fontaine et al., 2008 | Carmona-Fontaine, C. *et al.* Contact inhibition of locomotion in vivo controls neural crest directional migration. *Nature* **456**, 957–961 (2008).
Chou et al., 2010 | Chou, C.-S. *et al.* Spatial dynamics of multistage cell lineages in tissue stratification. *Biophys. J.* **99**, 3145–3154 (2010).
Danino et al., 2010 | Danino, T., Mondragón-Palomino, O., Tsimring, L. & Hasty, J. A synchronized quorum of genetic clocks. *Nature* **463**, 326–330 (2010).
Dieterle et al., 2020 | Dieterle, P. B., Min, J., Irimia, D. & Amir, A. Dynamics of diffusive cell signaling relays. *eLife* **9**, e61771 (2020).
Etoc et al., 2016 | Etoc, F. *et al.* A balance between secreted inhibitors and edge sensing controls gastruloid self-organization. *Dev. Cell* **39**, 302–315 (2016).
Foty & Steinberg, 2005 | Foty, R. A. & Steinberg, M. S. The differential adhesion hypothesis: a direct evaluation. *Dev. Biol.* **278**, 255–263 (2005).
Fuqua et al., 1994 | Fuqua, W. C., Winans, S. C. & Greenberg, E. P. Quorum sensing in bacteria: the LuxR-LuxI family of cell density-responsive transcriptional regulators. *J. Bacteriol.* **176**, 269–275 (1994).
Galeano Niño et al., 2020 | Galeano Niño, J. L. *et al.* Cytotoxic T cells swarm by homotypic chemokine signalling. *eLife* **9**, e56554 (2020).
Gelens et al., 2014 | Gelens, L., Anderson, G. A. & Ferrell, J. E., Jr. Spatial trigger waves: positive feedback gets you a long way. *Mol. Biol. Cell* **25**, 3486–3493 (2014).
Gurdon, 1988 | Gurdon, J. B. A community effect in animal development. *Nature* **336**, 772–774 (1988).
Handly et al., 2015 | Handly, L. N., Pilko, A. & Wollman, R. Paracrine communication maximizes cellular response fidelity in wound signaling. *eLife* **4**, e09652 (2015).
Hartman et al., 2010 | Hartman, B. H., Reh, T. A. & Bermingham-McDonogh, O. Notch signaling specifies prosensory domains via lateral induction in the developing mammalian inner ear. *Proc. Natl. Acad. Sci. U. S. A.* **107**, 15792–15797 (2010).
Heitzler & Simpson, 1991 | Heitzler, P. & Simpson, P. The choice of cell fate in the epidermis of *Drosophila*. *Cell* **64**, 1083–1092 (1991).
Hillen & Painter, 2009 | Hillen, T. & Painter, K. J. A user’s guide to PDE models for chemotaxis. *J. Math. Biol.* **58**, 183–217 (2009).
Jiang et al., 2000 | Jiang, Y.-J. *et al.* Notch signalling and the synchronization of the somite segmentation clock. *Nature* **408**, 475–479 (2000).
Kärre et al., 1986 | Kärre, K., Ljunggren, H. G., Piontek, G. & Kiessling, R. Selective rejection of H-2-deficient lymphoma variants suggests alternative immune defence strategy. *Nature* **319**, 675–678 (1986).
Keller & Segel, 1970 | Keller, E. F. & Segel, L. A. Initiation of slime mold aggregation viewed as an instability. *J. Theor. Biol.* **26**, 399–415 (1970).
Kienle et al., 2021 | Kienle, K. *et al.* Neutrophils self-limit swarming to contain bacterial growth in vivo. *Science* **372**, eabe7729 (2021).
Kunche et al., 2016 | Kunche, S., Yan, H., Calof, A. L., Lowengrub, J. S. & Lander, A. D. Feedback, lineages and self-organizing morphogenesis. *PLoS Comput. Biol.* **12**, e1004814 (2016).
Lämmermann et al., 2013 | Lämmermann, T. *et al.* Neutrophil swarms require LTB<sub>4</sub> and integrins at sites of cell death in vivo. *Nature* **498**, 371–375 (2013).
Lander et al., 2009 | Lander, A. D., Gokoffski, K. K., Wan, F. Y. M., Nie, Q. & Calof, A. L. Cell lineages and the logic of proliferative control. *PLoS Biol.* **7**, e1000015 (2009).
Liu et al., 2007 | Liu, A. C. *et al.* Intercellular coupling confers robustness against mutations in the SCN circadian clock network. *Cell* **129**, 605–616 (2007).
Morelli et al., 2009 | Morelli, L. G. *et al.* Delayed coupling theory of vertebrate segmentation. *HFSP J.* **3**, 55–66 (2009).
Mugler et al., 2016 | Mugler, A., Levchenko, A. & Nemenman, I. Limits to the precision of gradient sensing with spatial communication and temporal integration. *Proc. Natl. Acad. Sci. U. S. A.* **113**, E689–E695 (2016).
Painter, 2009 | Painter, K. J. Continuous models for cell migration in tissues and applications to cell sorting via differential chemotaxis. *Bull. Math. Biol.* **71**, 1117–1147 (2009).
Phillips & Gomer, 2012 | Phillips, J. E. & Gomer, R. H. A secreted protein is an endogenous chemorepellant in *Dictyostelium discoideum*. *Proc. Natl. Acad. Sci. U. S. A.* **109**, 10990–10995 (2012).
Rogulja & Irvine, 2005 | Rogulja, D. & Irvine, K. D. Regulation of cell proliferation by a morphogen gradient. *Cell* **123**, 449–461 (2005).
Rosenfeld et al., 2002 | Rosenfeld, N., Elowitz, M. B. & Alon, U. Negative autoregulation speeds the response times of transcription networks. *J. Mol. Biol.* **323**, 785–793 (2002).
Saiz et al., 2020 | Saiz, N. *et al.* Growth-factor-mediated coupling between lineage size and cell fate choice underlies robustness of mammalian development. *eLife* **9**, e56079 (2020).
Seuntjens et al., 2009 | Seuntjens, E. *et al.* Sip1 regulates sequential fate decisions by feedback signaling from postmitotic neurons to progenitors. *Nat. Neurosci.* **12**, 1373–1380 (2009).
Shaffer, 1975 | Shaffer, B. M. Secretion of cyclic AMP induced by cyclic AMP in the cellular slime mould *Dictyostelium discoideum*. *Nature* **255**, 549–552 (1975).
Shields et al., 2007 | Shields, J. D. *et al.* Autologous chemotaxis as a mechanism of tumor cell homing to lymphatics via interstitial flow and autocrine CCR7 signaling. *Cancer Cell* **11**, 526–538 (2007).
Strickland et al., 2024 | Strickland, E. *et al.* Self-extinguishing relay waves enable homeostatic control of human neutrophil swarming. *Dev. Cell* **59**, 2659–2671.e4 (2024).
Wang et al., 2005 | Wang, Y., Dakubo, G. D., Thurig, S., Mazerolle, C. J. & Wallace, V. A. Retinal ganglion cell-derived sonic hedgehog locally controls proliferation and the timing of RGC development in the embryonic mouse retina. *Development* **132**, 5103–5113 (2005).
Ward et al., 2006 | Ward, E. J. *et al.* Stem cells signal to the niche through the Notch pathway in the *Drosophila* ovary. *Curr. Biol.* **16**, 2352–2358 (2006).
Willecke et al., 2008 | Willecke, M., Hamaratoglu, F., Sansores-Garcia, L., Tao, C. & Halder, G. Boundaries of Dachsous cadherin activity modulate the Hippo signaling pathway to induce cell proliferation. *Proc. Natl. Acad. Sci. U. S. A.* **105**, 14897–14902 (2008).
Wolpert, 1969 | Wolpert, L. Positional information and the spatial pattern of cellular differentiation. *J. Theor. Biol.* **25**, 1–47 (1969).
