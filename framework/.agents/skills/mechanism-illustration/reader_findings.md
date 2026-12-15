# Reader log for the Figure 4 cell rules

Each of the 19 cell-rule drawings in [survey_rollouts_and_mechanisms](../../../../paper/main_figures/figure4/figure4.png) was read on 28 November 2026 by a new Claude Opus 5.5 sub-agent at medium effort, acting as a general-audience biologist. The reader saw the task's rollout strip, its drawing, the symbol key and the legend. Readings were judged against the audited rules in the [folder README](../../../../paper/supplement_analyses/survey_mechanisms/README.md). Thirteen drawings passed on the first reading and six were redrawn over up to four rounds. The drawings are in [mechanism_grid.py](../../../../paper/supplement_analyses/survey_mechanisms/mechanism_grid.py).

## Drawings that were redrawn

### Noisy migration

- **First reading.** Secretion and uptake were understood. The reader found no movement and could not explain migration. Two ligands appeared to share one role, and gold cue arrows from the source looked like ligand D.
- **Change.** The panel became spatial. B and D curves fall away from the source. A cell under the high end is labelled "Cue strong" and secretes. A cell under the low end is labelled "Cue weak" and takes up. Both move toward the source, with "Move" and "Up B, D" on the far cell. The caption became "Cells build B, D gradients and climb them".
- **Later rounds.** "Uptake" was read as either absorbing or sensing, so it became "Take up". The third reader stated the mechanism and guessed that uptake steepens the gradient.
- **Evidence check.** Uptake is drawn at weak source evidence, as the registered policy and the reconstruction report state. An earlier draft had described endocytosis for down-gradient motion.

### Rod growth

- **First reading.** The reader could not say why a rod forms, who is "exposed", or what "Flat A field" means. Colored A and B arrows were read as activation.
- **Change.** A row of cells sits in an A halo and is labelled "Flat A: spared". One cell perched on the row is labelled "Steep A" and has the Die arrow. "D builds up" activates that arrow. The gradient rule moved to two small cells, one per fate, under the heading "A and B gradients".
- **Later rounds.** The gradient arrows were still read as activation, so they became wedges that widen toward higher concentration, with a legend sentence. A "B" letter that floated between the two cells moved to the wide end of its wedge. The third reader stated both parts: D permits pruning of exposed cells, and a cell divides when B rises along A and dies when it turns away.
- **Evidence check.** The gradient rule stayed because the neural policy was tested for it (death and division rates split by gradient orientation in every world).

### Immune surveillance

- **First reading.** "Effector" was read as the cell's name. The caption "Targets trigger pursuit and effector" then looked cut off, and the surface effector was lost. The stalk glyph was not in the key.
- **Change.** The cell is labelled "Sentinel" and the stalks "Surface effector". The caption became "Targets arm sentinels; healthy cells disarm". The key gained the stalk.
- **Second reading.** Correct on arming, disarming, pursuit and division.

### Axis selection

- **First reading.** The secretion arrow ended between A and C, so the product was uncertain. D was drawn above the neighbor and read as the neighbor's product. A black arrow from the neighbor into the cell had no clear meaning. "Gates" suggested a required permission.
- **Change.** One horizontal "Secrete A, C" arrow takes all four inputs on its shaft: A activates, C inhibits, D activates, and a contact arrow starts at the neighbor's stalk. D is labelled "D from all cells builds up". The caption ends "D amplifies".
- **Later rounds.** Halo size did not convey range, so the pools are labelled "A, local" and "C, broad". The third reader described short-range activation with long-range inhibition, D as a timer and contact relay.

### Organizer election

- **First reading.** The D producer was inferred from the curve. "Claim" had no arrow or end state. The trigger for withdrawal was unknown.
- **Change.** The organizer has a "Secrete" arrow to a D pool under the peak. A second organizer sits under the steep flank, joined to the curve by a dotted guide, and a gold arrow from the flank activates "Withdraw". "Claim" is a grey-to-mauve arrow with a D bar. The caption names newcomers.
- **Later rounds.** A regulator that started at a text label became one that starts at the flank. The tail of the curve was raised to show D across the niche. Both later readers stated the rule.
- **Still open.** Both later readers found it odd that the bar on "Claim" hangs from the low tail. The policy does block claims at low D, so the bar stayed.

### Scale-dependent gradient

- **First reading.** The feedback rule was read correctly. The reader could not link it to the rollout, and two regulator ends sat too far from their shafts.
- **Change.** The words "Self-amplifies" and "Self-limits" gave way to an inset: a wall, a row of cells, a falling A curve and a dashed growth arrow under "Growing tissue". The caption became "Tissue-made D drives A; local A caps it". The inhibition bar moved closer to its shaft.
- **Later rounds.** Readers understood the outcome and asked what anchors the gradient at the wall. At the user's request the first cell of the inset is a mauve "Source" cell. The fourth reader then read the gradient as falling with distance from the source.
- **Evidence check.** The source cells come from the registered description. No intervention has tested their role, and the README says so. What the source secretes and how the profile scales are not drawn.

## Drawings that passed

| Task | Reading | Residual confusion | Change |
| --- | --- | --- | --- |
| Cued aggregation | Correct | "Up C, D" could mean upregulation. The cue has no symbol | None |
| Group sizing | Correct | The grey inhibition bar has no visible source. C and D share a role | None |
| Partner sorting | Correct | Nothing shows why the two clusters stay apart | None |
| Core–shell assembly | Correct on attraction and repulsion | Producers of C and D were guessed. "Drift" was read as random motility | None |
| Spot spacing | Correct | Stalk missing from the key | Key |
| Positional domains | Correct on selection and self-sustaining release | The "Rising C" arrow. Band order against rollout colors | None |
| Scale-invariant morphogen | Correct | "Secrete" beside the D bar was first read as "secrete D" | None |
| Stem proportioning | Correct | Secretion arrows carry no verb | None |
| Population control | Correct | Grey daughters suggested a second cell type | Daughters cyan |
| Developmental zonation | Correct | The D producer was guessed | None |
| Synchronized oscillation | Correct | The arrow from the cell to D has no verb | None |
| Traveling waves | Correct | "D slope" could mean level | Ramp glyph |
| Signal relay | Correct | The exported ligand was not named | "Export A" |

## Halo rule, 29 November 2026

Halos had been drawn around producing cells in some panels, around pools in others, and with opacities from .28 to .42 that carried no meaning. The rule in the [skill](SKILL.md#tokens-halos-and-curves) now decides each case. Two panels changed.

- **Partner sorting.** Each type moves along its own attractant, so both pools gained a halo. A new reader gave the same correct reading and took the shading as the ligand's reach.
- **Signal relay.** The side that A arrives from decides the response, so both A pools gained a local halo. The reader noted that the pools floated with no producer. The upstream and downstream cells now have export arrows to their pools.

Every other halo kept its place. Opacity now follows from the radius, and the legend gained a sentence on shading.

## Raised by readers of every task

- Cell and ligand colors differ between the rollouts and the drawings. The legend now states this.
- The rollout glow is not labelled by ligand.
- The legend mentions curves and dashed arrows that many panels do not use. Readers noted the absence without being misled.

## Second pass after the symbolic policies were revised (2026-11-29)

Eleven cell rules were redrawn so that each shows only interactions that both the revised symbolic policy and the neural policy show. New readers read nine as intended at once.

| Task | What the reader got wrong | Change |
| --- | --- | --- |
| Axis selection | The bar from the inactive neighbor "ends in empty space", so the reader could not say what the contact inhibits | The bar now curves to meet the secretion arrow square on, 3 pt from the shaft. Read correctly by a new reader |
| Organizer election | With one Withdraw arrow carrying both regulators, the reader took the neighbor's ligand to protect the newcomer | The incumbent is drawn a second time between two neighbors whose stalks touch it, with the words "Neighbor ligand holds incumbent", and the two organizers under the D curve are labeled Incumbent and Newcomer. Read correctly |
| Core–shell assembly | "Own A off level" beside a two-headed dashed arrow was read as random drift, then as back-and-forth motion | "Own A at set level" now carries an A-colored bar onto the dashed Drift arrow. Read as own A stopping drift. The reader still took the drift for the motility of single cells, not a drift of the whole shell |
| Group sizing | The grey inhibition bar seemed to start at the D pool | The bar now starts at the words "High C, D". Read correctly |

Lessons added to the rules above: a regulator must visibly reach the shaft it regulates, and when two cells of one type differ only in history (incumbent and newcomer), draw and label both, and attach each regulator to the cell it concerns. Open after this pass: who makes D in developmental zonation and rod growth, and whether cells of every band take up the other ligands in positional domains (the drawing shows one band's cell).
