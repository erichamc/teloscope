# Developmental zonation

A fixed stromal strip and an adjacent variable-size SC1 founder population
develop a terminal A/B tissue with a left-to-right fate-composition pattern.
The three x regions target 6A/24B, 15A/15B, and 24A/6B respectively.
The reward also penalizes residual SC1/SC2 cells and any developmental cell
with more than six physical contacts; the fixed S strip is not itself a
crowding target.

The editable environment is
`configs/developmental_zonation_basic_environment.yaml`. The
common dev training parent is `configs/developmental_zonation_runner.yaml`. The
installed Hydra choice is
`experiment=teloscope/developmental_zonation`.
The terminal-only training variant uses
`configs/developmental_zonation_terminal_environment.yaml`.

This is a mechanically validated dev baseline. Training launches are tracked
as disposable variants; no assessment, canonical lock, or durable rerun
guarantee is implied.
