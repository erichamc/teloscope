# Axis selection

This independently executable Teloscope capsule asks a dense, immotile disk of
37 identical cells to establish and maintain one secA signaling axis without a
directional cue. The source config is
`configs/axis_selection_basic_environment.yaml`;
the installed choice is
`experiment=teloscope/axis_selection`.

The production runner profile is `launches/training_overrides.txt`. It is
packaging only: preparing or validating it does not launch training.
