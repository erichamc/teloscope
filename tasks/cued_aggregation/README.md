# Cued aggregation

This independently executable Teloscope capsule implements Cued aggregation:
learned aggregation when an environmental cue favors collective living and
learned dispersal when it does not.

The scientific contract, success gates, mechanism boundary, robustness split,
and reward equations are in `task_spec.md`. The source baseline is
`configs/cued_aggregation_basic_environment.yaml`; the installed
Hydra choice is `experiment=teloscope/cued_aggregation`.

The baseline has no passive adhesion and no production constraint. Cohesion is
therefore a learned velocity behavior. Canonical training must set the ordinary
policy caps `policy.params.rate_cap=1.0`,
`policy.params.production_cap=1.0`, and
`policy.params.secreted_release_cap=1.0`.

The complete single-seed production profile is
`launches/training_overrides.txt`; packaging it does not launch training.
