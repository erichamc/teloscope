# Stem proportioning

One to five stem cells begin at uniformly random positions in a periodic 2-D
world. A stem cell learns whether to divide, whether to die, and whether its
daughter is SC, A, or B. Terminal A and B cells cannot divide and independently
die with probability 0.01 per cell per step. A and B are passive,
non-trainable terminal types; only SC has a learned policy. The global
objective is to reach and maintain exactly 48 A and 48 B cells without using
absolute position.

The editable environment is
`configs/stem_proportioning_basic_environment.yaml`;
the dev training parent is `configs/stem_proportioning_p100_runner.yaml`; and the
installed Hydra choice is
`experiment=teloscope/stem_proportioning`.
