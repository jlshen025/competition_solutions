# COMPLIANCE_GATES -- the run that materialised this bundle (e714, eq9_top3)

The bundle's own entry point (`run_package.py`, full tier, source tree unreachable) on the 10,000 public maps used as INFERENCE INPUT ONLY, compared with the candidate's arithmetic from cached features:

| check | result |
|---|---|
| scores vs arithmetic (max abs diff / range) | 4.390e-18 |
| top-K set swaps at K = 2900/3048/3312/3800 | 0/0/0/0 |
| hull flags vs the hinge-half gate (set differences) | 0 (0 flagged) |
| control: the other hinge's arm at K = 3048 (must differ) | 26 swaps |
| msma / act / stein legs vs the previous lineage's legs (max abs diff) | 0.000e+00 / 0.000e+00 / 0.000e+00 |
| run seconds (one L40S, incl. build) | 8124.0 |
| gate_ok | True |
