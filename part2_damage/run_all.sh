#!/usr/bin/env bash
# Run the whole Part 2 analysis in order. Total time: roughly 30-45 minutes on a laptop.
# Before running: put Part 1's parameters.csv in results/pk-pd/ (see README.md).
set -e
cd "$(dirname "$0")"

python3 01_baseline_variants.py            # ~15-20 min: start point and θ handling; nine-θ reference
python3 02_qss_test.py                     # ~2 min:  quasi-steady-state test
python3 03_equivalence.py                  # seconds: drug unbinding vs damage repair
python3 04_damage_models.py --models B0,U1,U2,S1,C1   # ~20 min: damage models with one θ
python3 05_sensitivity.py                  # ~1 min:  U2 parameter sensitivity
python3 06_make_figures.py                 # ~1 min:  all figures

# Optional robustness checks (θ not fixed at the control value):
# python3 04_damage_models.py --models B0,U2,C1,S1 --theta shared
# python3 04_damage_models.py --models U2,C1 --theta per_experiment
