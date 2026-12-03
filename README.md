# Doxorubicin PK-PD model with DNA damage memory

BME 574 final project. We reconstruct and extend the PK-PD model of doxorubicin response in
SUM-149PT breast cancer cells from McKenna et al., *Scientific Reports* 7, 5725 (2017)
([doi:10.1038/s41598-017-05902-z](https://doi.org/10.1038/s41598-017-05902-z)), using the nine treatment
conditions of their Fig. 3 (three doses × three exposure times).

## Project parts

**Part 1 – PK-PD model (`part1_pkpd/`).** Adds reversible binding (unbinding rate k_BF) so bound drug
C_B(t) can fall after washout, and drives cell killing with the full C_B(t) trajectory. Compares three
bound-drug inputs × three killing functions; the best model uses dynamic C_B(t) with a Hill function and
one carrying capacity θ per condition.

**Part 2 – DNA damage memory (`part2_damage/`).** Tests whether one shared θ plus a persistent damage term
driven by cumulative drug binding U(t) can replace the nine condition-specific θ values.
See [`part2_damage/README.md`](part2_damage/README.md).

## Repository layout

```
data/                    observations.csv: 184 data points digitized from Fig. 3
part1_pkpd/              Part 1 code (MATLAB)
part2_damage/            Part 2 code (Python)
results/pk-pd/           Part 1 results (parameters.csv is needed by Part 2)
results/dna-damage/      Part 2 results (JSON)
figures/pk-pd/           Part 1 figures
figures/dna-damage/      Part 2 figures
```

## Data

`data/observations.csv` has one row per observation: `panel` (a–i), `dose_nM`, `wash_h` (exposure time),
`time_h` (time since dosing), `cells`, plus the pixel coordinates and method used for digitizing.
The values are read from the published figure, not raw counts; each point in the paper is the mean of six replicates.

| Dose | 6 h | 12 h | 24 h |
|---|---|---|---|
| 19.5 nM | a | b | c |
| 156 nM | d | e | f |
| 1250 nM | g | h | i |

## Main results

All SSE values use the same error definition: the sum of squared (predicted − observed) / max(observed) in each condition.

**Part 1** (184 points, fit from t = 0, nine θ):

| Bound-drug input | Linear | Hill, n = 1 | Hill, fitted n |
|---|---|---|---|
| Fixed plateau | 8.688 | 3.657 | 3.647 |
| Dynamic, k_BF = 0 | 8.894 | 4.023 | 3.930 |
| Dynamic, fitted k_BF | 6.375 | 1.285 | **0.630** |

Bound drug that falls after washout (fitted k_BF ≈ 0.007 h⁻¹) is what lets the model reproduce the
delayed regrowth in the high-dose conditions.

**Part 2** (175 points, fit from the first post-dose image, one shared θ = 3.81 × 10⁴):

| Model | Parameters | SSE | ΔAICc vs. B0 |
|---|---|---|---|
| B0, no damage | 5 | 2.327 | 0 |
| U1, linear damage | 6 | 2.321 | +1.7 |
| S1, arrested cells | 8 | 1.949 | −24.5 |
| C1, damage-reduced θ | 8 | 1.643 | −54.4 |
| **U2, threshold damage** | 8 | **1.348** | **−89.0** |
| Reference: nine free θ | 14 | 0.501 | |

- The quasi-steady-state simplification C_B = α·C_E fits poorly (SSE 6.07 vs. 0.630), because bound drug
  changes on a ~140 h timescale.
- Drug unbinding and first-order damage repair give the same fit (0.629771 vs. 0.629783), so the cell
  counts alone cannot tell these two mechanisms apart.
- With one shared θ, threshold damage (U2) explains about half of the gap between no damage and nine free θ.
  The nine-θ model still fits best, so damage memory is a partial explanation of the different plateaus.

## Running

1. **Part 1 (MATLAB, about 2–3 minutes):**
   ```matlab
   cd part1_pkpd
   run_fig3_pkpd
   ```
   Writes result tables (CSV) to `results/pk-pd/`. MATLAB makes no figures.

2. **Part 1 figures (Python, under a minute)**, from the repository root:
   ```bash
   pip install -r requirements.txt
   python part1_pkpd/make_figures.py
   ```
   Writes figures to `figures/pk-pd/`.

3. **Part 2 (Python, about 30–45 minutes)**, from the repository root:
   ```bash
   bash part2_damage/run_all.sh
   ```
   Writes results to `results/dna-damage/` and figures to `figures/dna-damage/`.

Part 2 needs `results/pk-pd/parameters.csv` from step 1. See the README in each part's folder for details.
