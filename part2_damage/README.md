# Part 2: DNA damage memory

Part 1 fits the Fig. 3 data well, but only with a separate carrying capacity θ for each of the nine
treatment conditions. Part 2 asks whether **one shared θ plus drug-induced DNA damage** can explain
why treated populations level off at different cell counts.

## Main idea

Part 1's killing depends on the drug bound **right now**, C_B(t), which falls after washout.
We add the **cumulative bound drug** U(t), the total amount of drug that has ever bound to the cells:

```
dU/dt = k_FB · C_F        (only increases; represents damage that is not repaired)
dN/dt = k_p·N·(1 − N/θ) − f(C_B)·N − g(U)·N
```

f(C_B) is Part 1's direct killing (Hill function). g(U) is a persistent death rate from accumulated damage.
With persistent killing, the long-term plateau becomes θ·(1 − g/k_p), so different damage histories can
produce different plateaus with the same θ.

## Shared set-up

| Choice | Value | Reason |
|---|---|---|
| Data | 184 digitized points from Fig. 3 (`data/observations.csv`) | Part 1 data set |
| Start of fit | first post-dose image (~24 h); PK still runs from t = 0 | as in the paper (Supplement p. 3); untreated control also stalls on day 1 (Fig. S3) |
| Scored points | 175 (all t > 0) | the nine t = 0 points are excluded |
| θ | fixed at 3.81 × 10⁴ for all nine conditions | untreated-control value from the paper (p. 7) |
| k_p | fitted in every model | consistent with Part 1 |
| PK constants | k_EF = 3.5e-6, k_FE = 1.25, k_FB = 0.21 h⁻¹, V_E = 250 µL, V_I = 0.004629 µL | from Part 1 |
| Error | SSE of (predicted − observed) / max(observed in that condition) | same definition as Part 1 |
| Model comparison | pseudo-AICc = m·ln(SSE/m) + 2q + 2q(q+1)/(m − q − 1), m = 175 | penalizes extra parameters |

## Models

| Code | Name | Damage term | Fitted parameters |
|---|---|---|---|
| B0 | No damage | none | k_p, K_max, K_half, n, k_BF (5) |
| U1 | Linear irreversible damage | g(U) = g·U | + g (6) |
| U2 | Threshold irreversible damage | g(U) = G_max·Uᵐ/(K_Uᵐ + Uᵐ) | + G_max, K_U, m (8) |
| C1 | Damage-reduced carrying capacity | θ_eff = θ·(1 − φ·Uᵐ/(K_Uᵐ + Uᵐ)) | + φ, K_U, m (8) |
| S1 | Space-occupying arrested cells | damaged cells stop dividing, occupy space, die slowly | + s, w, d (8) |

Reference: Part 1's structure with nine free θ, refitted with the same start point and points (14 parameters).

## Scripts (run in this order)

| Script | What it does | Output |
|---|---|---|
| `core.py` | shared code: paths, data, model equations, simulator, SSE and AICc | (imported by the others) |
| `01_baseline_variants.py` | effect of the start point and of θ handling on Part 1's model; nine-θ reference (`P-free`) | `baseline_variants.json` |
| `02_qss_test.py` | tests the quasi-steady-state simplification (C_B = α·C_E) | `qss_test.json`, `qss_vs_dynamic.png` |
| `03_equivalence.py` | shows drug unbinding and damage repair give the same fit | `equivalence.json` |
| `04_damage_models.py` | fits B0, U1, U2, C1, S1 with one θ | `damage_<model>.json` |
| `05_sensitivity.py` | changes each U2 parameter by ±10% and records the SSE increase | `sensitivity_U2.json` |
| `06_make_figures.py` | makes all figures from the saved results | `figures/dna-damage/*.png` |
| `run_all.sh` | runs everything in order | |

Results go to `results/dna-damage/`, figures to `figures/dna-damage/`.

## How to run

1. Install the requirements: `pip install -r requirements.txt` (from the repository root).
2. Run Part 1 first (`part1_pkpd/run_fig3_pkpd.m` in MATLAB). It writes `results/pk-pd/parameters.csv`,
   which scripts 01–03 and the θ bar chart need (rows with `model == "dynamic_hill"`).
3. From the repository root, run `bash part2_damage/run_all.sh`, or run the scripts one by one.

Every fitting script has a `--quick` option that runs a tiny fit to check the code works; quick results are not meaningful.
`04_damage_models.py` can fit models separately (`--models U2`) so they can run in parallel, and has
`--theta shared` / `--theta per_experiment` for the robustness checks.

## Fitting details

- Parameters are optimized on a log scale with bounds, using `scipy.optimize.least_squares`.
- Multiple starting points: the default guess plus random perturbations (fixed random seed, so results are reproducible).
- ODEs are solved with `scipy.integrate.solve_ivp` (LSODA), integrating piecewise at washout and at the reset point.

## Notes and limitations

- The data are digitized means; replicate-level variance is not available, so all points are weighted equally.
- In U2 the threshold steepness m reaches its upper bound (10), so the damage term behaves like a switch.
- Model comparison uses training-set fit only; there is no independent validation yet.
- The sensitivity analysis is local (one parameter at a time, others not refitted).
