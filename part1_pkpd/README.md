# Part 1: PK-PD model with reversible binding

Part 1 links the PK model to cell killing through the full bound-drug trajectory C_B(t), and adds an
unbinding rate k_BF so that bound drug can fall after washout. It compares
**3 bound-drug inputs × 3 killing functions = 9 models**, fitted jointly to all nine Fig. 3 conditions.

| Bound-drug input | Meaning |
|---|---|
| `fixed` | C_B fixed at its irreversible plateau from the start |
| `zero` | C_B builds up over time, no unbinding (k_BF = 0) |
| `dynamic` | C_B builds up and falls after washout (k_BF fitted) |

| Killing function | Rate |
|---|---|
| `linear` | β·C_B |
| `hill1` | K_max·C_B / (K_half + C_B) |
| `hill` | K_max·C_Bⁿ / (K_halfⁿ + C_Bⁿ) |

Each model has shared parameters (k_p, killing parameters, and k_BF for `dynamic`) and one carrying
capacity θ per condition (nine θ). The best model is `dynamic_hill` (14 parameters).

## Files

| File | What it does |
|---|---|
| `run_fig3_pkpd.m` | main script: reads the data, fits all nine models, profiles k_BF, writes results |
| `fig3_pk.m` | analytic solution of the PK model (C_F, C_B) for a square drug pulse |
| `fig3_kill.m` | the three killing functions |
| `fig3_mesh.m` | time grid for integration (0.5 h steps, includes washout and observation times) |
| `fig3_population.m` | logistic cell equation with time-varying killing, solved by Gauss–Legendre quadrature |
| `fig3_platform.m` | irreversible C_B plateau used by the `fixed` input |
| `fig3_checks.m` | numerical checks against MATLAB's ode15s |
| `fig3_outputs.m` | writes the result tables (parameters, SSE, residuals, curves) as CSV |
| `make_figures.py` | all Part 1 figures, drawn from the CSV results; `fit_cb.png` and `fit_kill.png` are the curve comparisons used in the presentation |

Fixed PK constants: k_EF = 3.5×10⁻⁶, k_FE = 1.25, k_FB = 0.21 h⁻¹, V_E = 250 µL, V_I = 0.004629 µL.
Fitting: log-scale parameters, `fminsearch` with bound penalties, multiple starting points, nine θ
optimized inside the objective for each set of shared parameters. Error: SSE of
(predicted − observed) / max(observed in that condition), starting from t = 0 (184 points).

## How to run

In MATLAB (R2026b on MATLAB Online was used; base MATLAB only, no toolboxes):

```matlab
cd part1_pkpd
run_fig3_pkpd            % full mode, about 2-3 minutes
```

`run_fig3_pkpd('fig3-quick')` runs fewer starting points and is only for testing.

Outputs:
- `results/pk-pd/`: `summary.csv` (SSE of each model), `parameters.csv` (all estimates), `bounds.csv`,
  `residuals.csv`, `curves.csv`, `regrowth.csv`, `platform.csv`, k_BF profiles, starting-point records, `run.log`, `run_status.json`

Then, from the repository root:

```bash
python part1_pkpd/make_figures.py     # all Part 1 figures -> figures/pk-pd/
```

`results/pk-pd/parameters.csv` is also the input that Part 2 needs.
