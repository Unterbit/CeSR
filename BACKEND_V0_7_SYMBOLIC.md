# ParetoSignal v0.7: equations, PySR and oscillation

This release adds a real end-to-end PySR/Julia verification path, a fitted damped-sinusoid model family, and equation exports even when an ML model wins. It retains the v0.6 AutoML, PCA, signal representations and classifier support. Read `BACKEND_V0_6_README.md` for data formats and general use. This is research software; search cannot guarantee a globally optimal model or guarantee future/clinical accuracy.

## Install and verify on Windows

1. Extract the ZIP, run `install_windows.bat`, and allow first-time Julia installation, package downloads and compilation. An active connection may be required. The first run can take several minutes; PySR's search timeout does not cover package setup or compilation.
2. Run `TEST_PYSR_WINDOWS.bat`. It executes **real PySR search** on a quadratic dataset, exports the resulting equation and model, and checks that the saved model reproduces the selected predictor. Read `reports/pysr_verify/verification.json`; a failure is shown in the terminal. It may return a valid but approximate equation: the goal of this check is integration, not guaranteed exact discovery.
3. Run `launch_windows.bat`. In the dashboard, select a **regression** dataset, choose `pysr`, and optionally choose `oscillator`, `adaptive` and `sklearn`. `pysr` is open-ended symbolic regression over the configured operators. `oscillator` is a **predefined** damped-sinusoid family with fitted parameters, not a PySR-discovered equation. Include it only when this structure is a plausible candidate. For other patterns it may not be appropriate.

To check in a terminal: `.venv\Scripts\python.exe scripts\verify_pysr.py --seconds 30 --iterations 20`. An installed Python package alone does not prove Julia can run.

## Example: forecasting the damped oscillator

The included benchmark contains unsorted times. A random split checks interpolation, whereas extrapolation requires sorting by time first. In PowerShell:

```powershell
.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('benchmarks/damped_oscillator.csv'); d.sort_values('t').to_csv('benchmarks/damped_sorted.csv',index=False)"
.venv\Scripts\python.exe -m paretosignal.workbench_cli run `
  --data benchmarks\damped_sorted.csv --features t --target target --truth ground_truth_target `
  --views raw --backends pysr,oscillator,adaptive,sklearn --split-strategy chronological `
  --pysr-iterations 150 --pysr-timeout-seconds 60 --adaptive-trials 35 `
  --selection-policy best_accuracy --strict-backends --out reports\damped_demo
```

`ground_truth_target` is synthetic-only diagnostic information, excluded from features, fitting, optimization and selection. Never use it as a feature. With real data omit `--truth` and use an appropriate grouped or time split. Use an embargo and subject separation appropriate to the source data; windows from the same patient/recording can leak across partitions.

## Search, comparison and exports

The oscillator form is `A * exp(-decay*(x-origin)) * sin(omega*(x-origin)+phase) + offset`. Its initial frequencies are estimated from the **training** points with a Lomb–Scargle periodogram, then several bounded nonlinear least-squares fits are compared on training loss. Its explicit frequency search spans 0.02 to 10 cycles over the training interval and has bounded damping; signals outside these assumptions may require a different model. The best template fit becomes one candidate, compared with PySR and ML on the same validation split. The exact generating equation is never provided to the learner.

PySR discovers expressions using `+`, `-`, `*`, `/`, `sin`, `cos`, and `exp`. Its finite, stochastic search need not find the true equation, even if the correct operators are available. It returns a set of expressions; ParetoSignal compares them on validation and turns them into NumPy/SymPy predictors. The adapter checks the standalone expression against PySR's own predictions on training rows. Extra structure, operators, feature units or a longer budget may change results.

`candidate_comparison.csv` lists candidates and validation errors, measured cost and formula where available. `best_pysr_equation.txt`, `best_oscillator_equation.txt`, and `best_symbolic_equation.txt` plus corresponding `_model.joblib` and `_metadata.json` files are produced when those engines return candidates. The separate `best_equation` files are the lowest-validation-error equation across equation families, even when an ML model wins. These are **not separately evaluated on test**. `selected_model.joblib` is the overall recommendation or diagnostic fallback. `summary.json` gives its held-out test result, input ranges, and fraction of test rows outside the training range. A model can be serialized even if it fails requested requirements; check `selection_status` and the metadata `feasible` field. `x0`, `x1`, etc. in formulas mean columns *after* the specified feature view, in order; raw view corresponds to `feature_columns.json`. In generated C, `X` must contain the transformed features, not necessarily the original signal window. Load only trusted joblib files.

The UI and reports flag equations with variable denominators, exponentials, or logarithms as potentially unstable or undefined. These are structural warnings, not proofs of failure and not guarantees that other equations are safe. A good in-range validation score does not ensure extrapolation, physical consistency, or identifiable parameters. The package does not infer physical units, impose conservation laws, or find guaranteed globally optimal equations. Training/search times vary by engine and initialization; model comparisons are not necessarily equal-budget. For final claims, use an independent dataset not repeatedly consulted during development.

PySR docs: https://ai.damtp.cam.ac.uk/pysr/api
