# ParetoSignal backend update (v0.6)

This release builds on v0.5 and retains its UI, workbench and benchmarks. It is research software, not a diagnostic device. A performance target is a requirement to check on data, not a guarantee or evidence of clinical safety.

## Start on Windows

Unzip this package. Run `install_windows.bat`, then `launch_windows.bat`. For Python use, install with `python -m pip install -e .`; optional full engines use `python -m pip install -e ".[full]"`. PySR additionally needs a working Julia installation and may need network access for first-time setup. DTW needs tslearn, and wavelets need PyWavelets. Backend skip reasons are recorded in the report. To prevent silent skips, use `--strict-backends` with `workbench_cli`.

In the UI, choose your labeled CSV and its target and feature columns. For repeated patients or subjects select the patient ID as the group; for time-dependent cases sort by time and use the chronological split. Choose `tabular` for ordinary measurements and `signal_window` only when each row consists of samples in time order. Select adaptive and symbolic engines. Enter a minimum accuracy of `0.95` for a 95% validation target. Balanced accuracy is a separate optional constraint. The system reports the single selected model's independent test metrics too.

## Goal-driven command

From the project folder in PowerShell:

```powershell
.venv\Scripts\python.exe -m paretosignal.goal_cli `
  --goal "I need a 95% accurate classifier for breast cancer vs non-breast cancer" `
  --data patients.csv --target diagnosis --features feature1,feature2,feature3 `
  --groups patient_id --input-kind tabular --out reports\breast_example
```

This is a **limited parser**: it recognizes a classification or regression task, a percentage immediately followed by “accurate” or “accuracy”, or a numeric RMSE target. It cannot translate arbitrary language, infer the target column, collect a dataset, determine the positive class, or interpret unimplemented constraints. Verify `interpreted_goal.json`; use `python -m paretosignal.workbench_cli run --help` for explicit controls. If data are already one row per independent subject omit `--groups`. In a waveform CSV, `--features` must list sample columns in temporal order, and `--input-kind signal_window` tests raw, statistical, FFT and, when installed, wavelet representations; for classification the goal command also attempts DTW. Signal sampling rates, windowing, artifact rejection and channel layout must be prepared correctly upstream. Split by patient/recording before or while creating windows: an embargo in rows cannot establish that overlapping patient windows are independent.

## What is searched

- Optuna tests model families, hyperparameters, and no PCA versus 90% or 99% variance PCA. PCA and scaling are fit inside each training fold. Budgets are per view; timeouts are best effort between model fits, not a hard stop. Exported trials list actual completions.
- The built-in `symbolic` backend searches a finite grid of degree 1–3 sparse polynomial formulas for regression, or score equations with a zero threshold for binary classification. It is not unrestricted symbolic regression. Its feature limit is shared with the PySR maximum and defaults to 8; larger sets are skipped explicitly. Degree and penalty selection use only the inner training split.
- PySR separately discovers general regression equations; classification is not currently implemented by this backend. It is optional and can be added with `--backends adaptive,symbolic,sklearn,pysr`. Do not represent a polynomial search as PySR. The formula is expressed in transformed-feature coordinates, with input column order in `feature_columns.json`; use the serialized pipeline to apply the feature transform.
- FLAML remains an independent optional AutoML backend. It is skipped for grouped and chronological runs because its internal split is not configured to respect those boundaries. DTW is an optional time-series nearest-neighbor classifier; it is a model method rather than a generic feature extractor and can be slow.

## Interpret the output

`reports/<run>/seed_42/summary.json` contains validation requirements, selected model, test metrics, search/skip status and whether the test accuracy reached the requested threshold. `candidate_comparison.csv` lists validation results and feasibility. `adaptive_tuning_trials.csv` lists actual Optuna iterations and parameters. `selected_model.joblib` contains the trained preprocessing and estimator, not just hyperparameters. Predict new rows with `python -m paretosignal.predict_selected --model reports/<run>/seed_42/selected_model.joblib --data new.csv --out predictions.csv`. Only load trusted joblib files. `selected_symbolic_equation.txt` is created when the selected model is symbolic or PySR; transformed inputs are not automatically expanded into original-signal expressions.

`NO_FEASIBLE_MODEL` means the exported model is a diagnostic reference and did not satisfy all validation requirements. A passing validation requirement and even a passing test score do not guarantee future performance. The test is one held-out split, not external clinical validation. Classification selection minimizes validation error based on balanced accuracy among feasible models. The ordinary accuracy constraint is applied separately. Reports include accuracy, balanced accuracy and macro averages, but no positive-class sensitivity/specificity requirement, confidence intervals or calibration.

The current data input is finite numeric, fixed-width rows. It does not automatically obtain labeled data, clean missing values, preprocess raw multichannel recordings, conduct nested cross-validation, enforce hard runtime limits, handle arbitrary natural-language requirements, or yield validated diagnosis/treatment recommendations. Do not repeatedly adjust a search using the test results and still call that test untouched; use new independent data for final evaluation.
