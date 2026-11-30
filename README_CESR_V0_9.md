# CeSR v0.9 — model rankings and missing-data handling

CeSR means **Computationally Efficient Signal Regression**. It is a research workbench for fitting and comparing predictive models and equations. Begin with this file for v0.9 and `README_CESR.md` for the full v0.8 workflow; earlier reports describe older releases. Search cannot guarantee a globally optimal model or clinical performance.

## Start on Windows

1. Extract the ZIP into a new folder and run `install_windows.bat`. Full installation includes PySR/Julia, wavelets, WFDB and DTW; first-time Julia setup can take several minutes.
2. Run `TEST_CESR_WINDOWS.bat` and `TEST_CESR_V09_WINDOWS.bat`. Run `TEST_PYSR_WINDOWS.bat` to test symbolic regression. Then run `launch_windows.bat` to open the interface.
3. To use the new missing-value support on tabular data, choose **tabular** and enable **Fill missing tabular values with training-fold medians**. Use the existing classification, regression, grouping and validation controls to define the task.

## What the new rankings do

Your `rank_metrics.py` and its original README are included unchanged at the project root. After a CeSR run, `separate_candidate_rankings.csv` and the dashboard's **Separate validation, latency and size rankings** list the actual candidates separately by:

- Validation error, lower first: RMSE for regression or 1 minus the requested classification objective. It is not an accuracy percentage for regression.
- Measured batched prediction time in milliseconds per row, including preprocessing. This is not the same as single-row latency and depends on the machine and batch size.
- Serialized size of the complete fitted pipeline in KiB, using CeSR's existing joblib measurement. It is not computational complexity, operation count, or peak RAM.

The ranking uses the supplied `rank_metrics` ordering function with the same candidates and measured values. Each criterion excludes only candidates missing that measurement; ties retain candidate order. Candidate IDs distinguish models with identical names. Feasibility and selection status are shown, but infeasible candidates remain visible for diagnosis. The rankings do **not** pick a combined winner and do not access final test scores. Selection remains a separate validation-based decision with the requirements and policy you chose. A small synthetic missing-data example is in `examples/v09_missing_demo`; its requested target was not met, so the saved model is a diagnostic reference. The standalone `model_size_bytes` helper in the original module uses pickle; its byte counts should not be mixed with CeSR's joblib KiB measurements.

## Numeric tabular data with missing values

Use `--impute-missing` only with `--input-kind tabular`:

```powershell
.venv\Scripts\python.exe cesr.py goal `
  --goal "classifier with 95% sensitivity and 90% specificity" `
  --data patients.csv --target diagnosis --positive-label cancer `
  --groups patient_id --input-kind tabular --impute-missing --out reports\patients
```

Blank numeric values are replaced by each feature's median fitted on the applicable **training fold** during adaptive cross-validation; each finalized candidate learns medians from its training partition. The values are saved inside the fitted joblib pipeline and applied to new rows. An entirely missing training column fails rather than inventing a median. Infinities and missing targets are rejected. Waveform gaps are not filled this way; signal windows still need an appropriate signal-specific preprocessing strategy. The oscillator template and DTW are skipped when this option is enabled. FLAML is skipped if it would need to learn imputation using data from its own internal holdout; other available backends still run unless strict backend mode is enabled. The report includes the fraction of test rows containing missing values, and range comparisons use observed values only.

If a symbolic equation is selected, its variables refer to the features **after imputation**. The standalone text or C equation does not itself perform median imputation; use the serialized prediction pipeline or reproduce the training medians before evaluating the equation. Predictions from untrusted joblib/pickle files must never be loaded.

## Scope

The natural-language adapter recognizes limited task and metric phrases rather than arbitrary instructions. Categorical and free-text feature processing, general missing-signal reconstruction, multiclass symbolic classification, patient-level aggregation of window predictions, and globally optimal or hard-budget search are not yet implemented. Adaptive tuning uses training-only folds followed by one external validation split and one held-out test; this is not an outer nested-CV estimate. Check feasibility, test uncertainty and data provenance before trusting any result. See `VALIDATION_CESR_V0_9.md` for tested behavior and `README_CESR.md` for signal manifests, leakage precautions and full output explanations.
