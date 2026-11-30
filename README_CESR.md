# CeSR — Computationally Efficient Signal Regression

CeSR v0.8 is a research workbench for comparing fitted equations, AutoML models and signal representations. It keeps the existing Python package name `paretosignal` for compatibility. This is not a clinical device and cannot guarantee the globally optimal model or that a target will be met.

## Windows: first use

1. Extract the ZIP and run `install_windows.bat`. The full install includes Optuna, PySR/Julia, wavelets, DTW and WFDB. Initial Julia setup may take several minutes and needs network access. Run `install_core_windows.bat` for a smaller install without optional engines.
2. Run `TEST_CESR_WINDOWS.bat` for a public breast-tumor classification software demonstration. Read the final results even if the program exits successfully: a model may not meet the requested thresholds on validation or test.
3. Run `TEST_PYSR_WINDOWS.bat` for a real PySR/Julia symbolic search check. Run `launch_windows.bat` to start the dashboard.

For terminal commands below, use `.venv\Scripts\python.exe` on Windows. The examples assume you are inside the extracted project folder.

## From a table and a goal

```powershell
.venv\Scripts\python.exe cesr.py goal `
  --goal "classifier with 95% sensitivity and 90% specificity" `
  --data patients.csv --target diagnosis --positive-label cancer `
  --groups patient_id --input-kind tabular --out reports\patients
```

CSV must contain labels. `--positive-label` identifies the class whose sensitivity is measured; use the exact label from the file. If each row is already an independent patient, omit `--groups`; if patients contribute multiple rows, `--groups` must identify patients, not visits or windows. You may provide `--features col1,col2` in the desired order. Otherwise CeSR proposes numeric columns, excludes obvious IDs and target-related names, and stops on text/categorical data or a predictor that is an exact target copy. It cannot detect all forms of leakage or infer an unseen subject ID. Check `interpreted_goal.json` and `dataset_profile.json` before trusting the run.

The goal parser is deliberately limited: it recognizes classifier/classification or regression; percentage accuracy, sensitivity and specificity; and numeric RMSE. It is not an LLM and cannot interpret arbitrary instructions, costs, and contexts. Unsupported requirements need explicit workbench settings or further development. Missing, nonfinite, categorical and free-text input predictors still need preparation. Numeric column names containing commas cannot be specified in the comma-separated feature interface. Existing user-provided columns may encode the target indirectly, so data provenance must be checked.

## Raw recordings to labeled windows

The included `extras/biosignal_analyzer/` is the supplied signal-processing package, retained with its README and sample PTB-XL record. CeSR uses similar causal filtering and spectral-feature ideas; it does not infer a diagnosis from that sample.

Inspect the single included ECG without generating labels:

```powershell
.venv\Scripts\python.exe cesr.py inspect-signal --data extras\biosignal_analyzer\ptbxl_sample.hea --channel II
```

For training, create a manifest CSV with `file,group,target`. `file` is a path relative to the manifest, `group` is the independent patient/subject identifier shared by *all* their recordings, and `target` is a known label for the whole recording. Example:

```csv
file,group,target
patient1_visit1.csv,patient1,0
patient1_visit2.csv,patient1,0
patient2_visit1.csv,patient2,1
```

Then prepare windows and optionally search:

```powershell
.venv\Scripts\python.exe cesr.py recordings --manifest manifest.csv `
  --channel signal --fs 100 --time-column time --window 2 --overlap 0.5 `
  --goal "90% accurate classifier" --out reports\recordings
```

For a WFDB `.hea`/`.dat` pair, specify the `.hea` path in the manifest, channel name, and omit `--fs` to use the header. `recordings` currently handles **one chosen channel** per recording; it requires equal sampling rates and fixed-length complete windows. Nonfinite windows are skipped. Optional `--highpass`, `--lowpass`, `--notch` filters are causal, can alter morphology and create transient effects; no cutoff is assumed by default. Labels are supplied by the manifest; time-varying or window-level labels are not yet supported. At least five groups are required to launch a search, but substantially more may be needed to produce valid class-balanced group folds. Rows are scored as windows, not automatically aggregated to a patient-level decision; a deployed raw recording must be windowed with the same settings before prediction. Overlap is safe from cross-partition leakage only if the group IDs correctly identify the independent subject and all related windows share that ID.

## How the search and reports work

- Optuna's adaptive learner uses three **training-only** cross-validation folds by default (`--inner-folds` changes this). Group, chronological and embargo settings are respected. The single outer validation split selects among candidate models; the test split is evaluated after selection. This is not an outer nested-cross-validation estimate.
- If a positive label is supplied, adaptive binary classifiers search a decision threshold using out-of-fold training scores; an inner-fold score used to choose the threshold can be optimistic. The separate validation and test stages assess the resulting threshold. Threshold tuning is not yet applied to every non-adaptive backend, and the resulting scores are not automatically calibrated probabilities.
- Primary classification objectives can be `accuracy`, `balanced_accuracy`, `f1_macro`, `sensitivity`, or `specificity`; sensitivity and specificity need a positive class. Constraints are checked on validation. Test results are separate point estimates, not guarantees. The goal parser chooses a primary objective from the recognized request; explicit workbench CLI/UI settings offer more control.
- When test rows are independent, the report supplies 95% Wilson intervals for accuracy and, when applicable, sensitivity and specificity. The independence assumption cannot be verified automatically. If test groups have multiple rows, row-level intervals are withheld rather than pretending windows are independent.
- Auto signal views now include Welch power-spectrum features in normalized cycles/sample, along with raw, statistics, FFT and optional wavelets; each view gets its own search budget. DTW remains an optional classifier. The system does not yet search window length, channel combinations, all filter settings, catch22, tsfresh, ROCKET, or missing-data strategies automatically.
- `seed_42/summary.json`, `candidate_comparison.csv`, `adaptive_tuning_trials.csv`, `test_predictions.csv`, and `selected_model.joblib` describe the selected result. The joblib contains preprocessing, model and fitted threshold where applicable. For trusted local models, use `python -m paretosignal.predict_selected --model ... --data new.csv`. Equation artifacts are preserved as described in `BACKEND_V0_7_SYMBOLIC.md`. `NO_FEASIBLE_MODEL` means the selected file is a diagnostic reference and did not meet all validation constraints.
- The final test is a single split and can be reused accidentally across iterative development. Use genuinely independent future subjects or records for a final evaluation. A test point estimate above a requirement does not prove future performance will meet it. Confidence intervals do not establish clinical safety or transportability.
- Existing nonempty result folders are preserved; command-line reruns create a numbered folder and print the new path.
- Search budgets are per representation, not a global hard deadline; individual fits can run beyond the soft timeout. PySR startup/compilation is separate. Current multiobjective selection compares candidates after training rather than searching all resource objectives jointly.

Signal Processing.zip provenance and the PTB-XL sample citation/license details are retained in `extras/biosignal_analyzer/README.md`. `VALIDATION_CESR_V0_8.md` records what was actually tested. Earlier ParetoSignal documents describe earlier versions and may have stale defaults.
