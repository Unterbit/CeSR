# CeSR v0.11: blind classification search

This adds a separate `blind` CLI to CeSR v0.10. It selects classification models using training data only via repeated stratified cross-validation, fits the chosen pipeline to the full training set, and stores it. A separate evaluation command loads that frozen pipeline and evaluates an independent test file. No public test dataset is included in the archive. The existing v0.10 workbench and PySR/Julia support remain available and are not replaced by this classification-specific path.

## What changed

- Five folds, two repeats by default (fewer folds only if class/group support requires it); each candidate sees the same folds. Group IDs use stratified group folds and are checked for disjointness. When adequate group coverage is impossible, the command fails rather than silently using ordinary row splits.
- Candidate pool for fixed-length univariate signal windows: raw, summary statistics, FFT, wavelet, autocorrelation and time-frequency features, with scaled logistic regression and/or RBF SVM, raw Extra Trees, and MiniROCKET + RidgeClassifierCV. For tabular classification: training-only median imputation/scaling followed by logistic regression, SVM, Extra Trees or random forest. These are fixed, bounded candidates; this is **not** a comprehensive AutoML or Optuna search.
- All transforms are fitted inside each training fold. Complete candidates are ranked by mean requested metric, then fold-score variability and stable name; measured latency does not resolve ties. Failed candidates and fold predictions are reported. The CV ranking is optimistic because it selects the best of several candidates, and repeated folds are correlated.
- The frozen model carries the input schema, training-file fingerprint and, where supplied, group IDs. Evaluation rejects an identical file and overlapping supplied groups; these checks cannot rule out overlap from differently formatted files, absent identifiers or related observations. The evaluator records per-class precision/recall, confusion matrix, and now warns when a class is never predicted. Class-imbalance warnings appear when optimizing raw accuracy on imbalanced data.
- The existing app's standard search/goal commands have not been converted to this new CV process; use the `blind` CLI. The new path is for **classification** only. Regression, symbolic search, PySR, subject-level aggregation, threshold optimization, chronological or rolling-origin splits, runtime constraints, and model selection over Optuna are not integrated into this new path. Do not use random CV to claim forecasting performance; design chronology/group isolation outside this workflow.

## Setup and use

Use Python 3.12 in a clean environment, then from the project directory:

```bash
python -m pip install -e '.[blind_signal]'
python cesr.py blind train --data TRAIN.ts --kind signal_window --metric accuracy --out results/train
python cesr.py blind evaluate --model results/train/model.joblib --data TEST.ts --out results/test
```

For numeric CSVs pass `--target TARGET`; use `--groups PATIENT_ID` on both commands when observations share patients or subjects. `--metric balanced_accuracy` or `--metric f1_macro` can be more appropriate for imbalanced data. Use `--published-accuracy 0.95 --published-model NAME --published-source URL` during the evaluation command to record the numerical difference; the published score is never sent to training. Omit `--published-*` if no comparably evaluated publication exists. For a tabular CSV use `--kind tabular`. Repeated identifier columns trigger an error unless designated as the group column. Subject identifiers in UCR `.ts` data are generally not supplied.

Output paths must not already exist. Inspect `search.json`, `cv_predictions.csv`, `model.joblib`, `evaluation.json`, and `predictions.csv`. The MiniROCKET optional dependency may require substantial compilation time; missing dependencies are reported as failed candidates, so check the failure list before interpreting a result. `--without-minirocket` explicitly excludes that candidate. Only load model files from trusted sources.

## Blind evaluations

The candidate pool, folds and metric were fixed before either official test file was evaluated. The new process was designed after examining previous GunPoint and TwoLeadECG results; **those earlier datasets are development data and cannot independently validate this version**. The two held-out datasets below were not previously evaluated locally, though both are public datasets with publicly known performance.

| Dataset | Selection based on train only | Official test | Published FCN accuracy |
|---|---|---:|---:|
| ItalyPowerDemand | raw RBF SVM; 67 train; 10 CV folds across 2 repeats | **976/1,029 = 94.85%** | **97.00%** |
| Earthquakes | autocorrelation RBF SVM; 322 train; 10 CV folds across 2 repeats | **104/139 = 74.82%** | **80.10%** |

Both missed the comparison target. On Earthquakes, the model predicted every test row as class 0: recall for class 1 was 0/35 and balanced accuracy was 50%. This is a failure despite 74.82% accuracy. The original test report was recorded before the added no-predictions warning was implemented; the confusion matrix already records the failure.

The comparative paper reports the official train/test partitions and sets aside 20% of its training partition as validation. Our candidate selection and full-training refit differ, so the score comparison is contextual, not a controlled implementation/compute comparison. Small differences in point accuracy are not a statistical proof. The fixed official public tests cannot be reused for unbiased model development after their results are inspected. For Earthquakes, the historical data are time dependent; this row-split benchmark does not validate prospective event prediction. Dataset sources:

- ItalyPowerDemand: https://doi.org/10.5281/zenodo.11197656
- Earthquakes: https://doi.org/10.5281/zenodo.11186659
- Published results and methods: https://pmc.ncbi.nlm.nih.gov/articles/PMC13568465/ (Table A2 and Section 4.6).

The benchmark results, saved model and cross-validation row predictions are under `examples/v11_blind_benchmarks`. SHA-256 hashes in the reports verify which downloaded files were used. No raw benchmark data are redistributed; obtain them from the above sources. The dataset source reports that Earthquakes examples are segmented from one historical time series; this does not provide an independent future-site or prospective evaluation.

## Verification and remaining limitations

- Full default test suite before the final warning-only change: **79 passed, 3 deselected**. After that warning change, the focused blind-search suite passed **5 tests**, including group isolation, a failing candidate, leakage checks, file identity rejection, and missing-class prediction warnings.
- The selected pipelines use the trusted standard scikit-learn/sktime implementations; there is no promise that the strongest possible model is in the candidate pool or that the winner is optimal. Both blind tests fell below the strongest comparator in the selected paper. Models and methods should not be tuned against these results and then advertised as blind.
- Next work: expand the model and hyperparameter budget; support explicit sensitivity/specificity and cost constraints; develop leakage-safe group and chronological nested evaluation; compare on a broader predeclared untouched suite with published baselines and multiple datasets; and perform a separate genuine PySR equation-discovery benchmark against known equations. Clinical applications require suitable patient-separated, external evaluation and appropriate expert review.
