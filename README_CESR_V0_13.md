# CeSR v0.13: nested selection across model families

This revision addresses a measured failure in v0.12: a larger candidate pool contained better models but often selected worse ones. Version 0.13 compares complete selection procedures and represents several stronger time-series model families. Success must be judged on the separately frozen public test partitions, not on validation scores or roster size.

## Measured status: experimental selection engine

The complete frozen study met the strongest matching published point on **2 of 7 new datasets**: ECGFiveDays and WindTurbinePower. The requirement to meet every published target remains unmet.

On the five new classification tasks, mean accuracy was **91.06% for v0.13**, compared with **91.19% for v0.11** and **91.68% for v0.12**. SonyAIBORobotSurface2 declined from 87.30% to 82.06%; that paired decline remained significant under the prespecified joint Holm correction. These results support treating the nested classifier as an experimental option, not a demonstrated general accuracy improvement.

The strongest improvement was regression on WindTurbinePower: RMSE **41.0487**, versus **77.8423** for v0.12 and **44.7241** for the strongest matching original publication point. NaturalGasPricesSentiment showed only a small RMSE change and a worse MAE. Publication-point comparisons are descriptive, and the seven tasks do not establish universal superiority.

This revision changes both the selection procedure and the candidate roster. It uses 17 classification and 13 regression specifications; the v0.12 portfolios had 41 and 26, respectively. The new roster introduces stronger families but is not a superset of the old one. For example, the incumbent autocorrelation-logistic pipeline used on Sony is absent. Consequently, the comparison does not isolate nested validation from candidate-coverage and compute changes.

The full measured report and per-row evidence are in `reports/v13_analysis` and `reports/v13_fresh`. The eleven previously exposed datasets remain separately labeled development evidence.

## Install and launch

Use a clean Python 3.12 environment (Python >=3.11 is required). From the extracted project directory:

```bash
python -m venv .venv
# Linux/macOS
.venv/bin/python -m pip install -e '.[blind_signal]'
.venv/bin/python -m streamlit run app.py
# Windows
.venv\Scripts\python -m pip install -e ".[blind_signal]"
.venv\Scripts\python -m streamlit run app.py
```

The strong signal extra uses aeon 1.6.0 and sktime 0.39.0. Numerical versions and direct dependencies exercised during the audit are recorded in `requirements-tested.txt`. Native Windows execution is not claimed merely because launchers are provided.

## Train, freeze, evaluate

```bash
python cesr.py blind train --engine nested --data DATASET_TRAIN.ts --kind signal_window --task classification --metric accuracy --folds 5 --inner-folds 3 --repeats 1 --out my_run/train
python cesr.py blind evaluate --model my_run/train/model.joblib --data DATASET_TEST.ts --out my_run/test
```

For continuous targets use `--task regression --metric rmse`. The default automatic classification objective uses balanced accuracy when the training class-size ratio is at least 1.5. Explicit accuracy is used in accuracy-publication comparisons. Training cannot inspect a test path or a published score. Evaluation never changes the saved estimator.

The v0.12 flat selector remains available using `--engine v12`; request `--repeats 2` to match its former default. The exact original v0.11 classification selector remains available via `python cesr.py blind-legacy`.

## How nested family selection works

1. An outer fold holds out validation rows. They are not available to family selection, calibration or ensemble weighting.
2. Within the outer training rows, inner folds generate predictions for every candidate. Candidates use the same inner partitions, with all learned preprocessing inside the fit.
3. Those inner predictions choose one representative per declared family. Near-duplicate variants do not each receive an independent ensemble vote. A baseline remains an eligible standalone choice.
4. Three procedures predict the outer validation rows: the best inner-selected individual; a family ensemble weighted by inner performance with explicit shrinkage toward equal weights; and a nonnegative ensemble with regularized weights fitted to inner out-of-fold predictions.
5. The procedure with the strongest outer score is selected. The final family choices, calibration and weights use training out-of-fold predictions; required members are then fitted to all training rows.
6. An independent test scores the frozen result.

For classification, genuine margin or probability evidence is passed to supervised logistic calibration learned from training out-of-fold data. Raw margins are not relabeled as probabilities. Calibration learned here is not an external calibration guarantee. Balanced objectives use class-weighted calibration and should not be interpreted as an independently validated event-probability model.

The outer scores still participate in choosing one of three procedures. They are selection data, not an unbiased final claim. Nested validation reduces a specific leakage/selection problem; it does not mathematically guarantee beating the strongest published method on every finite dataset.

## Model families and budgets

Signal classification includes genuine MiniROCKET/MultiROCKET, WEASEL2, random dilated shapelets, a bounded shapelet-transform/rotation-forest pipeline, DrCIF intervals, raw/difference SVMs, raw/FFT logistic regression, ExtraTrees and distance methods. The compact roster and exact parameters are in `strong_classification.py` and the frozen protocol.

Signal regression includes genuine ROCKET/MiniROCKET/MultiROCKET with ridge, DrCIF, rotation forests, richer statistical/catch24 features, target-scaled SVR, ExtraTrees and linear/baseline models. These are whole-window extrinsic regression methods, not prospective forecasters. ROCKET-family conditional ridge tuning is enabled only for ordinary IID validation.

All forest/kernel/shapelet budgets are finite. The search still has no hard wall-time or memory deadline. Nested validation requires more fitting than a single flat CV. Thread limits reduce oversubscription but are not resource guarantees.

## Supported data and split semantics

Inputs are numeric tables or finite, fixed-length, univariate windows. TS files encode one signal and target per row; CSV files need an explicit target. Arbitrary numeric labels can be semantically ambiguous, so use an explicit task when needed.

Group identifiers remain disjoint at both nested levels. Chronological folds preserve the row gap at both levels and require one repeat. Combined grouped chronology remains unsupported. Classification families with exchangeable-row internal analytic ridge CV are excluded from default grouped/chronological portfolios. Regression uses fixed ridge penalties in those modes. The report records the actual candidate list and restrictions.

Very small classes may not support nested validation even if a single split would be possible. The engine fails explicitly when an inner fold cannot retain every class. An incomplete candidate is excluded from every outer comparison; a mandatory final-refit failure aborts rather than silently changing the tested procedure.

## Evidence boundary

The eleven datasets examined for v0.12 are now development evidence. Any v0.13 retest on them must be described as development, even though selection still uses only their training data. The new benchmark suite is chosen mechanically from eligible publication-covered datasets using declared sample/length limits and domain categories before inspecting new test results. Its test gate opens only after the selector, candidate definitions and all selected models are frozen.

Source hashes, labels, official partitions, baseline runs and complete per-row predictions are retained. Seed 42 is primary; a favorable alternative seed cannot replace it. A publication's best point score is an empirical target, not a statistical equivalence test or a proof of global optimality.

See `BENCHMARK_REPRODUCTION_V13.md` for complete reproduction commands and the distinction between verifying delivered evidence and creating a new run.
