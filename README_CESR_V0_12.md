# CeSR v0.12 - model selection with independent evidence

CeSR (Computationally Efficient Signal Regression) now provides a training-only selector for **classification and regression**, a separate frozen-model evaluator, and a reproducible official-split benchmark audit. Start with the **Blind model selection** workspace or the `blind` commands below. The original symbolic/PySR workbench remains a separate workspace.

The delivered benchmark report describes measured outcomes, including failures to choose the best available candidate or match a publication. A finite dataset and bounded candidate pool cannot guarantee the globally strongest possible model.

## Measured release status

**The expanded classifier is experimental. The frozen benchmark did not show an overall accuracy improvement over v0.11.** It improved some tasks but lost substantially on Beef and Wine, even when better candidates were present in its pool. The validation machinery and regression path are new capabilities; a broader roster is not proof of better selection. See the complete report before choosing a workflow.

The exact v0.11 classifier remains runnable as `python cesr.py blind-legacy train ...` and `python cesr.py blind-legacy evaluate ...`, using its original documented parameters and objective. This is a preserved baseline, not a claim that v0.11 is optimal or reliable on every dataset. The new `blind` path has stricter input/overlap checks and additional task support.

## Install

Use a clean Python 3.12 environment. From the unpacked project directory:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\python -m pip install -e ".[blind_signal]"
.venv\Scripts\python -m streamlit run app.py
# Linux/macOS:
.venv/bin/python -m pip install -e '.[blind_signal]'
.venv/bin/python -m streamlit run app.py
```

The full Windows installer also includes the signal dependencies. The complete historical PySR/FLAML setup remains optional for the legacy equation workbench. `--without-minirocket` excludes both ROCKET family candidates; inspect failures if any other optional dependency is unavailable. Actual benchmark package versions are recorded in `reports/v12_analysis/environment.json`. Windows launcher scripts are provided; native Windows execution was not performed in this environment.

## Use the model

For a UCR fixed-length univariate signal classification problem:

```bash
python cesr.py blind train --data DATASET_TRAIN.ts --kind signal_window --task classification --metric accuracy --out my_run/train
python cesr.py blind evaluate --model my_run/train/model.joblib --data DATASET_TEST.ts --out my_run/test
```

For continuous labeled signals, use `--task regression --metric rmse`. For numeric table columns, use `--kind tabular --target TARGET` with a CSV. Do not represent unordered table features as time samples. Task inference is a heuristic; use an explicit task for integer-valued quantities or numeric category codes.

By default `--metric auto` uses RMSE for regression; for classification it uses balanced accuracy when the largest class has at least 1.5 times the smallest class's support, and accuracy otherwise. Explicit accuracy remains available when matching a published accuracy benchmark. The objective is recorded with the fitted artifact. A majority classifier that performs well on accuracy can still be a poor detector of the minority class.

For repeated subjects or recordings:

```bash
python cesr.py blind train --data train.csv --target label --groups subject_id --kind tabular --task classification --out my_run/train
python cesr.py blind evaluate --model my_run/train/model.joblib --data test.csv --target label --groups subject_id --out my_run/test
```

Training groups are kept separate across folds. Evaluation rejects groups seen in training. Group identifiers must describe the actual unit of dependence; numerical row hashes cannot establish subject or temporal independence.

For past-to-future validation within already chronologically sorted training rows:

```bash
python cesr.py blind train --data ordered_train.csv --target outcome --kind tabular --task regression --split chronological --gap 12 --folds 5 --repeats 1 --out my_run/train
```

The gap is in rows, not seconds. Choose it using the construction of your windows and the forecasting horizon. Combined grouped-and-chronological splitting is explicitly unsupported. The official archive experiments are whole-window prediction benchmarks; they do not establish prospective forecasting performance.

## What changed

- Signal classification grows from 14 candidates to **39 base candidates plus two fixed voting candidates**. It includes original signal views, SVM regularization alternatives, per-window normalization, first differences, raw-plus-FFT features, class-weighted alternatives, Euclidean nearest neighbors, constrained DTW, MiniROCKET, and MultiROCKET.
- Numeric table classification has **20** candidates. Numeric table regression has **22**; signal regression has **26**. Regression includes ridge, elastic net, target-scaled RBF SVR, robust regression, neighbors, tree ensembles and boosting, with signal views and MiniROCKET where appropriate. Table regression also searches bounded polynomial candidates.
- All preprocessing is fitted inside each training fold. Every candidate uses the same recorded splits. Repeated stratified folds, group-separated folds and explicit expanding chronological splits are supported.
- Regression minimizes the average RMSE (or MAE) computed from pooled held-out predictions within each repeat. Classification maximizes the corresponding average pooled metric. Fold standard deviation and a stable name break exact ties. Measured runtime is not used to change the accuracy objective.
- Two fixed three-member hard votes reuse the members' aligned out-of-fold predictions. Their membership and equal weights are defined in code before training; weights and members are not optimized on those same predictions. Their final members are fitted to all training data.
- A duplicate candidate-name bug is fixed: a CV winner can no longer silently refit a different same-named estimator. Targets named `class_id` are accepted, malformed targets are rejected, and candidate failures remain visible.
- The final fitted model is saved before independent evaluation. CV winners that fail full-data refitting are explicitly recorded; the next successful CV-ranked candidate is used without accessing test data.
- Canonical feature-row hashes detect reordered or reformatted exact duplicates across files. Evaluation rejects exact overlap unless the user explicitly supplies `--allow-row-overlap` for a justified established protocol. Exact repeated features can arise legitimately; this check is a warning about data identity, not proof of causal dependence.
- Reports include all objectives, candidate failures, fold memberships, class-level errors, conditional selection sensitivity, and probability metrics only when the estimator supplies probabilities. ROCKET ridge margins support AUC but are not treated as calibrated probabilities.

## Outputs

Training produces `search.json`, `cv_predictions.csv`, and `model.joblib`. The model contains its feature schema, objective, selected candidate, training-file fingerprint, feature-row hashes and supplied group identifiers. Evaluation produces `evaluation.json` and `predictions.csv` without changing the model.

Load only trusted joblib artifacts. Prediction for numeric arrays can use:

```python
import joblib
bundle = joblib.load('my_run/train/model.joblib')
predictions = bundle['estimator'].predict(X_new)
```

`search.json` includes a `selection_stability` diagnostic. It conditionally resamples mean OOF row utility (whole group blocks when supplied) without refitting models. It is a descriptive sensitivity measure, **not** a calibrated probability that the winner is optimal. It is disabled for chronological splits. The final independent test is the performance evidence.

## Reproduce the delivered experiments

The original v0.11 selector is retained as `paretosignal/blind_search_v11.py`. Its source hash is included in the protocol. The benchmarks use seeds 42, 137 and 271; **42 is the primary run** and the others measure stability on the same official test. Never choose the best test seed.

```bash
python scripts/fetch_benchmark_v12.py --help
python scripts/benchmark_v12.py --help
python scripts/benchmark_regression_v12.py --help
```

Use a new output directory for a new registered run. Protocol registration refuses to overwrite the existing protocol; train/evaluate verifies the frozen selection-source hashes. Training and evaluation are separate stages, and evaluation requires an explicit local gate file after all model choices have been fixed. See `BENCHMARK_REPRODUCTION_V12.md` for the complete commands.

The classifier audit includes eight official UCR datasets: six unused in the recorded prior CeSR artifact and two development retests. Regression includes three official TSER datasets. Results, all-candidate test predictions, complete OOF predictions, frozen primary models, source metadata and source hashes are included. Published results are contextual comparisons using the same labeled partition; their hardware, implementation and tuning budgets were not controlled here.

## Practical scope

Supported inputs are fixed-length, univariate numeric windows or numeric tables. Categorical predictors need a separate declared encoding pipeline; unequal-length and multivariate signals are not accepted by this path. Dataset structure, the label column, meaningful group IDs, the objective and chronological ordering cannot always be inferred from an array.

The candidate count is finite; there is no hard per-run wall deadline in this selector. Long series, large datasets and DTW can be expensive. The first ROCKET use can include compilation. Workstation timings in the report do not establish a speed advantage over published systems.

The new blind path does not search PySR, neural architectures, HC2, Hydra, dictionary methods or the complete universe of model families. Existing equation-discovery work remains available, but the predictive benchmarks do not prove symbolic equation recovery. This release improves the candidate coverage and the reliability of the evidence; consult the report for the measured limits of selection quality.
