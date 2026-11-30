# CeSR v0.14: describe a task, train a model, use it

CeSR v0.14 turns a plain-language prediction goal and labelled data into a fitted prediction pipeline. It supports mixed feature tables and fixed-length signal windows, with classification, regression, and optional equation search. A local dashboard and command-line interface expose the same search engine.

This release implements a broad, budgeted model-selection architecture. It does **not** establish that CeSR will match or exceed every published model on the same data. A larger catalogue makes more methods available; independent evaluation determines whether the resulting search actually chooses well.

## Start the application

### Windows

If CeSR already has a working `.venv` in your project folder, preserve that environment and your data, copy the v0.14 project files into that same folder, and run:

1. `UPGRADE_CESR_WINDOWS.bat`
2. `START_CESR_WINDOWS.bat`

The first script reuses a compatible existing 64-bit Python 3.11/3.12 environment and updates the core package. It does not delete the environment, require Julia, or reinstall an entire optional research stack. Package installation may still download dependencies that are missing or have changed version requirements.

For a new installation, extract the project, install 64-bit Python 3.11 or 3.12 if needed, and use the same two scripts. See [WINDOWS_QUICKSTART_V0_14.md](WINDOWS_QUICKSTART_V0_14.md) for the complete upgrade and troubleshooting steps. The Windows scripts are supplied and inspected; native Windows execution has not been verified in this development environment.

### Linux and macOS

```bash
bash setup_unix.sh
bash launch_unix.sh
```

Setup creates `.venv` only if it is missing, then installs the core package into it. Python 3.11 or later is required by the package; the current validation environment is Linux with Python 3.12. Other platforms require their own execution checks.

If you already manage a Python environment, install and launch directly:

```bash
python -m pip install -e .
python -m streamlit run app.py
```

## Train through the dashboard

1. Open **Build a model**. Choose **Upload my data**, or choose one of the included generated examples to learn the workflow.
2. Describe the intended prediction and the setting in which new examples will arrive. For example: “I have labelled vibration windows from several machines. Predict the fault type on machines not seen during training. Give each fault type equal importance.”
3. Upload a labelled file and select its target. Confirm whether each row is a feature table entry or one ordered signal window, and whether you want a category or a number.
4. Review the interpreted plan: target, input columns, validation boundary, objective, and time budget. Use **Advanced settings** to identify machines/people/recordings, chronological order, the positive event label, or a specific objective. Resolve any questions shown before training.
5. Start training. CeSR profiles the data, screens a shortlist, tunes promising pipelines, evaluates complete candidates, and retains a fitted model. Progress and candidate failures reflect the actual run.
6. Download the trained model ZIP and report. Open **Use your model** to upload new inputs and download their predictions.

The generated machine-fault, physical-equation, and mixed-table examples are workflow demonstrations. Their results are not evidence of public benchmark parity or general scientific validity.

Changing the data, goal, or training settings invalidates the previous result in the session. Download an important trained model before changing the task or closing the application. The dashboard predicts with the model trained in the current session; use the CLI or Python API to reopen a trusted saved bundle later.

### Choose a meaningful validation boundary

| How the model will be used | Validation setting | Required information |
| --- | --- | --- |
| New independent rows from the same population | Independent examples | One target per row; no duplicated or related examples across folds |
| New machines, patients, people, recordings, or other groups | Unseen groups | A group column identifying the independent unit |
| Later observations from an ordered process | Future examples | A time column and any necessary separation gap |

If multiple rows came from the same source, random row splitting can make validation look much better than deployment. The group/time controls encode the boundary the search should respect. CeSR cannot recover missing acquisition information from a description alone. A simultaneous “future time and unseen group” validation scheme is not implemented in this release; unresolved combined requirements must be addressed before fitting.

Prepared future targets can be evaluated chronologically. CeSR does not automatically construct forecast horizons, lag features, or overlapping-window purges from an arbitrary time series. The user must prepare valid examples and specify the appropriate gap.

### Choose the objective

Available objectives include classification accuracy, balanced accuracy, macro F1, ROC AUC, average precision, log loss, recall, precision, and F2; regression supports RMSE, MAE, and R². Some objectives require binary labels or probability-capable pipelines. Specify the positive event explicitly when requested.

Accuracy can hide failure on a rare class. Select a metric that reflects the intended use, inspect per-class errors after training, and evaluate the frozen model on independent examples. A requested objective or latency limit is a search criterion; it is not a promise that the data support a useful model.

## Supported input files

| Format | Training input | Prediction input |
| --- | --- | --- |
| CSV or TSV | One example per row, named input columns, one target column; mixed numeric/categorical tables supported | Required saved feature columns; target and other extra columns may be omitted or ignored |
| UCR-style `.ts` | Labelled fixed-length, univariate signal windows | Compatible fixed-length univariate windows, labelled or unlabelled |
| NumPy `.npz` | Numeric `X` and `y`; optional `groups` and `times` arrays | `X`; labels are unnecessary for prediction |

Tabular missing-input handling, category encoding, scaling, feature extraction, and dimensionality reduction are fitted within training folds. The final fitted preprocessing is saved with the model. Do not manually refit preprocessing on prediction or evaluation data.

The loader excludes the target and designated group/time columns from predictors, and checks common identifier and target-copy leakage. These checks cannot prove that all remaining columns are available at prediction time. Review the inputs, especially post-outcome measurements and diagnostic annotations. Target labels must be present for training.

The signal path assumes the sample columns have a meaningful order and consistent window length. Arbitrary numeric table columns are not automatically a waveform. Variable-length, multivariate, irregular timestamped signals, raw images, free-text features, multilabel targets, and general causal discovery are outside this interface's current scope.

## What the search actually does

| Stage | Implementation and purpose |
| --- | --- |
| Task interpretation | An inspectable rule parser combines the description with column/label information. Explicit controls override inference. An optional local language model can propose structured task fields. |
| Dataset profiling | Shape, feature types, missingness, label balance, signal structure, and boundary information guide compatibility checks and priorities. |
| Pipeline registry | Stable templates combine a task, representation, and learner; optional dependencies and dataset restrictions determine eligibility. |
| Routing | Heuristic priorities on a fresh installation, with optional case-based evidence from other local training-CV runs. A fraction of the shortlist is retained for exploration. |
| Screening | Cheaper one-fold, reduced-resource evaluations identify promising candidates. Screening scores are recorded separately from complete selection CV. |
| Tuning | Optuna TPE proposes conditional hyperparameters; fold reports support median pruning. Candidate execution uses a shared wall budget, per-trial deadlines, bounded worker threads, and sampled process-tree memory monitoring. |
| Selection | Only complete candidates with a fitted exportable model and required measured constraints can win. A simple baseline is explicit. Near-ties favor simpler pipelines; equation preference applies within the reported tolerance. |
| Optional ensemble | Complementary completed models may form a small equal-weight ensemble, evaluated on matching out-of-fold membership when time and trial capacity remain. |
| Export | A complete fitted pipeline, schema, task, report, search trace, dependencies, and prediction runtime are packaged together. |

The control plane is **Python**. NumPy, SciPy, scikit-learn and optional specialist libraries perform the numerical work. PySR invokes the Julia-based SymbolicRegression.jl search when that optional backend is installed and working. This release is not a Julia rewrite.

### Catalogue size and model diversity

The v0.14 registry contains **393 templates: 324 core templates and 69 templates requiring optional packages**. Counts by task and input kind are:

| Task | Feature tables | Signal windows |
| --- | ---: | ---: |
| Classification | 25 | 152 |
| Regression | 32 | 184 |

A template means a task–representation–learner combination. It is not a distinct scientific algorithm, and hyperparameter trials are not counted as templates. For example, a forest on raw samples and a forest on spectral features are separate pipelines. The registry's 43 family entries count distinct **task/family pairs**, so a family used for both regression and classification contributes separately.

Core learners cover linear and regularized methods, robust regression, support-vector machines, neighbors, forests, boosting, Gaussian models, and neural networks. Signal representations include standardized/raw windows, differences, summary statistics, autocorrelation, Fourier and Welch spectra, and combinations. Optional methods add wavelets, canonical catch22-derived features, ROCKET-family transforms and specialist signal estimators where compatible. Eligibility and availability are visible in the catalogue; importing a package does not by itself demonstrate a successful fit of every pipeline on every dataset.

CeSR does not fit all 393 templates on every task. Task filtering, a finite shortlist, trial limits, and the time budget deliberately restrict the run. A useful method may be screened out, fail, or never be reached. Increasing the budget can give the search more opportunity, but cannot guarantee a better independent result.

### Equations

Three regression routes are implemented:

- **Sparse equation search:** a bounded dictionary of functions and interactions, sparse selection, and fitted coefficients.
- **CeSR equation network:** a compact **EQL-style adaptation**, not a reproduction of the original EQL paper or its benchmark results.
- **PySR:** real optional PySR/SymbolicRegression.jl symbolic search.

Equation search is prioritized when requested and applicable; it does not replace validation. Reports include the selected equation and its input-coordinate mapping when available. Signal statistics and fitted imputation can precede an equation, so the saved pipeline is the authoritative predictor. A compact formula may still extrapolate badly or be undefined outside its fitted domain. Exported PySR expressions use a portable NumPy/SymPy predictor; Julia is not required merely to evaluate that exported expression.

### Local search experience and language models

The dashboard's **Use previous local searches to prioritize models** option is on by default. It stores dataset characteristics, identifiers/fingerprints, and completed training-CV results under `outputs/search_experience/`. It does not store raw data rows in the history. Generated examples use a separate history file. Turn the option off to run without recording or consulting this history; `CESR_HISTORY_DIR` can select another local history directory.

A new installation ships without a pretrained empirical router. Similar previous *other* datasets can contribute priorities; exact dataset fingerprints and matching declared source identities are excluded, and history is restricted to compatible task/objective/boundary settings. This is local case-based transfer, with no claim of universal ranking accuracy. CLI runs use history only when `--history PATH` is supplied.

No language model is required. The optional Ollama integration sends a goal and schema to an already installed local model, validates its structured output, and retains explicit user choices. It does not download weights or grant generated text permission to run code. No paid API is used. The adapter contract has automated tests; running your chosen live local model remains an environment-specific check.

## Optional capabilities

Start with the core installation. Add only the capabilities useful for your task:

| Capability | Windows shortcut | Equivalent command in the selected environment |
| --- | --- | --- |
| Specialist signal methods and wavelets | `ENABLE_SIGNAL_MODELS_WINDOWS.bat` | `python -m pip install -e ".[signal]"` |
| PySR and Julia-backed equation search | `ENABLE_SYMBOLIC_WINDOWS.bat` | `python -m pip install -e ".[symbolic]"` |
| Both optional groups above | `install_windows.bat full` | `python -m pip install -e ".[signal,symbolic]"` |
| Canonical catch22/catch24 features | No default shortcut | `python -m pip install -e ".[signal_extra]"` |

On Unix, `bash setup_unix.sh signal`, `symbolic`, or `full` selects the corresponding optional group. The installer mode `full` means the v0.14 signal and symbolic groups. The historical package extra named `full` is preserved for older research workflows and is not identical to that installer mode.

The catch22 package may need a local C compiler when a suitable wheel is unavailable; it is intentionally separate from the usual signal installation. PySR's first actual initialization can require an internet connection, Julia downloads, compilation time, and more resources than a short training preset. Backends remain optional and failures are reported in the trial trace. Installed optional packages are not removed by a later core upgrade.

After installing the symbolic extra, explicitly initialize and check the real PySR adapter **outside a normal model search**. From the project folder, use the installed environment's interpreter:

```bash
python scripts/verify_v14_optional_backends.py --pysr --pysr-timeout 600 --out reports/local_pysr_check.json
```

This opt-in check permits up to ten minutes for an actual Julia-backed fit and portable-prediction check, with a 4,096 MB worker limit. It can still fail or time out on a particular machine; read the JSON result and terminal output. A successful install or import is not a successful backend check. No Julia initialization runs during core setup.

For subsequent symbolic searches, set **Worker memory limit (MB)** in advanced settings to at least **4096** when the computer has that memory available, allow at least **90 seconds per trial**, and give the overall search at least **300 seconds**. Increase these as needed. For example, CLI options `--memory-mb 4096 --trial-timeout 120 --budget 600` give additional room. The core CLI defaults of 2,048 MB and 30 seconds per trial can be too tight for Julia, even when the Python package is installed. These example allowances are starting points, not guarantees of successful initialization or equation discovery.

## Command line

Use the Python interpreter from the environment in which CeSR is installed. On Windows, replace `python` below with `.venv\Scripts\python.exe` if that environment is not activated; on Unix use `.venv/bin/python`.

Inspect the interpreted task before training:

```bash
python cesr.py inspect --data train.csv --target fault --goal "Predict the fault category on new machines" --groups machine_id
```

Train and export to a new, empty output folder:

```bash
python cesr.py train --data train.csv --target fault --goal "Classify fault types from vibration windows on new machines" --input-kind signal_window --groups machine_id --metric balanced_accuracy --budget 180 --out runs/fault_v14
```

For a mixed feature table, use `--input-kind tabular`. Equation-oriented numeric prediction can use:

```bash
python cesr.py train --data measurements.csv --target power --goal "Predict power with a simple equation" --task regression --input-kind tabular --symbolic on --budget 300 --out runs/power_v14
```

Use the model without retraining, then evaluate it on a separately retained labelled file:

```bash
python cesr.py predict --model runs/fault_v14/model --data new_windows.csv --out predictions.csv
python cesr.py score --model runs/fault_v14/model --data independent_test.csv --target fault --out evaluation.json
```

`predict --probabilities` adds class probabilities when the selected pipeline supports them. `score` returns classification or regression diagnostics and available probability metrics. Scoring does not refit the model. The CLI cannot verify that the supplied test file was truly kept out of development.

Inspect methods and options:

```bash
python cesr.py catalog --task regression --input-kind tabular
python cesr.py catalog --available-only --json
python cesr.py train --help
```

## Python API

```python
from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle

if __name__ == "__main__":
    task = TaskSpec(
        goal="Predict equipment downtime from the measured feature table",
        task="regression",
        input_kind="tabular",
        target="downtime_minutes",
        metric="mae",
        split="group",
    )
    search = AutoML(task, SearchSettings(time_budget_s=180, max_trials=48))
    search.fit(X_train, y_train, groups=machine_ids,
               feature_names=list(X_train.columns))
    search.save("trained_model")

    frozen = load_bundle("trained_model")
    predictions = frozen.predict(X_new)
    metrics = frozen.evaluate(X_test, y_test)
```

Training starts an isolated worker process. In a Python script, keep training and data-loading calls under the `if __name__ == "__main__":` guard, as shown; the supplied CLI and app already do this.

Here `X_train`, `X_new`, and `X_test` are feature tables; targets and machine identifiers are supplied separately. The script's variables stand for your actual data, not included benchmark fixtures. `infer_task` and `load_dataset` are also public entry points for the intake workflow used by the CLI.

## Use a downloaded model independently

Extract `CeSR_trained_model.zip` into a folder and use a compatible Python environment. From that folder:

```bash
python -m pip install -r requirements-predict.txt
python predict.py --data new_data.csv --out predictions.csv
```

The standalone script reads CSV. The project CLI additionally supports TSV/TS/NPZ prediction files. Required feature names and order are saved in `schema.json`; the fitted predictor selects required named columns and ignores extras. Do not rename, delete, or edit bundle files before loading, because integrity verification checks the saved manifest.

The bundle includes the trained pipeline, task/schema, report, routing decisions, Optuna records, trial trace, leaderboard, required runtime source, package versions, and a SHA256 manifest. It does not copy the original training files. Some estimators, such as nearest-neighbor or support-vector methods, retain training examples or support vectors in fitted state; the bundle is not a privacy guarantee. Joblib uses Python pickle serialization, so load model bundles only from trusted sources. The web interface does not execute uploaded model bundles.

## Read the results correctly

**Selection validation** is the score used to choose the pipeline. Reusing these folds to screen, tune, and select creates selection bias; the winning score is not an untouched estimate of generalization. Pooled out-of-fold diagnostic metrics can differ from the selection objective, which is averaged over folds. One-fold screening rows have a different role and should not be compared as final performance claims.

After freezing a model, upload an independently held-out labelled file through **Use your model → Evaluate with separate labelled data**, or use `score`. The application states that the file must have been kept out of training and development; it cannot prove its history. Repeatedly inspecting a test set and changing the search in response makes that set development evidence.

If the selected model is the baseline, the run has not established a stronger predictor. If no complete candidate satisfies the resource/task constraints, training reports failure rather than exporting an incomplete candidate. Inspect `search_trace.json`, `leaderboard.csv`, `routing.json`, and report warnings to distinguish weak signal, unsuitable representation, a restrictive shortlist, failed optional backends, and exhausted resources.

Requested model-size and latency limits are checked against measured completed candidates. Latency is measured on the current machine using warmed batches, so it is not a deployment latency guarantee. Resource enforcement uses process monitoring and termination, not an operating-system quota; startup, cleanup and platform scheduling can introduce overhead. A short budget may produce only a baseline or no feasible model.

Matching a published model requires a comparable dataset version, training/test split, information boundary, metric, preprocessing, tuning protocol, and compute budget. This release's architecture and generated examples do not establish universal benchmark parity. Historical v0.12/v0.13 performance reports keep their original scope and are not v0.14 evaluations.

## Source map and compatibility

| Component | Source |
| --- | --- |
| Main application | [app.py](app.py), [dashboard.py](paretosignal/automl/dashboard.py) |
| CLI and public API | [cesr.py](cesr.py), [cli.py](paretosignal/automl/cli.py), [package exports](paretosignal/automl/__init__.py) |
| Task and data interpretation | [intake.py](paretosignal/automl/intake.py), [data.py](paretosignal/automl/data.py), [llm.py](paretosignal/automl/llm.py) |
| Catalogue and representations | [registry.py](paretosignal/automl/registry.py), [representations.py](paretosignal/automl/representations.py) |
| Router and search | [routing.py](paretosignal/automl/routing.py), [engine.py](paretosignal/automl/engine.py) |
| Equations and model export | [symbolic.py](paretosignal/automl/symbolic.py), [artifacts.py](paretosignal/automl/artifacts.py) |

The previous application is preserved as `legacy_app.py`:

```bash
python -m streamlit run legacy_app.py
```

Existing research commands, including `blind`, `blind-legacy`, `run`, `evaluate`, `recordings`, and `profile`, remain available through `cesr.py`. Their historical protocols and output formats are separate from the new `train` workflow. Read [README_LEGACY_THROUGH_V0_13.md](README_LEGACY_THROUGH_V0_13.md) and [README_CESR_V0_13.md](README_CESR_V0_13.md) for those versions; historical default-install instructions do not describe v0.14.
