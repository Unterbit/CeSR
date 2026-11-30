# CeSR v0.15: from a reviewed task to a fitted model

CeSR combines task interpretation, data validation, a catalogue of modelling pipelines, bounded training and tuning, and model export. Model Studio adds a local browser workflow with live feedback, saved runs, predictions, and separate evaluation of a frozen model.

Start with [installation and upgrades](docs/INSTALLATION_V15.md). The default launch command is `python app.py`, which serves Studio at `http://127.0.0.1:8765`. The previous Streamlit interface is `research_app.py`.

## A complete first run

1. Open the Studio and choose a generated practice example or upload your labelled file.
2. Describe both the outcome and the deployment setting. For example: “Predict the fault category from these vibration windows. New predictions will come from machines not seen during training, and each fault type matters equally.”
3. Review the interpretation panel. Confirm the target, classification or regression, table or signal input, predictors, excluded columns, validation split, and metric. Explicit controls take precedence over inferred choices. The panel shows assumptions and unresolved questions.
4. Identify the machine, patient, recording, or other group column when related observations must stay together. For later observations, identify the time column and any required gap. Resolve all blocking questions before training.
5. Choose a search preset and start. The reviewed task and dataset hash are frozen for that run. You can stop the search from the interface.
6. Inspect the selected model, its completed selection-CV result, the comparison table, and audit. Download the model ZIP and reports.
7. Use the saved run to predict new inputs. For evaluation, upload a separately held-out labelled file and inspect overall, per-class, or regression-error results. An optional reference score is used only to report the comparison after fitting.

Practice data is generated for learning the workflow. Its scores do not establish benchmark performance. Saved runs persist on disk across server restarts; unfinished training does not automatically resume.

## Describe the prediction boundary

The validation boundary should reproduce the distinction between training examples and the examples the model will encounter.

| Intended use | Choose | Required metadata |
| --- | --- | --- |
| New independent examples from the same population | Independent examples | Correctly independent rows |
| New people, machines, recordings, devices, or sites | Group validation | A group identifier for the independent unit |
| Later observations from an ordered process | Chronological validation | A time column or explicit ordered rows, plus any necessary gap |

Group and time identifiers are excluded from model inputs. NPZ `groups` and `times` arrays are exposed as metadata in the reviewed plan. A requirement combining future-time and unseen-group validation remains unsupported and is surfaced as a question.

Chronological validation assumes the target is already aligned to the future outcome and all predictors were available at the prediction time. CeSR does not automatically create forecasting horizons, lag tables, or purges for overlapping windows. Those preparation choices remain part of the dataset definition.

### Select the objective

Classification objectives include accuracy, balanced accuracy, macro F1, ROC AUC, average precision, log loss, recall, precision, and F2. Regression supports RMSE, MAE, and R². Some objectives require binary outcomes, an identified positive label, or native probabilities; incompatible pipelines are excluded with a reason.

Studio selects the strongest eligible completed CV result under the chosen metric, using a selection tolerance of zero. Latency and saved-model size can constrain eligibility; they are not blended with predictive performance into an opaque weighted score. Exact score ties still require a deterministic choice.

A target such as “high recall” changes the objective; it is not a guarantee that the data support the desired recall. Inspect class-specific errors and confirm performance on representative held-out data.

## Input formats and limits

| Format | Training | Prediction and evaluation |
| --- | --- | --- |
| CSV/TSV | A unique header, one example per row, and one labelled target; mixed numerical/categorical predictors | Required trained feature columns. Labels are optional for prediction and required for evaluation. |
| UCR-style `.ts` | Labelled, fixed-length, univariate windows | Matching windows; unlabelled files are accepted for prediction. |
| NumPy `.npz` | `X` and `y`; optional `feature_names`, `groups`, and `times` | `X` with the same input width/order; `y` for evaluation. Supplied `feature_names` must match. |
| Image ZIP | Supported image files organized in class folders | Images for prediction; class folders for labelled evaluation. |

Studio accepts files up to 32 MiB, with table/array limits of 50,000 rows and 10 million input cells, subject to additional format checks. CSV/TSV rows must match the header width. Blank target values are rejected. Classification label text retains identities such as `01`, `1`, and `NA`.

NPZ uses numerical `X` arrays; `y` can contain numerical outcomes or category labels. Pickle-backed object arrays are not accepted. A single-channel three-dimensional `X` can represent `(examples, 1, samples)` and is flattened to ordered windows; a two-dimensional array can represent a feature table or signal windows according to the reviewed task. Unequal-length, multivariate, or irregularly timestamped signal formats are outside the present signal workflow.

Image support is deliberately a baseline: images are oriented, converted to RGB, resized to 24×24 pixels, and modelled through numerical pipelines. The signal `deep` extra does not turn this into a pretrained vision system. Free-text understanding, object detection, pixel segmentation, unsupervised clustering, multilabel outcomes, survival models, and causal discovery are separate tasks.

Preprocessing is fitted within training folds and saved with the chosen model. Missing-input handling, encoding, scaling, signal transforms, and dimensionality reduction must not be refitted on evaluation data. The loader checks common metadata and exact target-copy leakage, but the user still needs to remove post-outcome information and other unavailable-at-deployment fields.

## Search presets and runtime

| Studio preset | Shared search allowance | Per-trial ceiling | Configuration cap |
| --- | ---: | ---: | ---: |
| Quick | 120 seconds | 60 seconds | 40 |
| Thorough, the default | 600 seconds | 180 seconds | 160 |
| Extended | 1,800 seconds | 300 seconds | 400 |

Each trial is also limited by the remaining shared allowance. A complete evaluation includes the required CV folds, full-data refit, and export checks; startup and compilation can consume much of a short trial. Advanced controls expose time, trial, fold, and memory limits. The local API additionally accepts a worker-thread allowance.

The progress display shows elapsed budget and actual events. It does not predict the percentage of training work complete. Search may stop because of elapsed time, the explicit configuration cap, or an exhausted finite portfolio. Bundle/report packaging and surrounding application work can make end-to-end wall time exceed the engine's search allowance. The audit records stopping reason and unused engine budget.

More search time can complete a previously unfinished candidate or explore more settings. It cannot guarantee a better independent score. Before increasing time, inspect whether the limitation was missing dependencies, compatibility, a timed-out fit, insufficient coverage, a failed export, or unstable validation.

## What the engine does

| Component | Implemented behaviour |
| --- | --- |
| Interpretation | A local deterministic parser combines the goal and schema with explicit controls. Studio does not require a language model. |
| Profiling and compatibility | Data shape, feature types, label structure, signal characteristics, validation policy, and probability requirements restrict eligible pipelines. |
| Routing | Inspectable heuristic priorities choose a finite shortlist. A fresh installation has no pretrained universal model recommender. |
| Coverage-first scheduling | Protects diverse full-CV anchor opportunities, then alternates challengers and tuning. The portfolio uses task/domain information rather than public dataset identity. |
| Parameter search | Per-pipeline Optuna TPE studies share the total allowance. Unrelated families are not removed by cross-family median pruning. |
| Selection | Only completed candidates with the required folds, a verified saved model, and measured feasibility can win. The baseline remains explicit. |
| Optional ensemble | A small complementary portfolio tests equal and bounded pairwise weighted blends on aligned OOF predictions. Only an eligible improved blend is exported. |
| Export | Saves the fitted pipeline, schema, classes, task, report, search trace, runtime source, dependency versions, and integrity manifest. |
| Auditing | Records coverage, configuration outcomes, partial-fold progress, failures, stopping, and selected-model evidence. Registered studies additionally retain candidates for frozen evaluation. |

The primary scheduler is `coverage_first`. A same-version `legacy` policy is retained for allocation comparisons. `fixed_portfolio` evaluates explicit candidate IDs and optional parameter recipes without ordinary screening/tuning/ensembling; it still obeys the budget and cannot promise every requested recipe completes. Missing optional recipes are recorded as unavailable, not substituted under the same name.

The control plane is Python. Numerical libraries and specialist backends perform the fitted computations. PySR invokes Julia-based symbolic regression when enabled and ready. This release is not a Julia rewrite.

### Catalogue and reference coverage

The registry contains **399 task–representation–learner templates: 324 core and 75 optional**. A forest on raw samples and a forest on spectral features are different templates using the same learner family. Repeated parameter trials do not increase the template count.

The six new optional templates are actual library-backed implementations:

| Family | Task | Backend requirement |
| --- | --- | --- |
| FreshPRINCE | Signal regression | aeon and TSFresh |
| Time Series Forest, TSF | Signal regression | aeon |
| Hydra | Signal classification | aeon and Torch |
| MR-Hydra | Signal classification | aeon and Torch |
| ResNet | Signal classification | aeon and TensorFlow |
| InceptionTime | Signal classification | aeon and TensorFlow |

Some backends have internal validation behaviour that is incompatible with strict group/time policy; compatibility checks exclude those routes. Installation does not override that restriction. Deep architectures can require substantially longer fitting and more memory than a short CPU search permits.

An adapter being available establishes an opportunity to train that architecture. It does not prove original-publication preprocessing, hyperparameters, seeds, software, and training procedures have been reproduced. The [audit guide](docs/AUDIT_GUIDE_V15.md) distinguishes architecture coverage, completed training, reference comparison, and recipe fidelity.

### Equation search

Core regression includes a bounded sparse dictionary route and a compact CeSR EQL-style network. The latter is an adaptation rather than an exact reproduction of the original EQL system. Optional PySR provides a real Julia-backed symbolic search.

`symbolic="off"` disables equation families; `"on"` enables applicable equation candidates; `"auto"` uses the task request and feature suitability. Enabling a family does not bypass compatibility, budget, validation, or export checks. The selected saved pipeline remains authoritative when imputation or signal features precede an equation.

PySR's first initialization can download and compile Julia packages. Perform the explicit [backend readiness check](docs/INSTALLATION_V15.md#verify-optional-backends) before expecting it to finish inside an ordinary short search. A compact equation can still extrapolate poorly; evaluate the intended input range separately.

## Saved models, prediction, and evaluation

Studio stores uploads under `workspace/datasets/` and run records, fitted models, predictions, and evaluations under `workspace/runs/`. Set `CESR_WORKSPACE` before launch to choose another directory. The server retains one active search at a time. Cancelled/interrupted runs retain their plan and diagnostics; start a new run to train again.

The model ZIP is intended to keep the fitted preprocessing, estimator, schema, and deployment files together. Through the project CLI:

```bash
python cesr.py predict --model CeSR_trained_model.zip --data new_rows.csv --out predictions.csv
```

Or extract the bundle into its own directory and use its standalone CSV prediction script:

```bash
python -m pip install -r requirements-predict.txt
python predict.py --data new_rows.csv --out predictions.csv
```

Image bundles also contain `predict_images.py`, which applies the saved image-input convention. Use the bundle's `README.txt` for that entry point. Specialist selected models add their runtime requirements, including dependencies of ensemble members. Use the recorded Python/library environment when possible; moving a bundle to another OS is not automatically a verified portability result.

Only open trusted bundles: joblib serialization can execute Python code. The manifest detects changed package files; it is not proof of a trusted author. Raw uploaded files are not copied into the export, but fitted estimators may retain training examples, support vectors, or other sensitive information.

Studio evaluation never refits or replaces the selected model. It warns about exact predictor overlap with training, although absence of exact duplicates cannot prove independence. Keep development/tuning decisions separate from the final evaluation set. Do not repeatedly select new pipelines based on the same test set and describe the result as untouched evaluation.

## Local processing and network use

The supplied launcher binds the service to `127.0.0.1`. Studio's data processing, interpretation, training, and predictions run on the local machine; it does not call a hosted LLM or paid model API. Browser assets are served with the project, without a frontend package build, external fonts, or remote analytics.

Dependency installation can contact package repositories. Optional Julia initialization may download software, and research commands that fetch public datasets can access their sources. Those are separate from the normal local upload/train/predict workflow. Do not expose this local service as a public multi-user deployment.

Uploads and run artifacts remain on disk until you manage that workspace. Protect the workspace and exported models according to the sensitivity of the data. To preserve historical environments, keep older models and their recorded dependency information before upgrading.

Studio leaves search-history learning disabled. The CLI/Python API can use explicit local training-CV history, and the CLI has an opt-in adapter to an already-installed local Ollama model for task-field suggestions. Neither feature is required for the Studio workflow. No LLM weights are downloaded by the core installer.

## Command-line and Python API

The CLI and Studio use the same engine but currently have different defaults. The CLI retains a 120-second budget, 30-second trial timeout, 40 configurations, three folds, and a 0.005 selection tolerance. Studio uses the preset table above and zero tolerance. Set these values explicitly when comparing runs.

```bash
python cesr.py inspect --data train.csv --target fault --goal "Predict fault type on new machines" --groups machine_id
python cesr.py train --data train.csv --target fault --goal "Predict fault type on new machines" --groups machine_id --metric balanced_accuracy --budget 600 --trial-timeout 180 --max-trials 160 --folds 3 --tolerance 0 --out runs/machine_fault
python cesr.py predict --model runs/machine_fault/model --data new_machines.csv --out predictions.csv
python cesr.py score --model runs/machine_fault/model --data independent_test.csv --target fault --out evaluation.json
```

`--out` for training must be a new or empty directory. Use `--input-kind signal_window` for ordered samples across columns and `--input-kind tabular` for a feature table. Add `--split time --time timestamp --gap N` only when the prepared target and input ordering support that validation policy. Use `python cesr.py train --help` for all supported options.

The Python API exposes more audit controls through `SearchSettings`, including `search_policy`, `candidate_ids`, `candidate_parameters`, and `retain_candidates`. These are intended for declared experiments. See `paretosignal/automl/contracts.py` and the [audit guide](docs/AUDIT_GUIDE_V15.md) for fixed recipes and candidate retention. The [local HTTP API](docs/API_V15.md) documents Studio integration.

## Accuracy evidence and current limits

The objective is a TRAIN-only model choice that matches or exceeds an appropriate published reference. This release adds mechanisms to investigate that requirement; it does not make universal reference parity a proven property.

The backend audits ask whether a competitive candidate was available, actually completed, and then selected by training CV. They keep the delivered model separate from the retrospectively best candidate on TEST. A timeout is incomplete evidence, not proof that the model would have won. A reference architecture missing the published point does not establish that the method is incapable under another verified recipe.

Selection-CV is used repeatedly for routing, tuning, ensembles, and final choice. Its best score can be optimistic. Frozen holdout evaluation and, where appropriate, nested or repeated evaluation are needed to assess the complete selection procedure. The current public release studies are development re-evaluations with declared budgets and limited seeds; they do not establish consistency on unseen tasks.

Read [the audit methodology and evidence limits](docs/AUDIT_GUIDE_V15.md), the frozen protocols/results under `reports/v15_validation/`, and [interface verification](docs/FRONTEND_V15.md). Generated adapter checks validate execution and serialization only. Native Windows/macOS execution and live browser layout validation remain unverified in this development environment.
