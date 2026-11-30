# CeSR 0.14 architecture

CeSR turns a labelled table or a collection of fixed-length univariate signal windows into a fitted predictive pipeline. The primary entry point is **CeSR Model Studio** (`app.py`); the same workflow is available through `cesr.py train` and the `paretosignal.automl` Python API.

This release implements the proposed architecture. Its search performance is measured separately from whether the software works. A larger catalogue does not guarantee that the chosen model will match the strongest published result on every dataset.

## Components and boundaries

| Component | Implementation | Responsibility |
|---|---|---|
| Task intake | `intake.py`, `llm.py`, `contracts.py` | Convert a goal and schema into an explicit task, objective, validation boundary and constraints. Explicit user choices take precedence. |
| Data loading and profiling | `data.py` | Read supported labelled files, exclude metadata/targets, preserve raw values for fold-local preprocessing, measure training-data characteristics. |
| Pipeline registry | `registry.py`, `representations.py`, `symbolic.py` | Define executable learner/representation combinations, compatibility rules, defaults and conditional parameter spaces. |
| Routing | `routing.py` | Rank compatible candidates from data characteristics and optionally other datasets' local training-CV experience; retain exploration. |
| Search controller | `engine.py` | Share a time and trial budget across a baseline, anchor, inexpensive screening, complete validation, Optuna tuning and an optional ensemble. |
| Validation and objectives | `validation.py`, `metrics.py` | Give every candidate the same explicit folds and objective; preserve group or time boundaries; keep probability and decision-score semantics distinct. |
| Worker control | `resources.py`, `worker.py` | Isolate fitting, enforce trial deadlines, monitor process-tree memory, collect fold progress, refit and verify saved models. |
| Model delivery | `models.py`, `artifacts.py` | Preserve preprocessing, label mappings and input schema; export a fitted model, provenance, reproducible prediction runtime and integrity manifest. |
| Product surfaces | `dashboard.py`, `cli.py` | Expose the same engine through a graphical interface and scriptable commands. |

## A training run

1. **Interpret the request.** The default local parser handles task, target, signal/table meaning, objective, group/time roles, equation preference and simple resource requirements. It shows assumptions and stops on unresolved requirements that would change validation meaning. An optional loopback Ollama adapter receives only the goal and column schema. It requires an independently installed local model; no language model is bundled.
2. **Inspect training data.** Profiling uses only the supplied training examples. It records dimensions, missingness, categorical structure, target balance and relevant signal summaries. Identifiers, timestamps and truth columns have separate roles. Exact copies of the target are rejected as predictors.
3. **Fix validation before fitting.** Classification uses stratified IID folds when appropriate; repeated entities use group-disjoint folds; future-oriented tasks use chronological folds with a configurable row gap. The exact membership and its hash are recorded. Preprocessing is fitted within each fold. CeSR does not silently relax group/time boundaries when validation is impossible.
4. **Build the compatible pool.** The catalogue contains 393 templates: 324 core and 69 optional. A template is a task, representation and learner combination. It is not a separate invention or hyperparameter trial. Missing optional packages and incompatible candidates are recorded with reasons.
5. **Route and explore.** The cold-start router is an explicit heuristic. When local experience exists, compatible training-CV results from other dataset fingerprints can adjust ranks. Reordered copies of the same training dataset are excluded. Family and representation diversity plus seeded exploration keep the shortlist from being just the top keyword matches. A uniform-routing mode supports controlled comparisons.
6. **Run staged search.** An explicit baseline and an anchor candidate receive full CV and a full-data refit. Further candidates first receive one-fold, reduced-resource screening. Promoted candidates receive complete CV and refitting. One Optuna TPE study then searches candidate identities and their conditional parameter spaces, with intermediate-fold pruning. The final decision is restricted to completed, export-verified, full-fidelity candidates.
7. **Check an ensemble.** The controller reserves a trial slot and a short export window. An equal-weight combination of up to three distinct learner families is considered only if their aligned out-of-fold predictions improve the declared objective. Classification ensembling requires actual class probabilities. This is model selection on training CV, not an independent test of the ensemble.
8. **Select and export.** A declared practical tolerance allows a simpler model to win a small score tie; an equation preference applies only within that tolerance. Successful candidates have already been fitted on all supplied training data, serialized and checked for prediction parity. The selected pipeline is wrapped with feature ordering and original class labels and exported.

## Supported learning paths

Tables support numerical and categorical columns, fold-fitted imputation, one-hot encoding, scaling and selected dimensionality reduction. The core learners include linear models, support-vector machines, nearest neighbours, Gaussian process/kernel methods, tree ensembles, boosting and small neural networks, subject to task-specific compatibility.

Signals are represented through raw samples, normalization, differences, summary statistics, autocorrelation, Fourier/Welch and time-frequency features, and combined views. Optional wavelet and catch24 views extend these. Optional packages provide genuine ROCKET-family, dictionary, shapelet, distance and interval/rotation-forest methods. The installed adapters are not the complete literature portfolio: ResNet, InceptionTime and Hydra are not included in the new registry.

Equation discovery has three paths: a sparse analytic dictionary, an EQL-style analytic network, and optional PySR symbolic search. The EQL-style implementation is an adaptation, not a claim of exact reproduction of a published reference system. PySR uses Julia for search; its selected expression is converted into a portable NumPy/SymPy predictor. The bundle's formula metadata identifies transformed input coordinates, required preprocessing and any normalization already substituted into the expression. A formula over an imputed statistic or encoded category must not be presented as a formula over an untreated raw CSV column.

## Resource and performance design

- One controller owns the shared search budget; each nested optimizer does not get a fresh full budget.
- A persistent spawned worker loads the dataset once and limits native numerical-library threads.
- A fold-specific feature cache can reuse fitted preprocessing when inputs and transformer parameters match.
- Screening and early termination reduce compute spent on weak candidates, while exploration limits premature exclusion.
- The parent monitors worker and descendant RSS. This is a sampled memory limit, not an operating-system address-space guarantee.
- Trial deadlines include worker startup, fitting, validation prediction, refitting and model export. Setup, serialization, cleanup and reporting can introduce a small end-to-end overrun; the search does not promise a hard real-time response.
- Latency constraints use the median of three warmed prediction batches on the training host. They are measurements on that host, not deployment-service guarantees.

The application and orchestration remain Python to reuse the existing project and mature modelling interfaces. Numerical kernels use their underlying compiled implementations. Julia is optional behind PySR. This release is not a wholesale Julia rewrite, and there is no measured claim that rewriting the controller alone would improve predictive accuracy or search throughput.

## Experience and evaluation

Local history stores dataset metadata and completed training-CV candidate results, not raw rows or held-out test scores. It excludes the current dataset fingerprint and can exclude related source groups when that identity is supplied. A content fingerprint does not discover every possible patient, source or benchmark relationship; dataset-family independence still needs deliberate evaluation design. The history is initially empty, so the shipped product is not a pretrained universal model-selection system.

The selected CV score has participated in screening, tuning and model choice. It is explicitly labelled **selection CV** and can be optimistic. A separate labelled file can be scored after training with the frozen model. CeSR checks schema and label compatibility but cannot determine whether the user previously inspected that file or used it during development.

The public seven-task v14 protocol uses the original official train/test assignments and published point-score references retained from v13. Those task outcomes were already exposed in earlier development, so every v14 result is labelled **development re-evaluation**. All training receipts and model identities must be sealed before the harness opens any TEST file. Source changes invalidate the registered run. Failures remain in the denominator. Point-score comparisons do not establish statistical equivalence, superiority across random seeds or state-of-the-art performance.

## Deliverable model

A model ZIP contains the fitted preprocessing and learner, feature schema, label map, report, candidate trace, routing decisions, Optuna history, package versions, standalone prediction script, runtime source and SHA256 manifest. Symbolic results also include equation details. Both model parameters and required preprocessing are frozen: prediction does not refit.

Training data files are not copied into the bundle. Some estimators, including nearest-neighbour and support-vector methods, retain training examples or support vectors as part of the fitted model. The bundle uses Python pickle/joblib serialization and must only be loaded from trusted sources. Hash verification detects accidental modification; it does not make an untrusted pickle safe.

## Explicit scope limits

This version supports supervised single-target classification and regression on tables and fixed-length univariate windows. Multichannel or irregular signal ingestion, automatic segmentation of continuous streams, automatic forecasting-horizon/lag construction, survival analysis and combined new-group-plus-future validation are not implemented. Forecast-style tables must already have correctly aligned predictor and target times. Small datasets can make rankings unstable even when the workflow is technically correct.

Core functionality, optional adapters, interface behavior and public predictive results are different evidence categories. The release validation records them separately in `reports/v14_validation/`.
