# CeSR v0.16 workflow

## Review before training

Upload labelled data and describe the prediction. CeSR shows the inferred target, inputs, exclusions, task, metric and validation split. Correct its assumptions. Related people or machines should remain in separate groups when that matches deployment; later observations need a temporal boundary when predicting the future.

Choose priorities and depth, then review the current plan. Training requires its plan token and the original data hash. A changed target, slider or budget needs a new interpretation. During search, the best eligible CV score is selection evidence, not an independent test result.

After training, compare candidates and measured tradeoffs, inspect the audit, and download the fitted bundle. Prediction uses new unlabelled data. Evaluation uses a separate labelled file without changing the trained model; it reports input overlap and error patterns.

## Three measured objectives

Weights range from 0 to 100 and normalize by their sum. At least one must be positive. Moving a slider enables preference mode; Accuracy first restores strict best-eligible-CV selection.

Predictive quality uses the declared validation metric. Prediction speed uses measured milliseconds per row on the training host. Compactness uses serialized estimator bytes. These are not training duration, total peak memory, mathematical description length or interpretability. Existing latency and size limits remain hard constraints.

In preference mode, the quality guardrail applies before weighting. A value of 0.02 means a 2-percentage-point score drop for bounded classification metrics, a 0.02 R² drop, or a 2% relative increase in RMSE/MAE/log loss. A best loss of zero permits no positive loss.

For example, best CV accuracy 0.96 with a 0.02 guardrail permits scores of at least 0.94. Best RMSE 10 permits at most 10.2. The boundary concerns completed validation scores, not future accuracy.

Inside that pool, quality utility falls from 1 at best CV to 0 at the guardrail. Speed utility is fastest eligible latency divided by candidate latency; size utility is smallest eligible size divided by candidate size. Normalized slider weights multiply these values. The selected model maximizes their sum, subject to completion and resource eligibility. The exact calculation and tie-breaks are in the result.

The Pareto view uses CV loss, latency and bytes. A model is Pareto-optimal when no other measured eligible candidate is no worse on every objective and strictly better on at least one. Pareto membership does not imply that it fits the chosen guardrail or priorities. See [the backend specification](docs/SEARCH_AND_PRIORITIES_V16.md).

## Deeper search

Scout, Explore and Deep use backend depths `quick`, `standard` and `deep`; their Studio preset keys remain `quick`, `thorough` and `extended` for compatibility. Caps are in the main README. A custom budget does not silently change the chosen depth policy.

The engine protects diverse full-validation opportunities, opens comparison waves, and tunes promising families. Per-pipeline Optuna studies keep parameter spaces separate. Duplicate proposals reuse recorded results. Preference mode promotes candidates that suit the requested tradeoffs while individual fitting still optimizes the predictive objective.

Starting recipes are bounded by depth: smaller forests, fewer random features and reduced discovery settings for costly optional neural/ROCKET/FreshPRINCE methods. Exact parameters are recorded. A completed discovery recipe is not a reproduced publication recipe. Explicit fixed-portfolio recipes bypass discovery adjustment.

Time, candidate deadlines, configuration caps, compatibility and resources remain limits. Cleanup, reporting and export can add wall time around the search allowance. Partial validation does not become a selectable model. Unavailable, incompatible, unfinished and failed alternatives remain visible.

## Data and interpretation limits

CSV/TSV supports mixed numerical and categorical predictors. NPZ supports arrays and supplied group/time metadata. The `.ts` loader supports fixed-length univariate windows. Image ZIPs compare baseline models on resized RGB pixels. Free-text documents, arbitrary multichannel sequences, detection, segmentation and survival analysis need separate workflows.

The goal interpreter is heuristic and inspectable. It does not perform an unrestricted web search or download an LLM. Julia-backed PySR remains optional; this release is not a Julia rewrite, and its verification did not install or benchmark PySR.

## Saved work and updates

The small updater replaces source in the existing project, checks dependencies without installing them, protects workspace/environment paths, backs up touched files, verifies imports, and rolls back failed writes. See [installation and recovery](docs/INSTALLATION_V16.md).

Old runs remain records of their original version. If an older run lacks preference metadata, the interface does not invent weights or Pareto decisions. Existing fitted bundles retain their recorded dependencies; a source update does not retrain them.

Read [v0.16 validation](VALIDATION_CESR_V0_16.md) for actual outcomes. Generated examples establish execution, and public held-out checks apply to specified splits and budgets. Neither establishes consistent superiority over published models.
