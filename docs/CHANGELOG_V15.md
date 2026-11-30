# CeSR v0.15 changes

This record describes implemented behaviour. It does not claim that the new search consistently matches or exceeds a published reference; that is a separate empirical requirement measured by the registered audits.

## Product workflow

- `app.py` now starts a local FastAPI application at `127.0.0.1:8765`, with bundled browser assets and no frontend build step.
- The prior Streamlit dashboard is available through `research_app.py`.
- The input workflow shows editable target/task/input roles, objective, validation boundary, predictor exclusions, assumptions, and blocking questions before fitting.
- Reviewed plans have data identities and tokens. Active searches run in an isolated job process; saved runs, predictions, evaluations, and downloads persist under a local workspace.
- Actual fold and trial progress is shown distinctly. The live best selection score includes eligible completed models; preliminary screens and constraint failures remain labelled.
- Separate evaluation of a frozen model adds overlap diagnostics and class/regression error analysis. Supplied reference scores do not enter training.
- CSV structure and category-label identity are checked; NPZ group/time metadata is reflected in interpretation; unlabelled `.ts` files can be predicted.

## Search and model coverage

- `coverage_first` is the default engine policy. Diverse protected anchors receive complete-evaluation opportunities before unrestricted tuning consumes the budget.
- Shared wall limits, per-trial ceilings, and explicit configuration caps remain binding. Diagnostics report allocations, incomplete folds, stop reason, and unused search allowance.
- Tuning uses per-pipeline Optuna studies. Unrelated families are not discarded by cross-family median pruning in the new policy.
- An explicit zero tolerance selects the minimum completed eligible CV loss without imposing a hidden one-observation allowance. Studio uses zero.
- Small complementary weighted ensembles use aligned OOF predictions, preserve weights in the exported model, and require an improved eligible result.
- Six optional real adapters add FreshPRINCE and TSF regression, Hydra and MR-Hydra classification, and ResNet and InceptionTime signal classification. Dependencies and compatibility restrictions are explicit.
- The catalogue grows from 393 to 399 task–representation–learner templates. These counts describe templates, not distinct scientific algorithms or fitted trials.
- Legacy allocation remains selectable for same-version ablation. Fixed portfolios support explicit candidate recipes and report missing optional recipes without silently substituting another method.

## Audit evidence

- Run audits separate installed compatibility, attempted pipelines, full-CV completions, feasibility, failure phases, and stopping.
- Optional retained candidates include wrapped fitted models, OOF data, parameters, trial IDs, and hashes before evaluation.
- Registered studies freeze protocol/source/environment identities and require terminal training outcomes before sealing and TEST evaluation.
- Independent evaluation preserves the TRAIN-only selected model while computing retrospective finite-pool selector regret separately.
- Publication architecture availability, recipe reproduction, delivered-model success, and reference experiment completion are distinct report fields.

See [AUDIT_GUIDE_V15.md](AUDIT_GUIDE_V15.md) for exact protocols, denominators, and evidence limits. Generated execution tests and single-epoch deep checks establish integration only. Previously exposed public datasets remain development re-evaluations.

## Installation and compatibility

- Core remains the default installation. TensorFlow, Torch, Julia, and language-model weights are not core downloads.
- Installers add explicit `reference`, `hydra`, `deep`, and `signal-extra` modes alongside `signal` and `symbolic`.
- A working project `.venv` is reused. Incompatible or incomplete environments are left intact. Upgrades preserve data and saved runs; pip can update required package versions.
- Both launchers start `app.py`, honour an explicit `CESR_PYTHON`, and forward `--port`/`--no-browser`.
- Installer mode `full` preserves its prior `signal` + `symbolic` meaning; it is not shorthand for all current extras.
- CLI defaults remain separate from Studio presets. Reproducible comparisons should set time, trial count, folds, and selection tolerance explicitly.

The control plane remains Python; Julia is used through optional PySR. Native Windows/macOS execution and live browser layout validation are not established by the current Linux checks. See the [installation guide](INSTALLATION_V15.md) and [interface validation](FRONTEND_V15.md).
