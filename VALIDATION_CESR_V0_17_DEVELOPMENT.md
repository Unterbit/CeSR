# CeSR v0.17 development snapshot: validation and outstanding work

**Status: incomplete; not a v0.17 release, quick update, or evidence of literature parity.** This report records the checks performed, including limitations and failed release gates. It is not the full test and benchmark matrix requested by the specification.

## Version and source

Starting archive: `CeSR_v0_16_Model_Studio.zip`, SHA-256 `1f56d726bb1a77741080899c8d3e8b22bad67ed740c22d9422874ea205a96e44`. The original source was kept in a separate baseline tree. The development tree retains the application and currently retains project version `0.16.0`; the added code is experimental, not a released `0.17.0`.

The main changes are `paretosignal/automl/experience.py`, `experience_identity.py`, `experience_cli.py`, and changes in `engine.py`, `contracts.py`, `cli.py`; tests are in `tests/test_experience_v17_development.py`. `scripts/validate_v14_public.py` now explicitly preserves the historical tolerance that its test requires, without changing current accuracy-first defaults. The original Model Studio remains present but does not yet use the experience engine.

## Environment and commands actually executed

Linux x86-64, Python 3.12.14, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.7.2, SciPy 1.17.0, Optuna 4.9.0, pytest 9.2.0. scikit-learn 1.7.2 was installed in an isolated local dependency directory; the initial environment had 1.8.0, outside the project's `<1.8` requirement. Both versions were tested, but the table below uses supported 1.7.2. Optional signal/deep/symbolic dependencies were not comprehensively installed or tested.

The supplied spec and source were read before the changes. Tests were run from their respective application roots:

```sh
python -m pytest -q tests/test_automl_routing.py tests/test_automl_engine.py tests/test_v16_search_protocol.py tests/test_v16_selection.py tests/test_v16_intake.py tests/test_v16_update.py
PYTHONPATH=<supported-dependency-directory> python -m pytest -q
NODE_PATH=<jsdom-node-modules-directory> node tests/ui/check_v16_frontend.mjs
```

Actual supported-version full suite: baseline **406 passed, 1 failed, 28 skipped, 13 deselected** in 63.30 s; development tree **412 passed, 0 failed, 28 skipped, 13 deselected** in 65.72 s. The existing pytest configuration deselects slow and explicitly marked optional-backend tests; skip reasons were not captured individually in this run. The baseline failure was `tests/test_v14_public_protocol.py::test_plan_copies_test_hash_without_opening_test_and_freezes_settings`: the archived protocol implicitly inherited a later default of 0.0 while the test expected its 0.005 tolerance. The development tree pins 0.005 specifically in the v0.14 protocol. The baseline targeted suite passed 112; the development targeted suite passed 117. A focused post-fix run passed 49. The existing DOM workflow script passed 40 checks using recorded API receipts; this was not a real browser layout test. All logs are in `reports/v17_development/`.

## Bounded, development-only comparisons

Synthetic classification: `make_classification`, 120 rows, 6 numeric features, random state 104, balanced binary labels. Synthetic mixed regression: `make_regression`, 100 rows, 4 numeric features plus a categorical feature derived from the first numeric feature, noise 8, random state 77. Each search used seed 42, two IID folds, 20-second budget, max 4 trials, shortlist 4, one finalist, 8-second per-trial timeout, 2,048 MB, one thread, no ensemble or optional signal backends. These are tiny smoke runs, not a representative scientific benchmark.

| Dataset / arm | Selected pipeline | Selection CV score | Search elapsed s | Physical trials | Failed |
|---|---|---:|---:|---:|---:|
| Classification / v0.16 | raw logistic | accuracy 0.9000 | 1.866 | 4 | 0 |
| Classification / ledger cold | raw logistic | accuracy 0.9000 | 1.776 | 4 | 0 |
| Classification / warm | raw logistic | accuracy 0.9000 | 2.016 | 4 | 0 |
| Regression / v0.16 | raw ridge | RMSE 8.9156 | 1.863 | 4 | 0 |
| Regression / ledger cold | raw ridge | RMSE 8.9156 | 1.757 | 4 | 0 |
| Regression / warm | raw ridge | RMSE 8.9156 | 1.736 | 4 | 0 |

Each experience-enabled arm recorded 4 trial starts and 8 fold observations; each warm arm re-evaluated one prior recipe and suppressed one in-run duplicate proposal. The regression cold run found zero same-task prior recipes even though the classification ledger was populated. This demonstrates task separation, **not cross-dataset transfer**, which is not implemented. Timings are single observations and exclude final report/bundle saving; they do not establish a speedup. The warm arm had prior paid compute in addition to its own 20-second allowance, so it is not an equal-total-cumulative-compute comparison. The scores are used for model selection and are not independent generalization estimates. No published comparator was used and the 5% objective was not evaluated.

The exact six CLI invocations and generation code are preserved in `reports/v17_development/supported_experiment.py` and `create_development_data.py`. To reproduce the original layout, put this application tree at `CeSR_v0_17_work`, extract the untouched supplied ZIP at `baseline/CeSR_v0_16`, install the supported packages, place the scripts and generated data in their common parent, adjust `PYTHONPATH` in the experiment script to your supported dependency directory, and run `python supported_experiment.py`. Use a fresh directory: output folders and the database must not already exist. Full per-run JSON receipts are included. All inputs and outcomes in this table are development-only.

## Privacy and integrity checks

The `score` CLI was run on a separate synthetic labelled file against the frozen warm classification bundle. The training SQLite file's SHA-256 was `d17217f552caec8e226db7ea0787577e7aa5f2ede390caf763cbb966eb04c877` both before and after that scoring call. This is a narrow immutability check for one path, not an exhaustive audit. New tests exercise read-only opening, future schema rejection, finite values, rejected test-labelled fields, idempotent fold insertion, basic contract identity, fixed-portfolio conflict rejection and snapshot matching. No independent sealed benchmark study was run; the evaluation file is development-only and its score was not used for search changes.

Only training callbacks are connected to the ledger. The ledger stores aggregate profiles, digests, pipeline identifiers, recipe parameters and training CV evidence; raw datasets, OOF arrays, target names and free-text exceptions are not intentionally written. These aggregates and hashes can be sensitive. SQLite uses local WAL and bounded busy timeout; network filesystem behavior, full concurrent-writer behavior and all sidecar permission cases were not verified. No telemetry was added.

## Not implemented / release blockers

- Studio experience settings, workspace-scoped path resolution, reviewed-plan snapshot binding, UI controls and backup/purge integration.
- Cross-dataset neighbor priors, declared lineage handling and exclusions, JSONL migration, duplicate-import handling, validated snapshot lifecycle and purge invalidation.
- Persistent Optuna reconstruction, complete exact configuration identity, checkpoint integrity, exact resume, cumulative wall-budget accounting, durable incumbent artifacts and monotonic incumbent preservation. Warm start re-evaluates one prior recipe; a missing/failed reevaluation can lose the prior incumbent. It does not promise exact resume or retain a previous model.
- Comprehensive lifecycle coverage: ensemble attempts and some failures before worker launch are not yet recorded. A hard kill can leave running rows; safe lease-based recovery, all cancellation outcomes and complete write-failure recovery remain unverified. The initial schema has no migration path beyond rejecting unsupported databases. Do not depend on future compatibility with these experimental databases.
- Full group/time/signal and cancellation smoke matrix, concurrent writers, updater/rollback migration tests, registered study with immutable experience snapshot, complete leakage/integrity adversarial tests, and broader independent-lineage experiments. Unit tests do not establish all of these properties.
- Full source/update release builder and migration scripts: no v0.17 quick updater is supplied because these gates are unmet. Existing bundles and workspace upgrade preservation require additional validation. No cross-platform execution was performed.
- Learned/adaptive scheduling, confirmation, meta-learning and evolutionary discovery belong to later milestones and are not implemented here.

**Next work:** complete trial lifecycle and interruption recovery, establish safe identity and validated checkpoint/incumbent handling, implement and test migrated history and lineage-aware transfer, wire Studio with trusted paths and immutable reviewed snapshots, and then rerun the specified smoke, audit, update and equal-total-compute experiments before producing an installable v0.17 update. Until then retain the existing v0.16 installation and treat this source as experimental.
