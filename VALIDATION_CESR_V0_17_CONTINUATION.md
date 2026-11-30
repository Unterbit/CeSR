# CeSR v0.17 development continuation: validation report

**Status: incomplete v0.17 development, not a production release or a quick updater.** This report describes the continuation from the previously saved development snapshot. The detailed earlier baseline and its initial results remain in `VALIDATION_CESR_V0_17_DEVELOPMENT.md` and `reports/v17_development/`.

## Version / source revision

Base: the previous development snapshot, built from the supplied `CeSR_v0_16_Model_Studio.zip`, SHA-256 `1f56d726bb1a77741080899c8d3e8b22bad67ed740c22d9422874ea205a96e44`. The package version is intentionally still `0.16.0`; the code is not a completed 0.17 release. The source and full validation receipts are included in the development archive. Historical v0.15/v0.16 results were not rewritten.

## Implemented in this continuation

- Version 2 SQLite schema and transactional v1 migration with an integrity-checked pre-migration backup; unsupported future versions rejected. Legacy JSONL import validates and sanitizes training-CV records, deduplicates them, leaves the source unchanged and never invents recipe parameters. CLI management includes inspection, backup, migration, import, purge and dead-owner recovery.
- Trial and fold replay detects conflicting observations; finite scores, expected fold counts, sanitized outcomes and per-trial sampled worker RSS are checked. Explicit recovery refuses live or unverifiable owners and preserves already committed folds.
- Experimental, opt-in neighbor routing uses source-only scaling and normalized within-dataset ranks, with protected exploration slots. New ledger sources must match task/input/metric/split/contract/fold count/software environment; same content, same lineage and unknown lineages are excluded, with at most one portfolio per unrelated lineage. Declared lineage does not prove independence or find all semantic duplicates. Historical parameters are checked against the current suggestion space before they can be enqueued; they are re-evaluated, and prior scores do not become Optuna observations.
- An incumbent recipe is recorded for a matched evaluation and selection policy. If successfully revalidated it competes on current training folds. Exact checkpoint restore and automatic delivery of a previous fitted model remain unimplemented.
- Model Studio controls support on/read-only/off, fresh/warm, and optional neighbors with a dataset-family identifier. The server uses a private workspace path and a SHA-256-bound snapshot frozen at plan review. A changed snapshot is rejected. Backup and confirmed clear are provided; clear checks owners, invalidates Studio review snapshots, and preserves exported bundles and separately saved backups.
- The registered audit protocol now rejects live experience settings because that protocol does not yet bind immutable experience snapshots and lineage exclusions. This prevents the existing audit from silently using a mutable history source.

## Commands actually executed and tests

Environment: Linux x86-64, Python 3.12.14, scikit-learn 1.7.2, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Optuna 4.9.0. The supported scikit-learn was installed in a local directory, referenced by `PYTHONPATH`.

```sh
PYTHONPATH=../supported_deps python -m pytest -q
PYTHONPATH=../supported_deps python -m pytest -q tests/test_experience_studio.py tests/test_experience_continuation.py tests/test_v15_audits.py
NODE_PATH=../ui_deps/node_modules node tests/ui/check_v16_frontend.mjs
python ../continuation_transfer_explore.py
python ../continuation_warm_experiment_final.py
python ../continuation_smoke.py
```

Full supported-version suite: **425 passed, 28 skipped, 13 deselected**, 21 warnings, 70.72 s. The latest focused suite, including a further Studio evaluation-isolation assertion, had **27 passed, 3 deselected**. The DOM workflow script had **40 passed**, using recorded receipts; it is not a real browser layout test. Existing pytest settings deselect marked slow/optional tests; skipped reasons were not individually collected. Unit and integration checks include migration backup/rollback, rejecting unsupported schemas and test fields, idempotent import, matching and exclusions, conflict detection, real dead-owner recovery, four concurrent initial opens and twelve run commits, live-owner purge rejection, verified backup/clear, immutable plan snapshots, actual two-run Studio warm-start, browser-path rejection and audit-experience rejection. These tests are not proof of all possible leakage or concurrency failures.

## Measured development outcomes

The following are synthetic **selection-CV** results; no score is an independent generalization estimate.

### Same-data warm start and v0.16 comparison

Classification, 120 rows, six numeric features, generator seed 104; IID 2-fold CV, fit seed 42; budget 25 s per run, max 12 trials, 8 s per-trial limit, shortlist 4, two finalists, 2,048 MB, one thread, no ensemble or optional signal backends. Scikit-learn 1.7.2.

| Arm | Selected pipeline | Accuracy | Search elapsed | Trials | Failed |
|---|---|---:|---:|---:|---:|
| Frozen v0.16 | raw RBF SVM | 0.9167 | 2.142 s | 12 | 0 |
| Experience first run | raw RBF SVM | 0.9167 | 2.213 s | 12 | 0 |
| Experience warm run | raw RBF SVM | 0.9167 | 1.967 s | 12 | 0 |

The first experience run recorded 12 trials and 24 folds. The warm run found and revalidated the prior incumbent, re-evaluated one warm recipe, queued six compatible parameter sets, recorded 12 new trials and 24 folds, and suppressed four duplicate proposals. The warm arm had the cost of its earlier run in addition to its own allowance, so these are **not equal-total-cumulative-compute results**. Times are single observations, cover the engine's search scope rather than end-to-end bundle generation, and do not establish a speedup.

### Different-dataset transfer

An initial labelled synthetic classification source with declared lineage was trained under a 20 s / 5-trial budget. A second 120-row synthetic classification dataset with a different declared lineage, generator seed 205 and the same split/metric/resource settings was searched with cold and neighbor policies, with a final repeat after adding environment filtering against a frozen read-only history. Cold heuristic and neighbor arms each selected raw Extra Trees at **0.8500 accuracy**, with 5 trials and search elapsed **1.960 s** and **2.174 s**, respectively. One unrelated lineage contributed to six pipeline priorities in the neighbor arm; one unguided exploration slot was reserved and attempted. This shows the routing path works; it does not demonstrate a quality or efficiency improvement and cannot establish negative-transfer risk across a single task.

### Other real bounded smoke runs

Generated grouped and chronological regression and fixed-length univariate signal classification were trained with 15 s / 4-trial budgets, two folds, seed 42. Grouped RMSE was 0.1914; chronological RMSE was 0.2002 with a two-row gap; signal selection-CV accuracy was 1.0000 on an easy generated signal. Each run wrote four trial starts and eight folds. Independent audit recomputation passed both saved group and time memberships; 2 folds were checked in each case. These are generated workflow tests, not benchmark performance.

## Independent evaluation and experience isolation

No sealed independent performance study or credible comparable published-reference comparison was run. One separate labelled-file score call left the SQLite file's SHA-256 unchanged in the previous snapshot. This continuation added an end-to-end Studio evaluation call with a training-file overlap, used only to check that the ledger bytes did not change; that call is not an independent model-performance evaluation. A separate neighbor-guided read-only CLI run also left the database SHA-256 unchanged. Registered audits now fail closed if an experience mode is requested without frozen-audit support. Exact scientific parity and the 5% research objective are untested.

## Migration, compatibility and privacy

Legacy `--history` remains available and conflicts with SQLite experience are rejected. CLI/library experience remains off by default. The Studio interface offers local read/write by default with an off option; existing API clients without the new settings remain off. The v1 database migration was executed on a copy of the earlier experiment database and returned schema 2 with `integrity_check: ok`; a v1 backup was created. No network/shared-filesystem or cross-platform migration was tested. The database and frozen snapshots contain sensitive derived metadata even though raw rows and test outcomes are not intentionally stored. Backups and filesystem snapshots may retain history after clearing.

## Remaining limitations and next work

1. No trusted checkpoint or automatic restoration of the previous fitted incumbent exists. A failed or unaffordable revalidation can still return a worse new model or fail; prior exported bundles are not deleted. Exact resume is disabled. No claim of monotonic test or CV performance is made.
2. Ensemble selection attempts and some parameter-proposal failures are not yet complete trial records; partial failures, cancellation, noncooperating processes, cross-host locks and every write-error path need further coverage. Retrospective source experience lacks a trustworthy lineage when none was supplied and is therefore excluded from automatic transfer.
3. Legacy import does not know exact fold membership/fidelity. Such records are transfer-only priors and cannot be used for exact resume. Snapshot age, prior-support details and all desired progress fields are not fully exposed in Studio.
4. Audit snapshot binding/lineage exclusions, locked independent studies, equal-total-compute continuation comparisons, broad multi-lineage negative-transfer experiments, and the rest of the required scientific-integrity matrix remain undone. Current independent-test isolation checks are narrow, not a full formal audit.
5. No v0.17 full release/quick updater is offered. Additional update and rollback integration, existing-model compatibility, Windows/macOS verification and the remaining release gates must be completed first. Keep the existing v0.16 installation.

Next: implement and test trusted private checkpoint receipts and incumbent fallback under missing/corrupted artifacts, integrate ensemble/proposal evidence, extend the registered audit to frozen experience/lineage exclusions, and run the specified matched-budget and update/rollback studies before labeling this a release. Reproducible scripts, synthetic fixtures, full command output and per-run receipts are under `reports/v17_continuation/`.
