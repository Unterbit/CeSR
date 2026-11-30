# CeSR v0.17 validation and remaining work

## Version / source revision

This is the v0.17 experience-engine milestone built on the supplied v0.16 Model Studio distribution, whose original ZIP SHA-256 was `1f56d726bb1a77741080899c8d3e8b22bad67ed740c22d9422874ea205a96e44`. Historical reports and results retain their original version. The comparison below is a **development experiment**, not an independent scientific benchmark. There is no evidence here that CeSR is within 5% of the best comparable published models.

## Implemented

- `paretosignal/automl/experience.py`, `experience_cli.py`: versioned, local SQLite training ledger; typed and sanitized trial/fold evidence, timeouts and failures, ensemble provenance, decisions and incumbent references; concurrent access, consistent backups, explicit recovery, inspection, purge and v1/v2-to-v3 migrations with pre-migration backup. Legacy JSONL import cannot invent exact identities or results.
- `engine.py`, `worker.py` and related search/identity/routing modules: incremental training events; compatible prior recipes re-evaluated on the current training folds; compatible tuning proposals enqueued; conservative cross-lineage transfer with protected exploration, opt-in and subject to compatibility/exclusions; reporting of provenance and cumulative known time. Evaluation outcomes do not enter the ledger.
- `checkpoints.py`: opt-in, private, authenticated fitted-model/OOF checkpoints for unchanged compatible tasks and policies. Verified old evidence can preserve an incumbent when it cannot be revalidated; restored evidence references the prior trial and is not counted as a fresh fit. Ordinary continuation is warm start, not exact resume.
- Studio and CLI: private workspace history, frozen reviewed snapshots, history controls, optional checkpoint retention, reports, backup and deletion. Registered audits may use a frozen, read-only experience snapshot, with evaluation lineages and training fingerprints excluded. Audit evaluation remains separate and occurs after sealing.
- `scripts/package_v17_release.py` and `scripts/apply_update.py`: checked full and source-only v0.16 update packages, no dependency changes, hash checks, backups and rollback; protect workspaces, models, SQLite and checkpoint directories. `README_CESR_V0_17.md` and `docs/EXPERIENCE_V17.md` explain controls and migration.

## Not implemented / disabled / known limitations

- Exact Optuna sampler/RNG-state resume and bitwise replay are disabled. Recipes are re-evaluated; checkpoints are optional, require matching context and trusted intact local artifacts, and can be rejected. There is no guarantee of preserving an unavailable or unverifiable checkpoint. No automatic promise of monotonic independent-test accuracy follows.
- The implementation records the policy-selected incumbent; a separately maintained best-accuracy incumbent and a dedicated, guaranteed incumbent confirmation budget remain to be completed. A tight budget can therefore prevent revalidation; the authenticated checkpoint fallback is conditional rather than universal.
- The small case-based neighbor prior is experimental, not a trained meta-model. Dataset-family labels require user discipline; semantic near-duplicates cannot be detected reliably by fingerprints alone. Compute added to acquire prior experience is not matched in the comparison below.
- Full public development corpus seeding, publication-comparable references, large multi-dataset matched-compute studies, statistical uncertainty and the 5% target assessment have not been completed. Neither accuracy improvement nor attainment of the long-term goal is claimed.
- Linux/Python 3.12 was exercised. Windows/macOS native execution, a live rendered browser session, network-filesystem SQLite locking and every optional backend were not exercised. The frontend check is a DOM/workflow test using recorded real API receipts, not a live browser layout test. Training history and opted-in OOF predictions can be sensitive; hashes do not anonymize them. Keep private files and backups protected.

## Migration and backwards compatibility

Existing v0.16 source dependencies are unchanged. Update only a closed installation from the separate Quick Update ZIP; the updater verifies the existing files and environment, makes a source backup, and does not install packages. v1 and v2 databases are backed up before writable migration to schema 3; read-only access to an older schema requires explicit migration. The CLI supports `python -m paretosignal.automl.experience_cli migrate PATH` and `import-legacy PATH HISTORY.jsonl`. Exported fitted models remain separate from history. Rollback restores source files; it does not downgrade a migrated database, which remains preserved and backed up.

A real Linux preview-package update was applied to a clean copy of the supplied v0.16 source with an existing model, dataset, checkpoint sentinel and schema-v2 database. The old model produced byte-identical predictions for 120 rows before and after the update; two existing runs survived migration to v3 with an integrity check and backup; rollback restored v0.16 source and preserved the workspace and migrated database. See `reports/v17_validation/update_preview_result.json`. This is one tested model and environment, not proof that all models or platforms are compatible. The first preview uncovered a false running-app detection; it was fixed, a regression test added, and the corrected update and rollback passed.

## Commands actually executed

Commands below were executed from the v0.17 source tree with its supported environment; `../supported_deps` was an environment-specific directory containing scikit-learn 1.7.2. Use your own installed environment instead of that path.

```sh
PYTHONPATH=../supported_deps python -m pytest -q
PYTHONPATH=../supported_deps python -m pytest -q -o addopts='' -m slow tests/test_experience_checkpoint.py::test_real_oof_ensemble_can_be_saved_and_restored
NODE_PATH=../ui_deps/node_modules node tests/ui/check_v16_frontend.mjs
PYTHONPATH=../supported_deps python scripts/evaluate_v17_development.py --baseline ../baseline/CeSR_v0_16 --output ../v17_final_study
PYTHONPATH=../supported_deps python scripts/package_v17_release.py --baseline ../baseline/CeSR_v0_16 --output-dir ../v17_release_preview_fixed
```

The development script requires an available v0.16 tree, the existing CeSR dependencies, and a fresh output directory; it generates synthetic data and preserves separate run receipts. Its results are not an untouched final benchmark. Unit and integration tests include real workers and private temporary workspaces. The updater integration also used a separate isolated Linux installation copy and the actual packaged updater.

## Tests

The full v0.16 baseline on the supported environment produced 406 passed, 28 skipped, 13 deselected and one failure in `test_plan_copies_test_hash_without_opening_test_and_freezes_settings`: the historical v0.14 fixture omitted its historical 0.005 tolerance while the newer accuracy default differed. The v0.17 historical fixture explicitly declares that protocol tolerance; current accuracy defaults were not relaxed. The full v0.17 suite passed after that correction: **439 passed, 28 skipped, 14 deselected, 21 warnings** in 83.77 seconds. The final receipt is included under `reports/v17_validation/`. Optional-backend/environment tests were skipped and slow tests are excluded by the standard configuration. A separate real ensemble checkpoint slow test passed. The Studio DOM/workflow check reported 40 passing checks and zero frontend runtime errors, using recorded receipts, not a real-browser visual test.

Coverage includes training-fold capture and failure states, identity and parameter validation, read-only frozen snapshots, lineage exclusions, evaluation-path database immutability, schema and legacy migration, concurrent initialization/writes, interrupted-run recovery, Studio cancellation, checkpoint authentication and corrupt-file rejection, prior fallback, ensemble member evidence, updater, rollback, and legacy tests. These tests do not prove all possible inputs or runtimes correct.

## Measured development outcomes

One synthetic classification task, generator seed 125, split seed 7, with 180 training and 60 held-out rows; two-fold training CV; search seed 42; at most eight trials and 20 seconds per arm. Each chose logistic regression. Times below are reported engine search elapsed time, not complete experiment cost:

| Arm | Selection CV accuracy | Held-out accuracy | Trials | Search seconds | Transfer lineages |
|---|---:|---:|---:|---:|---:|
| v0.16 | 0.8333 | 0.8333 | 8 | 3.206 | — |
| v0.17 cold | 0.8333 | 0.8333 | 8 | 2.813 | 0 |
| v0.17 neighbors | 0.8333 | 0.8333 | 8 | 3.197 | 1 |

The history snapshot and arms were frozen and sealed before evaluation in this invocation, but the same synthetic task/test had been inspected in earlier development runs. Treat these as re-evaluated development diagnostics only. One task and noisy runtimes cannot establish superiority, noninferiority or generalization. The prior source-run cost is excluded from the table. Full per-arm provenance, protocol, seals and receipts are in `reports/v17_validation/study/`; the included protocol's absolute paths identify the original environment and must be regenerated for a new run.

A separate actual warm-start development pair (earlier schema-2 implementation) recorded 12 trials/24 folds in each run; the second found 12 compatible prior recipes, re-evaluated one warm-start recipe and enqueued six historical tuning proposals. An ensemble checkpoint development pair (schema 3) recorded 11 individual trials and one two-member ensemble in the first run; on the second run a verified ensemble checkpoint was retained, with 11 fresh individual trials and one explicitly reused observation. The first and second search elapsed times were 5.369 and 5.141 seconds, respectively, cumulative known time 10.510 seconds; selection CV was 0.7556. These are behavior demonstrations, not equal-compute improvement claims. The corresponding reports are in `reports/v17_validation/repeat/`.

## Independent evaluation status, privacy and leakage checks

No untouched independent corpus or publication-matched evaluation has been run for this release. The frozen development audit above is not independent because the dataset had already been inspected. Its train/seal/evaluate order, snapshot integrity checks, content and lineage exclusions and tests of unchanged experience on evaluation check the isolation mechanism; they cannot prove data-lineage declarations correct for future datasets. External test scores and published results are not used for model discovery or persisted as training evidence. Private checkpoint retention is off by default; the SQLite ledger contains training summaries and metadata rather than raw input rows. Clearing Studio history also removes its private checkpoints and reviewed snapshots, while leaving exported model bundles and separately saved backups.

## Observed regressions and fallback behavior

The baseline historical-tolerance failure was corrected as described above. A development study runner initially lacked the multiprocessing `__main__` guard and failed before sealing or evaluation; the corrected runnable script completed. The first packaged update incorrectly considered its own Python inspection process a running server; exact command-token matching fixed it, and the corrected real update, prediction, migration and rollback completed. Frozen SQLite backups now use a standalone journal mode so opening an immutable audit snapshot does not create WAL/SHM sidecars. Missing, damaged, unauthenticated, mismatched or unverifiable checkpoints fail closed and training falls back to available fresh search rather than claiming a preserved incumbent.

## Next milestone / reproducible next steps

Complete separate accuracy-incumbent tracking and guaranteed confirmation scheduling; evaluate robust continuation under varied budgets and interrupted runs. Then implement v0.18 adaptive allocation only with common-fidelity comparisons and protected exploration. Assemble a lineage-deduplicated development corpus and compare cold, neighbors and continuation at matched total compute. Register fresh untouched datasets and comparable published references before testing the 5% objective. Start with the tests and bounded development command above, then follow the registered audit protocol in `docs/EXPERIENCE_V17.md`; choose new lineages and never reuse inspected test sets for a final claim.
