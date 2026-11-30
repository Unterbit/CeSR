# CeSR v0.17: Model Studio and local experience

CeSR compares compatible predictive pipelines on validation folds and exports a fitted model. Version 0.17 adds a local training-experience ledger, compatible recipe warm starts, optional case-based routing, and opt-in incumbent checkpoints. The score used to select a model is training cross-validation evidence; it is not an independent estimate of performance on new data. v0.17 has **not** established performance within 5% of comparable published models.

## Install or update

If you already have v0.16, close CeSR, extract the separate `CeSR_v0_17_Quick_Update.zip` completely, and run `APPLY_CESR_UPDATE.bat` on Windows, selecting your existing CeSR folder. On Linux/macOS run `bash APPLY_CESR_UPDATE.sh /path/to/existing/CeSR`. The updater checks source hashes and your existing Python environment, does not run pip, backs up changed application files, and preserves the workspace, runs, datasets, models and local experience. If you edited source files locally, the updater stops instead of silently replacing them. Use the updater's explicit local-change override only after reviewing its backup behavior.

For a new installation, extract the complete Model Studio ZIP, run `install_windows.bat core` and `START_CESR_WINDOWS.bat`, or on Linux/macOS run `bash setup_unix.sh core` and `bash launch_unix.sh`. See `docs/INSTALLATION_V16.md` for existing installation details and `VALIDATION_CESR_V0_17.md` for what was and was not tested. Windows and macOS were not run in this validation environment.

## Model Studio learning controls

The review screen defaults to using and saving local training-CV summaries. You can select read-only or off; existing library, CLI and audit calls remain off unless explicitly configured. Review freezes the history used by that run. Fresh search does not read same-task recipes; warm start re-evaluates compatible previous settings. Optional neighbors can influence priorities only for other declared, unrelated dataset families; use one family identifier for related cohorts, variants and subsets. Unidentified lineages are excluded, and not every semantic duplicate can be detected. Neighbor routing and its accuracy effects remain experimental.

The **private checkpoint** checkbox is off by default. If you opt in, CeSR saves the selected fitted model and its training out-of-fold predictions in a private local checkpoint. If the same task, ordered data, folds, software, host, selection policy and relevant settings match but the prior recipe cannot be revalidated, CeSR authenticates the checkpoint, checks its training-only evidence and re-verifies the model in a bounded worker before comparing it to new candidates. A corrupt, missing, incompatible, unaffordable or unverifiable checkpoint is not loaded. No guarantee applies when checkpoints are disabled or invalid. This is incumbent preservation, not exact optimization-state resume; exact resume remains disabled.

Training history and checkpoint predictions can be sensitive; hashes are not anonymization. The history backup download contains the SQLite ledger, not model checkpoints. Clear experience requires confirmation, invalidates review snapshots and deletes local checkpoints, while preserving exported models and separately saved backups. Copies, filesystem snapshots and old backups may retain data. Store the workspace on a local filesystem; SQLite WAL and cross-process locking on network drives are not validated. No telemetry or automatic online data downloads are added.

## CLI and migration

```sh
python -m paretosignal.automl.cli train --data train.csv --target outcome --task classification --input-kind tabular --split iid --metric accuracy --goal "predict outcome" --out run1 --experience-mode read_write --experience-path private/experience.sqlite3 --lineage-id dataset-family --retain-checkpoints
python -m paretosignal.automl.cli train --data train.csv --target outcome --task classification --input-kind tabular --split iid --metric accuracy --goal "predict outcome" --out run2 --experience-mode read_write --experience-path private/experience.sqlite3 --lineage-id dataset-family --retain-checkpoints --resume-mode warm_start
python -m paretosignal.automl.experience_cli inspect private/experience.sqlite3
python -m paretosignal.automl.experience_cli backup private/experience.sqlite3 private/backup.sqlite3
python -m paretosignal.automl.experience_cli migrate private/experience.sqlite3
python -m paretosignal.automl.experience_cli import-legacy private/experience.sqlite3 old_history.jsonl
```

Use new output folders. Schema v1 or v2 databases are backed up before a writable v3 migration; read-only users must migrate separately. Legacy JSONL imports retain only validated training-CV summaries and do not invent missing parameters or fold identity. Existing `--history` behavior remains available but cannot be combined with SQLite experience in the same run. For interrupted runs, `recover-run DATABASE RUN_ID` verifies the recorded owner is no longer active before closing the run. Use the Studio clear control for a Studio workspace so frozen review snapshots are invalidated.

A registered research audit can optionally use a single frozen read-only experience snapshot and declared evaluation lineages; it excludes all declared evaluation lineages and training-content fingerprints from transfer. See `docs/EXPERIENCE_V17.md`. Registered fixed portfolios remain isolated and same-task resume/checkpoints are rejected. A protected test split is opened only after all training arms are sealed; use fresh unseen lineages for future final claims.

## Limits

The model selected is the best eligible candidate found under the declared budget, registry, validation and resource constraints. Candidate rankings can be noisy. The existing ensemble chooses weights using training OOF predictions, which are selection evidence rather than independent confirmation. Checkpoint fallback is optional, local and contingent on integrity and compatibility checks. It does not persist Optuna sampler state or provide exact resume. Current tests cover bounded examples, not every possible dataset or operating system. Group/time constraints must be chosen correctly and no clinical claims follow from generic prediction scores. See `VALIDATION_CESR_V0_17.md` for actual scores and remaining work.
