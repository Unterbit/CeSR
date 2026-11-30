# CeSR experience-engine development snapshot (continued)

This is an **incomplete development snapshot**, not the v0.17 release or a verified quick update. It retains the complete v0.16 application. Keep your existing installation and exported models; read `VALIDATION_CESR_V0_17_CONTINUATION.md` for actual tests, measurements, and outstanding release gates.

The Model Studio review screen now offers local learning, read-only history, or off; fresh or warm start; and an experimental, optional neighbor prior. The Studio resolves its database inside its own workspace, freezes a copy at review, and detects a modified reviewed snapshot. It also offers backup and confirmed clear controls. Clear invalidates saved review snapshots and retains exported model bundles and backups saved elsewhere. Derived hashes and aggregates can be sensitive; they are not anonymous data.

Library/CLI callers still default to experience off. The warm option re-evaluates a compatible earlier recipe and may enqueue validated historical parameter values; it does not restore exact optimization state or promise to keep a previous model if reevaluation fails. Neighbor routing requires a dataset family ID to use other known, unrelated lineages. Use the same ID for related cohorts, subsets and versions; unknown lineages are excluded, but not every semantic duplicate can be detected automatically.

Example CLI commands (choose new output folders and a private local database):

```sh
python -m paretosignal.automl.cli train --data train.csv --target outcome --task classification --input-kind tabular --split iid --metric accuracy --goal "predict outcome" --out run1 --experience-mode read_write --experience-path private/experience.sqlite3 --lineage-id dataset-family
python -m paretosignal.automl.cli train --data train.csv --target outcome --task classification --input-kind tabular --split iid --metric accuracy --goal "predict outcome" --out run2 --experience-mode read_write --experience-path private/experience.sqlite3 --lineage-id dataset-family --resume-mode warm_start
python -m paretosignal.automl.experience_cli inspect private/experience.sqlite3
python -m paretosignal.automl.experience_cli backup private/experience.sqlite3 private/backup.sqlite3
python -m paretosignal.automl.experience_cli migrate private/experience.sqlite3
python -m paretosignal.automl.experience_cli import-legacy private/experience.sqlite3 old_history.jsonl
```

`migrate` backs up an existing v1 database before upgrading it. Legacy import only accepts validated training-CV summaries, keeps the source unchanged, and does not invent missing parameter values. For `recover-run`, first inspect the running run ID and use `python -m paretosignal.automl.experience_cli recover-run private/experience.sqlite3 RUN_ID`; it refuses to mark a still-live or unverifiable process interrupted. The CLI `purge private/experience.sqlite3 --yes` clears a standalone database; use the Studio Clear control for a Studio workspace so reviewed snapshots are invalidated.

Exact resume, trusted checkpoint restoration, full incumbent-model preservation, complete ensemble/proposal-failure recording, full cancellation and concurrency coverage, and registered adaptive audits are not implemented. Registered audits reject experience modes until frozen snapshot and lineage controls are implemented there. No generalization gain or published-model parity has been established, and no v0.17 updater is supplied for this development snapshot.
