# M6 local synthetic evidence seeding

Forge's local queue can seed CeSR's private experience ledger from the approved synthetic development catalogue and explicitly reviewed public inputs. It runs the real CeSR engine, keeps each job's ledger and verified model in its own local workspace, and never downloads a dataset or uploads a contribution as part of seeding. The synthetic catalogue is limited to three explicitly defined classification datasets; the public input list is limited to eight reviewed OpenML files. This is not a general public-dataset importer or a trained learned-v2 controller.

Each manifest entry must name an approved catalogue ID and exactly match its fixed generator, seed, row count and feature count. Only `meta_train` and `development` roles are accepted. The worker independently validates the job and regenerated training fingerprint before training. The queue binds each job to its canonical specification, source digest, selected Python/library environment and registry identity; it refuses changed jobs, source or environment and verifies the completed worker receipt before marking a job successful. The public contribution projector separately verifies the approved content fingerprint. These digests are integrity and provenance checks, not anonymization or proof of scientific validity.

The source digest now covers the CeSR Python sources, Forge queue and worker, catalogue and `pyproject.toml`; the environment digest covers selected core package versions, Python and platform, not every dependency or hardware detail. Pending jobs created under an earlier source identity are not silently run with the new code: the existing queue records them as `source_changed`. Re-enqueue the reviewed manifest to create jobs for the current source; old entries and artifacts remain. Repeated identical enqueue requests do not duplicate jobs. `--resume` recovers interrupted jobs whose owners are gone; it does not automatically rerun jobs marked failed.

## Preview and run

From the existing source environment, choose a new private local workspace:

```powershell
.\.venv\Scripts\python.exe -m forge.cli enqueue --workspace .local-validation/NEW_SEED --manifest forge/benchmarks/synthetic_development.json --budget 12 --seeds 1 --threads 1 --max-datasets 2 --dry-run
.\.venv\Scripts\python.exe -m forge.cli enqueue --workspace .local-validation/NEW_SEED --manifest forge/benchmarks/synthetic_development.json --budget 12 --seeds 1 --threads 1 --max-datasets 2
.\.venv\Scripts\python.exe -m forge.cli run --workspace .local-validation/NEW_SEED --max-hours .03 --max-jobs 2
.\.venv\Scripts\python.exe scripts/check_m6_seed_evidence.py --workspace .local-validation/NEW_SEED --out .local-validation/NEW_SEED_SUMMARY.json
```

The dry run validates and reports the planned jobs without creating the workspace. Repeat `--exclude-catalogue-id ID` when a catalogue lineage must be protected; unknown IDs are rejected. `--max-datasets`, `--max-jobs`, per-job search budget, thread count and queue time limit bound the work, while startup, cleanup and saving can add overhead. Do not treat a declared development role as proof that an independently held-out dataset is unrelated. Keep protected lineages out of the manifest and exclusions under the study protocol.

## Windows development check

On 2026-12-01 two 12-second-budget jobs for `dev.synthetic.001` and `.002` completed locally. Each produced seven eligible full training-CV trials and a verified model; the independent checker reloaded each model and made 130 predictions. The selected logistic and Gaussian naive Bayes models recorded training-CV accuracy 0.8615 and 0.8923. Their actual queue elapsed times were 7.532 and 7.453 seconds. Re-enqueuing the same jobs added zero jobs. No independent test, contribution, network operation or new release was used.

The first two attempts failed when model-runtime copies exceeded the Windows path-length limit in the deep workspace. Bundle save/load now uses extended-length Windows filesystem paths for deep locations; a real export, reload and manifest-integrity test passed, and the jobs then succeeded in the same workspace under the new source identity. The two failed attempts are preserved in the queue. The sanitized summary is `reports/collective_pilot/m6_forge_seed_development.json`.

The Forge, contribution projection, model-engine and experience-continuation regression command returned 53 passed. Tests include manifest identity changes, locked roles, dry-run isolation, exclusions, changed source or environment, tampered jobs and receipts, a real bounded seed job, and Windows long-path export and reload.

The two catalogue IDs are variants of the same synthetic generator. The readiness check conservatively counts them as one generator family, below the specification's suggested 50 distinct development lineages for activation; this grouping does not itself prove independence. Existing local neighbor routing relies on declared lineage identifiers, so operators must exclude related variants together. Broader licensed development-data acquisition, lineage-disjoint meta-validation, safe snapshot lifecycle and independent studies remain outstanding; no generalization or performance improvement is claimed.

## Bounded OpenML development acquisition

The owner separately authorized acquisition of at most ten public development datasets and 100 MB. Three individually reviewed OpenML version-1 files were obtained, totaling 31,543 bytes: [Iris](https://www.openml.org/search?id=61&status=active&type=data), [Wine](https://www.openml.org/search?id=187&sort=runs&type=data), and [Seeds](https://www.openml.org/search?id=1499&sort=runs&type=data). OpenML describes these copies as Public. The corresponding UCI source pages state CC BY 4.0 and list attribution for [Iris](https://archive.ics.uci.edu/dataset/53/iris), [Wine](https://archive.ics.uci.edu/dataset/109/wine), and [Seeds](https://archive.ics.uci.edu/dataset/236/seeds); the local manifest and sanitized receipt preserve citations and links. OpenML's license label does not by itself establish the chain of rights for every derived copy.

`scripts/acquire_m6_openml.py` allows only these pinned OpenML file IDs and HTTPS hosts, limits each file to 1 MiB, checks the provider's published MD5 and records a SHA-256. It creates a new directory and never executes downloaded code. `scripts/seed_m6_openml.py` rechecks the pinned data bytes, parses the numeric features and nominal target, and runs three bounded local training-CV searches into a new private ledger. All rows of each dataset are designated meta-training development data, not held-out evaluation. It does not merge the resulting ledger into Forge or create a distributable policy. The local acquisition and seed scripts are not yet a resumable general-purpose public-data pipeline.

The actual local seed run used a 20-second search allowance per dataset, three folds, seven trials and one thread. Three runs completed with 21 full training-CV trials; every exported model passed prediction reload verification. Iris, Wine and Seeds recorded 0.9533, 0.9832 and 0.9238 training-CV accuracy, respectively. These numbers are descriptive integration evidence and not independent generalization results. The sanitized provenance and timing receipt is `reports/collective_pilot/m6_openml_development.json`; the source files, models and SQLite ledger remain in ignored local storage. The new source and existing synthetic seed ledger are separate. Even counting the three declared public families and the one conservative synthetic generator family, support remains far below the suggested 50 development lineages, and related or overlapping datasets require explicit exclusion from every future evaluation.

From the source root, use fresh private directories:

```powershell
.\.venv\Scripts\python.exe scripts/acquire_m6_openml.py --out .local-validation/NEW_OPENML_DATA
.\.venv\Scripts\python.exe scripts/seed_m6_openml.py --data .local-validation/NEW_OPENML_DATA --out .local-validation/NEW_OPENML_SEED --budget 20
.\.venv\Scripts\python.exe scripts/check_m6_openml_neighbors.py --data .local-validation/NEW_OPENML_DATA --experience .local-validation/NEW_OPENML_SEED/experience.sqlite3 --out .local-validation/NEW_OPENML_COMPARISON --budget 30
```

An exploratory leave-one-family-out comparison used the three-family ledger as a frozen read-only snapshot. For each target, neighbor guidance excluded its declared family and content fingerprint; two other families were eligible. Each cold and guided arm used the same 30-second search allowance, seed, thread count and candidate set, and the order was alternated. All six fits, confirmation audits and exported-model reload checks completed. Saved report hashes confirmed identical discovery and confirmation folds within each pair. Cold and guided selected the same model and confirmation-CV score for each dataset: Iris 0.9667, Wine 0.9831 and Seeds 0.9571. The frozen snapshot hash stayed unchanged. This is a small, previously observed development set, not an independent study or evidence of improvement; a matched allowance also does not establish identical physical compute. Receipt: `reports/collective_pilot/m6_openml_neighbor_development.json`.

## Forge queue for reviewed public inputs

Forge can now queue the same three pinned files without network access. It verifies the file SHA-256, schema and training fingerprint before enqueue and again in the worker. It copies approved inputs into a private workspace, binds the dataset, code and environment identities into each job, supports the existing idempotent enqueue and interruption recovery, and verifies each completed receipt. Jobs use isolated experience ledgers. A separate local snapshot command combines verified job evidence into a new ledger; a general-purpose public dataset importer remains unimplemented. These datasets are local development inputs and cannot use the pilot contribution preview.

```powershell
.\.venv\Scripts\python.exe -m forge.cli enqueue-openml --workspace .local-validation/NEW_FORGE --data .local-validation/NEW_OPENML_DATA --budget 12 --max-datasets 3 --dry-run
.\.venv\Scripts\python.exe -m forge.cli enqueue-openml --workspace .local-validation/NEW_FORGE --data .local-validation/NEW_OPENML_DATA --budget 12 --max-datasets 3
.\.venv\Scripts\python.exe -m forge.cli run --workspace .local-validation/NEW_FORGE --max-hours .04 --max-jobs 3
.\.venv\Scripts\python.exe -m forge.cli status --workspace .local-validation/NEW_FORGE
.\.venv\Scripts\python.exe -m forge.cli snapshot-development --workspace .local-validation/NEW_FORGE --out .local-validation/NEW_DEVELOPMENT_SNAPSHOT
.\.venv\Scripts\python.exe scripts/check_m6_forge_snapshot.py --experience .local-validation/NEW_DEVELOPMENT_SNAPSHOT/experience.sqlite3 --out .local-validation/NEW_SNAPSHOT_CHECK
```

Use `--exclude-lineage uci.iris` (repeat for other known families) to protect related development inputs. On 2026-12-01, all three jobs succeeded under 12-second search allowances, one thread and three folds, with 21 completed full training-CV trials and verified exported models. Receipts and ledger contents were checked locally; the sanitized summary is `reports/collective_pilot/m6_forge_openml_development.json`. The first new parser test failed because SciPy expected text rather than a bytes stream; it was corrected and the focused tests passed before the real jobs. These jobs are development checks, not independent evaluations.

The Forge, contribution-projection, public-input and research regression run returned 32 passed. In a separate disposable workspace, modifying a staged input after enqueue made the worker fail its checksum before creating an experience database or receipt.

The snapshot command accepts only successful reviewed OpenML jobs with an intact, receipt-bound frozen ledger. It validates job identities, receipt and ledger hashes, dataset lineage and fingerprint, completed-run status, selected model evidence, SQLite integrity and foreign keys. It imports training records and folds but no incumbents, checkpoints, leases or policies; conflicting identities fail the build. The output directory must be new, and a failed build leaves no final `experience.sqlite3`. `--exclude-lineage` protects a whole declared family, and `--max-jobs` bounds the number of included jobs. It is a local development snapshot, not a published seed package or proof that semantic duplicates have been found. Jobs created before frozen-ledger receipts were introduced need to be re-enqueued under the current source identity.

Three new jobs yielded a snapshot with three datasets, 21 trials and 63 fold observations. Excluding Iris yielded two datasets and 14 trials. An independent local synthetic integration run read the three-family snapshot without changing it, reported three source lineages, and reloaded its selected model with identical predictions. Its 0.90 training-CV accuracy is not independent effectiveness evidence. The first three snapshot-enabled jobs failed because the deep Windows backup path left insufficient room for SQLite's journal suffix; a shorter internal filename fixed the issue and the failed attempts were preserved. An initial synthetic-use check launched from standard input also failed because Windows could not spawn its worker from `<stdin>`; the file-based rerun passed. The sanitized receipt is `reports/collective_pilot/m6_forge_snapshot_development.json`.

The final combined snapshot, Forge, contribution projection, public-input and research regression run returned 34 passed. Tests include receipt binding, exclusions, a tampered frozen ledger, a new-output requirement and preservation of the contribution boundary.

## Expanded reviewed inputs

Within the separately authorized limit of ten datasets and 100 MB, five more OpenML version-1 development files were acquired: [Balance Scale](https://www.openml.org/search?id=11&type=data), [Glass](https://www.openml.org/search?id=41&type=data), [Ionosphere](https://www.openml.org/search?id=59&type=data), [Banknote Authentication](https://www.openml.org/search?id=1462&type=data) and [QSAR Biodegradation](https://www.openml.org/search?id=1494&type=data). OpenML labels these copies Public; the linked UCI originals list CC BY 4.0 and attribution. The eight files total 338,944 bytes. Their source identities, original citations, licenses and checksums are in `reports/collective_pilot/m6_eight_family_development.json`. The full data are designated meta-training development data and cannot later serve as unseen evaluation families. Related variants, subject or collection dependencies, and duplicate data may remain unidentified; IID CV is a development approximation, not a claim of independent rows.

```powershell
.\.venv\Scripts\python.exe scripts/acquire_m6_openml_extension.py --out .local-validation/NEW_OPENML_EXTENSION
.\.venv\Scripts\python.exe -m forge.cli enqueue-openml --workspace .local-validation/NEW_FORGE --data .local-validation/NEW_OPENML_EXTENSION --budget 20 --openml-id 11 --openml-id 41 --openml-id 59 --openml-id 1462 --openml-id 1494 --dry-run
.\.venv\Scripts\python.exe -m forge.cli enqueue-openml --workspace .local-validation/NEW_FORGE --data .local-validation/NEW_OPENML_EXTENSION --budget 20 --openml-id 11 --openml-id 41 --openml-id 59 --openml-id 1462 --openml-id 1494
```

The original three IDs remain the default when no `--openml-id` is supplied; explicit IDs can be repeated and family exclusions still apply. Five new jobs completed with 20-second search allowances, and the original three were rerun under the same current environment identity after a scheduler change. All eight current runs completed seven full training-CV trials each and verified their exported models. The combined private snapshot also retains three older compatible-by-schema, but different-environment, historical runs; current routing filters those out. The snapshot contains eight distinct declared dataset records, 11 runs and 77 trials in total. Actual queue elapsed time, source versions and receipts are recorded in the sanitized report.

On the eight-family current-environment projection, the inactive leave-one-family-out quality diagnostic chose an observed best candidate in four of eight folds; the simple source-frequency baseline did so in five. The inactive cost diagnostic had eight completed folds and no recorded timeouts. Neither result establishes a generalization or speed claim; the quality model did not exceed its baseline here, and timeout prediction and calibration remain unvalidated. Eight declared families remain below the suggested 50-lineage activation support and the actual held-out improvement gate.

The Forge, expanded public-input, snapshot and quality/cost research regression returned 30 passed. The earlier 569-test Windows product suite preceded this catalogue expansion; the relevant components were rerun afterward.

The comparison retains failure and fallback outcomes and calculates paired differences only for verified confirmation scores on matching folds. The first test invocation after adding this check failed because an existing oversize-data assertion was accidentally placed in the new test without its fixture; the assertion was restored to its original test before rerunning.
