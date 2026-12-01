# M6 local synthetic evidence seeding

Forge's existing local queue can seed CeSR's private experience ledger from the approved synthetic development catalogue. It runs the real CeSR engine, keeps each job's ledger and verified model in its own local workspace, and never downloads a dataset or uploads a contribution as part of seeding. The current catalogue is limited to the three explicitly defined synthetic classification datasets; it is not a general public-dataset importer, a merged seed corpus, or a trained learned-v2 controller.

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
