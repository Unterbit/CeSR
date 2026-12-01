# Forge local development studies

Forge exposes the existing CeSR registered-audit protocol through separate local commands. These tools are available for M6 development comparisons and later developer work; they do not implement M7 pipeline composition, add an external service, publish a result or approve a release.

```powershell
.\.venv\Scripts\python.exe -m forge.cli study-register --config PATH_TO_REVIEWED_CONFIG.json --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli study-train --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli study-seal --out .local-validation/NEW_STUDY
.\.venv\Scripts\python.exe -m forge.cli study-evaluate --out .local-validation/NEW_STUDY
```

The config is the existing `paretosignal.automl.audit_protocol` format: declare each dataset's task, metric, lineage, TRAIN and TEST paths and precomputed SHA-256 values, evaluation unit, variants, seeds and per-arm budgets. Register a frozen `experience_snapshot` when comparing neighbor-guided arms; the protocol excludes every declared evaluation lineage and training fingerprint from transfer. Unknown semantic relationships still require manual review. The sample configuration construction in `scripts/check_forge_study.py` uses generated synthetic data and matched resource settings.

Registration verifies TRAIN provenance without opening TEST. Training records every terminal outcome, and `study-seal` requires all registered outcomes and verifies model artifacts. `study-evaluate` verifies that seal before opening TEST; training cannot resume after sealing. `study-train --run-id ID` selects an existing registered run; `study-close-interrupted --run-id ID` records an interrupted run as failed rather than silently retrying it. This wrapper uses the same audit implementation as `scripts/audit_v15.py`, including its restrictions: registered arms cannot warm-start the same task, retained-candidate diagnostics are unavailable for confirmation runs, and comparisons do not guarantee equal physical compute merely because allowances match.

Future methods must extend the registered configuration and source-identity coverage when their training code changes; the current protocol hashes the CeSR Python training code and audit runner, not arbitrary external scripts. Never execute an untrusted composition or import arbitrary model objects from a study. Keep fresh evaluation families separate from any seed or development data, preserve failure coverage, and obtain the required separate approval before publishing results or pushing new source.

The bounded smoke check `python scripts/check_forge_study.py --out .local-validation/NEW_FORGE_STUDY` generated a synthetic regression fixture and ran two 25-second-allowance, one-thread variants through all four steps. Both training arms and both evaluation outcomes completed; this is a workflow check, not evidence of independent performance improvement. The integration test also checks that the Forge CLI rejects evaluation before sealing and further training after sealing. The combined Forge, registered-audit and snapshot regression returned 43 passed and three slow tests deselected.
