# Audit evidence layout and portability

This note describes packaging and reading the v0.15 audit evidence. It does not assert that training or evaluation has completed; the final receipts and summaries determine completeness.

## Merge the product and evidence archives

The product archive is `CeSR_v0_15_Model_Studio.zip`; the complete evidence archive is `CeSR_v0_15_Audit_Evidence.zip`. Both use the root folder `CeSR_v0_15/`. The product contains the runnable app, backend source, launchers, documentation, and compact result summaries. Its audit evidence is **summary-only until the evidence archive is merged**.

Extract both archives so these directories are siblings in the **same project folder**:

| Relative path | Purpose |
|---|---|
| `paretosignal/` | Product and numerical backend source |
| `scripts/` | Audit registration, orchestration, and evaluation commands |
| `docs/` | Audit and product explanations |
| `reports/v15_validation/` | Current frozen studies and their outcomes |
| `reports/v13_fresh/sources/` | Publication comparison and data-provenance metadata |
| `reports/v13_fresh/study_plan.json` | Archived original-split TRAIN/TEST identities |
| `benchmark_data/v13_fresh_train/` | Exact labelled TRAIN files |
| `benchmark_holdout/v13_fresh/` | Exact official TEST files |

Extract both ZIPs into the same parent directory and merge their `CeSR_v0_15/` folders. Do not extract the evidence ZIP inside an existing `CeSR_v0_15/` directory, which would add an unwanted nested project folder. Any shared relative file has identical bytes in the two verified archives.

An evidence overlay should add evidence and data, rather than replace current executable source with a different version. The source hashes in the protocol identify the code used for the recorded study.

## What a complete evidence archive retains

Keep the following for each of `primary`, `diagnostics`, and `wind_budget`:

- `protocol.json` and the original configuration under `reports/v15_validation/configs/`.
- Every declared run's start and terminal training receipts, progress events, and any failure log.
- Selected model bundles, full search/routing reports, and retained candidate manifests.
- Every candidate `model.joblib` and `oof.npz` referenced by those manifests.
- `seal.json` and `evaluation_started.json`.
- Every run's `evaluation.json`, scored-model predictions, and retained candidate predictions.
- `summary.json` and `SUMMARY.md`.

Also retain `orchestration_protocol.json`, `orchestration_progress.json`, `all_studies_sealed.json`, and orchestration logs. The orchestration protocol records the driver hash and the rule that all three studies seal before any TEST evaluation.

A manifest alone cannot substitute for a missing model or prediction file. Removing heavyweight candidate artifacts makes the package a **summary-only evidence export**: it may still show the recorded scores, but it cannot pass complete artifact verification or independently reproduce all retained-candidate predictions. Label that limitation explicitly if files are omitted.

A terminal failed training receipt is a valid completed outcome, not a missing result. A started run without a terminal receipt is incomplete. A reference-only run that delivered a baseline can also be terminal while `reference_completed=false`; it must retain its failed reference outcome.

## Creating and checking this release

Run the packager only after all three studies have evaluated and `scripts/analyze_v15_release.py` has generated the completed release analysis:

```bash
python scripts/package_v15_release.py --output-dir /absolute/path/outside/project/cesr_release
```

The output directory must be outside the project, and it must not already contain the named release archives or receipt. This prevents recursively bundling earlier release ZIPs or silently replacing an existing release. The `--check-only` option runs the same completion and integrity checks without creating archives; it also requires evaluation to be complete.

Before opening any benchmark or serialized-model bytes, the script requires both completion flags in `release_analysis.meta`, all 21 terminal evaluation outcomes, and matching study and release-summary denominators. It then verifies the recorded orchestration-driver hash, protocol and seal identities, all frozen source files, receipt/artifact hashes, model and OOF hashes, all analysis input hashes, all 14 official partition hashes, and all 66 distinct publication-source CSV hashes. Evaluation timestamps must follow the last of the three seals. The verifier reads serialized files only as bytes and never loads a model or runs training/prediction.

The product carries all current source/static/tests/docs/launchers, small example tables and generated benchmarks, compact study summaries/configurations/protocols/seals, XML and DOM test receipts, four top-level actual API workflow receipts, the v0.14 public summary, and the comparator metadata. It excludes public partitions, retained audit models and per-run outputs, historical serialized models, unrelated old output trees, local workspaces, caches, environments, package metadata, and old delivery manifests. Historical example documents and tables illustrate capabilities; they are not new v0.15 validation results.

The evidence archive retains the complete three-study trees and the recorded generated-data API workflow, including its workspace and exported bundle. It also contains the seven official TRAIN/TEST pairs, v0.13 source/provenance records and source archives, all 66 referenced publication tables, the v0.13 study plan and primary score CSV, and the v0.14 public protocol/summary. Private caches and temporary files are excluded. Required frozen artifacts cannot be silently omitted by an exclusion rule.

Each archive has its own content manifest (`PRODUCT_MANIFEST_V15.json` or `AUDIT_EVIDENCE_MANIFEST_V15.json`) with exact member paths, sizes, and SHA-256 hashes. The complete ZIP is read back to verify every member's CRC and SHA-256. The external `CeSR_v0_15_Release_Receipt.json` records archive hashes, sizes, file counts, scopes, checks, and whether all shared overlay paths are identical. A manifest omits its own hash to avoid self-reference; the external receipt hashes the manifest and complete archive.

Hash checks establish consistency of the delivered bytes with the recorded identities. They do not reconstruct missing original-author training details, establish predictive equivalence, or substitute for independent replication.

## Authoritative fields for result extraction

| Question | Read |
|---|---|
| How many fits were declared? | `protocol.json → jobs` |
| Did model delivery succeed? | `training_receipt.json → model_delivery_status` |
| Did the requested reference actually finish? | `training_receipt.json → reference_completed`, `reference_status`, `reference_candidate` |
| Which model was delivered? | `evaluation.json → delivered_pipeline` |
| Which model produced the reported score? | `evaluation.json → evaluated_pipeline`, `score_source` |
| Was the point target reached? | `evaluation.json → comparison.reference_met` |
| How broad was completed search? | Receipt's `audit.coverage` and `bundle/candidates/manifest.json` |
| Why did the run stop? | Receipt's `audit.budget` and `bundle/report.json → search` |
| Where did predictions fail? | `evaluation.json → errors`, `overlap`, and prediction CSVs |
| Did another completed candidate score better? | `selector_regret` and `feasible_selector_regret` |
| Was the full denominator preserved? | `summary.json → variants[].reference_denominator` and `registered_runs` |

For reference experiments, `selected_predictions.csv` contains predictions from the frozen requested reference candidate when that is the score source. Its filename does not imply that the ordinary exported model changed. Always use `score_source` and `evaluated_pipeline` in reference-result captions.

Candidate paths are relative to the bundle root. For example, a manifest's `candidates/trial-0000/model.joblib` means:

`reports/v15_validation/<study>/runs/<run_id>/bundle/candidates/trial-0000/model.joblib`

The candidate manifest gives separate SHA-256 values for the fitted model and OOF artifact. The training receipt additionally hashes all bundle files, and the seal hashes the receipt and records its artifact identities. Model hashes identify exact serialized bytes; matching or differing hashes alone do not establish predictive equivalence between separate fits.

OOF arrays contain TRAIN-side validation predictions, masks, encoded labels, and training-row order. They are selection diagnostics, not independent TEST outcomes.

## Compact extraction after evaluation

The following standard-library command prints a compact CSV to standard output. It refuses missing or incomplete study summaries. It reads recorded outcomes only and does not open datasets or run models.

Run it from the merged project folder. In PowerShell, save the Python body as a temporary script and execute it with the CeSR Python environment; the heredoc wrapper shown here is for Bash.

```bash
python - <<'PY'
import csv, json, sys
from pathlib import Path
base = Path('reports/v15_validation')
studies = ('primary', 'diagnostics', 'wind_budget')
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
barrier = read(base / 'all_studies_sealed.json')
assert set(barrier['studies']) == set(studies), 'Missing global seal barrier'
fields = ['study', 'dataset', 'variant', 'role', 'seed', 'status', 'metric',
          'score', 'reference', 'reference_met', 'loss_gap', 'selection_cv',
          'regret', 'feasible_regret', 'full_cv_pipelines', 'stop_reason',
          'unused_search_s', 'fit_export_s', 'reference_completed',
          'score_source', 'scored_pipeline', 'delivered_pipeline']
rows = []
for study in studies:
    directory = base / study
    plan, seal, summary = (read(directory / name) for name in
                          ('protocol.json', 'seal.json', 'summary.json'))
    assert summary['plan_sha256'] == seal['plan_sha256'] == plan['plan_sha256']
    assert len(summary['runs']) == len(plan['jobs']), f'{study}: incomplete outcomes'
    for run in summary['runs']:
        receipt = read(directory / 'runs' / run['run_id'] / 'training_receipt.json')
        audit = receipt.get('audit', {})
        comparison = run.get('comparison') or {}
        scored = run.get('evaluated_pipeline') or {}
        delivered = run.get('delivered_pipeline') or {}
        rows.append(dict(zip(fields, [study, run['dataset'], run['variant'],
            run['role'], run['seed'], run['status'], run['metric'], run.get('score'),
            comparison.get('reference_score'), comparison.get('reference_met'),
            comparison.get('loss_gap'), run.get('selection_score'),
            (run.get('selector_regret') or {}).get('value'),
            (run.get('feasible_selector_regret') or {}).get('value'),
            audit.get('coverage', {}).get('full_cv_unique'),
            audit.get('budget', {}).get('stopping_reason'),
            audit.get('budget', {}).get('unused_s'), run.get('training_wall_s'),
            run.get('reference_completed'), run.get('score_source'),
            scored.get('pipeline_id'), delivered.get('pipeline_id')])))
writer = csv.DictWriter(sys.stdout, fieldnames=fields)
writer.writeheader(); writer.writerows(rows)
PY
```

This is a summary extractor, not a complete cryptographic verifier. Verify hashes against the original manifests and seals when checking evidence integrity. The original environment's `verify_seal()` performs the full registered source/environment/artifact checks before evaluation.

## Moving a frozen study to another machine

The registered protocol contains absolute paths from the original execution machine. Its hash also incorporates those strings and the original environment. Do not rewrite the original protocol to make its paths local: that would change the frozen experiment identity.

The configurations under `reports/v15_validation/configs/` retain project-relative data paths. To reproduce a study on another machine:

1. Merge the product and complete evidence archives, including original data and provenance.
2. Use the intended CeSR dependencies and record the machine/environment you actually run.
3. Register a **new** study from the original configuration into a new directory.
4. Train, seal, and evaluate that new study. Keep its results separate from the archived execution.

For example:

```bash
python scripts/audit_v15.py register --config reports/v15_validation/configs/primary.json --output reports/reproduction_primary
python scripts/audit_v15.py train --output reports/reproduction_primary
python scripts/audit_v15.py seal --output reports/reproduction_primary
python scripts/audit_v15.py evaluate --output reports/reproduction_primary
```

The configuration records a concurrency ceiling, but the ordinary CLI training command is serial. A serial reproduction has different contention conditions from the original two-worker orchestration. Record that difference rather than describing the runtime environments as identical.

For multiple related studies, wait until **all** registered studies have terminal training outcomes and seals before opening any of their TEST partitions. The release orchestration driver enforces that global ordering on its normal evaluation path.

The driver's `evaluate` phase creates seals exclusively, so it is intended for the first transition into evaluation. If evaluation is interrupted after seals already exist, first verify that the global all-studies barrier is complete, then resume the individual `audit_v15.py evaluate --output ...` commands. Do not delete or overwrite seals just to rerun the driver.

## Interpretation limits

- These public tasks are development re-evaluations, with one declared training seed.
- Repeated runs on the same dataset and seed do not increase the independent-task denominator.
- The legacy comparison uses v0.15 source and candidate coverage with the legacy allocation policy.
- Reference defaults do not establish exact publication-recipe reproduction.
- A missing or timed-out reference remains unsuccessful even if a baseline was exported.
- Retrospective candidate winners diagnose selection gaps; they never replace the TRAIN-selected model.
- Raw regret score-entry counts can include the selected model and its retained copy. Use manifests or distinct identities for trained-model counts.
- Public evaluation units are unspecified, so the current public reports do not claim IID-row confidence intervals or significance against scalar publication points.
- Backend warmup, shared resource contention, and fixed time limits can change which candidates finish. A single comparison is not a general speedup or universal accuracy guarantee.

See `docs/AUDIT_GUIDE_V15.md` for the full metric, gap-decomposition, status, and inference rules.
