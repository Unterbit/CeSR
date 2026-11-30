# Reproducing CeSR v0.13

This package preserves the predictive source, exact public data files, fitted selected models, training out-of-fold predictions, official test predictions, study manifests and analysis. The seven-dataset primary study contains 19 dataset/version runs. Eleven additional v0.13 runs revisit previously exposed development datasets. Keep those two evidence categories separate.

## Environment

The audit used Linux and Python 3.12.14. Create an isolated environment and install the exercised direct versions:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements-tested.txt
.venv/bin/python -m pip install -e '.[blind_signal,analysis]'
source .venv/bin/activate
```

The remaining commands assume this environment is active. On Windows, use `.venv\Scripts\python` and double quotes around the extras expression; activate with `.\.venv\Scripts\Activate.ps1` in PowerShell, or replace each later `python` command with the environment's full interpreter path. Windows execution was not tested natively. `requirements-tested.txt` is the observed direct environment, not a complete cross-platform lock. Frozen study checks also verify the versions of dependencies that determine model behavior. Changing an implementation or such a dependency creates a different experiment; do not rewrite a delivered snapshot to suppress that difference.

The classifier uses aeon 1.6.0 and sktime 0.39.0. Native pycatch22 remains pinned to 0.6.0 because newer definitions would change the extracted feature schema. Candidate code limits numerical threads to one in the benchmark harness; separate processes still consume additional memory. Start a fresh rerun with one or two workers. Compilation and the full nested search can take substantial time.

## Inspect and verify the delivered evidence

Run commands from the extracted project root. The following do not retrain or change selected models:

```bash
python scripts/benchmark_v13.py summarize --out reports/v13_fresh
python scripts/analyze_fresh_v13.py
python scripts/coverage_and_overlap_v13.py
python scripts/verify_v13_statistics.py --suite reports/v13_fresh --out reports/v13_analysis
python scripts/analyze_v13_development.py --out reports/v13_development_runs
python scripts/build_v13_report.py
```

These commands validate bound study identities and reconstruct results from stored official row predictions. They require the matching environment and complete evidence. They may replace derived CSVs, figures and the report with regenerated versions. The primary analysis scripts are scoped to the shipped directories; use the explicit arguments where offered when working with another run.

The coverage/overlap script produces the descriptive portfolio comparison, SwedishLeaf same-model nonmatching-row sensitivity, and ECG probability-score tradeoff. It fits no estimator and leaves the registered official-row scores and statistical family unchanged.

The dataset/version subdirectories contain:

| File | Purpose |
| --- | --- |
| `search.json` | Actual portfolio, objective, complete rankings, split memberships, family choices, weights and fit counts. |
| `cv_predictions.csv.gz` | Training out-of-fold evidence, with row/fold/repeat identifiers. |
| `model.joblib` | Frozen final selected estimator, including any required calibrated ensemble members. |
| `train_complete.json` | Completion record and model/source identity. |
| `evaluation.json` | Selected-model metrics, timings, overlaps and provenance. |
| `test_predictions.csv.gz` | Official test rows in source order, truth and frozen predictions. |
| `test_probabilities.csv.gz` | Available saved class probabilities; their interpretation depends on the selected objective. |
| `train.log` | Warnings and progress, separate from candidate exceptions. |

## Exact data and publication targets

The seven new datasets are ECGFiveDays, SwedishLeaf, CricketX, SonyAIBORobotSurface2, Meat, WindTurbinePower and NaturalGasPricesSentiment. The complete official files are already included. Classification files come from UCR Archive 2018, DOI `10.5281/zenodo.11198697`; regression files come from the original TSER Archive Datasets 2024 release, DOI `10.5281/zenodo.11236865`.

`reports/v13_fresh/sources/data_provenance.json` records exact archive members, source URLs, sizes, CRCs and SHA256 hashes. `scripts/prepare_benchmark_v13.py` documents acquisition through bounded archive byte ranges and the mechanical dataset-selection rules. It is an acquisition program for the original study, not a general dataset-download CLI. Reproduction from the delivered data requires no network download. If reconstructing acquisition from scratch, use an isolated project copy and retain the resulting protocol/provenance; do not run acquisition over an audited release merely to refresh its timestamp.

`reports/v13_fresh/sources/published_comparators.json` fixes the strongest original official-split point score among 40 classification methods or 21 regression methods, with matching source rows. This is a demanding, hindsight-best publication target. It is not a competing train-only selection policy. Do not replace it with a later rerun, a rounded secondary table or a 30-resample average while retaining the same comparison claim.

## Create a separate rerun

A rerun checks computational reproducibility on the same public partitions. Once the published and CeSR outcomes are known, rerunning those partitions is not a new independent validation study.

Create a new output directory containing only copies of the original plan, declared analysis/source inputs, and frozen implementation snapshots. Do not copy trained models, completion flags, seals or evaluation gates. For example, run this Python code from the project root:

```python
from pathlib import Path
import shutil

source = Path("reports/v13_fresh")
destination = Path("reports/my_v13_reproduction")
destination.mkdir(parents=True, exist_ok=False)
shutil.copy2(source / "study_plan.json", destination / "study_plan.json")
shutil.copy2(source / "analysis_protocol.json", destination / "analysis_protocol.json")
shutil.copytree(source / "sources", destination / "sources")
shutil.copytree(source / "frozen_engines", destination / "frozen_engines")
```

The copied plan fixes seed 42, five validation folds, one repeat, three inner folds for v0.13, explicit classification accuracy and regression RMSE. All versions share the same official training files and validation row memberships. v0.11 and v0.12 use flat candidate selection; v0.13 evaluates entire procedures through nested validation. The compute budgets are not equal.

The copied snapshots retain the exact implementation identities referenced by the publication-source record, including their original creation timestamps. The `freeze` command below verifies the existing snapshots against the current code and dependency versions; it does not replace them. Then train all registered choices:

```bash
python scripts/benchmark_v13.py freeze --out reports/my_v13_reproduction --versions v11 v12 v13
python scripts/benchmark_v13.py train --out reports/my_v13_reproduction --versions v11 v12 v13 --workers 2
python scripts/benchmark_v13.py seal --out reports/my_v13_reproduction
```

A modified implementation or dependency set requires a separately registered study with new snapshots and matching publication-source bindings. Do not edit delivered hashes or create new timestamp-dependent snapshots while keeping a source record bound to the original snapshot.

Training can be resumed; completed matching choices are reused. A process may print a job error and finish processing other jobs, so process exit alone is not evidence of a complete study. `seal` requires all 19 registered choices, verifies selected-policy consistency, model/OOF/source identity and identical validation row memberships, and refuses incomplete or mismatched evidence. Inspect unresolved `train_failure.json` records rather than substituting a favorable subset.

## Record the scientific checkpoint, then evaluate

The local gate records that all choices were fixed before test evaluation. It is not a request for external access permission. After a successful seal, create the bound checkpoint in the new directory:

```python
from pathlib import Path
import hashlib
import json

destination = Path("reports/my_v13_reproduction")
manifest_path = destination / "sealed_selections.json"
manifest = json.loads(manifest_path.read_text())
gate = {
    "authorized": True,
    "study_plan_sha256": manifest["study_plan_sha256"],
    "selection_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "engine_snapshot_sha256": manifest["engine_snapshot_sha256"],
    "analysis_source_sha256": manifest["analysis_source_sha256"],
    "constraint": "All registered choices frozen; no test-based seed, model, weight or threshold changes.",
}
with (destination / "TEST_EVALUATION_AUTHORIZED.json").open("x") as stream:
    json.dump(gate, stream, indent=2)
    stream.write("\n")
```

Then evaluate and summarize:

```bash
python scripts/benchmark_v13.py evaluate --out reports/my_v13_reproduction --versions v11 v12 v13 --workers 2
python scripts/benchmark_v13.py summarize --out reports/my_v13_reproduction
python scripts/verify_v13_statistics.py --suite reports/my_v13_reproduction --out reports/my_v13_reproduction_analysis
```

Evaluation revalidates the whole registered study before opening any test examples, even when a dataset subset is requested. It uses only the saved selected estimator. It does not score every base candidate to obtain a test-best replacement. The separate independent verifier checks that all 19 evaluations exist and agree with official labels, saved predictions and publication sources.

## Interpretation and inference

The strict acceptance question is whether v0.13 meets the best matching publication point on every one of the seven new partitions. Report each miss as well as each success. Mean improvement against an earlier CeSR version does not satisfy that stronger criterion by itself.

The prespecified classification family contains ten two-sided exact McNemar tests: v0.13 versus each of v0.11 and v0.12 on five datasets. One joint Holm correction applies to all ten. Paired bootstrap intervals condition on these fitted models and the observed test rows; they do not include uncertainty from retraining or unknown subject dependence. Regression intervals and class/error slices are descriptive. The publication headline scores do not provide aligned prediction rows for paired equivalence tests.

The eleven prior datasets are explicitly development retests. Their v0.11/v0.12 baselines used five folds repeated twice, whereas v0.13 uses five outer folds and three inner folds with one repeat. Do not call that an equal-compute ablation. Their original evaluation artifacts remain in `reports/v12_benchmark` and `reports/v12_regression`.

The fresh study evaluates selected models only, so it cannot decompose every publication gap into candidate-coverage versus model-selection regret. No v0.13 test oracle is claimed. A v0.12 test oracle remains a result about the v0.12 portfolio.

## Implementation checks

```bash
python -m pytest -q
```

The main recorded default run passed 129 tests with three optional slow/vendor tests deselected. Nine later synthetic statistical-analysis tests were exercised separately; the two counts are not a single historical test run. The release retains the original log and validation record under `reports/v13_development`. The tests cover nested split isolation, required-member failures, global candidate exclusion, actual strong transforms, calibration class order, CLI freezing and serialization. They do not establish universal predictive optimality or validate every optional deployment environment.
