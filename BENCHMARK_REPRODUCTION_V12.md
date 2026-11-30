# Reproducing the CeSR v0.12 benchmark

Use the current code with the versions in `requirements-tested.txt`. The full previous version's package snapshot is preserved in `requirements-tested-v011-historical.txt`; it is not the environment used for these new paired runs. Both classifier versions were rerun in the same actual environment. `reports/v12_analysis/environment.json` and the two benchmark environment records contain the observed versions.

Install the benchmark/report dependencies:

```bash
python -m pip install -e '.[blind_signal,analysis]'
```

Windows Command Prompt uses double quotes around the extras expression.

## Download the exact input datasets

```bash
python scripts/fetch_benchmark_v12.py
python scripts/fetch_regression_v12.py
```

Existing matching bytes are verified and reused. Public source URLs and hashes are recorded in each dataset's `source.json`. The delivered provenance audit independently matched the regression files byte-for-byte with the original paper's pinned archive. Do not replace a dataset version and retain the old comparison claim. No test labels are used to select the candidate pool, folds or primary seed.

## Register new output directories

```bash
python scripts/benchmark_v12.py register --out reports/my_new_classification
python scripts/benchmark_regression_v12.py register --out reports/my_new_regression
```

Registration fixes all datasets, seeds `[42,137,271]`, five folds, two repeats, candidate configurations and selection-source hashes. Use `42` as the primary run, with the other two seeds for stability. A new random seed does not turn the same official test rows into a fresh external validation set. The classification default objective in this study is explicitly accuracy for the published score comparison; balanced accuracy and macro-F1 are prespecified additional training-only policies. The product's `auto` objective uses balanced accuracy for imbalanced training labels.

## Train without evaluation

```bash
python scripts/benchmark_v12.py train --out reports/my_new_classification --workers 3
python scripts/benchmark_regression_v12.py train --out reports/my_new_regression --workers 2
```

Every completed run stores the frozen model, OOF predictions, full ranking, fold memberships, candidate inventory, failure list and hashes. A candidate must complete every CV fold to rank. A failed full-training fit is recorded. Verify that every prescribed `train_complete.json` exists and no `train_failure.json` remains unresolved. Do not choose a test seed based on its score.

## Open the local evaluation gate after freezing

This is a local scientific-protocol checkpoint, not an access permission. It records that all train-only decisions are fixed. From the project root:

```python
import json
from pathlib import Path
for name in ('my_new_classification', 'my_new_regression'):
    destination = Path('reports') / name
    (destination / 'TEST_EVALUATION_AUTHORIZED.json').write_text(
        json.dumps({'training_choices_frozen': True,
                    'primary_seed': 42,
                    'note': 'No test-driven model changes or best-seed selection.'}, indent=2)
    )
```

Then evaluate:

```bash
python scripts/benchmark_v12.py evaluate --out reports/my_new_classification --workers 2
python scripts/benchmark_regression_v12.py evaluate --out reports/my_new_regression --workers 2
python scripts/benchmark_v12.py summarize --out reports/my_new_classification
python scripts/benchmark_regression_v12.py summarize --out reports/my_new_regression
```

The evaluator refits all successful candidate specifications on the same complete training file before it opens the test file. The saved selected model is reused. The highest-scoring test candidate is retained only as an optimistic selection-regret diagnostic; it does not replace the selected model. Any frozen selected policy that cannot refit or predict has a failed result, never a test-based fallback.

## Rebuild the delivered report

The supplied analysis scripts default to the delivered experiment folders:

```bash
python scripts/analyze_v12_errors.py
python scripts/build_v12_report.py
```

They require all prescribed test reports for a complete report. To analyze a new output folder, adapt the input-root arguments/paths explicitly and retain the new protocol identity. `analyze_v12_errors.py --help` documents progress-audit options; an incomplete progress audit is not the final study.

The source tables in `reports/v12_analysis/sources` separate:

- Original 2024 publication scores, official resample 0, used for the primary comparison.
- The 2026 Sensors table, retained only as a separately sourced, rounded contextual result.
- Current author-hosted reference reruns, preserved without relabeling them as original publication runs.

Comparing a publication's point score does not establish statistical equivalence or superiority. Paired bootstrap and McNemar results require aligned predictions; the current paired tests compare v0.12 to the rerun of v0.11 and to explicit same-data baseline refits. Shared test rows, absent group IDs and the historical Earthquakes sequence limit independence assumptions.

## Test the implementation

```bash
python -m pytest -q
```

Default pytest skips the project's optional slow/vendor integrations. New blind-selector tests verify candidate identity, complete-fold accounting, fold-local transforms, group separation, chronological gaps, cross-format row overlap, regression selection, automatic objective choice and fixed-vote OOF alignment. UI tests exercise the default blind workspace, delayed TEST uploader, preserved legacy workspace and comparison exports. Linux/Python 3.12 was exercised; Windows scripts were updated but not run natively.
