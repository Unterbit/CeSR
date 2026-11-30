# ParetoSignal v0.4 — controlled comparison protocol

This is a research workbench. Claims concern measured experiments on the named machine and seeds, not algorithmic novelty, clinical validity, or 99% guaranteed recovery.

## Arms and selection

| Arm | Search | Locked choice |
|---|---|---|
| sklearn_only | Six fixed regressors (five classifiers), raw | Best external validation error |
| sklearn_resource | Same fixed pool, raw | Fastest feasible near-best |
| flaml_only | FLAML internal tuning, raw | FLAML native model; external validation reports it and checks constraints |
| pysr_only | PySR, raw | Best external validation equation |
| pysr_native | PySR, raw | Native `model_selection='best'` equation; no external reselection |
| hybrid_raw | FLAML and PySR, raw | Fastest feasible near-best |
| paretosignal_full | Fixed sklearn + FLAML + applicable PySR, declared signal views | Fastest feasible near-best |
| paretosignal_accuracy_ablation | Same families/views as full | Best external validation error |
| representation_ablation | Full families, raw only | Best external validation error |

PySR is excluded from classification combinations and is NOT_APPLICABLE alone. A feature-width skip is explicit, not a successful full-arm result. The current fastest selector uses batched milliseconds per row; isolated single-example p95 is a separate outcome. Structural node/parameter counts are not cross-family selection costs.

## Budget and execution

Each trial is a fresh Python subprocess. The clock starts before launch and includes numerical imports, data loading, preprocessing, search, validation scoring, candidate profiling, selection, primary test inference, serialization, and fresh-process export verification. The supervisor enforces the wall deadline and kills the POSIX process group or Windows process tree. Timeout outputs have no scores. Cleanup duration is separately recorded; small scheduling overshoot is possible, so the actual observed duration is retained.

55% of the common cap is divided among eligible backend/view search calls. This leaves room for fixed sklearn fits and overhead; those activities are inside the same cap. Unused time is not artificially consumed. A cap is equal opportunity, not a claim that actual CPU usage is identical. Actual wall time, sampled CPU seconds and sampled process-tree RSS are reported. CPU time is measured, not capped.

OMP/MKL/OpenBLAS/NumExpr/Julia thread environment variables are 1 before imports. FLAML and sklearn use one job, PySR serial deterministic mode. Linux affinity pins each worker to the first allowed CPU; actual affinity status is logged. Windows affinity pinning is not implemented. Arm order rotates by seed. No cache-flush or target-device energy measurement is claimed.

Package installation and one-time Julia environment preparation occur before the experiment. Each fresh worker's Julia import/JIT overhead still counts. Shared installed files, OS page cache and Julia precompiled package cache remain available to all trials. `scripts/doctor.py` records setup success/failure separately. PySR native and external-selection arms are independent searches with identical seeds/caps; timing-driven search iteration differences can occur.

## Data boundaries

For each dataset/seed all arms receive identical external train/validation/test partitions, hashed in each successful result. All transformations fit training rows only. FLAML's own internal holdout is contained in external training. PySR searches external training only. Validation selects candidates and checks constraints. The selected model predicts the primary test matrix once; stored predictions supply all test metrics.

Ground-truth targets and group identifiers cannot be feature columns. ODE trajectories and ECG recordings split by group. Chronological data preserve row order; default embargo is one row, overridden by manifest `embargo_rows` (10 for precomputed dysts). Users must set larger gaps for their own overlapping windows. Profiling, latency scaling and export equality checks use validation inputs, not test labels.

No-feasible recommendations remain diagnostic only and retain their violations. Partial/failed/skipped arms are excluded from aggregate comparisons. Primary result records preserve their exact statuses. Never select a new model using the OOD/noise diagnostics or test results.

## Metrics and uncertainty

Regression normalized error is RMSE divided by training-target SD. Classification error is 1 minus balanced accuracy. Functional recovery is a separate held-out noiseless-target NRMSE threshold (5%), not SymPy equivalence. Degenerate training SD is floored at 1e-12.

Latency includes preprocessing: 31 warmed repetitions for candidate measurements, 101 for exported-model verification. Median, p95 and batch throughput are separate. Fresh-process inference memory includes interpreter/imports, model load and prediction; incremental RSS is also supplied. RSS is sampled, can miss spikes, and process-tree RSS can double-count shared pages. It is not serialized size or a hard model-only RAM bound.

Operation estimates have explicit types: multiply-accumulates, symbolic operations, or upper-bound tree branch comparisons. They exclude noted transforms/activations and are not universally interchangeable FLOPs. Unknown models have missing estimates.

Across-seed summaries report means, sample SDs and two-sided Student-t 95% intervals (missing for fewer than two successful observations), plus model/backend/view agreement. Ten trials are a small study on one fixed dataset, not ten independent patient populations. Paired comparisons join matching dataset/seed only. Analyze paired differences and inspect failure rates; do not average failures as zero.

## Reproduction and resume

Run `python -m paretosignal.comparison --help`. Omitting `--out` creates a unique timestamp/UUID folder. Reusing `--out` resumes only when configuration, package versions, Python/platform, data hashes and package source hashes match. Each final record is written atomically; partial trials rerun. Completed failure records are retained rather than silently retried. To retry after fixing a dependency or changing code/budget, use a new output directory. A lock prevents simultaneous writers; manually clear a stale lock only after confirming the previous run stopped.

Inspect `config.json`, `protocol.json`, per-trial request/result JSON, worker/failure logs, selected models and CSVs. Never deserialize models from an untrusted source. Windows scripts are supplied; Linux was executed here. Matlab/Octave ECGSYN execution is an optional external step, clearly separated from measured runs.
