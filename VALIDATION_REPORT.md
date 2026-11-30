# ParetoSignal v0.4 — verified progress and results

Prepared November 9, 2026. This package contains the updated runnable prototype, tests, source snapshots, measured trial records, exported models, plots, setup scripts and data provenance.

## What is working

- Strict total per-arm wall deadlines, isolated subprocesses, Linux process-group cleanup, one-thread settings and Linux CPU affinity.
- Shared search allowance across backends/views, with fixed models, imports, preprocessing, candidate profiling, selection and exports inside the same deadline.
- Native PySR selection and external-validation PySR selection as separate arms; FLAML-alone retains its native choice.
- Atomic per-trial records, immutable configuration/data/code/environment checks for resume, unique default output folders, failure logs and explicit timeout/unavailable statuses.
- Train-only transformations, group-held-out and chronological splits, embargo support, rejection of target/truth/group features, and one primary test prediction per selected model.
- Normalized errors, p95 latency, fresh-process inference RSS, family-specific operation estimates, timing overhead fields, 95% t intervals and selection agreement.
- Real FLAML and PySR execution; exported models checked for prediction equality in fresh processes using separate validation-input CSVs.
- Streamlit comparison rendering, report tables and CSV/ZIP export widgets tested with official AppTest.
- Repaired SymbolicRegressionToolkit API, Git LFS-backed SRBench import, and MLP string-label early stopping. The MLP now encodes targets inside its portable estimator, using training labels only.

## Verification

**32 core tests passed**, plus **1 real FLAML integration test and 2 real PySR integration tests**. Dependency smoke checks passed for FLAML, PySR/Julia, Streamlit, PyWavelets and tslearn DTW. Core tests include process-tree cleanup, timeouts, resume mismatch rejection, train-only scaling, truth isolation and model serialization.

Across the included final experiment series: **79 trial records: 62 COMPLETED, 13 TIMEOUT, 2 NOT_APPLICABLE, and 2 historical COMPLETED_WITH_SKIPS**. All 62 completed trials passed their export checks. The two partial ECG trials exposed the MLP bug; the corrected ECG experiment completed all three applicable arms. Partial trials and timeouts are excluded from comparative aggregates. Their unverified model artifacts are omitted from this deliverable.

The tests ran on Linux/Python 3.12.14. Exact package versions, a 93-package Linux dependency snapshot, Julia project/manifest, hardware metadata and commands are included. This is a shared execution environment, not a dedicated deployment device.

## Matched 60-second cap: FitzHugh–Nagumo, seed 42

| Arm | Test RMSE | Total seconds |
|---|---:|---:|
| pysr_only | 0.040066 | 42.11 |
| pysr_native | 0.044616 | 41.83 |
| paretosignal_full | 0.010454 | 43.25 |
| sklearn_only | 0.016965 | 2.97 |
| flaml_only | 0.010454 | 36.43 |

The full system selected FLAML and matched FLAML-alone's predictive error while taking more total wall time. PySR produced fast expressions but did not recover the governing cubic equation in this trial. These results do not demonstrate ParetoSignal superiority.

## Published Feynman I.16.6, matched 60-second cap, seed 42

| Arm | Test RMSE | Total seconds |
|---|---:|---:|
| pysr_only | 0.022513 | 41.69 |
| pysr_native | 0.022513 | 42.12 |
| paretosignal_full | 0.022513 | 43.06 |
| sklearn_only | 0.099367 | 2.45 |
| flaml_only | 0.132418 | 36.88 |

Both PySR arms and the full system recovered expressions whose differences from the known rational formula simplify to zero in SymPy on their common domain. Functional NRMSE against noiseless truth was approximately 3.83e-16. The nonzero observed-target RMSE reflects injected noise. This is a one-seed example, not a recovery-rate estimate or a unique advantage over PySR. Algebraic simplification does not establish numerical robustness at every singular or boundary input.

## Real ECG, corrected implementation, matched 60-second cap

| Arm | Balanced accuracy | Total seconds |
|---|---:|---:|
| sklearn_only | 0.675000 | 3.02 |
| flaml_only | 0.731944 | 35.75 |
| paretosignal_full | 0.731944 | 37.65 |

The subset contains 822 annotated N/V beat windows from eight distinct-subject MIT-BIH records, grouped by recording. The task assumes annotated beat centers, uses capped per-class samples, and is not prevalence-representative or a validated beat detector. The full system selected a raw-feature FLAML model and matched standalone FLAML's error. All applicable final arms completed without candidate skips.

## Ten-seed 20-second stress experiment

| Arm | Completed | Timed out |
|---|---:|---:|
| sklearn_only | 10 | 0 |
| flaml_only | 10 | 0 |
| pysr_only | 10 | 0 |
| pysr_native | 7 | 3 |
| paretosignal_full | 0 | 10 |

This cap is insufficient for the full workflow on this machine, including mandatory export verification. No full-system accuracy score or confidence interval is inferred from its partial artifacts. Successful-trial intervals are conditional on completion; timeout rates must be considered alongside them. Ten split/search seeds on one fixed dataset do not establish broad generalization. The 60-second runs are small smoke comparisons; a larger repeated full-arm study at that budget remains necessary.

## Data and scientific checks

All six bundled ODE derivative targets were checked analytically. All eight advanced datasets completed sklearn smoke runs. Coverage, class balance, locked-model OOD/noise diagnostics, validation constraint sensitivity, and exact-versus-functional recovery records are included.

External examples include a sampled Feynman equation from SymbolicRegressionToolkit, official SRBench/PMLB feynman_II_3_24 rows with original metadata and independently checked formula, a PMLB observed regression example, an official precomputed dysts Lorenz trajectory, and the real ECG subset. See DATA_SOURCES.md and adjacent attribution files.

The precomputed dysts data was imported and evaluated, but its repository did not expose a clear standalone data license. Raw/derived trajectory rows and model artifacts that could contain those rows are omitted from the distributed package; provenance, metrics and local import tools remain. The delivered ready-to-run manifest excludes that absent CSV. Precomputed next-state prediction is not governing-equation or long-horizon recovery.

Official unmodified ECGSYN Matlab sources, original notices and license are included, with an invocation script. Matlab/Octave was unavailable, so that generator was not executed or validated here. No substitute waveform is labeled ECGSYN.

## Remaining limitations

- Windows/macOS execution and manual browser visual QA were not performed. Windows scripts are provided; Windows process-tree behavior still needs platform verification.
- No 10–30-seed successful full-arm study at a larger cap, broad multi-dataset superiority claim, clinical validation, target-device calibration or 99% recovery claim is established.
- Inference RSS includes Python/imports and is sampling-based; it is not model-only RAM. CPU seconds are sampled, not hard-capped. Structural counts have different units across model families.
- Latency is platform-specific. Warm repetitions and optional first-call diagnostics do not constitute controlled hardware cache flushing or energy measurement.
- Constraint-sensitivity analysis uses a fixed validation candidate pool; it is not a calibrated guarantee for future datasets or devices.

## Start here

Read README.md, then run install_windows.bat and launch_windows.bat on Windows, or bash setup_unix.sh on Linux with Python 3.11/3.12. Use compare_smoke_windows.bat or the comparison CLI for a new run. Prefer at least a 60-second cap for a small full comparison; the full Windows script uses 180 seconds and ten seeds.

Inspect comparison_reports/matched_60s, comparison_reports/ecg_verified and comparison_reports/published_smoke for the measured examples. validation/ contains logs, audit CSVs and resource plots. Earlier initialization checks are clearly historical. Source snapshots preserve the versions used before the subsequent metadata and classifier compatibility fixes.
