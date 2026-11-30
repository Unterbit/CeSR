# CeSR v0.13 - start here

Read [README_CESR_V0_13.md](README_CESR_V0_13.md) for nested family selection, current setup and the new evaluation, and [BENCHMARK_REPRODUCTION_V13.md](BENCHMARK_REPRODUCTION_V13.md) for reproduction commands. The default engine evaluates individual-model selection and two learned ensemble procedures using nested validation. The original v0.11 selector and the v0.12 flat search remain available. New-study results are in `reports/v13_fresh/`, earlier-data retests in `reports/v13_development_runs/`, and the combined report in `reports/v13_analysis/`. Older reports below retain their original interpretation.

# CeSR v0.12 - historical release

Read [README_CESR_V0_12.md](README_CESR_V0_12.md) for the current selector and setup. **Experimental performance status:** the expanded search did not improve average accuracy on the fresh benchmark. The original classifier remains available via `blind-legacy`. The default **Blind model selection** workspace supports training-only classification/regression search and frozen-test evaluation. The complete measured analysis is in `reports/v12_analysis/`. Historical documentation below describes earlier releases and separate legacy workflows.

# CeSR v0.10 — start here

Read [README_CESR_V0_10.md](README_CESR_V0_10.md) for the current release and [VALIDATION_CESR_V0_10.md](VALIDATION_CESR_V0_10.md) for the verification record. Earlier documentation is retained below and may describe older defaults.

# CeSR v0.9 — start here

Read [README_CESR_V0_9.md](README_CESR_V0_9.md) for the current release and [VALIDATION_CESR_V0_9.md](VALIDATION_CESR_V0_9.md) for verification. The historical material below may describe earlier defaults.

# CeSR — Computationally Efficient Signal Regression

Start with [README_CESR.md](README_CESR.md). It covers the current setup, model search, signal processing, and limitations. The historical ParetoSignal documentation below is retained for reference and may describe earlier behavior.

# ParetoSignal v0.7 — start here

For the current PySR/Julia verification, equation search and oscillator example, read [BACKEND_V0_7_SYMBOLIC.md](BACKEND_V0_7_SYMBOLIC.md). See [VALIDATION_V0_7.md](VALIDATION_V0_7.md) for tested results. The sections below retain earlier project documentation and may describe older defaults.

# ParetoSignal v0.5 — adaptive update

**New version:** See [UPGRADE_V0_5_README.md](UPGRADE_V0_5_README.md) for automatic hyperparameter tuning and Windows smoke tests. The documentation below describes the original workbench and its baseline tools.

# ParetoSignal v0.4

A local Python/Streamlit research workbench for comparing fixed sklearn models, FLAML AutoML, PySR symbolic regression, and joint model/representation/resource selection.

**Start with `VALIDATION_REPORT.md` for what actually ran and what remains unverified.** This is a research prototype, not proof of novel superiority or clinical validation.

## Windows

1. Install Python 3.12 (or 3.11) and unzip this project.
2. Double-click `install_windows.bat`. The corrected installer auto-detects 64-bit Python 3.11/3.12 (with or without the `py` launcher), creates `.venv` and installs the cross-platform **full** requirements. Run `install_core_windows.bat` for a smaller baseline installation. First PySR/Julia initialization can take several minutes and requires internet. Review the dependency checks and core-test output.
3. Double-click `launch_windows.bat` for the dashboard. For the missing `py` command or other installation problems, read `WINDOWS_TROUBLESHOOTING.md` and run `diagnose_windows.bat`.
4. Double-click `compare_smoke_windows.bat` for a real five-arm comparison. `compare_full_windows.bat` runs ten seeds on four datasets with a 180-second cap per arm; allow substantial runtime.

Windows scripts are supplied but were not executed on Windows here. Dependencies can require compiler/runtime or network adjustments on a new machine. Inspect `validation/dependency_checks.json`; an installed PySR wheel alone does not establish a working Julia backend.

## Linux/macOS

```bash
bash setup_unix.sh
.venv/bin/python -m streamlit run app.py
```

`requirements-tested.txt` pins direct dependency versions exercised here. Exact environment versions are captured per experiment. A 93-package transitive snapshot is also provided in `requirements-lock-linux-py312.txt` for this Linux/Python 3.12 environment. It is not a cross-platform lock. Python 3.12.14 on Linux was tested; Python 3.11/macOS/Windows remain platform verification tasks.

## Controlled experiments

```bash
python -m paretosignal.comparison --datasets fitzhugh_nagumo_dv --arms sklearn_only,flaml_only,pysr_only,pysr_native,paretosignal_full --seeds 42,43,44 --budget 60
```

Omit `--out` for a unique result folder. Pass the same explicit folder to resume an identical experiment. Data, code, package versions and settings must match. Failed/timed-out records are retained; choose a new folder to retry with changed settings.

Every arm has one externally enforced total wall deadline covering startup, preprocessing, search, selection, scoring, export and export verification. Missing dependencies, exceptions, skips and timeouts remain explicit and are not scored as zero. Complete protocol, statistical limitations and memory meanings: **`COMPARISON_PROTOCOL.md`**.

The two PySR arms distinguish its native accuracy/complexity criterion from external validation equation selection. FLAML-alone retains FLAML's native model choice. Comparisons rotate arm order, fix thread settings, pin CPU affinity on Linux where possible, and retain split fingerprints and worker logs.

## Data

Eight advanced datasets are bundled, including six known ODE derivative functions. `published_benchmarks/` contains the available attributed external examples; `DATA_SOURCES.md` explains the limits and sources. Real ECG uses group-held-out records, not randomly mixed beats from the same patient. The small extracted subset is not a clinical validation dataset.

Extend a suite through `advanced_manifest.json`: each entry specifies `name`, `file`, `task`, `features`, `target`, optional `truth`, optional `groups`, `views`, `recommended_split`, and optional `embargo_rows`. Truth/target/group fields are rejected as model features. Chronological rows must already be sorted. For overlapping windows, supply a gap appropriate to the window length.

```bash
python -m paretosignal.published_import --source feynman --name I.16.6 --n 600 --out my_suite
python -m paretosignal.published_import --source pmlb --name 1027_ESL --n 1000 --out my_suite
python -m paretosignal.published_import --source dysts_precomputed --name Lorenz --n 600 --trajectory-file official_dysts_data.json.gz --out my_suite
python scripts/import_mitdb.py --out my_suite
```

Precomputed dysts is next-state prediction, not derivative recovery. Confirm upstream license terms before redistributing external trajectories. Official ECGSYN Matlab sources are included with notices; run `scripts/generate_official_ecgsyn.m` using Matlab/Octave. That optional generator was not executed here. No surrogate waveform is labeled ECGSYN.

## Inspect results

- `comparison_runs.csv`: per-trial status, split hashes, measured errors, wall/CPU/RSS, selected model, latency and export checks.
- `comparison_summary.csv`: successful-trial means, SDs, 95% t intervals and selection agreement.
- `paired_comparisons.csv`: matching dataset/seed comparisons against full.
- `config.json` and `protocol.json`: exact inputs, source/data hashes, environment and protocol.
- Per trial: request/result JSON, worker/failure logs, candidate measurements, selected-model joblib, test predictions and fresh-process export equality checks.
- `validation/`: dependency/test logs, analytic data audit, coverage, and locked-model OOD/noise checks.

Only `COMPLETED` trials enter comparative summaries. `NO_FEASIBLE_MODEL` is a diagnostic reference, not a deployable recommendation. Do not use partial timeout outputs as benchmark scores.

Latency includes transformations, but batched throughput and single-sample p95 are different quantities. Fresh-process RSS includes Python and imports and is sampling-based; it is not model-only RAM or serialized bytes. Operation counts have family-specific units and are not interchangeable FLOPs. Accuracy against noiseless outputs is functional recovery, not proof of exact equation identity.

## Predict on a new CSV

Use only trusted models you generated or obtained from a trusted source:

```bash
python -m paretosignal.predict_selected --model PATH_TO_COMPLETED_TRIAL/selected_model.joblib --data new_samples.csv --out predictions.csv
```

Required columns are stored in `feature_columns.json`. All completed trials with saved models verify prediction equality after loading in a fresh process using a separate CSV of validation inputs.

## Tests and diagnostics

```bash
python -m pytest -q tests
python -m pytest -q tests -m requires_flaml
python -m pytest -q tests -m requires_pysr
python scripts/doctor.py --seconds 600
python scripts/scientific_audit.py --suite advanced_benchmarks --runs comparison_reports/YOUR_RUN
```

Default pytest excludes marked slow/vendor tests. The doctor uses real dependency runs with process-tree cleanup. AppTest checks the actual Streamlit rendering path; visual browser/manual Windows QA is separate.

Earlier workbench functionality is retained: custom CSVs, regression/classification, group/chronological splits, raw/statistical/FFT/wavelet features, constraints, repeatability, noise/bandwidth stress, geometry example, model and report downloads. Run `python -m paretosignal.workbench_cli --help` for the original CLI.
