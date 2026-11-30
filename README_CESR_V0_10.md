# CeSR v0.10 — signal views, equations and evidence

CeSR means **Computationally Efficient Signal Regression**. This release adds two signal representations, optional catch22, independent PySR search seeds, and an outer-fold evaluation of the complete selection procedure. Use `README_CESR_V0_9.md` and `README_CESR.md` for existing data entry, rankings, model export, preprocessing and their limitations; older versioned reports are historical.

## Getting started on Windows

1. Extract the ZIP into a new folder and run `install_windows.bat`. Julia setup may require a network connection and several minutes. Full installation includes PySR, Optuna, wavelets, WFDB and DTW.
2. Run `TEST_CESR_WINDOWS.bat` for the classification demo, `TEST_CESR_V10_WINDOWS.bat` for the new checks, and `TEST_PYSR_WINDOWS.bat` for a real two-seed PySR search. The optional catch22 test is skipped when that extra is not installed.
3. Launch the interface with `launch_windows.bat`. After a normal search, open **Export / reproducibility → Evaluate the complete search on outer folds**. Check the warning about data already used during development and the increased compute cost.

Optional catch22 installation: `.venv\Scripts\python.exe -m pip install -e ".[signal_extra]"`. This is not part of the default install because it may need a C compiler, particularly on Windows. It was tested on Linux with GCC, not on Windows. It can be selected manually as a signal view after installation; it is not automatically added to every search. For short/constant windows it can return undefined features, in which case that candidate view fails explicitly.

## Signal views

For explicitly declared `signal_window` data, automatic views can now include raw, statistical, FFT, Welch, autocorrelation, time–frequency, and wavelet (if installed). `autocorr` describes normalized similarity at fixed sample lags; `timefreq` uses short-time Fourier features that describe changes in spectral centroid, energy and entropy over the window. Frequencies are normalized cycles/sample, not Hz. Views represent one fixed-length ordered channel per row; they do not automatically know sampling frequency, choose filters, detect artifacts, reconstruct missing windows, search window lengths, or combine multiple channels. Different sampling rates or montage changes require appropriate preprocessing. Each view gets its own search budget, so adding views increases runtime.

The included unlabeled PTB-XL ECG sample can be inspected as before: `.venv\Scripts\python.exe cesr.py inspect-signal --data extras\biosignal_analyzer\ptbxl_sample.hea --channel II`. This reads a recording, not a diagnostic classifier. Attribution is retained in the supplied analyzer README.

## Evaluate the whole search, not just one fitted model

The new `cesr.py evaluate` command runs an independent complete CeSR search inside each outer training fold, then scores **only that fold's selected model** on its unseen outer fold. This tests a specified selection procedure across splits; it does not pick the candidate with the best outer score. For example, an included synthetic dataset has 36 simulated subjects and three windows per subject:

```powershell
.venv\Scripts\python.exe cesr.py evaluate `
  --data benchmarks\v10_synthetic_groups.csv --target target --groups group `
  --task classification --input-kind signal_window `
  --views stats,autocorr,timefreq --backends sklearn `
  --outer-folds 3 --outer-repeats 2 --positive-label 1 `
  --min-accuracy 0.9 --group-metric --out reports\outer_signal
```

`--features` is optional for numeric inputs: column order is retained and obvious ID/target columns are excluded. Always verify the inferred columns; indirect leakage cannot be automatically detected. `--group-metric` additionally computes majority vote per group. It requires one constant true label per group; ties are broken by lexicographic label text and counted. The row/window result and this group result have different meanings, and neither is automatically the deployed patient-level decision rule.

`evaluation_summary.json` records completion, warnings, unweighted mean and sample standard deviation of outer-fold errors, requirement point-estimate results and selected backend/view counts. `outer_fold_results.csv`, `outer_predictions.csv` and `outer_membership.csv` record per-fold selections, failures, metrics, row indices and membership. Repeated CV reuses rows and its fold standard deviation is descriptive, **not a confidence interval**. Fold results assess the search procedure trained on subsets, not a final full-data refit. The existing Workbench itself further splits each outer training set into train, validation and an internal diagnostic holdout; only its training subset fits the candidate, and selection uses its validation subset. The diagnostic holdout is not used to choose a model.

Incomplete folds are explicitly marked `INCOMPLETE` and the command returns a nonzero status. `COMPLETED_WITH_WARNINGS` means folds completed but backends failed/skipped, the inner selection was infeasible, or an outer-fold point estimate missed a requested performance target; inspect per-fold details. An infeasible inner selection is only a diagnostic reference. For classification, grouped random inner splits try a bounded deterministic sequence until all classes occur in train/validation/test; this uses class labels for split composition, never model scores, and may still fail with too few groups. The group identifier must represent the independent patient, not a visit or window.

Use `--split-strategy chronological` on data sorted by time, with an appropriate `--embargo-rows` for ungrouped time data. Repeats > 1 are rejected for chronological evaluation because the same forward splits would be repeated. Ordered-group evaluation requires contiguous group blocks and currently does not combine group splits with a row embargo. Small group or class counts may make an honest split impossible.

Do not select individual models by repeatedly examining outer scores and call the result unbiased. If the dataset was previously examined in development or the procedure was chosen after seeing it, the outer scores are exploratory. Use a genuinely independent dataset for final verification. The evaluation command does not emit a single production model; run the normal CeSR workflow separately, preserving its independent final test and checking feasibility. Neither repeated CV nor a finite search guarantees the globally best model.

## More dependable PySR searches

Set `--pysr-seeds` to run independent searches on the **same** training data, `--pysr-maxsize` to set a bound from 5 to 50, and `--pysr-preset general` (`+`, `-`, `*`, `/`, `sin`, `cos`, `exp`) or `polynomial` (`+`, `-`, `*` only). In the GUI, the equivalent controls appear in the search form. Every seed gets its own PySR time and iteration budget for every view; initialization/compilation can take longer than the search limit. Total search and profiling time is shared across PySR candidates, so do not sum it over candidates.

`symbolic_search_runs.json` records per-seed candidates, failures, best validation equation and validation error. A 257-point grid of the **training input range** is checked for one-input expressions to flag some nonfinite or very large values; this and structural warnings are screening only and cannot prove numerical safety, physical validity or safe extrapolation. Multiple seeds using the same data are not independent tests. Search among more equations can overfit validation; use outer evaluation and independent data. Units, dimensional constraints, arbitrary operator sets, multiclass symbolic classification and differential-equation discovery are not implemented.

`examples/v10_pysr_multiseed` contains one real two-seed PySR run on a noiseless synthetic quadratic with the polynomial preset specified in advance. `examples/v10_outer_signal` contains an intentionally easy synthetic group-evaluation run. These demonstrate function, not clinical or universal model performance. `VALIDATION_CESR_V0_10.md` records exactly what was tested and what was not.

## A real signal benchmark: ECG200

We also ran one exploratory check on the UCR/UEA ECG200 public benchmark, using its **official 100 training / 100 test** split. The 100 training beats alone were used for CeSR's train/validation/diagnostic split and selection across fixed sklearn models and stats, FFT, autocorrelation and time–frequency views. The single selected model—decision tree on time–frequency features—then achieved **65/100 test accuracy** and about **0.617 test balanced accuracy**. A training-majority baseline had 64/100 accuracy and 0.5 balanced accuracy; that baseline was calculated **after** observing the selected model's test result, and did not affect selection. This is a modest result on a frequently used public benchmark, not evidence that CeSR is the best method. Patient identifiers are unavailable in the distributed files, so independence of patients is unknown; this is not clinical validation.

The dataset, donated by R. Olszewski and distributed by TSML Archive Maintainers, is available at <https://doi.org/10.5281/zenodo.11186675>. The raw dataset is not redistributed in this package. Download `ECG200_TRAIN.ts` and `ECG200_TEST.ts`, then run:

```powershell
.venv\Scripts\python.exe scripts\eval_ecg200.py --train ECG200_TRAIN.ts --test ECG200_TEST.ts --out reports\ecg200
```

The included result is in `examples/v10_ecg200_benchmark`. The script treats the official test set as a single post-selection evaluation and includes a simple majority baseline chosen from training labels. Repeatedly adapting the search after seeing this public test score turns it into development data; use genuinely new recordings or subjects for an independent final result.
