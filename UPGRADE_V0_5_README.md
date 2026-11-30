# ParetoSignal v0.5 — Adaptive model discovery

This is an in-place update of the user's v0.4 project. All old benchmark source files,
comparison code, data generators, Windows setup scripts and research reports are retained.

## What changed

**New primary backend: `adaptive`.** Unlike the v0.4 `sklearn` backend (fixed model
hyperparameters for reference), the new backend uses **Optuna's TPE optimization**
to search **both model families and hyperparameters** within explicitly bounded
search spaces. The 11 regression families and 10 classification families include:

| Regression | Classification |
|---|---|
| Ridge, Elastic Net, polynomial ridge | Logistic regression, Gaussian Naive Bayes |
| Decision Tree, Random Forest, Extra Trees | Decision Tree, Random Forest, Extra Trees |
| Histogram GB, Gradient Boosting | Histogram GB, Gradient Boosting |
| kNN, SVR, MLP | kNN, SVC, MLP |

The optimizer explores every compatible family once **if the time/trial budget
allows**, then uses TPE to allocate further trials. It fits each trial within an
**inner split of the training data only**. Subject identifiers and chronological
splitting are respected for tuning. Selected family representatives are refit on
the full training portion, then compared on external validation. Only the final
selected model is evaluated on the test portion.

**Automatic signal representations.** The default `views=('auto',)` inspects the
**training split** and proposes candidate representations. One- or two-variable
formula datasets stay on raw features. For sufficiently wide waveform windows
it can evaluate raw, statistical, FFT or wavelet features automatically. This is
a *heuristic*, not guaranteed physiological signal recognition. The `input_kind`
option (`auto`, `tabular`, `signal_window`) lets users specify data schema without
specifying the algorithm. In `tabular` mode, spectral transforms are forbidden.

**FLAML and PySR remain integrated.** If installed, FLAML can search RF, ExtraTrees,
histogram boosting, nearest neighbors, L1/L2 logistic classifiers and available
XGBoost, LightGBM, CatBoost. PySR searches equation candidates with its existing
bounded symbolic operator set. They are independent backends and can be combined
with the new adaptive backend.

**Detailed tuning evidence.** Each run exports `adaptive_tuning_trials.csv` (sampled
hyperparameters and train-only validation errors),
`adaptive_search_summary.json`, `candidate_comparison.csv`, `summary.json`, and
`selected_model.joblib`. The dashboard includes a **Hyperparameter-search
history** expander. `train_seconds` for each adaptive finalist **includes the
shared search duration and its individual refit** and must not be summed across
finalists.

### Windows install and quick test

1. Extract the ZIP as a new folder, or copy its contents over your old project
   (after saving your previous reports).
2. If installing afresh, double-click **install_windows.bat**. It now installs
   Optuna as a core requirement. If updating an old environment, rerun the same
   file to add Optuna and editable project changes.
3. Double-click **TEST_AUTOMATIC_SEARCH_WINDOWS.bat**. This runs the local
   Optuna engine versus fixed baselines on Quadratic and FitzHugh-Nagumo, then
   tests automatic signal representations on the synthetic EMG windows dataset.
4. Double-click **launch_windows.bat** for the graphical UI. Default search
   uses `adaptive`, FLAML and PySR; if optional packages are absent, those
   backends are explicitly skipped. Choose **Automatic signal representations**.
5. For full competitor runs, use the **Competitor comparison** workspace. The
   `paretosignal_full` comparison arm now uses adaptive + FLAML + PySR, whereas
   `sklearn_only` retains the fixed baseline. `adaptive_only` is also available.

Optional command-line example:

```powershell
.venv\Scripts\python.exe -m paretosignal.workbench_cli run `
  --data benchmarks\quadratic.csv --features x --target target `
  --truth ground_truth_target --views auto --backends adaptive,sklearn `
  --adaptive-seconds 60 --adaptive-trials 50 `
  --out reports\adaptive_quadratic
```

You do **not** need to choose a model family or feature transformation. In the
Streamlit GUI, the model family and view selectors are research-level overrides.

### Fair evaluation and limitations

- A competitor with a fixed configuration will often be much faster to train;
  all reported errors, latency and resource measurements are empirical and
  should be compared under equivalent data splits and compute budgets.
- Optuna's `timeout` is **best effort between trials**; an individual learner's
  `fit` can exceed the requested budget. The existing isolated comparison
  supervisor implements a stricter total wall deadline.
- Optimizing 35 trials across 11 model families is **not exhaustive**. Increasing
  trials and wall budget increases exploration; the search space is bounded.
- The adaptive optimizer currently uses an internal predictive-error objective;
  resource constraints are enforced after candidate profiling at external
  validation. It is not yet an end-to-end multiobjective hyperparameter solver.
- Automatic waveform detection can misinterpret unrelated tabular features as
  sequential samples. Specify `input_kind=tabular` for unordered features.
- Models with equal held-out error can have different inference latency and RAM.
  Device-specific latency/energy requires profiling on the intended hardware.
- Current synthetic EMG signals are easy by design. Near-perfect classification
  is **not** evidence of generalization to real patients or clinical conditions.
- PySR/FLAML/Julia and the Streamlit GUI were **not** executed in this environment;
  they require verification on your Windows installation.

### Main code changes

- `paretosignal/optimization.py`: automatic Optuna model/parameter search.
- `paretosignal/auto_views.py`: automatic training-only signal representation choices.
- `paretosignal/engine.py`: new adaptive backend, audit files, expanded FLAML search.
- `app.py`: automatic model discovery selected by default; tuning history display.
- `paretosignal/comparison.py`: new `adaptive_only` comparator, full hybrid update.
- `paretosignal/complexity.py`: additional model complexity descriptions.
- `tests/test_adaptive.py`: model search, splits, output and serializability tests.

The preexisting `sklearn` fixed configurations are intentionally retained for
research benchmarks. In the product experience, select `adaptive`.
