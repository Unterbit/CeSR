# ParetoSignal v0.5: validation performed in the build environment

This file records **actual measured local core-backend results**, not estimates
or claimed results from FLAML/PySR. Hardware-dependent timing values should not
be compared with Windows runs.

## Tests

- `python -m pytest -q tests` — 37 passed, 2 skipped, 3 deselected at packaging time.
- The 2 skips were Streamlit dashboard tests because Streamlit is not available
  in the build container. The 3 deselections are intentionally optional/slow
  integration tests.
- Optuna 4.8.0 was available; FLAML, PySR, PyWavelets, tslearn and Streamlit
  were not available for live execution.
- `python -m compileall` succeeded for application and package sources.

## Local synthetic-model runs (seed 42)

| Dataset | Backends included | Selected model | Held-out metric | Observations |
|---|---|---|---|---|
| Quadratic | Adaptive Optuna + fixed sklearn | Fixed polynomial degree 2 | RMSE 0.023993 | A tuned polynomial candidate also achieved validation RMSE ~0.027266, but fixed polynomial won latency/error trade-off |
| FitzHugh–Nagumo derivative | Adaptive Optuna + fixed sklearn | Tuned SVR | RMSE 0.007996 | Subject/trajectory group-isolated splits; demonstrates new model family |
| Synthetic EMG windows | Adaptive Optuna | Tuned Gaussian Naive Bayes | Classification error 0.0 (balanced accuracy 1.0) | Automated raw/statistical/FFT view exploration; easy synthetic task, NOT physiological validation |

The above errors are from different tasks and cannot be compared directly.
They do not establish superior accuracy relative to FLAML or PySR, which are
unavailable here. The tests also do **not** prove that this is globally optimal
hyperparameter selection or mathematically minimal model complexity.

## Important scientific caveats

- Adaptive Optuna trials use a further **training-only** split; only finalists
  are evaluated on outer validation, and the single selected model is tested.
- Known noiseless synthetic targets were used **only** for post-selection test
  diagnostics. They are excluded from input feature matrices.
- Search hyperparameter bounds and search budgets remain configured. Search
  is automated **within** these explicit bounds; no optimizer has an unbounded
  parameter universe.
- Auto signal-window recognition is conservative and can be wrong for certain
  tabular arrays; `input_kind=tabular` avoids FFT on unordered columns.
- Auto tuning may increase total compute even when it finds a smaller model;
  reports include optimization overhead separately. Never sum shared training
  time across finalists.
- Optuna here optimizes inner prediction error and outer resource-constrained
  *selection*. Fully multiobjective hyperparameter optimization, powered by
  measured latency/RAM in each trial, is a separate development milestone.
