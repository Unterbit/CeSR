# CeSR v0.16 — Model Studio

**Describe your task, set what matters, and compare fitted models in a local workspace.** This release restores objective-priority controls, adds distinct search depths and model families, fixes the reported read-only-array error, and redesigns the complete interface around a dark, vivid workspace.

## Already have CeSR? Use the small update

Use **CeSR_v0_16_Quick_Update.zip** for an existing v0.15 installation:

1. Close the old CeSR terminal. Closing the browser tab alone does not stop it.
2. Extract the complete Quick Update ZIP.
3. Double-click **APPLY_CESR_UPDATE.bat** and select the CeSR folder you already use.

The updater checks and replaces application source, backs up changed files, reuses the existing Python environment, and opens the Studio. **It does not run pip or reinstall model libraries.** Your saved runs and data remain in their existing workspace. Afterward, keep using `START_CESR_WINDOWS.bat` in that same folder.

On Linux/macOS: `bash APPLY_CESR_UPDATE.sh /path/to/existing/CeSR`.

See [updates, backups, and troubleshooting](docs/INSTALLATION_V16.md). The patch supports the released v0.15 source and detects local edits before replacing files. Do not move a `.venv` between folders.

## First installation

Use the full Model Studio ZIP when you need a complete source tree. From the extracted folder:

| Platform | Install once | Open normally |
| --- | --- | --- |
| Windows | `install_windows.bat core` | `START_CESR_WINDOWS.bat` |
| Linux/macOS | `bash setup_unix.sh core` | `bash launch_unix.sh` |
| Your own Python environment | `python -m pip install -e .` | `python app.py` |

Open **http://127.0.0.1:8765**. Keep the terminal open while using the app. Launchers accept `--port 8766` and `--no-browser`. Python 3.12 is the validation runtime; Python 3.11 or newer is required. No frontend build, Node installation, API key, or cloud account is needed.

Core does not download Torch, TensorFlow, Julia, or language-model weights. Optional specialist backends remain opt-in. Existing compatible environments are reused. The old `UPGRADE_CESR_WINDOWS.bat` shortcut now checks and opens CeSR rather than invoking a package installer.

## Set your priorities

The review screen has prominent sliders for **predictive quality**, **prediction speed**, and **compactness**, with live normalized weights and Accuracy first, Balanced, Fast predictions, and Compact model presets.

| Mode | Selection behavior |
| --- | --- |
| Accuracy first | Select the best eligible completed validation score. Simpler candidates resolve exact ties. |
| Your priorities | Select using normalized weights among completed eligible candidates inside your explicit quality guardrail. |

Moving a slider changes the reviewed training plan. A stale plan cannot start training. The result records the selected tradeoff, best CV result, score gap, weights, guardrail, and measured costs.

**Prediction speed is inference time, not search time.** Compactness uses saved estimator size as a measured proxy; it is not a universal measure of mathematical complexity or interpretability. Training duration has its own search budget.

The default preference guardrail is 2 percentage points for bounded classification scores, 2% relative error increase for RMSE/MAE/log loss, or 0.02 R² points. It compares completed TRAIN-CV results, not unknown future accuracy. It is inactive in strict Accuracy first mode.

## Choose a search depth

| Studio level | Shared budget | Candidate ceiling | Configuration cap | Shortlist cap | Protected anchors | Tuning-family cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scout | 2 minutes | 60 seconds | 40 | 16 | 4 | 3 |
| Explore | 10 minutes | 180 seconds | 160 | 32 | 8 | 5 |
| Deep | 30 minutes | 300 seconds | 400 | 64 | 12 | 8 |

These levels change allocation and starting recipes as well as time. Search establishes a baseline, completes protected model comparisons, opens broader comparison waves, tunes promising families with Optuna, and evaluates a complementary ensemble when budget permits. Preference mode also promotes candidates that suit the requested costs. Repeated identical proposals reuse an existing result instead of spending another fit.

Each selectable candidate must complete all declared folds, full-data refitting, and an export/reload prediction check. Deadlines can prevent candidates from completing. Larger limits do not guarantee better accuracy; actual completed work is reported separately from catalogue size.

## More modelling options

The registry now has **525 task–representation–learner templates**, up from 399. The 126 additions come from nine task/model combinations across six family names:

- Decision trees for classification and regression.
- AdaBoost for classification and regression.
- Regularized quadratic discriminant analysis for classification.
- Adaptive partial least squares for regression.
- Random Fourier features with logistic/ridge models.
- Additive spline features with ridge regression.

These use the existing scikit-learn dependency. They are executable candidates, but 525 templates does not mean 525 independent algorithms. Optional signal, neural, and symbolic methods still report dependency and input compatibility. Signal inputs remain fixed-length univariate windows; image ZIP support remains a resized-pixel baseline.

## The new interface

- Dark layered panels with cyan, teal, violet, and amber accents across input review, training, results, prediction, evaluations, saved runs, audits, and the guide.
- Visible interpretation of target, inputs, metric, validation boundary, exclusions, assumptions, and questions.
- Event-driven feedback for slider changes, selections, successful actions, and errors. Motion can be reduced and respects the operating-system preference.
- Actual stage/candidate progress, validation history, importance controls, and model comparisons.
- Recorded Pareto labels and a measured quality/speed/size tradeoff view. Pareto membership and guardrail eligibility are separate.
- Persistent local runs, fitted bundles, new-data predictions, and separate labelled evaluation.

The request interpreter is local and rule-based. It does not claim arbitrary task understanding or a pretrained universal model recommender. Review and correct its visible assumptions before training.

## The read-only error is fixed in source

The reported `sort array is read-only` failure came from sorting a pandas-backed hash array in place during dataset fingerprinting. The operation now sorts a copy, preserving the input and its read-only flags. The fix works with pandas Copy-on-Write; no pandas downgrade is part of the update. Internal profiling exceptions now produce an application error rather than a misleading missing-input question.

## Evidence and limits

See [v0.16 verification and measured checks](VALIDATION_CESR_V0_16.md). Model execution checks establish fit/export behavior, not published-score parity. The modest public tabular comparison uses fixed held-out splits and shorter budgets than the UI defaults; it is not an exact publication reproduction.

Historical v0.15 reports retain their version. Their 2-of-7 reference result is not a v0.16 benchmark result. Consistently matching the strongest published model remains unproven.

Live browser rendering and native Windows/macOS execution were unavailable in this environment. The release records API, DOM, static-layout and updater checks with those limits.

## Documentation

- [Current collective pilot and Windows launch](README_COLLECTIVE_DEVELOPMENT.md)
- [Experimental M6 Studio controls](docs/M6_STUDIO.md)
- [Forge local development studies](docs/FORGE_DEVELOPMENT_STUDIES.md)
- [v0.17 local experience and update guide](README_CESR_V0_17.md)
- [v0.17 validation and limitations](VALIDATION_CESR_V0_17.md)
- [Workflow and priorities](README_CESR_V0_16.md)
- [Exact selection and search semantics](docs/SEARCH_AND_PRIORITIES_V16.md)
- [Install, update, and recover a backup](docs/INSTALLATION_V16.md)
- [Measured verification](VALIDATION_CESR_V0_16.md)
- [Change log](docs/CHANGELOG_V16.md)
- [Local API](docs/API_V16.md)
- [Frontend verification](docs/FRONTEND_V16.md)
- [Historical v0.15 guide](README_CESR_V0_15.md)

The previous Streamlit research interface remains available as `research_app.py`; it requires its separately checked Streamlit dependency.
