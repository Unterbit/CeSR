# CeSR v0.16 Model Studio interface

The application in `static/` is a complete redesign of the existing local Studio. The input, plan, training, results, experiment history, prediction, audit and help screens share a dark navy visual system with teal, cyan and violet accents. Existing local API operations remain connected. The product requires no frontend build step, npm installation, external fonts, hosted model, analytics service or downloaded icon set. Versioned asset URLs help the browser fetch the updated interface after the application is restarted.

## Input and feedback

The opening screen combines a dataset drop area, generated practice examples, a short prediction brief and a persistent understanding panel. The panel shows the interpreted outcome, input structure, chosen metric and validation boundary. A user can inspect why a field was inferred, edit it, see unresolved questions, and review assumptions before training.

Changing a slider or another plan control immediately disables training and invalidates the old review. The frontend sends updated settings to `/api/interpret`; training becomes available only after the backend returns a ready plan. The actual reviewed `plan_token` is submitted to start training. Stale interpretation responses cannot replace a newer edit.

Application errors and missing answers are distinct. An internal inspection failure displays **Inspection interrupted**, keeps the selected file available, and provides an explicit retry. A malformed or unresolved input still displays the relevant input question. Neither condition is presented as a successful plan.

The interface supplies short, event-driven feedback:

- Buttons lift and show a brief sheen on interaction.
- Priority presets and changed understanding panels briefly highlight.
- New eligible best scores receive a short emphasis.
- Errors receive a short horizontal nudge.
- Running indicators reflect the actual job status.

These effects are supplemental. Every state also has text, status or enabled-control feedback. Both the operating system's reduced-motion preference and a persistent **Reduce motion** toggle disable animation and transitions.

## Objective importance controls

The **Review the plan** step contains three importance sliders. The understanding panel also has a direct **Adjust importance sliders** link so the controls are easy to find. Each slider accepts a relative weight from 0 to 100; displayed percentages normalize their sum. An all-zero mix blocks training with an actionable message instead of dividing by zero or silently substituting defaults.

| Control | Backend field | Meaning |
| --- | --- | --- |
| Predictive quality | `objective_weights.accuracy` | Performance on the declared validation metric, including regression metrics. |
| Prediction speed | `objective_weights.latency` | Measured prediction time per row on the computer running the search. |
| Model compactness | `objective_weights.size` | Serialized fitted-estimator bytes. This is a size proxy, not a universal measure of mathematical complexity or interpretability. |

**Accuracy first** is the default policy. It requests `selection_mode="accuracy"`; the best eligible completed validation score wins and the existing simplicity preferences break exact ties. Hard resource constraints still apply. It does not trade predictive quality for a weighted preference score.

Choosing Balanced, Fast predictions or Compact model—or editing an importance slider—explicitly switches to `selection_mode="preferences"`. The presets initialize the mix as follows:

| Preset | Quality | Speed | Compactness |
| --- | ---: | ---: | ---: |
| Accuracy first | 100 | 0 | 0 |
| Balanced | 70 | 20 | 10 |
| Fast predictions | 60 | 30 | 10 |
| Compact model | 60 | 10 | 30 |

The backend computes preference components from completed, feasible candidates with measured resources. The frontend displays that recorded decision; it does not recompute the chosen model from client-side estimates.

### Predictive-quality guardrail

Preferences mode reveals **Protect predictive quality**, a separate adjustable guardrail. The slider defaults to 2 and submits `accuracy_guardrail=0.02`. The UI explains its meaning for the selected metric:

| Metric | Guardrail value of 2 means |
| --- | --- |
| RMSE, MAE, log loss | At most 2% relative increase in validation error above the best eligible completed candidate. A best error of zero allows no increase. |
| Accuracy, balanced accuracy, F1, recall, precision, F2, ROC AUC, average precision | At most 2 percentage points below the best eligible completed validation score. |
| R² | At most a 0.02 absolute drop in validation R². |

This boundary concerns selection validation. It does not guarantee the same performance difference on new data. The results view shows the recorded best CV score and quality boundary alongside the actual selected model.

When a saved experiment is opened, its understanding panel uses that experiment's saved priority policy and normalized weights. It does not relabel the historical run using whatever settings currently happen to be in the edit form. Older runs without a stored policy say that their priority policy is unavailable.

## Search levels and compute

Training time remains separate from prediction-speed importance. The three search cards map to actual backend depth settings and coherent time/attempt allowances.

| UI level | `search_depth` | Search budget | Per-trial limit | Attempt cap | Maximum shortlist / protected starts / tuning finalists |
| --- | --- | ---: | ---: | ---: | --- |
| Scout | `quick` | 120 s | 60 s | 40 | 16 / 4 / 3 |
| Explore, default | `standard` | 600 s | 180 s | 160 | 32 / 8 / 5 |
| Deep search | `deep` | 1,800 s | 300 s | 400 | 64 / 12 / 8 |

These values describe search opportunities and limits, not promises that every candidate will finish. Dataset compatibility, optional installations, protected family coverage, tuning allocation, early failures and the available budget determine the realized search. Advanced resource and validation controls remain available. The request uses the existing radio preset values `quick`, `thorough` and `extended` for compatibility and sends the corresponding `search_depth` explicitly.

## Training, comparison and evidence

The training view polls actual run state. The budget bar is elapsed budget, not an invented completion percentage. Candidate counts distinguish attempted pipelines from fully evaluated pipelines. Fold observations, preliminary screens and completed selection-CV scores remain separately labelled.

The live score chart contains only fully validated, resource-feasible completed candidates. Its line is the best eligible CV score seen after each completed comparison. In preferences mode, a separate live leader appears only when the engine supplies `preferred_pipeline` and `preferred_validation_score`. The best-CV display retains its literal meaning.

The stage rail groups observed backend stages into family coverage, refinement, and combination/delivery. It marks actual observed/current stages without fabricating progress through unobserved phases. The run journal retains the actual event details.

The completed result contains:

- The delivered fitted model and selection-CV metric, with measured prediction latency and saved size.
- The backend selection rule, normalized preference mix and guardrail result when available.
- A candidate table with validation score, prediction time, model bytes, validation/guardrail status and search time.
- Backend Pareto annotations, an optional Pareto filter, and a quality-versus-speed plot whose bubble size reflects model bytes.
- Search coverage, stopping reasons, recorded failures and selection-policy audit findings.
- Download links for the fitted model and report, new-input prediction, and separate labelled-file evaluation.

Accuracy mode orders the comparison by CV quality after the selected/eligible distinctions. Diagnostic preference ranks do not change strict-mode ordering. Preferences mode uses recorded preference ranks. Pareto membership and accuracy-guardrail eligibility remain distinct: an extremely small baseline can be Pareto optimal and still fall outside the allowed quality boundary.

Evaluation keeps the fitted model frozen. The UI preserves overlap warnings, shows error metrics and error concentration, and supports classification recall/confusion details and regression largest-error details. A supplied reference score belongs only to evaluation reporting and is never included in the training request.

The published-study cards show **ARCHIVED · v0.15.0** and the explicit statement that those historical development studies are not v0.16 accuracy results. Registered-run denominators, completed scores and requested-reference completion remain separate. Exporting a baseline is not displayed as successful reference reproduction. This redesign makes no new public-benchmark parity claim.

## Navigation, responsiveness and accessibility

Desktop uses a persistent navigation rail and a separate understanding panel. Narrow layouts move the understanding panel into the document flow; phone layouts use bottom navigation and stacked controls. Wide comparison tables remain horizontally scrollable. The prediction preview has a bounded scroll region while its full CSV remains downloadable.

The real **Go to…** command dialog opens with Ctrl/Cmd+K, filters the five workspace sections and navigates to the selected page. It does not imply dataset search or model search.

Native range controls retain keyboard operation, labels and value descriptions. The interface includes semantic headings/tables, keyboard-operable file controls, visible focus styles, result-tab arrow/Home/End behavior, status announcements and reduced-motion support. There are no actions available only on hover. Dynamic user/API text is inserted as text, and downloads accept only same-origin HTTP(S) URLs.

## Validation record and practical limits

`tests/ui/check_v16_frontend.mjs` executes the actual frontend JavaScript in JSDOM. The final pass used the genuine v0.16 inspection, completed run, prediction and evaluation responses in `reports/v16_validation/api_workflow/`, plus the actual backend error-analysis function on fixed classification labels and predictions. It passed **44 checks with no runtime errors**. The final receipt is `reports/v16_validation/frontend_dom_v16_receipts.json`.

The harness verifies settings serialization and invalidation, zero-weight rejection, guardrail units, search-depth mapping, error/retry separation, training locking, live-score eligibility, explicit preference leaders, real completed selection rendering, saved-run priorities, strict-versus-preference ordering, Pareto filtering, audit counts, evaluation boundaries, historical-study labels, safe text/links and navigation behavior. Controlled eligibility and ranking edge cases are explicitly test-only variations of recorded responses; they are not additional model results. The test does not train a model or search public TEST data.

An initial compatibility pass using the earlier real v0.15 functional receipts passed 42 checks; its receipt is retained as `frontend_dom_v15_initial.json`. The original frontend workflow harness also passed its 22 core checks after the redesign. These are functional interface checks, not model-accuracy evidence.

Example developer command (JSDOM is a test-only dependency):

```sh
CESR_JSDOM_PATH=/absolute/path/to/jsdom \
CESR_PYTHON=/absolute/path/to/cesr/python \
CESR_UI_STUDIES_DIR=/absolute/path/to/cesr/reports/v15_validation \
node tests/ui/check_v16_frontend.mjs
```

`CESR_UI_RECEIPTS_DIR` can choose another compatible receipt set. `CESR_UI_CAPTURE_DIR` optionally saves private serialized DOM snapshots. Historical-study checks require explicit opt-in to the completed v0.15 summary directory and read summary JSON only.

Live browser verification was unavailable in this environment: the installed Chromium wrapper had no browser executable, the official browser download was denied, and the cloud browser could not access the local preview. No workaround was used. Desktop and phone-width HTML/CSS snapshots were inspected with WeasyPrint as **static layout approximations only**. These cannot establish browser layout fidelity, native form appearance, real scrolling, touch behavior, animation quality, hover behavior or browser-specific keyboard rendering. The private static renders are not product assets or user deliverables. The compact static-layout inspection record is `reports/v16_validation/frontend_static_layout.json`.
