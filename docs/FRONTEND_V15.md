# CeSR Model Studio interface

The browser application lives in `static/` and uses the real local FastAPI service documented in `API_V15.md`. It requires no JavaScript build step, npm installation, external fonts, icon download, remote analytics, or hosted language model.

## Design

A persistent ink-green navigation rail, warm ivory workspace, restrained botanical green accents and generous typography create one consistent visual system across the input, interpretation, search, results, history, prediction, audit and help views. The equation-style mark and line illustration are authored SVGs. The introductory illustration is decorative, not a performance chart.

The input page combines a file drop area, generated practice examples, a data preview and a plain-language goal. A persistent understanding panel explains the inferred outcome, inputs, objective and deployment boundary. On narrower screens the full plan contains the same information without a side panel. Navigation becomes a compact bottom bar on phones.

## Connected workflow

1. Inspect uploaded CSV, TSV, labelled `.ts`, `.npz` or labelled image ZIP data through `/api/inspect`.
2. Debounced goal edits and explicit control changes call `/api/interpret`. Backend `ready` and the reviewed `plan_token` control whether training is possible. The UI never selects the final column as a fallback target.
3. Show task, target, metric, grouping/time roles, predictor and excluded-column lists, assumptions, unresolved questions, source-of-inference explanations and candidate families.
4. Select Quick (120 s), Thorough (600 s, default) or Extended (1,800 s), or edit advanced limits. Budgets adjust the overall time, per-candidate allowance and attempt cap together. Prediction latency and size are optional constraints; the UI does not mix accuracy, speed and size into an opaque weighted ranking.
5. Start a single asynchronous training job. Input is locked while its reviewed plan is running. Poll actual run state and display elapsed budget, completed evaluation counts, best eligible completed selection score and recorded search events. Completed candidates that violate declared constraints do not enter the live best-score display. Engine fold scores, completed validation scores and screening observations are labelled separately. The budget bar is labelled elapsed budget, not estimated completion.
6. Present the selected fitted model, declared objective, selection-CV score, measured prediction time and saved size. Mark preliminary screens, incomplete evaluations and constraint failures explicitly in the comparison table.
7. Download the model and report, inspect the search audit, or upload new rows for prediction with the frozen model.
8. Score a separately supplied labelled file. Show the returned overlap warnings, error metrics, class recall or regression error concentration, and the largest recorded errors. A supplied reference score is reporting-only. Percentage-based measures are converted to the backend's 0–1 scale. The result heading says "Frozen model evaluation" because file independence cannot be inferred from an upload.

All dynamic filenames, goals, model names, labels and API messages are inserted with `textContent`. Download targets must be HTTP(S) on the same origin. Pending prediction/evaluation requests preserve their model context, and stale poll responses cannot replace a different active run.

## Audit presentation

The interface shows distinct compatible, attempted and fully validated pipeline counts from the backend audit. It presents stopping reasons, unused budget, actionable findings and reference adapter availability separately. Architecture availability is not described as published-recipe reproduction. Selector regret remains explicitly unavailable unless measured by a frozen independent portfolio audit.

Published-study reports, when present through `/api/audits`, are kept separate from the user's own model scores. Their cards show the actual variant-level registered counts, scored-model counts, reference-target denominators, requested-reference completion and summed training wall time. The study title comes from `summary.name`. Completed baseline delivery is not counted as reference reproduction. Development re-evaluation and one-seed limits remain visible, with the complete study limitations and source download available. Samples are labelled generated practice data and are never presented as public benchmark evidence.

## Accessibility

Controls have programmatic labels, visible keyboard focus, keyboard-operable file selection, result-tab arrow/Home/End navigation, semantic tables, status announcements and reduced-motion styles. The UI uses stronger text contrast and readable secondary copy. There are no hover-only actions. The live search journal avoids repeatedly announcing an entire rebuilt list to screen readers.

## Validation and limits

`tests/ui/check_frontend.mjs` executes the actual frontend JavaScript in JSDOM against recorded **real API receipts** from `reports/v15_validation/product_workflow/`. The receipts come from a small functional training/prediction/export/evaluation run, not an accuracy benchmark. The evaluation deliberately reuses known example rows, and the test verifies that the overlap warning remains visible.

Run the DOM check with a developer-only JSDOM installation:

```sh
CESR_JSDOM_PATH=/absolute/path/to/jsdom CESR_PYTHON=/absolute/path/to/cesr/python node tests/ui/check_frontend.mjs
```

No JSDOM package is required by the product. `CESR_PYTHON` selects the existing CeSR Python environment (defaults to `python3`). A small fixture calls the actual backend `audits.error_analysis` function on fixed classification labels and frozen predictions; it does not train a model. `CESR_UI_RECEIPTS_DIR` can point to another compatible set of receipts. `CESR_UI_CAPTURE_DIR` optionally writes private serialized DOM snapshots for inspection.

After the release coordinator confirms that all registered studies have sealed and completed evaluation, set `CESR_UI_STUDIES_DIR=/absolute/path/to/reports/v15_validation` to add checks against the three actual `summary.json` files. These checks read summaries only, never TEST arrays or model artifacts. Without that explicit opt-in, the harness does not read public-study results.

The check covers initial gating, actual interpretation receipts, editable plan controls, coherent presets, recovery from interpretation errors, training state and input locking, eligibility of live best scores, actual engine fold/trial event fields, screening labels, real result rendering, distinct audit counts, keyboard tabs, evaluation overlap warnings, regression error concentration, backend-generated classification recalls/confusions, reference-score scaling, prediction downloads, escaped user content, safe download URLs and absence of runtime errors. Controlled eligibility and screening edge cases are applied to recorded receipts only inside the test harness.

In the current execution environment, a live Chromium instance was blocked by socket restrictions and the cloud preview could not access the local development server. Therefore **live browser rendering and real browser layout validation were not completed**. Supplemental static HTML/CSS renders were inspected using WeasyPrint; they do not execute JavaScript and do not prove browser layout fidelity. Those private inspection renders are not product assets or deliverables.
