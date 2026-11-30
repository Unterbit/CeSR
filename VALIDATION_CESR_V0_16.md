# CeSR v0.16 — verification and measured search results

Release date: 30 November 2026. This report separates software correctness, a generated functional workflow, and a modest public-data comparison. **The release adds usable priorities, a complete interface redesign, broader search controls, and executable model families. The measured public-data check does not establish an accuracy improvement or consistent published-reference parity.**

## 1. What was verified

| Area | Final recorded result | Evidence |
| --- | --- | --- |
| Backend, search, selection, models and audits | 155 passed; 1 optional PyWavelets check skipped; 0 failures | `reports/v16_validation/backend_final.xml` |
| Studio/API with pandas 2.2.3 | 24 passed; 0 failures | `reports/v16_validation/studio_pandas2.xml` |
| The same Studio/API cases with pandas 3.1.1 | 24 passed; 0 failures | `reports/v16_validation/studio_pandas3.xml` |
| Updater, packaging, launchers and runtime scope | 33 passed; 0 failures | `reports/v16_validation/update_tests.xml` |
| Real source update on a disposable v0.15 installation | Applied successfully; reapply changed zero files; environment and saved-work sentinels preserved | `reports/v16_validation/update_integration.json` |
| Study protocol, source identity and error handling | 13 passed; 0 failures | `reports/v16_validation/search_protocol_tests.xml` |
| Frontend DOM workflows using actual v0.16 responses | 44 checks passed; no runtime errors | `reports/v16_validation/frontend_dom_v16_receipts.json` |
| Actual generated-data workflow | Inspection, training, export, prediction, independent evaluation and cancellation completed | `reports/v16_validation/api_workflow/receipt.json` |
| Public-data development study | All 8 registered fits and all 8 frozen evaluations completed | `reports/v16_validation/search_check/summary.json` |

These counts are deliberately not added together. Some tests overlap, and the two pandas passes exercise the same cases. Earlier overlapping XML and frontend receipts are retained for traceability, not added to the final totals. The earlier frontend compatibility pass used v0.15 responses; its 42 checks are not new model results. The unchanged legacy frontend harness also passed its 22 workflow checks.

The backend gate exercises all nine newly added task/model combinations through two validation folds, full refitting, export and prediction verification. It checks weighted selection, exact ties, metric-specific guardrails, negative R², zero best loss, missing resource measurements, Pareto flags, persisted settings and an intentionally altered selection audit. The audit independently recomputes the winner instead of trusting the saved success flag.

The final application code uses Python 3.12.14, NumPy 2.3.5, scikit-learn 1.7.2, SciPy 1.17.0 and Optuna 4.9.0 in this validation environment. No mandatory dependency declaration changed from v0.15. Optional neural, Julia/PySR and specialist signal backends were not newly accuracy-validated by this release.

## 2. The reported read-only-array failure

The original dataset-fingerprint function obtained a pandas-backed array and sorted it in place. The exact `ValueError: sort array is read-only` was reproduced with pandas Copy-on-Write enabled before the fix. The operation now uses `np.sort(rows)`, which creates a sorted result without mutating the original array or changing its writeability flags.

Tests cover a deliberately read-only hash array, row-order invariance, sensitivity to changed labels/schema, and unchanged input values. The three built-in inspection examples work with Copy-on-Write. The paired pandas 2/3 API checks include real training, export/reload, prediction, evaluation, cancellation and priority persistence. This fix does not depend on downgrading pandas or disabling Copy-on-Write.

An internal inspection exception now produces an explicit application error (`internal_inspection_error`) rather than being converted to a question about missing user input. That distinction is tested in both the API and frontend.

## 3. Priorities affected a real model choice

A generated home-price dataset with 180 training rows was run through the actual API, using three folds and weights of **40% quality / 40% prediction speed / 20% compactness**, with a 5% relative RMSE guardrail. These are functional data, not an external benchmark.

| Recorded measurement | Selected Elastic net | Best-CV ensemble |
| --- | ---: | ---: |
| Selection-CV RMSE, lower is better | 18,942.8183 | 18,818.1963 |
| Measured prediction time, milliseconds/row | 0.0447479 | 0.1012581 |
| Saved fitted-estimator size, bytes | 5,078 | 8,819 |
| Recorded preference score | 0.9398918 | 0.6878233 |

The selected model accepted **0.662% more validation error**, inside the requested 5% boundary, with about **55.8% less measured prediction time** and **42.4% fewer estimator bytes**. The saved policy and independent selection audit agreed. This confirms that the controls affect training and delivery; they are not decorative sliders.

Latency is measured on the current host using warmed prediction batches and will vary by hardware, batch size and workload. Saved size is a compactness proxy, not a universal measure of interpretability or mathematical complexity. These measurements do not establish a deployment latency guarantee.

The fitted bundle was exported and predicted 96 separately generated rows. A separate labelled evaluation used those 96 rows, found zero training-input overlap and returned RMSE 19,948.9756. A separate active run was cancelled successfully. Neither the independent evaluation score nor a supplied reference score was used to replace the selected model.

## 4. Public-data comparison: protocol

The small study used the public scikit-learn [Wisconsin diagnostic classification dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) and [diabetes regression dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html). Source descriptions, exact CSVs and hashes are included under `reports/v16_validation/search_check/data/`.

| Dataset | Training rows | Held-out rows | Inputs | Metric |
| --- | ---: | ---: | ---: | --- |
| Wisconsin | 426 | 143 | 30 | Accuracy, higher is better |
| Diabetes | 331 | 111 | 10 | RMSE, lower is better |

There was one 75/25 split per dataset, split seed 20261130, one fitting seed of 42 and three-fold training CV. Classification splitting was stratified. Diabetes was loaded with `scaled=False`; transformations were fitted within the training workflow rather than using globally scaled dataset values. Runs used strict accuracy selection, one thread per worker, a 2,048 MiB worker limit, and at most two concurrent searches. Symbolic search and optional model backends were disabled.

The eight runs were registered before fitting. Source files, the driver and the package environment were bound to the protocol. All eight fits were completed and sealed before any held-out scoring began. Each evaluation verified the full seal and its identities. Models were neither refitted nor replaced during evaluation. Ordinary process, fit or prediction failures would have remained in the eight-run denominator; there were none. Integrity mismatches would have stopped evaluation.

The baseline is the actual archived **v0.15 source**, not a reconstructed approximation. The study uses shortened budgets to exercise the depth policies:

| Variant | Search budget | Per-trial ceiling | Configuration cap | Shortlist / protected starts / tuning finalists |
| --- | ---: | ---: | ---: | --- |
| v0.15 | 30 s | 10 s | 40 | Original v0.15 defaults |
| v0.16 Scout | 30 s | 10 s | 40 | 16 / 4 / 3 |
| v0.16 Explore | 60 s | 20 s | 80 | 32 / 8 / 5 |
| v0.16 Deep | 120 s | 40 s | 160 | 64 / 12 / 8 |

These are **not** the normal UI budgets of 120/600/1,800 seconds and 40/160/400 configurations. Version, routing, breadth, starting recipes and tuning allocations differ, so this is not an isolated causal experiment on one change. It is not a reproduction of any published score or a clinical-use assessment.

## 5. Measured results

| Dataset / variant | Selection-CV score | Held-out score | Change from v0.15 | Search seconds | Completed configurations / distinct pipeline IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wisconsin / v0.15 | 98.3568% | 97.9021% | — | 18.90 | 40 / 24 |
| Wisconsin / Scout | 98.3568% | 97.9021% | Equal accuracy | 11.06 | 40 / 18 |
| Wisconsin / Explore | 98.3568% | 97.9021% | Equal accuracy | 24.71 | 80 / 34 |
| Wisconsin / Deep | 98.1221% | 97.9021% | Equal accuracy | 77.67 | 159 / 33 |
| Diabetes / v0.15 | 56.0121 | 54.4080 | — | 7.70 | 40 / 24 |
| Diabetes / Scout | 56.0279 | 54.6078 | 0.367% higher RMSE | 5.61 | 40 / 18 |
| Diabetes / Explore | 56.0391 | 54.5588 | 0.277% higher RMSE | 11.76 | 79 / 33 |
| Diabetes / Deep | 55.0565 | 54.9470 | 0.991% higher RMSE | 32.46 | 160 / 40 |

Search seconds exclude final report assembly and bundle saving. Full fitting wall times are also recorded in the summary. The configuration count can contain several parameter settings for one pipeline. Distinct pipeline IDs identify task/representation/learner combinations, not independent algorithms, and include baseline and completed-ensemble IDs. One slot is reserved for a potential ensemble; when no ensemble improves the CV objective, no fitted ensemble row is added, leaving a count one below the cap. On Wisconsin, Explore and Deep both completed all 32 compatible non-baseline templates plus the baseline; Explore's additional fitted ensemble explains its 34 versus 33 distinct IDs.

On this sample, each new depth **tied one dataset and was worse on the other**. No new depth beat v0.15 on either held-out endpoint. Scout was faster on these two small tasks, but two runs on one host do not establish a general speedup. Deeper search improved diabetes CV while its held-out RMSE increased. The depth policies are separate searches, not nested continuations that retain the exact Scout incumbent.

## 6. Error and bottleneck analysis

**Wall time was not the stopping constraint here.** All eight searches reported `trial_limit`. Deep left 42.33 seconds unused on Wisconsin and 87.54 seconds unused on diabetes. Simply raising a time budget while keeping the same configuration cap would not extend these observed searches. Larger caps and smarter allocation can increase work, but cannot guarantee better unseen-data performance.

**Coverage lost an effective recipe in the shorter searches.** The old diabetes winner combined PCA-Huber and PCA-Ridge. Both families remain available in the new version. Scout completed no Huber recipe; Explore completed raw Huber but did not shortlist PCA-Huber. Deep did complete 13 PCA-Huber configurations, but did not sample the exact old winning configuration. Thus the observed short-search loss is partly a routing/representation-coverage issue, rather than an architecture absent from the registry. The trace supports that distinction; it does not prove how an unrun candidate would score on the held-out set.

**Better selection CV did not guarantee better held-out ranking.** Deep chose an ensemble of the new additive spline-ridge model and PCA-Ridge. Its CV RMSE of 55.0565 improved on 56.0121, while held-out RMSE increased from 54.4080 to 54.9470. That is an observed validation-to-test ranking reversal. A single split does not identify whether sampling noise, selection optimism or another source dominates; it does establish why adding models and tuning is insufficient to promise non-regression.

**Ensemble pruning can discard useful complementarity.** Wisconsin's v0.15 and Explore winner combined 75% MLP with 25% PCA-logistic. Deep completed those same underlying recipes, but a later MLP displaced the earlier MLP before final ensemble testing because the pool retains the best individual configuration per family/representation. An individually stronger candidate can be less complementary to another model. This is a concrete limitation of the current ensemble pool, even though held-out accuracy happened to tie. The study did not score all retained candidates on TEST, so it does not quantify an oracle selection gap.

**Equal classification accuracy concealed different errors.** Each selected classifier made three errors among 143 rows, with the same class-0/class-1 confusion counts `[[51, 2], [1, 89]]`. Explore matched the baseline predictions. Scout and Deep each disagreed with the baseline on two rows and shared only two of its three incorrect rows. A tied headline score therefore does not mean identical predictions. Per-class recall was 96.23% and 98.89% in this split.

**Regression errors were concentrated and shared.** Mean prediction minus actual was approximately -17.8 to -18.2 across all four fits, showing underprediction on this held-out sample. The ten largest errors among 111 rows contributed 38.9–40.5% of squared error. The deeper search did not remove that concentration. These are descriptive findings about this split, not evidence of a population-wide bias.

The post-hoc paired bootstrap used only the frozen predictions, 10,000 paired resamples and seed 20261130. Its conditional 95% percentile intervals for RMSE change versus v0.15 were:

| New depth | Observed RMSE increase | Conditional paired interval |
| --- | ---: | --- |
| Scout | +0.1999 | -0.2198 to +0.6099 |
| Explore | +0.1508 | -0.1530 to +0.4430 |
| Deep | +0.5390 | -1.1312 to +2.1924 |

All intervals include zero. They describe uncertainty from these held-out rows conditional on the fitted models; they omit training/search variability, were not prespecified inferential endpoints, and do not demonstrate equivalence, superiority or noninferiority. The observed regressions remain reported as regressions.

Further work toward consistent reference matching needs protected reference/incumbent recipes, coverage audits down to representation and parameters, and more reliable validation across datasets and splits. Those are directions identified by this release's evidence, not claims that this release already guarantees reference parity. The frozen models were not changed after this analysis.

## 7. Update and interface verification

The update package preserves the installed environment and protected workspace/data/model paths, verifies payload hashes, checks expected old source, backs up changes and rolls back failed writes or failed imports. Launch and update paths do not invoke pip. Normal startup checks the active Studio dependencies; the retained legacy research interface has a separate Streamlit requirement.

The real CLI update was applied to a disposable exact v0.15 installation using the existing interpreter. It replaced 44 source files in that QA snapshot, imported v0.16 successfully, served health/HTML/JavaScript/CSS with four HTTP 200 responses, and exposed all three priority sliders and search depths. Reapplying the same patch changed zero files and retained one backup. Sentinels in `.venv`, workspace, models, datasets and reports remained intact. The before/after inventory of 141 distributions had identical hashes. Final documentation and verification receipts were completed after that snapshot; the production backend and frontend remained identical. The final archives receive separate member-by-member integrity checks.

The first integration assertion failed because the disposable QA harness requested `styles.css` instead of the actual `style.css`. Only the harness was corrected. The receipt preserves that failure, the exact route statuses, and the successful rerun; no product fix was required. Details are in `reports/v16_validation/update_integration.json`.

The frontend's 44 checks execute the actual JavaScript against genuine inspection, run, prediction and evaluation responses. They cover importance serialization, plan invalidation, zero-weight rejection, guardrail units, depth mapping, error/retry separation, live eligible scores, stored-run policies, Pareto filtering, audit counts, evaluation boundaries, safe text and downloads, and navigation. Controlled ranking edge cases are labelled test-only, not extra training results.

**Live browser verification was unavailable.** The installed Chromium wrapper lacked an executable; the official browser download was denied; the cloud browser could not reach the local preview. Static desktop and phone-width HTML/CSS renders were reviewed as approximations only. This cannot establish animation quality, real scrolling, touch behavior, native control rendering or cross-browser layout. Native Windows and macOS execution were also unavailable; batch syntax/line endings, Unix launch behavior and the platform-independent updater were checked. No substitute is presented as a live-browser or native-Windows pass.

## 8. Evidence and reproduction

The full Model Studio ZIP includes this report and the compact machine-readable receipts. The Quick Update modifies source and guides while preserving the existing installation's protected reports; use the full ZIP to inspect the complete new receipt collection.

- `reports/v16_validation/search_check/protocol.json`: registered jobs, splits, source/environment identities and scope.
- `reports/v16_validation/search_check/seal.json`: all-fit freeze before evaluation.
- `reports/v16_validation/search_check/summary.json`: all eight terminal outcomes.
- `reports/v16_validation/search_check/evidence/`: copies of frozen fit/evaluation receipts, predictions, routing, reports and search traces. Binary models and embedded runtimes are excluded from the application release.
- `reports/v16_validation/search_check/evidence_manifest.json`: hashes connecting the lightweight copies to their original paths.
- `reports/v16_validation/search_check/error_analysis.json`: descriptive error analysis and conditional bootstrap intervals.
- `reports/v16_validation/release_validation.json`: consolidated verification index.

`scripts/check_v16_search.py` contains the registered fitting/sealing/evaluation workflow. A fresh rerun requires a separate output directory and the exact v0.15 source; it will produce new measured timings and potentially different results. `python scripts/analyze_v16_search.py` can recompute the descriptive diagnostics from the included frozen predictions without loading or fitting models. That script checks protocol, seal and prediction hashes first.

Historical v0.15 reports and their 2-of-7 reference result remain historical and are labelled that way in the interface. They are not v0.16 accuracy evidence. **Consistently matching or exceeding the best published reference remains unproven.**
