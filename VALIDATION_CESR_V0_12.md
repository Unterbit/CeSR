# CeSR v0.12 verification and measured release status

Date: 17 November 2026. Primary seed: 42. Stability seeds: 137 and 271.

## Release decision

The expanded selector is **experimental**. Its validation and audit machinery is more complete, but the frozen experiment does not establish an improvement in model-selection accuracy. Equal-dataset mean accuracy on the six classification datasets unused in the recorded prior artifact fell from **83.5860% to 78.9087%**, with two wins, two ties and two losses. Publication-best matches fell from three to two. None of the three new regression selections matched the strongest original published score or the best audited candidate in its own pool.

The original selector is preserved in `paretosignal/blind_search_v11.py` and is runnable through `python cesr.py blind-legacy`. The expanded route is `python cesr.py blind`. The default dashboard visibly identifies the expanded search as experimental. No candidate definition, selector rule or primary seed was changed after viewing test scores.

The complete analysis is `reports/v12_analysis/CeSR_v0_12_Analysis_and_Error_Report.pdf`. Exact primary results are in `CeSR_v0_12_Benchmark_Results.csv` and the classification/regression-specific tables in the same directory. `error_analysis.json` records the complete supplementary error audit.

## Executed study

| Item | Completed evidence |
|---|---:|
| Public labeled datasets | 11 |
| Classification datasets | 8: six fresh locally, two development retests |
| Regression datasets | 3, including two related flood tasks |
| Unique searches | 57: 24 original classifiers, 24 expanded classifiers, nine regressors |
| Candidate configurations scored on held-out tests | 1,554 |
| Recorded outer fold scores | 15,540 |
| Actual outer-fold candidate fit jobs | 15,060; 480 fixed-vote fold scores reuse aligned member predictions |
| Additional unique all-training audit refits | 1,497; 57 frozen primary winners reused |
| Recorded candidate search/audit exceptions | 0 / 0 |
| Source files matched to the exact publication archives | 22 / 22 |

Repeated seeds reuse the same official partitions; they are not independent validation datasets. The all-candidate test audit and the strongest per-dataset published score are hindsight diagnostic targets. They never replace the training-only winner. Two diagnostic audits may have executed redundantly under overlapping workers; this is documented in `execution_notes.json` and does not add independent evidence.

The distributed public benchmark input files are included in `benchmark_data/`, with their source records. Download scripts verify or restore the prescribed bytes. Publication score tables, immutable source commits and file checksums are in `reports/v12_analysis/sources/`. Older reports remain in the package as historical records; this v0.12 report is the current interpretation.

## Implementation verification

The default suite passed **91 tests** before final UI integration. Follow-up checks passed two new boundary/OOF alignment tests and four UI tests, two of which were already covered by that full run. This gives **95 unique verified default tests**, not a single 95-test execution. Three optional slow/vendor tests were excluded by the project's default configuration.

All 107 base candidate definitions were cloned successfully. Nine signal feature views and the ROCKET, DTW and fixed-voting wrappers passed interface smoke checks. This validates interfaces, not predictive superiority.

Linux and Python 3.12 were exercised. Native Windows execution, a complete manual browser audit and optional PySR/vendor integrations were not performed. The Windows launchers and installation references were updated without claiming a native run.

The model-selection source hashes in all 57 protocols were verified against the final frozen files. The error audit covers all 57 training logs: nine runs contain 125 captured convergence-warning messages, attributed to unselected Huber/ElasticNet candidates. Warning suppression can hide repetitions, so these are captured-message counts. No exception is not the same as numerical convergence.

## Saved model compatibility

All 57 benchmark model bundles contain the inference schema and training-only metadata expected by the CLI. Metadata enrichment did not refit estimators, change parameters or change selection. Canonical complete fitted-state hashes were unchanged for every estimator. Raw serialization hashes can differ for sklearn tree nodes because unused memory padding is not deterministic; the verification preserves every named state field and excludes only padding.

Two actual frozen-model CLI evaluations, ItalyPowerDemand and FloodModeling1 at seed 42, reproduced the delivered predictions. The exact checks are in `reports/v12_analysis/cli_smoke/verification.json`; all bundle checks are in `model_metadata_update_manifest.json`.

## Material evidence limits

- The six fresh classification datasets include four spectroscopy tasks, not six independent domains.
- Unknown subject or temporal dependence limits ordinary row bootstrap and binomial intervals.
- Covid3Month has two official test rows matching training features and targets. The same frozen model still performs poorly on the remaining 59 rows; the official 61-row result remains the matched publication comparison.
- Wine is the only fresh classification comparison surviving Holm correction, and its direction is deterioration. Tiny samples and sparse discordant pairs limit close-rank inference.
- The benchmark does not validate symbolic equation recovery, categorical predictors, multivariate/unequal-length series, calibrated probabilities, prospective forecasting or a hard runtime limit.

The next selector revision needs train-only development plus another independently frozen evaluation suite. Choosing models, thresholds or seeds using the delivered test audit and reporting those results as fresh would invalidate the intended evaluation.
