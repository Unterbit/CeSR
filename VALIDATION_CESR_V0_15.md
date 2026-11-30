# CeSR v0.15 - release validation

New Studio and auditable search; 2/7 primary reference targets reached

## What the measurements show

- The fixed two-minute primary runs matched or exceeded 2 of 7 published point targets. Single-seed development results do not establish consistent reference parity.
- Against the prior v0.14 development results, 3 tasks improved, 3 tied, 1 regressed and 0 could not be compared because a finite completed score was unavailable. All 7 tasks remain in the declared denominator. Search, candidate recipes and per-trial ceilings changed, so this is not a policy-only causal comparison.
- In 7 of 7 primary runs with measurable selection evidence (7 declared), the selected model was the strongest eligible completed TRAIN-CV choice. Among 7 runs with recorded coverage, 6 to 20 distinct full-CV pipelines completed, despite a catalog of 399 templates.
- The frozen retained-candidate audit found a better TEST candidate in 4 of 7 measurable primary runs (7 declared). That is retrospective selector regret within the scored pool, not an alternative deployable winner.
- Reference-level predictions existed among completed eligible primary candidates but were not selected on TRAIN-CV for: SwedishLeaf.
- Requested-reference trials have recorded timeouts for CricketX (configured ceiling 350 s), WindTurbinePower (configured ceiling 350 s). Actual allocation is also bounded by the remaining shared budget. This does not show what their completed accuracy would have been; baseline delivery is excluded from reference reproduction scores.

## Primary results

Accuracy is higher-is-better; RMSE is lower-is-better. All seven tasks are development re-evaluations, not fresh blind tasks.

| Dataset | Metric | v0.14 | v0.15, 120 s | Published point | Match/beat | Selected model |
|---|---|---:|---:|---:|---|---|
| ECGFiveDays | accuracy | 100.00% | 100.00% | 100.00% | Yes | Hydra (raw) |
| SwedishLeaf | accuracy | 97.60% | 97.60% | 97.92% | No | MultiROCKET (raw) |
| CricketX | accuracy | 81.28% | 81.28% | 84.87% | No | MiniROCKET (raw) |
| SonyAIBORobotSurface2 | accuracy | 84.26% | 87.41% | 97.38% | No | Logistic regression (autocorr) |
| Meat | accuracy | 96.67% | 90.00% | 100.00% | No | Hydra (raw) |
| WindTurbinePower | rmse | 78.7388 | 41.7067 | 44.7241 | Yes | extra trees (stats) |
| NaturalGasPricesSentiment | rmse | 0.0544899 | 0.0492899 | 0.0468146 | No | Time Series Forest (raw) |

## Diagnostic runs

Requested reference runs evaluate only a frozen requested architecture that completed. Baselines are never counted as a successful reference reproduction.

| Study | Dataset | Variant | TEST score | Status | Training seconds |
|---|---|---|---:|---|---:|
| diagnostics | CricketX | legacy_120s | 81.28% | complete | 120.4 |
| diagnostics | CricketX | coverage_first_120s | 81.28% | complete | 120.0 |
| diagnostics | CricketX | portfolio_360s | 80.51% | complete | 363.9 |
| diagnostics | CricketX | reference_architecture_360s | Not completed | reference_not_completed | 353.2 |
| diagnostics | WindTurbinePower | legacy_120s | 89.6984 | complete | 120.5 |
| diagnostics | WindTurbinePower | coverage_first_120s | 41.7067 | complete | 118.7 |
| diagnostics | WindTurbinePower | portfolio_360s | 41.7067 | complete | 364.5 |
| diagnostics | WindTurbinePower | reference_architecture_360s | Not completed | reference_not_completed | 353.2 |
| diagnostics | NaturalGasPricesSentiment | legacy_120s | 0.0544899 | complete | 57.3 |
| diagnostics | NaturalGasPricesSentiment | coverage_first_120s | 0.0492899 | complete | 119.0 |
| diagnostics | NaturalGasPricesSentiment | portfolio_360s | 0.0492899 | complete | 112.2 |
| diagnostics | NaturalGasPricesSentiment | reference_architecture_360s | 0.0492899 | complete | 10.7 |
| wind_budget | WindTurbinePower | coverage_first_120s | 41.7067 | complete | 118.8 |
| wind_budget | WindTurbinePower | coverage_first_600s | 41.7067 | complete | 610.9 |

### Unsuccessful declared evaluations

These outcomes remain in their registered denominators. Model delivery and reference completion are separate.

| Study | Dataset | Variant | Evaluation status | Model delivery | Recorded error |
|---|---|---|---|---|---|
| diagnostics | CricketX | reference_architecture_360s | reference_not_completed | complete | No requested reference recipe completed full validation and training; baseline delivery does not count as reference reproduction. |
| diagnostics | WindTurbinePower | reference_architecture_360s | reference_not_completed | complete | No requested reference recipe completed full validation and training; baseline delivery does not count as reference reproduction. |

## Primary search coverage and selection

| Dataset | Full-CV pipelines | Timeouts | CV-best selected | Best retained TEST score | Selector regret |
|---|---:|---:|---|---:|---:|
| ECGFiveDays | 19 | 3 | True | 100.00% | 0 |
| SwedishLeaf | 8 | 2 | True | 97.92% | 0.0032 |
| CricketX | 6 | 2 | True | 81.28% | 0 |
| SonyAIBORobotSurface2 | 20 | 3 | True | 95.07% | 0.0766002 |
| Meat | 8 | 2 | True | 96.67% | 0.0666667 |
| WindTurbinePower | 6 | 3 | True | 41.7067 | 0 |
| NaturalGasPricesSentiment | 19 | 2 | True | 0.0481163 | 0.0011736 |

Retained TEST-best scores are diagnostic and have a retrospective selection advantage; they were never used to replace deployed winners.

## Error analysis

- ECGFiveDays: 0 errors among 861 examples. class 1 recall 100.00% (428/428); class 2 recall 100.00% (433/433).
- SwedishLeaf: 15 errors among 625 examples. class 1 recall 82.61% (38/46); class 3 recall 92.50% (37/40).
- CricketX: 73 errors among 390 examples. class 9 recall 50.00% (20/40); class 6 recall 64.52% (20/31).
- SonyAIBORobotSurface2: 120 errors among 953 examples. class 1 recall 84.38% (308/365); class 2 recall 89.29% (525/588).
- Meat: 6 errors among 60 examples. class 2 recall 80.00% (16/20); class 1 recall 90.00% (18/20).
- WindTurbinePower: RMSE 41.7067, MAE 27.1542, signed bias 6.25577. Worst 10% of examples account for 71.76% of squared error. 1 targets lie outside the training target range; that check alone does not establish an extrapolation mechanism.
- NaturalGasPricesSentiment: RMSE 0.0492899, MAE 0.0422513, signed bias 0.00113542. Worst 10% of examples account for 39.71% of squared error. 0 targets lie outside the training target range; that check alone does not establish an extrapolation mechanism.

## Protocol and limitations

- 21 prespecified fits across three studies. Seven distinct datasets, one seed (42), three TRAIN-only validation folds, strict selection_tolerance=0. All three studies sealed before any v0.15 TEST evaluation.
- Primary: coverage_first, 120-second shared budget, 60-second candidate ceiling, 40-trial cap, retained full-CV candidates. The Studio's default Thorough preset is 600 seconds; primary results do not benchmark that default.
- Diagnostics: CricketX, WindTurbinePower and NaturalGasPricesSentiment, each with legacy and coverage_first at 120 seconds, a fixed portfolio at 360 seconds and a requested reference architecture at 360 seconds.
- Both 360-second diagnostic variants have a 350-second configured candidate ceiling. The fixed portfolio is bounded and may not finish every declared recipe.
- Wind budget: 120 versus 600 seconds, 180-second configured candidate ceiling and 200-trial cap. Internal policy allowances depend on the shared budget, so actual per-candidate time changes with it.
- Two concurrent jobs maximum, one worker thread per fit and 3,072 MiB sampled process-tree memory ceiling. Startup, JIT compilation and warm caches affect timings; no GPU used.
- The diagnostics' repeated coverage_first runs reuse the same dataset, seed and settings. They are not new independent benchmark observations.
- The v0.15 legacy variant preserves the older allocation policy within the new implementation; it is not a binary reproduction of v0.14.
- Published targets are archived best-method scores on original split 0 (40 classifiers or 21 regressors), not matched-compute competitors. Only scalar scores are available.
- Each target is the best archived published result for that task. That retrospective best-method comparison has an advantage over a selector restricted to TRAIN-CV; the target is still reported strictly, without a tolerance band.
- No IID row assumption was asserted for the public archives, so the report does not manufacture confidence intervals from possibly dependent rows. One seed cannot establish consistency across training randomness or new tasks.
- Matching current adapter defaults. Original publication recipes and training details were not fully reconstructed; exact published reproduction is not established.

## Functional verification

Counts from overlapping suites must not be added.

| Suite | Passed | Failed | Skipped | Scope |
|---|---:|---:|---:|---|
| Full regression suite | 320 | 0 | 1 | Broad regression run before the last affected-file fixes; overlapping suites must not be added. |
| Search policy and core engine | 81 | 0 | 0 | Final search-policy, resource, eligibility and adapter-contract gate. |
| Six optional backend execution checks | 6 | 0 | 0 | Generated 24 x 32 data; two folds plus full refit and export/reload prediction parity. Reduced training settings, not accuracy evidence. |
| Final audit protocol checks | 19 | 0 | 0 | Freeze/seal, failed-reference accounting, integrity, uncertainty, and error analysis. |
| Final Studio API checks | 12 | 0 | 0 | Actual train/export/predict/evaluate/cancel plus interpretation and malformed-input boundaries. |

DOM workflow checks: 25 passed. Actual API train/export/predict/evaluate/cancel checks passed. No live-browser or native-Windows visual/execution claim is made.

## Sources

- Archived time-series classification bake-off comparison: https://doi.org/10.1007/s10618-024-01022-1. Original-split column 0. The versioned comparator table and source hashes are included.
- Archived time-series extrinsic regression comparison: https://doi.org/10.1007/s10618-024-01027-w. Original-split RMSE. Different target units must not be averaged.
- Versioned publication score extraction: reports/v13_fresh/sources/published_comparators.json and its hashed original source CSV files.
- Previous CeSR v0.14 frozen development evaluation: reports/v14_validation/public_summary.json. Two-minute global budget but different candidate ceilings and implementation.
