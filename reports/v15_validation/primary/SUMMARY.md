# CeSR frozen model-selection audit

Seven-task v0.15 development evaluation

Evidence: development_re_evaluation

Every registered training outcome was frozen before TEST evaluation. The delivered model remains the TRAIN-CV choice.

| Variant | Role | Targets reached | Successful models | Training seconds |
|---|---|---:|---:|---:|
| coverage_first_120s | blind_search | 2/7 | 7/7 | 826.30 |

## Frozen outcomes

| Dataset | Variant | Status | Metric | Score | Reference | Selector regret |
|---|---|---|---|---:|---:|---:|
| WindTurbinePower | coverage_first_120s | complete | rmse | 41.70665 | 44.7241 | 0 |
| SwedishLeaf | coverage_first_120s | complete | accuracy | 0.976 | 0.9792 | 0.0032 |
| SonyAIBORobotSurface2 | coverage_first_120s | complete | accuracy | 0.8740818 | 0.9737671 | 0.07660021 |
| NaturalGasPricesSentiment | coverage_first_120s | complete | rmse | 0.04928989 | 0.04681462 | 0.001173602 |
| Meat | coverage_first_120s | complete | accuracy | 0.9 | 1 | 0.06666667 |
| CricketX | coverage_first_120s | complete | accuracy | 0.8128205 | 0.8487179 | 0 |
| ECGFiveDays | coverage_first_120s | complete | accuracy | 1 | 1 | 0 |

## Interpretation

- **ECGFiveDays / coverage_first_120s / seed 42**: selected model reached reference.
- **SwedishLeaf / coverage_first_120s / seed 42**: completed candidate reached reference but selection missed.
- **CricketX / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **SonyAIBORobotSurface2 / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **Meat / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **WindTurbinePower / coverage_first_120s / seed 42**: selected model reached reference.
- **NaturalGasPricesSentiment / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.

## Limits

- Published targets are scalar point references; no equivalence or significance against them is established.
- The best audited candidate is retrospective diagnostic evidence, never the deployed selection.
- Reference reproduction variants are reference-informed and excluded from blind-search claims. Their score comes from a TRAIN-CV-frozen requested reference candidate; successful baseline delivery never counts as reference completion.
- RMSE magnitudes are not averaged across datasets with different target units.
- Single-seed development re-evaluations do not establish consistency on unseen dataset families.
- Backend caches are not reset between runs; compilation and process startup contribute to the measured budgets.
