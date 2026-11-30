# CeSR frozen model-selection audit

Three-task policy, portfolio and reference architecture audit

Evidence: development_re_evaluation

Every registered training outcome was frozen before TEST evaluation. The delivered model remains the TRAIN-CV choice.

| Variant | Role | Targets reached | Successful models | Training seconds |
|---|---|---:|---:|---:|
| legacy_120s | blind_search | 0/3 | 3/3 | 298.22 |
| coverage_first_120s | blind_search | 1/3 | 3/3 | 357.68 |
| portfolio_360s | fixed_portfolio | 1/3 | 3/3 | 840.58 |
| reference_architecture_360s | reference_reproduction | 0/3 | 1/3 | 717.12 |

## Frozen outcomes

| Dataset | Variant | Status | Metric | Score | Reference | Selector regret |
|---|---|---|---|---:|---:|---:|
| CricketX | legacy_120s | complete | accuracy | 0.8128205 | 0.8487179 | 0 |
| WindTurbinePower | portfolio_360s | complete | rmse | 41.70665 | 44.7241 | 0 |
| CricketX | portfolio_360s | complete | accuracy | 0.8051282 | 0.8487179 | 0.007692308 |
| CricketX | reference_architecture_360s | reference_not_completed | accuracy | — | 0.8487179 | — |
| NaturalGasPricesSentiment | portfolio_360s | complete | rmse | 0.04928989 | 0.04681462 | 0 |
| WindTurbinePower | legacy_120s | complete | rmse | 89.69838 | 44.7241 | 0 |
| WindTurbinePower | reference_architecture_360s | reference_not_completed | rmse | — | 44.7241 | — |
| NaturalGasPricesSentiment | reference_architecture_360s | complete | rmse | 0.04928989 | 0.04681462 | 0 |
| NaturalGasPricesSentiment | coverage_first_120s | complete | rmse | 0.04928989 | 0.04681462 | 0.001173602 |
| NaturalGasPricesSentiment | legacy_120s | complete | rmse | 0.0544899 | 0.04681462 | 0 |
| WindTurbinePower | coverage_first_120s | complete | rmse | 41.70665 | 44.7241 | 0 |
| CricketX | coverage_first_120s | complete | accuracy | 0.8128205 | 0.8487179 | 0 |

## Interpretation

- **CricketX / legacy_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **CricketX / portfolio_360s / seed 42**: tested portfolio has not demonstrated reference parity.
- **CricketX / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **WindTurbinePower / portfolio_360s / seed 42**: selected model reached reference.
- **WindTurbinePower / legacy_120s / seed 42**: competitive candidate found in other registered run.
- **WindTurbinePower / coverage_first_120s / seed 42**: selected model reached reference.
- **NaturalGasPricesSentiment / portfolio_360s / seed 42**: tested portfolio has not demonstrated reference parity.
- **NaturalGasPricesSentiment / coverage_first_120s / seed 42**: tested portfolio has not demonstrated reference parity.
- **NaturalGasPricesSentiment / legacy_120s / seed 42**: tested portfolio has not demonstrated reference parity.

## Limits

- Published targets are scalar point references; no equivalence or significance against them is established.
- The best audited candidate is retrospective diagnostic evidence, never the deployed selection.
- Reference reproduction variants are reference-informed and excluded from blind-search claims. Their score comes from a TRAIN-CV-frozen requested reference candidate; successful baseline delivery never counts as reference completion.
- RMSE magnitudes are not averaged across datasets with different target units.
- Single-seed development re-evaluations do not establish consistency on unseen dataset families.
- Backend caches are not reset between runs; compilation and process startup contribute to the measured budgets.
