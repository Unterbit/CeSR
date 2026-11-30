# CeSR frozen model-selection audit

Wind shared-time comparison with fixed trial settings

Evidence: development_re_evaluation

Every registered training outcome was frozen before TEST evaluation. The delivered model remains the TRAIN-CV choice.

| Variant | Role | Targets reached | Successful models | Training seconds |
|---|---|---:|---:|---:|
| coverage_first_120s | blind_search | 1/1 | 1/1 | 118.81 |
| coverage_first_600s | blind_search | 1/1 | 1/1 | 610.87 |

## Frozen outcomes

| Dataset | Variant | Status | Metric | Score | Reference | Selector regret |
|---|---|---|---|---:|---:|---:|
| WindTurbinePower | coverage_first_600s | complete | rmse | 41.70665 | 44.7241 | 0 |
| WindTurbinePower | coverage_first_120s | complete | rmse | 41.70665 | 44.7241 | 0 |

## Interpretation

- **WindTurbinePower / coverage_first_600s / seed 42**: selected model reached reference.
- **WindTurbinePower / coverage_first_120s / seed 42**: selected model reached reference.

## Limits

- Published targets are scalar point references; no equivalence or significance against them is established.
- The best audited candidate is retrospective diagnostic evidence, never the deployed selection.
- Reference reproduction variants are reference-informed and excluded from blind-search claims. Their score comes from a TRAIN-CV-frozen requested reference candidate; successful baseline delivery never counts as reference completion.
- RMSE magnitudes are not averaged across datasets with different target units.
- Single-seed development re-evaluations do not establish consistency on unseen dataset families.
- Backend caches are not reset between runs; compilation and process startup contribute to the measured budgets.
