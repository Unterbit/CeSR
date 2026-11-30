# CeSR frozen model-selection audit

Synthetic development frozen arms

Evidence: synthetic_development

Every registered training outcome was frozen before TEST evaluation. The delivered model remains the TRAIN-CV choice.

| Variant | Role | Targets reached | Successful models | Training seconds |
|---|---|---:|---:|---:|
| cold | blind_search | 0/0 | 1/1 | 2.89 |
| neighbor | blind_search | 0/0 | 1/1 | 3.32 |

## Frozen outcomes

| Dataset | Variant | Status | Metric | Score | Reference | Selector regret |
|---|---|---|---|---:|---:|---:|
| synthetic_125 | neighbor | complete | accuracy | 0.8333333 | — | 0.06666667 |
| synthetic_125 | cold | complete | accuracy | 0.8333333 | — | 0.06666667 |

## Interpretation

- **synthetic_125 / neighbor / seed 42**: tested portfolio has not demonstrated reference parity.
- **synthetic_125 / cold / seed 42**: tested portfolio has not demonstrated reference parity.

## Limits

- Published targets are scalar point references; no equivalence or significance against them is established.
- The best audited candidate is retrospective diagnostic evidence, never the deployed selection.
- Reference reproduction variants are reference-informed and excluded from blind-search claims. Their score comes from a TRAIN-CV-frozen requested reference candidate; successful baseline delivery never counts as reference completion.
- RMSE magnitudes are not averaged across datasets with different target units.
- Single-seed development re-evaluations do not establish consistency on unseen dataset families.
- Backend caches are not reset between runs; compilation and process startup contribute to the measured budgets.
