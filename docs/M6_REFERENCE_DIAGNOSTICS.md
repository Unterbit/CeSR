# M6 increment: reference-regret diagnostics

The existing registered audit freezes model selection before it opens evaluation data. It now records `published_reference_regret` in each new evaluation and study summary, after the evaluation; this diagnostic never enters training, routing, or selection. Existing strict point comparisons and already completed frozen evaluations are unchanged. It does not itself verify that a source or protocol is comparable and does not establish statistical equivalence or scientific performance.

Declare a reference in the dataset's registered audit configuration before training, for example:

```json
{"score": 0.9738, "metric": "accuracy", "comparability": "verified_comparable", "comparability_explanation": "Same declared evaluation split and metric", "provenance": "Citation and independently checked score provenance"}
```

The operator must actually establish comparability; the program records the declaration and requires its explanation and provenance, but does not verify them. Other statuses are `partially_comparable`, `incomparable`, `unknown`, and `unavailable`; omitted status defaults to `unknown`. The 5% result is suppressed unless comparability was declared verified. Ratios use relative degradation from the reference for bounded higher-is-better scores and lower-is-better errors. A zero reference has no relative ratio; zero reference error requires exactly zero. R² uses an absolute loss gap without an automatic tolerance. Missing or nonfinite observations are unavailable, not imputed. The 5% boundary includes numerical roundoff only.

On Windows, `python -m pytest -q tests/test_v15_audits.py tests/test_v16_selection.py` returned 46 passed and three slow tests deselected. The explicitly selected slow frozen-audit integration test passed separately with `python -m pytest -o addopts='' -q tests/test_v15_audits.py::test_real_fixed_portfolio_freeze_predict_and_retained_candidate_audit`. Adaptive multi-fidelity search, finalist confirmation, leakage-safe ensemble confirmation, learned v2 policies and the independent matched-budget studies remain future work; this diagnostic is an initial M6 increment, not completion of M6.
