# M6 nested ensemble worker prototype

The experimental `confirm_frozen_ensemble` worker operation evaluates two to four pre-frozen member recipes on supplied outer folds. It is a development primitive, not a search, Studio or model-delivery option. Existing search and ensemble behavior remains unchanged. The caller must freeze recipes before examining outer scores and supply the same outer folds used for other finalists.

For each outer fold the worker creates common inner folds using only the outer training subset. Each member's inner model and data profile use that inner fold's training rows. The worker aligns classification probabilities to the encoded class order, rejects members without probabilities, and compares a limited deterministic set of equal and pairwise convex weights using the mean inner-fold score. It then refits the selected members and their profile on the outer training subset, predicts the held-out outer rows, and only then reads their labels to score the blend. Chronological inner and outer folds preserve order, timestamps and the requested gap; group folds preserve whole groups. Invalid, incomplete, duplicate or overlapping evidence fails rather than relaxing the boundary. Time-series rows not covered by inner validation remain masked.

The operation runs under the existing bounded worker's process-tree memory, thread and timeout controls. It records fold memberships, tested weight options and their fold scores, chosen weights, fit counts and outer scores, but does not return labels or prediction vectors. These derived records can still be sensitive and should remain local. `audit_nested_evidence` reconstructs membership and the weight-ranking rule from the recorded evidence and supplied training metadata; it cannot independently reproduce model fits or predictions. Its verified status does not prove predictive performance.

This work does **not** implement complete ensemble confirmation in CeSR search. Integrating frozen ensemble identities, reserving and accounting for nested fits, comparing the ensemble with individual finalists on the identical confirmation folds, training and exporting the final full-TRAIN blend, handling failures and fallback, and exposing the result through the existing audits and Studio all remain. The prototype is also not the specification's nested audit of the entire adaptive search, which must rerun profiling, routing and search within each outer training fold. The fixed member recipes here are not independently selected for every outer fold, and the result is not independent test evidence.

## Reproduce the synthetic development check

From the existing source environment, select a new output directory:

```powershell
.\.venv\Scripts\python.exe scripts/check_m6_nested_ensemble.py --out .local-validation/NEW_NESTED_CHECK
.\.venv\Scripts\python.exe -m pytest -q tests/test_m6_nested_ensemble.py
```

On 2026-12-01, the synthetic 120-row classification check used three outer and three inner folds, logistic regression and a decision tree, one worker thread, and a 45-second timeout. It completed 18 inner member fits and six outer refits. The recorded outer-fold accuracies were 0.875, 0.775 and 0.75, and the selected weights were 0.75 and 0.25 for each fold. Worker elapsed time was 2.437 seconds and sampled peak worker-tree RSS was 164.2 MiB. The recorded-evidence audit passed. This single training-only synthetic check is not a benchmark or evidence of generalization improvement. The sanitized receipt is `reports/collective_pilot/m6_nested_ensemble_development.json`.

The focused tests exercise changed outer labels, inner-profile row boundaries, IID/group/time membership, multiclass probabilities, incomplete and tampered evidence, and bounded-worker timeout and failure handling. After the final changes, the nested-ensemble, Studio and multi-fidelity regression command returned 17 passed with one dependency deprecation warning; the focused nested-ensemble suite returned 8 passed. No external dataset or held-out TEST was used.
