# Forge policy comparison gates

Forge can preregister a local, fail-closed comparison of a candidate against a
current policy or cold search. The result is evidence for a reviewer: **it does
not activate, replace, sign, publish, or deploy any policy**. An existing policy
and its package remain available for rollback.

## Workflow

1. Register both studies with the same datasets, independent lineage IDs,
   metric, seeds, backend version, environment and resource limits. For a
   direct policy comparison use the same Cortex scheduling mode in both arms.
   Studies can be the same directory if the variants are in the same study.
2. Register a gate **before either study opens its test data**. Choose all
   thresholds before looking at results. Register a second gate at this point
   if the same candidate also needs comparison against cold search.
3. Train every registered job and seal the studies. A gate cannot assess until
   both seals verify and every registered job has a terminal receipt.
4. Assess the gate. It checks the frozen studies and model artifacts, hashes
   the training and test files, checks exact overlap and declared group/time
   boundaries, then recomputes each score from the sealed model. It does not
   trust a mutable summary as the source of the scores.
5. Review the per-run results, thresholds, source provenance, failures and
   limitations before considering any later promotion. A failed or incomplete
   pair prevents a positive review decision; it is never silently dropped.

In the local dashboard, use **Compare a candidate policy**. The study fields
are local paths to registered study folders. Select `development` for ordinary
experimentation. `independent_holdout` is a declaration in each dataset's
study manifest, not proof that people, data or source lineages are independent.
The `heldout_review` mode additionally requires at least three declared
independent holdout lineages, a positive minimum gain, no local history, and
verified local research policies whose provenance excludes those lineages.
Pilot packages and other history modes are not supported for that review mode.

The corresponding CLI commands are:

```powershell
python -m forge.cli gate-register --config C:\path\gate.json --out C:\path\new-gate
python -m forge.cli gate-assess --out C:\path\new-gate
```

Example gate configuration (replace paths and choose thresholds appropriate to
the metric before opening any test data):

```json
{
  "format": 1,
  "mode": "development",
  "champion": {"study": "C:/experiments/current", "variant": "old_learned"},
  "candidate": {"study": "C:/experiments/candidate", "variant": "new_learned"},
  "criteria": {
    "min_lineages": 3,
    "min_mean_gain": 0.005,
    "min_lower_gain": 0.0,
    "max_lineage_regression": 0.02,
    "max_run_regression": 0.05,
    "max_runtime_ratio": 1.5,
    "recall_guard": {"positive_label": "1", "min_recall": 0.8, "max_regression": 0.05}
  }
}
```

Gains and regression limits use the native unit of **one common metric**. For
accuracy, `0.01` is one percentage point; for RMSE and MAE, it is one unit of
the measured error. Repeated seeds are averaged within their declared lineage;
they are not counted as independent datasets. The interval bootstraps lineage
means, not patients, and is unstable with very few lineages. Runtime is an
observed wall-time ratio, not proof of equal physical compute.

The optional recall guard is evaluated on every paired binary-classification
run, not only on an average. Both models must use the specified positive label;
the candidate must meet the minimum recall and cannot lose more recall than
the specified regression limit. A missing recall fails the check. Choose the
positive label and thresholds for the actual task before opening the test;
remove `recall_guard` for nonbinary or regression studies. The complete
available metric reports and confusion matrices are saved for each pair.
Recall alone does not guard specificity or other harms. Review the saved
confusion matrices and those metrics separately; there is no automatic
specificity threshold in this version of the gate.

Development mode always reports `development_only`, even if its checks pass.
Held-out mode can report `eligible_for_review` or `not_eligible`. A passed gate
cannot guarantee improvement on every future dataset. A fixed gate is not a
substitute for reviewing dataset rights, related subjects, near-duplicates,
selection bias, competing risks, clinical validity, or deployment constraints.
Once assessment begins, the involved study evaluation markers prevent another
gate from being registered after the results are seen.
