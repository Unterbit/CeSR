# M6 research-only quality diagnostic

This offline prototype tests candidate-conditioned pairwise quality ranking on compatible full training-CV portfolios. It is not connected to the search router, creates no deployable model, and cannot activate a learned policy. It does not implement runtime or censoring models, completion probability, calibrated uncertainty, out-of-distribution fallback, temporal or prequential validation, snapshot promotion, or the matched-compute evaluation required for M6.

The checker creates a read-only SQLite backup, records its SHA-256, and queries the existing compatible experience projection with legacy imports disabled. It requires the same task, input, metric, split, fold count and environment; it can exclude named lineages and fingerprints. Each declared lineage contributes at most one latest compatible portfolio, and duplicate declared lineages are rejected. Related variants must be assigned the same lineage or explicitly excluded. It never reads independent test outcomes.

Within each leave-one-lineage-out fold, feature imputation and scaling, candidate vocabulary and the pairwise logistic model are fit on the other lineages only. A portfolio contributes equal total pair weight; comparisons use only actually observed candidates, skip tied losses, and compare lower-is-better losses within that portfolio. The best observed loss per pipeline can still favor uneven tuning, and the observed search portfolio is missing-not-at-random. The diagnostic reports candidate coverage, top-one hits against all observed candidates, a source-frequency baseline, and a uniform-choice expectation. These are training-CV diagnostics, not calibrated probabilities or deployment outcomes.

The activation flag is always false. Fewer than 50 distinct development lineages are explicitly ineligible; reaching that count alone would not satisfy the remaining held-out improvement, calibration, provenance and promotion requirements.

From the source root, with a fresh private output directory:

```powershell
.\.venv\Scripts\python.exe scripts/check_m6_quality_research.py --experience .local-validation/NEW_OPENML_SEED/experience.sqlite3 --out .local-validation/NEW_QUALITY_CHECK
```

On 2026-12-01, the three-family OpenML development ledger produced three completed folds. The research model and source-frequency baseline each chose a tied-or-unique observed best candidate in all three folds; the uniform-choice expected total was one hit. This tiny, previously observed dataset cannot establish a comparative advantage, calibration or transfer to new tasks. The receipt is `reports/collective_pilot/m6_quality_research_development.json`. Six focused tests covering synthetic fixtures, ties, excluded or unknown candidates, ignored test fields, duplicate lineages and activation gating passed. The actual snapshot and private ledger remain in ignored local storage.

An additional run excluding Iris returned two source lineages, no completed folds and no activation, as expected from the minimum two training lineages per fold. No source model or independent evaluation data were written.
