# M6 discovery experience with finalist confirmation

Experimental common-fold confirmation can explicitly save **discovery-CV** observations to the existing private experience ledger during a fresh single-model search. The confirmed score is used for the current selection and reported separately; confirmation attempts, confirmation scores and the confirmation-selected incumbent are not written to the ledger. A confirmation fallback still saves only discovery evidence and leaves existing incumbents unchanged. This prevents a trial evaluated on one set of folds from being recorded as an incumbent selected on another.

This combination currently requires `adaptive_multifidelity`, `confirmation_mode=common_cv`, `ensemble=False`, `experience_mode=read_write`, `resume_mode=off`, `meta_routing=heuristic`, no checkpoint retention, no legacy history and no retained candidate artifacts. It does not use previous local experience to guide the current run. Studio offers the combination through **Use and save local experience**, **Fresh search**, **Standard priorities** and confirmation; it does not change the user's controls automatically. Contribution during confirmation remains disabled. Neighbor routing, warm starts, retained checkpoints and nested-ensemble confirmation with experience remain unsupported.

The existing SQLite schema is unchanged. Run settings record the confirmation mode and repeat count, while trial and fold records retain their original discovery evidence types. If experience recording fails, the existing cold-search fallback continues and reports a warning; no persistence is claimed. Derived training metadata may be sensitive and remain subject to the workspace's local privacy and deletion controls.

## Reproduce the synthetic check

```powershell
.\.venv\Scripts\python.exe scripts/check_m6_experience_confirmation.py --out .local-validation/NEW_EXPERIENCE_CHECK
.\.venv\Scripts\python.exe -m pytest -q tests/test_m6_experience_confirmation.py tests/test_m6_studio.py
```

On 2026-12-01, a synthetic 120-row classification run with a 45-second allowance, ten trial slots, three folds and two requested confirmation repeats completed. The local ledger contained four full training-CV and two screening-CV trial records, zero confirmation-score records and zero incumbents. Logistic regression's discovery score was 0.8417 and its confirmation score was 0.8208 on different training folds; the confirmation audit and 120-prediction model reload check passed. Fit and save took 9.266 seconds. This is an integration check, not independent performance or transfer evidence. The sanitized receipt is `reports/collective_pilot/m6_confirmation_experience_development.json`.

The first invocation of the checker trained successfully but failed during temporary-directory cleanup because its SQLite read connection remained open on Windows. The checker now closes the connection explicitly; the rerun completed in a new output directory. A separate injected-write-failure test initially used an incorrect assertion that the engine lacked a run-ID attribute; it is initialized to `None`. The corrected test passed. Existing private data and the failed local artifacts were not deleted.

The combined confirmation, experience-continuation, Studio and contribution-projection regression suite returned 49 passed with one dependency deprecation warning. The Studio recorded-receipt DOM workflow returned 50 checks passed; it is not a live-browser layout test. Tests also exercised preservation of a prior incumbent and the warning path for a failed experience write.
