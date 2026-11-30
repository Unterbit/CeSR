# CeSR 0.14: implementation validation and public development re-evaluation

## Outcome

The proposed task-aware architecture is implemented and operational. Its default-budget predictive performance has **not met the requirement to match or exceed the best published modelling method on every task**. This registered seven-task evaluation matched one archived published point target. Against v13 it improved two tasks, tied two, and regressed on three. V13 previously met two of these seven targets.

All seven new models trained, exported, were sealed, and then scored successfully. There were no failed dataset runs. Individual candidate failures/timeouts remain in the traces; a successfully completed run does not mean every candidate succeeded.

## Measured comparison

Accuracy is higher-is-better; RMSE is lower-is-better. Wall time below covers full fit and bundle export on the validation host.

| Dataset | Metric | CeSR v13 | CeSR v14 | Published point target | v14 fit/export |
|---|---|---:|---:|---:|---:|
| ECGFiveDays | accuracy | 100.00% | 100.00% | 100.00% | 14.82 s |
| SwedishLeaf | accuracy | 97.60% | 97.60% | 97.92% | 121.72 s |
| CricketX | accuracy | 82.31% | 81.28% | 84.87% | 120.22 s |
| SonyAIBORobotSurface2 | accuracy | 82.06% | 84.26% | 97.38% | 7.05 s |
| Meat | accuracy | 93.33% | 96.67% | 100.00% | 65.36 s |
| WindTurbinePower | rmse | 41.0487 | 78.7388 | 44.7241 | 121.52 s |
| NaturalGasPricesSentiment | rmse | 0.0528646 | 0.0544899 | 0.0468146 | 45.19 s |

The models used the exact official labelled TRAIN files retained from the previous study. The fixed v14 configuration used a 120-second shared search budget, 30 seconds per trial, 40 trial slots, a 24-template shortlist, three folds and seed 42. Local routing history and symbolic search were disabled. At most two dataset processes ran concurrently. Every selected model was frozen before any TEST file was opened by this harness. There was no test-driven retuning in this run.

These are **development re-evaluations**: the dataset outcomes were already exposed during v13 work. The publication targets are the best archived original-split point scores across 40 classification or 21 regression methods. Compute is not matched to those studies or to the substantially longer v13 searches. The comparison therefore measures this operational configuration; it does not isolate the causal effect of the architecture, establish statistical equivalence, or demonstrate performance on new tasks. The official SwedishLeaf split includes two previously identified train/test duplicate rows, retained to keep the published data assignment intact.

## What the errors show

- **ECGFiveDays:** Fourier features with logistic regression classified all 861 test examples correctly. A simple representation/learner combination can match a strong reference on a particular task.
- **SwedishLeaf:** MultiROCKET achieved 610/625 correct. It ties v13 and is two correct predictions short of the archived target. That small point gap is not evidence of statistical equivalence.
- **CricketX:** MiniROCKET achieved 317/390 correct. Class 9 recall is 50%; 16 class-9 examples were predicted as class 1. Only three distinct pipelines, including the baseline, completed full CV. This records limited fully validated search coverage; it does not establish that any particular untried candidate would have won.
- **SonyAIBORobotSurface2:** An autocorrelation/linear-SVM pipeline improved from 782 to 803 correct predictions versus v13, but its selection-CV accuracy of 96.30% fell to 84.26% on TEST. With 27 training examples, selecting among many pipelines produced a much more optimistic training-CV result than the frozen test result. Both directions of binary confusion contain 75 errors.
- **Meat:** Differenced samples with logistic regression achieved 58/60 correct, versus v13's 56/60. Both remaining errors are class 2 predicted as class 1. The published point target is still higher.
- **WindTurbinePower:** Raw-sample Rotation Forest produced RMSE 78.7388, compared with v13's 41.0487 and the archived target 44.7241. Its selection-CV RMSE was already 82.0831, so this gap is not explained by a large adverse CV-to-test shift. The worst 26 test examples account for 61.11% of squared error; the maximum absolute error is 426.687. Its R² of 0.99247 does not establish competitive RMSE. Only five distinct pipelines, including the baseline, completed full CV.
- **NaturalGasPricesSentiment:** DrCIF produced RMSE 0.0544899, slightly worse than v13's 0.0528646 and above the 0.0468146 reference. Its test RMSE is better than its 0.0674243 selection-CV RMSE. The test set contains only 28 examples. It stopped at the trial limit while wall time remained; a larger time allowance alone does not automatically increase the trial cap.

The full confusion matrices, class recalls, error indices, regression residuals, largest errors, timing and search coverage are in `reports/v14_validation/public_error_analysis.json` and the accompanying CSV files. The package does not retain every candidate as a separate fitted test oracle, so these traces cannot establish global best-model selection regret. The registry also lacks some reference winners, including ResNet, InceptionTime and Hydra. A large number of templates does not compensate automatically for absent families or limited full-CV coverage.

## Software and backend evidence

- Final default suite: **287 passed, 1 skipped, 4 deselected**, no failures/errors, 54.208 seconds. The skip is a historical WFDB test whose optional package is absent. The excluded tests use the project's slow/optional markers.
- **376/376** broad template execution checks passed on generated data, including fitting, native-probability checks where advertised, serialization and reload.
- **15/15** dedicated optional signal cases completed. Some overlap the broad audit; they must not be added as independent unique-template counts.
- Real PySR/Julia search was verified separately. An initial 180-second setup timeout is preserved. After initialization, the targeted check completed in 50.16 seconds, recovered the generated quadratic, and verified native/portable prediction and serialization parity. This is not proof of general symbolic-search accuracy.
- Actual CLI and Streamlit AppTest workflows exercise training, export, reload, prediction, evaluation and stale-state handling. Both historical and current UI tests pass. Native Windows execution and a browser screenshot audit were not completed in this environment.

The first combined test run exposed a Streamlit test-process isolation issue, which was corrected without weakening the model-worker tests. Its earlier failure record is retained as `pytest_initial.xml`; `pytest.xml` records the final successful run.

## Timing interpretation

Use each public `train_complete.json` receipt's `total_wall_s` and `public_compute_coverage.csv`'s `total_training_wall_s` for complete fit/export timing. The engine's `search.elapsed_s` stops after worker cleanup but before later report assembly and final bundle export. Its `cleanup_and_reporting_seconds_included` metadata flag is broader than that actual timer boundary; the release evidence index records this caveat. Per-trial deadlines and sampled RSS are enforced by the parent worker controller, but an entire application call is not a hard real-time guarantee.

## Reproducibility

`public_protocol.json` fixes sources, dependency versions, data hashes, targets and settings. The seal and per-task receipts bind the selected fitted bundles. `public_summary.json` and `public_comparisons.csv` contain the final comparison. The actual bundles, predictions and search traces are included under `reports/v14_validation/public/`. The original v13 evidence remains in its historical folders.

The final release includes the current source, tests, launchers, documentation, model bundles and retained benchmark evidence. Existing historical application workflows are available through `legacy_app.py` and the preserved CLI commands.

## Reference studies

- Middlehurst, Schäfer and Bagnall (2024), *Bake off redux: a review and experimental evaluation of recent time series classification algorithms*. https://doi.org/10.1007/s10618-024-01022-1
- Guijo-Rubio and colleagues (2024), *Unsupervised feature based algorithms for time series extrinsic regression*. https://doi.org/10.1007/s10618-024-01027-w

Exact result-table URLs, source commits and hashes are retained in the registered protocol and `reports/v13_fresh/sources/published_comparators.json`. The printed point references are those archived tables, not a claim about the latest possible literature result.
