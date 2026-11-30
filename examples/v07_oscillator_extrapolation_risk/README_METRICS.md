# Understanding the benchmark numbers

- **Validation** controls selection. **Test** is used only after selection (and the optional all-candidate post-selection audit is explicitly NOT used for selection).
- `validation_error`: regression RMSE, or 1 − balanced accuracy for classification (lower is better).
- `batch_ms_per_row`: measured median batched inference wall-time / batch size, including preprocessing; **not single-sample latency**. Single p50/p95 is provided separately. Low values are noisy and hardware-dependent.
- `model_kib`: serialized model bytes / 1024; **not RAM usage**.
- `train_peak_rss_mb`: approximate sampled *process + descendants* RSS during backend training; it may miss spikes and double-count shared memory. It is not peak device RAM. Rows from the same backend search share a measurement.
- `structural_complexity_proxy`: coefficients / tree nodes / symbolic nodes, depending on family. **Never directly compare across families**.
- `train_seconds`: adaptive finalists show full shared Optuna search time plus their refit time; do NOT sum across finalists. FLAML/PySR also include backend search.
- `adaptive_tuning_trials.csv`: training-only optimization evaluations, including sampled hyperparameter configurations and inner scores.
- `inference_big_o` and `training_big_o`: conditional theoretical growth based on recognized algorithms and feature transforms, not measured speed. `unknown` means no defensible general formula is offered. Big-O of AutoML hyperparameter search is budget/space-dependent.
- `selected_latency_scaling.csv`: empirical batch-size sweep, not proof of asymptotic complexity.
- `ground_truth`: noiseless target used exclusively for post-selection diagnostic errors; not given to training, preprocessing, model selection, or hyperparameter optimization.
- `NO_FEASIBLE_MODEL`: selected candidate is only a diagnostic reference and **does not meet requested requirements**.
- The tool neither verifies clinical safety nor guarantees deployment behavior; profile on the deployment hardware.
