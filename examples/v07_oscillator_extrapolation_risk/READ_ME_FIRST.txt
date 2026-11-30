Selection uses VALIDATION data only. Test results are for the single selected model.
Latency = median batch prediction time divided by number of samples; includes features;
benchmark timing on target device before claiming deployment speed.
Size = joblib serialized estimator (not a real peak RAM measurement).
Complexity proxies differ by family: coefficient count, tree nodes or PySR equation nodes.
Do not compare these complexity values numerically across families.
FLAML/PySR train in the training split; PySR candidate equations ranked on external validation.
Adaptive Optuna tuning uses a further inner TRAIN-only validation split.
Adaptive train_s includes shared search wall time + individual refit time: DO NOT SUM across finalists.
Consult adaptive_tuning_trials.csv and adaptive_search_summary.json for optimization compute.
Untrusted joblib/pickle files should never be loaded.
