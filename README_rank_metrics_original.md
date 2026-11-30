# Model metric rankings

This module ranks models separately by runtime, accuracy, and serialized model size. It is intended to be imported into a larger model-training and evaluation pipeline; it does not train models or calculate accuracy or runtime.

## Files and requirements

- `rank_metrics.py`: reusable functions and a runnable demonstration.
- Python 3.8 or later. The module uses only the Python standard library. Your own trained models may require additional libraries.

Run the demonstration from the folder containing the file:

```bash
python rank_metrics.py
```

The demonstration uses small dictionaries as stand-ins for trained models. Its numbers are illustrative, not benchmark results.

## Using it with trained models

Place `rank_metrics.py` beside your main Python script (or otherwise make it importable). After training and evaluating your models:

```python
from rank_metrics import model_size_bytes, rank_metrics

# Replace these names with your actual fitted model or pipeline objects.
models = [ridge_model, forest_model, neural_network_model]
model_names = ["Ridge Regression", "Random Forest", "Neural Network"]

# Replace these example values with your measurements.
runtime = [0.8, 2.5, 1.7]      # seconds per prediction
accuracy = [0.85, 0.93, 0.89]  # higher means better
complexity = [model_size_bytes(model) for model in models]  # bytes

runtime_rank, accuracy_rank, complexity_rank = rank_metrics(
    runtime, accuracy, complexity, model_names
)

for position, (name, value) in enumerate(complexity_rank, start=1):
    print(f"{position}. {name}: {value:,} bytes")
```

Every entry at a particular index must refer to the same model across all four lists. The returned tuple contains three new lists of `(model_name, value)` pairs: runtime ascending, accuracy descending, and complexity ascending. The inputs are not modified. Equal values retain their input order; enumeration assigns positions rather than shared numerical ranks. Empty inputs return three empty lists. Different lengths, nonnumeric values, and NaN or infinity raise `ValueError`.

## Interpreting model size

`model_size_bytes(model)` serializes the supplied object in memory with `pickle` and returns the length in bytes. Lower size ranks first. It measures the storage size of that serialized object, **not** the number of operations, peak RAM usage, training cost, or prediction latency. Serialization creates an in-memory byte representation, which can temporarily consume significant memory for large models. Some model types are not pickle-compatible; serialization errors are passed to the caller.

For comparisons, use the same serialization method, Python and library versions, and include comparable components for every model. For example, serialize each fitted preprocessing-and-model pipeline if preprocessing is needed for prediction. Model size includes serialization overhead and can depend on framework and data types. If a model needs a different save format, its measured size may not be directly comparable.

Pickle files can execute code when loaded: only unpickle data from trusted sources. This module measures the bytes and does not load them from disk.

## Evaluation considerations

Measure runtime consistently (same hardware, input size, batch size, preprocessing scope, and timing method). Evaluate all models on the same held-out data, using a metric suited to the task. `accuracy` must be a higher-is-better score: for regression, MAE and RMSE are lower-is-better and should not be passed directly as accuracy. The function returns separate rankings; it does not combine them into an overall winner or resolve trade-offs.
