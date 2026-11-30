"""Rank model metrics and measure the pickle-serialized size of models."""

import math
import pickle
from numbers import Real


def model_size_bytes(model):
    """Return the size in bytes of a model serialized with Python pickle.

    Serialize a trained model or a complete fitted prediction pipeline. The
    model must be pickle-compatible. Serialization errors propagate to caller.
    """
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def rank_metrics(runtime, accuracy, complexity, model_names):
    """Return three new lists of (model name, value), best value first.

    Runtime and complexity are sorted ascending; accuracy is sorted descending.
    Inputs must have matching lengths and aligned entries. Ties retain input
    order. All metric values must be finite real numbers.
    """
    if not (len(runtime) == len(accuracy) == len(complexity) == len(model_names)):
        raise ValueError("runtime, accuracy, complexity, and model_names must have the same length")

    for label, values in (("runtime", runtime), ("accuracy", accuracy),
                          ("complexity", complexity)):
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{label} values must be finite real numbers; got {value!r}")

    return (
        sorted(zip(model_names, runtime), key=lambda item: item[1]),
        sorted(zip(model_names, accuracy), key=lambda item: item[1], reverse=True),
        sorted(zip(model_names, complexity), key=lambda item: item[1]),
    )


if __name__ == "__main__":
    # Small pickle-compatible stand-ins demonstrate the workflow without
    # installing machine-learning packages. Replace them with trained models.
    models = [{"coefficients": [0.1, 0.2]},
              {"coefficients": [0.1, 0.2, 0.3, 0.4]},
              {"coefficients": [0.1, 0.2, 0.3]}]
    names = ["Model A", "Model B", "Model C"]
    runtime = [0.8, 2.5, 1.7]  # Example prediction times in seconds
    accuracy = [0.85, 0.93, 0.89]  # Example classification accuracy
    complexity = [model_size_bytes(model) for model in models]

    rankings = rank_metrics(runtime, accuracy, complexity, names)
    for title, ranking in zip(("Runtime", "Accuracy", "Model size (bytes)"), rankings):
        print(f"\n{title} ranking:")
        for position, (name, value) in enumerate(ranking, start=1):
            print(f"  {position}. {name}: {value}")
