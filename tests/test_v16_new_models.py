"""Execution and export checks for newly available model families."""
import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from paretosignal.automl.efficient_models import AdaptivePLSRegressor
from paretosignal.automl.registry import build_pipeline, get_pipeline, default_parameters
from paretosignal.automl.worker import _evaluate


NEW_RECIPES = [("classification", family) for family in ("decision_tree", "adaboost", "qda", "random_features")] + [
    ("regression", family) for family in ("decision_tree", "adaboost", "pls", "random_features", "spline_ridge")]


class Events:
    def __init__(self): self.events = []
    def send(self, value): self.events.append(value)


@pytest.mark.parametrize("task,family", NEW_RECIPES)
def test_new_recipe_completes_folds_refit_and_export(task, family, tmp_path):
    rng = np.random.default_rng(16)
    X = pd.DataFrame(rng.normal(size=(48, 5)), columns=list("abcde"))
    X["regime"] = np.where(X["a"] > 0, "high", "low")
    y = (X["a"].to_numpy() + .6 * X["b"].to_numpy() > 0).astype(int) if task == "classification" else 2 * X["a"].to_numpy() + .5 * X["b"].to_numpy() ** 2
    spec = get_pipeline(f"{task}.tabular.raw.{family}")
    indices = np.arange(len(y))
    splits = [(indices[::2], indices[1::2]), (indices[1::2], indices[::2])]
    profile = {"n_rows": len(y), "n_features": X.shape[1]}
    data = {"X": X, "y": y, "task": task, "n_classes": 2 if task == "classification" else None,
            "metric": "accuracy" if task == "classification" else "rmse", "profile": profile, "split": "iid", "splits": splits}
    events = Events()
    with threadpool_limits(limits=1):
        result = _evaluate({"spec": spec.to_dict(), "params": default_parameters(spec, profile), "seed": 42,
                            "refit": True, "model_path": str(tmp_path / (family + ".joblib"))}, data, events)
    assert result["status"] == "complete" and result["fold_count"] == 2
    assert result["oof_mask"].all() and result["export_verified"]
    assert result["model_bytes"] > 0 and result["latency_ms_per_row"] >= 0
    restored = joblib.load(result["model_path"])
    assert len(restored.predict(X.iloc[:7])) == 7
    assert np.isfinite(result["score"])
    assert {event["event"] for event in events.events} >= {"fit", "fold", "refit", "export"}


def test_pls_bounds_components_inside_the_training_fold_and_handles_constant_target():
    X = np.arange(12, dtype=float).reshape(3, 4)
    model = AdaptivePLSRegressor(n_components=16).fit(X, np.ones(3))
    assert model.n_components_ == 2
    np.testing.assert_array_equal(model.predict(X), np.ones(3))
