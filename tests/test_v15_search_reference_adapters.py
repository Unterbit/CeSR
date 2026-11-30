"""Optional real-backend execution checks; generated data is not accuracy evidence."""
import json

import joblib
import numpy as np
import pytest

from paretosignal.automl.registry import availability, get_pipeline, default_parameters
from paretosignal.automl.resources import BoundedWorker
from paretosignal.automl.validation import make_splits


@pytest.mark.slow
@pytest.mark.parametrize("family,task", [
    ("freshprince", "regression"), ("tsf", "regression"),
    ("hydra", "classification"), ("mr_hydra", "classification"),
    ("resnet", "classification"), ("inceptiontime", "classification"),
])
def test_real_reference_backend_fit_predict_and_export(family, task, tmp_path, record_property):
    spec = get_pipeline(f"{task}.signal_window.raw.{family}")
    ok, reason = availability(spec)
    if not ok:
        pytest.skip(reason)
    rng = np.random.default_rng(41)
    X = rng.normal(size=(24, 32))
    y = np.arange(24) % 2 if task == "classification" else X.mean(axis=1) * 2 + X.std(axis=1)
    splits, _ = make_splits(y, task, folds=2, seed=42, split="iid")
    profile = {"n_samples": len(X), "n_rows": len(X), "n_features": X.shape[1], "input_kind": "signal_window"}
    params = default_parameters(spec, profile)
    if family in {"freshprince", "tsf"}:
        params["n_estimators"] = 8
    if family in {"hydra", "mr_hydra"}:
        params.update(n_kernels=4, n_groups=8)
    if family in {"resnet", "inceptiontime"}:
        params.update(n_epochs=1, batch_size=8)
    if family == "inceptiontime":
        params["n_classifiers"] = 1
    payload = dict(X=X, y=y, task=task, metric="accuracy" if task == "classification" else "rmse",
                   n_classes=2 if task == "classification" else None, positive_index=1,
                   profile=profile, split="iid", splits=splits)
    dataset = tmp_path / "data.joblib"
    joblib.dump(payload, dataset)
    request = dict(op="evaluate", spec=spec.to_dict(), params=params, seed=42, resource=1.,
                   fold_count=2, refit=True, model_path=str(tmp_path / "model.joblib"))
    with BoundedWorker(dataset, memory_limit_mb=4096, threads=1) as worker:
        result = worker.run(request, timeout_s=150)
        record_property("peak_worker_tree_rss_mb", worker.peak_rss_mb)
    record_property("pipeline_id", spec.id)
    record_property("params", json.dumps(params))
    record_property("elapsed_s", result.get("elapsed_s"))
    record_property("evidence", "generated_data_integration_only")
    assert result["status"] == "complete", result
    assert result["fold_count"] == 2 and result["export_verified"]
    assert np.isfinite(result["score"])
    restored = joblib.load(result["model_path"])
    predictions = restored.predict(X[:4])
    assert predictions.shape == (4,) and np.isfinite(predictions).all()
    assert restored.named_steps["model"].backend_.startswith("aeon.")
    if spec.supports_proba:
        np.testing.assert_allclose(restored.predict_proba(X[:4]).sum(axis=1), np.ones(4), atol=1e-6)
    else:
        assert not hasattr(restored, "predict_proba")
