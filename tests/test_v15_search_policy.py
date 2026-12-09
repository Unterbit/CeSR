"""Regression gates for actual coverage, exact selection and frozen audits."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from paretosignal.automl import AutoML, SearchSettings, TaskSpec
from paretosignal.automl.registry import get_pipeline, list_pipelines
from paretosignal.automl.scheduling import protected_portfolio


def regression_rows():
    rng = np.random.default_rng(17)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["first", "second", "third"])
    return X, 2 * X["first"].to_numpy() - .3 * X["second"].to_numpy()


def test_zero_tolerance_does_not_sacrifice_one_observation_for_simplicity():
    engine = AutoML(settings=SearchSettings(selection_tolerance=0))
    task = TaskSpec(task="classification", metric="accuracy")
    def candidate(name, score, complexity):
        return {"row": {"pipeline_id": name, "loss": -score, "score": score,
                        "complexity": complexity, "model_bytes": 100},
                "result": {"oof_mask": np.ones(20, dtype=bool)}}
    better, simpler = candidate("better", .90, 3), candidate("simpler", .89, 1)
    chosen, tolerance = engine._choose([simpler, better], np.tile([0, 1], 10), task)
    assert chosen is better and tolerance == 0


def test_fixed_portfolio_keeps_exact_recipes_and_frozen_candidates(tmp_path):
    X, y = regression_rows()
    ids = ["regression.tabular.raw.ridge", "regression.tabular.raw.extra_trees"]
    settings = SearchSettings(time_budget_s=25, trial_timeout_s=10, max_trials=3,
        folds=3, candidate_ids=ids, candidate_parameters={ids[0]: {"alpha": .123}},
        search_policy="fixed_portfolio", retain_candidates=True, symbolic="off",
        signal_backends=False, ensemble=True, selection_tolerance=0)
    folder = tmp_path / "audit"
    engine = AutoML(TaskSpec(task="regression", input_kind="tabular"), settings).fit(X, y, output_dir=folder)
    assert [r["stage"] for r in engine.leaderboard_] == ["baseline", "portfolio", "portfolio"]
    assert engine.leaderboard_[1]["params"]["alpha"] == .123
    assert engine.report_["search"]["stop_reason"] == "portfolio_attempted"
    assert engine.optuna_history_ == []
    manifest = json.loads((folder / "candidates/manifest.json").read_text())
    assert manifest["test_data_used"] is False
    assert len(manifest["models"]) == 3
    for item in manifest["models"]:
        model_path = folder / item["model_path"]
        assert hashlib.sha256(model_path.read_bytes()).hexdigest() == item["model_sha256"]
        with np.load(folder / item["oof_path"], allow_pickle=False) as evidence:
            assert evidence["mask"].all()
            assert len(evidence["y"]) == len(y)
        model = joblib.load(model_path)
        assert np.isfinite(model.predict(X.iloc[:5])).all()
        if item["trial"] == engine.report_["selected_pipeline"]["trial"]:
            np.testing.assert_allclose(model.predict(X), engine.predict(X))
    with pytest.raises(ValueError, match="already contains"):
        AutoML(TaskSpec(task="regression"), settings).fit(X, y, output_dir=folder)


def test_missing_fixed_recipe_is_recorded_without_discarding_other_candidates(monkeypatch):
    from paretosignal.automl import registry
    original = registry.availability
    monkeypatch.setattr(registry, "availability", lambda spec:
        (False, "Optional package not installed: tensorflow") if spec.family == "resnet" else original(spec))
    rng = np.random.default_rng(16)
    X = rng.normal(size=(30, 20))
    y = np.arange(30) % 2
    ids = ["classification.signal_window.raw.resnet", "classification.signal_window.raw.logistic"]
    settings = SearchSettings(time_budget_s=20, max_trials=3, trial_timeout_s=10, folds=2,
        search_policy="fixed_portfolio", candidate_ids=ids, symbolic="off", ensemble=False)
    engine = AutoML(TaskSpec(task="classification", input_kind="signal_window"), settings).fit(X, y)
    assert engine.leaderboard_[1]["status"] == "unavailable"
    assert engine.leaderboard_[2]["status"] == "complete"
    assert "tensorflow" in engine.leaderboard_[1]["error"]


def test_protected_signal_anchors_reach_summary_and_reference_methods():
    task = TaskSpec(task="regression", input_kind="signal_window")
    specs = list_pipelines("regression", "signal_window")
    anchors = protected_portfolio(list(reversed(specs)), task, limit=7)
    assert [(s.representation, s.family) for s in anchors[:3]] == [
        ("stats", "extra_trees"), ("stats", "sparse_equation"), ("stats", "kernel_ridge")]
    assert {"tsf", "freshprince"} <= {s.family for s in anchors}


def test_signal_summary_candidates_really_complete_before_tuning():
    rng = np.random.default_rng(23)
    X = rng.normal(size=(48, 24))
    y = 3 * X.mean(axis=1) + X.std(axis=1)
    settings = SearchSettings(time_budget_s=25, max_trials=5, shortlist_size=8,
        trial_timeout_s=10, folds=2, ensemble=False, symbolic="off", signal_backends=False)
    engine = AutoML(TaskSpec(task="regression", input_kind="signal_window"), settings).fit(X, y)
    for name in ("regression.signal_window.stats.extra_trees", "regression.signal_window.stats.kernel_ridge"):
        matching = [r for r in engine.leaderboard_ if r.get("pipeline_id") == name]
        assert matching and matching[0]["stage"] == "anchor" and matching[0]["status"] == "complete"
        assert matching[0]["fold_count"] == 2 and matching[0]["export_verified"]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_exported_ensemble_uses_the_validation_weights(task, tmp_path):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from paretosignal.automl.resources import BoundedWorker
    X = np.zeros((12, 2))
    y = np.tile([0, 1], 6) if task == "classification" else np.arange(12, dtype=float)
    if task == "classification":
        models = [DummyClassifier(strategy="constant", constant=value).fit(X, y) for value in (0, 1)]
    else:
        models = [DummyRegressor(strategy="constant", constant=value).fit(X, y) for value in (2., 6.)]
    paths = []
    for index, model in enumerate(models):
        path = tmp_path / f"member-{index}.joblib"
        joblib.dump(model, path)
        paths.append(str(path))
    dataset = tmp_path / "dataset.joblib"
    joblib.dump({"X": X, "y": y, "task": task, "n_classes": 2 if task == "classification" else None}, dataset)
    with BoundedWorker(dataset) as worker:
        result = worker.run({"op": "ensemble", "model_paths": paths, "weights": [.25, .75],
                             "model_path": str(tmp_path / "ensemble.joblib")}, timeout_s=12)
    assert result["status"] == "complete" and result["export_verified"]
    restored = joblib.load(result["model_path"])
    np.testing.assert_allclose(restored.predict(X), np.full(len(X), 1 if task == "classification" else 5))
    if task == "classification":
        np.testing.assert_allclose(restored.predict_proba(X), np.tile([.25, .75], (len(X), 1)))


def test_trial_cap_is_explicit_and_unused_budget_explained():
    X, y = regression_rows()
    settings = SearchSettings(time_budget_s=25, max_trials=4, shortlist_size=6,
        trial_timeout_s=10, folds=2, ensemble=False, symbolic="off", signal_backends=False)
    engine = AutoML(TaskSpec(task="regression", input_kind="tabular"), settings).fit(X, y)
    assert len(engine.leaderboard_) == 4
    assert engine.report_["search"]["stop_reason"] == "trial_limit"
    assert engine.report_["search"]["unused_budget_s"] > 5
    assert any("trial-count limit" in w for w in engine.report_["warnings"])
    assert all(r["stage"] != "screen" for r in engine.leaderboard_)
    assert engine.report_["coverage"]["distinct_full_cv"] >= 3


@pytest.mark.parametrize("kwargs", [
    {"search_policy": "invented"}, {"search_policy": "fixed_portfolio"},
    {"candidate_ids": ["a", "a"]}, {"anchor_count": 0}, {"retain_candidates": "yes"},
    {"candidate_ids": ["a"], "candidate_parameters": {"b": {}}},
])
def test_invalid_portfolio_contract_rejected(kwargs):
    with pytest.raises(ValueError):
        SearchSettings(**kwargs).validate()


def test_unknown_recipe_parameter_does_not_silently_get_ignored():
    X, y = regression_rows()
    identifier = "regression.tabular.raw.ridge"
    settings = SearchSettings(candidate_ids=[identifier], search_policy="fixed_portfolio",
                              candidate_parameters={identifier: {"alhpa": 2}})
    with pytest.raises(ValueError, match="Unknown parameters"):
        AutoML(TaskSpec(task="regression", input_kind="tabular"), settings).fit(X, y)


def test_reference_dependency_and_internal_cv_contracts():
    from paretosignal.automl.registry import compatible
    hydra = get_pipeline("classification.signal_window.raw.hydra")
    assert hydra.optional_dependency == "aeon,torch"
    assert not hydra.supports_proba
    ok, reason = compatible(hydra, {"n_rows": 60, "n_features": 30},
                            TaskSpec(task="classification", input_kind="signal_window", split="group"))
    assert not ok and "internal" in reason
    resnet = get_pipeline("classification.signal_window.raw.resnet")
    assert resnet.optional_dependency == "aeon,tensorflow"
    assert resnet.supports_proba
