"""Integration gates for scheduling, validation and portable fitted models."""
import hashlib
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
from paretosignal.automl.contracts import PipelineSpec
from paretosignal.automl.metrics import score_predictions
from paretosignal.automl.resources import BoundedWorker
from paretosignal.automl.validation import make_splits


@pytest.fixture(scope="module")
def trained_classifier(tmp_path_factory):
    X, y = make_classification(n_samples=90, n_features=5, n_informative=4,
                               n_redundant=0, class_sep=1.5, random_state=12)
    X = pd.DataFrame(X, columns=[f"measurement_{i}" for i in range(X.shape[1])])
    labels = np.where(y, "fault", "normal")
    engine = AutoML(TaskSpec(goal="Classify machine faults", metric="accuracy"),
                    SearchSettings(time_budget_s=25, max_trials=12, shortlist_size=6,
                                   folds=3, finalists=2, trial_timeout_s=10,
                                   symbolic="off", signal_backends=False))
    original = engine._try_ensemble
    calls = []
    def observed(*args, **kwargs):
        calls.append(len(engine.leaderboard_))
        return original(*args, **kwargs)
    engine._try_ensemble = observed
    engine.fit(X, labels)
    folder = engine.save(tmp_path_factory.mktemp("frozen_model") / "bundle")
    return engine, X, labels, folder, calls


def test_final_model_has_complete_cv_refit_and_a_real_ensemble_opportunity(trained_classifier):
    engine, X, labels, folder, calls = trained_classifier
    assert calls, "The scheduler must actually reach the ensemble decision."
    assert max(calls) < engine.settings.max_trials
    assert len(engine.leaderboard_) <= engine.settings.max_trials
    assert engine.report_["test_data_used_for_selection"] is False
    assert engine.report_["validation_score_kind"] == "selection_cv"
    assert engine.report_["search"]["optuna_trials"] > 0
    complete = [r for r in engine.leaderboard_ if r["status"] == "complete" and r["stage"] != "screen"]
    assert complete
    assert all(r["fold_count"] == 3 and r["export_verified"] for r in complete)
    chosen = engine.report_["selected_pipeline"]["pipeline_id"]
    assert any(r["pipeline_id"] == chosen for r in complete)
    assert set(engine.predict(X)).issubset(set(labels))
    assert engine.report_["validation_metrics"]["labels"] == ["fault", "normal"]


def test_frozen_bundle_reorders_schema_and_evaluation_does_not_refit(trained_classifier):
    engine, X, labels, folder, _ = trained_classifier
    model = load_bundle(folder)
    before = hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest()
    reordered = X.iloc[:, ::-1].assign(unused="ignore")
    np.testing.assert_array_equal(model.predict(reordered), engine.predict(X))
    result = model.evaluate(reordered, labels)
    assert result["model_refitted"] is False
    assert result["metrics"]["labels"] == ["fault", "normal"]
    assert before == hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Missing"):
        model.predict(X.iloc[:, 1:])


def test_manifest_catches_report_tampering_before_loading(trained_classifier, tmp_path):
    engine, _, _, _, _ = trained_classifier
    folder = engine.save(tmp_path / "tamper_test")
    report = json.loads((folder / "report.json").read_text())
    report["validation_score"] = 1.0
    (folder / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="integrity.*report.json"):
        load_bundle(folder)


@pytest.mark.skipif(os.name != 'nt', reason='Exercises Windows extended-length filesystem paths')
def test_frozen_bundle_saves_and_loads_under_a_long_windows_path(trained_classifier, tmp_path):
    engine,X,_,_,_=trained_classifier
    needed=max(10,205-len(str(tmp_path)))
    first=min(80,needed//2);second=min(80,needed-first)
    destination=tmp_path/('a'*first)/('b'*second)/'bundle'
    folder=engine.save(destination)
    assert folder==destination.resolve() and engine.saved_path_==str(folder)
    assert len(str(folder/'runtime'/'paretosignal'/'automl'/'experience_identity.py'))>=260
    restored=load_bundle(folder)
    np.testing.assert_array_equal(restored.predict(X),engine.predict(X))


def test_worker_deadline_kills_work_and_recovers(tmp_path):
    data = tmp_path / "data.joblib"
    joblib.dump({}, data)
    with BoundedWorker(data) as worker:
        assert worker.run({"op": "sleep", "seconds": 0}, timeout_s=10)["status"] == "complete"
        started = time.monotonic()
        result = worker.run({"op": "sleep", "seconds": 30}, timeout_s=.20)
        assert result["status"] == "timeout"
        assert time.monotonic() - started < 4
        assert worker.process is None
        assert worker.run({"op": "sleep", "seconds": 0}, timeout_s=10)["status"] == "complete"
        assert worker.starts == 2


def test_worker_memory_limit_is_reported_and_stops_process(tmp_path):
    data = tmp_path / "data.joblib"
    joblib.dump({}, data)
    with BoundedWorker(data) as worker:
        assert worker.run({"op": "sleep", "seconds": 0}, timeout_s=10)["status"] == "complete"
        worker.memory_limit_mb = 1
        assert worker.run({"op": "sleep", "seconds": 30}, timeout_s=3)["status"] == "memory_limit"
        assert worker.process is None


def test_time_folds_preserve_strict_time_boundary_and_gap():
    times = np.repeat(np.arange(20), 2)
    pairs, report = make_splits(np.arange(40), "regression", split="time", times=times, gap=2)
    assert report["strategy"] == "time"
    for train, valid in pairs:
        assert times[train].max() < times[valid].min()
        assert train.max() + 2 < valid.min()


def test_groups_never_fall_back_to_iid():
    groups = np.repeat(np.arange(12), 4)
    y = np.tile([0, 1, 0, 1], 12)
    pairs, _ = make_splits(y, "classification", split="group", groups=groups)
    for train, valid in pairs:
        assert not set(groups[train]).intersection(groups[valid])
    with pytest.raises(ValueError, match="IID"):
        make_splits(y, "classification", split="iid", groups=groups)


def test_shortlist_explores_beyond_the_top_ranked_pool():
    candidates = [PipelineSpec(str(i), str(i), "classification", "tabular", "raw", f"family_{i}") for i in range(80)]
    chosen = AutoML._shortlist(candidates, 10, seed=42, exploration_fraction=.3)
    assert len(chosen) == len(set(s.id for s in chosen)) == 10
    assert any(int(s.id) >= 20 for s in chosen)
    assert chosen[2] not in candidates[:7]


@pytest.mark.parametrize("name,value", [("time_budget_s", float("nan")), ("trial_timeout_s", float("inf")),
                                        ("max_trials", 5.5), ("threads_per_trial", True)])
def test_invalid_resource_settings_rejected(name, value):
    settings = SearchSettings()
    setattr(settings, name, value)
    with pytest.raises(ValueError):
        settings.validate()


@pytest.mark.parametrize("task", [TaskSpec(max_latency_ms=float("nan")), TaskSpec(max_model_mb=-1), TaskSpec(gap=.5)])
def test_direct_api_rejects_invalid_task_limits(task):
    with pytest.raises(ValueError):
        AutoML(task).fit(np.ones((20, 2)), np.tile([0, 1], 10))


def test_direct_api_checks_feature_identity():
    X = pd.DataFrame(np.ones((20, 2)), columns=[1, "1"])
    with pytest.raises(ValueError, match="unique"):
        AutoML(TaskSpec(task="classification")).fit(X, np.tile([0, 1], 10))
    X.columns = ["a", "b"]
    with pytest.raises(ValueError, match="match its columns"):
        AutoML(TaskSpec(task="classification")).fit(X, np.tile([0, 1], 10), feature_names=["b", "a"])


def test_positive_label_changes_directed_metric_without_changing_predictions():
    y, pred = np.array([0, 0, 0, 1]), np.array([0, 0, 1, 0])
    assert score_predictions(y, pred, "recall", positive_index=0) == pytest.approx(2/3)
    assert score_predictions(y, pred, "recall", positive_index=1) == 0
