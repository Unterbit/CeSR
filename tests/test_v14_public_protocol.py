"""Protocol boundary tests use artificial files, never the public TEST partitions."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import validate_v14_public as public


@pytest.fixture
def archived_suite(tmp_path, monkeypatch):
    repo, out = tmp_path / "repo", tmp_path / "results"
    (repo / "paretosignal/automl").mkdir(parents=True)
    (repo / "paretosignal/automl/contracts.py").write_text("# artificial contracts\n")
    (repo / "paretosignal/automl/engine.py").write_text("# artificial engine\n")
    (repo / "scripts").mkdir()
    (repo / "scripts/validate_v14_public.py").write_text("# artificial harness\n")
    (repo / "requirements-core.txt").write_text("numpy==test\n")
    monkeypatch.setattr(public, "environment_snapshot", lambda: {"python": "test", "packages": {"numpy": "test"}})
    datasets, targets, scores = [], [], []
    for index, name in enumerate(public.DATASETS):
        task = "classification" if index < 5 else "regression"
        metric = "accuracy" if index < 5 else "rmse"
        splits = {}
        for split in ("train", "test"):
            relative = f"{'benchmark_data' if split == 'train' else 'benchmark_holdout'}/{name}_{split.upper()}.ts"
            file = repo / relative
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(f"artificial-{name}-{split}".encode())
            splits[split] = {"path": relative, "sha256": public.sha256_file(file), "bytes": file.stat().st_size,
                             "archive_doi": "test-doi", "archive_member": file.name}
        datasets.append({"name": name, "task": task, "n_train": 4, "n_test": 4,
                         "n_features": 2, "domain": "fixture", **splits})
        targets.append({"name": name, "task": task, "metric": metric, "published_value": 0.75 if index < 5 else 1.0,
                        "published_models": ["ArchivedFixture"], "published_method_count": 40 if index < 5 else 21,
                        "train_sha256": splits["train"]["sha256"], "test_sha256": splits["test"]["sha256"], "paper_doi": "fixture-doi"})
        scores.append({"dataset": name, "published_metric": metric, "published_value": targets[-1]["published_value"],
                       "row_overlap": 2 if name == "SwedishLeaf" else 0,
                       "accuracy": 0.5 if index < 5 else "", "rmse": 1.5 if index >= 5 else ""})
    public.write_json(repo / public.REFERENCE_PATHS[0], {"datasets": datasets})
    public.write_json(repo / public.REFERENCE_PATHS[1], {"datasets": targets})
    public.write_csv(repo / public.REFERENCE_PATHS[2], scores)
    return repo, out


def make_receipts(plan, out, *, successes=()):
    for dataset in plan["datasets"]:
        folder = public.run_dir(out, dataset["name"])
        receipt = public._failure_receipt(plan, dataset, "Deliberate artificial failure.")
        if dataset["name"] in successes:
            bundle = folder / "bundle"
            bundle.mkdir(parents=True)
            (bundle / "model.joblib").write_bytes(b"artificial-non-executable-model")
            selected = {"pipeline_id": "fixture.pipeline", "family": "ridge", "representation": "raw"}
            report = {"test_data_used_for_selection": False, "settings": plan["settings"],
                      "metric": dataset["primary_metric"], "selected_pipeline": selected,
                      "selection": {"full_fidelity_only": True}, "validation_score_kind": "selection_cv",
                      "catalogue": {"total_for_task": 100, "available_compatible": 60, "shortlisted": 24},
                      "search": {"elapsed_s": 0.1, "peak_worker_tree_rss_mb": 32}}
            public.write_json(bundle / "report.json", report)
            public.write_json(bundle / "search_trace.json", [
                {"pipeline_id": "fixture.pipeline", "family": "ridge", "status": "complete", "stage": "anchor"},
                {"pipeline_id": "fixture.probe", "family": "knn", "status": "complete", "stage": "screen"},
                {"pipeline_id": "fixture.timeout", "family": "svr", "status": "timeout", "stage": "tune", "error": "deadline"},
            ])
            manifest = {"model_sha256": public.sha256_file(bundle / "model.joblib"),
                        "files": public._bundle_files(bundle)}
            public.write_json(bundle / "manifest.json", manifest)
            receipt.update(terminal_status="complete", error=None, selected_pipeline=selected,
                           model_status="trained", validation_score=0.75 if dataset["task"] == "classification" else 1.0,
                           validation_score_kind="selection_cv", bundle="bundle", total_wall_s=0.2,
                           target_summary={"min": 0.0, "max": 2.0},
                           bundle_manifest_sha256=public.sha256_file(bundle / "manifest.json"))
        public.write_json(folder / "train_complete.json", receipt)


def test_plan_copies_test_hash_without_opening_test_and_freezes_settings(archived_suite, monkeypatch):
    repo, out = archived_suite
    real_hash = public.sha256_file
    accesses = []

    def guarded_hash(path):
        accesses.append(str(path))
        assert "benchmark_holdout" not in str(path), "Planning must not read TEST bytes."
        return real_hash(path)

    monkeypatch.setattr(public, "sha256_file", guarded_hash)
    plan = public.make_plan(repo, out)
    settings = plan["settings"]
    assert (settings["seed"], settings["time_budget_s"], settings["trial_timeout_s"]) == (42, 120, 30)
    assert (settings["max_trials"], settings["shortlist_size"], settings["folds"]) == (40, 24, 3)
    assert settings["symbolic"] == "off" and settings["history_path"] is None and settings["signal_backends"]
    assert settings["selection_tolerance"] == 0.005
    assert plan["max_dataset_workers"] == 2
    assert plan["evidence_class"] == public.EVIDENCE
    assert len(plan["datasets"]) == 7 and len(accesses) >= 7
    assert public.verify_plan(repo, out)["plan_sha256"] == plan["plan_sha256"]
    with pytest.raises(public.ProtocolError, match="cannot be overwritten"):
        public.make_plan(repo, out)


@pytest.mark.parametrize("mutation", ["source", "dependency", "metadata", "plan"])
def test_freeze_rejects_mutations(archived_suite, monkeypatch, mutation):
    repo, out = archived_suite
    public.make_plan(repo, out)
    if mutation == "source":
        (repo / "paretosignal/automl/engine.py").write_text("# changed after freeze\n")
    elif mutation == "dependency":
        monkeypatch.setattr(public, "environment_snapshot", lambda: {"python": "new"})
    elif mutation == "metadata":
        (repo / public.REFERENCE_PATHS[2]).write_text("modified comparison\n")
    else:
        plan = public.read_json(out / "public_protocol.json")
        plan["settings"]["time_budget_s"] = 999
        public.write_json(out / "public_protocol.json", plan)
    with pytest.raises(public.ProtocolError, match="changed|differ"):
        public.verify_plan(repo, out)


def test_every_task_must_be_terminal_before_seal_or_test(archived_suite, monkeypatch):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out)
    (public.run_dir(out, public.DATASETS[-1]) / "train_complete.json").unlink()
    monkeypatch.setattr(public, "read_dataset", lambda path: pytest.fail("TEST loader must not be called."))
    with pytest.raises(public.ProtocolError, match="All seven training outcomes"):
        public.seal_models(repo, out)
    with pytest.raises(public.ProtocolError, match="All seven training outcomes"):
        public.evaluate_all(repo, out)
    assert not (out / "evaluation_started.json").exists()


@pytest.mark.parametrize("mutation", ["model", "receipt", "late_added_file"])
def test_all_sealed_bundles_verified_before_first_test_read(archived_suite, monkeypatch, mutation):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out, successes=public.DATASETS)
    public.seal_models(repo, out)
    last = public.run_dir(out, public.DATASETS[-1])
    if mutation == "model":
        (last / "bundle/model.joblib").write_bytes(b"changed")
    elif mutation == "receipt":
        receipt = public.read_json(last / "train_complete.json")
        receipt["total_wall_s"] = 99
        public.write_json(last / "train_complete.json", receipt)
    else:
        (last / "bundle/unregistered.txt").write_text("late addition")
    monkeypatch.setattr(public, "read_dataset", lambda path: pytest.fail("No TEST access before every bundle is verified."))
    with pytest.raises(public.ProtocolError, match="changed"):
        public.evaluate_all(repo, out)
    assert not (out / "evaluation_started.json").exists()


def test_terminal_failures_stay_in_seven_task_denominator_without_test_reads(archived_suite, monkeypatch):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out)
    seal = public.seal_models(repo, out)
    assert seal["failed_models"] == 7 and seal["successful_models"] == 0
    monkeypatch.setattr(public, "read_dataset", lambda path: pytest.fail("Failed models do not open TEST."))
    public.evaluate_all(repo, out)
    result = public.summarize(repo, out)
    assert result["task_denominator"] == 7 and result["successfully_scored"] == 0
    assert result["matches_or_exceeds_published_point"] == 0 and result["training_failures"] == 7
    assert all(row["v14_value"] is None and row["published_comparison"] == "unscored" for row in result["comparisons"])
    assert result["evidence_class"] == public.EVIDENCE and result["history_used"] is False
    with pytest.raises(public.ProtocolError, match="Training is closed"):
        public.train_all(repo, out)


def test_frozen_evaluation_error_reports_and_resume_never_fit(archived_suite, monkeypatch):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out, successes=public.DATASETS)
    public.seal_models(repo, out)
    reads = []

    def read_fixture(path):
        assert (out / "sealed_models.json").exists()
        assert (out / "evaluation_started.json").exists()
        assert "benchmark_holdout" in str(path)
        reads.append(Path(path).name)
        regression = any(name in str(path) for name in public.DATASETS[-2:])
        return SimpleNamespace(X=np.zeros((4, 2)), y=np.array([0, 1, 2, 3]) if regression else np.array(["a", "a", "b", "b"]))

    def frozen_bundle(path):
        regression = any(name in str(path) for name in public.DATASETS[-2:])
        prediction = np.array([0.0, 1.0, 2.0, 5.0]) if regression else np.array(["a", "b", "b", "b"])
        return SimpleNamespace(predict=lambda X: prediction.copy())

    monkeypatch.setattr(public, "read_dataset", read_fixture)
    monkeypatch.setattr(public, "_load_bundle", frozen_bundle)
    public.evaluate_all(repo, out)
    summary = public.summarize(repo, out)
    assert len(reads) == 7 and summary["successfully_scored"] == 7
    assert summary["matches_or_exceeds_published_point"] == 7
    assert all(row["evidence_class"] == public.EVIDENCE for row in summary["comparisons"])
    errors = public.read_json(out / "public_error_analysis.json")["datasets"]
    assert errors["ECGFiveDays"]["confusion_matrix"] == [[1, 1], [0, 2]]
    assert errors["ECGFiveDays"]["per_class"][0]["recall"] == 0.5
    assert errors["WindTurbinePower"]["largest_errors"][0]["row_index"] == 3
    assert errors["WindTurbinePower"]["worst_decile_squared_error_fraction"] == 1.0
    assert errors["WindTurbinePower"]["outside_train_target_range"]["count"] == 1
    coverage = public.read_json(out / "public_coverage.json")["datasets"]["ECGFiveDays"]
    assert coverage["attempted_distinct_pipeline_ids"] == 3
    assert coverage["full_cv_completed_distinct_pipeline_ids"] == 1  # probe is not full CV
    assert coverage["status_counts"]["timeout"] == 1
    public.evaluate_all(repo, out)
    assert len(reads) == 7  # frozen evaluations are resumed, not re-scored


def test_changed_test_bytes_fail_without_supplying_a_score(archived_suite, monkeypatch):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out, successes=(public.DATASETS[0],))
    public.seal_models(repo, out)
    (repo / plan["datasets"][0]["test"]["path"]).write_bytes(b"changed data")
    monkeypatch.setattr(public, "_load_bundle", lambda path: SimpleNamespace())
    monkeypatch.setattr(public, "read_dataset", lambda path: pytest.fail("Changed TEST bytes cannot be parsed."))
    public.evaluate_all(repo, out)
    summary = public.summarize(repo, out)
    assert summary["successfully_scored"] == 0 and summary["evaluation_failures"] == 1
    assert summary["comparisons"][0]["v14_value"] is None
    assert "identity mismatch" in summary["comparisons"][0]["failure"]


def test_receipt_cannot_claim_test_selected_or_failed_model(archived_suite):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out)
    path = public.run_dir(out, public.DATASETS[0]) / "train_complete.json"
    receipt = public.read_json(path)
    receipt["test_data_read"] = True
    public.write_json(path, receipt)
    with pytest.raises(public.ProtocolError, match="Invalid training receipt"):
        public.seal_models(repo, out)
    receipt["test_data_read"] = False
    receipt["selected_pipeline"] = {"id": "invented"}
    public.write_json(path, receipt)
    with pytest.raises(public.ProtocolError, match="failed run cannot claim"):
        public.seal_models(repo, out)


def test_point_targets_use_metric_direction_and_no_practical_equivalence_band():
    assert public.point_comparison(0.9, 0.9, "accuracy")["matches_or_exceeds"]
    assert not public.point_comparison(0.899, 0.9, "accuracy")["matches_or_exceeds"]
    assert public.point_comparison(0.7, 0.9, "rmse")["improvement_margin"] == pytest.approx(0.2)
    assert not public.point_comparison(0.901, 0.9, "rmse")["matches_or_exceeds"]
    assert public.point_comparison(None, 0.9, "rmse")["status"] == "unscored"


def test_regression_errors_use_all_rows_and_reject_nonfinite_predictions():
    scores, errors, rows = public.prediction_analysis([0, 1, 2, 3], [0, 1, 2, 5], "regression")
    assert scores["rmse"] == 1.0 and scores["mae"] == 0.5
    assert errors["largest_errors"][0]["squared_error"] == 4.0
    assert len(rows) == 4
    with pytest.raises(public.ProtocolError, match="finite"):
        public.prediction_analysis([0, 1], [0, np.inf], "regression")


def test_changed_frozen_predictions_block_summary(archived_suite, monkeypatch):
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    make_receipts(plan, out, successes=(public.DATASETS[0],))
    public.seal_models(repo, out)
    monkeypatch.setattr(public, "_load_bundle", lambda path: SimpleNamespace(predict=lambda X: np.array(["a"] * 4)))
    monkeypatch.setattr(public, "read_dataset", lambda path: SimpleNamespace(X=np.zeros((4, 2)), y=np.array(["a", "b", "a", "b"])))
    public.evaluate_all(repo, out)
    (public.run_dir(out, public.DATASETS[0]) / "test_predictions.csv.gz").write_bytes(b"changed")
    with pytest.raises(public.ProtocolError, match="predictions changed"):
        public.summarize(repo, out)


def test_worker_cap_cannot_be_bypassed(archived_suite):
    repo, out = archived_suite
    public.make_plan(repo, out)
    with pytest.raises(public.ProtocolError, match="one or two"):
        public.train_all(repo, out, workers=3)


def test_training_receipt_uses_only_train_and_retains_budget_failure_trace(archived_suite, monkeypatch):
    from paretosignal.automl import engine as engine_module
    repo, out = archived_suite
    plan = public.make_plan(repo, out)
    dataset = plan["datasets"][0]
    reads = []

    def read_fixture(path):
        assert "benchmark_data" in str(path) and "_TRAIN" in str(path)
        reads.append(str(path))
        return SimpleNamespace(X=np.zeros((4, 2)), y=np.array(["a", "b", "a", "b"]),
                               feature_names=["sample_0", "sample_1"], task_hint="classification")

    class FixedBudgetFailure:
        def __init__(self, task, settings):
            assert task.metric == "accuracy" and task.split == "iid"
            assert task.input_kind == "signal_window"
            assert not any(name in task.goal for name in public.DATASETS)
            assert settings.to_dict() == plan["settings"]
            self.leaderboard_ = [{"pipeline_id": "fixture", "family": "ridge", "status": "timeout", "stage": "anchor"}]

        def fit(self, X, y, **kwargs):
            assert X.shape == (4, 2) and y.tolist() == ["a", "b", "a", "b"]
            assert set(kwargs) == {"feature_names"}
            raise TimeoutError("Artificial fixed-budget expiration")

    monkeypatch.setattr(public, "read_dataset", read_fixture)
    monkeypatch.setattr(engine_module, "AutoML", FixedBudgetFailure)
    result = public._train_one(str(repo), str(out), dataset)
    receipt = public.read_json(public.run_dir(out, dataset["name"]) / "train_complete.json")
    assert len(reads) == 1 and result["terminal_status"] == "failed"
    assert receipt["test_data_read"] is False and receipt["selected_pipeline"] is None
    assert receipt["total_wall_s"] > 0
    assert receipt["partial_search_trace"][0]["status"] == "timeout"
