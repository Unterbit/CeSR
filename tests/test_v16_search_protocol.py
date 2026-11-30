"""Metadata-only guard checks: no fitted models, data arrays or TEST scoring."""
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("v16_check", Path(__file__).resolve().parents[1] / "scripts/check_v16_search.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.fixture
def frozen(tmp_path):
    output = tmp_path / "study"
    sources = {}
    for label in ("baseline", "current"):
        root = tmp_path / label
        (root / "paretosignal/automl").mkdir(parents=True)
        (root / "paretosignal/automl/example.py").write_text("# metadata fixture\n")
        (root / "pyproject.toml").write_text("# metadata fixture\n")
        sources[label] = {"root": str(root), "files": check.source_identity(root)}
    cases = [{"id": name, "task": task, "metric": metric, "test_sha256": "a" * 64}
             for name, task, metric in [("wisconsin", "classification", "accuracy"), ("diabetes", "regression", "rmse")]]
    jobs = [{"id": case["id"] + "__" + label, "dataset": case["id"], "variant": label,
             "source": source, "depth": depth, "budget_s": budget, "trial_timeout_s": timeout,
             "max_trials": trials, "breadth": check.BREADTH[depth] if depth else None}
            for case in cases for label, source, depth, budget, timeout, trials in check.VARIANTS]
    plan = {"format": "cesr-v16-tabular-check-2", "seed": 42, "folds": 3, "datasets": cases,
            "jobs": jobs, "driver_sha256": check.sha(check.DRIVER), "sources": sources,
            "environment": check.environment_identity(), "scope": ["Synthetic metadata only"]}
    check.write(output / "protocol.json", plan)
    for job in jobs:
        fit = check.fit_base(output, plan, job)
        fit.update(finished_at=check.now(), wall_s=0.0, error="Synthetic training failure; no fitting attempted.")
        check.write(output / "runs" / job["id"] / "fit.json", fit)
    seal = {"sealed_at": check.now(), "protocol_sha256": check.sha(output / "protocol.json"),
            "fit_receipts": {job["id"]: check.sha(output / "runs" / job["id"] / "fit.json") for job in jobs},
            "registered_fits": 8, "test_scored_before_seal": False}
    check.write(output / "seal.json", seal)
    return output, plan, seal


def failure_row(output, plan, job, fit):
    row = check.evaluation_base(output, plan, job, fit)
    row.update(evaluated_at=check.now(), error="Synthetic terminal failure; no TEST opened.")
    check.write(output / "runs" / job["id"] / "evaluation.json", row)
    return row


def test_all_failed_outcomes_still_have_an_eight_run_denominator(frozen):
    output, plan, _ = frozen
    seal, fits = check.validate_seal(output, plan)
    rows = []
    for job in plan["jobs"]:
        failure_row(output, plan, job, fits[job["id"]])
        rows.append(check.validate_evaluation(output, plan, seal, job, fits[job["id"]]))
    summary = check.summary_record(output, plan, seal, fits, rows)
    assert summary["registered_runs"] == 8 and summary["failed_evaluations"] == 8
    assert summary["successful_fits"] == summary["successful_evaluations"] == 0
    assert not list(output.rglob("test.csv"))


def test_partial_seal_cannot_open_evaluation(frozen):
    output, plan, seal = frozen
    seal["fit_receipts"].pop(plan["jobs"][-1]["id"])
    check.write(output / "seal.json", seal)
    with pytest.raises(check.IntegrityError, match="every registered fit"):
        check.validate_seal(output, plan)


def test_late_fit_is_rejected_even_with_a_matching_receipt_hash(frozen):
    output, plan, seal = frozen
    seal["sealed_at"] = "2000-01-01T00:00:00+00:00"
    check.write(output / "seal.json", seal)
    with pytest.raises(check.IntegrityError, match="finished after"):
        check.validate_seal(output, plan)


@pytest.mark.parametrize("changed", ["driver", "environment", "source"])
def test_execution_identity_changes_halt_the_study(frozen, changed):
    _, plan, _ = frozen
    if changed == "driver":
        plan["driver_sha256"] = "0" * 64
    elif changed == "environment":
        plan["environment"]["python"] = "different interpreter"
    else:
        root = Path(plan["sources"]["current"]["root"])
        (root / "paretosignal/automl/example.py").write_text("# changed source")
    with pytest.raises(check.IntegrityError):
        check.verify_sources(plan)


def test_stale_evaluation_identity_cannot_be_reused(frozen):
    output, plan, _ = frozen
    seal, fits = check.validate_seal(output, plan)
    job = plan["jobs"][0]
    row = failure_row(output, plan, job, fits[job["id"]])
    row["protocol_sha256"] = "0" * 64
    check.write(output / "runs" / job["id"] / "evaluation.json", row)
    with pytest.raises(check.IntegrityError, match="identity mismatch"):
        check.validate_evaluation(output, plan, seal, job, fits[job["id"]])


def test_fit_entrypoint_refuses_post_seal_training(frozen):
    output, plan, _ = frozen
    with pytest.raises(check.IntegrityError, match="Training cannot continue"):
        check.fit_one(output, plan["jobs"][0]["id"])


def test_failed_child_process_produces_a_terminal_fit_row(frozen, monkeypatch):
    output, plan, _ = frozen
    job = plan["jobs"][0]
    (output / "seal.json").unlink()
    (output / "runs" / job["id"] / "fit.json").unlink()
    class FailedChild:
        def wait(self, timeout):
            return 1
    monkeypatch.setattr(check.subprocess, "Popen", lambda *a, **k: FailedChild())
    check.run_child("fit", output, plan, job, {})
    row = check.validate_fit(output, plan, job)
    assert row["status"] == "failed" and "exited with code 1" in row["error"]
    assert row["test_used"] is False


def test_depth_breadth_is_explicit_and_baseline_keeps_its_defaults(frozen):
    _, plan, _ = frozen
    for job in plan["jobs"]:
        options = check.job_settings(plan, job)
        if job["source"] == "baseline":
            assert "shortlist_size" not in options and "anchor_count" not in options and "finalists" not in options
        else:
            assert {key: options[key] for key in job["breadth"]} == check.BREADTH[job["depth"]]
            assert options["selection_mode"] == "accuracy" and options["selection_tolerance"] == 0


def test_stale_preseal_evaluation_is_rejected_before_starting_jobs(frozen, monkeypatch):
    output, plan, _ = frozen
    (output / "seal.json").unlink()
    check.write(output / "runs" / plan["jobs"][0]["id"] / "evaluation.json", {"stale": True})
    monkeypatch.setattr(check, "run_child", lambda *args: pytest.fail("No process should start"))
    with pytest.raises(check.IntegrityError, match="Pre-seal evaluation"):
        check.orchestrate(output, Path(plan["sources"]["baseline"]["root"]))


def test_new_registration_refuses_stale_folder_before_loading_datasets(tmp_path, monkeypatch):
    import sklearn.datasets
    output = tmp_path / "stale"
    output.mkdir()
    (output / "evaluation.json").write_text("{}")
    monkeypatch.setattr(sklearn.datasets, "load_breast_cancer", lambda: pytest.fail("Dataset must not be opened"))
    monkeypatch.setattr(sklearn.datasets, "load_diabetes", lambda **kwargs: pytest.fail("Dataset must not be opened"))
    with pytest.raises(check.IntegrityError, match="empty output folder"):
        check.prepare(output, tmp_path / "unused baseline")


def test_failed_evaluation_process_is_retained_without_a_score(frozen, monkeypatch):
    output, plan, seal = frozen
    job = plan["jobs"][0]
    folder = output / "runs" / job["id"]
    # This is only a hashed byte fixture; no deserializer is called.
    (folder / "bundle").mkdir()
    (folder / "bundle/fixture.txt").write_text("metadata-only artifact")
    fit = check.read(folder / "fit.json")
    fit.update(status="complete", selected={"family": "metadata_fixture"}, cv_score=0.5,
               bundle_sha256={"fixture.txt": check.sha(folder / "bundle/fixture.txt")})
    check.write(folder / "fit.json", fit)
    seal["fit_receipts"][job["id"]] = check.sha(folder / "fit.json")
    check.write(output / "seal.json", seal)
    class FailedChild:
        def wait(self, timeout):
            return 1
    monkeypatch.setattr(check.subprocess, "Popen", lambda *a, **k: FailedChild())
    check.run_child("evaluate", output, plan, job, {})
    seal, fits = check.validate_seal(output, plan)
    row = check.validate_evaluation(output, plan, seal, job, fits[job["id"]])
    assert row["status"] == "evaluation_failed" and row["test_score"] is None
    assert not list(output.rglob("test.csv"))
