"""Product boundaries: reviewed plans, honest scores, safe cancellation, portable predictions."""
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from paretosignal.studio.server import create_app
from paretosignal.studio.intake import inspect_plan


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "workspace")) as c:
        yield c


def inspect_sample(client, **options):
    sample = client.get("/api/samples/homes")
    response = client.post("/api/inspect", files={"dataset": ("cesr_example_homes.csv", sample.content)},
        data={"goal": "Predict the sale price from size, age, bedrooms and neighbourhood.",
              "options": json.dumps({"preset": "quick", "time_budget_s": 15, "trial_timeout_s": 5,
                                     "max_trials": 8, "folds": 2, "symbolic": "off", **options})})
    assert response.status_code == 200, response.text
    return response.json(), sample.content


def await_run(client, ident, limit=35):
    stop = time.monotonic() + limit
    while time.monotonic() < stop:
        state = client.get(f"/api/runs/{ident}").json()
        if state["status"] != "running":
            return state
        time.sleep(.15)
    pytest.fail("A bounded studio job exceeded its completion allowance.")


def test_feedback_resolves_natural_column_names_and_preserves_categories(client):
    plan, _ = inspect_sample(client)
    assert plan["ready"]
    assert plan["interpretation"]["target"] == "sale_price"
    assert plan["interpretation"]["task"] == "regression"
    assert "neighbourhood" in plan["dataset"]["features"]
    assert "sale_price" in plan["dataset"]["excluded_columns"]
    assert plan["plan"]["settings"]["selection_tolerance"] == 0
    assert plan["plan"]["settings"]["symbolic"] == "off"
    assert plan["dataset"]["generated_sample"]
    assert {x["field"] for x in plan["interpretation"]["evidence"]} >= {"target", "metric", "split"}


def test_unresolved_target_blocks_training_and_stale_plan_is_rejected(client):
    rows = pd.DataFrame({"feature": np.arange(20), "value": np.arange(20)**2}).to_csv(index=False)
    response = client.post("/api/inspect", files={"dataset": ("data.csv", rows)}, data={"goal": "Estimate a number."})
    plan = response.json()
    assert not plan["ready"] and plan["questions"]
    assert client.post("/api/runs", json={"dataset_id": plan["dataset_id"], "plan_token": plan["plan_token"]}).status_code == 422
    changed = client.post("/api/interpret", json={"dataset_id": plan["dataset_id"], "goal": "Predict value.",
                          "options": {"target": "value", "task": "regression"}}).json()
    assert changed["ready"]
    assert changed["plan_token"] != plan["plan_token"]
    assert client.post("/api/runs", json={"dataset_id": plan["dataset_id"], "plan_token": plan["plan_token"]}).status_code == 409


def test_group_feedback_and_invalid_csv_are_actionable(client):
    sample = client.get("/api/samples/groups")
    response = client.post("/api/inspect", files={"dataset": ("groups.csv", sample.content)},
                           data={"goal": "Predict output for new machines."})
    plan = response.json()
    assert plan["ready"], plan
    assert plan["interpretation"]["split"] == "group"
    assert plan["interpretation"]["group_column"] == "machine_id"
    assert "machine_id" not in plan["dataset"]["features"]
    bad = client.post("/api/inspect", files={"dataset": ("bad.csv", "x,x,target\n1,2,3")})
    assert bad.status_code == 422 and "unique" in bad.json()["detail"]


def test_positive_class_and_external_origin(client):
    rows = pd.DataFrame({"x": np.arange(40), "target": np.arange(40)%2}).to_csv(index=False)
    response = client.post("/api/inspect", files={"dataset": ("classes.csv", rows)},
                          data={"goal": "Classify the target. Use average precision.", "options": '{"metric":"average_precision"}'})
    plan = response.json()
    assert not plan["ready"] and any("positive" in x.lower() for x in plan["questions"])
    fixed = client.post("/api/interpret", json={"dataset_id": plan["dataset_id"],
        "goal": "Classify the target.", "options": {"metric": "average_precision", "positive_label": "1"}}).json()
    assert fixed["ready"]
    assert client.get("/api/health", headers={"Origin": "https://unrelated.example"}).status_code == 403


def test_real_train_export_prediction_evaluation_and_persistence(client):
    plan, sample = inspect_sample(client)
    response = client.post("/api/runs", json={"dataset_id": plan["dataset_id"], "plan_token": plan["plan_token"]})
    assert response.status_code == 200, response.text
    ident = response.json()["run_id"]
    state = await_run(client, ident)
    assert state["status"] == "complete", state
    result = state["result"]
    assert result["score_kind"] == "selection_cv"
    assert result["audit"]["selection"]["selected_is_cv_best"]
    assert result["audit"]["coverage"]["full_cv_unique"] >= 2
    exported = client.get(result["downloads"]["model"])
    assert exported.status_code == 200
    readable = client.get(result['downloads']['readable_report'])
    assert readable.status_code == 200
    assert 'not an independent test score' in readable.text
    with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
        assert 'readable_report.md' in archive.namelist()
    with zipfile.ZipFile(io.BytesIO(exported.content)) as z:
        assert {"model.joblib", "audit.json", "training_plan.json", "predict.py", "manifest.json"} <= set(z.namelist())
        model_bytes = z.read("model.joblib")
    new_rows = pd.read_csv(io.BytesIO(sample)).drop(columns="sale_price").head(7)
    predicted = client.post(f"/api/runs/{ident}/predict", files={"dataset": ("new.csv", new_rows.to_csv(index=False))})
    assert predicted.status_code == 200, predicted.text
    data = predicted.json()
    assert data["total_rows"] == 7 and len(data["rows"]) == 7
    csv = client.get(data["download_url"])
    assert len(pd.read_csv(io.StringIO(csv.text))) == 7
    evaluated = client.post(f"/api/runs/{ident}/evaluate", files={"dataset": ("known.csv", sample)}, data={"reference_score": "0"})
    assert evaluated.status_code == 200, evaluated.text
    assert evaluated.json()["model_refitted"] is False
    assert evaluated.json()["training_input_overlap"] == 180
    assert evaluated.json()["reference_met"] is False
    with zipfile.ZipFile(io.BytesIO(client.get(result["downloads"]["model"]).content)) as z:
        assert z.read("model.joblib") == model_bytes
    runs = client.get("/api/runs").json()["runs"]
    assert any(r["id"] == ident and r["status"] == "complete" for r in runs)
    missing = client.post(f"/api/runs/{ident}/predict", files={"dataset": ("missing.csv", "wrong\n1\n2")})
    assert missing.status_code == 422 and "Missing model inputs" in missing.json()["detail"]


def test_cancellation_and_single_active_job(client):
    plan, _ = inspect_sample(client, time_budget_s=120, max_trials=40)
    request = {"dataset_id": plan["dataset_id"], "plan_token": plan["plan_token"]}
    first = client.post("/api/runs", json=request).json()["run_id"]
    assert client.post("/api/runs", json=request).status_code == 409
    cancelled = client.post(f"/api/runs/{first}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert client.get(f"/api/runs/{first}").json()["status"] == "cancelled"
    assert client.get("/api/health").json()["active_run"] is None


def test_category_identity_survives_inspection_and_training_reload(tmp_path):
    from paretosignal.studio.intake import prepare_data
    from paretosignal.automl.contracts import TaskSpec
    path = tmp_path / "labels.csv"
    path.write_text("x,target\n" + "\n".join(f"{i},{['01','1','NA'][i%3]}" for i in range(30)))
    plan = inspect_plan(path, path.name, "Classify target.", {"preset": "quick"})
    assert plan["ready"]
    assert {r["label"] for r in plan["dataset"]["target_distribution"]} == {"01", "1", "NA"}
    data = prepare_data(path, TaskSpec(**plan["_task"]))
    assert set(data.y) == {"01", "1", "NA"}


def test_numeric_copy_of_categorical_target_is_rejected(tmp_path):
    path = tmp_path / "leak.csv"
    path.write_text("copy,target\n" + "\n".join(f"{i%2},{i%2}" for i in range(20)))
    plan = inspect_plan(path, path.name, "Classify target.", {})
    assert not plan["ready"]
    assert any("duplicates" in q for q in plan["questions"])


def test_csv_does_not_silently_shift_overwide_rows(tmp_path):
    path = tmp_path / "shift.csv"
    path.write_text("x,target\n0,1,2\n3,4,5\n")
    with pytest.raises(ValueError, match="fields"):
        inspect_plan(path, path.name, "Predict target.", {})


def test_npz_embedded_groups_times_and_target_roles_are_reviewed(tmp_path):
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=(36,4)), rng.normal(size=36)
    grouped = tmp_path / "groups.npz"
    np.savez(grouped, X=x, y=y, groups=np.repeat(np.arange(12),3))
    plan = inspect_plan(grouped, grouped.name, "Predict target for new machines.", {})
    assert plan["ready"], plan["questions"]
    assert plan["interpretation"]["split"] == "group"
    assert plan["interpretation"]["group_column"] == "group_id"
    assert "group_id" not in plan["interpretation"]["features"]
    temporal = tmp_path / "times.npz"
    np.savez(temporal, X=x, y=y, times=np.arange(36))
    plan = inspect_plan(temporal, temporal.name, "Predict future target values.", {})
    assert plan["ready"] and plan["interpretation"]["split"] == "time", plan["questions"]
    assert not any("current row order" in x for x in plan["interpretation"]["assumptions"])
    invalid = inspect_plan(temporal, temporal.name, "Predict x0.", {"target":"x0"})
    assert not invalid["ready"]


def test_symbolic_availability_matches_requested_mode(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"x":np.arange(30),"target":np.arange(30)**2}).to_csv(path,index=False)
    off = inspect_plan(path, path.name, "Find an equation for target.", {"symbolic":"off"})
    assert "sparse_equation" not in off["plan"]["families"]
    on = inspect_plan(path, path.name, "Predict target.", {"symbolic":"on"})
    assert "equation_network" in on["plan"]["families"]


def test_unlabelled_signal_prediction_file_is_accepted(tmp_path):
    from types import SimpleNamespace
    from paretosignal.studio.server import prediction_input
    from paretosignal.automl.contracts import TaskSpec
    path = tmp_path / "new.ts"
    path.write_text("@problemName New\n@timestamps false\n@univariate true\n@classLabel false\n@data\n1,2,3,4\n5,6,7,8\n")
    model = SimpleNamespace(input_kind="signal_window", feature_names=[f"sample_{i}" for i in range(4)],
                            task=TaskSpec(input_kind="signal_window"))
    x, y, names = prediction_input(path, model)
    assert x.shape == (2,4) and y is None
