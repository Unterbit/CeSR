"""Regressions for the reported read-only failure and reviewed priorities."""
import json
import io
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from paretosignal.automl.data import dataset_fingerprint
from paretosignal.studio.server import create_app


def test_fingerprint_accepts_readonly_hashes_and_preserves_input(monkeypatch):
    frame = pd.DataFrame({"number": [3., 1., 4., 2.], "category": ["b", "a", "b", "c"]})
    target = np.array([30., 10., 40., 20.])
    before = frame.copy(deep=True)
    original = pd.util.hash_pandas_object

    class ReadOnlyHashes:
        def __init__(self, values):
            self.values = np.array(values, dtype="uint64", copy=True)
            self.values.setflags(write=False)

        def to_numpy(self, dtype=None):
            return self.values

    monkeypatch.setattr(pd.util, "hash_pandas_object", lambda *a, **kw: ReadOnlyHashes(original(*a, **kw)))
    fingerprint = dataset_fingerprint(frame, target)
    permutation = [2, 0, 3, 1]
    assert fingerprint == dataset_fingerprint(frame.iloc[permutation], target[permutation])
    assert fingerprint != dataset_fingerprint(frame, target + 1)
    pd.testing.assert_frame_equal(frame, before)
    np.testing.assert_array_equal(target, [30., 10., 40., 20.])


@pytest.mark.parametrize("sample_id", ["homes", "signals", "groups"])
def test_builtin_examples_are_reviewable_with_copy_on_write(tmp_path, sample_id):
    with pd.option_context("mode.copy_on_write", True), TestClient(create_app(tmp_path / "workspace")) as client:
        sample_spec = next(s for s in client.get("/api/samples").json()["samples"] if s["id"] == sample_id)
        data = client.get(f"/api/samples/{sample_id}").content
        response = client.post("/api/inspect", files={"dataset": (sample_spec["filename"], data)},
            data={"goal": sample_spec["goal"], "options": json.dumps(sample_spec["options"])})
        assert response.status_code == 200, response.text
        plan = response.json()
        assert plan["ready"], plan["questions"]
        assert not plan["questions"]
        assert len(plan["profile"]["fingerprint"]) == 64


def test_internal_profile_error_is_not_a_missing_user_answer(tmp_path, monkeypatch):
    import paretosignal.studio.intake as intake

    def broken(*a, **kw):
        raise ValueError("sort array is read-only")

    monkeypatch.setattr(intake, "profile_data", broken)
    with TestClient(create_app(tmp_path / "workspace")) as client:
        data = client.get("/api/samples/homes").content
        response = client.post("/api/inspect", files={"dataset": ("homes.csv", data)},
                               data={"goal": "Predict sale_price."})
        assert response.status_code == 500
        assert response.json()["error_code"] == "internal_inspection_error"
        assert "questions" not in response.json()
        assert "read-only" not in response.json()["detail"]


def test_priority_changes_require_the_current_reviewed_plan(tmp_path):
    with TestClient(create_app(tmp_path / "workspace")) as client:
        data = client.get("/api/samples/homes").content
        initial = client.post("/api/inspect", files={"dataset": ("homes.csv", data)},
            data={"goal": "Predict sale_price.", "options": json.dumps({"preset": "quick", "symbolic": "off"})}).json()
        assert initial["ready"]
        priorities = {"preset": "extended", "symbolic": "off", "selection_mode": "preferences",
                      "objective_weights": {"accuracy": 40, "latency": 45, "size": 15}, "accuracy_guardrail": .025}
        response = client.post("/api/interpret", json={"dataset_id": initial["dataset_id"],
            "goal": "Predict sale_price.", "options": priorities})
        assert response.status_code == 200, response.text
        changed = response.json()
        assert changed["ready"]
        settings = changed["plan"]["settings"]
        assert settings["selection_mode"] == "preferences"
        assert settings["objective_weights"] == priorities["objective_weights"]
        assert settings["accuracy_guardrail"] == .025
        assert settings["search_depth"] == "deep"
        assert settings["selection_tolerance"] == 0
        assert changed["plan_token"] != initial["plan_token"]
        stale = client.post("/api/runs", json={"dataset_id": initial["dataset_id"], "plan_token": initial["plan_token"]})
        assert stale.status_code == 409


@pytest.mark.parametrize("bad", [
    {"selection_mode": "unknown"},
    {"objective_weights": {"accuracy": 0, "latency": 0, "size": 0}},
    {"objective_weights": {"accuracy": -1, "latency": 1, "size": 1}},
    {"accuracy_guardrail": -0.1},
    {"search_depth": "unbounded"},
])
def test_invalid_priorities_are_actionable_validation_errors(tmp_path, bad):
    with TestClient(create_app(tmp_path / "workspace")) as client:
        data = client.get("/api/samples/homes").content
        response = client.post("/api/inspect", files={"dataset": ("homes.csv", data)},
            data={"goal": "Predict sale_price.", "options": json.dumps(bad)})
        assert response.status_code == 422, response.text
        assert response.json()["detail"]


def test_preference_plan_reaches_training_selection_and_export(tmp_path):
    with TestClient(create_app(tmp_path / "workspace")) as client:
        data = client.get("/api/samples/homes").content
        options = {"preset": "quick", "time_budget_s": 15, "trial_timeout_s": 5,
                   "max_trials": 8, "folds": 2, "symbolic": "off", "selection_mode": "preferences",
                   "objective_weights": {"accuracy": 40, "latency": 35, "size": 25}, "accuracy_guardrail": .05}
        response = client.post("/api/inspect", files={"dataset": ("homes.csv", data)},
            data={"goal": "Predict sale_price.", "options": json.dumps(options)})
        assert response.status_code == 200, response.text
        plan = response.json()
        assert plan["ready"], plan
        started = client.post("/api/runs", json={"dataset_id": plan["dataset_id"], "plan_token": plan["plan_token"]})
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            state = client.get(f"/api/runs/{run_id}").json()
            if state["status"] != "running":
                break
            time.sleep(.15)
        assert state["status"] == "complete", state
        result = state["result"]
        selection = result["selection"]
        assert selection["mode"] == "preferences"
        assert selection["weights_requested"] == options["objective_weights"]
        assert selection["selected_within_guardrail"] is True
        assert result["audit"]["selection"]["selection_policy_satisfied"] is True
        chosen = [c for c in result["leaderboard"] if c.get("selected")]
        assert len(chosen) == 1 and chosen[0]["preference_rank"] == 1
        assert any(isinstance(c.get("pareto_optimal"), bool) for c in result["leaderboard"])
        exported = client.get(result["downloads"]["model"])
        assert exported.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exported.content)) as bundle:
            saved = json.loads(bundle.read("training_plan.json"))
            assert saved["plan"]["settings"]["objective_weights"] == options["objective_weights"]
            assert saved["plan"]["settings"]["accuracy_guardrail"] == .05
            assert saved["plan"]["search_depth"] == "quick"
