"""Interface behavior and stale-model protection using Streamlit's real renderer."""
from pathlib import Path

import pytest

from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.dashboard import SOURCES, demo_dataset, invalidate_result, training_signature


ROOT = Path(__file__).resolve().parents[1]


def test_signature_changes_with_data_goal_and_budget():
    task = TaskSpec(goal="Predict the category", task="classification", target="label")
    settings = SearchSettings()
    a = training_signature(b"first data", task, settings)
    assert a != training_signature(b"other data", task, settings)
    task.goal = "Give each class equal importance"
    b = training_signature(b"first data", task, settings)
    assert a != b
    settings.time_budget_s = 300
    assert b != training_signature(b"first data", task, settings)
    state = {"cesr_result": {"signature": a}, "cesr_predictions": object(), "unrelated": 1}
    assert invalidate_result(state, b)
    assert "cesr_result" not in state and "cesr_predictions" not in state
    assert state["unrelated"] == 1


def test_demo_data_are_deterministic_and_have_labels():
    for source in SOURCES[1:]:
        a, metadata = demo_dataset(source)
        b, _ = demo_dataset(source)
        assert a.equals(b)
        assert metadata["target"] in a
        assert not a[metadata["target"]].isna().any()


def test_main_ui_starts_with_intake_and_no_test_upload():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(ROOT / "research_app.py", default_timeout=30).run()
    assert not app.exception
    assert app.selectbox(key="cesr_source").value == "Upload my data"
    assert [tab.label for tab in app.tabs] == ["Build a model", "Use your model", "How it works"]
    assert [u.label for u in app.get("file_uploader")] == ["Add your labelled data"]
    assert not any(button.label == "Evaluate this model" for button in app.button)


@pytest.mark.parametrize("source", SOURCES[1:])
def test_each_example_produces_a_trainable_plan(source):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(ROOT / "research_app.py", default_timeout=30).run()
    app.selectbox(key="cesr_source").set_value(source).run()
    assert not app.exception
    assert not app.button(key="cesr_train_button").disabled
    assert not app.warning
    if source == SOURCES[1]:
        assert app.selectbox(key="cesr_groups").value == "machine_id"
        assert app.selectbox(key="cesr_input_kind").value == "One signal per row"


def test_real_training_shows_download_and_stale_results_disappear(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CESR_HISTORY_DIR", str(tmp_path / "history"))
    app = AppTest.from_file(ROOT / "research_app.py", default_timeout=60).run()
    app.selectbox(key="cesr_source").set_value(SOURCES[2]).run()
    app.number_input(key="cesr_budget").set_value(35)
    app.number_input(key="cesr_trials").set_value(4)
    for item in app.selectbox:
        if item.label == "Equation search":
            item.set_value("Skip equation search")
    for item in app.checkbox:
        if item.label == "Allow combinations of complementary models":
            item.uncheck()
    app.button(key="cesr_train_button").click().run(timeout=60)
    assert not app.exception
    assert not app.error
    assert "cesr_result" in app.session_state
    assert app.session_state["cesr_result"]["engine"].report_.get("history_recorded") is True
    assert (tmp_path / "history" / "examples.jsonl").is_file()
    assert any(item.label == "Download trained model" for item in app.get("download_button"))
    assert any(item.label == "New examples" for item in app.get("file_uploader"))
    app.text_area(key="cesr_goal").set_value("Predict power with small typical errors.").run()
    assert not app.exception
    assert "cesr_result" not in app.session_state
    assert not any(item.label == "Download trained model" for item in app.get("download_button"))
