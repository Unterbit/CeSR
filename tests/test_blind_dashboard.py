"""Exercise the default blind workspace and preserved application routes."""
from pathlib import Path
import pytest


def test_blind_workspace_is_default_and_test_upload_waits_for_freeze():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "legacy_app.py", default_timeout=30).run()
    assert not app.exception
    assert app.radio[0].value == "Blind model selection"
    uploaders = app.get("file_uploader")
    assert len(uploaders) == 1 and uploaders[0].label == "Labeled TRAIN file"
    assert any(button.label == "Train and freeze model" and button.disabled for button in app.button)
    assert not any("Evaluate frozen model" == button.label for button in app.button)


def test_single_dataset_route_is_preserved():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "legacy_app.py", default_timeout=30).run()
    app.radio[0].set_value("Single dataset workbench").run()
    assert not app.exception
    assert any(radio.label == "Dataset source" for radio in app.radio)
