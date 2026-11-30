"""Keep Streamlit's script execution from leaking into unrelated Python tests."""
import sys

import pytest


@pytest.fixture(autouse=True)
def restore_main_after_dashboard_test(request):
    """AppTest replaces __main__; multiprocessing must retain pytest's entry point.

    Do not alter worker spawning or the application under test. Restore the host
    module only after a dashboard test has finished all of its real UI actions.
    """
    if request.path.name not in {
        "test_automl_dashboard.py", "test_blind_dashboard.py", "test_dashboard.py",
    }:
        yield
        return
    original_main = sys.modules.get("__main__")
    try:
        yield
    finally:
        if original_main is None:
            sys.modules.pop("__main__", None)
        else:
            sys.modules["__main__"] = original_main
