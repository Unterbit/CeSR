"""Streamlit's official AppTest verifies rendering and comparison export widgets."""
import pytest
from pathlib import Path

def test_comparison_view_renders():
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(Path(__file__).resolve().parents[1]/'legacy_app.py',default_timeout=30).run()
    assert not at.exception
    at.radio[0].set_value('Competitor comparison').run()
    assert not at.exception
    assert 'pysr_native' in at.multiselect[1].options
    assert any('Total wall deadline' in widget.label for widget in at.number_input)

def test_comparison_existing_report_exports():
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    report=Path(__file__).resolve().parents[1]/'comparison_reports'/'verification_a'
    if not (report/'comparison_runs.csv').exists():pytest.skip('No measured fixture available')
    at=AppTest.from_file(Path(__file__).resolve().parents[1]/'legacy_app.py',default_timeout=30)
    at.session_state['comparison_destination']=str(report)
    at.run();at.radio[0].set_value('Competitor comparison').run()
    assert not at.exception
    assert len(at.dataframe)>=2
    assert len(at.get('download_button'))>=3
