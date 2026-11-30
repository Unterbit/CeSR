"""The previous CeSR research interface: python -m streamlit run research_app.py."""
from pathlib import Path
from paretosignal.automl.dashboard import render

if __name__ == "__main__":
    render(Path(__file__).resolve().parent)
