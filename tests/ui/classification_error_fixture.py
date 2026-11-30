"""Produce actual backend classification analysis for DOM validation; no fitting."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paretosignal.automl.audits import error_analysis


analysis = error_analysis(
    ["healthy", "healthy", "fault", "fault", "fault", "healthy"],
    ["healthy", "fault", "fault", "healthy", "healthy", "healthy"],
    "classification",
    class_names=["healthy", "fault", "not_observed"],
    evaluation_unit="iid_rows",
)
print(json.dumps(analysis, allow_nan=False))
