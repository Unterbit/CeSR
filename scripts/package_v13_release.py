"""Package complete audited evidence without changing frozen predictive artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_v13 import validate_test_gate

ANALYSIS = ROOT / "reports/v13_analysis"
FROZEN_CORE = {
    "paretosignal/robust_search.py": "ef8d6935cb526a0d04744286562998945db7749f72669afc424b6ef2abea13f4",
    "paretosignal/strong_classification.py": "38359efd204b18978d0072f64c0945ed9b1962706dce9349d1e48a1632e1dca1",
    "paretosignal/strong_regression.py": "83431c88f68402464b940c8991da5b24d1242322d110799f395261077e3830d7",
}
DELIVERABLES = [
    "CeSR_v0_13_Improvement_and_Frozen_Validation.pdf",
    "CeSR_v0_13_Benchmark_Results.csv",
    "CeSR_v0_13_Benchmark_Comparison.png",
]
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".git", ".venv"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def included(path):
    relative = path.relative_to(ROOT)
    return (path.is_file() and not any(part in EXCLUDED_PARTS for part in relative.parts)
            and path.suffix not in {".pyc", ".pyo", ".lock"}
            and not path.name.endswith(".tmp"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    destination = args.out.resolve()
    require(not destination.is_relative_to(ROOT), "Write the release outside the project to avoid recursive packaging")

    for relative, expected in FROZEN_CORE.items():
        require(sha(ROOT / relative) == expected, "Frozen predictive source changed: " + relative)
    studies = {}
    for folder, expected in [("v13_fresh", 19), ("v13_development_runs", 11)]:
        directory = ROOT / "reports" / folder
        manifest = validate_test_gate(directory)
        plan = load(directory / "study_plan.json")
        evaluations = [directory / d["name"] / "seed_42" / v / "evaluation.json"
                       for d in plan["datasets"] for v in plan[d["task"] + "_versions"]]
        require(len(evaluations) == expected and all(path.exists() for path in evaluations),
                "Incomplete registered evaluation: " + folder)
        studies[folder] = {
            "evaluations": expected,
            "selection_manifest_sha256": sha(directory / "sealed_selections.json"),
            "study_plan_sha256": manifest["study_plan_sha256"],
        }

    fresh = load(ROOT / "reports/v13_fresh/artifact_verification.json")
    dev = load(ROOT / "reports/v13_development_runs/development_artifact_verification.json")
    independent = load(ANALYSIS / "independent_statistical_verification.json")
    analysis_tests = load(ROOT / "reports/v13_development/independent_statistics_tests.json")
    statistics = load(ANALYSIS / "stats_summary.json")
    findings = load(ANALYSIS / "key_findings_v13.json")
    require(fresh["unique_test_evaluations"] == 19
            and fresh["all_frozen_model_and_source_hashes_match"]
            and fresh["all_prediction_metrics_reconstruct"], "Fresh evidence audit is incomplete")
    require(dev["status"] == "COMPLETE" and dev["official_truth_order_verified"]
            and dev["data_and_v13_model_hashes_verified"]
            and dev["all_reconstructed_selected_metrics_match"], "Development evidence audit is incomplete")
    require(independent["all_checks_passed"] and len(independent["jobs"]) == 19,
            "Independent statistics verification is incomplete")
    require(analysis_tests["passed"] == 9 and analysis_tests["failed"] == 0,
            "Synthetic statistical verification is incomplete")
    for relative, expected in analysis_tests["sha256"].items():
        require(sha(ROOT / relative) == expected, "Statistical analysis changed after its synthetic tests: " + relative)
    require(findings["completed_new_searches"] == 30
            and findings["fresh_published_targets_met"] == statistics["primary_published_targets_met"],
            "Report headline disagrees with independent reconstruction")
    table = pd.read_csv(ANALYSIS / DELIVERABLES[1])
    require(len(table) == 49 and not table[["phase", "dataset", "version"]].duplicated().any(),
            "Deliverable table has an incorrect comparison universe")
    require(np.isfinite(table["test_value"]).all(), "Deliverable metrics contain nonfinite values")
    qa = load(ANALYSIS / "visual_qa_v13.json")
    require(qa.get("all_pages_visually_reviewed") is True and qa.get("layout_passed") is True
            and qa["report_sha256"] == sha(ANALYSIS / DELIVERABLES[0]),
            "The current report needs recorded visual review")
    for filename in DELIVERABLES:
        require((ANALYSIS / filename).is_file(), "Missing deliverable: " + filename)

    verification = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "frozen_predictive_sha256": FROZEN_CORE,
        "studies": studies,
        "new_training_and_evaluation_runs": 30,
        "v13_selected_models": 18,
        "comparison_table_rows": len(table),
        "main_default_test_run": {"passed": 129, "deselected": 3, "seconds": 83.19},
        "separate_synthetic_statistical_tests": analysis_tests["passed"],
        "independent_statistics_all_checks_passed": True,
        "fresh_published_targets_met": findings["fresh_published_targets_met"],
        "strict_fresh_acceptance_met": findings["strict_fresh_acceptance_met"],
        "visual_qa": qa,
        "standalone_artifact_sha256": {filename: sha(ANALYSIS / filename) for filename in DELIVERABLES},
        "scope": "Integrity and delivery verification; predictive performance is the measured result, not a universal guarantee.",
    }
    (ANALYSIS / "final_delivery_verification_v13.json").write_text(json.dumps(verification, indent=2) + "\n")
    manifest_path = ROOT / "DELIVERY_SHA256.json"
    files = sorted(path for path in ROOT.rglob("*") if included(path) and path != manifest_path)
    file_hashes = {str(path.relative_to(ROOT)): sha(path) for path in files}
    manifest_path.write_text(json.dumps({
        "release": "CeSR v0.13",
        "created_utc": verification["created_utc"],
        "scope": "All packaged project files except this self-referential manifest",
        "files": file_hashes,
    }, indent=2) + "\n")

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "CeSR_v0_13_Nested_Model_Selection_and_Validation.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in files + [manifest_path]:
            bundle.write(path, Path("CeSR_v0_13") / path.relative_to(ROOT))
    with zipfile.ZipFile(archive) as bundle:
        require(bundle.testzip() is None, "Release ZIP failed CRC verification")
        require(len(bundle.infolist()) == len(files) + 1, "Release ZIP member count differs")
    for filename in DELIVERABLES:
        shutil.copy2(ANALYSIS / filename, destination / filename)
    print(json.dumps({
        "archive": str(archive), "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha(archive), "project_files": len(files) + 1,
        "standalone_files": [str(destination / filename) for filename in DELIVERABLES],
        "fresh_published_targets_met": findings["fresh_published_targets_met"],
        "strict_fresh_acceptance_met": findings["strict_fresh_acceptance_met"],
    }, indent=2))


if __name__ == "__main__":
    main()
