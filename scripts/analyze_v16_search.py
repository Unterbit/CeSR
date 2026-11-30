#!/usr/bin/env python3
"""Describe already frozen v0.16 development-study predictions; never fit a model.

This post-hoc error analysis does not select, replace, tune, or deserialize any
model. Bootstrap intervals describe the observed held-out rows conditional on
the saved fits, not uncertainty over future training sets or model searches.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_file(study: Path, job_id: str) -> Path:
    original = study / "runs" / job_id / "predictions.csv"
    return original if original.is_file() else study / "evidence" / job_id / "predictions.csv"


def analyze(study: Path) -> dict:
    summary = json.loads((study / "summary.json").read_text())
    if sha(study / "protocol.json") != summary["protocol_sha256"]:
        raise ValueError("Protocol hash does not match the completed study.")
    if sha(study / "seal.json") != summary["seal_sha256"]:
        raise ValueError("Seal hash does not match the completed study.")
    rows = summary["rows"]
    predictions = {}
    for row in rows:
        if row["status"] != "complete":
            continue
        job_id = row["job"]["id"]
        path = prediction_file(study, job_id)
        if sha(path) != row["predictions_sha256"]:
            raise ValueError(f"Frozen prediction hash mismatch: {job_id}")
        with path.open(newline="") as source:
            values = list(csv.DictReader(source))
        actual = np.array([float(v["actual"]) for v in values])
        predicted = np.array([float(v["prediction"]) for v in values])
        if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
            raise ValueError(f"Nonfinite frozen predictions: {job_id}")
        predictions[job_id] = (actual, predicted)

    diagnostics = []
    for row in rows:
        job = row["job"]
        job_id = job["id"]
        entry = {"id": job_id, "status": row["status"]}
        if row["status"] != "complete":
            diagnostics.append(entry)
            continue
        y, p = predictions[job_id]
        baseline_id = f"{job['dataset']}__v15_30s"
        y_base, p_base = predictions[baseline_id]
        if not np.array_equal(y, y_base):
            raise ValueError("Paired diagnostics require the same target rows in the same order.")
        entry.update({"n": len(y), "metric": row["metric"], "selected": row["selected"],
                      "cv_score": row["cv_score"], "test_score": row["test_score"],
                      "search_elapsed_s": row["search"]["elapsed_s"],
                      "training_wall_s": row["training_wall_s"],
                      "budget_s": job["budget_s"], "unused_budget_s": row["search"]["unused_budget_s"],
                      "stop_reason": row["search"]["stop_reason"],
                      "completed_configurations": row["search"]["n_completed"],
                      "distinct_full_cv_pipeline_ids": row["search"]["n_distinct_full_cv"],
                      "prediction_file_sha256": sha(prediction_file(study, job_id))})
        if row["metric"] == "accuracy":
            labels = np.unique(y)
            matrix = [[int(np.sum((y == actual) & (p == predicted))) for predicted in labels] for actual in labels]
            wrong, wrong_base = p != y, p_base != y_base
            entry.update({"labels": labels.tolist(), "confusion_matrix_actual_rows_predicted_columns": matrix,
                          "error_count": int(wrong.sum()),
                          "per_class_recall": {str(int(label)): float(np.mean(p[y == label] == label)) for label in labels},
                          "prediction_disagreements_with_v15": int(np.sum(p != p_base)),
                          "shared_wrong_rows_with_v15": int(np.sum(wrong & wrong_base)),
                          "wrong_heldout_row_indices_zero_based": np.flatnonzero(wrong).tolist()})
        else:
            err, base_err = p - y, p_base - y
            squared, base_squared = err ** 2, base_err ** 2
            rmse, baseline_rmse = float(np.sqrt(np.mean(squared))), float(np.sqrt(np.mean(base_squared)))
            absolute = np.abs(err)
            worst = np.argsort(absolute)[::-1][:10]
            rng = np.random.default_rng(20261130)
            indices = rng.integers(0, len(y), size=(10000, len(y)))
            bootstrap_delta = np.sqrt(np.mean(squared[indices], axis=1)) - np.sqrt(np.mean(base_squared[indices], axis=1))
            low, high = np.quantile(bootstrap_delta, [0.025, 0.975])
            entry.update({"rmse": rmse, "mae": float(absolute.mean()),
                          "mean_prediction_minus_actual": float(err.mean()),
                          "median_absolute_error": float(np.median(absolute)),
                          "p95_absolute_error": float(np.quantile(absolute, .95)),
                          "top_10_rows_share_of_squared_error": float(squared[worst].sum() / squared.sum()),
                          "rmse_delta_from_v15": rmse - baseline_rmse,
                          "rmse_relative_change_percent_from_v15": 100 * (rmse / baseline_rmse - 1),
                          "paired_rmse_delta_bootstrap_percentile_95": [float(low), float(high)],
                          "worst_10": [{"heldout_row_index_zero_based": int(i), "actual": float(y[i]),
                                        "prediction": float(p[i]), "absolute_error": float(absolute[i])} for i in worst]})
        diagnostics.append(entry)
    return {"kind": "posthoc_frozen_prediction_error_analysis", "registered_runs": len(rows),
            "models_fitted_or_loaded": False, "winner_replaced": False,
            "bootstrap_replicates": 10000, "bootstrap_seed": 20261130,
            "scope": ["Only predictions saved by the original sealed eight-fit study are analyzed.",
                      "All eight outcomes, including ordinary failures, remain in the study denominator.",
                      "Error descriptions are exploratory and were not prespecified endpoints.",
                      "Paired bootstrap intervals are conditional on the fitted models and this single held-out sample.",
                      "Intervals do not include training/search variability or establish universal superiority or noninferiority.",
                      "No model is reselected or retuned from these diagnostics."],
            "summary_sha256": sha(study / "summary.json"), "rows": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports/v16_validation/search_check")
    args = parser.parse_args()
    result = analyze(args.study_dir)
    output = args.study_dir / "error_analysis.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(output), "registered_runs": result["registered_runs"],
                      "models_fitted_or_loaded": False, "winner_replaced": False}))


if __name__ == "__main__":
    main()
