"""Verify and describe v13 on previously exposed development test partitions.

No estimator is fitted, no prediction is altered, and no fresh-study artifact is
read. A bound, complete development-study gate is required before source TEST
labels or saved predictions are opened. Comparisons reuse seed42 v11/v12 runs
from the earlier study, whose 5x2 candidate CV differs from v13's nested5x1 CV.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_v13 import validate_test_gate, plan, verify, job_dir, read_data, row_fingerprints, regression_metrics
from benchmark_v12 import paired, sha
from benchmark_regression_v12 import paired_rmse
from analyze_v12_errors import native, class_summary, regression_residual_summary, correlation


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def prediction_rows(path, task, selected_column="prediction"):
    frame = pd.read_csv(path, usecols=["row", "truth", selected_column],
                        dtype={"truth": str, selected_column: str} if task == "classification" else None,
                        float_precision="round_trip")
    require(not frame.isna().any().any(), f"Missing saved prediction values: {path}")
    require(not frame.row.duplicated().any() and np.array_equal(frame.row, np.arange(len(frame))),
            f"Saved row order is not the complete official order: {path}")
    return frame.rename(columns={selected_column: "prediction"})


def verify_metrics(task, truth, prediction, reported, label):
    measured = class_summary(truth, prediction) if task == "classification" else regression_metrics(truth, prediction)
    keys = ("accuracy", "balanced_accuracy", "f1_macro") if task == "classification" else ("rmse", "mae", "r2", "mean_signed_error")
    differences = {key: abs(float(measured[key]) - float(reported[key])) for key in keys}
    require(all(np.isfinite(list(differences.values()))) and max(differences.values()) < 1e-10,
            f"Saved metrics do not reconstruct: {label}: {differences}")
    return measured, differences


def calibration_summary(path, truth, prediction, reported):
    if not path.exists():
        return {"available": False, "reason": "The frozen selected model did not save valid probability outputs."}
    frame = pd.read_csv(path, float_precision="round_trip")
    require(np.array_equal(frame.pop("row").to_numpy(), np.arange(len(truth))), "Probability rows are misaligned")
    labels = np.asarray(frame.columns, dtype=str)
    p = frame.to_numpy(dtype=float)
    require(set(np.asarray(truth, dtype=str)).issubset(set(labels)) and len(set(labels)) == len(labels), "Probability classes differ")
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(axis=1), 1, atol=1e-7, rtol=0), "Malformed probabilities")
    # The saved probability columns follow the fitted sorted class order.
    require(np.array_equal(labels, np.sort(labels)), "Probability class columns are not in sorted order")
    loss = float(log_loss(truth, p, labels=labels))
    if "log_loss" in reported:
        require(abs(loss - reported["log_loss"]) < 1e-10, "Saved log loss does not reconstruct")
    target = (np.asarray(truth, dtype=str)[:, None] == labels[None, :]).astype(float)
    guessed = np.asarray(prediction, dtype=str)
    require(set(guessed).issubset(set(labels)), "Saved predictions contain an unknown probability class")
    lookup = {label: index for index, label in enumerate(labels)}
    confidence = p[np.arange(len(p)), [lookup[label] for label in guessed]]
    max_probability = p.max(axis=1)
    correct = np.asarray(truth, dtype=str) == np.asarray(prediction, dtype=str)
    bins, ece = [], 0.
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= low) & ((confidence < high) if high < 1 else confidence <= high)
        if not mask.any():
            continue
        accuracy, mean_confidence = float(correct[mask].mean()), float(confidence[mask].mean())
        ece += float(mask.mean()) * abs(accuracy - mean_confidence)
        bins.append({"lower": float(low), "upper": float(high), "n": int(mask.sum()), "accuracy": accuracy, "mean_confidence": mean_confidence})
    return {"available": True, "log_loss": loss,
            "multiclass_brier_sum_across_classes": float(np.mean(np.sum((p - target) ** 2, axis=1))),
            "mean_max_probability": float(max_probability.mean()), "mean_predicted_class_probability": float(confidence.mean()),
            "prediction_argmax_disagreements": int(np.sum(guessed != labels[p.argmax(axis=1)])),
            "equal_width_10_bin_ece": ece, "reliability_bins": bins,
            "mean_confidence_on_errors": float(confidence[~correct].mean()) if (~correct).any() else None,
            "note": "Descriptive test-set reliability only; no calibration is fitted here. Reliability uses the probability assigned to the saved predicted class, including any native tie-handling differences from argmax. Brier sums all class components; binary values are twice the single-positive-class convention. Tiny test sets and data-dependent bin occupancy limit ECE precision."}


def warning_summary(path, selected_members):
    lines = Path(path).read_text(encoding="utf8", errors="replace").splitlines()
    following_candidate, events = None, []
    for line in reversed(lines):
        if line.startswith("Outer repeat "):
            following_candidate = None
        matched = re.match(r"\s+([A-Za-z0-9_]+): (?:outer |EXCLUDED )", line)
        if matched:
            following_candidate = matched.group(1)
        warning = re.search(r"\b([A-Za-z]+Warning):\s*(.*)", line)
        if warning:
            category, message = warning.groups()
            events.append({"category": category, "message": message,
                           "following_candidate_summary": following_candidate,
                           "candidate_in_final_members": following_candidate in selected_members,
                           "rdst_sampling_cleanup": "uninitialized shapelets" in message})
    events.reverse()
    return {"captured_warning_headers": len(events),
            "captured_convergence_warning_headers": sum(e["category"] == "ConvergenceWarning" for e in events),
            "captured_rdst_cleanup_headers": sum(e["rdst_sampling_cleanup"] for e in events),
            "events": events,
            "interpretation": "Counts are captured warning headers, not a count of unconverged fits. Python warning filters can suppress repeated messages. Following-summary attribution covers candidate CV fits; later calibration/refit messages can be unattributed. RDST cleanup records discarded uninitialized sampling sentinels and is not a convergence failure."}


def source_tables():
    paths = [ROOT / "reports/v12_analysis/sources/published_sources_v12.json",
             ROOT / "reports/v12_analysis/sources/published_regression_sources_v12.json"]
    result = {}
    for path in paths:
        for entry in read_json(path)["datasets"]:
            result[entry["name"]] = entry
    return result, paths


def dataset_analysis(out, record, published, args):
    name, task = record["name"], record["task"]
    directory = job_dir(out, name, "v13")
    files = [directory / x for x in ("evaluation.json", "search.json", "train_complete.json", "test_predictions.csv.gz", "train.log")]
    evaluated, search, complete = [read_json(path) for path in files[:3]]
    snapshot = verify(out, "v13")
    require(evaluated["selected"] == search["selected"] == complete["selected"], "Selected model identity differs")
    require(evaluated["selected_policy"] == search["selected_policy"] == complete["selected_policy"], "Selected procedure identity differs")
    require(evaluated["study_plan_sha256"] == search["benchmark_study_plan_sha256"] == sha(out / "study_plan.json"), "Evaluation plan differs")
    require(evaluated["engine_snapshot_sha256"] == search["benchmark_engine_snapshot_sha256"] == sha(out / "frozen_engines/v13.json"), "Evaluation engine snapshot differs")
    require(sha(directory / "model.joblib") == complete["model_sha256"] == evaluated["model_sha256"], "Frozen model artifact differs")
    require(snapshot["engine"] == "v13" and evaluated["seed"] == 42, "Unexpected engine or primary seed")
    require(search["selected_policy"] == search["ranking"][0]["candidate"], "Frozen selected policy is not the declared CV winner")
    selected_cv = next(row for row in search["ranking"] if row["candidate"] == search["selected_policy"])
    require(evaluated["selected_validation"] == selected_cv, "Evaluation CV mapping differs from the frozen procedure")
    train_path, test_path = ROOT / record["train"]["path"], ROOT / record["test"]["path"]
    require(sha(train_path) == record["train"]["sha256"] == evaluated["train_sha256"], "Training source hash differs")
    require(sha(test_path) == record["test"]["sha256"] == evaluated["test_sha256"], "Test source hash differs")
    Xtr, ytr, _, _ = read_data(train_path)
    Xte, yte, _, _ = read_data(test_path)
    ytr, yte = (ytr.astype(str), yte.astype(str)) if task == "classification" else (ytr.astype(float), yte.astype(float))
    require(Xtr.shape == (record["n_train"], record["n_features"]) and Xte.shape == (record["n_test"], record["n_features"]), "Official source shape differs")
    new = prediction_rows(files[3], task)
    require(np.array_equal(new.truth.to_numpy(), yte), "v13 saved truth differs from official source order")
    measured, discrepancies = verify_metrics(task, yte, new.prediction.to_numpy(), evaluated["metrics"], name + "/v13")
    train_hashes, test_hashes = row_fingerprints(Xtr), row_fingerprints(Xte)
    train_set = set(train_hashes)
    matching = np.array([h in train_set for h in test_hashes])
    require(int(matching.sum()) == evaluated["test_feature_rows_matching_training"], "Feature-row overlap count differs")
    overlap = {"duplicate_training_feature_rows": len(train_hashes) - len(set(train_hashes)),
               "test_feature_rows_matching_training": int(matching.sum()), "matching_test_row_ids": np.flatnonzero(matching).tolist(),
               "note": "Official partitions are retained. Equal feature patterns do not prove repeated subjects."}
    metric = "accuracy" if task == "classification" else "rmse"
    ref = published["published_primary_accuracy"] if task == "classification" else published["published_primary_rmse"]
    result = {"dataset": name, "task": task, "role": record["role"], "seed": 42,
              "selected": evaluated["selected"], "selected_policy": evaluated["selected_policy"],
              "final_members": search["final_members"], "final_policy_state": search["final_policy_state"],
              "metric": metric, "selected_cv_metric_value": selected_cv["metric_value"],
              "selected_test_metric_value": measured[metric], "test_minus_procedure_cv": measured[metric] - selected_cv["metric_value"],
              "v13_metrics": measured, "published_point": ref, "published_models": published["published_primary_models"],
              "test_minus_published_point": measured[metric] - ref,
              "meets_published_point": measured[metric] >= ref - 1e-12 if task == "classification" else measured[metric] <= ref + 1e-12,
              "model_oracle": "Not computed. Old v12 all-candidate test results do not define the expanded v13 pool's ceiling.",
              "official_split_overlap": overlap, "failed_candidates": search["failed_candidates"],
              "reported_warnings": search["warnings"], "log_warning_audit": warning_summary(files[4], search["final_members"]),
              "comparisons": [], "verified_max_metric_discrepancy": max(discrepancies.values())}
    comparison_rows, class_rows, verification = [], [], [{"dataset": name, "version": "v13", "rows": len(new), "max_metric_discrepancy": max(discrepancies.values())}]
    if task == "classification":
        result["class_prevalence"] = [{"class": label, "train_count": int(np.sum(ytr == label)), "train_fraction": float(np.mean(ytr == label)),
                                       "test_count": int(np.sum(yte == label)), "test_fraction": float(np.mean(yte == label))} for label in np.unique(ytr)]
        probability_path = directory / "test_probabilities.csv.gz"
        result["calibration_diagnostic"] = calibration_summary(probability_path, yte, new.prediction.to_numpy(), evaluated["metrics"])
        if probability_path.exists(): files.append(probability_path)
        class_rows.extend({"dataset": name, "version": "v13", **row} for row in measured["per_class"])
    else:
        result["residual_diagnostic"] = regression_residual_summary(yte, new.prediction.to_numpy(), float(ytr.min()), float(ytr.max()))
        if matching.any() and (~matching).any():
            result["nonmatching_test_subset_sensitivity"] = {**regression_metrics(yte[~matching], new.prediction.to_numpy()[~matching]),
                "n": int((~matching).sum()), "note": "The identical frozen model is rescored without refitting or reselection. This subset is not matched to the published full-test reference."}
    for version in (["v11", "v12"] if task == "classification" else ["v12"]):
        prior_dir = Path(args.prior_classification) / name / "seed_42" / version if task == "classification" else Path(args.prior_regression) / name / "seed_42"
        old_eval_path, old_predictions_path = prior_dir / "evaluation.json", prior_dir / "test_predictions.csv.gz"
        old_eval = read_json(old_eval_path)
        require(old_eval["dataset"] == name and old_eval["seed"] == 42, "Prior evaluation dataset or seed identity differs")
        if task == "classification":
            require(old_eval["version"] == version, "Prior classification version identity differs")
        require(old_eval["train_sha256"] == record["train"]["sha256"] and old_eval["test_sha256"] == record["test"]["sha256"], "Prior run used different official files")
        selected = old_eval["policies"]["accuracy"]["candidate"] if task == "classification" else old_eval["selected"]
        old_reported = old_eval["policies"]["accuracy"]["metrics"] if task == "classification" else old_eval["selected_metrics"]
        old = prediction_rows(old_predictions_path, task, selected)
        require(np.array_equal(old.truth.to_numpy(), yte) and np.array_equal(old.row, new.row), "Prior paired source truth or row identity differs")
        old_measured, old_discrepancies = verify_metrics(task, yte, old.prediction.to_numpy(), old_reported, name + "/" + version)
        difference = paired(yte, new.prediction.to_numpy(), old.prediction.to_numpy()) if task == "classification" else paired_rmse(yte, new.prediction.to_numpy(), old.prediction.to_numpy())
        comparison = {"baseline": version, "baseline_selected": selected, "baseline_metrics": old_measured, "paired_difference": difference,
                      "evidence_scope": "Previously exposed development data; descriptive/exploratory only. Prior baseline5-fold2-repeat selection differs from v13 nested5-fold1-repeat selection. Paired row intervals exclude training/selection and dependence uncertainty."}
        if task == "classification":
            correct_new, correct_old = new.prediction.to_numpy() == yte, old.prediction.to_numpy() == yte
            comparison.update(rescued_baseline_errors=int((correct_new & ~correct_old).sum()), new_errors_on_baseline_correct=int((~correct_new & correct_old).sum()),
                              both_wrong=int((~correct_new & ~correct_old).sum()), both_correct=int((correct_new & correct_old).sum()))
            class_rows.extend({"dataset": name, "version": version, **row} for row in old_measured["per_class"])
        else:
            new_residual, old_residual = new.prediction.to_numpy() - yte, old.prediction.to_numpy() - yte
            comparison.update(residual_correlation=correlation(new_residual, old_residual),
                              smaller_absolute_error_rows=int((abs(new_residual) < abs(old_residual)).sum()),
                              larger_absolute_error_rows=int((abs(new_residual) > abs(old_residual)).sum()))
        result["comparisons"].append(comparison)
        comparison_rows.append({"dataset": name, "task": task, "baseline": version, "v13_selected": evaluated["selected"], "v13_policy": evaluated["selected_policy"],
                                "baseline_selected": selected, "metric": metric, "higher_is_better": task == "classification",
                                "v13_metric": measured[metric], "baseline_metric": old_measured[metric], "difference": measured[metric] - old_measured[metric],
                                "published_point": ref, "meets_published_point": result["meets_published_point"]})
        verification.append({"dataset": name, "version": version, "rows": len(old), "max_metric_discrepancy": max(old_discrepancies.values())})
        files.extend([old_eval_path, old_predictions_path])
    files.extend([train_path, test_path])
    return result, comparison_rows, class_rows, verification, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "reports/v13_development_runs"))
    parser.add_argument("--prior-classification", default=str(ROOT / "reports/v12_benchmark"))
    parser.add_argument("--prior-regression", default=str(ROOT / "reports/v12_regression"))
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    p = plan(out)
    require(p["datasets"] and all(d["role"] == "previously_exposed_development" for d in p["datasets"]), "This script accepts the exposed development study only; it must not read fresh-study results")
    require(p["seed"] == 42 and p["classification_versions"] == ["v13"] and p["regression_versions"] == ["v13"], "Unexpected development protocol")
    validate_test_gate(out)
    sources, files = source_tables()
    files.extend([out / "study_plan.json", out / "sealed_selections.json", out / "TEST_EVALUATION_AUTHORIZED.json",
                  ROOT / "scripts/analyze_v12_errors.py", ROOT / "scripts/benchmark_v12.py",
                  ROOT / "scripts/benchmark_regression_v12.py", ROOT / "scripts/benchmark_v13.py"])
    completed, comparisons, per_class, verification, missing = [], [], [], [], []
    for record in p["datasets"]:
        if not (job_dir(out, record["name"], "v13") / "evaluation.json").exists():
            missing.append(record["name"])
            continue
        result, rows, classes, checks, inputs = dataset_analysis(out, record, sources[record["name"]], args)
        completed.append(result); comparisons.extend(rows); per_class.extend(classes); verification.extend(checks); files.extend(inputs)
    require(args.allow_incomplete or not missing, "Development evaluation is incomplete: " + ", ".join(missing))
    classification = [r for r in completed if r["task"] == "classification"]
    regression = [r for r in completed if r["task"] == "regression"]
    result = {"status": "INCOMPLETE" if missing else "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
              "analysis_script_sha256": sha(Path(__file__)), "datasets": completed, "missing_datasets": missing,
              "counts": {"classification_datasets": len(classification), "regression_datasets": len(regression),
                         "classification_meets_published_point": sum(r["meets_published_point"] for r in classification),
                         "regression_meets_published_point": sum(r["meets_published_point"] for r in regression),
                         "captured_convergence_warning_headers": sum(r["log_warning_audit"]["captured_convergence_warning_headers"] for r in completed),
                         "captured_rdst_cleanup_headers": sum(r["log_warning_audit"]["captured_rdst_cleanup_headers"] for r in completed)},
              "scope": "Development retest of previously exposed official splits; no new models fitted and no v13 candidate test oracle computed.",
              "publication_source_basis": "Reuses the verified original2024 publication metadata from the v12 source package. No fresh-study comparator or prediction file is read.",
              "limitations": ["Development improvement is not independent validation and cannot be pooled with the seven fresh tasks as untouched evidence.",
                              "Prior baseline runs used5-fold2-repeat CV; v13 uses5 outer folds, one repeat and3 inner folds. Compute and validation budgets differ.",
                              "Paired test-row bootstrap intervals condition on fixed fitted models and do not model training uncertainty or dependent subjects/sites/time windows.",
                              "Any development McNemar p-values are exploratory, unadjusted and not part of the predeclared fresh-study joint Holm10 family.",
                              "A percentile bootstrap interval can be misleading with sparse discordances; exclusion of zero is not an exact-test significance decision.",
                              "Matching a published point score does not establish statistical equivalence or a global strongest model."],
              "input_sha256": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha(path) for path in sorted(set(files))}}
    pd.DataFrame(comparisons).to_csv(out / "development_comparison.csv", index=False)
    pd.DataFrame(per_class).to_csv(out / "development_per_class.csv", index=False)
    warning_rows = [{"dataset": row["dataset"], **event} for row in completed for event in row["log_warning_audit"]["events"]]
    pd.DataFrame(warning_rows, columns=["dataset", "category", "message", "following_candidate_summary", "candidate_in_final_members", "rdst_sampling_cleanup"]).to_csv(out / "development_warnings.csv", index=False)
    (out / "development_error_analysis.json").write_text(json.dumps(native(result), indent=2, allow_nan=False) + "\n")
    (out / "development_artifact_verification.json").write_text(json.dumps(native({"status": result["status"], "jobs": verification,
        "official_truth_order_verified": True, "data_and_v13_model_hashes_verified": True,
        "all_reconstructed_selected_metrics_match": True, "new_models_fitted": 0}), indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "counts": result["counts"], "output": str(out / "development_error_analysis.json")}, indent=2))


if __name__ == "__main__":
    main()
