"""Post-freeze error audit of saved CeSR predictions; never fits a model.

The primary analysis uses seed 42. Other seeds are repeated measurements on the
same official test examples and are not additional independent datasets.
Run only after benchmark test gates have opened and evaluations are complete.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FRESH_CLASSIFICATION = ("Coffee", "Trace", "Ham", "Herring", "Beef", "Wine")
METRICS = ("accuracy", "balanced_accuracy", "f1_macro")


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.ndarray):
        return native(value.tolist())
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path, numeric=False):
    # Preserve label text, including integer-like labels, before comparisons.
    frame = pd.read_csv(path, dtype=str)
    frame["row"] = pd.to_numeric(frame["row"], errors="raise")
    if frame.row.isna().any() or frame.row.duplicated().any() or np.any(frame.row % 1):
        raise ValueError(f"Invalid row identities in {path}")
    frame = frame.sort_values("row").reset_index(drop=True)
    if not np.array_equal(frame.row.to_numpy(), np.arange(len(frame))):
        raise ValueError(f"Missing or unexpected rows in {path}")
    if numeric:
        frame["truth"] = pd.to_numeric(frame["truth"], errors="raise")
    if frame.truth.isna().any():
        raise ValueError(f"Missing truth in {path}")
    return frame


def correlation(a, b, rank=False):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(spearmanr(a, b).statistic if rank else np.corrcoef(a, b)[0, 1])


def class_summary(truth, prediction):
    y, p = np.asarray(truth, dtype=str), np.asarray(prediction, dtype=str)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("Invalid paired classification arrays")
    per_class = []
    for label in np.unique(y):
        observed, guessed = y == label, p == label
        tp = int(np.sum(observed & guessed))
        support, predicted = int(observed.sum()), int(guessed.sum())
        precision, recall = (tp / predicted if predicted else 0.), tp / support
        per_class.append({"class": label, "support": support, "predicted_count": predicted,
                          "true_positive": tp, "false_negative": support - tp,
                          "false_positive": predicted - tp, "precision": precision,
                          "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
                          "never_predicted": predicted == 0, "zero_recall": tp == 0})
    return {"accuracy": float(accuracy_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
            "correct": int(np.sum(y == p)), "errors": int(np.sum(y != p)), "n": len(y), "per_class": per_class}


def classifier_disagreement(truth, predictions, selected, names):
    truth = np.asarray(truth, dtype=str)
    matrix = np.column_stack([predictions[n].astype(str).to_numpy() for n in names])
    wrong = matrix != truth[:, None]
    selected_prediction = predictions[selected].astype(str).to_numpy()
    selected_wrong = selected_prediction != truth
    counts = np.column_stack([(matrix == label).sum(axis=1) for label in np.unique(matrix)])
    modal_disagreement = 1. - counts.max(axis=1) / len(names)
    pairwise_disagreement = (1. - (counts * (counts - 1)).sum(axis=1) / (len(names) * (len(names) - 1))) if len(names) > 1 else np.zeros(len(truth))
    k = max(1, math.ceil(0.1 * len(truth)))
    most_disagreed = np.argsort(-modal_disagreement, kind="stable")[:k]
    alternatives = []
    for name in names:
        if name == selected:
            continue
        correct = predictions[name].astype(str).to_numpy() == truth
        alternatives.append({"candidate": name, "accuracy": float(correct.mean()),
                             "rescues_selected_errors": int(np.sum(correct & selected_wrong)),
                             "breaks_selected_correct": int(np.sum(~correct & ~selected_wrong)),
                             "prediction_disagreement_with_selected": float(np.mean(predictions[name].astype(str).to_numpy() != selected_prediction))})
    alternatives.sort(key=lambda item: (-item["rescues_selected_errors"], item["breaks_selected_correct"], item["candidate"]))
    return {"candidate_count": len(names), "all_candidates_wrong_rows": int(np.all(wrong, axis=1).sum()),
            "selected_errors_with_any_correct_alternative": int(np.sum(selected_wrong & np.any(~wrong, axis=1))),
            "selected_error_count": int(selected_wrong.sum()),
            "mean_pairwise_prediction_disagreement": float(pairwise_disagreement.mean()),
            "mean_modal_disagreement_correct_rows": float(modal_disagreement[~selected_wrong].mean()) if (~selected_wrong).any() else None,
            "mean_modal_disagreement_error_rows": float(modal_disagreement[selected_wrong].mean()) if selected_wrong.any() else None,
            "errors_with_at_least_90pct_candidate_vote_agreement": int(np.sum(selected_wrong & (modal_disagreement <= .1 + 1e-12))),
            "most_disagreed_tenth_row_count": k,
            "fraction_of_selected_errors_in_most_disagreed_tenth": float(selected_wrong[most_disagreed].sum() / selected_wrong.sum()) if selected_wrong.any() else 0.,
            "complementary_alternatives": alternatives[:10],
            "interpretation": "Post-test descriptions. Candidate votes are correlated and are not calibrated confidence. A correct alternative for an individual row is hindsight and is not a deployable routing policy. Shared errors do not establish irreducible noise."}


def class_prevalence(record, truth):
    training = {str(k): int(v) for k, v in record["train_classes"].items()}
    testing = pd.Series(np.asarray(truth, dtype=str)).value_counts().to_dict()
    train_n, test_n = sum(training.values()), len(truth)
    labels = sorted(set(training) | set(testing))
    records = [{"class": label, "train_count": training.get(label, 0), "test_count": int(testing.get(label, 0)),
                "train_prevalence": training.get(label, 0) / train_n, "test_prevalence": testing.get(label, 0) / test_n,
                "test_minus_train_prevalence": testing.get(label, 0) / test_n - training.get(label, 0) / train_n} for label in labels]
    majority = sorted(training, key=lambda label: (-training[label], label))[0]
    return {"classes": records, "training_majority_class": majority,
            "training_majority_fraction": training[majority] / train_n,
            "test_fraction_of_training_majority_class": testing.get(majority, 0) / test_n,
            "constant_majority_test_minus_training_accuracy": testing.get(majority, 0) / test_n - training[majority] / train_n,
            "class_prevalence_total_variation": .5 * sum(abs(r["test_minus_train_prevalence"]) for r in records),
            "interpretation": "Observed class proportions differ between partitions. For an unchanged constant-class predictor, accuracy changes directly with that class prevalence. This does not establish covariate shift or explain the generalization gap of a nonconstant predictor."}


def novelty_error_analysis(frame, selected):
    if "nearest_training_standardized_distance" not in frame:
        return {"status": "distance diagnostic unavailable"}
    distance = pd.to_numeric(frame["nearest_training_standardized_distance"], errors="raise").to_numpy(dtype=float)
    wrong = frame[selected].astype(str).to_numpy() != frame.truth.astype(str).to_numpy()
    result = {"distance_error_pointbiserial_correlation": correlation(distance, wrong.astype(float)),
              "distance_error_spearman": correlation(distance, wrong.astype(float), rank=True)}
    for label, mask in (("correct", ~wrong), ("error", wrong)):
        result[label + "_rows"] = int(mask.sum())
        result[label + "_distance_mean"] = float(distance[mask].mean()) if mask.any() else None
        result[label + "_distance_median"] = float(np.median(distance[mask])) if mask.any() else None
        result[label + "_distance_p90"] = float(np.quantile(distance[mask], .9)) if mask.any() else None
    result["interpretation"] = "Euclidean distance to the nearest training row after a scaler fitted only on training. Post-test association with errors is descriptive, not proof of covariate shift or a validated rejection rule. Distances are not comparable across different datasets or feature dimensions."
    return result


def exact_overlap(data_root, record, regression=False):
    from paretosignal.blind_search import read_data, row_fingerprints
    dataset = record["dataset"]
    train_path = Path(data_root) / dataset / f"{dataset}_TRAIN.ts"
    test_path = Path(data_root) / dataset / f"{dataset}_TEST.ts"
    for path, expected in ((train_path, record["train_sha256"]), (test_path, record["test_sha256"])):
        if file_sha(path) != expected:
            raise ValueError(f"Data changed since benchmark registration: {path}")
    X, y, _, _ = read_data(train_path)
    Xt, yt, _, _ = read_data(test_path)
    if regression:
        y, yt = y.astype(float), yt.astype(float)
    hashes, test_hashes = row_fingerprints(X), row_fingerprints(Xt)
    labels_by_hash = {}
    for fingerprint, label in zip(hashes, y):
        labels_by_hash.setdefault(fingerprint, set()).add(label)
    overlap = np.array([fingerprint in labels_by_hash for fingerprint in test_hashes])
    identical_labeled = sum(label in labels_by_hash.get(fingerprint, set()) for fingerprint, label in zip(test_hashes, yt))
    conflict_only = sum(fingerprint in labels_by_hash and label not in labels_by_hash[fingerprint]
                        for fingerprint, label in zip(test_hashes, yt))
    return {"training_rows": len(X), "test_rows": len(Xt),
            "duplicate_training_feature_rows": len(hashes) - len(set(hashes)),
            "duplicate_test_feature_rows": len(test_hashes) - len(set(test_hashes)),
            "test_feature_rows_matching_any_training_row": int(overlap.sum()),
            "test_feature_overlap_fraction": float(overlap.mean()),
            "test_rows_matching_training_features_and_target": int(identical_labeled),
            "overlapping_test_features_with_no_matching_training_target": int(conflict_only),
            "distinct_training_feature_patterns_with_multiple_targets": sum(len(v) > 1 for v in labels_by_hash.values()),
            "overlapping_test_row_indices": np.flatnonzero(overlap).tolist(),
            "overlapping_test_row_examples": np.flatnonzero(overlap)[:20].tolist(),
            "official_split_preserved": True,
            "interpretation": "Canonical float64 feature hashes with normalized signed zeros and NaNs. This diagnostic does not remove rows or alter selection. Matching rows may reflect repeated valid observations or information overlap. No exact overlap does not prove subject, temporal, geographic, or window independence."}, [train_path, test_path]


def published_gap(selected_accuracy, oracle_accuracy, metadata):
    reference = metadata.get("published_primary_accuracy")
    if reference is None:
        return {"status": "published original-split reference unavailable"}
    shortfall = max(0., reference - selected_accuracy)
    pool_gap = max(0., reference - oracle_accuracy)
    return {"published_accuracy": reference, "published_models": metadata.get("published_primary_models", []),
            "source": metadata.get("published_primary_source"), "result_files": metadata.get("published_primary_url"),
            "cesr_minus_published_accuracy": selected_accuracy - reference,
            "published_shortfall": shortfall, "bounded_pool_shortfall": pool_gap,
            "selection_part_of_shortfall": shortfall - pool_gap,
            "outcome": "meets_published_point" if selected_accuracy >= reference - 1e-12 else
                       "candidate_available_but_not_selected" if oracle_accuracy >= reference - 1e-12 else
                       "bounded_pool_below_published_point",
            "interpretation": "Point comparison to the best of the paper's 40 methods on original split 0. The published winner and test-best CeSR candidate are hindsight choices. No superiority test is inferred from published headline scores."}


def classification_dataset(root, record, metadata, data_root):
    dataset = record["dataset"]
    result = {"dataset": dataset, "role": record["role"], "primary_seed": 42, "versions": {}}
    frames = {}
    paths = []
    counts = list(record["train_classes"].values())
    auto_metric = "balanced_accuracy" if max(counts) / min(counts) >= 1.5 else "accuracy"
    result["default_auto_metric"] = auto_metric
    for version in ("v11", "v12"):
        directory = root / dataset / "seed_42" / version
        paths.extend(directory / name for name in ("evaluation.json", "test_predictions.csv.gz", "candidate_test_metrics.csv", "search.json"))
        evaluation, search = read_json(directory / "evaluation.json"), read_json(directory / "search.json")
        frame = rows(directory / "test_predictions.csv.gz")
        frames[version] = frame
        candidates = pd.read_csv(directory / "candidate_test_metrics.csv")
        names = candidates.candidate.tolist()
        if not names or any(name not in frame for name in names):
            raise ValueError(f"Missing candidate predictions: {dataset}/{version}")
        cv = {r["candidate"]: r for r in search["benchmark_cv_metrics"]}
        policies = {}
        for policy, policy_result in evaluation["policies"].items():
            if "metrics" not in policy_result:
                policies[policy] = {"candidate": policy_result["candidate"], "status": "failed", "error": policy_result.get("error")}
                continue
            name = policy_result["candidate"]
            measured = class_summary(frame.truth, frame[name])
            for metric in METRICS:
                if not np.isclose(measured[metric], policy_result["metrics"][metric], atol=1e-12, rtol=0):
                    raise ValueError(f"Saved metrics do not match predictions: {dataset}/{version}/{name}/{metric}")
            measured.update({"candidate": name, "selection_metric": policy,
                             "cv_selection_score": cv[name]["mean_" + policy],
                             "test_minus_cv_selection_score": measured[policy] - cv[name]["mean_" + policy],
                             "test_best_candidate": policy_result["test_oracle_candidate"],
                             "test_best_score": policy_result["test_oracle_score"],
                             "selection_regret": policy_result["selection_regret"],
                             "test_rank": policy_result["test_rank_min"]})
            policies[policy] = measured
        accuracy = policies["accuracy"]
        item = {"policies": policies, "cv_test_rank_spearman": evaluation["cv_test_rank_spearman"],
                "published_comparison": published_gap(accuracy["accuracy"], accuracy["test_best_score"], metadata),
                "disagreement_accuracy_policy": classifier_disagreement(frame.truth, frame, accuracy["candidate"], names),
                "novelty_accuracy_policy": novelty_error_analysis(frame, accuracy["candidate"]),
                "search_failures": evaluation.get("failed_candidates_search", []), "audit_failures": evaluation.get("failed_candidates_audit", [])}
        if version == "v12":
            item["default_auto_policy"] = policies[auto_metric]
            item["default_auto_minus_accuracy_policy"] = {metric: policies[auto_metric][metric] - accuracy[metric] for metric in METRICS}
            item["default_auto_disagreement"] = classifier_disagreement(frame.truth, frame, policies[auto_metric]["candidate"], names)
            item["novelty_default_auto_policy"] = novelty_error_analysis(frame, policies[auto_metric]["candidate"])
            item["fixed_ensembles"] = []
            by_candidate = candidates.set_index("candidate")
            for name, member_names in {"vote_shape": ["raw_svm_c10", "minirocket_ridge", "multirocket_ridge"],
                                       "vote_views": ["raw_svm_c10", "stats_svm_c10", "fft_svm_c10"]}.items():
                if name in by_candidate.index and all(member in by_candidate.index for member in member_names):
                    item["fixed_ensembles"].append({"candidate": name, "members": member_names,
                        "accuracy": by_candidate.loc[name, "accuracy"],
                        "accuracy_minus_best_member_on_test": by_candidate.loc[name, "accuracy"] - max(by_candidate.loc[member, "accuracy"] for member in member_names),
                        "selected_by_primary_policy": name == accuracy["candidate"]})
        result["versions"][version] = item
    if not np.array_equal(frames["v11"].truth.to_numpy(), frames["v12"].truth.to_numpy()):
        raise ValueError(f"Version truth alignment differs for {dataset}")
    result["train_test_class_prevalence"] = class_prevalence(record, frames["v12"].truth)
    majority = result["train_test_class_prevalence"]["training_majority_class"]
    for version in ("v11", "v12"):
        for policy, details in result["versions"][version]["policies"].items():
            if "accuracy" in details:
                details["test_predictions_all_training_majority"] = bool(np.all(frames[version][details["candidate"]].astype(str).to_numpy() == majority))
    result["v12_minus_v11_primary_metrics"] = {metric: result["versions"]["v12"]["policies"]["accuracy"][metric] -
                                             result["versions"]["v11"]["policies"]["accuracy"][metric] for metric in METRICS}
    result["official_split_row_overlap"], overlap_paths = exact_overlap(data_root, record)
    paths.extend(overlap_paths)
    return result, paths


def regression_residual_summary(y, prediction, train_min, train_max):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    residual = prediction - y
    absolute, squared = np.abs(residual), residual ** 2
    rmse, mae = float(np.sqrt(squared.mean())), float(absolute.mean())
    k = max(1, math.ceil(.1 * len(y)))
    worst = np.argsort(-squared, kind="stable")[:k]
    outside = (y < train_min) | (y > train_max)
    edges = np.unique(np.quantile(y, np.linspace(0, 1, 6)))
    bins = np.digitize(y, edges[1:-1], right=True)
    slices = []
    for index in np.unique(bins):
        mask = bins == index
        slices.append({"bin": int(index + 1), "n": int(mask.sum()), "target_min": float(y[mask].min()),
                       "target_max": float(y[mask].max()), "target_mean": float(y[mask].mean()),
                       "bias_prediction_minus_truth": float(residual[mask].mean()),
                       "mae": float(absolute[mask].mean()), "rmse": float(np.sqrt(squared[mask].mean()))})
    target_values, target_counts = np.unique(y, return_counts=True)
    mass_index = int(np.argmax(target_counts))
    mass_value, mass_count = float(target_values[mass_index]), int(target_counts[mass_index])
    mass_slices = []
    if mass_count >= .2 * len(y):
        for label, mask in (("Below mass point", y < mass_value), ("At mass point", y == mass_value),
                            ("Above mass point", y > mass_value)):
            if mask.any():
                mass_slices.append({"label": label, "n": int(mask.sum()), "target_min": float(y[mask].min()),
                                    "target_max": float(y[mask].max()), "bias_prediction_minus_truth": float(residual[mask].mean()),
                                    "mae": float(absolute[mask].mean()), "rmse": float(np.sqrt(squared[mask].mean())),
                                    "squared_error_share": float(squared[mask].sum() / squared.sum()) if squared.sum() else 0.})
    return {"n": len(y), "rmse": rmse, "mae": mae,
            "bias_prediction_minus_truth": float(residual.mean()),
            "median_residual": float(np.median(residual)), "median_absolute_error": float(np.median(absolute)),
            "mae_rmse_ratio": mae / rmse if rmse else 1.,
            "overprediction_fraction": float(np.mean(residual > 0)), "underprediction_fraction": float(np.mean(residual < 0)),
            "top10pct_row_count": k, "top10pct_rows_squared_error_share": float(squared[worst].sum() / squared.sum()) if squared.sum() else 0.,
            "max_absolute_error": float(absolute.max()), "p90_absolute_error": float(np.quantile(absolute, .9)),
            "training_target_min": train_min, "training_target_max": train_max,
            "test_target_min": float(y.min()), "test_target_max": float(y.max()),
            "outside_training_target_range_count": int(outside.sum()), "outside_training_target_range_fraction": float(outside.mean()),
            "outside_training_target_range_rmse": float(np.sqrt(squared[outside].mean())) if outside.any() else None,
            "inside_training_target_range_rmse": float(np.sqrt(squared[~outside].mean())) if (~outside).any() else None,
            "target_quintile_slices": slices,
            "quintile_note": "Bins are defined post hoc by held-out target quantiles for diagnosis; duplicate cut points can produce fewer than five bins.",
            "dominant_target_value_diagnostic": {"value": mass_value, "n": mass_count, "fraction": mass_count / len(y),
                "slices": mass_slices,
                "note": "A target value occupying at least 20% of held-out rows is additionally split from lower and higher targets for diagnosis; tied targets are not arbitrarily divided into quintiles."}}


def regression_dataset(root, record, published=None, data_root=None):
    dataset = record["dataset"]; directory = root / dataset / "seed_42"
    paths = [directory / name for name in ("evaluation.json", "test_predictions.csv.gz", "candidate_test_metrics.csv", "search.json")]
    evaluation, search = read_json(paths[0]), read_json(paths[3])
    frame = rows(paths[1], numeric=True); table = pd.read_csv(paths[2])
    names = table.candidate.tolist(); selected = evaluation["selected"]
    y = frame.truth.to_numpy(dtype=float)
    matrix = np.column_stack([pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float) for name in names])
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite saved regression predictions for {dataset}")
    guess = pd.to_numeric(frame[selected], errors="raise").to_numpy(dtype=float)
    measured = regression_residual_summary(y, guess, record["train_target_min"], record["train_target_max"])
    if not np.isclose(measured["rmse"], evaluation["selected_metrics"]["rmse"], rtol=1e-10, atol=1e-12):
        raise ValueError(f"Saved RMSE disagrees with saved predictions for {dataset}")
    residuals, selected_residual = matrix - y[:, None], guess - y
    selected_index = names.index(selected)
    k = measured["top10pct_row_count"]; worst = np.argsort(-(selected_residual ** 2), kind="stable")[:k]
    alternatives = []
    for index, name in enumerate(names):
        if name == selected:
            continue
        e = residuals[:, index]
        alternatives.append({"candidate": name, "rmse": float(np.sqrt(np.mean(e ** 2))),
                             "residual_correlation_with_selected": correlation(e, selected_residual),
                             "absolute_error_correlation_with_selected": correlation(np.abs(e), np.abs(selected_residual)),
                             "fraction_rows_smaller_absolute_error": float(np.mean(np.abs(e) < np.abs(selected_residual))),
                             "fraction_selected_worst_tenth_rescued": float(np.mean(np.abs(e[worst]) < np.abs(selected_residual[worst]))),
                             "rmse_on_selected_worst_tenth": float(np.sqrt(np.mean(e[worst] ** 2)))})
    alternatives.sort(key=lambda item: (item["rmse"], item["candidate"]))
    cv = {row["candidate"]: row for row in search["ranking"]}
    all_corr = [[correlation(residuals[:, a], residuals[:, b]) for b in range(len(names))] for a in range(len(names))]
    best = evaluation["test_oracle"]
    measured.update({"dataset": dataset, "role": record["role"], "primary_seed": 42,
                     "selected": selected, "r2": evaluation["selected_metrics"]["r2"],
                     "cv_rmse": cv[selected]["mean_rmse"], "test_minus_cv_rmse": measured["rmse"] - cv[selected]["mean_rmse"],
                     "test_to_cv_rmse_ratio": measured["rmse"] / cv[selected]["mean_rmse"] if cv[selected]["mean_rmse"] else None,
                     "test_best_candidate": best["candidate"], "test_best_rmse": best["rmse"],
                     "selection_regret_rmse": evaluation["selection_regret_rmse"],
                     "relative_selection_regret": evaluation["relative_selection_regret"],
                     "test_rank": evaluation["test_rank_min"],
                     "cv_test_rmse_spearman": correlation(table.cv_rmse, table.rmse, rank=True),
                     "alternatives_by_test_rmse": alternatives,
                     "residual_correlation_matrix": {"candidates": names, "pearson": all_corr},
                     "better_test_candidates_missed_by_selection": [item for item in alternatives if item["rmse"] < measured["rmse"] - 1e-12],
                     "references": evaluation.get("references", {}),
                     "search_failures": evaluation.get("failed_candidates_search", []), "audit_failures": evaluation.get("failed_candidates_audit", []),
                     "interpretation": "Positive signed residuals mean overprediction. Tail and residual-correlation analyses are post-test diagnostics and do not fit a new ensemble or alter selection. Target-range overlap alone cannot establish in-distribution inputs."})
    if published and published.get("published_primary_rmse") is not None:
        reference = float(published["published_primary_rmse"])
        signed_total = measured["rmse"] - reference
        signed_pool = best["rmse"] - reference
        regret = measured["rmse"] - best["rmse"]
        shortfall, pool_shortfall = max(0., signed_total), max(0., signed_pool)
        if not np.isclose(signed_total, signed_pool + regret, rtol=1e-12, atol=1e-14):
            raise AssertionError("Regression shortfall decomposition is inconsistent")
        measured["published_comparison"] = {
            "published_rmse": reference, "published_models": published.get("published_primary_models", []),
            "source": published.get("published_primary_source"),
            "selected_rmse_minus_published": signed_total,
            "test_best_rmse_minus_published": signed_pool,
            "selection_regret_rmse": regret,
            "signed_identity": "selected minus published = test-best candidate minus published + selected minus test-best candidate",
            "published_shortfall_positive_part": shortfall,
            "bounded_pool_shortfall_positive_part": pool_shortfall,
            "selection_part_of_positive_shortfall": shortfall - pool_shortfall,
            "selected_relative_rmse_difference_vs_published": measured["rmse"] / reference - 1. if reference > 0 else None,
            "outcome": "meets_published_point" if measured["rmse"] <= reference + 1e-12 else
                       "candidate_available_but_not_selected" if best["rmse"] <= reference + 1e-12 else
                       "bounded_pool_above_published_rmse",
            "interpretation": "Lower RMSE is better. Signed pool differences are preserved, including negative values when a hindsight tested candidate exceeds the reference. Published-score comparisons are point comparisons without paired superiority or equivalence tests."}
    if data_root is not None:
        measured["official_split_row_overlap"], overlap_paths = exact_overlap(data_root, record, regression=True)
        paths.extend(overlap_paths)
        overlap = measured["official_split_row_overlap"]
        if overlap["test_feature_rows_matching_any_training_row"]:
            keep = np.ones(len(y), dtype=bool)
            keep[np.asarray(overlap["overlapping_test_row_indices"], dtype=int)] = False
            sensitivity = {"selected": selected, "original_official_test_rows": len(y),
                           "excluded_exact_matching_rows": int((~keep).sum()), "remaining_test_rows": int(keep.sum()),
                           "same_frozen_predictions": True, "model_refitted": False, "model_reselected": False,
                           "interpretation": "Post-test sensitivity on rows without exact training-feature matches. The complete official partition remains the primary published-comparison result. This subset has a different test distribution and must not be compared to the full-test published score as a matched experiment. Repeated patterns do not prove repeated subjects or observation identity."}
            if keep.any():
                errors = guess[keep] - y[keep]
                sensitivity.update(rmse=float(np.sqrt(np.mean(errors ** 2))), mae=float(np.mean(np.abs(errors))),
                                   r2=float(r2_score(y[keep], guess[keep])) if keep.sum() >= 2 else None,
                                   bias_prediction_minus_truth=float(errors.mean()))
                sensitivity["rmse_difference_from_official_score"] = sensitivity["rmse"] - measured["rmse"]
                sensitivity["mae_difference_from_official_score"] = sensitivity["mae"] - measured["mae"]
            else:
                sensitivity["status"] = "no nonmatching rows remain"
            measured["nonmatching_test_subset_sensitivity"] = sensitivity
    plot = {"dataset": dataset, "truth": y, "prediction": guess, "residual": selected_residual,
            "worst": worst, "train_min": record["train_target_min"], "train_max": record["train_target_max"]}
    return measured, paths, plot


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Holm adjustment requires finite p-values in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1., np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    result = np.empty(len(p)); result[order] = adjusted
    return result.tolist()


def primary_holm(path):
    comparisons = read_json(path)
    selected = [r for r in comparisons if r["dataset"] in FRESH_CLASSIFICATION and r["seed"] == 42 and r["policy"] == "accuracy"]
    if len(selected) != 6 or {r["dataset"] for r in selected} != set(FRESH_CLASSIFICATION):
        raise ValueError("Holm correction requires exactly one primary accuracy comparison for each of six fresh datasets")
    selected.sort(key=lambda r: FRESH_CLASSIFICATION.index(r["dataset"]))
    adjusted = holm_adjust([r["mcnemar_exact_p_two_sided"] for r in selected])
    for item, value in zip(selected, adjusted):
        item["holm_adjusted_p_fresh6"] = value
        item["reject_equal_accuracy_at_0_05_after_holm"] = value < .05
    return {"family": "Six fresh classification datasets, seed 42, accuracy policy, v0.12 versus v0.11",
            "method": "Holm step-down adjustment of six two-sided exact McNemar p-values",
            "comparisons": selected,
            "limitations": "Conditional on these fitted models and paired test rows. Requires independent experimental units; available row identity does not prove independence. Percentile bootstrap intervals can have poor coverage with few discordant pairs; exclusion of zero is not equivalent to the adjusted exact McNemar decision. No claim is made about published-score superiority. The two development retests and secondary metrics are excluded from this primary family."}


def audit_training_log(log_path, search):
    """Attribute captured convergence headers to the following CV progress line.

    The selector prints a candidate's progress after its CV fits. Consequently
    warnings between two progress lines belong to the following candidate;
    warnings after the last line may originate in the final refit.
    """
    lines = Path(log_path).read_text(encoding="utf8", errors="replace").splitlines()
    names = {r["candidate"] for r in search.get("ranking", [])}
    names.update(r["candidate"] for r in search.get("failed_candidates", []) if "candidate" in r)
    names = sorted(names, key=len, reverse=True)
    pending, events = [], []
    nonconvergence_text_lines = 0
    for number, line in enumerate(lines, 1):
        if re.search(r"failed to converge|did not converge|max_iter.*reached|maximum.*iterations.*reached|TOTAL NO. OF ITERATIONS REACHED", line, re.I):
            nonconvergence_text_lines += 1
        if "ConvergenceWarning:" in line:
            message = line.split("ConvergenceWarning:", 1)[1].strip()
            pending.append({"log_line": number, "warning": "ConvergenceWarning", "message": message})
        candidate = next((name for name in names if line.startswith(name + ":")), None)
        if candidate is not None:
            for event in pending:
                event.update(candidate=candidate, phase="cross_validation", attribution="following candidate progress line")
            events.extend(pending); pending = []
    for event in pending:
        event.update(candidate=None, phase="after_cv_progress",
                     attribution="likely final refit; exact estimator is not identified in log, including possible fallback refits")
    events.extend(pending)
    by_candidate = {}
    for event in events:
        name = event.get("candidate") or "unattributed_after_cv"
        by_candidate[name] = by_candidate.get(name, 0) + 1
    return {"captured_convergence_warning_count": len(events),
            "nonconvergence_text_line_count": nonconvergence_text_lines,
            "warning_count_by_candidate": by_candidate, "events": events,
            "cv_complete_candidates": len(search.get("ranking", [])),
            "candidate_exception_count": len(search.get("failed_candidates", [])),
            "selected_candidate": search.get("selected"),
            "selected_has_captured_warning": bool(by_candidate.get(search.get("selected"), 0)),
            "unattributed_after_cv_warning_count": by_candidate.get("unattributed_after_cv", 0),
            "interpretation": "Counts describe emitted log messages, not the number of unconverged fits. Python warning filters can suppress repeated messages. CV completion means predictions were produced; it does not certify numerical convergence. Absence of a captured warning is not proof of convergence."}


def training_warnings(classification_root, regression_root, classification_protocol, regression_protocol):
    records, paths = [], []
    for task, root, protocol, versions in (("classification", classification_root, classification_protocol, ("v11", "v12")),
                                           ("regression", regression_root, regression_protocol, ("v12",))):
        for dataset in protocol["datasets"]:
            for seed in protocol["seeds"]:
                for version in versions:
                    directory = root / dataset["dataset"] / f"seed_{seed}"
                    if task == "classification":
                        directory /= version
                    if not (directory / "train_complete.json").exists():
                        continue
                    log_path, search_path = directory / "train.log", directory / "search.json"
                    if not log_path.exists() or not search_path.exists():
                        continue
                    records.append({"dataset": dataset["dataset"], "task": task, "version": version, "seed": seed,
                                    **audit_training_log(log_path, read_json(search_path))})
                    paths.extend((log_path, search_path))
    return {"runs": records, "completed_training_runs_audited": len(records),
            "runs_with_captured_convergence_warnings": sum(bool(r["captured_convergence_warning_count"]) for r in records),
            "captured_convergence_warning_total": sum(r["captured_convergence_warning_count"] for r in records)}, paths


def make_figures(out, classification, regression, residual_plots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    generated = []
    if classification:
        ordered = sorted(classification, key=lambda r: (r["dataset"] not in FRESH_CLASSIFICATION, r["dataset"]))
        fig, ax = plt.subplots(figsize=(10.5, max(4., len(ordered) * .55 + 1.5)))
        for index, item in enumerate(ordered):
            a = item["versions"]["v12"]["policies"]["accuracy"]
            b = item["versions"]["v11"]["policies"]["accuracy"]
            reference = item["versions"]["v12"]["published_comparison"].get("published_accuracy")
            ax.plot([a["accuracy"], a["test_best_score"]], [index, index], color="#cbd5e1", linewidth=4, zorder=1)
            ax.scatter(b["accuracy"], index + .14, color="#64748b", marker="s", s=42, label="v0.11 selected" if index == 0 else None, zorder=3)
            ax.scatter(a["accuracy"], index, color="#1d4ed8", s=70, label="v0.12 selected" if index == 0 else None, zorder=4)
            ax.scatter(a["test_best_score"], index, edgecolor="#d97706", facecolor="none", marker="D", s=90,
                       label="Best tested v0.12 candidate (audit only)" if index == 0 else None, zorder=3)
            if reference is not None:
                ax.scatter(reference, index - .14, color="#0f766e", marker="|", s=220, linewidth=2.5,
                           label="Best published original-split point" if index == 0 else None, zorder=3)
        ax.set_yticks(range(len(ordered)), [r["dataset"] + ("  [development retest]" if r["dataset"] not in FRESH_CLASSIFICATION else "") for r in ordered])
        ax.set_ylim(len(ordered) - .5, -.5); ax.xaxis.set_major_formatter(PercentFormatter(1.)); ax.set_xlabel("Official test accuracy — primary seed 42")
        ax.grid(axis="x", alpha=.2); ax.set_title("Model selection and the remaining performance gap", loc="left", fontweight="bold", pad=18)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False, fontsize=9)
        fig.tight_layout(); path = out / "classification_selection_gap.png"; fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig); generated.append(path)

        labels, values = [], []
        for item in ordered:
            policies = [item["versions"]["v11"]["policies"]["accuracy"], item["versions"]["v12"]["policies"]["accuracy"], item["versions"]["v12"]["default_auto_policy"]]
            maps = [{r["class"]: r for r in p["per_class"]} for p in policies]
            for label, details in maps[1].items():
                labels.append(f"{item['dataset']} / class {label}  (n={details['support']})")
                values.append([mapping[label]["recall"] for mapping in maps])
        fig, ax = plt.subplots(figsize=(10.5, max(5.5, len(labels) * .31 + 1.7)))
        array = np.asarray(values)
        ax.imshow(array, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        for i in range(len(labels)):
            for j in range(3):
                ax.text(j, i, f"{array[i,j]:.0%}", ha="center", va="center", color="white" if array[i,j] >= .65 else "#111827", fontsize=9)
        ax.set_yticks(range(len(labels)), labels); ax.set_xticks(range(3), ["v0.11\naccuracy policy", "v0.12\naccuracy policy", "v0.12\ndefault auto policy"])
        ax.xaxis.tick_top(); ax.tick_params(axis="both", length=0, pad=8)
        ax.set_title("Recall for every observed class", loc="left", fontweight="bold", pad=48)
        fig.tight_layout(); path = out / "classification_per_class_recall.png"; fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig); generated.append(path)

    if regression:
        fig, axes = plt.subplots(1, len(regression), figsize=(5 * len(regression), 5.3), squeeze=False)
        for ax, item, plotting in zip(axes[0], regression, residual_plots):
            ax.axhline(0, color="#64748b", linewidth=1)
            ax.scatter(plotting["truth"], plotting["residual"], s=20, alpha=.65, color="#2563eb", linewidths=0)
            worst = plotting["worst"]
            ax.scatter(plotting["truth"][worst], plotting["residual"][worst], s=38, facecolors="none", edgecolors="#d97706", linewidths=1)
            ax.set_title(item["dataset"], loc="left", fontweight="bold", pad=64)
            ax.set_xlabel("Observed target"); ax.set_ylabel("Prediction − observed target")
            ax.grid(alpha=.15)
            ax.text(0, 1.025, f"RMSE {item['rmse']:.4g} · Bias {item['bias_prediction_minus_truth']:+.4g}\nWorst {item['top10pct_row_count']}/{item['n']} rows: {item['top10pct_rows_squared_error_share']:.0%} of squared error",
                    transform=ax.transAxes, va="bottom", fontsize=9)
        fig.suptitle("Where regression errors concentrate — frozen primary models", x=.04, ha="left", fontweight="bold", fontsize=13)
        fig.tight_layout(); path = out / "regression_residuals.png"; fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig); generated.append(path)

        fig, axes = plt.subplots(1, len(regression), figsize=(5 * len(regression), 4.2), squeeze=False)
        for ax, item in zip(axes[0], regression):
            slices = item["target_quintile_slices"]
            mass = item["dominant_target_value_diagnostic"]
            if len(slices) < 5 and mass["slices"]:
                display = mass["slices"]
                ax.bar(range(len(display)), [r["rmse"] for r in display], color="#2563eb", width=.65)
                ax.set_xticks(range(len(display)), [f"{r['label']}\n(n={r['n']})" for r in display])
                ax.set_xlabel(f"Target groups at {mass['value']:g}; quantiles collapse")
            else:
                ax.bar([r["bin"] for r in slices], [r["rmse"] for r in slices], color="#2563eb", width=.65)
                ax.set_xticks([r["bin"] for r in slices]); ax.set_xlabel("Held-out target quintile (low → high)")
            ax.set_ylabel("RMSE in original target units")
            ax.set_title(item["dataset"], loc="left", fontweight="bold"); ax.grid(axis="y", alpha=.15)
        fig.suptitle("Error by target magnitude — descriptive test slices", x=.04, ha="left", fontweight="bold", fontsize=13)
        fig.tight_layout(); path = out / "regression_target_quintiles.png"; fig.savefig(path, dpi=190, bbox_inches="tight"); plt.close(fig); generated.append(path)
    return generated


def run(args):
    classification_root, regression_root = Path(args.classification_root), Path(args.regression_root)
    for root in (classification_root, regression_root):
        if not (root / "TEST_EVALUATION_AUTHORIZED.json").exists():
            raise RuntimeError(f"Post-test analysis gate is closed: {root}")
    classification_protocol = read_json(classification_root / "protocol.json")
    regression_protocol = read_json(regression_root / "protocol.json")
    published_path = classification_root / "published_sources.json"
    published = {r["name"]: r for r in read_json(published_path)["datasets"]}
    paths = [classification_root / "protocol.json", regression_root / "protocol.json", published_path]
    regression_published_path = Path(args.regression_published)
    regression_published = {}
    if regression_published_path.exists():
        regression_published = {r["name"]: r for r in read_json(regression_published_path)["datasets"]}
        paths.append(regression_published_path)
    archive_proof_path = regression_published_path.parent / "regression_archive_verification.json"
    archive_proof = None
    if archive_proof_path.exists():
        proof = read_json(archive_proof_path)
        members = proof.get("verified_files", [])
        if not members or not all(r.get("exact_bytes_match") and r.get("exact_numeric_rows_and_order_match") for r in members):
            raise ValueError("Regression source identity proof has missing or nonmatching members")
        archive_proof = {"archive_doi": proof.get("archive_doi"), "archive_source": proof.get("archive_source"),
                         "members_verified": len(members), "all_verified_members_match_exact_bytes_and_numeric_row_order": True,
                         "verification_scope": "Selected TRAIN/TEST archive members passed ZIP CRC and match the staged files exactly. Whole-archive MD5 is upstream metadata, not a locally recomputed checksum of the complete archive."}
        paths.append(archive_proof_path)
    classification, regression, plots, incomplete = [], [], [], []
    for record in classification_protocol["datasets"]:
        try:
            result, inputs = classification_dataset(classification_root, record, published.get(record["dataset"], {}), args.classification_data)
            classification.append(result); paths.extend(inputs)
        except FileNotFoundError as exc:
            if not args.allow_incomplete:
                raise
            incomplete.append({"dataset": record["dataset"], "type": "classification", "missing": str(exc)})
    for record in regression_protocol["datasets"]:
        try:
            result, inputs, plotting = regression_dataset(regression_root, record, regression_published.get(record["dataset"]), args.regression_data)
            regression.append(result); paths.extend(inputs); plots.append(plotting)
        except FileNotFoundError as exc:
            if not args.allow_incomplete:
                raise
            incomplete.append({"dataset": record["dataset"], "type": "regression", "missing": str(exc)})
    comparison_path = classification_root / "paired_version_comparisons.json"
    try:
        holm = primary_holm(comparison_path); paths.append(comparison_path)
    except (FileNotFoundError, ValueError) as exc:
        if not args.allow_incomplete:
            raise
        holm = {"status": "not_yet_complete", "reason": str(exc)}
        incomplete.append({"type": "primary_paired_comparisons", "missing": str(exc)})
    fresh = [r for r in classification if r["dataset"] in FRESH_CLASSIFICATION]
    warning_audit, warning_paths = training_warnings(classification_root, regression_root, classification_protocol, regression_protocol)
    paths.extend(warning_paths)
    counts = {"classification_datasets": len(classification), "fresh_classification_datasets": len(fresh),
              "development_retests": len(classification) - len(fresh), "regression_datasets": len(regression),
              "fresh_primary_accuracy_meets_published_point": sum(r["versions"]["v12"]["published_comparison"].get("outcome") == "meets_published_point" for r in fresh),
              "fresh_primary_accuracy_exact_test_best": sum(abs(r["versions"]["v12"]["policies"]["accuracy"]["selection_regret"]) <= 1e-12 for r in fresh),
              "fresh_primary_accuracy_better_than_v11": sum(r["v12_minus_v11_primary_metrics"]["accuracy"] > 1e-12 for r in fresh),
              "fresh_primary_accuracy_worse_than_v11": sum(r["v12_minus_v11_primary_metrics"]["accuracy"] < -1e-12 for r in fresh)}
    result = {"analysis_version": "0.12.0", "analysis_script_sha256": file_sha(Path(__file__)), "created_utc": datetime.now(timezone.utc).isoformat(),
              "status": "INCOMPLETE" if incomplete else "COMPLETE", "primary_seed": 42, "counts": counts,
              "classification": classification, "regression": regression, "primary_accuracy_holm_fresh6": holm,
              "training_warning_audit": warning_audit,
              "regression_source_identity": archive_proof,
              "incomplete_inputs": incomplete,
              "limitations": ["All residual slices, missed-model comparisons, and disagreement diagnostics are post-test analyses; no model is changed or fitted here.",
                              "The best tested candidate is an optimistic hindsight reference within a bounded roster, not evidence of global optimality.",
                              "Three seeds reuse each dataset's official test observations. They do not create three independent datasets.",
                              "Paired bootstrap intervals are conditional on fitted models and observed test rows; they do not include training-set, subject, geographic, or temporal uncertainty.",
                              "No statistical superiority or equivalence test is performed against a published headline accuracy or RMSE.",
                              "Error analysis has many descriptive comparisons. Only six predeclared primary v0.12-v0.11 accuracy McNemar p-values receive the stated Holm adjustment."]}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    figures = [] if args.no_figures else make_figures(out, classification, regression, plots)
    result["figures"] = [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in figures]
    result["input_sha256"] = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): file_sha(path) for path in sorted(set(paths))}
    (out / "error_analysis.json").write_text(json.dumps(native(result), indent=2, allow_nan=False) + "\n", encoding="utf8")
    # Keep per-class counts easy to inspect without reading nested JSON.
    class_rows = []
    for dataset in classification:
        for version, version_result in dataset["versions"].items():
            for policy, policy_result in version_result["policies"].items():
                for item in policy_result.get("per_class", []):
                    class_rows.append({"dataset": dataset["dataset"], "version": version, "policy": policy,
                                       "selected": policy_result["candidate"], **item})
    pd.DataFrame(class_rows).to_csv(out / "per_class_counts.csv", index=False)
    warning_rows = []
    for record in warning_audit["runs"]:
        for candidate, count in record["warning_count_by_candidate"].items():
            warning_rows.append({key: record[key] for key in ("dataset", "task", "version", "seed")} |
                                {"candidate": candidate, "captured_convergence_warning_count": count,
                                 "is_selected_candidate": candidate == record["selected_candidate"]})
    pd.DataFrame(warning_rows, columns=["dataset", "task", "version", "seed", "candidate",
                                      "captured_convergence_warning_count", "is_selected_candidate"]).to_csv(out / "training_warning_counts.csv", index=False)
    print(json.dumps(native({"status": result["status"], "counts": counts, "figures": result["figures"], "output": out / "error_analysis.json"}), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification-root", default=str(ROOT / "reports" / "v12_benchmark"))
    parser.add_argument("--regression-root", default=str(ROOT / "reports" / "v12_regression"))
    parser.add_argument("--classification-data", default=str(ROOT / "benchmark_data" / "v12"))
    parser.add_argument("--regression-data", default=str(ROOT / "benchmark_data" / "v12_regression"))
    parser.add_argument("--out", default=str(ROOT / "reports" / "v12_analysis"))
    parser.add_argument("--regression-published", default=str(ROOT / "reports" / "v12_analysis" / "sources" / "published_regression_sources_v12.json"))
    parser.add_argument("--allow-incomplete", action="store_true", help="Explicitly mark a progress analysis as incomplete")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--self-check", action="store_true", help="Check analysis arithmetic using synthetic arrays only")
    args = parser.parse_args()
    if args.self_check:
        np.testing.assert_allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])
        result = regression_residual_summary(np.zeros(10), np.r_[np.ones(9), 3.], 0., 1.)
        assert result["top10pct_rows_squared_error_share"] == .5
        assert result["bias_prediction_minus_truth"] == 1.2
        classification = class_summary(["1", "1", "2", "2"], ["1", "1", "1", "1"])
        assert classification["balanced_accuracy"] == .5 and classification["per_class"][1]["never_predicted"]
        print("Analysis arithmetic self-check passed; no benchmark files read.")
        return
    run(args)


if __name__ == "__main__":
    main()
