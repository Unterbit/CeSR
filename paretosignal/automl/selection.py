"""Transparent preferences over completed TRAIN-CV candidates.

Latency and saved estimator bytes are measured quantities. They are not
mathematical complexity, interpretability, training cost, or deployment promises.
This module never sees test labels and never changes candidate predictions.
"""
from __future__ import annotations

import math

from .metrics import MINIMIZE, CLASSIFICATION, REGRESSION


def guardrail_definition(metric, best_score, fraction):
    """Return an exact, metric-specific permitted degradation in loss units."""
    if metric not in CLASSIFICATION | REGRESSION:
        raise ValueError("A supported resolved metric is required for a guardrail.")
    if not math.isfinite(float(best_score)) or not math.isfinite(float(fraction)) or not 0 <= float(fraction) <= 1:
        raise ValueError("The guardrail and best CV score must be finite, with a guardrail between zero and one.")
    relative = metric in MINIMIZE
    if relative:
        # RMSE, MAE and log loss are nonnegative. A perfect score permits no
        # degradation: do not create an arbitrary epsilon allowance at zero.
        band = max(0.0, float(best_score)) * float(fraction)
        kind, unit = "relative_loss_increase", "relative_percent"
    else:
        band = float(fraction)
        kind = "absolute_score_drop"
        unit = "r2_points" if metric == "r2" else "percentage_points"
    return {"value": float(fraction), "kind": kind, "display_unit": unit,
            "absolute_loss_allowance": band,
            "best_cv_score": float(best_score),
            "score_limit": float(best_score) + band if relative else float(best_score) - band,
            "direction": "at_most" if relative else "at_least"}


def normalized_weights(weights):
    if not isinstance(weights, dict) or set(weights) != {"accuracy", "latency", "size"}:
        raise ValueError("Weights must define accuracy, latency, and size.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
           not math.isfinite(value) or not 0 <= value <= 100 for value in weights.values()):
        raise ValueError("Objective weights must be finite numbers from zero to 100.")
    total = sum(float(weights[key]) for key in ("accuracy", "latency", "size"))
    if total <= 0 or not math.isfinite(total):
        raise ValueError("At least one finite objective weight must be positive.")
    return {key: float(weights[key]) / total for key in ("accuracy", "latency", "size")}


def _cost(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value < 0 or (positive and value == 0):
        return None
    return float(value)


def _ratio(best, value):
    if best is None or value is None:
        return None
    if value == 0:
        return 1.0
    return min(1.0, max(0.0, best / value))


def candidate_preferences(candidates, *, metric, weights, guardrail):
    """Describe a finite completed pool, including its measured Pareto front.

Accuracy utility falls from one at the best CV score to zero at the permitted
guardrail. Cost utility is fastest/candidate and smallest/candidate, among
guardrail-eligible candidates. These definitions remain in the exported report.
Only a candidate with all positively weighted measurements can be recommended.
"""
    if not candidates:
        raise ValueError("No completed eligible candidates are available.")
    effective = normalized_weights(weights)
    best = min(candidates, key=lambda item: item["row"]["loss"])
    best_loss = float(best["row"]["loss"])
    boundary = guardrail_definition(metric, best["row"]["score"], guardrail)
    band = boundary["absolute_loss_allowance"]
    limit = best_loss + band
    if band:
        limit = math.nextafter(limit, math.inf)
    rows = []
    for index, item in enumerate(candidates):
        row = item["row"]
        loss = float(row["loss"])
        latency = _cost(row.get("latency_ms_per_row"))
        size = _cost(row.get("model_bytes"), positive=True)
        within = loss <= limit
        measurement_ok = (not effective["latency"] or latency is not None) and (not effective["size"] or size is not None)
        rows.append({"index": index, "trial": row.get("trial"), "pipeline_id": row["pipeline_id"],
                     "name": row.get("name", row["pipeline_id"]), "score": float(row["score"]),
                     "loss": loss, "cv_loss_gap": max(0.0, loss - best_loss),
                     "latency_ms_per_row": latency, "model_bytes": size,
                     "within_accuracy_guardrail": within,
                     "preference_eligible": bool(within and measurement_ok),
                     "pareto_optimal": None, "preference_score": None,
                     "preference_components": {}, "selected": False})
    eligible = [row for row in rows if row["preference_eligible"]]
    latencies = [row["latency_ms_per_row"] for row in eligible if row["latency_ms_per_row"] is not None]
    sizes = [row["model_bytes"] for row in eligible if row["model_bytes"] is not None]
    fastest, smallest = min(latencies, default=None), min(sizes, default=None)
    for row in rows:
        gap = row["cv_loss_gap"]
        accuracy = max(0.0, 1 - gap / band) if band > 0 else float(gap == 0)
        components = {"accuracy": accuracy, "latency": _ratio(fastest, row["latency_ms_per_row"]),
                      "size": _ratio(smallest, row["model_bytes"])}
        row["preference_components"] = components
        if row["preference_eligible"]:
            row["preference_score"] = sum(effective[key] * (components[key] or 0.0) for key in effective)
        if row["latency_ms_per_row"] is not None and row["model_bytes"] is not None:
            vector = (row["loss"], row["latency_ms_per_row"], row["model_bytes"])
            row["pareto_optimal"] = not any(
                other["latency_ms_per_row"] is not None and other["model_bytes"] is not None and
                all(a <= b for a, b in zip((other["loss"], other["latency_ms_per_row"], other["model_bytes"]), vector)) and
                any(a < b for a, b in zip((other["loss"], other["latency_ms_per_row"], other["model_bytes"]), vector))
                for other in rows if other is not row)
    ranked = sorted(eligible, key=lambda row: (-row["preference_score"], row["loss"],
                    row["model_bytes"] if row["model_bytes"] is not None else math.inf,
                    row["latency_ms_per_row"] if row["latency_ms_per_row"] is not None else math.inf,
                    row["pipeline_id"], row["trial"] if row["trial"] is not None else -1))
    for rank, row in enumerate(ranked, 1):
        row["preference_rank"] = rank
    return {"weights_requested": dict(weights), "weights_normalized": effective,
            "guardrail": boundary, "best_cv_score": float(best["row"]["score"]),
            "best_cv_pipeline_id": best["row"]["pipeline_id"],
            "pareto_objectives": ["cv_loss", "latency_ms_per_row", "model_bytes"],
            "pareto_scope": "All completed resource-feasible candidates with measured latency and model size; TRAIN-CV only.",
            "utility_definitions": {
                "accuracy": "1 minus CV-loss degradation divided by the allowed guardrail, clipped to [0,1]; exact best is 1 when allowance is zero.",
                "latency": "Fastest measured eligible latency divided by this candidate's measured latency.",
                "size": "Smallest measured eligible saved-estimator size divided by this candidate's size.",
                "total": "Sum of normalized slider weights times these components, among candidates inside the accuracy guardrail.",
            },
            "measurement_note": "Latency is measured on this host; model bytes are a compactness proxy, not mathematical complexity or interpretability.",
            "candidates": rows, "ranked_indices": [row["index"] for row in ranked],
            "test_data_used": False}


def annotate_selection(candidates, details, chosen):
    """Publish exactly the finite-pool evidence used for the delivered choice."""
    for item, row in zip(candidates, details["candidates"]):
        row["selected"] = item is chosen
        for key in ("within_accuracy_guardrail", "preference_eligible", "pareto_optimal",
                    "preference_score", "preference_components", "preference_rank", "selected"):
            item["row"][key] = row.get(key)
    chosen_row = next(row for item, row in zip(candidates, details["candidates"]) if item is chosen)
    details.update(selected_trial=chosen_row["trial"], selected_pipeline_id=chosen_row["pipeline_id"],
                   selected_cv_loss_gap=chosen_row["cv_loss_gap"], selected_preference_score=chosen_row["preference_score"],
                   selected_within_guardrail=chosen_row["within_accuracy_guardrail"],
                   selected_is_cv_best=chosen_row["cv_loss_gap"] == 0,
                   eligible_candidate_count=len(candidates), full_fidelity_only=True)
    details.pop("ranked_indices", None)
    for row in details["candidates"]:
        row.pop("index", None)
    return details
