"""Data-aware pipeline priorities with optional case-based meta-learning.

Cold starts use declared, inspectable heuristics. Once explicit local training-CV
history exists, nearby *other* datasets contribute empirical pipeline rankings.
This is not a pretrained universal router, and it never reads publication/test
scores. All compatible candidates retain a score; the scheduler owns budgets.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import PipelineSpec, TaskSpec


_META_FIELDS = ("n_rows", "n_features", "numeric_fraction", "missing_fraction",
                "feature_sample_ratio", "n_classes", "class_imbalance",
                "mean_lag1_correlation", "spectral_peak_ratio", "constant_feature_fraction")
_LOG_FIELDS = {"n_rows", "n_features", "feature_sample_ratio", "n_classes", "class_imbalance"}
_IDENTITY_FIELDS = ("fingerprint", "dataset_id", "source_group")


def _safe_profile(profile):
    result = {k: profile.get(k) for k in (*_META_FIELDS, *_IDENTITY_FIELDS, "task", "input_kind")}
    for key, value in list(result.items()):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if value is not None and not isinstance(value, (str, bool, int, float)):
            raise ValueError(f"History metadata {key!r} must be a JSON scalar.")
        result[key] = value
    if not isinstance(result.get("fingerprint"), str) or not result["fingerprint"]:
        raise ValueError("Training history requires a dataset fingerprint.")
    return result


def _metric(task):
    return task.metric if isinstance(task, TaskSpec) else task.get("metric", "auto")


def _validate_record(record):
    if not isinstance(record, dict) or record.get("schema_version") != 1:
        raise ValueError("Unsupported routing history schema.")
    if record.get("evidence") != "training_cv":
        raise ValueError("Routing history accepts training cross-validation only, never test results.")
    if record.get("task") not in {"classification", "regression"}:
        raise ValueError("History task must be classification or regression.")
    if record.get("input_kind") not in {"tabular", "signal_window"}:
        raise ValueError("History must declare a supported input kind.")
    if not isinstance(record.get("metric"), str) or record["metric"] == "auto":
        raise ValueError("History requires the actual objective, not auto.")
    _safe_profile(record.get("profile", {}))
    if not isinstance(record.get("results"), list) or not record["results"]:
        raise ValueError("History requires at least one completed validation result.")
    for row in record["results"]:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("History results need pipeline IDs.")
        if not isinstance(row.get("loss"), (int, float)) or not math.isfinite(row["loss"]):
            raise ValueError("Validation losses must be finite.")
        if any(str(k).casefold().startswith("test") for k in row):
            raise ValueError("Test fields cannot enter routing history.")
    json.dumps(record, allow_nan=False)
    return record


class HistoryStore:
    """Append-only local validation metadata; raw training rows are not stored."""

    def __init__(self, path):
        self.path = Path(path)
        self.warnings: list[str] = []

    def append(self, record):
        _validate_record(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            # One write preserves append order for normal local filesystem runs.
            written = os.write(descriptor, payload)
            if written != len(payload):
                raise OSError("A routing-history record could not be fully written.")
        finally:
            os.close(descriptor)
        return record

    add = append

    def record_run(self, profile, task, results, *, dataset_id=None, source_group=None):
        """Persist supplied completed *full-CV* candidate results.

        Callers must invoke this after full validation, not with screening scores
        or held-out test outcomes. Explicit partial/screening states are rejected.
        Loss is a lower-is-better objective, allowing common routing semantics.
        """
        metadata = _safe_profile(profile)
        if dataset_id is not None:
            metadata["dataset_id"] = str(dataset_id)
        if source_group is not None:
            metadata["source_group"] = str(source_group)
        task_data = task.to_dict() if isinstance(task, TaskSpec) else dict(task)
        selected = {}
        for row in results:
            if any(str(k).casefold().startswith("test") for k in row):
                raise ValueError("Do not pass test results into routing history.")
            evidence = str(row.get("evidence", "training_cv")).casefold()
            if evidence not in {"training_cv", "selection_cv", "full_cv"}:
                raise ValueError("Only training CV evidence may be transferred between tasks.")
            stage = str(row.get("stage", "full_cv")).casefold()
            if stage in {"screen", "screening", "probe", "partial", "holdout", "test"}:
                raise ValueError("Screening and holdout results must not be recorded as full validation.")
            status = str(row.get("status", row.get("state", "COMPLETE"))).upper()
            if status not in {"COMPLETE", "COMPLETED", "OK", "SUCCESS"}:
                continue
            identifier = row.get("id", row.get("pipeline_id"))
            loss = row.get("loss", row.get("mean_loss"))
            if not isinstance(identifier, str) or loss is None or not math.isfinite(float(loss)):
                continue
            value = {"id": identifier, "family": str(row.get("family", "")),
                     "representation": str(row.get("representation", "")), "loss": float(loss),
                     "elapsed_s": max(0.0, float(row.get("elapsed_s", row.get("fit_s", 0.0))))}
            if not math.isfinite(value["elapsed_s"]):
                value["elapsed_s"] = 0.0
            if identifier not in selected or value["loss"] < selected[identifier]["loss"]:
                selected[identifier] = value
        if not selected:
            return None
        record = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                  "evidence": "training_cv", "task": task_data["task"],
                  "input_kind": task_data["input_kind"], "metric": task_data["metric"],
                  "split": task_data.get("split", "iid"), "profile": metadata,
                  "results": list(selected.values())}
        return self.append(record)

    def records(self):
        self.warnings = []
        if not self.path.exists():
            return []
        if self.path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError("Routing history exceeds 64 MiB; archive older records before loading.")
        parsed = []
        with self.path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = _validate_record(json.loads(line))
                    parsed.append(record)
                except (ValueError, TypeError, KeyError) as exc:
                    self.warnings.append(f"Ignored invalid routing-history line {number}: {exc}")
        return parsed

    def query(self, profile, task, *, exclude_dataset_ids=(), exclude_source_groups=()):
        query = _safe_profile(profile)
        task_data = task.to_dict() if isinstance(task, TaskSpec) else dict(task)
        excluded_ids = set(map(str, exclude_dataset_ids))
        excluded_sources = set(map(str, exclude_source_groups))
        if query.get("dataset_id"):
            excluded_ids.add(str(query["dataset_id"]))
        if query.get("source_group"):
            excluded_sources.add(str(query["source_group"]))
        # One record per other fingerprint prevents repeated reruns counting as
        # many independent datasets. The most recent valid record is retained.
        by_fingerprint = {}
        for record in self.records():
            observed = record["profile"]
            if observed["fingerprint"] == query["fingerprint"]:
                continue
            if str(observed.get("dataset_id")) in excluded_ids or str(observed.get("source_group")) in excluded_sources:
                continue
            if any(record.get(k) != task_data.get(k) for k in ("task", "input_kind", "metric")):
                continue
            if record.get("split", "iid") != task_data.get("split", "iid"):
                continue
            by_fingerprint[observed["fingerprint"]] = record
        return list(by_fingerprint.values())


def _distance(a, b):
    terms = []
    for key in _META_FIELDS:
        va, vb = a.get(key), b.get(key)
        if va is None or vb is None:
            continue
        va, vb = float(va), float(vb)
        if not math.isfinite(va) or not math.isfinite(vb):
            continue
        if key in _LOG_FIELDS:
            va, vb = math.log1p(max(0.0, va)), math.log1p(max(0.0, vb))
        terms.append((va - vb) ** 2)
    return math.sqrt(sum(terms) / len(terms)) if terms else float("inf")


def _history_evidence(profile, records, distance_fn=_distance):
    pipeline_totals, family_totals = defaultdict(list), defaultdict(list)
    distances = [(distance_fn(profile, row["profile"]), row) for row in records]
    neighbors = sorted((pair for pair in distances if math.isfinite(pair[0])), key=lambda pair: pair[0])[:8]
    for distance, record in neighbors:
        if not math.isfinite(distance):
            continue
        by_id = {}
        for row in record["results"]:
            if row["id"] not in by_id or row["loss"] < by_id[row["id"]]["loss"]:
                by_id[row["id"]] = row
        rows = sorted(by_id.values(), key=lambda item: (item["loss"], item["id"]))
        if len(rows) < 2:
            continue
        losses = [row["loss"] for row in rows]
        weight = 1.0 / (1.0 + distance)
        for row in rows:
            better = sum(value < row["loss"] for value in losses)
            equal = sum(value == row["loss"] for value in losses)
            # Ties receive their midrank; scores remain dimensionless across
            # different target scales within one common objective type.
            quality = 1.0 - (better + (equal - 1) / 2) / (len(rows) - 1)
            pipeline_totals[row["id"]].append((quality, weight))
        families = defaultdict(list)
        for row in rows:
            families[row.get("family", "")].append(row)
        # Each dataset contributes at most one observation to each family.
        for family, items in families.items():
            best = min(item["loss"] for item in items)
            better = sum(value < best for value in losses)
            equal = sum(value == best for value in losses)
            quality = 1.0 - (better + (equal - 1) / 2) / (len(rows) - 1)
            if family:
                family_totals[family].append((quality, weight))
    def average(values):
        return {key: (sum(q * w for q, w in vals) / sum(w for _, w in vals), len(vals))
                for key, vals in values.items()}
    return average(pipeline_totals), average(family_totals), len(neighbors)


def _source_scaled_distance(records):
    """Robust scaling fitted only on frozen source profiles, never current test data."""
    transforms = {}
    def value(key, val):
        if val is None:
            return None
        try:
            val = float(val)
        except (ValueError, TypeError):
            return None
        if not math.isfinite(val):
            return None
        return math.log1p(max(0.0, val)) if key in _LOG_FIELDS else val
    for key in _META_FIELDS:
        values = [v for r in records if (v := value(key, r['profile'].get(key))) is not None]
        if values:
            q25, q75 = np.percentile(values, [25,75])
            transforms[key] = max(float(q75-q25), 1.0 if key in _LOG_FIELDS else .1)
    def distance(a, b):
        terms = []
        missing = 0
        for key, scale in transforms.items():
            av, bv = value(key,a.get(key)), value(key,b.get(key))
            if av is None or bv is None:
                if (av is None) != (bv is None):
                    missing += 1
                continue
            terms.append(min(10.0,abs(av-bv)/scale)**2)
        if len(terms) < 3:
            return float('inf')
        return math.sqrt(sum(terms)/len(terms)) + .25*missing/max(1,len(transforms))
    return distance


def _heuristic(spec, profile, task):
    n = int(profile.get("n_rows", 0))
    d = int(profile.get("n_features", 0))
    family = spec.family.casefold()
    representation = spec.representation.casefold()
    score = 1.0 - .1 * math.log1p(max(spec.cost, 0))
    reasons = []
    if family in {"dummy", "baseline", "mean", "prior"}:
        return .05, ["Reference baseline measures whether modelling adds value."]
    if family in {"extra_trees", "hist_gradient_boosting", "random_forest", "gradient_boosting"}:
        score += .35
        reasons.append("Broad nonlinear baseline.")
    if family in {"logistic", "ridge", "elastic_net", "bayesian_ridge", "linear_svm", "linear_svc", "linear_svr"}:
        score += .28
        reasons.append("Inexpensive regularized baseline.")
    if family == "decision_tree":
        score += .12
        reasons.append("Tests compact threshold rules; depth and pruning are tunable.")
    if family == "adaboost":
        score += .18
        reasons.append("Tests a complementary ensemble of shallow decision trees.")
    if family == "random_features":
        score += .18
        reasons.append("Tests nonlinear kernel-like effects with a bounded random-feature map.")
    if family == "spline_ridge":
        score += .22 if d <= 24 else .05
        reasons.append("Tests smooth additive effects while regularizing the fitted coefficients.")
    if family == "pls":
        score += .28 if d > max(12, n // 3) else .12
        reasons.append("Tests a supervised low-dimensional projection for correlated predictors.")
    if family == "qda":
        score += .12 if n > 5 * max(d, 1) else -.12
        reasons.append("Tests regularized class-specific covariance shapes; enough examples per feature matter.")
    if n < 100:
        if family in {"logistic", "ridge", "elastic_net", "svm", "svc", "svr", "knn", "lda", "bayesian_ridge"}:
            score += .25
            reasons.append("Regularization or local similarity is worth testing with few labels.")
        if family in {"mlp", "neural", "eql"}:
            score -= .35
            reasons.append("Small-sample neural search receives a lower initial priority.")
    if d > max(40, n // 2) and family in {"logistic", "ridge", "elastic_net", "linear_svm", "linear_svc"}:
        score += .2
        reasons.append("Many features relative to examples favor testing regularized models.")
    if task.input_kind == "signal_window":
        if representation in {"raw", "identity", "autocorr", "stats"}:
            score += .20
            reasons.append("Keeps inexpensive, complementary views of the signal.")
        if representation in {"fft", "spectrum", "welch", "raw_fft", "timefreq", "wavelet"} and float(profile.get("spectral_peak_ratio") or 0) > .12:
            score += .25
            reasons.append("Training windows contain concentrated frequency energy.")
        if representation in {"autocorr", "diff", "difference"} and abs(float(profile.get("mean_lag1_correlation") or 0)) > .35:
            score += .25
            reasons.append("Training samples show substantial lag structure.")
        if any(key in family for key in ("rocket", "hydra", "drcif", "weasel", "shapelet", "dtw", "rotation")):
            score += .45
            reasons.append("Specialized signal family provides a complementary modelling hypothesis.")
    if task.prefer_equation and any(key in family for key in ("symbolic", "pysr", "eql", "equation", "polynomial", "sparse")):
        score += .75
        reasons.append("The task requests an understandable mathematical relationship.")
    if task.max_latency_ms and spec.cost > 3:
        score -= .15
        reasons.append("Prediction-cost preference reduces initial priority; measured latency still decides feasibility.")
    if not reasons:
        reasons = ["Compatible alternative retained for exploration."]
    return score, reasons


def rank_pipelines(specs: list[PipelineSpec], profile: dict, task: TaskSpec, *,
                   history_path=None, seed=42, exploration_fraction=.2, experience_records=None) -> list[dict]:
    """Rank every compatible template; never declare a winner before fitting."""
    if not 0 <= exploration_fraction <= 1:
        raise ValueError("Exploration fraction must be between zero and one.")
    records, warnings = [], []
    if history_path:
        history = HistoryStore(history_path)
        records = history.query(profile, task)
        warnings = history.warnings
    if experience_records is not None:
        if history_path:
            raise ValueError("Legacy history and SQLite experience cannot be combined.")
        records = experience_records
        distance_fn = _source_scaled_distance(records)
    else:
        distance_fn = _distance
    individual, families, neighbor_count = _history_evidence(profile, records, distance_fn)
    result = []
    for spec in specs:
        if spec.task != task.task or spec.input_kind != task.input_kind:
            continue
        prior, reasons = _heuristic(spec, profile, task)
        source, evidence_count = "heuristic_cold_start", 0
        history_score = None
        if spec.id in individual:
            history_score, evidence_count = individual[spec.id]
            source = "other_dataset_pipeline_history"
        elif spec.family in families:
            history_score, evidence_count = families[spec.family]
            source = "other_dataset_family_history"
        score = prior
        if history_score is not None:
            # Limited transfer: history is an empirical priority, not a hard
            # exclusion. Few neighboring datasets receive strong shrinkage.
            strength = min(.65, evidence_count / (evidence_count + 3.0))
            score = (1 - strength) * prior + strength * (2.0 * history_score)
            reasons.append(f"Training-CV experience from {evidence_count} other dataset(s); same-task/source results excluded.")
        # Stable stochastic priorities help the scheduler pick diverse reserve
        # candidates without changing the measured or history-derived score.
        digest = hashlib.sha256(f"{seed}:{spec.id}".encode()).digest()
        exploration_key = int.from_bytes(digest[:8], "big") / (2 ** 64)
        result.append({"id": spec.id, "score": float(score), "prior_score": float(prior),
                       "history_score": history_score, "reasons": reasons, "source": source,
                       "history_datasets": evidence_count, "compatible_history_datasets": neighbor_count,
                       "family": spec.family, "representation": spec.representation,
                       "cost": spec.cost, "exploration_key": exploration_key,
                       "exploration_fraction": float(exploration_fraction),
                       "history_warnings": warnings})
    return sorted(result, key=lambda row: (-row["score"], row["cost"], row["id"]))


def evaluate_history_router(history_path, *, top_k=5):
    """Leave-whole-source-out retrospective audit on observed history entries.

    This estimates shortlist retention among logged candidates only. It is not
    a blind prediction benchmark, and cannot measure untried pipeline quality.
    """
    store = HistoryStore(history_path)
    records = store.records()
    seen = {}
    for row in records:
        seen[row["profile"]["fingerprint"]] = row
    audits = []
    for row in seen.values():
        task = TaskSpec(task=row["task"], input_kind=row["input_kind"], metric=row["metric"], split=row.get("split", "iid"))
        candidates = [PipelineSpec(id=item["id"], name=item["id"], task=task.task,
                                   input_kind=task.input_kind, representation=item.get("representation", "raw"),
                                   family=item.get("family", "unknown")) for item in row["results"]]
        ranking = rank_pipelines(candidates, row["profile"], task, history_path=history_path)
        selected = {item["id"] for item in ranking[:max(1, int(top_k))]}
        best_loss = min(item["loss"] for item in row["results"])
        winners = {item["id"] for item in row["results"] if item["loss"] == best_loss}
        transferred = max((item["history_datasets"] for item in ranking), default=0)
        audits.append({"fingerprint": row["profile"]["fingerprint"], "source_group": row["profile"].get("source_group"),
                       "best_observed_retained": bool(selected & winners), "history_datasets": transferred,
                       "shortlist_size": len(selected), "logged_candidates": len(candidates)})
    return {"scope": "retrospective_leave_dataset_and_source_out_training_cv_history",
            "top_k": int(top_k), "datasets": audits,
            "retention_rate": float(np.mean([item["best_observed_retained"] for item in audits])) if audits else None,
            "warnings": store.warnings,
            "limitations": "Only previously logged candidates are evaluated; candidate exposure and training CV are selection-biased. No public-test accuracy is inferred."}
