"""Declared objectives and comparable scores; margins are never probabilities."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as sm

CLASSIFICATION = {"accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "average_precision", "log_loss", "recall", "precision", "f2"}
REGRESSION = {"rmse", "mae", "r2"}
MINIMIZE = {"rmse", "mae", "log_loss"}


def resolve_metric(task, metric, y):
    aliases = {"balanced": "balanced_accuracy", "f1": "f1_macro", "auc": "roc_auc", "sensitivity": "recall"}
    metric = aliases.get(metric, metric)
    if metric == "auto":
        if task == "regression":
            return "rmse"
        counts = np.unique(y, return_counts=True)[1]
        return "balanced_accuracy" if counts.max() / counts.min() >= 1.5 else "accuracy"
    if metric not in (CLASSIFICATION if task == "classification" else REGRESSION):
        raise ValueError(f"Metric {metric!r} does not match {task}.")
    if metric in {"recall", "precision", "f2", "average_precision"} and len(np.unique(y)) != 2:
        raise ValueError(f"{metric} requires two classes and a defined positive label.")
    return metric


def loss_from_score(score, metric):
    return float(score if metric in MINIMIZE else -score)


def score_predictions(y, predictions, metric, *, proba=None, decision=None, positive_index=1):
    y, predictions = np.asarray(y), np.asarray(predictions)
    if metric == "rmse":
        return float(np.sqrt(sm.mean_squared_error(y, predictions)))
    if metric == "mae":
        return float(sm.mean_absolute_error(y, predictions))
    if metric == "r2":
        return float(sm.r2_score(y, predictions))
    if metric == "accuracy":
        return float(sm.accuracy_score(y, predictions))
    if metric == "balanced_accuracy":
        return float(sm.balanced_accuracy_score(y, predictions))
    if metric == "f1_macro":
        return float(sm.f1_score(y, predictions, average="macro", zero_division=0))
    if metric in {"recall", "precision", "f2"}:
        yt, yp = y == positive_index, predictions == positive_index
        if metric == "f2":
            return float(sm.fbeta_score(yt, yp, beta=2, zero_division=0))
        return float((sm.recall_score if metric == "recall" else sm.precision_score)(yt, yp, zero_division=0))
    if metric == "log_loss":
        if proba is None:
            raise ValueError("Log loss requires actual predicted probabilities.")
        return float(sm.log_loss(y, proba, labels=np.arange(proba.shape[1])))
    if metric in {"roc_auc", "average_precision"}:
        if len(np.unique(y)) > 2:
            if proba is None:
                raise ValueError("Multiclass AUC requires probabilities.")
            return float(sm.roc_auc_score(y, proba, multi_class="ovr", average="macro"))
        if proba is not None:
            scores = np.asarray(proba)[:, positive_index]
        elif decision is not None:
            scores = np.asarray(decision)
            if scores.ndim == 2:
                scores = scores[:, positive_index]
            elif positive_index == 0:
                scores = -scores
        else:
            raise ValueError("This objective requires probabilities or decision scores.")
        function = sm.roc_auc_score if metric == "roc_auc" else sm.average_precision_score
        return float(function(y == positive_index, scores))
    raise ValueError(f"Unknown objective: {metric}")


def prediction_outputs(estimator, X, *, task, n_classes=None):
    pred = np.asarray(estimator.predict(X)).reshape(-1)
    if task == "regression" and not np.isfinite(pred.astype(float)).all():
        raise ValueError("Model produced non-finite predictions.")
    proba = decision = None
    if task == "classification":
        if hasattr(estimator, "predict_proba"):
            try:
                raw = np.asarray(estimator.predict_proba(X), dtype=float)
            except AttributeError:
                raw = None
            if raw is not None:
                classes = np.asarray(estimator.classes_, dtype=int)
                proba = np.zeros((len(pred), int(n_classes)))
                proba[:, classes] = raw
                if not np.isfinite(proba).all() or (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1, atol=1e-6):
                    raise ValueError("Model probabilities are invalid.")
        if proba is None and hasattr(estimator, "decision_function"):
            decision = np.asarray(estimator.decision_function(X))
            if not np.isfinite(decision).all():
                raise ValueError("Model decision scores are not finite.")
    return pred, proba, decision


def metric_report(y, predictions, task, *, proba=None, decision=None, positive_index=1, class_names=None):
    names = ["rmse", "mae", "r2"] if task == "regression" else ["accuracy", "balanced_accuracy", "f1_macro"]
    if task == "classification" and len(np.unique(y)) == 2:
        names += ["recall", "precision", "f2"]
        if proba is not None or decision is not None:
            names += ["roc_auc", "average_precision"]
    if proba is not None:
        names += ["log_loss"]
    result = {}
    for name in names:
        try:
            value = score_predictions(y, predictions, name, proba=proba, decision=decision, positive_index=positive_index)
            result[name] = value if np.isfinite(value) else None
        except ValueError:
            result[name] = None
    if task == "classification":
        labels = np.arange(len(class_names)) if class_names is not None else np.arange(proba.shape[1]) if proba is not None else np.unique(np.r_[y, predictions])
        names = [str(class_names[int(i)]) for i in labels] if class_names is not None else [str(i) for i in labels]
        result["labels"] = names
        result["confusion_matrix"] = sm.confusion_matrix(y, predictions, labels=labels).tolist()
        result["per_class"] = sm.classification_report(y, predictions, labels=labels, target_names=names, output_dict=True, zero_division=0)
    return result
