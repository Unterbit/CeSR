"""Portable fitted prediction objects. No search backend is needed for inference."""
from __future__ import annotations

import numpy as np


class EqualWeightEnsemble:
    def __init__(self, estimators, task, n_classes=None):
        self.estimators = list(estimators)
        self.task = task
        if task == "classification":
            self.classes_ = np.arange(n_classes)

    def predict(self, X):
        if self.task == "regression":
            return np.mean([m.predict(X) for m in self.estimators], axis=0)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_proba(self, X):
        if self.task != "classification":
            raise AttributeError("Regression models do not provide class probabilities.")
        probabilities = []
        for model in self.estimators:
            raw = np.asarray(model.predict_proba(X), dtype=float)
            aligned = np.zeros((len(raw), len(self.classes_)))
            aligned[:, np.asarray(model.classes_, dtype=int)] = raw
            probabilities.append(aligned)
        return np.mean(probabilities, axis=0)


class TrainedPipeline:
    def __init__(self, estimator, *, task, input_kind, feature_names, classes=None):
        self.estimator = estimator
        self.task = task
        self.input_kind = input_kind
        self.feature_names = list(feature_names or [])
        self.classes_ = None if classes is None else np.asarray(classes)

    def _prepare(self, X):
        if hasattr(X, "columns"):
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError("Missing required input columns: " + ", ".join(missing))
            X = X.loc[:, self.feature_names]
            if self.input_kind == "signal_window":
                X = X.to_numpy(dtype=float)
        else:
            X = np.asarray(X)
            if X.ndim != 2 or (self.feature_names and X.shape[1] != len(self.feature_names)):
                raise ValueError("Prediction input does not match the saved feature schema.")
            if self.input_kind == "tabular" and self.feature_names:
                import pandas as pd
                X = pd.DataFrame(X, columns=self.feature_names)
        return X

    def predict(self, X):
        pred = np.asarray(self.estimator.predict(self._prepare(X))).reshape(-1)
        if self.task == "classification":
            return self.classes_[pred.astype(int)]
        return pred

    def predict_proba(self, X):
        if self.task != "classification" or not hasattr(self.estimator, "predict_proba"):
            raise AttributeError("This selected pipeline does not expose class probabilities; use predict().")
        raw = np.asarray(self.estimator.predict_proba(self._prepare(X)), dtype=float)
        out = np.zeros((len(raw), len(self.classes_)))
        out[:, np.asarray(self.estimator.classes_, dtype=int)] = raw
        return out

    def decision_function(self, X):
        if not hasattr(self.estimator, "decision_function"):
            raise AttributeError("This selected model has no decision function.")
        return self.estimator.decision_function(self._prepare(X))
