"""Frozen convex ensembles selected using aligned training OOF predictions."""
from __future__ import annotations

import numpy as np
from .models import EqualWeightEnsemble


class WeightedEnsemble(EqualWeightEnsemble):
    def __init__(self, estimators, task, n_classes=None, weights=None):
        super().__init__(estimators, task, n_classes)
        values = np.asarray(weights if weights is not None else np.ones(len(self.estimators)), dtype=float)
        if (values.shape != (len(self.estimators),) or not np.isfinite(values).all() or
                (values < 0).any() or values.sum() <= 0):
            raise ValueError("Ensemble weights must be finite, nonnegative and match its members.")
        self.weights = values / values.sum()

    def predict(self, X):
        if self.task == "regression":
            return np.average([m.predict(X) for m in self.estimators], axis=0, weights=self.weights)
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_proba(self, X):
        if self.task != "classification":
            raise AttributeError("Regression models do not provide class probabilities.")
        aligned = []
        for model in self.estimators:
            probabilities = np.asarray(model.predict_proba(X), dtype=float)
            result = np.zeros((len(probabilities), len(self.classes_)))
            result[:, np.asarray(model.classes_, dtype=int)] = probabilities
            aligned.append(result)
        return np.average(aligned, axis=0, weights=self.weights)
