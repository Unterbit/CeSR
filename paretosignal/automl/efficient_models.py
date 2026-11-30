"""Small sklearn-compatible estimators used by the dependency-free portfolio."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class AdaptivePLSRegressor(RegressorMixin, BaseEstimator):
    """PLS with component count bounded by the current training fold only.

All dimensions and any constant-target decision are learned inside fit. No
validation rows or labels are used to decide the feasible component count.
"""
    def __init__(self, n_components=4, max_iter=500, tol=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=float, y_numeric=True)
        self.n_features_in_ = X.shape[1]
        self.constant_ = float(np.mean(y)) if np.all(y == y[0]) else None
        self.n_components_ = min(max(1, int(self.n_components)), X.shape[1], max(1, X.shape[0] - 1))
        self.model_ = None
        if self.constant_ is None:
            self.model_ = PLSRegression(n_components=self.n_components_, scale=False,
                max_iter=self.max_iter, tol=self.tol).fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, "n_features_in_")
        X = check_array(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("PLS input width differs from training.")
        if self.model_ is None:
            return np.full(len(X), self.constant_)
        return np.asarray(self.model_.predict(X)).reshape(-1)
