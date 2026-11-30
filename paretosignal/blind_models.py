"""Predeclared, bounded candidate families for the blind CeSR selector.

Candidate definitions never inspect a dataset name, test labels, or a published
score. Every learned transform belongs to a cloneable, fold-local estimator.
ROCKET margins and ensemble vote fractions are not claimed to be probabilities.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
    RandomForestRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LogisticRegression, Ridge, RidgeClassifier, RidgeClassifierCV, RidgeCV,
    ElasticNet, HuberRegressor,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC, SVR

from .features import FeatureView


def _signal_matrix(X, expected=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("Signal estimators require finite fixed-length 2D windows")
    if expected is not None and X.shape[1] != expected:
        raise ValueError("Wrong input dimensions")
    return X


class SignalView(TransformerMixin, BaseEstimator):
    """Per-window normalization/difference or the existing signal feature views."""
    def __init__(self, view="raw"):
        self.view = view

    def fit(self, X, y=None):
        X = _signal_matrix(X)
        self.n_features_in_ = X.shape[1]
        if self.view == "diff" and self.n_features_in_ < 2:
            raise ValueError("First differences require at least two samples")
        if self.view not in ("znorm", "diff"):
            self.view_ = FeatureView(self.view).fit(X, y)
        return self

    def transform(self, X):
        X = _signal_matrix(X, self.n_features_in_)
        if self.view == "znorm":
            return (X - X.mean(axis=1, keepdims=True)) / np.maximum(X.std(axis=1, keepdims=True), 1e-12)
        if self.view == "diff":
            return np.diff(X, axis=1)
        return self.view_.transform(X)


class BoundedPolynomialFeatures(TransformerMixin, BaseEstimator):
    """Keep polynomial search feasible; fail explicitly above the stated cap."""
    def __init__(self, degree=2):
        self.degree = degree

    def fit(self, X, y=None):
        X = np.asarray(X)
        limit = 20 if self.degree == 2 else 10
        if X.ndim != 2 or X.shape[1] > limit:
            raise ValueError(f"Degree-{self.degree} polynomial candidate supports at most {limit} predictors")
        self.transformer_ = PolynomialFeatures(degree=self.degree, include_bias=False).fit(X)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return self.transformer_.transform(X)


class MiniRocketClassifier(ClassifierMixin, BaseEstimator):
    """MiniROCKET + train-only feature scaling + RidgeClassifierCV.

    A genuine decision margin is exposed; no softmax or one-hot output is
    presented as a calibrated probability. Legacy v0.11 artifacts remain
    predictable through their saved sktime RocketClassifier.
    """
    def __init__(self, num_kernels=10000, random_state=42):
        self.num_kernels = num_kernels
        self.random_state = random_state

    def _make_transformer(self):
        from sktime.transformations.panel.rocket import MiniRocket
        return MiniRocket(num_kernels=self.num_kernels, n_jobs=1, random_state=self.random_state)

    def fit(self, X, y):
        X = _signal_matrix(X)
        self.n_features_in_ = X.shape[1]
        self.transformer_ = self._make_transformer()
        features = self.transformer_.fit_transform(X[:, None, :])
        self.model_ = Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("ridge", RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))),
        ]).fit(features, y)
        self.classes_ = self.model_.classes_
        return self

    def _transform(self, X):
        X = _signal_matrix(X, self.n_features_in_)
        return self.transformer_.transform(X[:, None, :])

    def predict(self, X):
        if not hasattr(self, "transformer_"):
            X = _signal_matrix(X, self.n_features_in_)
            return self.model_.predict(X[:, None, :])
        return self.model_.predict(self._transform(X))

    def decision_function(self, X):
        if not hasattr(self, "transformer_"):
            raise AttributeError("Legacy ROCKET artifact does not expose a decision margin")
        return self.model_.decision_function(self._transform(X))


class MultiRocketClassifier(MiniRocketClassifier):
    """MultiROCKET pooling over original/differenced signals + ridge classifier."""
    def __init__(self, num_kernels=6250, random_state=42):
        self.num_kernels = num_kernels
        self.random_state = random_state

    def _make_transformer(self):
        from sktime.transformations.panel.rocket import MultiRocket
        return MultiRocket(num_kernels=self.num_kernels, n_jobs=1, random_state=self.random_state)


class MiniRocketRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, num_kernels=10000, random_state=42):
        self.num_kernels = num_kernels
        self.random_state = random_state

    def fit(self, X, y):
        from sktime.transformations.panel.rocket import MiniRocket
        X = _signal_matrix(X)
        self.n_features_in_ = X.shape[1]
        self.transformer_ = MiniRocket(num_kernels=self.num_kernels, n_jobs=1, random_state=self.random_state)
        features = self.transformer_.fit_transform(X[:, None, :])
        self.model_ = Pipeline([
            ("scale", StandardScaler(with_mean=False)),
            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 10))),
        ]).fit(features, y)
        return self

    def predict(self, X):
        X = _signal_matrix(X, self.n_features_in_)
        return self.model_.predict(self.transformer_.transform(X[:, None, :]))


class DTWClassifier(ClassifierMixin, BaseEstimator):
    """Exact 1-neighbor DTW with a fixed fractional Sakoe-Chiba window."""
    def __init__(self, window=0.1, n_neighbors=1):
        self.window = window
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
        X = _signal_matrix(X)
        self.n_features_in_ = X.shape[1]
        self.model_ = KNeighborsTimeSeriesClassifier(
            n_neighbors=self.n_neighbors, distance="dtw",
            distance_params={"window": self.window}, n_jobs=1,
        ).fit(X[:, None, :], y)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        X = _signal_matrix(X, self.n_features_in_)
        return self.model_.predict(X[:, None, :])


class FixedVotingClassifier(ClassifierMixin, BaseEstimator):
    """Fixed equal-weight hard vote, with ties by sorted training-class order."""
    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y):
        names = [name for name, _ in self.estimators]
        if not names or len(set(names)) != len(names):
            raise ValueError("Voting members require nonempty unique names")
        self.classes_ = np.unique(y)
        self.n_features_in_ = np.asarray(X).shape[1]
        self.estimators_ = [(name, clone(model).fit(X, y)) for name, model in self.estimators]
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes_)), dtype=int)
        for _, estimator in self.estimators_:
            prediction = np.asarray(estimator.predict(X))
            if not np.isin(prediction, self.classes_).all():
                raise ValueError("Voting member predicted an unknown training class")
            for index, label in enumerate(self.classes_):
                votes[:, index] += prediction == label
        return self.classes_[votes.argmax(axis=1)]


def _pipeline(model, kind, view="raw", scale=True):
    if kind == "tabular":
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    else:
        steps = [("view", SignalView(view))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _classification_candidates(kind, seed, include_rocket):
    logistic = lambda C=1., balanced=False: LogisticRegression(
        C=C, max_iter=2000, class_weight="balanced" if balanced else None, random_state=seed)
    svm = lambda C=1., balanced=False, gamma="scale": SVC(
        C=C, gamma=gamma, kernel="rbf", class_weight="balanced" if balanced else None)
    extra = lambda leaf=2, trees=100: ExtraTreesClassifier(
        n_estimators=trees, min_samples_leaf=leaf, n_jobs=1, random_state=seed)
    forest = lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=1, random_state=seed)
    out = [("dummy_most_frequent", DummyClassifier(strategy="most_frequent"))]
    add = lambda name, model, view="raw", scale=True: out.append((name, _pipeline(model, kind, view, scale)))
    if kind == "tabular":
        # Preserve all four v0.11 names and their core configurations.
        add("tabular_logistic", logistic())
        add("tabular_svm", svm())
        add("tabular_extra_trees", extra())
        add("tabular_random_forest", forest())
        for C, suffix in ((0.1, "c01"), (10., "c10")):
            add("tabular_logistic_" + suffix, logistic(C))
        add("tabular_logistic_balanced", logistic(balanced=True))
        for C, suffix in ((0.1, "c01"), (10., "c10"), (100., "c100")):
            add("tabular_svm_" + suffix, svm(C))
        add("tabular_svm_c10_g001", svm(10., gamma=0.01))
        add("tabular_svm_c10_g1", svm(10., gamma=1.0))
        add("tabular_svm_balanced", svm(balanced=True))
        add("tabular_svm_balanced_c10", svm(10., balanced=True))
        add("tabular_extra_trees_leaf1", extra(1, 200))
        add("tabular_ridge_classifier", RidgeClassifier(alpha=1.))
        for leaves, l2 in ((7, 0.1), (15, 1.0), (31, 1.0)):
            add(f"tabular_histgb_leaf{leaves}", HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.08, max_leaf_nodes=leaves,
                min_samples_leaf=10, l2_regularization=l2, early_stopping=False, random_state=seed), scale=False)
        return out

    for view in ("raw", "stats", "fft", "wavelet", "autocorr", "timefreq"):
        add(f"{view}_logistic", logistic(), view)
        add(f"{view}_svm", svm(), view)
        if view == "raw":
            add("raw_extra_trees", extra(), view)
    for C, suffix in ((0.1, "c01"), (10., "c10"), (100., "c100")):
        add("raw_svm_" + suffix, svm(C))
    for view in ("znorm", "diff"):
        add(f"{view}_svm", svm(), view)
        add(f"{view}_svm_c10", svm(10.), view)
    for view in ("stats", "fft", "wavelet", "autocorr", "timefreq"):
        add(f"{view}_svm_c10", svm(10.), view)
    add("raw_fft_svm", svm(), "raw_fft")
    add("raw_fft_svm_c10", svm(10.), "raw_fft")
    add("raw_logistic_balanced", logistic(balanced=True))
    add("raw_svm_balanced", svm(balanced=True))
    add("raw_svm_balanced_c10", svm(10., balanced=True))
    add("raw_extra_trees_leaf1", extra(1, 200))
    add("stats_extra_trees", extra(1, 200), "stats", scale=False)
    # Raw Euclidean baselines intentionally have no across-series scaling.
    add("raw_euclidean_1nn", KNeighborsClassifier(n_neighbors=1, n_jobs=1), scale=False)
    add("raw_euclidean_3nn", KNeighborsClassifier(n_neighbors=3, n_jobs=1), scale=False)
    add("znorm_euclidean_1nn", KNeighborsClassifier(n_neighbors=1, n_jobs=1), "znorm", scale=False)
    out.append(("dtw_1nn_window01", DTWClassifier(window=0.1)))
    if include_rocket:
        out.append(("minirocket_ridge", MiniRocketClassifier(random_state=seed)))
        out.append(("multirocket_ridge", MultiRocketClassifier(random_state=seed)))
    return out


def _regression_candidates(kind, seed, include_rocket):
    prefix = "tabular" if kind == "tabular" else "raw"
    out = [("dummy_mean", DummyRegressor(strategy="mean"))]
    def add(name, model, view="raw", scale=True, target_scale=False):
        estimator = _pipeline(model, kind, view, scale)
        if target_scale:
            estimator = TransformedTargetRegressor(regressor=estimator, transformer=StandardScaler())
        out.append((name, estimator))
    for alpha, suffix in ((1e-4, "a0001"), (0.01, "a001"), (1., "a1"), (100., "a100")):
        add(f"{prefix}_ridge_{suffix}", Ridge(alpha=alpha))
    for alpha, suffix in ((0.001, "a0001"), (0.01, "a001")):
        add(f"{prefix}_elasticnet_{suffix}", ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=5000,
                                                       random_state=seed), target_scale=True)
    if kind == "tabular":
        for degree, alpha, suffix in ((2, 1e-6, "a1e6"), (2, 1., "a1"), (3, 0.001, "a001")):
            out.append((f"tabular_polynomial{degree}_{suffix}", Pipeline([
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()), ("polynomial", BoundedPolynomialFeatures(degree)),
                ("scale_polynomial", StandardScaler()), ("model", Ridge(alpha=alpha)),
            ])))
    for C in (1., 10., 100.):
        add(f"{prefix}_svr_c{int(C)}", SVR(C=C, epsilon=0.05, kernel="rbf"), target_scale=True)
    add(f"{prefix}_extra_trees", ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2,
                                                    n_jobs=1, random_state=seed), scale=False)
    add(f"{prefix}_extra_trees_leaf1", ExtraTreesRegressor(n_estimators=200, min_samples_leaf=1,
                                                          n_jobs=1, random_state=seed), scale=False)
    add(f"{prefix}_random_forest", RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                                                       n_jobs=1, random_state=seed), scale=False)
    for loss, leaves in (("squared_error", 15), ("squared_error", 31), ("absolute_error", 15)):
        add(f"{prefix}_histgb_{loss}_leaf{leaves}", HistGradientBoostingRegressor(
            loss=loss, max_iter=200, learning_rate=0.08, max_leaf_nodes=leaves,
            min_samples_leaf=10, l2_regularization=1.0, early_stopping=False,
            random_state=seed), scale=False)
    for k in (3, 7):
        add(f"{prefix}_knn{k}", KNeighborsRegressor(n_neighbors=k, weights="distance", n_jobs=1))
    add(f"{prefix}_huber", HuberRegressor(max_iter=1000), target_scale=True)
    if kind == "signal_window":
        for view in ("stats", "fft", "timefreq"):
            add(f"{view}_ridge_a1", Ridge(alpha=1.), view)
        for view in ("stats", "fft"):
            add(f"{view}_svr_c10", SVR(C=10., epsilon=0.05), view, target_scale=True)
        add("stats_extra_trees", ExtraTreesRegressor(n_estimators=100, min_samples_leaf=2,
                                                    n_jobs=1, random_state=seed), "stats", scale=False)
        if include_rocket:
            out.append(("minirocket_ridge_regressor", MiniRocketRegressor(random_state=seed)))
    return out


def candidates(kind, seed=42, include_rocket=True, task="classification"):
    if kind not in ("signal_window", "tabular"):
        raise ValueError("Input kind must be signal_window or tabular")
    if task == "classification":
        return _classification_candidates(kind, seed, include_rocket)
    if task == "regression":
        return _regression_candidates(kind, seed, include_rocket)
    raise ValueError("Candidate task must be classification or regression")
