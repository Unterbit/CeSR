"""Thin adapters for actual published model families, with no substitutes.

These expose aeon's implementations to the two-dimensional CeSR window API.
Default architecture/training settings are recorded; reproducing a particular
paper's score additionally requires its exact recipe, data and random seeds.
Optional heavyweight libraries are imported only inside fit.
"""
from __future__ import annotations

import tempfile

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted


def _windows(model, X, *, fitting=False):
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Reference signal methods require finite, equal-length windows.")
    if fitting:
        model.n_features_in_ = values.shape[1]
    else:
        check_is_fitted(model, "estimator_")
        if values.shape[1] != model.n_features_in_:
            raise ValueError("Window length differs from training.")
    return values[:, None, :]


class ReferenceSignalRegressor(RegressorMixin, BaseEstimator):
    """FreshPRINCE or Time Series Forest, including their real transformations."""

    def __init__(self, method="freshprince", n_estimators=200,
                 freshprince_features="comprehensive", n_intervals="sqrt",
                 min_interval_length=3, random_state=42):
        self.method = method
        self.n_estimators = n_estimators
        self.freshprince_features = freshprince_features
        self.n_intervals = n_intervals
        self.min_interval_length = min_interval_length
        self.random_state = random_state

    def fit(self, X, y):
        windows = _windows(self, X, fitting=True)
        if self.method == "freshprince":
            from aeon.regression.feature_based import FreshPRINCERegressor
            estimator = FreshPRINCERegressor(
                n_estimators=self.n_estimators,
                default_fc_parameters=self.freshprince_features,
                n_jobs=1, random_state=self.random_state,
            )
        elif self.method == "tsf":
            from aeon.regression.interval_based import TimeSeriesForestRegressor
            estimator = TimeSeriesForestRegressor(
                n_estimators=self.n_estimators, n_intervals=self.n_intervals,
                min_interval_length=self.min_interval_length,
                n_jobs=1, random_state=self.random_state,
            )
        else:
            raise ValueError(f"Unknown reference regressor: {self.method}")
        self.estimator_ = estimator.fit(windows, np.asarray(y, dtype=float))
        self.backend_ = f"aeon.{type(estimator).__name__}"
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(_windows(self, X)), dtype=float)


class ReferenceSignalClassifier(ClassifierMixin, BaseEstimator):
    """Actual Hydra/MR-Hydra or optional TensorFlow ResNet/InceptionTime.

Hydra families retain their published internal ridge CV and are consequently
restricted to IID validation by the registry. Their fallback hard-label
probabilities are deliberately not advertised as native class probabilities.
"""

    def __init__(self, method="hydra", n_kernels=8, n_groups=64,
                 n_epochs=1500, n_classifiers=5, batch_size=64,
                 class_weight=None, random_state=42):
        self.method = method
        self.n_kernels = n_kernels
        self.n_groups = n_groups
        self.n_epochs = n_epochs
        self.n_classifiers = n_classifiers
        self.batch_size = batch_size
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        windows = _windows(self, X, fitting=True)
        labels = np.asarray(y)
        if self.method in {"hydra", "mr_hydra"}:
            from aeon.classification.convolution_based import (
                HydraClassifier, MultiRocketHydraClassifier,
            )
            cls = HydraClassifier if self.method == "hydra" else MultiRocketHydraClassifier
            estimator = cls(n_kernels=self.n_kernels, n_groups=self.n_groups,
                            class_weight=self.class_weight, n_jobs=1,
                            random_state=self.random_state)
            self.estimator_ = estimator.fit(windows, labels)
        elif self.method in {"resnet", "inceptiontime"}:
            from aeon.classification.deep_learning import (
                ResNetClassifier, InceptionTimeClassifier,
            )
            options = dict(n_epochs=self.n_epochs, batch_size=self.batch_size,
                           random_state=self.random_state, verbose=False,
                           save_best_model=False, save_last_model=False,
                           save_init_model=False)
            if self.method == "inceptiontime":
                options["n_classifiers"] = self.n_classifiers
            cls = ResNetClassifier if self.method == "resnet" else InceptionTimeClassifier
            # Backend checkpoint files, if any, stay in this fit's private area.
            with tempfile.TemporaryDirectory(prefix="cesr-deep-fit-") as folder:
                estimator = cls(file_path=folder + "/", **options)
                self.estimator_ = estimator.fit(windows, labels)
        else:
            raise ValueError(f"Unknown reference classifier: {self.method}")
        self.classes_ = np.asarray(self.estimator_.classes_)
        self.backend_ = f"aeon.{type(self.estimator_).__name__}"
        return self

    def predict(self, X):
        return np.asarray(self.estimator_.predict(_windows(self, X)))

    @available_if(lambda self: self.method in {"resnet", "inceptiontime"})
    def predict_proba(self, X):
        return np.asarray(self.estimator_.predict_proba(_windows(self, X)), dtype=float)
