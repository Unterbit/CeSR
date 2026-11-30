"""Compact, train-local time-series regression portfolio for CeSR v0.13.

The input contract is a finite matrix ``(cases, ordered samples)`` and a finite
one-dimensional numeric target.  These are extrinsic regressors, not forecasters.
All learned transformations are fitted by the estimator's own ``fit`` method.

The default portfolio performs **no internal cross-validation**.  The outer
selection engine is responsible for its common group/time-aware validation.
``ridge_cv=True`` explicitly enables the usual ROCKET-family RidgeCV on the
supplied training subset.  Its efficient leave-one-out objective conditions on
features/scaling fitted to that subset; it is not an independent estimate of the
complete pipeline's risk.  Do not enable it for grouped or chronological data.
Passing groups directly to an enabled convolution RidgeCV raises an error.

The convolution models use real ROCKET, MiniROCKET and MultiROCKET transforms,
not substitutes with similar names.  DrCIF and Rotation Forest are aeon models.
The catch24/summary Rotation Forest is a distinct pipeline, **not FreshPRINCE**.
Dependencies are imported on fit so a missing optional model is an explicit
candidate failure rather than a silently changed portfolio.

Primary references and exact configurations are recorded in
``reports/v13_development/strong_regression_sources.json``.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits


def _matrix(X, *, expected=None, min_length=2):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < min_length:
        raise ValueError(
            f"Expected nonempty 2D univariate windows with at least {min_length} samples"
        )
    if not np.isfinite(X).all():
        raise ValueError("Time-series regressors require finite input windows")
    if expected is not None and X.shape[1] != expected:
        raise ValueError("Input window length differs from the fitted estimator")
    return X


def _target(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1 or len(y) != n or not np.isfinite(y).all():
        raise ValueError("Expected one finite numeric target per input window")
    return y


def _predictions(y, n):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (n,) or not np.isfinite(y).all():
        raise ValueError("Regressor returned invalid predictions")
    return y


class SingleThreadPipeline(Pipeline):
    """Keep numerical-library thread pools bounded as well as forest n_jobs."""

    def fit(self, X, y=None, **params):
        with threadpool_limits(limits=1):
            return super().fit(X, y, **params)

    def predict(self, X, **params):
        with threadpool_limits(limits=1):
            return super().predict(X, **params)


class SignalSummary(TransformerMixin, BaseEstimator):
    """Deterministic level, shape, derivative and spectral summaries per case.

    ``catch24=True`` appends the canonical catch22 features plus mean and standard
    deviation from pycatch22.  Undefined extracted features become missing values;
    an explicit downstream training-fitted imputer handles them.  Input missing
    values are rejected rather than being interpreted as a sampled signal.

    The catch24 path supports windows of at least 20 samples, the smallest length
    verified against the installed pycatch22 0.6.0 implementation.  This is an
    implementation support bound, not a claim that every statistical feature is
    reliable at that length.  The same 60-column schema is retained for every
    supported window; no features or candidates disappear within a CV fold.
    """

    def __init__(self, catch24=False):
        self.catch24 = catch24

    def fit(self, X, y=None):
        X = _matrix(X, min_length=20 if self.catch24 else 2)
        self.n_features_in_ = X.shape[1]
        self.n_features_out_ = 60 if self.catch24 else 36
        self.feature_schema_ = {
            "summary_features": 36,
            "catch24_features": 24 if self.catch24 else 0,
            "input_length": self.n_features_in_,
            "minimum_supported_length": 20 if self.catch24 else 2,
        }
        if self.catch24:
            import pycatch22  # noqa: F401 -- fail during fit, not silently at prediction
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = _matrix(X, expected=self.n_features_in_, min_length=20 if self.catch24 else 2)
        n, m = X.shape
        centered = X - X.mean(axis=1, keepdims=True)
        differences = np.diff(X, axis=1)
        t = np.linspace(-1.0, 1.0, m)
        energy = np.sum(centered * centered, axis=1)
        safe_energy = np.maximum(energy, np.finfo(float).tiny)
        quantiles = np.quantile(X, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
        basic = np.column_stack(
            [X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1),
             np.sqrt(np.mean(X * X, axis=1)), np.mean(np.abs(X), axis=1),
             (centered @ t) / np.dot(t, t),
             differences.mean(axis=1), differences.std(axis=1),
             np.mean(np.abs(differences), axis=1),
             np.max(np.abs(differences), axis=1),
             np.mean((centered[:, :-1] * centered[:, 1:]) < 0, axis=1)]
        )
        correlations = np.column_stack(
            [np.sum(centered[:, :-lag] * centered[:, lag:], axis=1) / safe_energy
             if lag < m else np.zeros(n) for lag in (1, 2, 4, 8, 16)]
        )
        power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
        power[:, 0] = 0.0
        total = power.sum(axis=1)
        safe_total = np.maximum(total, np.finfo(float).tiny)
        weights = power / safe_total[:, None]
        frequencies = np.fft.rfftfreq(m)
        centroid = weights @ frequencies
        spectral = np.column_stack(
            [total / (m * m), centroid,
             np.sqrt(np.sum(weights * (frequencies[None, :] - centroid[:, None]) ** 2, axis=1)),
             -np.sum(weights * np.log(np.maximum(weights, 1e-30)), axis=1),
             frequencies[np.argmax(power, axis=1)], weights.max(axis=1)]
        )
        bands = np.column_stack(
            [weights[:, ids].sum(axis=1) if len(ids) else np.zeros(n)
             for ids in np.array_split(np.arange(1, power.shape[1]), 8)]
        )
        result = np.column_stack([basic, quantiles, correlations, spectral, bands])
        if self.catch24:
            import pycatch22
            catch = np.asarray(
                [pycatch22.catch22_all(row.tolist(), catch24=True)["values"] for row in X],
                dtype=float,
            )
            result = np.column_stack([result, catch])
        return np.where(np.isfinite(result), result, np.nan)


class LogSpectrum(TransformerMixin, BaseEstimator):
    """All non-DC Fourier magnitudes, retaining signal-level summaries.

    Unlike the old first-32-bin view, no high-frequency bins are discarded.  The
    mean and standard deviation keep level and scale available to the regressor.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = _matrix(X).shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = _matrix(X, expected=self.n_features_in_)
        return np.column_stack(
            [X.mean(axis=1), X.std(axis=1), np.log1p(np.abs(np.fft.rfft(X, axis=1)[:, 1:]))]
        )


class ConvolutionRidgeRegressor(RegressorMixin, BaseEstimator):
    """Real ROCKET-family transform followed by training-fitted scaled ridge.

    The explicit transform choice is inspectable as ``transformer_`` after fit.
    Normalization is disabled so amplitude information remains available in TSER.
    Target scaling uses only the supplied training target and is inverted for
    predictions, so all reported errors remain in original target units.
    """

    def __init__(self, transform="rocket", num_kernels=10000, alpha=1.0,
                 ridge_cv=False, random_state=42):
        self.transform = transform
        self.num_kernels = num_kernels
        self.alpha = alpha
        self.ridge_cv = ridge_cv
        self.random_state = random_state

    def _make_transformer(self):
        from sktime.transformations.panel.rocket import Rocket, MiniRocket, MultiRocket
        options = dict(num_kernels=self.num_kernels, n_jobs=1, random_state=self.random_state)
        if self.transform == "rocket":
            return Rocket(normalise=False, **options)
        if self.transform == "minirocket":
            return MiniRocket(**options)
        if self.transform == "multirocket":
            return MultiRocket(normalise=False, **options)
        raise ValueError("transform must be rocket, minirocket or multirocket")

    def fit(self, X, y, groups=None):
        if self.ridge_cv and groups is not None:
            raise ValueError("RidgeCV cannot ignore supplied groups; use ridge_cv=False")
        X = _matrix(X, min_length=10 if self.transform == "multirocket" else 9)
        y = _target(y, len(X))
        if len(X) < 2:
            raise ValueError("Convolution regression requires at least two training cases")
        self.n_features_in_ = X.shape[1]
        self.transformer_ = self._make_transformer()
        self.target_scaler_ = StandardScaler().fit(y[:, None])
        scaled_y = self.target_scaler_.transform(y[:, None]).ravel()
        self.ridge_ = (RidgeCV(alphas=np.logspace(-3, 3, 10)) if self.ridge_cv
                       else Ridge(alpha=self.alpha, solver="lsqr", tol=1e-6))
        with threadpool_limits(limits=1):
            features = np.asarray(self.transformer_.fit_transform(X[:, None, :]))
            self.feature_scaler_ = StandardScaler(with_mean=False).fit(features)
            self.ridge_.fit(self.feature_scaler_.transform(features), scaled_y)
        self.transformed_feature_count_ = features.shape[1]
        self.internal_validation_ = "conditional_leave_one_out" if self.ridge_cv else "none"
        return self

    def predict(self, X):
        check_is_fitted(self, ["ridge_", "feature_scaler_", "target_scaler_"])
        X = _matrix(X, expected=self.n_features_in_, min_length=10 if self.transform == "multirocket" else 9)
        with threadpool_limits(limits=1):
            features = self.transformer_.transform(X[:, None, :])
            prediction = self.ridge_.predict(self.feature_scaler_.transform(features))
            prediction = self.target_scaler_.inverse_transform(np.asarray(prediction)[:, None]).ravel()
        return _predictions(prediction, len(X))


class AeonForestRegressor(RegressorMixin, BaseEstimator):
    """Sklearn-compatible 2D adapter for genuine aeon regression forests.

    Forests have fixed settings and no hidden CV, early-stop holdout, or OOB-based
    hyperparameter selection.  aeon's ``fit_predict`` is deliberately not used.
    """

    def __init__(self, kind="drcif", n_estimators=100, random_state=42):
        self.kind = kind
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _make_estimator(self):
        if self.kind == "drcif":
            from aeon.regression.interval_based import DrCIFRegressor
            return DrCIFRegressor(
                base_estimator=DecisionTreeRegressor(criterion="squared_error"),
                n_estimators=self.n_estimators, n_jobs=1,
                random_state=self.random_state,
            )
        if self.kind == "rotation":
            from aeon.regression.sklearn import RotationForestRegressor
            return RotationForestRegressor(
                n_estimators=self.n_estimators, n_jobs=1,
                base_estimator=DecisionTreeRegressor(criterion="squared_error"),
                random_state=self.random_state,
            )
        raise ValueError("kind must be drcif or rotation")

    def fit(self, X, y):
        X = _matrix(X)
        y = _target(y, len(X))
        if len(X) < 2:
            raise ValueError("Regression forests require at least two training cases")
        self.n_features_in_ = X.shape[1]
        self.estimator_ = self._make_estimator()
        with threadpool_limits(limits=1):
            self.estimator_.fit(X[:, None, :] if self.kind == "drcif" else X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        X = _matrix(X, expected=self.n_features_in_)
        with threadpool_limits(limits=1):
            prediction = self.estimator_.predict(X[:, None, :] if self.kind == "drcif" else X)
        return _predictions(prediction, len(X))


def _feature_pipeline(model, transform=None, *, scale=False):
    steps = []
    if transform is not None:
        steps.append(("features", transform))
        steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("regressor", model))
    return SingleThreadPipeline(steps)


def _svr(transform=None):
    return TransformedTargetRegressor(
        regressor=_feature_pipeline(
            SVR(C=10.0, epsilon=0.05, gamma="scale", cache_size=128), transform, scale=True,
        ),
        transformer=StandardScaler(),
    )


def regression_candidates(seed=42, *, ridge_cv=False):
    """Return 13 distinct, fixed-budget candidates without looking at test data.

    ``ridge_cv=False`` is the safe default for arbitrary outer split strategies.
    The caller may explicitly enable the conventional ROCKET-family conditional
    LOO ridge tuning for IID data only.  It must not enable it when group or time
    ordering needs to be respected.  SVR settings stay fixed: the caller's inner
    validation compares representations rather than hiding another tuning layer.
    """
    return [
        ("mean_baseline", DummyRegressor(strategy="mean")),
        ("raw_ridge", _feature_pipeline(Ridge(alpha=1.0), scale=True)),
        ("raw_svr", _svr()),
        ("summary_svr", _svr(SignalSummary())),
        ("spectrum_svr", _svr(LogSpectrum())),
        ("raw_extra_trees", ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=1, n_jobs=1, random_state=seed)),
        ("catch24_summary_extra_trees", _feature_pipeline(ExtraTreesRegressor(
            n_estimators=200, min_samples_leaf=1, n_jobs=1, random_state=seed),
            SignalSummary(catch24=True))),
        ("rocket_ridge", ConvolutionRidgeRegressor(
            transform="rocket", ridge_cv=ridge_cv, random_state=seed)),
        ("minirocket_ridge", ConvolutionRidgeRegressor(
            transform="minirocket", ridge_cv=ridge_cv, random_state=seed)),
        ("multirocket_ridge", ConvolutionRidgeRegressor(
            transform="multirocket", ridge_cv=ridge_cv, random_state=seed)),
        ("drcif", AeonForestRegressor(kind="drcif", n_estimators=100, random_state=seed)),
        ("rotation_forest", AeonForestRegressor(kind="rotation", n_estimators=100, random_state=seed)),
        ("catch24_summary_rotation_forest", _feature_pipeline(
            AeonForestRegressor(kind="rotation", n_estimators=100, random_state=seed),
            SignalSummary(catch24=True))),
    ]

