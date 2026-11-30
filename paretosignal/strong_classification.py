"""A compact, fixed portfolio for nested time-series classification.

The roster is chosen by representation and resource budget, never by dataset
identity or held-out scores. Inputs are finite 2D numeric windows. Learned
transforms and ridge regularization belong to the estimator's fit data only.

Ridge/SVM outputs are genuine margins, not probabilities. In particular the
aeon ridge classifiers' fallback one-hot ``predict_proba`` is deliberately not
exposed. A selector may learn a calibration map from independent training OOF
predictions. Native forest, logistic and nearest-neighbor outputs are identified
in metadata; their existence alone is not a calibration guarantee.

Pinned adapters target aeon 1.6.0 and sktime 0.39.0. No torch is required. Forest
and shapelet counts are deterministic budgets, not hardware-dependent contracts.
"""
from __future__ import annotations

import warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from .blind_models import MiniRocketClassifier, MultiRocketClassifier, SignalView


def _windows(X, n_features=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("Strong classifiers require a nonempty 2D matrix of signal windows")
    if not np.isfinite(X).all():
        raise ValueError("Strong classifiers require finite numeric signal windows")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} time points, received {X.shape[1]}")
    return X


def _labels(y, n):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("Classification labels must be one-dimensional and row-aligned")
    check_classification_targets(y)
    if len(np.unique(y)) < 2:
        raise ValueError("A classification fit requires at least two observed classes")
    return y


def _supports(method):
    def check(self):
        model = getattr(self, "estimator_", self.estimator)
        return callable(getattr(model, method, None))
    return check


class SingleThreadWindowClassifier(ClassifierMixin, BaseEstimator):
    """Schema validation, cloning and BLAS limits around a 2D classifier.

    All candidates also set their estimator-level n_jobs=1. The wrapper does
    not silently repair nonfinite values, change a class order, calibrate scores,
    or fall back to a different estimator when fitting fails.
    """
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        X = _windows(X)
        y = _labels(y, len(X))
        self.n_features_in_ = X.shape[1]
        self.estimator_ = clone(self.estimator)
        with threadpool_limits(limits=1):
            self.estimator_.fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_).copy()
        if set(self.classes_) != set(np.unique(y)):
            raise ValueError("Fitted classifier did not preserve the training class set")
        return self

    def _X(self, X):
        check_is_fitted(self, "classes_")
        return _windows(X, self.n_features_in_)

    def predict(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            result = np.asarray(self.estimator_.predict(X))
        if result.shape != (len(X),) or not np.isin(result, self.classes_).all():
            raise ValueError("Classifier returned invalid labels or row count")
        return result

    @available_if(_supports("predict_proba"))
    def predict_proba(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            result = np.asarray(self.estimator_.predict_proba(X), dtype=float)
        if (result.shape != (len(X), len(self.classes_)) or not np.isfinite(result).all()
                or np.any(result < 0) or np.any(result > 1)
                or not np.allclose(result.sum(axis=1), 1, atol=1e-7, rtol=0)):
            raise ValueError("Classifier returned invalid native probability values")
        return result

    @available_if(_supports("decision_function"))
    def decision_function(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            result = np.asarray(self.estimator_.decision_function(X), dtype=float)
        shapes = {(len(X), len(self.classes_))}
        if len(self.classes_) == 2:
            shapes.add((len(X),))
        if result.shape not in shapes or not np.isfinite(result).all():
            raise ValueError("Classifier returned invalid decision margins")
        return result


class AeonWindowClassifier(ClassifierMixin, BaseEstimator):
    """Pinned 2D adapter for dictionary, shapelet, interval and DTW methods.

    WEASEL2 and RDST intentionally expose margins only. Access to the fitted
    transform and ridge head is explicit for aeon1.6; an incompatible upgrade
    must fail visibly instead of substituting one-hot predicted labels. RDST
    removes uninitialized all-infinite sampling sentinels before fitting its
    native-equivalent ridge head; small-data sampling may exhaust its space.
    """
    _MARGIN_METHODS = ("weasel2", "rdst")
    _PROBA_METHODS = ("drcif", "stc", "dtw")

    def __init__(self, method="weasel2", random_state=42, n_estimators=64,
                 max_shapelets=2000, n_shapelet_samples=2000,
                 max_feature_count=30000, window=0.1):
        self.method = method
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_shapelets = max_shapelets
        self.n_shapelet_samples = n_shapelet_samples
        self.max_feature_count = max_feature_count
        self.window = window

    def _make_estimator(self):
        if self.method == "weasel2":
            from aeon.classification.dictionary_based import WEASEL_V2
            return WEASEL_V2(max_feature_count=self.max_feature_count,
                             n_jobs=1, random_state=self.random_state)
        if self.method == "drcif":
            from aeon.classification.interval_based import DrCIFClassifier
            return DrCIFClassifier(n_estimators=self.n_estimators, n_jobs=1,
                                   att_subsample_size=10, random_state=self.random_state)
        if self.method == "stc":
            from aeon.classification.shapelet_based import ShapeletTransformClassifier
            from aeon.classification.sklearn import RotationForestClassifier
            return ShapeletTransformClassifier(
                n_shapelet_samples=self.n_shapelet_samples,
                max_shapelets=self.max_shapelets,
                estimator=RotationForestClassifier(n_estimators=self.n_estimators,
                                                    n_jobs=1, random_state=self.random_state),
                n_jobs=1, random_state=self.random_state)
        if self.method == "dtw":
            from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
            return KNeighborsTimeSeriesClassifier(n_neighbors=1, distance="dtw",
                        distance_params={"window": self.window}, n_jobs=1)
        raise ValueError(f"Unknown strong time-series method: {self.method!r}")

    def fit(self, X, y):
        X = _windows(X)
        y = _labels(y, len(X))
        self.n_features_in_ = X.shape[1]
        if self.method == "rdst":
            return self._fit_rdst(X[:, None, :], y)
        self.model_ = self._make_estimator()
        with threadpool_limits(limits=1):
            self.model_.fit(X[:, None, :], y)
        self.classes_ = np.asarray(self.model_.classes_).copy()
        return self

    def _fit_rdst(self, X, y):
        from aeon.transformations.collection.shapelet_based import RandomDilatedShapeletTransform
        self.transformer_ = RandomDilatedShapeletTransform(
            max_shapelets=self.max_shapelets, n_jobs=1, random_state=self.random_state)
        with threadpool_limits(limits=1):
            self.transformer_.fit(X, y)
            values, _, lengths, *_ = self.transformer_.shapelets_
            keep = np.array([not np.isposinf(values[i, :, :int(length)]).all()
                             for i, length in enumerate(lengths)])
            self.uninitialized_shapelets_removed_ = int((~keep).sum())
            if not keep.any():
                raise ValueError("RDST did not initialize any valid shapelets")
            for i in np.flatnonzero(keep):
                if not np.isfinite(values[i, :, :int(lengths[i])]).all():
                    raise ValueError("RDST produced a partially nonfinite shapelet")
            if self.uninitialized_shapelets_removed_:
                self.transformer_.shapelets_ = tuple(a[keep] for a in self.transformer_.shapelets_)
                self.transformer_.n_shapelets_ = int(keep.sum())
                self.transformer_.max_shapelet_length_ = np.max(
                    (self.transformer_.shapelets_[2] - 1) * self.transformer_.shapelets_[3])
                warnings.warn(
                    f"RDST removed {self.uninitialized_shapelets_removed_} uninitialized shapelets from the training transform.",
                    RuntimeWarning, stacklevel=2)
            self.n_shapelets_retained_ = self.transformer_.n_shapelets_
            self.head_ = Pipeline([
                ("scale", StandardScaler()),
                ("ridge", RidgeClassifierCV(alphas=np.logspace(-4, 4, 20))),
            ]).fit(self._rdst_features(X), y)
        self.classes_ = np.asarray(self.head_.classes_).copy()
        return self

    def _rdst_features(self, X):
        # Any remaining numerical repair would change the declared transform.
        # Surface it as a candidate failure rather than silently zero-fill it.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Some invalid values .*converted to zeros.*")
            features = self.transformer_.transform(X)
        if not np.isfinite(features).all():
            raise ValueError("RDST produced nonfinite transformed features")
        return features

    def _X(self, X):
        check_is_fitted(self, "classes_")
        return _windows(X, self.n_features_in_)[:, None, :]

    def predict(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            if self.method == "rdst":
                return self.head_.predict(self._rdst_features(X))
            return self.model_.predict(X)

    @available_if(lambda self: self.method in self._PROBA_METHODS)
    def predict_proba(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            return self.model_.predict_proba(X)

    @available_if(lambda self: self.method in self._MARGIN_METHODS)
    def decision_function(self, X):
        X = self._X(X)
        with threadpool_limits(limits=1):
            if self.method == "weasel2":
                return self.model_.clf.decision_function(self.model_.transform.transform(X))
            return self.head_.decision_function(self._rdst_features(X))


def _view_pipeline(estimator, view="raw", scale=True):
    steps = [("view", SignalView(view))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("classifier", estimator)])


def classification_candidates(seed=42, *, iid=True):
    """Return 17 IID configurations, or 13 without implicit ridge CV.

    Non-IID grouped/chronological protocols exclude the four methods whose
    native ridge regularization uses analytic leave-one-row-out validation.
    Their internal split cannot be replaced by the supplied group/time policy.
    The exclusion is a capability restriction, not a data-dependent fallback.
    """
    models = [
        ("dummy_prior", DummyClassifier(strategy="prior")),
        ("minirocket_10k", MiniRocketClassifier(num_kernels=10000, random_state=seed)),
        ("multirocket_50k", MultiRocketClassifier(num_kernels=6250, random_state=seed)),
        ("weasel2_30k", AeonWindowClassifier("weasel2", random_state=seed)),
        ("rdst_2000", AeonWindowClassifier("rdst", max_shapelets=2000, random_state=seed)),
        ("drcif_64", AeonWindowClassifier("drcif", n_estimators=64, random_state=seed)),
        ("stc_2000_rotf64", AeonWindowClassifier("stc", n_estimators=64,
                     n_shapelet_samples=2000, max_shapelets=256, random_state=seed)),
    ]
    for view in ("raw", "diff"):
        for C in (1, 10):
            models.append((f"{view}_svm_c{C}", _view_pipeline(SVC(
                C=C, kernel="rbf", gamma="scale", probability=False, cache_size=128,
                decision_function_shape="ovr", break_ties=True, random_state=seed), view)))
    for view in ("raw", "fft"):
        models.append((f"{view}_logistic_c1", _view_pipeline(LogisticRegression(
                        C=1, max_iter=3000, random_state=seed), view)))
    for view in ("raw", "stats"):
        models.append((f"{view}_extra_trees256", _view_pipeline(ExtraTreesClassifier(
            n_estimators=256, max_features="sqrt", min_samples_leaf=1,
            n_jobs=1, random_state=seed), view, scale=False)))
    models.extend([
        ("dtw1_window01", AeonWindowClassifier("dtw", window=.1, random_state=seed)),
        ("euclidean3", KNeighborsClassifier(n_neighbors=3, n_jobs=1)),
    ])
    if not iid:
        excluded = {"minirocket_10k", "multirocket_50k", "weasel2_30k", "rdst_2000"}
        models = [(name, model) for name, model in models if name not in excluded]
    return [(name, SingleThreadWindowClassifier(model)) for name, model in models]


def classification_metadata():
    """Machine-readable family and response semantics for the selector/report."""
    metadata = {}
    def add(names, family, response, budget, source=None):
        for name in names:
            metadata[name] = {"family": family, "response": response, "budget": budget,
                              "threads_per_fit": 1, "source": source,
                              "calibration": "No calibration guarantee; fit any calibration on training OOF predictions only."}
    add(["dummy_prior"], "baseline", "training_class_prior", "One constant prior")
    add(["minirocket_10k", "multirocket_50k"], "convolution", "decision_margin",
        "MiniROCKET: approximately 10k features; MultiROCKET: approximately 50k features; 10 ridge penalties",
        "https://www.sktime.net/en/v0.39.0/api_reference/transformations.html")
    add(["weasel2_30k"], "dictionary", "decision_margin",
        "max_feature_count=30000; original and differenced representations; native ridge regularization",
        "https://www.aeon-toolkit.org/en/v1.6.0/api_reference/auto_generated/aeon.classification.dictionary_based.WEASEL_V2.html")
    add(["rdst_2000"], "shapelet", "decision_margin", "At most 2000 dilated shapelets; uninitialized sampling sentinels removed and counted before native-equivalent ridge regularization",
        "https://www.aeon-toolkit.org/en/v1.6.0/api_reference/auto_generated/aeon.classification.shapelet_based.RDSTClassifier.html")
    add(["stc_2000_rotf64"], "shapelet", "native_forest_probability",
        "2000 sampled shapelets, at most 256 retained, 64 rotation-forest trees; no time contract",
        "https://www.aeon-toolkit.org/en/v1.6.0/api_reference/auto_generated/aeon.classification.shapelet_based.ShapeletTransformClassifier.html")
    add(["drcif_64"], "interval", "native_forest_probability", "64 trees; default representation-aware interval counts; 10 attributes per tree",
        "https://www.aeon-toolkit.org/en/v1.6.0/api_reference/auto_generated/aeon.classification.interval_based.DrCIFClassifier.html")
    add([f"{view}_svm_c{C}" for view in ("raw", "diff") for C in (1, 10)],
        "global_kernel", "decision_margin", "C in {1,10}; raw or difference view; 128 MB kernel cache; no internal probability CV",
        "https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html")
    add(["raw_logistic_c1", "fft_logistic_c1"], "linear", "native_logistic_probability", "Raw signal or FFT magnitudes; C=1; max_iter=3000")
    add(["raw_extra_trees256", "stats_extra_trees256"], "forest", "native_forest_probability",
        "256 trees; sqrt feature sampling; minimum leaf 1")
    add(["dtw1_window01"], "distance", "native_neighbor_vote_fraction", "1NN; Sakoe-Chiba window 0.1")
    add(["euclidean3"], "distance", "native_neighbor_vote_fraction", "3NN Euclidean on original unscaled windows")
    for name, item in metadata.items():
        item["iid_only"] = name in {"minirocket_10k", "multirocket_50k", "weasel2_30k", "rdst_2000"}
    return metadata


def classification_family_map():
    return {name: item["family"] for name, item in classification_metadata().items()}

