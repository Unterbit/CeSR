"""Material schema, class-order and score-semantics checks for the v13 roster."""
import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from numpy.testing import assert_allclose, assert_array_equal

from paretosignal.strong_classification import (
    AeonWindowClassifier, SingleThreadWindowClassifier,
    classification_candidates, classification_family_map, classification_metadata,
)


def sample(n_classes=3):
    rng = np.random.default_rng(27)
    X = rng.normal(size=(12 * n_classes, 32))
    labels = np.array([10, 2, 20])[:n_classes]
    y = np.repeat(labels, 12)
    for index, label in enumerate(labels):
        X[y == label, 6 * index:6 * index + 5] += 2
    return X, y, rng.normal(size=(5, 32))


def test_roster_is_cloneable_and_has_unambiguous_response_and_family_metadata():
    models = classification_candidates(seed=13)
    names = [name for name, _ in models]
    assert len(names) == len(set(names)) == 17
    metadata = classification_metadata()
    assert set(metadata) == set(names) == set(classification_family_map())
    assert len(set(classification_family_map().values()) - {"baseline"}) == 8
    assert metadata["raw_logistic_c1"]["family"] == metadata["fft_logistic_c1"]["family"]
    for name, estimator in models:
        copied = clone(estimator)
        assert is_classifier(copied)
        if metadata[name]["response"] == "decision_margin":
            assert hasattr(copied, "decision_function")
            assert not hasattr(copied, "predict_proba"), name
        else:
            assert hasattr(copied, "predict_proba"), name


def test_wrapper_isolates_fit_state_and_preserves_numeric_class_order():
    X, y, query = sample()
    original = LogisticRegression(max_iter=1000)
    model = SingleThreadWindowClassifier(original).fit(X, y)
    assert not hasattr(original, "classes_")
    assert_array_equal(model.classes_, [2, 10, 20])
    expected = model.estimator_.predict_proba(query)
    assert_allclose(model.predict_proba(query), expected)
    assert_array_equal(model.predict(query), model.classes_[expected.argmax(axis=1)])
    assert model.n_features_in_ == 32


def test_non_iid_roster_excludes_unreplaceable_internal_leave_one_row_out_regularization():
    metadata = classification_metadata()
    names = {name for name, _ in classification_candidates(iid=False)}
    assert len(names) == 13
    assert names == {name for name, item in metadata.items() if not item["iid_only"]}
    assert "stc_2000_rotf64" in names and "drcif_64" in names


@pytest.mark.parametrize("bad", [np.ones(32), np.ones((3, 1, 32)), np.full((3, 32), np.nan)])
def test_invalid_signal_shapes_and_values_are_not_silently_repaired(bad):
    with pytest.raises(ValueError):
        SingleThreadWindowClassifier(LogisticRegression()).fit(bad, np.array([0, 1, 0]))


def test_schema_and_label_shape_are_checked_before_prediction_or_fit():
    X, y, query = sample()
    model = SingleThreadWindowClassifier(LogisticRegression(max_iter=1000))
    with pytest.raises(NotFittedError):
        model.predict(query)
    with pytest.raises(ValueError, match="one-dimensional"):
        model.fit(X, y[:, None])
    model.fit(X, y)
    with pytest.raises(ValueError, match="Expected 32"):
        model.predict(query[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        model.predict(np.full_like(query, np.inf))


@pytest.mark.parametrize("method", ["weasel2", "rdst"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_aeon_ridge_methods_expose_real_aligned_margins_instead_of_one_hot_probabilities(method, n_classes):
    pytest.importorskip("aeon")
    X, y, query = sample(n_classes)
    adapter = AeonWindowClassifier(method, random_state=17, max_shapelets=32, max_feature_count=500)
    model = SingleThreadWindowClassifier(adapter).fit(X, y)
    assert not hasattr(model, "predict_proba")
    score = model.decision_function(query)
    if n_classes == 2:
        assert score.shape == (len(query),)
        reconstructed = model.classes_[(score > 0).astype(int)]
    else:
        assert score.shape == (len(query), n_classes)
        reconstructed = model.classes_[score.argmax(axis=1)]
    assert_array_equal(model.predict(query), reconstructed)
    assert np.isfinite(score).all()
    assert not np.all(np.isin(score, [0., 1.]))


@pytest.mark.parametrize("method", ["drcif", "stc", "dtw"])
def test_aeon_native_probability_columns_match_declared_classes(method):
    pytest.importorskip("aeon")
    X, y, query = sample()
    adapter = AeonWindowClassifier(method, random_state=17, n_estimators=3,
                                  n_shapelet_samples=50, max_shapelets=12)
    model = SingleThreadWindowClassifier(adapter).fit(X, y)
    probabilities = model.predict_proba(query)
    assert probabilities.shape == (len(query), 3)
    assert_array_equal(model.classes_, [2, 10, 20])
    assert_allclose(probabilities.sum(axis=1), 1)
    assert_array_equal(model.classes_, model.estimator_.model_.classes_)
    assert np.isfinite(probabilities).all()
    assert not hasattr(model, "decision_function")


def test_rdst_exhausted_sampling_removes_infinite_sentinels_before_the_head_is_fit():
    pytest.importorskip("aeon")
    rng = np.random.default_rng(128)
    X = rng.normal(size=(36, 64))
    y = np.repeat([0, 1, 2], 12)
    X[y == 1, 16:24] += 1.5
    X[y == 2, 36:44] -= 1.5
    adapter = AeonWindowClassifier("rdst", max_shapelets=2000, random_state=42)
    with pytest.warns(RuntimeWarning, match="uninitialized shapelets"):
        adapter.fit(X, y)
    assert 0 < adapter.n_shapelets_retained_ < 2000
    assert adapter.uninitialized_shapelets_removed_ + adapter.n_shapelets_retained_ == 2000
    assert np.isfinite(adapter.transformer_.shapelets_[0]).all()
    assert adapter.head_.n_features_in_ == 3 * adapter.n_shapelets_retained_
    assert np.isfinite(adapter.decision_function(X[:5])).all()

