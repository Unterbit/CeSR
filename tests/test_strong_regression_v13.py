"""Leakage, estimator identity and boundary tests for the v0.13 TSER portfolio."""
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import ExtraTreesRegressor

from paretosignal.strong_regression import (
    AeonForestRegressor, ConvolutionRidgeRegressor, LogSpectrum,
    SignalSummary, regression_candidates,
)


def signals(n=24, length=48):
    rng = np.random.default_rng(18)
    level = rng.uniform(-2, 2, n)
    amplitude = rng.uniform(0.2, 1.5, n)
    x = (level[:, None] + amplitude[:, None] * np.sin(np.linspace(0, 6, length))
         + rng.normal(0, 0.05, (n, length)))
    y = 0.3 + 0.02 * level + 0.01 * amplitude
    return x, y


def test_portfolio_is_compact_cloneable_and_has_no_silent_internal_cv():
    roster = regression_candidates(137)
    assert len(roster) == 13
    assert len({name for name, _ in roster}) == len(roster)
    for _, estimator in roster:
        copied = clone(estimator)
        assert copied is not estimator
    convolution = [m for _, m in roster if isinstance(m, ConvolutionRidgeRegressor)]
    assert {m.transform for m in convolution} == {"rocket", "minirocket", "multirocket"}
    assert all(not m.ridge_cv for m in convolution)


@pytest.mark.parametrize("kind", ["rocket", "minirocket", "multirocket"])
def test_actual_convolution_family_is_train_local_and_affine_target_equivariant(kind):
    pytest.importorskip("sktime")
    x, y = signals()
    original = x.copy()
    model = ConvolutionRidgeRegressor(kind, num_kernels=168, random_state=71).fit(x, y)
    assert type(model.transformer_).__name__.lower() == kind
    expected_features = {"rocket": 336, "minirocket": 168, "multirocket": 1344}
    assert model.transformed_feature_count_ == expected_features[kind]
    assert model.target_scaler_.mean_[0] == pytest.approx(y.mean())
    assert np.array_equal(x, original)
    shifted = clone(model).fit(x, 7.0 + 3.0 * y)
    query = np.vstack([x[:4] + 0.1, np.full((1, x.shape[1]), 40.0)])
    first = model.predict(query)
    assert first.shape == (5,) and np.isfinite(first).all()
    np.testing.assert_allclose(shifted.predict(query), 7.0 + 3.0 * first, atol=2e-5, rtol=2e-5)
    # Test batches must not refit the scaler or change another case's prediction.
    np.testing.assert_allclose(model.predict(query[:4]), first[:4], atol=2e-5, rtol=2e-5)
    assert model.target_scaler_.mean_[0] == pytest.approx(y.mean())


def test_ridge_cv_is_explicit_and_rejects_supplied_groups():
    x, y = signals()
    m = ConvolutionRidgeRegressor(ridge_cv=True, num_kernels=84)
    with pytest.raises(ValueError, match="cannot ignore supplied groups"):
        m.fit(x, y, groups=np.repeat(np.arange(6), 4))
    assert all(m.ridge_cv for _, m in regression_candidates(ridge_cv=True)
               if isinstance(m, ConvolutionRidgeRegressor))


def test_catch24_constant_windows_are_imputed_with_training_statistics():
    pytest.importorskip("pycatch22")
    x, y = signals(length=64)
    x[:3] = 2.0
    p = Pipeline([
        ("features", SignalSummary(catch24=True)),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", ExtraTreesRegressor(n_estimators=5, random_state=2, n_jobs=1)),
    ]).fit(x, y)
    before = p["impute"].statistics_.copy()
    pred = p.predict(np.full((3, 64), 99.0))
    assert pred.shape == (3,) and np.isfinite(pred).all()
    np.testing.assert_allclose(p["impute"].statistics_, before, equal_nan=True)


@pytest.mark.parametrize("candidate", ["catch24_summary_extra_trees", "catch24_summary_rotation_forest"])
def test_catch24_portfolio_supports_twenty_sample_windows_without_changing_schema(candidate):
    pytest.importorskip("pycatch22")
    pytest.importorskip("aeon")
    x, y = signals(n=18, length=20)
    x[0] = 0.0
    model = dict(regression_candidates())[candidate]
    model.set_params(regressor__n_estimators=3)
    model.fit(x, y)
    assert model["features"].feature_schema_ == {
        "summary_features": 36, "catch24_features": 24,
        "input_length": 20, "minimum_supported_length": 20,
    }
    assert model["features"].transform(x).shape == (18, 60)
    prediction = model.predict(x[:4] + 0.1)
    assert prediction.shape == (4,) and np.isfinite(prediction).all()
    np.testing.assert_allclose(model.predict(x[:1] + 0.1), prediction[:1])
    with pytest.raises(ValueError, match="at least 20"):
        SignalSummary(catch24=True).fit(x[:, :-1])


def test_spectrum_preserves_high_frequencies_and_input_schema():
    x, _ = signals(length=128)
    model = LogSpectrum().fit(x)
    result = model.transform(x)
    assert result.shape == (len(x), 66)  # level + scale + every non-DC bin
    np.testing.assert_allclose(result[:, 0], x.mean(axis=1))
    with pytest.raises(ValueError, match="window length"):
        model.transform(x[:, :-1])


@pytest.mark.parametrize("kind", ["rotation", "drcif"])
def test_genuine_aeon_forest_adapter_has_finite_batch_invariant_predictions(kind):
    pytest.importorskip("aeon")
    x, y = signals(n=18, length=48)
    m = AeonForestRegressor(kind, n_estimators=3, random_state=8).fit(x, y)
    assert type(m.estimator_).__name__ == {
        "rotation": "RotationForestRegressor", "drcif": "DrCIFRegressor",
    }[kind]
    assert m.estimator_.n_jobs == 1
    p = m.predict(x[:4] + 0.02)
    assert p.shape == (4,) and np.isfinite(p).all()
    np.testing.assert_allclose(m.predict(x[:1] + 0.02), p[:1])
    with pytest.raises(ValueError, match="one finite numeric target"):
        clone(m).fit(x, y[:, None])

