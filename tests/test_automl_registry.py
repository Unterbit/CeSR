"""Integrity checks for the compositional portfolio, not score assertions."""
import importlib.util
import io
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from paretosignal.automl.contracts import TaskSpec
from paretosignal.automl.registry import (list_pipelines, get_pipeline, registry_summary,
    default_parameters, build_pipeline, availability, compatible, suggest_parameters)
from paretosignal.automl.representations import SignalRepresentation, TabularPreparation


def test_registry_counts_real_templates_and_retains_autocorrelation():
    specs=list_pipelines()
    assert len(specs)==len({s.id for s in specs})
    assert registry_summary()["core_templates"]>=200
    assert registry_summary()["core_templates"]+registry_summary()["optional_templates"]==len(specs)
    old=get_pipeline("classification.signal_window.autocorr.logistic")
    assert old.representation=="autocorr" and old.family=="logistic"
    for task in ("classification","regression"):
        for kind in ("tabular","signal_window"):
            baseline=[s for s in list_pipelines(task,kind) if s.family=="baseline"]
            assert len(baseline)==1


def test_tabular_training_statistics_and_unknown_categories_are_preserved():
    train=pd.DataFrame({"number":[1.,np.nan,5.],"empty":[np.nan]*3,"category":["a","b",None]})
    prep=TabularPreparation().fit(train)
    before=prep.transform(train)
    test=pd.DataFrame({"category":["previously_unseen"],"empty":[np.nan],"number":[np.nan]})
    transformed=prep.transform(test)
    assert transformed[0,0]==3.0
    assert transformed[0,1]==0.0
    np.testing.assert_array_equal(before,prep.transform(train))
    with pytest.raises(ValueError,match="columns"):
        prep.transform(test.drop(columns="empty"))


def test_signal_missing_values_use_training_medians_only():
    train=np.array([[1.,2.,3.],[5.,np.nan,9.]])
    feature=SignalRepresentation("raw").fit(train)
    np.testing.assert_array_equal(feature.transform([[np.nan,np.nan,np.nan]]),[[3.,2.,6.]])
    np.testing.assert_array_equal(feature.imputer_.statistics_,[3.,2.,6.])


@pytest.mark.parametrize("view",SignalRepresentation.VIEWS)
def test_every_signal_representation_short_constant_and_serializable(view):
    if view=="wavelet" and importlib.util.find_spec("pywt") is None:
        pytest.skip("optional PyWavelets not installed")
    X=np.stack([np.zeros(20),np.ones(20),np.arange(20),np.linspace(-1,1,20)])
    original=X.copy()
    model=clone(SignalRepresentation(view)).fit(X)
    features=model.transform(X)
    assert np.isfinite(features).all() and features.shape[0]==4
    np.testing.assert_array_equal(X,original)
    buf=io.BytesIO();joblib.dump(model,buf);buf.seek(0)
    np.testing.assert_allclose(joblib.load(buf).transform(X),features)


CORE_RAW=[s for s in list_pipelines(input_kind="tabular",include_optional=False) if s.representation=="raw"]


@pytest.mark.parametrize("spec",CORE_RAW,ids=lambda s:s.id)
def test_each_core_learner_can_fit_clone_and_roundtrip(spec):
    rng=np.random.default_rng(85)
    X=pd.DataFrame(rng.normal(size=(36,3)),columns=["a","b","c"])
    X["category"]=np.where(X.a>0,"up","down")
    X.loc[0,"b"]=np.nan
    y=(X.a>0).astype(int).to_numpy() if spec.task=="classification" else (X.a**2+X.c*.7).to_numpy()
    profile={"n_samples":len(X),"n_features":X.shape[1]}
    p=default_parameters(spec,profile)
    if spec.family=="equation_network":p.update(max_iter=30,restarts=1)
    model=clone(build_pipeline(spec,p,profile=profile,resource=.15))
    with threadpool_limits(limits=1):
        model.fit(X,y)
        expected=model.predict(X.iloc[:7])
        b=io.BytesIO();joblib.dump(model,b);b.seek(0)
        np.testing.assert_allclose(joblib.load(b).predict(X.iloc[:7]),expected)
        if spec.supports_proba:
            probs=model.predict_proba(X.iloc[:7])
            np.testing.assert_allclose(probs.sum(axis=1),np.ones(7))
        else:
            assert not hasattr(model,"predict_proba")


def test_group_time_incompatible_internal_cv_cannot_be_enabled():
    spec=get_pipeline("classification.signal_window.raw.weasel2")
    valid,reason=compatible(spec,{"n_samples":50,"n_features":50},TaskSpec(task="classification",input_kind="signal_window",split="group"))
    assert not valid and "internal" in reason


def test_optuna_distributions_are_stable_across_different_profiles():
    optuna=pytest.importorskip("optuna")
    spec=get_pipeline("classification.signal_window.autocorr.logistic")
    study=optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
    for n in (12,100):
        trial=study.ask()
        parameters=suggest_parameters(spec,trial,{"n_samples":n,"n_features":30})
        assert "C" in parameters and "max_lags" in parameters
        study.tell(trial,1.)
    assert all(key.startswith(spec.id+":") for trial in study.trials for key in trial.params)


def test_optional_probe_does_not_import_or_initialize_pysr(monkeypatch):
    from paretosignal.automl import registry
    spec=get_pipeline("regression.tabular.raw.pysr")
    monkeypatch.setattr(registry.importlib.util,"find_spec",lambda name:None)
    ok,reason=availability(spec)
    assert not ok and "pysr" in reason


def test_feature_cache_never_reuses_training_fit_for_different_rows(tmp_path):
    spec=get_pipeline("classification.tabular.raw.logistic")
    a=pd.DataFrame({"x":[0.,1.,np.nan,2.],"cat":["a","a","b","b"]})
    b=pd.DataFrame({"x":[100.,101.,np.nan,102.],"cat":["a","a","b","b"]})
    y=np.array([0,0,1,1])
    ma=build_pipeline(spec,cache_dir=str(tmp_path)).fit(a,y)
    mb=build_pipeline(spec,cache_dir=str(tmp_path)).fit(b,y)
    assert ma.named_steps["input"].transformer_.named_transformers_["numeric"].statistics_[0]==1
    assert mb.named_steps["input"].transformer_.named_transformers_["numeric"].statistics_[0]==101
