import importlib.util
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import GroupKFold
from paretosignal.automl.registry import get_pipeline,build_pipeline,list_pipelines,availability,suggest_parameters


@pytest.mark.parametrize('family',['xgboost','lightgbm','catboost'])
@pytest.mark.parametrize('task',['classification','regression'])
def test_optional_backend_grouped_fit_clone_and_roundtrip(tmp_path,family,task):
    if importlib.util.find_spec(family) is None:pytest.skip('Optional backend not installed')
    spec=get_pipeline(f'{task}.tabular.raw.{family}')
    assert spec not in list_pipelines(task,'tabular')
    assert availability(spec)[0]
    if task=='classification':X,y=make_classification(n_samples=90,n_features=5,n_informative=4,n_redundant=0,n_classes=3,random_state=17)
    else:X,y=make_regression(n_samples=90,n_features=5,noise=.1,random_state=17)
    X=pd.DataFrame(X,columns=list('abcde'));X.loc[2,'a']=np.nan
    X['category']=np.where(np.arange(len(X))%2,'even','odd')
    groups=np.repeat(np.arange(9),10)
    train,test=next(GroupKFold(n_splits=3).split(X,y,groups))
    pipeline=build_pipeline(spec,{'n_estimators':16},profile={'n_rows':len(train),'n_features':6},split='group')
    fitted=clone(pipeline).fit(X.iloc[train],y[train]);prediction=fitted.predict(X.iloc[test])
    assert len(prediction)==len(test) and np.isfinite(prediction).all()
    if task=='classification':
        probabilities=fitted.predict_proba(X.iloc[test]);assert probabilities.shape==(len(test),3)
        assert np.allclose(probabilities.sum(axis=1),1.)
    path=tmp_path/'model.joblib';joblib.dump(fitted,path)
    assert np.allclose(prediction,joblib.load(path).predict(X.iloc[test]))


def test_optional_family_unavailable_is_explicit(monkeypatch):
    spec=get_pipeline('classification.tabular.raw.xgboost')
    monkeypatch.setattr(importlib.util,'find_spec',lambda name:None)
    ok,reason=availability(spec)
    assert not ok and 'xgboost' in reason


@pytest.mark.parametrize('family',['xgboost','lightgbm','catboost'])
def test_research_cortex_accepts_only_known_default_recipe(family):
    from paretosignal.cortex.local_research import _valid_local_recipe
    from paretosignal.automl.registry import default_parameters
    spec=get_pipeline(f'classification.tabular.raw.{family}')
    params=default_parameters(spec)
    assert _valid_local_recipe(spec.id,params,extended=True)
    assert not _valid_local_recipe(spec.id,params)
    assert not _valid_local_recipe(spec.id,{**params,'max_depth':999},extended=True)


def test_fixed_portfolio_can_run_tabular_boosting_with_signal_backends_disabled():
    from paretosignal.automl import AutoML,SearchSettings,TaskSpec
    if importlib.util.find_spec('lightgbm') is None:pytest.skip('Optional backend not installed')
    X,y=make_classification(n_samples=80,n_features=5,n_informative=3,random_state=7)
    identifier='classification.tabular.raw.lightgbm'
    settings=SearchSettings(time_budget_s=20,trial_timeout_s=10,max_trials=2,shortlist_size=2,
        folds=2,signal_backends=False,experimental_models=True,ensemble=False,symbolic='off',
        search_policy='fixed_portfolio',candidate_ids=[identifier])
    engine=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    row=next(r for r in engine.leaderboard_ if r['pipeline_id']==identifier)
    assert row['status']=='complete',row
