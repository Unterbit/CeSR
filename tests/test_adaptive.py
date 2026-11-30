"""Regression tests for Optuna model-family search and automatic feature views."""
import json
import numpy as np
import pandas as pd
import pytest
from paretosignal.auto_views import recommend_views
from paretosignal.optimization import available_families, training_validation_indices
from paretosignal.engine import SearchEngine,Settings
from paretosignal.workbench import Workbench,WorkbenchSettings


def test_model_families_include_distinct_learners():
    r=available_families('regression',200,2)
    c=available_families('classification',200,64)
    assert {'ridge','random_forest','svr','hist_gradient_boosting','polynomial_ridge','mlp'}.issubset(r)
    assert {'logistic','svc','knn','gaussian_nb','extra_trees','mlp'}.issubset(c)


def test_auto_views_do_not_apply_fft_to_low_dimensional_tabular_equations():
    X=np.arange(120,dtype=float).reshape(-1,2)
    views,reason=recommend_views(X,input_kind='auto')
    assert views==('raw',)
    assert 'narrow' in reason['reason']


def test_signal_views_proposed_when_windows_known():
    t=np.linspace(0,2*np.pi,64)
    X=np.array([np.sin(t+i*.01) for i in range(50)])
    views,_=recommend_views(X,input_kind='signal_window')
    assert 'raw' in views and 'fft' in views and len(views)>1


def test_group_tuning_split_is_disjoint():
    X=np.random.default_rng(5).normal(size=(120,2));y=X[:,0]
    g=np.repeat(np.arange(20),6)
    t,v=training_validation_indices(X,y,'regression',2,groups=g)
    assert not set(g[t])&set(g[v])


def test_chronological_inner_holdout():
    X=np.zeros((100,1));y=np.arange(100)
    t,v=training_validation_indices(X,y,'regression',2,chronological=True)
    assert np.max(t)<np.min(v)


def test_actual_optuna_hyperparameter_search_and_reports(tmp_path):
    pytest.importorskip('optuna')
    rng=np.random.default_rng(123)
    X=rng.uniform(-2,2,size=(150,2))
    noiseless=1.5*X[:,0]**2+0.4*X[:,1]
    y=noiseless+rng.normal(0,.05,len(X))
    s=WorkbenchSettings(backend_names=('adaptive',),views=('auto',),
        adaptive_trials=12,adaptive_seconds=12,adaptive_top_k=4,
        max_rows=500,profile_repeats=5,seed=9)
    eng=Workbench(s).fit(X,y,ground_truth=noiseless)
    assert eng.effective_views_==('raw',)
    assert 2<=len(eng.adaptive_trials_)<=12  # soft wall budget can end before all trials
    assert len({r['family'] for r in eng.adaptive_trials_ if r['state']=='COMPLETE'})>=2
    assert any(c.label.startswith('tuned:') for c in eng.candidates)
    assert all(c.estimator is not None for c in eng.candidates)
    assert eng.test_error_<1
    eng.save(tmp_path)
    assert (tmp_path/'adaptive_tuning_trials.csv').exists()
    assert (tmp_path/'adaptive_search_summary.json').exists()
    h=pd.read_csv(tmp_path/'adaptive_tuning_trials.csv')
    assert h['params'].str.contains('alpha|depth|estimators').any()
    report=json.loads((tmp_path/'summary.json').read_text())
    assert report['effective_views']==['raw']
    assert len(report['adaptive_runs'])==1
    from joblib import load
    deployed=load(tmp_path/'selected_model.joblib')
    assert len(deployed.predict(X[:8]))==8


def test_tuning_rejects_group_leakage(tmp_path):
    pytest.importorskip('optuna')
    rng=np.random.default_rng(31)
    X=rng.normal(size=(120,2));y=X[:,0]+.2*rng.normal(size=120)
    groups=np.repeat(np.arange(20),6)
    eng=SearchEngine(Settings(backend_names=('adaptive',),views=('raw',),
        adaptive_trials=4,adaptive_seconds=8,adaptive_top_k=2)).fit(X,y,groups=groups)
    ids=eng.split_indices_
    assert not set(groups[ids['train']])&set(groups[ids['test']])
    assert not set(groups[ids['train']])&set(groups[ids['validation']])
    assert len(eng.adaptive_trials_)==4
