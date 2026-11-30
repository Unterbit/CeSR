import json
import sys
import types
import numpy as np
import pandas as pd
import pytest
import sympy as sp
from paretosignal.features import FeatureView
from paretosignal.auto_views import recommend_views
from paretosignal.evaluation import evaluate_search,majority_group_metrics,write_evaluation
from paretosignal.workbench import Workbench,WorkbenchSettings


def test_time_frequency_and_autocorrelation_capture_distinct_structure():
    t=np.arange(128)/128
    periodic=np.sin(2*np.pi*8*t);random=np.random.default_rng(4).normal(size=128)
    X=np.vstack([periodic,random,np.zeros(128)])
    a=FeatureView('autocorr').fit(X).transform(X);f=FeatureView('timefreq').fit(X).transform(X)
    assert a.shape==(3,12) and f.shape==(3,7) and np.isfinite(a).all() and np.isfinite(f).all()
    assert a[0,0]>a[1,0]
    views,_=recommend_views(X,input_kind='signal_window',max_views=7)
    assert {'raw','stats','fft','welch','autocorr','timefreq'}.issubset(views)


def test_catch22_optional_real_execution():
    pytest.importorskip('pycatch22')
    x=np.random.default_rng(4).normal(size=(3,128))
    values=FeatureView('catch22').fit(x).transform(x)
    assert values.shape==(3,22) and np.isfinite(values).all()


def test_nested_outer_search_never_mixes_subjects(tmp_path):
    rng=np.random.default_rng(19);g=np.repeat(np.arange(42),3);y=np.repeat(np.arange(42)%2,3)
    X=np.column_stack([y+rng.normal(0,.15,len(y)),rng.normal(size=len(y))])
    settings=WorkbenchSettings(task='classification',backend_names=('sklearn',),views=('raw',),
       input_kind='tabular',profile_repeats=3,positive_label='1',min_accuracy=.8,selection_policy='best_accuracy')
    result=evaluate_search(X,y,settings,groups=g,outer_folds=3,seed=21,group_metric=True)
    summary,folds,preds,membership=result
    assert summary['status']=='COMPLETED' and summary['outer_folds_completed']==3
    assert summary['outer_folds_with_performance_requirements']==3
    assert summary['outer_folds_meeting_requirements_on_point_estimates']==3
    assert len(preds)==len(y) and preds.row_index.nunique()==len(y)
    for fold,part in membership.groupby('fold'):
        a=part.loc[part.role=='outer_train','row_index'].to_numpy()
        b=part.loc[part.role=='outer_test','row_index'].to_numpy()
        assert not set(g[a])&set(g[b])
    assert all(json.loads(v)['n_groups']>0 for v in folds.outer_group_metrics)
    assert 'not a single final model' in summary['interpretation']
    dest=write_evaluation(tmp_path,result)
    assert (dest/'outer_fold_results.csv').exists() and (dest/'outer_membership.csv').exists()


def test_group_vote_rejects_inconsistent_targets_and_reports_ties():
    with pytest.raises(ValueError,match='multiple target labels'):
        majority_group_metrics([0,1],[0,1],['a','a'])
    result=majority_group_metrics([1,1,0,0],[1,0,0,0],['a','a','b','b'],1)
    assert result['ties']==1 and result['n_groups']==2


def test_multiseed_pysr_uses_distinct_seeds_and_exports_runs(tmp_path,monkeypatch):
    seeds=[]
    class FakePySR:
        def __init__(self,**kwargs):seeds.append(kwargs['random_state'])
        def fit(self,X,y):self.equations_=pd.DataFrame({'equation':['sin(x0)'],'complexity':[2]});return self
        def sympy(self,index=None):return sp.sin(sp.Symbol('x0'))
    monkeypatch.setitem(sys.modules,'pysr',types.SimpleNamespace(PySRRegressor=FakePySR))
    x=np.linspace(-2,2,120)[:,None];y=np.sin(x[:,0])
    e=Workbench(WorkbenchSettings(backend_names=('pysr',),views=('raw',),pysr_seed_count=2,seed=42,profile_repeats=3,strict_backends=True)).fit(x,y)
    assert seeds==[42,10015] and len(e.symbolic_runs_)==2
    assert all(r['status']=='COMPLETED' for r in e.symbolic_runs_)
    e.save(tmp_path);assert len(json.loads((tmp_path/'symbolic_search_runs.json').read_text()))==2


def test_nested_time_split_and_incomplete_failure_are_visible():
    x=np.arange(160,dtype=float)[:,None];y=x[:,0]**2
    s=WorkbenchSettings(backend_names=('bad_backend',),views=('raw',),split_strategy='chronological',embargo_rows=2,profile_repeats=3)
    summary,folds,_,membership=evaluate_search(x,y,s,outer_folds=3)
    assert summary['status']=='INCOMPLETE' and summary['outer_folds_completed']==0
    assert folds.status.eq('FAILED').all()
    for _,part in membership.groupby('fold'):
        assert part.loc[part.role=='outer_train','row_index'].max()+2<part.loc[part.role=='outer_test','row_index'].min()


def test_repeat_metadata_and_chronological_guard():
    X=np.random.default_rng(3).normal(size=(90,2));y=X[:,0]
    settings=WorkbenchSettings(backend_names=('bad_backend',),views=('raw',),profile_repeats=3)
    summary,folds,preds,membership=evaluate_search(X,y,settings,outer_folds=2,outer_repeats=2)
    assert summary['outer_folds_requested']==4 and len(folds)==4
    assert set(membership.repeat)=={1,2}
    with pytest.raises(ValueError,match='would be identical'):
        evaluate_search(X,y,WorkbenchSettings(split_strategy='chronological'),outer_repeats=2)


def test_group_holdout_finds_class_coverage_or_explains_impossibility():
    from paretosignal.engine import SearchEngine,Settings
    groups=np.repeat(np.arange(24),3);y=np.repeat(np.arange(24)%2,3);X=np.zeros((len(y),1))
    e=SearchEngine(Settings(task='classification',seed=21))
    tr,va,te=e._split(X,y,groups)
    assert all(set(y[idx])=={0,1} for idx in (tr,va,te))
    assert not set(groups[tr])&set(groups[va]) and not set(groups[tr])&set(groups[te])
    badgroups=np.repeat(np.arange(4),3);badlabels=np.repeat([0,0,1,1],3)
    with pytest.raises(ValueError,match='Could not form'):
        e._split(np.zeros((12,1)),badlabels,badgroups)


def test_multiseed_partial_failure_is_not_silenced(monkeypatch):
    class FlakyPySR:
        def __init__(self,**kwargs):self.seed=kwargs['random_state']
        def fit(self,X,y):
            if self.seed==42:raise RuntimeError('intentional failed seed')
            self.equations_=pd.DataFrame({'equation':['x0'],'complexity':[1]});return self
        def sympy(self,index=None):return sp.Symbol('x0')
    monkeypatch.setitem(sys.modules,'pysr',types.SimpleNamespace(PySRRegressor=FlakyPySR))
    X=np.linspace(-1,1,120)[:,None];y=X[:,0]
    e=Workbench(WorkbenchSettings(backend_names=('pysr',),views=('raw',),pysr_seed_count=2,profile_repeats=3)).fit(X,y)
    assert [r['status'] for r in e.symbolic_runs_]==['FAILED','COMPLETED']
    assert any('intentional failed seed' in error for error in e.errors)
    assert e.selected_.backend=='pysr'


def test_ecg200_parser_checks_finite_fixed_length(tmp_path):
    from scripts.eval_ecg200 import read_ts
    p=tmp_path/'small.ts';values=','.join(['0.5']*96)
    p.write_text('# header\n@univariate true\n@data\n'+values+':1\n'+values+':-1\n')
    x,y=read_ts(p);assert x.shape==(2,96) and set(y)=={'1','-1'}
    p.write_text('@data\n0.1,0.2:1\n')
    with pytest.raises(ValueError,match='96 finite'):read_ts(p)


def test_outer_evaluation_warns_when_requirements_not_met():
    rng=np.random.default_rng(91);X=rng.normal(size=(120,2));y=rng.integers(0,2,size=120)
    s=WorkbenchSettings(task='classification',backend_names=('sklearn',),views=('raw',),min_accuracy=1.,profile_repeats=3)
    summary,folds,_,_=evaluate_search(X,y,s,outer_folds=2,seed=8)
    assert summary['status']=='COMPLETED_WITH_WARNINGS'
    assert summary['outer_folds_missing_point_estimate_requirements']>0
    assert any(v==False for v in folds.outer_requirements_met)
