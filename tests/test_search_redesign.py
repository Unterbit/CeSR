from types import SimpleNamespace
import json
import numpy as np
import pytest
import sympy as sp
from sklearn.metrics import mean_squared_error

from paretosignal.automl.scheduling import promote_research_candidates
from paretosignal.automl.symbolic import RationalEquationRegressor, SparseEquationRegressor, PortableEquation
from paretosignal.automl.registry import list_pipelines, get_pipeline
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.cortex.probe_research import ProfiledProbeResearchPolicy
from forge.benchmark import build_config


def specs(*ids):
    return [SimpleNamespace(id=i) for i in ids]


def test_promotion_preserves_anchors_exploration_and_size():
    shortlist=specs('anchor1','anchor2','ordinary1','ordinary2','explore1','explore2')
    available=shortlist+specs('recommended','not_allowed')
    result,promoted=promote_research_candidates(shortlist,available,shortlist[:2],['recommended'],
        exploration_fraction=.25,preserve_ids=['ordinary1'],limit=6)
    ids=[s.id for s in result]
    assert promoted==['recommended'] and ids[:3]==['anchor1','anchor2','recommended']
    assert {'ordinary1','explore1','explore2'} <= set(ids) and 'ordinary2' not in ids
    assert len(ids)==len(set(ids))==6
    unchanged,promoted=promote_research_candidates(shortlist,available,shortlist[:2],['unavailable'],limit=6)
    assert unchanged==shortlist and not promoted


def test_promotion_never_removes_the_only_exploration_slots():
    shortlist=specs('anchor','explore1','explore2')
    result,promoted=promote_research_candidates(shortlist,shortlist+specs('new'),shortlist[:1],['new'],
                                                exploration_fraction=.5,limit=3)
    assert result==shortlist and not promoted


def test_rational_equation_recovers_ratio_and_exports_piecewise_semantics():
    rng=np.random.default_rng(911)
    X=np.column_stack([rng.uniform(-3,3,240),rng.uniform(.3,3,240)])
    y=2+3*X[:,0]/X[:,1]
    train=np.arange(170);test=np.arange(170,240)
    rational=RationalEquationRegressor(alpha=.00001,max_terms=4,nonlinear=False).fit(X[train],y[train])
    sparse=SparseEquationRegressor(alpha=.00001,max_terms=4,nonlinear=False).fit(X[train],y[train])
    assert mean_squared_error(y[test],rational.predict(X[test])) < .01*mean_squared_error(y[test],sparse.predict(X[test]))
    assert any(rational.terms_[i][0]=='ratio' for i in rational.selected_)
    exported=PortableEquation(sp.sympify(rational.equation_text()),2).fit(X[train])
    near_zero=np.array([[1.,0.],[1.,1e-10],[1.,-1e-10],[2.,1.]])
    np.testing.assert_allclose(exported.predict(near_zero),rational.predict(near_zero),rtol=1e-9,atol=1e-7)


def test_rational_family_is_explicit_and_forge_arms_match():
    identifier='regression.tabular.raw.rational_equation'
    assert identifier not in {s.id for s in list_pipelines('regression','tabular')}
    assert identifier in {s.id for s in list_pipelines('regression','tabular',include_experimental_equations=True)}
    assert get_pipeline(identifier).family=='rational_equation'
    with pytest.raises(ValueError,match='local research'):
        build_config({'format':1,'datasets':[{'name':'example'}]},'history',profiled_probe_research_cortex=True)
    cfg=build_config({'format':1,'datasets':[{'name':'example'}]},'history',research_cortex_package='policy',
                     research_cortex_keys='keys',profiled_probe_research_cortex=True,experimental_equations=True)
    arms={v['name']:v for v in cfg['variants']}
    assert arms['profiled_probe_cortex']['cortex_mode']=='profiled_probe_research'
    assert arms['profiled_probe_cortex']['settings']==arms['cold']['settings']
    assert arms['cold']['settings']['experimental_equations'] is True
    with pytest.raises(ValueError,match='Experimental equation'):
        SearchSettings(experimental_equations='yes').validate()


def test_profiled_probe_falls_back_and_respects_lineage_exclusions():
    from paretosignal.cortex.probe_research import ProbeResearchPolicy
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    linear='classification.tabular.raw.logistic';tree='classification.tabular.raw.extra_trees';other='classification.tabular.raw.lightgbm'
    entries=[{'lineage':f'source{i}','task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid','folds':3,
              'pipelines':[{'pipeline_id':linear,'rank':20 if i<4 else 80},
                           {'pipeline_id':tree,'rank':80 if i<4 else 20},
                           {'pipeline_id':other,'rank':90 if i<4 else 10}]} for i in range(8)]
    probes=[{'pipeline_id':linear,'stage':'anchor','status':'complete','fold_count':3,'loss':.4},
            {'pipeline_id':tree,'stage':'anchor','status':'complete','fold_count':3,'loss':.2}]
    base=ProbeResearchPolicy.__new__(ProbeResearchPolicy);base._bytes=json.dumps({'entries':entries}).encode()
    policy=ProfiledProbeResearchPolicy.__new__(ProfiledProbeResearchPolicy);policy._bytes=base._bytes
    expected,_=base.recommend_after_probes(task,[other],probes,folds=3)
    actual,_=policy.recommend_after_probes(task,[other],probes,folds=3)
    assert actual==expected
    actual,_=policy.recommend_after_probes(task,[other],probes,folds=3,
                                           excluded_lineages=['source0','source1','source2'])
    assert not actual


def test_profile_refinement_requires_predictive_leave_one_lineage_out_evidence():
    p='regression.tabular.raw.';entries=[]
    for i in range(20):
        sign=1 if i%2 else -1;size=i+2
        entries.append({'lineage':f's{i}','task':'regression','input_kind':'tabular','metric':'rmse','split':'iid','folds':3,
            'profile':{'rows_log2_bin':size,'features_log2_bin':3,'missing_bin':0,'imbalance_bin':None},
            'pipelines':[{'pipeline_id':p+'ridge','rank':15 if sign>0 else 85},
                         {'pipeline_id':p+'extra_trees','rank':85 if sign>0 else 15},
                         {'pipeline_id':p+'xgboost','rank':max(0,min(100,15+3*size+20*sign))}]})
    policy=ProfiledProbeResearchPolicy.__new__(ProfiledProbeResearchPolicy);policy._bytes=json.dumps({'entries':entries}).encode()
    probes=[{'pipeline_id':p+'ridge','stage':'anchor','status':'complete','fold_count':3,'loss':1},
            {'pipeline_id':p+'extra_trees','stage':'anchor','status':'complete','fold_count':3,'loss':.5}]
    task=TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='iid')
    prior,info=policy.recommend_after_probes(task,[p+'xgboost'],probes,folds=3,profile={'n_rows':2**10,'n_features':8})
    assert prior[p+'xgboost']['meta_model']=='profiled_probe'
    assert prior[p+'xgboost']['profile_loo_mse'] < .9*prior[p+'xgboost']['profile_loo_baseline_mse']
    assert info['profile_refined_candidates']==1


def test_default_boosting_recipe_does_not_enqueue_invalid_tuning_choices():
    from paretosignal.automl.experience_params import valid_enqueued_parameters
    from paretosignal.automl.registry import default_parameters
    spec=get_pipeline('regression.tabular.raw.gradient_boosting')
    recipe=default_parameters(spec,{'n_features':3})
    assert recipe['max_depth'] is None
    values=valid_enqueued_parameters(spec,recipe,{'n_features':3})
    assert spec.id+':max_depth' not in values
    assert spec.id+':n_estimators' in values
