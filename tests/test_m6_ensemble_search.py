"""Experimental common-fold ensemble selection and safe fallback."""
import copy

import numpy as np
import pytest
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec, load_bundle
from paretosignal.automl.audits import summarize_run
from paretosignal.automl.confirmation import freeze_finalists


def settings(**overrides):
    values=dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_ensemble=True,
        confirmation_repeats=1,ensemble=True,selection_tolerance=0,selection_mode='accuracy',
        time_budget_s=60,trial_timeout_s=15,max_trials=12,shortlist_size=5,finalists=3,folds=3,
        candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')],
        symbolic='off',signal_backends=False)
    values.update(overrides)
    return SearchSettings(**values)


def test_ensemble_confirmation_requires_explicit_supported_settings():
    settings().validate()
    for changed in (dict(confirmation_mode='off'),dict(ensemble=False),dict(selection_mode='preferences'),dict(finalists=1)):
        with pytest.raises(ValueError,match='ensemble confirmation'):
            settings(**changed).validate()
    with pytest.raises(ValueError,match='Common confirmation'):
        settings(confirmation_ensemble=False).validate()


def test_cli_exposes_ensemble_confirmation_only_by_explicit_flag():
    from paretosignal.automl.cli import parser
    args=['train','--data','input.csv','--goal','classify','--out','result']
    assert parser().parse_args(args).confirmation_ensemble is False
    assert parser().parse_args(args+['--confirmation-ensemble']).confirmation_ensemble is True


def test_freeze_keeps_accuracy_leader_and_frozen_ensemble():
    def item(trial,loss,family,spec=True):
        return {'spec':spec,'row':{'trial':trial,'loss':loss,'family':family,'status':'complete',
                'feasible':True,'export_verified':True,'stage':'ensemble' if family=='ensemble' else 'anchor'}}
    candidates=[item(0,-.5,'baseline'),item(1,-.9,'model'),item(2,-.7,'ensemble',None)]
    assert [x['row']['trial'] for x in freeze_finalists(candidates,limit=2,ensemble_trial=2)]==[1,2]
    assert [x['row']['trial'] for x in freeze_finalists(candidates,limit=3,ensemble_trial=2)]==[1,2,0]
    candidates[2]['row']['loss']=-.99
    assert [x['row']['trial'] for x in freeze_finalists(candidates,limit=2,ensemble_trial=2)]==[1,2]


def test_real_search_confirms_frozen_ensemble_on_common_folds(tmp_path):
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings()).fit(X,y)
    report=model.report_; confirmation=report['confirmation']
    assert confirmation['status']=='complete',confirmation
    assert confirmation['freeze_rule']=='ensemble_v1'
    ensemble=next(row for row in model.leaderboard_ if row['family']=='ensemble')
    assert ensemble['trial'] in confirmation['frozen_trials']
    attempt=next(row for row in confirmation['attempts'] if row['trial']==ensemble['trial'])
    assert attempt['nested_evidence']['weight_selection']=='inner_oof_only'
    assert attempt['fold_scores']==[row['score'] for row in attempt['nested_evidence']['folds']]
    assert report['search']['n_trials']<=settings().max_trials
    audit=summarize_run(report,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified',audit['selection']['confirmation_audit']
    assert audit['selection']['selection_policy_satisfied'] is True
    altered=copy.deepcopy(report)
    row=next(row for row in altered['confirmation']['attempts'] if row['trial']==ensemble['trial'])
    row['nested_evidence']['folds'][0]['weights']=[1,0]
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered_trace=copy.deepcopy(model.leaderboard_)
    next(row for row in altered_trace if row['trial']==ensemble['trial'])['params']['members'][0]='different.recipe'
    assert summarize_run(report,altered_trace,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    path=model.save(tmp_path/'model')
    np.testing.assert_array_equal(model.predict(X),load_bundle(path).predict(X))
    import json
    saved_report=json.loads((path/'report.json').read_text())
    saved_trace=json.loads((path/'search_trace.json').read_text())
    assert summarize_run(saved_report,saved_trace)['selection']['confirmation_audit']['status']=='verified'


def test_selected_ensemble_refits_and_saved_audit_verifies(tmp_path):
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=24)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings()).fit(X,y)
    report=model.report_; confirmation=report['confirmation']
    assert confirmation['status']=='complete' and report['selected_pipeline']['family']=='ensemble',confirmation
    assert confirmation['ensemble_refit']['accepted'] and confirmation['ensemble_refit']['export_verified']
    assert confirmation['ensemble_refit']['member_fit_starts']=={
        'inner':confirmation['ensemble_refit']['inner_member_fits'], 'full':confirmation['ensemble_refit']['full_member_refits']}
    assert 'may differ from the delivered refit weights' in report['validation_metrics_note']
    assert report['search']['n_trials']<=settings().max_trials
    audit=summarize_run(report,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified',audit['selection']['confirmation_audit']
    from paretosignal.studio.job import public_result
    shown=next(row for row in public_result(model,'test',audit)['leaderboard'] if row['selected'])
    assert shown['resource_measurement']=='delivered_refit' and shown['model_bytes']==report['model_bytes']
    assert shown['latency_ms_per_row']==report['latency_ms_per_row']
    altered=copy.deepcopy(report);altered['confirmation']['ensemble_refit']['weights']=[1,0]
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['confirmation']['ensemble_refit']['model_bytes']+=1
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['task']['max_model_mb']=1e-12
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    saved=model.save(tmp_path/'ensemble')
    np.testing.assert_array_equal(model.predict(X),load_bundle(saved).predict(X))
    import json
    saved_report=json.loads((saved/'report.json').read_text());trace=json.loads((saved/'search_trace.json').read_text())
    assert summarize_run(saved_report,trace)['selection']['confirmation_audit']['status']=='verified'


@pytest.mark.parametrize('failed_operation',['confirm_frozen_ensemble','refit_frozen_ensemble'])
def test_failed_ensemble_confirmation_or_refit_restores_discovery(monkeypatch,failed_operation):
    from paretosignal.automl.resources import BoundedWorker
    original=BoundedWorker.run
    def failing(self,request,**kwargs):
        if request.get('op')==failed_operation:
            return {'status':'timeout','error':'Injected timeout','elapsed_s':0.0}
        return original(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',failing)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=24)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings()).fit(X,y)
    report=model.report_
    assert report['confirmation']['status']=='fallback',report['confirmation']
    assert report['validation_score_kind']=='selection_cv'
    eligible=[row for row in model.leaderboard_ if row['status']=='complete' and row['stage']!='screen' and row['feasible']]
    assert report['validation_score']==pytest.approx(max(row['score'] for row in eligible))
    assert report['search']['n_trials']<=settings().max_trials
    assert report['search']['n_failed']>=1
    if failed_operation=='refit_frozen_ensemble':
        assert report['confirmation']['ensemble_refit']['status']=='timeout'


def test_infeasible_confirmed_ensemble_refit_restores_discovery(monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    original=BoundedWorker.run
    def oversized(self,request,**kwargs):
        result=original(self,request,**kwargs)
        if request.get('op')=='refit_frozen_ensemble' and result['status']=='complete':
            result['model_bytes']=2*1024*1024
        return result
    monkeypatch.setattr(BoundedWorker,'run',oversized)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=24)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid',max_model_mb=1)
    model=AutoML(task,settings()).fit(X,y)
    report=model.report_;refit=report['confirmation']['ensemble_refit']
    assert refit['status']=='complete' and refit['accepted'] is False
    assert report['confirmation']['status']=='fallback' and report['validation_score_kind']=='selection_cv'
    assert report['search']['n_failed']>=1 and report['search']['n_trials']<=settings().max_trials


@pytest.mark.parametrize('split',['group','time'])
def test_common_ensemble_confirmation_respects_group_and_time(split):
    rng=np.random.default_rng(14);X=rng.normal(size=(120,5))
    if split=='group':
        from paretosignal.automl import SearchSettings
        y=X[:,0]+rng.normal(size=120)*.2;groups=np.repeat(np.arange(30),4);times=None
        config=settings(candidate_ids=[f'regression.tabular.raw.{name}' for name in ('ridge','huber','decision_tree','random_forest')])
        task=TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='group')
    else:
        y=np.tile([0,1],60);X[:,0]+=y;groups=None;times=np.arange(120)
        config=settings();task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='time',gap=1)
    model=AutoML(task,config).fit(X,y,groups=groups,times=times)
    evidence=model.report_['confirmation']
    assert evidence['status']=='complete',evidence
    assert evidence['ensemble_candidate_status']=='frozen'
    attempt=next(row for row in evidence['attempts'] if 'nested_evidence' in row)
    for outer in attempt['nested_evidence']['folds']:
        for inner in outer['inner_membership']:
            if split=='group':
                assert set(groups[inner['train']]).isdisjoint(groups[inner['validation']])
            else:
                assert max(inner['train'])+1 < min(inner['validation'])
    audit=summarize_run(model.report_,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified',audit['selection']['confirmation_audit']
