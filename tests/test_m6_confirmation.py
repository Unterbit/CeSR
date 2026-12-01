"""Common-fold confirmation freezes candidates and refuses partial evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

from paretosignal.automl.confirmation import confirmation_protocol, evaluate_confirmation, freeze_finalists
from paretosignal.automl.validation import make_splits


def candidate(trial, loss, family='model', stage='anchor'):
    return {'spec':SimpleNamespace(id=str(trial)), 'row':{'trial':trial, 'pipeline_id':str(trial),
        'family':family, 'status':'complete', 'feasible':True, 'export_verified':True,
        'stage':stage, 'score':-loss, 'loss':loss}}


def test_finalist_set_is_frozen_and_baseline_is_retained():
    rows = [candidate(0,-.5,'baseline'),candidate(1,-.9),candidate(2,-.8),candidate(3,-1.,stage='screen')]
    rows[3]['row']['export_verified'] = False
    frozen = freeze_finalists(rows,limit=2)
    assert [x['row']['trial'] for x in frozen] == [1,0]
    assert rows[1]['row']['score'] == .9


def test_preference_finalists_protect_accuracy_and_provisional_winners():
    rows = [candidate(0,-.5,'baseline'),candidate(1,-.9),candidate(2,-.8),candidate(3,-.7)]
    assert [x['row']['trial'] for x in freeze_finalists(rows,limit=2,preferred_trial=3)] == [1,3]
    assert [x['row']['trial'] for x in freeze_finalists(rows,limit=3,preferred_trial=3)] == [1,3,0]
    assert [x['row']['trial'] for x in freeze_finalists(rows,limit=2,preferred_trial=1)] == [1,0]
    with pytest.raises(ValueError,match='not eligible'):
        freeze_finalists(rows,limit=2,preferred_trial=99)


def test_revalidated_incumbent_is_protected_or_confirmation_falls_back():
    rows = [candidate(0,-.5,'baseline'),candidate(1,-.9),candidate(2,-.8),candidate(3,-.7)]
    assert [x['row']['trial'] for x in freeze_finalists(rows,limit=2,incumbent_trial=3)] == [1,3]
    assert [x['row']['trial'] for x in freeze_finalists(rows,limit=3,preferred_trial=2,incumbent_trial=3)] == [1,2,3]
    with pytest.raises(ValueError,match='Insufficient slots'):
        freeze_finalists(rows,limit=2,preferred_trial=2,incumbent_trial=3)


def test_audit_accepts_only_the_confirmed_weighted_tradeoff():
    import copy
    from paretosignal.automl.audits import audit_common_confirmation
    from paretosignal.automl.confirmation import paired_loss_differences
    y=np.tile([0,1],30)
    _,validation=make_splits(y,'classification',folds=3,seed=42,split='iid')
    protocol=confirmation_protocol(y,'classification',split='iid',folds=3,seed=42,repeats=1,
                                   exclude_memberships=[validation['membership']])[0]
    protocol={**protocol,'membership':[{'fold':i,'train':a.tolist(),'validation':b.tolist()}
                                      for i,(a,b) in enumerate(protocol['pairs'])]}
    rows=[candidate(1,-.9)['row'],candidate(2,-.89)['row']]
    for row,latency in zip(rows,[10.,1.]):
        row.update(params={},latency_ms_per_row=latency,model_bytes=1000)
    frozen=[{'row':row} for row in rows]
    attempts=[{'trial':row['trial'],'repeat':0,'split_sha256':protocol['split_sha256'],
               'status':'complete','fold_scores':[score]*3} for row,score in zip(rows,[.9,.85])]
    evidence=evaluate_confirmation(frozen,[protocol],attempts,metric='accuracy')
    evidence.update(protocols=[protocol],attempts=attempts,frozen_trials=[1,2],freeze_rule='preference_v1',
                    selected_trial=2,paired_loss_differences=paired_loss_differences(evidence['candidates'],2,metric='accuracy'))
    report={'metric':'accuracy','settings':{'selection_mode':'preferences','objective_weights':{'accuracy':0,'latency':100,'size':0},
             'accuracy_guardrail':.1,'max_trials':4,'finalists':2},'confirmation':evidence,
            'selected_pipeline':{'trial':2,'pipeline_id':'2','params':{}},'validation_score':.85,
            'validation':validation,'profile':{'n_rows':len(y)},'task':{'task':'classification'}}
    assert audit_common_confirmation(report,rows,discovery_trials=2)['status']=='verified'
    bogus_loss=copy.deepcopy(rows);bogus_loss[1]['loss']=-99
    assert audit_common_confirmation(report,bogus_loss,discovery_trials=2)['status']=='verified'
    altered=copy.deepcopy(report);altered['settings']['accuracy_guardrail']=.01
    assert audit_common_confirmation(altered,rows,discovery_trials=2)['status']=='failed'
    missing=copy.deepcopy(rows);missing[1]['latency_ms_per_row']=None
    assert audit_common_confirmation(report,missing,discovery_trials=2)['status']=='failed'


def test_preference_confirmation_recomputes_policy_and_public_scores(tmp_path):
    import copy
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, TaskSpec, load_bundle
    from paretosignal.automl.audits import summarize_run
    from paretosignal.studio.job import public_result
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    settings=confirmation_settings(selection_mode='preferences',objective_weights={'accuracy':0,'latency':100,'size':0},
                                   accuracy_guardrail=1)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    report=model.report_; evidence=report['confirmation']
    assert evidence['status']=='complete' and evidence['freeze_rule']=='preference_v1'
    assert report['selection']['mode']=='preferences'
    audit=summarize_run(report,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified'
    assert audit['selection']['selection_policy_satisfied'] is True
    assert audit['selection']['guardrail']==report['selection']['guardrail']
    public=public_result(model,'test',audit)
    confirmed={row['trial']:row['score'] for row in evidence['candidates']}
    for row in public['leaderboard']:
        if row['trial'] in confirmed:
            assert row['confirmation_score']==confirmed[row['trial']]
        else:
            assert 'confirmation_score' not in row and 'preference_rank' not in row
    altered=copy.deepcopy(report);altered['confirmation']['freeze_rule']='unknown'
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['settings']['objective_weights']={'accuracy':0,'latency':0,'size':0}
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['confirmation']['selected_trial']=-1
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    saved=model.save(tmp_path/'preference-model')
    np.testing.assert_array_equal(model.predict(X),load_bundle(saved).predict(X))


def test_repeated_iid_protocol_and_group_time_boundaries():
    y=np.tile([0,1],60)
    _, discovery=make_splits(y,'classification',folds=3,seed=42,split='iid')
    repeats=confirmation_protocol(y,'classification',split='iid',folds=3,seed=42,repeats=2,
                                  exclude_digests=[discovery['split_sha256']])
    assert len(repeats)==2 and len({r['split_sha256'] for r in repeats})==2
    groups=np.repeat(np.arange(30),4)
    group=confirmation_protocol(y,'classification',split='group',folds=3,seed=42,repeats=2,groups=groups)
    for repeat in group:
        for train,valid in repeat['pairs']:
            assert set(groups[train]).isdisjoint(set(groups[valid]))
    times=np.arange(len(y))
    _, time_discovery=make_splits(y,'classification',folds=3,seed=42,split='time',times=times,gap=2)
    time=confirmation_protocol(y,'classification',split='time',folds=3,seed=42,repeats=2,times=times,gap=2,
                               exclude_digests=[time_discovery['split_sha256']],exclude_memberships=[time_discovery['membership']])
    assert len(time)==2 and [p['time_test_size'] for p in time]==[20,10]
    for repeat in time:
        assert repeat['rule']=='rolling_origin'
        for train,valid in repeat['pairs']:
            assert max(train)+2 < min(valid) and max(times[train]) < min(times[valid])
    tiny_y=np.tile([0,1],4)
    with pytest.raises(ValueError,match='No valid confirmation'):
        confirmation_protocol(tiny_y,'classification',split='time',folds=3,seed=42,repeats=2,times=np.arange(8))


def test_balanced_group_classification_has_distinct_confirmation_partitions():
    y=np.tile([0,1],60);groups=np.repeat(np.arange(30),4)
    _, discovery=make_splits(y,'classification',folds=3,seed=42,split='group',groups=groups)
    kwargs=dict(split='group',folds=3,seed=42,repeats=2,groups=groups,
                exclude_digests=[discovery['split_sha256']],exclude_memberships=[discovery['membership']])
    protocols=confirmation_protocol(y,'classification',**kwargs)
    again=confirmation_protocol(y,'classification',**kwargs)
    assert len(protocols)==2
    assert len({p['split_sha256'] for p in protocols})==2
    assert [p['split_sha256'] for p in protocols]==[p['split_sha256'] for p in again]
    for protocol in protocols:
        for train,valid in protocol['pairs']:
            assert set(groups[train]).isdisjoint(set(groups[valid]))
            assert set(y[train])==set(y[valid])=={0,1}
    _, after=make_splits(y,'classification',folds=3,seed=42,split='group',groups=groups)
    assert after['membership']==discovery['membership']


def test_group_regression_confirmation_shuffles_whole_groups():
    y=np.linspace(-1,1,120);groups=np.repeat(np.arange(30),4)
    _, discovery=make_splits(y,'regression',folds=3,seed=42,split='group',groups=groups)
    protocols=confirmation_protocol(y,'regression',split='group',folds=3,seed=42,repeats=2,groups=groups,
                                    exclude_digests=[discovery['split_sha256']],exclude_memberships=[discovery['membership']])
    assert len(protocols)==2 and all(p['rule']=='shuffled_groups' for p in protocols)
    assert len({p['split_sha256'] for p in protocols})==2
    for p in protocols:
        for train,valid in p['pairs']:
            assert set(groups[train]).isdisjoint(set(groups[valid]))


def test_time_confirmation_respects_equal_timestamps_and_rejects_missing_classes():
    y=np.tile([0,1],60);times=np.repeat(np.arange(60),2)
    protocols=confirmation_protocol(y,'classification',split='time',folds=3,seed=42,repeats=2,times=times,gap=1)
    for p in protocols:
        for train,valid in p['pairs']:
            assert max(train)+1 < min(valid)
            assert max(times[train]) < min(times[valid])
    y=np.r_[np.zeros(90),np.ones(30)]
    with pytest.raises(ValueError,match='No valid confirmation'):
        confirmation_protocol(y,'classification',split='time',folds=3,seed=42,repeats=2,times=np.arange(120))


def test_discovery_split_defaults_remain_unchanged():
    y=np.linspace(-1,1,120);groups=np.repeat(np.arange(30),4)
    _,before=make_splits(y,'regression',folds=3,seed=42,split='group',groups=groups)
    confirmation_protocol(y,'regression',split='group',folds=3,seed=42,repeats=2,groups=groups,
                          exclude_memberships=[before['membership']])
    _,after=make_splits(y,'regression',folds=3,seed=42,split='group',groups=groups)
    assert before['membership']==after['membership'] and before['split_sha256']==after['split_sha256']


def test_reordered_folds_do_not_fabricate_a_new_protocol(monkeypatch):
    from paretosignal.automl import confirmation
    y=np.tile([0,1],30)
    pairs,original=make_splits(y,'classification',folds=3,seed=42,split='iid')
    reordered=list(reversed(pairs))
    membership=[{'fold':i,'train':a.tolist(),'validation':b.tolist()} for i,(a,b) in enumerate(reordered)]
    monkeypatch.setattr(confirmation,'make_splits',lambda *args,**kwargs:
        (reordered,{'folds':3,'split_sha256':'different-ordered-hash','membership':membership}))
    with pytest.raises(ValueError,match='No valid confirmation'):
        confirmation.confirmation_protocol(y,'classification',split='iid',folds=3,seed=42,repeats=1,
                                           exclude_memberships=[original['membership']])


def test_confirmation_requires_all_candidates_on_all_identical_folds():
    frozen=[candidate(1,-.8),candidate(2,-.7)]
    protocols=[{'repeat':0,'folds':2,'split_sha256':'a'}, {'repeat':1,'folds':2,'split_sha256':'b'}]
    attempts=[{'trial':item['row']['trial'],'repeat':p['repeat'],'split_sha256':p['split_sha256'],
               'status':'complete','fold_scores':[.7,.9]} for item in frozen for p in protocols]
    result=evaluate_confirmation(frozen,protocols,attempts,metric='accuracy')
    assert result['status']=='complete' and result['candidates'][0]['score']==pytest.approx(.8)
    assert evaluate_confirmation(frozen,protocols,attempts[:-1],metric='accuracy')['status']=='fallback'
    assert evaluate_confirmation(frozen,protocols,attempts+[attempts[0]],metric='accuracy')['reason']=='duplicate_confirmation_record'
    invalid=[dict(row) for row in attempts];invalid[0]['split_sha256']='wrong'
    assert evaluate_confirmation(frozen,protocols,invalid,metric='accuracy')['reason']=='failed_or_incomparable_confirmation'
    invalid[0]['split_sha256']='a';invalid[0]['fold_scores']=[.7,float('nan')]
    assert evaluate_confirmation(frozen,protocols,invalid,metric='accuracy')['status']=='fallback'


def confirmation_settings(**overrides):
    from paretosignal.automl import SearchSettings
    settings = dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_repeats=2,
                    time_budget_s=40,trial_timeout_s=10,max_trials=9,shortlist_size=5,finalists=2,folds=3,
                    candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')],
                    symbolic='off',signal_backends=False,ensemble=False,selection_tolerance=0)
    settings.update(overrides)
    return SearchSettings(**settings)


def test_real_confirmation_selects_only_complete_common_cv(tmp_path):
    import copy
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, TaskSpec, load_bundle
    from paretosignal.automl.audits import summarize_run
    from paretosignal.studio.job import public_result
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    settings=confirmation_settings()
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    report=model.report_; evidence=report['confirmation']
    assert evidence['status']=='complete' and len(evidence['protocols'])==2
    assert evidence['requested_repeats']==evidence['effective_repeats']==2
    assert len(evidence['attempts'])==4 and report['search']['n_trials']<=settings.max_trials
    assert all(p['split_sha256'] != report['validation']['split_sha256'] for p in evidence['protocols'])
    assert report['validation_score_kind']=='confirmation_cv'
    selected=next(x for x in evidence['candidates'] if x['trial']==report['selected_pipeline']['trial'])
    assert selected['score']==pytest.approx(report['validation_score'])
    assert selected['loss']==min(x['loss'] for x in evidence['candidates'])
    assert 'discovery-CV' in report['validation_metrics_note']
    audit=summarize_run(report,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified'
    assert audit['selection']['selection_policy_satisfied'] is True
    assert 'separate confirmation folds' in next(item['detail'] for item in audit['findings'] if item['code']=='independent_evaluation')
    legacy=copy.deepcopy(report);legacy['confirmation'].pop('aggregation',None)
    for protocol in legacy['confirmation']['protocols']:
        protocol.pop('rule',None);protocol.pop('time_test_size',None)
    assert summarize_run(legacy,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    altered=copy.deepcopy(report);altered['confirmation']['attempts'][0]['fold_scores'][0] += .1
    tampered=summarize_run(altered,model.leaderboard_,model.routing_)
    assert tampered['selection']['confirmation_audit']['status']=='failed'
    assert tampered['selection']['selection_policy_satisfied'] is False
    altered=copy.deepcopy(report);altered['confirmation']['candidates'][0]['fold_scores'][0] += .1
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['selected_pipeline']['pipeline_id']='different.recipe'
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(report);altered['validation_score_kind']='selection_cv'
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    assert sum(row['selected'] for row in public_result(model,'test',audit)['leaderboard'])==1
    saved=model.save(tmp_path/'model')
    np.testing.assert_array_equal(model.predict(X),load_bundle(saved).predict(X))


def test_time_confirmation_uses_distinct_rolling_blocks():
    import copy
    from paretosignal.automl import AutoML, TaskSpec
    rng=np.random.default_rng(14);X=rng.normal(size=(120,5));y=np.tile([0,1],60)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='time',gap=1),
                 confirmation_settings()).fit(X,y,times=np.arange(len(y)))
    assert model.report_['confirmation']['status']=='complete'
    assert model.report_['validation_score_kind']=='confirmation_cv'
    assert model.report_['confirmation']['aggregation']=='unweighted_mean_of_all_recorded_fold_scores'
    for protocol in model.report_['confirmation']['protocols']:
        assert protocol['rule']=='rolling_origin'
        for fold in protocol['membership']:
            assert max(fold['train'])+1 < min(fold['validation'])
    from paretosignal.automl.audits import summarize_run
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    altered=copy.deepcopy(model.report_);altered['confirmation']['protocols'][0]['time_test_size'] += 1
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    altered=copy.deepcopy(model.report_);altered['confirmation']['aggregation']='weighted_by_rows'
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    import hashlib
    altered=copy.deepcopy(model.report_);protocol=altered['confirmation']['protocols'][0]
    protocol['membership'][0]['validation'].reverse()
    digest=hashlib.sha256(repr(protocol['membership']).encode()).hexdigest();protocol['split_sha256']=digest
    for attempt in altered['confirmation']['attempts']:
        if attempt['repeat']==protocol['repeat']:attempt['split_sha256']=digest
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'


def test_invalid_second_time_repeat_is_reported_as_reduced(monkeypatch):
    from paretosignal.automl import AutoML, TaskSpec, confirmation
    original=confirmation.make_splits
    def skip_small_block(*args,**kwargs):
        if kwargs.get('time_test_size') == 10:
            raise ValueError('synthetic invalid second block')
        return original(*args,**kwargs)
    monkeypatch.setattr(confirmation,'make_splits',skip_small_block)
    rng=np.random.default_rng(14);X=rng.normal(size=(120,5));y=np.tile([0,1],60)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='time',gap=1),
                 confirmation_settings()).fit(X,y,times=np.arange(len(y)))
    report=model.report_['confirmation']
    assert report['status']=='complete' and report['requested_repeats']==2 and report['effective_repeats']==1, report
    assert report['repeat_reduction_reason']=='invalid_duplicate_or_discovery_identical_split'


def test_group_regression_confirmation_runs_full_common_protocol():
    import copy
    from paretosignal.automl import AutoML, TaskSpec
    rng=np.random.default_rng(31);X=rng.normal(size=(120,5));y=X[:,0]-.3*X[:,1]+rng.normal(scale=.1,size=120)
    groups=np.repeat(np.arange(30),4)
    ids=[f'regression.tabular.raw.{name}' for name in ('ridge','decision_tree','huber','elastic_net','bayesian_ridge')]
    model=AutoML(TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='group'),
                 confirmation_settings(candidate_ids=ids)).fit(X,y,groups=groups)
    assert model.report_['confirmation']['status']=='complete'
    for protocol in model.report_['confirmation']['protocols']:
        assert protocol['rule']=='shuffled_groups'
        for fold in protocol['membership']:
            assert set(groups[fold['train']]).isdisjoint(set(groups[fold['validation']]))
    from paretosignal.automl.audits import summarize_run
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    altered=copy.deepcopy(model.report_);altered['confirmation']['protocols'][0]['rule']='seeded_folds'
    assert summarize_run(altered,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'


def test_group_confirmation_keeps_entities_disjoint():
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, TaskSpec
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    groups=np.repeat(np.arange(30),4)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='group'),
                 confirmation_settings()).fit(X,y,groups=groups)
    assert model.report_['confirmation']['status']=='complete'
    for protocol in model.report_['confirmation']['protocols']:
        for fold in protocol['membership']:
            assert set(groups[fold['train']]).isdisjoint(set(groups[fold['validation']]))


def test_failed_confirmation_never_mixes_evidence(monkeypatch):
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, TaskSpec
    from paretosignal.automl.resources import BoundedWorker
    from paretosignal.automl.audits import summarize_run
    original=BoundedWorker.run
    def fail_confirmation(self,request,**kwargs):
        if 'confirmation-' in self.dataset_path:
            return {'status':'timeout','elapsed_s':0.,'error':'synthetic timeout'}
        return original(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_confirmation)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),
                 confirmation_settings()).fit(X,y)
    report=model.report_
    assert report['confirmation']['status']=='fallback' and report['confirmation']['candidates']==[]
    assert report['search']['n_failed'] >= 1
    assert report['validation_score_kind']=='selection_cv'
    chosen=next(row for row in model.leaderboard_ if row['trial']==report['selected_pipeline']['trial'])
    assert chosen['score']==report['validation_score']
    audit=summarize_run(report,model.leaderboard_,model.routing_)
    assert any(item['code']=='confirmation_fallback' for item in audit['findings'])


def test_late_confirmation_error_restores_discovery_selection(monkeypatch):
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML, TaskSpec, confirmation
    def fail_after_selection(*args,**kwargs):
        raise ValueError('synthetic paired-evidence failure')
    monkeypatch.setattr(confirmation,'paired_loss_differences',fail_after_selection)
    X,y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),
                 confirmation_settings()).fit(X,y)
    report=model.report_; assert report['confirmation']['status']=='fallback'
    assert report['validation_score_kind']=='selection_cv'
    chosen=next(row for row in model.leaderboard_ if row['trial']==report['selected_pipeline']['trial'])
    assert report['validation_score']==chosen['score']
    assert report['selection']['selected_trial']==chosen['trial']


def test_confirmation_rejects_unsupported_combinations():
    with pytest.raises(ValueError,match='Common confirmation'):
        confirmation_settings(ensemble=True).validate()
    confirmation_settings(experience_mode='read_write',experience_path='fixture.sqlite3').validate()
    confirmation_settings(experience_mode='read_write',experience_path='fixture.sqlite3',meta_routing='neighbors').validate()
    confirmation_settings(experience_mode='read',experience_path='fixture.sqlite3',meta_routing='neighbors').validate()
    confirmation_settings(experience_mode='read',experience_path='fixture.sqlite3',resume_mode='warm_start').validate()
    for changed in (dict(experience_mode='read_write',experience_path='fixture.sqlite3',retain_checkpoints=True),):
        with pytest.raises(ValueError,match='Common confirmation'):
            confirmation_settings(**changed).validate()
    with pytest.raises(ValueError,match='Confirmation'):
        confirmation_settings(confirmation_repeats=4).validate()
