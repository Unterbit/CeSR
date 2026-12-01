"""Confirmation can save discovery evidence without saving confirmation scores."""
import json
import sqlite3

import numpy as np
import pytest
from sklearn.datasets import make_classification

from paretosignal.automl import AutoML, SearchSettings, TaskSpec
from paretosignal.automl.audits import summarize_run


def settings(path, **changes):
    values=dict(search_policy='adaptive_multifidelity',confirmation_mode='common_cv',confirmation_repeats=2,
        ensemble=False,selection_tolerance=0,time_budget_s=45,trial_timeout_s=12,max_trials=10,
        shortlist_size=5,finalists=2,folds=3,symbolic='off',signal_backends=False,
        experience_mode='read_write',experience_path=str(path),resume_mode='off',meta_routing='heuristic',
        lineage_id='synthetic-confirmation-development',
        candidate_ids=[f'classification.tabular.raw.{name}' for name in ('logistic','decision_tree','gaussian_nb','lda','qda')])
    values.update(changes);return SearchSettings(**values)


def data():
    return make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=21)


def assert_discovery_ledger(model,path):
    with sqlite3.connect(path) as db:
        run=db.execute('select status,settings_json from runs where run_id=?',(model.experience_run_id_,)).fetchone()
        assert run[0]=='complete' and json.loads(run[1])['confirmation_mode']=='common_cv'
        rows=db.execute('select attempt_no,status,evidence_kind,score from trials where run_id=?',
                        (model.experience_run_id_,)).fetchall()
        assert rows and db.execute('select count(*) from incumbents').fetchone()[0]==0
    by_trial={row['trial']:row for row in model.leaderboard_}
    assert all(kind in {'full_training_cv','screening_cv','not_evaluated','resource_only'} for _,_,kind,_ in rows)
    for trial,status,kind,score in rows:
        if status=='complete':
            assert score==pytest.approx(by_trial[trial]['score'])
            assert kind==('screening_cv' if by_trial[trial]['stage']=='screen' else 'full_training_cv')
    assert model.report_['experience']['incumbent']['decision']=='not_recorded_confirmation_selection'
    assert 'Confirmation scores' in model.report_['experience']['note']


def test_confirmation_saves_only_discovery_evidence(tmp_path):
    X,y=data();path=tmp_path/'experience.sqlite3'
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings(path)).fit(X,y)
    assert model.report_['confirmation']['status']=='complete'
    assert model.report_['validation_score_kind']=='confirmation_cv'
    assert_discovery_ledger(model,path)
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    attempts=model.report_['confirmation']['attempts']
    assert any(not np.isclose(np.mean(row['fold_scores']),model.leaderboard_[row['trial']]['score']) for row in attempts)


def test_failed_confirmation_still_saves_only_discovery_evidence(tmp_path,monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    original=BoundedWorker.run
    def fail_confirmation(self,request,**kwargs):
        if 'confirmation-' in self.dataset_path:
            return {'status':'timeout','error':'Injected timeout','elapsed_s':0.0}
        return original(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_confirmation)
    X,y=data();path=tmp_path/'experience.sqlite3'
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings(path)).fit(X,y)
    assert model.report_['confirmation']['status']=='fallback'
    assert model.report_['validation_score_kind']=='selection_cv'
    assert_discovery_ledger(model,path)


def test_existing_incumbent_is_not_changed_by_confirmation(tmp_path):
    X,y=data();path=tmp_path/'experience.sqlite3';task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    original=settings(path,confirmation_mode='off',confirmation_repeats=1)
    AutoML(task,original).fit(X,y)
    with sqlite3.connect(path) as db:
        before=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
        assert before
    model=AutoML(task,settings(path,confirmation_repeats=1)).fit(X,y)
    assert model.report_['confirmation']['status']=='complete'
    with sqlite3.connect(path) as db:
        after=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
    assert after==before
    assert model.report_['experience']['incumbent']['decision']=='not_recorded_confirmation_selection'


def test_warm_confirmation_revalidates_and_protects_existing_incumbent(tmp_path):
    X,y=data();path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    seed=settings(path,confirmation_mode='off',confirmation_repeats=1,finalists=3)
    AutoML(task,seed).fit(X,y)
    with sqlite3.connect(path) as db:
        before=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
        assert before
    warm=settings(path,confirmation_repeats=1,finalists=3,resume_mode='warm_start')
    model=AutoML(task,warm).fit(X,y)
    evidence=model.report_['confirmation'];incumbent=model.report_['experience']['incumbent']
    assert incumbent['prior_found'] and incumbent['revalidated']
    assert evidence['status']=='complete' and evidence['incumbent_trial'] in evidence['frozen_trials']
    assert evidence['freeze_rule']=='incumbent_v1'
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    bundle=model.save(tmp_path/'warm-model')
    report=json.loads((bundle/'report.json').read_text())
    trace=json.loads((bundle/'search_trace.json').read_text())
    routing=json.loads((bundle/'routing.json').read_text())
    assert summarize_run(report,trace,routing)['selection']['confirmation_audit']['status']=='verified'
    import copy
    changed=copy.deepcopy(model.report_);changed['confirmation']['incumbent_trial']=999
    assert summarize_run(changed,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='failed'
    with sqlite3.connect(path) as db:
        assert db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()==before


def test_warm_preference_confirmation_audits_required_finalists(tmp_path):
    X,y=data();path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    weights={'accuracy':20,'latency':60,'size':20}
    opts={'finalists':3,'selection_mode':'preferences','objective_weights':weights,'accuracy_guardrail':.1,
          'confirmation_repeats':1}
    AutoML(task,settings(path,confirmation_mode='off',**opts)).fit(X,y)
    model=AutoML(task,settings(path,resume_mode='warm_start',**opts)).fit(X,y)
    evidence=model.report_['confirmation']
    assert evidence['status']=='complete' and evidence['freeze_rule']=='preference_incumbent_v1'
    assert evidence['incumbent_trial'] in evidence['frozen_trials']
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'


def test_read_only_warm_confirmation_fallback_preserves_history(tmp_path,monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    X,y=data();path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    AutoML(task,settings(path,confirmation_mode='off',confirmation_repeats=1,finalists=3)).fit(X,y)
    def dump():
        with sqlite3.connect(path) as db:return list(db.iterdump())
    before=dump();original=BoundedWorker.run
    def fail_confirmation(self,request,**kwargs):
        if 'confirmation-' in self.dataset_path:
            return {'status':'timeout','error':'Injected timeout','elapsed_s':0.0}
        return original(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_confirmation)
    model=AutoML(task,settings(path,experience_mode='read',resume_mode='warm_start',
                               confirmation_repeats=1,finalists=3)).fit(X,y)
    assert model.report_['experience']['incumbent']['revalidated']
    assert model.report_['confirmation']['status']=='fallback'
    assert model.report_['validation_score_kind']=='selection_cv'
    assert model.experience_run_id_ is None and dump()==before


def test_authenticated_checkpoint_participates_in_common_confirmation(tmp_path,monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    X,y=data();path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    opts={'confirmation_repeats':1,'finalists':3,'retain_checkpoints':True}
    first=AutoML(task,settings(path,confirmation_mode='off',**opts)).fit(X,y)
    assert first.report_['experience']['incumbent']['checkpoint_status']=='saved'
    prior=first.report_['selected_pipeline']['id']
    assert first.report_['selected_pipeline']['family']!='baseline'
    with sqlite3.connect(path) as db:
        before=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
        receipt=before[0][3]
    real=BoundedWorker.run;verified_calls=[]
    def fail_discovery_prior(self,request,**kwargs):
        if request.get('op')=='verify_checkpoint':verified_calls.append(True)
        if (request.get('op')=='evaluate' and request.get('spec',{}).get('id')==prior and
                'confirmation-' not in str(self.dataset_path)):
            return {'status':'timeout','elapsed_s':.01,'error':'Injected discovery timeout'}
        return real(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_discovery_prior)
    model=AutoML(task,settings(path,resume_mode='warm_start',**opts)).fit(X,y)
    experience=model.report_['experience']['incumbent'];evidence=model.report_['confirmation']
    assert verified_calls and experience['reused'] and experience['checkpoint_status']=='verified'
    assert evidence['status']=='complete' and evidence['incumbent_trial'] in evidence['frozen_trials']
    audit=summarize_run(model.report_,model.leaderboard_,model.routing_)
    assert audit['selection']['confirmation_audit']['status']=='verified'
    from paretosignal.studio.job import public_result
    public=public_result(model,'fixture',audit)
    selected_row=next(row for row in model.leaderboard_ if row['trial']==model.report_['selected_pipeline']['trial'])
    if selected_row['stage']=='incumbent_reuse':
        assert 'restored from a verified private checkpoint' in public['explanation']
    from paretosignal.automl.artifacts import load_bundle
    bundle=model.save(tmp_path/'checkpoint-confirmed-model')
    assert np.array_equal(model.predict(X),load_bundle(bundle).predict(X))
    assert summarize_run(json.loads((bundle/'report.json').read_text()),
        json.loads((bundle/'search_trace.json').read_text()),json.loads((bundle/'routing.json').read_text()))['selection']['confirmation_audit']['status']=='verified'
    with sqlite3.connect(path) as db:
        assert db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()==before
    artifact=tmp_path/'experience.sqlite3.checkpoints'/receipt/'model.joblib'
    artifact.write_bytes(artifact.read_bytes()+b'corrupt');verified_calls.clear()
    fallback=AutoML(task,settings(path,resume_mode='warm_start',**opts)).fit(X,y)
    assert not verified_calls
    assert fallback.report_['experience']['incumbent']['checkpoint_status']=='invalid_or_unavailable'
    assert not fallback.report_['experience']['incumbent']['reused']


def test_read_only_confirmation_can_use_existing_checkpoint_without_writes(tmp_path,monkeypatch):
    from paretosignal.automl.resources import BoundedWorker
    X,y=data();path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    opts={'confirmation_repeats':1,'finalists':3,'retain_checkpoints':True}
    first=AutoML(task,settings(path,confirmation_mode='off',**opts)).fit(X,y)
    prior=first.report_['selected_pipeline']['id']
    assert first.report_['experience']['incumbent']['checkpoint_status']=='saved'
    def dump():
        with sqlite3.connect(path) as db:return list(db.iterdump())
    before=dump();real=BoundedWorker.run
    def fail_discovery_prior(self,request,**kwargs):
        if (request.get('op')=='evaluate' and request.get('spec',{}).get('id')==prior and
                'confirmation-' not in str(self.dataset_path)):
            return {'status':'timeout','elapsed_s':.01,'error':'Injected discovery timeout'}
        return real(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_discovery_prior)
    model=AutoML(task,settings(path,experience_mode='read',resume_mode='warm_start',**opts)).fit(X,y)
    assert model.report_['experience']['incumbent']['reused']
    assert model.report_['confirmation']['status']=='complete'
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    assert model.experience_run_id_ is None and dump()==before


def test_experience_write_failure_continues_cold_with_warning(tmp_path,monkeypatch):
    from paretosignal.automl.experience import ExperienceStore
    def fail(*args,**kwargs):
        raise sqlite3.OperationalError('Injected write failure')
    monkeypatch.setattr(ExperienceStore,'begin_run',fail)
    X,y=data();path=tmp_path/'experience.sqlite3'
    model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),
                 settings(path,confirmation_repeats=1)).fit(X,y)
    assert model.report_['confirmation']['status']=='complete'
    assert any('Experience unavailable' in warning for warning in model.report_['warnings'])
    assert model.experience_run_id_ is None


def test_neighbor_confirmation_uses_frozen_prior_and_respects_exclusions(tmp_path):
    path=tmp_path/'experience.sqlite3';task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    source_X,source_y=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=7)
    source=settings(path,confirmation_mode='off',confirmation_repeats=1,lineage_id='fixture-source')
    prior=AutoML(task,source).fit(source_X,source_y)
    assert sum(row['status']=='complete' and row['stage']!='screen' for row in prior.leaderboard_)>=2
    from paretosignal.automl.experience import ExperienceStore
    legacy={'schema_version':1,'evidence':'training_cv','task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid',
        'profile':{'fingerprint':'a'*64,'source_group':'legacy-unknown','n_rows':120,'n_features':5,'numeric_fraction':1.,'missing_fraction':0.},
        'results':[{'id':'classification.tabular.raw.logistic','loss':-.8},{'id':'classification.tabular.raw.decision_tree','loss':-.6}]}
    legacy_path=tmp_path/'legacy.jsonl';legacy_path.write_text(json.dumps(legacy)+'\n')
    store=ExperienceStore(path);store.import_legacy(legacy_path);store.close()
    with sqlite3.connect(path) as db:
        incumbents=db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()
    X,y=data()
    blocked=settings(path,confirmation_repeats=1,meta_routing='neighbors',lineage_id='fixture-target',excluded_lineages=['fixture-source'])
    excluded=AutoML(task,blocked).fit(X,y)
    assert excluded.report_['confirmation']['status']=='complete'
    assert excluded.report_['experience']['transfer_lineages']==0
    assert all(row['history_datasets']==0 for row in excluded.routing_)
    allowed=settings(path,confirmation_repeats=1,meta_routing='neighbors',lineage_id='fixture-target')
    model=AutoML(task,allowed).fit(X,y)
    assert model.report_['confirmation']['status']=='complete'
    assert model.report_['experience']['transfer_lineages']==1
    assert any(row['history_datasets']==1 for row in model.routing_)
    assert model.report_['test_data_used_for_selection'] is False
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    with sqlite3.connect(path) as db:
        assert db.execute('select evaluation_signature,policy_signature,trial_id,checkpoint_digest from incumbents').fetchall()==incumbents
        assert not db.execute("select count(*) from trials where evidence_kind like '%confirmation%'").fetchone()[0]


def test_read_only_neighbor_confirmation_leaves_ledger_unchanged(tmp_path):
    path=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    X_source,y_source=make_classification(n_samples=120,n_features=5,n_informative=4,n_redundant=0,random_state=7)
    AutoML(task,settings(path,confirmation_mode='off',lineage_id='fixture-source')).fit(X_source,y_source)
    def dump():
        with sqlite3.connect(path) as db:
            return list(db.iterdump())
    before=dump()
    X,y=data()
    model=AutoML(task,settings(path,experience_mode='read',meta_routing='neighbors',
                               lineage_id='fixture-target',confirmation_repeats=1)).fit(X,y)
    assert model.report_['confirmation']['status']=='complete'
    assert model.report_['experience']['transfer_lineages']==1
    assert model.experience_run_id_ is None
    assert 'read only' in model.report_['experience']['note']
    assert summarize_run(model.report_,model.leaderboard_,model.routing_)['selection']['confirmation_audit']['status']=='verified'
    assert dump()==before
