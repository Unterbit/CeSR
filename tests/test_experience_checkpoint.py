import json
import sqlite3
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.engine import AutoML
from paretosignal.automl.checkpoints import strict_data_digest
from paretosignal.automl.resources import BoundedWorker


def make_settings(db):
    return SearchSettings(time_budget_s=18,trial_timeout_s=8,max_trials=4,shortlist_size=4,finalists=1,folds=2,seed=42,
        symbolic='off',signal_backends=False,ensemble=False,candidate_ids=['classification.tabular.raw.logistic'],
        experience_mode='read_write',experience_path=str(db),retain_checkpoints=True)


def test_strict_digest_detects_order_and_typed_value_changes():
    x=pd.DataFrame({'a':[1.,2.,3.],'b':['a','b','c']})
    assert strict_data_digest(x)==strict_data_digest(x.copy())
    assert strict_data_digest(x)!=strict_data_digest(x.iloc[::-1])
    assert strict_data_digest(pd.DataFrame({'a':[True]})) != strict_data_digest(pd.DataFrame({'a':[1]}))
    assert strict_data_digest(x,[0,1,0]) != strict_data_digest(x,[0,0,1])


def test_checkpoint_restores_incumbent_and_rejects_tampering(tmp_path,monkeypatch):
    X,y=make_classification(n_samples=100,n_features=5,n_informative=4,n_redundant=0,class_sep=1.5,random_state=12)
    X=pd.DataFrame(X,columns=[f'x{i}' for i in range(5)]);db=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    settings=make_settings(db); first=AutoML(task,settings).fit(X,y)
    assert first.report_['experience']['incumbent']['checkpoint_status']=='saved'
    assert first.report_['selected_pipeline']['family']=='logistic'
    prior=first.predict(X)
    with sqlite3.connect(db) as connection:
        receipt=connection.execute('select checkpoint_digest from incumbents').fetchone()[0]
        assert receipt
    real=BoundedWorker.run
    verify_calls=[]
    def fail_prior(self,request,**kwargs):
        if request.get('op')=='verify_checkpoint': verify_calls.append(True)
        if request.get('op')=='evaluate' and request.get('spec',{}).get('family')=='logistic':
            return {'status':'timeout','elapsed_s':0.01}
        return real(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_prior)
    settings.resume_mode='warm_start'
    second=AutoML(task,settings).fit(X,y)
    exp=second.report_['experience']['incumbent']
    assert exp['reused'] and exp['decision']=='prior_checkpoint_retained'
    assert second.report_['search']['n_reused']==1
    assert second.report_['validation_score']==first.report_['validation_score']
    assert np.array_equal(prior,second.predict(X))
    with sqlite3.connect(db) as connection:
        assert connection.execute("select count(*) from trials where status='reused' and reused_from_trial_id is not null").fetchone()[0]==1
    # Corrupt the exact private artifact; never load its pickle.
    model=tmp_path/'experience.sqlite3.checkpoints'/receipt/'model.joblib'
    model.write_bytes(model.read_bytes()+b'corrupt')
    verify_calls.clear()
    third=AutoML(task,settings).fit(X,y)
    assert not verify_calls  # rejected before the worker can deserialize it
    assert third.report_['experience']['incumbent']['checkpoint_status']=='invalid_or_unavailable'
    assert not third.report_['experience']['incumbent']['reused']
    assert third.report_['selected_pipeline']['family']=='baseline'


def test_checkpoint_changed_context_and_fresh_run_do_not_reuse(tmp_path,monkeypatch):
    X,y=make_classification(n_samples=100,n_features=5,n_informative=4,n_redundant=0,class_sep=1.5,random_state=12)
    X=pd.DataFrame(X,columns=[f'x{i}' for i in range(5)]);db=tmp_path/'experience.sqlite3'
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    settings=make_settings(db); first=AutoML(task,settings).fit(X,y)
    with sqlite3.connect(db) as conn: old=conn.execute('select trial_id,checkpoint_digest from incumbents').fetchone()
    real=BoundedWorker.run
    def fail_prior(self,request,**kwargs):
        if request.get('op')=='evaluate' and request.get('spec',{}).get('family')=='logistic':
            return {'status':'timeout','elapsed_s':0.01}
        return real(self,request,**kwargs)
    monkeypatch.setattr(BoundedWorker,'run',fail_prior)
    fresh=AutoML(task,settings).fit(X,y)
    assert not fresh.report_['experience']['incumbent']['prior_found']
    assert fresh.report_['experience']['incumbent']['decision']=='existing_incumbent_retained'
    with sqlite3.connect(db) as conn: assert conn.execute('select trial_id,checkpoint_digest from incumbents').fetchone()==old
    settings.resume_mode='warm_start'
    changed=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid',max_model_mb=100.)
    incompatible=AutoML(changed,settings).fit(X,y)
    assert not incompatible.report_['experience']['incumbent']['prior_found']
    assert not incompatible.report_['experience']['incumbent']['reused']


@pytest.mark.slow
def test_real_oof_ensemble_can_be_saved_and_restored(tmp_path):
    X,y=make_classification(n_samples=180,n_features=12,n_informative=7,n_redundant=2,n_clusters_per_class=2,class_sep=.8,flip_y=.08,random_state=5)
    X=pd.DataFrame(X,columns=[f'x{i}' for i in range(12)])
    settings=SearchSettings(time_budget_s=30,trial_timeout_s=8,max_trials=12,shortlist_size=7,finalists=4,folds=3,seed=42,
        symbolic='off',signal_backends=False,ensemble=True,experience_mode='read_write',
        experience_path=str(tmp_path/'experience.sqlite3'),retain_checkpoints=True)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    first=AutoML(task,settings).fit(X,y)
    assert first.report_['selected_pipeline']['family']=='ensemble'
    assert first.report_['experience']['counts']['ensemble_trials']==1
    assert first.report_['experience']['incumbent']['checkpoint_status']=='saved'
    settings.resume_mode='warm_start'
    second=AutoML(task,settings).fit(X,y)
    assert second.report_['experience']['incumbent']['reused']
    assert second.report_['validation_score']>=first.report_['validation_score']-1e-12
    with sqlite3.connect(tmp_path/'experience.sqlite3') as conn:
        assert conn.execute("select count(*) from trials where status='reused' and evidence_kind='ensemble_selection_cv'").fetchone()[0]==1
        assert conn.execute('select count(*) from ensemble_members').fetchone()[0]>=2
