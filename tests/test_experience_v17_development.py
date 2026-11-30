import json
import math
import sqlite3
import pytest
import pandas as pd
from paretosignal.automl.contracts import SearchSettings, TaskSpec, PipelineSpec
from paretosignal.automl.experience import ExperienceStore, canonical, digest
from paretosignal.automl.experience_identity import ordered_digest, evaluation_identity


def fixture_store(path):
    store=ExperienceStore(path)
    task=TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid')
    run=store.begin_run(fingerprint='f'*64,profile={'n_rows':12, 'target':'do not store'},task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature='e',environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict())
    spec=PipelineSpec(id='classification.tabular.raw.test',name='test',task='classification',input_kind='tabular',representation='raw',family='test')
    trial=store.begin_trial(run,0,spec,{'alpha':1.0},42,1.,2,'anchor',5,'e','v')
    return store,run,trial


def test_store_records_fold_incrementally_and_snapshot_filters(tmp_path):
    store,run,trial=fixture_store(tmp_path/'db')
    store.record_fold(trial,0,'fold0','fidelity',.5)
    store.record_fold(trial,0,'fold0','fidelity',.5)
    assert store.stats()['fold_observations']==1
    assert store.snapshot('e','v')[0]==[]
    store.record_fold(trial,1,'fold1','fidelity',.5)
    store.finish_trial(trial,{'status':'complete','score':.5,'loss':-.5,'export_verified':True})
    assert len(store.snapshot('e','v')[0])==1
    assert not store.snapshot('other','v')[0]
    assert not store.snapshot('e','other')[0]
    store.finish_run(run,1,'complete')
    store.close()
    with sqlite3.connect(tmp_path/'db') as c:
        assert 'do not store' not in c.execute('select meta_features_json from datasets').fetchone()[0]
        assert c.execute('pragma foreign_key_check').fetchall()==[]


def test_reject_nonfinite_and_external_evidence(tmp_path):
    store,run,trial=fixture_store(tmp_path/'db')
    with pytest.raises(ValueError):store.record_fold(trial,0,'f','d',float('nan'))
    with pytest.raises(ValueError):store.finish_trial(trial,{'status':'holdout_evaluation','score':1.})
    with pytest.raises(ValueError):store.finish_trial(trial,{'status':'complete','test_score':1.})
    with pytest.raises(ValueError):store.finish_trial(trial,{'status':'complete','score':float('inf')})
    assert store.stats()['fold_observations']==0
    store.close()


def test_read_only_and_future_schema_rejected(tmp_path):
    path=tmp_path/'db'
    store,_,_=fixture_store(path);store.close()
    read=ExperienceStore(path,read_only=True)
    with pytest.raises(sqlite3.OperationalError):read.db.execute("DELETE FROM trials")
    read.close()
    with sqlite3.connect(path) as conn:conn.execute('pragma user_version=99')
    with pytest.raises(ValueError,match='future'):ExperienceStore(path)


def test_modes_and_fixed_portfolio_rejected():
    for kwargs in ({'experience_mode':'read'}, {'resume_mode':'exact'}, {'resume_mode':'warm_start'}, {'history_path':'old','experience_mode':'read','experience_path':'new'}, {'search_policy':'fixed_portfolio','candidate_ids':['x'],'experience_mode':'read','experience_path':'new'}):
        with pytest.raises(ValueError):SearchSettings(**kwargs).validate()


def test_order_and_split_identity_changes():
    x=pd.DataFrame({'a':[1.,2.,3.], 'b':['x','y','z']})
    assert ordered_digest(x)==ordered_digest(x.copy())
    assert ordered_digest(x)!=ordered_digest(x.iloc[::-1])
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    a=evaluation_identity(x,[0,1,0],None,None,task,1,{'membership':[{'train':[0,1],'validation':[2]}]},42)
    b=evaluation_identity(x,[0,1,0],None,None,task,1,{'membership':[{'train':[0,2],'validation':[1]}]},42)
    assert a!=b
    assert canonical({'a':True})!=canonical({'a':1})
