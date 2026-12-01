"""Snapshot evidence is portable, lineage-filtered and integrity-bound."""
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from forge import openml_seed
from forge.development_snapshot import build_snapshot
from forge.queue import Queue
from paretosignal.automl.contracts import PipelineSpec,SearchSettings,TaskSpec
from paretosignal.automl.experience import ExperienceStore
from paretosignal.collective.contracts import encode


@pytest.fixture
def one_job(tmp_path,monkeypatch):
    monkeypatch.setattr(openml_seed,'read_checked',lambda folder,identifier:b'fixture')
    monkeypatch.setattr(openml_seed,'parse_checked',lambda raw,identifier:None)
    root=tmp_path/'queue';queue=Queue(root)
    assert queue.enqueue_openml(tmp_path,budget=12,max_datasets=1)==1
    job=queue.db.execute('select job_id,spec_json from jobs').fetchone()
    job_id=job['job_id'];spec=json.loads(job['spec_json']);item=openml_seed.CATALOGUE[61]
    folder=root/'runs'/job_id/'attempt-1';folder.mkdir(parents=True)
    ledger=ExperienceStore(folder/'ev.db')
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    cfg=SearchSettings().to_dict()
    run=ledger.begin_run(fingerprint=item['fingerprint'],profile={'n_rows':150,'n_features':4},task=task,
        metric='accuracy',split='iid',split_digest='split',evaluation_signature='evaluation',
        environment_digest='environment',registry_digest=spec['registry_digest'],seed=42,budget_s=12,
        settings=cfg,lineage_id=item['lineage'])
    pipeline=PipelineSpec(id='classification.tabular.raw.logistic',name='logistic',task='classification',
        input_kind='tabular',representation='raw',family='logistic')
    trial=ledger.begin_trial(run,0,pipeline,{},42,1.,3,'anchor',8,'evaluation','environment')
    for i in range(3):ledger.record_fold(trial,i,f'fold{i}','full',.8)
    ledger.finish_trial(trial,{'status':'complete','score':.8,'loss':-.8,'elapsed_s':1,'export_verified':True})
    ledger.finish_run(run,1,'finished')
    ledger.db.execute('PRAGMA wal_checkpoint(TRUNCATE)');ledger.close()
    frozen=(folder/'ev.db').read_bytes()
    receipt={'job_type':'openml_development','job_id':job_id,'openml_id':61,
        'lineage':item['lineage'],'source_sha256':item['sha256'],'training_fingerprint':item['fingerprint'],
        'seed':spec['seed'],'budget_s':spec['budget_s'],'source_digest':spec['source_digest'],
        'environment_digest':spec['environment_digest'],'registry_digest':spec['registry_digest'],
        'model_export_verified':True,'independent_test_used':False,'training_cv_accuracy':.8,
        'search_elapsed_s':1.,'trials':1,'selected':pipeline.id,'experience_sha256':hashlib.sha256(frozen).hexdigest()}
    raw=encode(receipt);(folder/'receipt.json').write_bytes(raw)
    with queue.db:queue.db.execute("update jobs set status='succeeded',attempts=1,receipt_sha256=? where job_id=?",
        (hashlib.sha256(raw).hexdigest(),job_id))
    queue.close()
    return root,folder


def test_snapshot_merges_only_portable_evidence(one_job,tmp_path):
    root,_=one_job;out=tmp_path/'output'
    result=build_snapshot(root,out)
    assert result['jobs']==1 and result['checkpoint_imported'] is False
    with sqlite3.connect(out/'experience.sqlite3') as db:
        assert db.execute('select count(*) from trials').fetchone()[0]==1
        assert db.execute('select count(*) from fold_observations').fetchone()[0]==3
        assert db.execute('select count(*) from incumbents').fetchone()[0]==0
        assert db.execute('select count(*) from run_leases').fetchone()[0]==0
    with pytest.raises(FileExistsError):build_snapshot(root,out)
    with pytest.raises(ValueError,match='No eligible'):build_snapshot(root,tmp_path/'excluded',excluded=['uci.iris'])


def test_snapshot_refuses_tampered_frozen_ledger(one_job,tmp_path):
    root,folder=one_job
    with (folder/'ev.db').open('ab') as f:f.write(b'changed')
    out=tmp_path/'rejected'
    with pytest.raises(ValueError,match='experience changed'):build_snapshot(root,out)
    assert not (out/'experience.sqlite3').exists()


def test_cost_projection_uses_training_worker_evidence_and_exclusions(one_job,tmp_path):
    from paretosignal.automl.meta_cost_research import project_costs
    root,_=one_job;out=tmp_path/'output'
    build_snapshot(root,out)
    store=ExperienceStore(out/'experience.sqlite3',read_only=True)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    try:
        records=project_costs(store,task,folds=3,environment='environment')
        assert len(records)==1 and records[0]['observations'][0]['status']=='complete'
        assert project_costs(store,task,folds=3,environment='environment',excluded_lineages=['uci.iris'])==[]
        assert project_costs(store,task,folds=2,environment='environment')==[]
    finally:store.close()
    store=ExperienceStore(out/'experience.sqlite3')
    try:
        with store.db:
            store.db.execute("update trials set status='timeout',n_folds_completed=0,export_verified=0,score=NULL,loss=NULL,allocated_timeout_s=1,elapsed_s=1")
        records=project_costs(store,task,folds=3,environment='environment')
        assert records[0]['observations']==[{'id':'classification.tabular.raw.logistic','status':'timeout','elapsed_s':1.,'limit_s':1.}]
        with store.db:store.db.execute("update trials set stage='screen'")
        assert project_costs(store,task,folds=3,environment='environment')==[]
    finally:store.close()
