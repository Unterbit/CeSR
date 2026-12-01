import json
import sqlite3
import pytest
from paretosignal.automl import experience
from paretosignal.automl.experience import ExperienceStore
from paretosignal.automl.contracts import SearchSettings, TaskSpec, PipelineSpec
from paretosignal.automl.routing import rank_pipelines


def test_v1_migration_backs_up_and_rollback_on_failure(tmp_path, monkeypatch):
    path=tmp_path/'experience.sqlite3'
    with sqlite3.connect(path) as db:
        db.executescript(experience.SCHEMA+'\nPRAGMA user_version=1;')
    monkeypatch.setattr(experience,'MIGRATION_V2',"CREATE TABLE accidental(x); INVALID SQL")
    with pytest.raises(sqlite3.OperationalError): ExperienceStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute('pragma user_version').fetchone()[0]==1
        assert db.execute("select count(*) from sqlite_master where name='accidental'").fetchone()[0]==0
    backups=list(tmp_path.glob('experience.sqlite3.v1-backup-*.sqlite3'))
    assert len(backups)==1
    with sqlite3.connect(backups[0]) as db: assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
    monkeypatch.undo()
    db=ExperienceStore(path)
    assert db.db.execute('pragma user_version').fetchone()[0]==3
    db.close()


def legacy_record(lineage='cohort-A'):
    return {'schema_version':1,'evidence':'training_cv','task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid',
            'profile':{'fingerprint':'a'*64,'source_group':lineage,'n_rows':100,'n_features':4,'numeric_fraction':1.,'missing_fraction':0.,'feature_sample_ratio':.04},
            'results':[{'id':'classification.tabular.raw.logistic','loss':-.8},{'id':'classification.tabular.raw.tree','loss':-.6}]}


def test_import_legacy_is_atomic_idempotent_and_strips_identifiers(tmp_path):
    path=tmp_path/'legacy.jsonl'; record=legacy_record(); raw=json.dumps(record)+'\n';path.write_text(raw)
    db=ExperienceStore(tmp_path/'db')
    assert db.import_legacy(path)=={'inserted':1,'duplicates':0}
    assert db.import_legacy(path)=={'inserted':0,'duplicates':1}
    assert path.read_text()==raw
    row=db.db.execute('select * from legacy_imports').fetchone()
    assert 'cohort-A' not in json.dumps(dict(row))
    assert not db.db.execute('select count(*) from configurations').fetchone()[0]
    record['results'][0]['test_score']=.99
    path.write_text(raw+json.dumps(record)+'\n')
    with pytest.raises(ValueError): db.import_legacy(path)
    assert db.db.execute('select count(*) from legacy_imports').fetchone()[0]==1
    screen=legacy_record();screen['results'][0]['stage']='screen'
    path.write_text(json.dumps(screen)+'\n')
    with pytest.raises(ValueError):db.import_legacy(path)
    db.close()


def add_portfolio(db, fingerprint, lineage, losses):
    task=TaskSpec(task='classification', input_kind='tabular', metric='accuracy', split='iid')
    profile={'n_rows':100,'n_features':4,'numeric_fraction':1.,'missing_fraction':0.,'feature_sample_ratio':.04}
    run=db.begin_run(fingerprint=fingerprint,profile=profile,task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature=fingerprint,environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict(),lineage_id=lineage)
    for i,(family,loss) in enumerate(losses):
        spec=PipelineSpec(id='classification.tabular.raw.'+family,name=family,task='classification',input_kind='tabular',representation='raw',family=family)
        t=db.begin_trial(run,i,spec,{},42,1,2,'anchor',5,fingerprint,'v')
        db.record_fold(t,0,'a','f',-loss);db.record_fold(t,1,'b','f',-loss)
        db.finish_trial(t,{'status':'complete','score':-loss,'loss':loss,'export_verified':True})
    db.finish_run(run,1,'complete')
    return task, profile


def test_transfer_excludes_lineage_fingerprint_and_collapses_repeats(tmp_path):
    db=ExperienceStore(tmp_path/'db')
    task,profile=add_portfolio(db,'a'*64,'source', [('logistic',-.9),('tree',-.5)])
    add_portfolio(db,'a'*64,'source', [('logistic',-.9),('tree',-.5)])
    add_portfolio(db,'b'*64,'target', [('logistic',-.1),('tree',-.9)])
    add_portfolio(db,'c'*64,None, [('logistic',-.1),('tree',-.9)])
    profile['fingerprint']='b'*64
    records,_=db.transfer_snapshot(profile,task,lineage_id='target')
    assert len(records)==1 and records[0]['fingerprint']=='a'*64
    assert not db.transfer_snapshot(profile,task,lineage_id=None)[0]
    assert not db.transfer_snapshot(profile,task,lineage_id='target',excluded_lineages=['source'])[0]
    assert not db.transfer_snapshot(profile,task,lineage_id='target',expected_folds=3)[0]
    assert not db.transfer_snapshot(profile,task,lineage_id='target',expected_environment='different')[0]
    specs=[PipelineSpec(id='classification.tabular.raw.'+x,name=x,task='classification',input_kind='tabular',representation='raw',family=x) for x in ['logistic','tree']]
    ranking=rank_pipelines(specs,profile,task,experience_records=records)
    assert max(x['history_datasets'] for x in ranking)==1
    assert all(x['history_datasets']<=1 for x in ranking)
    db.close()


def test_transfer_can_exclude_legacy_with_unknown_fold_and_environment(tmp_path):
    path=tmp_path/'legacy.jsonl';path.write_text(json.dumps(legacy_record())+'\n')
    db=ExperienceStore(tmp_path/'db');db.import_legacy(path)
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    profile={'fingerprint':'b'*64,'n_rows':100,'n_features':4,'numeric_fraction':1.,'missing_fraction':0.}
    assert len(db.transfer_snapshot(profile,task,lineage_id='target',expected_folds=3,expected_environment='env')[0])==1
    assert not db.transfer_snapshot(profile,task,lineage_id='target',expected_folds=3,expected_environment='env',include_legacy=False)[0]
    db.close()


def test_recover_dead_owner_preserves_folds_and_rejects_live_owner(tmp_path):
    import subprocess, sys
    path=tmp_path/'db'
    script='''
import sys,time
from paretosignal.automl.experience import ExperienceStore
from paretosignal.automl.contracts import SearchSettings, TaskSpec, PipelineSpec
db=ExperienceStore(sys.argv[1]);task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
r=db.begin_run(fingerprint='a'*64,profile={'n_rows':10},task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature='e',environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict())
s=PipelineSpec(id='classification.tabular.raw.logistic',name='l',task='classification',input_kind='tabular',representation='raw',family='logistic')
t=db.begin_trial(r,0,s,{},42,1,2,'anchor',5,'e','v');db.record_fold(t,0,'fold','fid',.5)
print(r,flush=True);time.sleep(60)
'''
    proc=subprocess.Popen([sys.executable,'-c',script,str(path)],stdout=subprocess.PIPE,text=True)
    run=proc.stdout.readline().strip()
    db=ExperienceStore(path)
    with pytest.raises(ValueError,match='alive'):db.recover_run(run)
    proc.kill();proc.wait(timeout=10)
    db.recover_run(run)
    assert db.db.execute('select status from runs where run_id=?',(run,)).fetchone()[0]=='interrupted'
    assert db.db.execute('select status,n_folds_completed from trials where run_id=?',(run,)).fetchone()[:]==('interrupted',1)
    assert db.db.execute('select count(*) from fold_observations').fetchone()[0]==1
    db.close()


def test_trial_and_fold_replay_conflicts_are_rejected(tmp_path):
    db=ExperienceStore(tmp_path/'db');task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    r=db.begin_run(fingerprint='a'*64,profile={'n_rows':10},task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature='e',environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict())
    spec=PipelineSpec(id='classification.tabular.raw.logistic',name='l',task='classification',input_kind='tabular',representation='raw',family='logistic')
    t=db.begin_trial(r,0,spec,{'C':1.},42,1,2,'anchor',5,'e','v')
    assert db.begin_trial(r,0,spec,{'C':1.},42,1,2,'anchor',5,'e','v')==t
    with pytest.raises(ValueError,match='Conflicting'):db.begin_trial(r,0,spec,{'C':2.},42,1,2,'anchor',5,'e','v')
    db.record_fold(t,0,'a','f',.5)
    with pytest.raises(ValueError,match='Conflicting'):db.record_fold(t,0,'a','f',.6)
    with pytest.raises(ValueError):db.record_fold(t,2,'a','f',.5)
    db.record_fold(t,1,'b','f',.5)
    done={'status':'complete','score':.5,'loss':-.5,'export_verified':True}
    db.finish_trial(t,done);db.finish_trial(t,done)
    with pytest.raises(ValueError,match='Conflicting'):db.finish_trial(t,{**done,'score':.9})
    db.close()


def test_incumbent_requires_complete_verified_same_contract(tmp_path):
    db=ExperienceStore(tmp_path/'db');task,profile=add_portfolio(db,'a'*64,'A',[('logistic',-.9),('tree',-.5)])
    trial=db.db.execute('select trial_id from trials order by attempt_no limit 1').fetchone()[0]
    with pytest.raises(ValueError):db.set_incumbent('wrong','policy',trial)
    db.set_incumbent('a'*64,'policy',trial)
    assert db.incumbent('a'*64,'policy','v')['trial_id']==trial
    assert db.incumbent('a'*64,'other-policy','v') is None
    assert db.incumbent('a'*64,'policy','other-env') is None
    db.close()


def test_purge_rejects_live_writer_and_clears_finished_records(tmp_path):
    db=ExperienceStore(tmp_path/'db'); task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    run=db.begin_run(fingerprint='a'*64,profile={'n_rows':10},task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature='e',environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict())
    with pytest.raises(ValueError,match='active'):db.purge()
    db.finish_run(run,1,'done');db.purge()
    assert all(value==0 for value in db.stats().values())
    assert db.db.execute('pragma foreign_key_check').fetchall()==[]
    db.close()


def test_historical_params_checked_against_current_suggestion_space():
    from paretosignal.automl.experience_params import valid_enqueued_parameters
    spec=PipelineSpec(id='classification.tabular.raw.logistic',name='l',task='classification',input_kind='tabular',representation='raw',family='logistic')
    result=valid_enqueued_parameters(spec,{'scaler':'robust','C':1000000,'class_weight':'evil','arbitrary':'payload'},{'n_rows':100,'n_features':5})
    assert result=={'classification.tabular.raw.logistic:scaler':'robust'}
    assert valid_enqueued_parameters(spec,{'C':1.5},{'n_rows':100,'n_features':5})['classification.tabular.raw.logistic:C']==1.5


def test_concurrent_first_open_and_multiple_writers(tmp_path):
    import subprocess,sys
    path=tmp_path/'db'
    script='''
import sys
from paretosignal.automl.experience import ExperienceStore
from paretosignal.automl.contracts import SearchSettings,TaskSpec
store=ExperienceStore(sys.argv[1]);t=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
for i in range(3):
 r=store.begin_run(fingerprint=(sys.argv[2]*64),profile={'n_rows':20},task=t,metric='accuracy',split='iid',split_digest='s',evaluation_signature=sys.argv[2],environment_digest='v',registry_digest='r',seed=42,budget_s=10,settings=SearchSettings().to_dict())
 store.finish_run(r,1,'done')
store.close()
'''
    procs=[subprocess.Popen([sys.executable,'-c',script,str(path),str(i)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for i in range(4)]
    for proc in procs:
        stdout,stderr=proc.communicate(timeout=20)
        assert proc.returncode==0,(stdout,stderr)
    db=ExperienceStore(path,read_only=True)
    assert db.stats()['runs']==12
    assert db.db.execute('pragma integrity_check').fetchone()[0]=='ok'
    assert not db.db.execute('pragma foreign_key_check').fetchall()
    db.close()


def test_transfer_search_reserves_explicit_exploration():
    from paretosignal.automl.scheduling import reserve_transfer_exploration
    specs=[PipelineSpec(id=f'classification.tabular.raw.p{i}',name=str(i),task='classification',input_kind='tabular',representation='raw',family=f'p{i}') for i in range(20)]
    result,explore=reserve_transfer_exploration(specs,specs[:10],specs[:4],limit=10,fraction=.2,seed=42)
    assert len(result)==10 and result[:4]==specs[:4]
    assert len(explore)==2 and set(explore).isdisjoint({x.id for x in specs[:4]})
    assert [s.id for s in result[4:6]]==explore
    assert reserve_transfer_exploration(specs,specs[:10],specs[:4],limit=10,fraction=.2,seed=42)[1]==explore
    with pytest.raises(ValueError,match='20%'):
        SearchSettings(experience_mode='read',experience_path='db',meta_routing='neighbors',exploration_fraction=.1).validate()


def test_ensemble_records_members_and_training_only_provenance(tmp_path):
    db=ExperienceStore(tmp_path/'db');task,profile=add_portfolio(db,'a'*64,'source',[('logistic',-.9),('tree',-.5)])
    run=db.db.execute('select run_id from runs').fetchone()[0]
    members=[r[0] for r in db.db.execute('select trial_id from trials order by attempt_no')]
    trial=db.begin_ensemble(run,2,members,[.4,.6],42,2,5,'a'*64,'v')
    db.record_fold(trial,0,'f0','fidelity',.8);db.record_fold(trial,1,'f1','fidelity',.7)
    db.finish_trial(trial,{'status':'complete','score':.75,'loss':-.75,'export_verified':True})
    record=db.db.execute('select evidence_kind,n_folds_completed from trials where trial_id=?',(trial,)).fetchone()
    assert tuple(record)==('ensemble_selection_cv',2)
    assert db.db.execute('select count(*) from ensemble_members where trial_id=?',(trial,)).fetchone()[0]==2
    # Ensemble-optimized OOF evidence is not transferred as ordinary full CV.
    profile['fingerprint']='b'*64
    records,_=db.transfer_snapshot(profile,task,lineage_id='other')
    assert records and all(row['family']!='ensemble' for row in records[0]['results'])
    db.close()


def test_proposal_failures_are_committed_as_not_evaluated(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    from sklearn.datasets import make_classification
    from paretosignal.automl import registry
    from paretosignal.automl.engine import AutoML
    X,y=make_classification(n_samples=90,n_features=5,n_informative=4,n_redundant=0,random_state=11)
    X=pd.DataFrame(X,columns=[f'x{i}' for i in range(5)])
    def broken(*args,**kwargs):raise ValueError('sensitive free text must not be saved')
    monkeypatch.setattr(registry,'suggest_parameters',broken)
    settings=SearchSettings(time_budget_s=15,trial_timeout_s=5,max_trials=6,shortlist_size=3,finalists=1,folds=2,
        symbolic='off',signal_backends=False,ensemble=False,candidate_ids=['classification.tabular.raw.logistic'],
        experience_mode='read_write',experience_path=str(tmp_path/'db'))
    fit=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
    assert fit.report_['experience']['counts']['proposal_failures']>0
    import sqlite3
    with sqlite3.connect(tmp_path/'db') as conn:
        rows=conn.execute("select status,evidence_kind,failure_code from trials where stage='proposal'").fetchall()
        assert rows and all(r==('failed','not_evaluated','failed') for r in rows)
        assert b'sensitive free text' not in (tmp_path/'db').read_bytes()


def test_frozen_backup_opens_without_wal_sidecars(tmp_path):
    db=ExperienceStore(tmp_path/'live.sqlite3');add_portfolio(db,'a'*64,'source',[('logistic',-.9),('tree',-.5)])
    snapshot=tmp_path/'snapshot.sqlite3';db.backup(snapshot);db.close()
    before={p.name for p in tmp_path.iterdir()}
    read=ExperienceStore(snapshot,read_only=True);assert read.stats()['runs']==1;read.close()
    after={p.name for p in tmp_path.iterdir()}
    assert before==after
    assert not (tmp_path/'snapshot.sqlite3-wal').exists()
    assert not (tmp_path/'snapshot.sqlite3-shm').exists()
