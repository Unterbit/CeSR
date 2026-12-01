import json
from pathlib import Path
import pytest
from forge.queue import Queue, validate_manifest

MANIFEST={'format':1,'datasets':[{'catalogue_id':'dev.synthetic.001','generator':'sklearn_make_classification','generator_seed':101,'rows':130,'features':6,'role':'meta_train'}]}


def test_queue_deduplicates_and_blocks_locked_tasks(tmp_path):
    q=Queue(tmp_path/'forge');assert q.enqueue(MANIFEST,budget=12)==1
    assert q.enqueue(MANIFEST,budget=12)==0
    assert q.enqueue(MANIFEST,budget=13)==1
    assert q.status()['counts']=={'pending':2}
    locked=json.loads(json.dumps(MANIFEST));locked['datasets'][0]['role']='locked_evaluation'
    with pytest.raises(ValueError):validate_manifest(locked)
    q.close()


def test_manifest_binds_approved_catalogue_to_exact_generator():
    import copy
    assert validate_manifest(copy.deepcopy(MANIFEST))
    for key,value in (('generator_seed',102),('rows',131),('features',7),('generator_seed',True)):
        changed=copy.deepcopy(MANIFEST);changed['datasets'][0][key]=value
        with pytest.raises(ValueError,match='catalogue identity'):
            validate_manifest(changed)


def test_seed_variants_are_one_conservative_generator_family():
    from scripts.check_m6_seed_evidence import generator_family
    one={'dataset':{'generator':'sklearn_make_classification','generator_seed':101,'rows':130,'features':6}}
    two={'dataset':{'generator':'sklearn_make_classification','generator_seed':102,'rows':200,'features':8}}
    assert generator_family(one)==generator_family(two)


def test_openml_queue_dry_run_exclusions_and_deduplication(tmp_path,monkeypatch,capsys):
    import forge.openml_seed as public
    from forge.cli import main
    from forge.queue import plan_openml_jobs,validate_job
    monkeypatch.setattr(public,'read_checked',lambda folder,identifier:b'fixture')
    monkeypatch.setattr(public,'parse_checked',lambda raw,identifier:None)
    folder=tmp_path/'unused-data';workspace=tmp_path/'forge'
    args=['enqueue-openml','--data',str(folder),'--workspace',str(workspace),'--budget','12',
          '--exclude-lineage','uci.iris','--max-datasets','1']
    assert main(args+['--dry-run'])==0
    preview=json.loads(capsys.readouterr().out)
    assert preview['openml_ids']==[187] and preview['planned_jobs']==1 and not workspace.exists()
    jobs,_=plan_openml_jobs(folder,budget=12,excluded=['uci.iris'],max_datasets=1)
    assert validate_job(jobs[0][1])
    altered=json.loads(json.dumps(jobs[0][1]));altered['dataset']['sha256']='0'*64
    with pytest.raises(ValueError,match='identity'):validate_job(altered)
    assert main(args)==0 and json.loads(capsys.readouterr().out)['new_jobs']==1
    assert main(args)==0 and json.loads(capsys.readouterr().out)['new_jobs']==0
    with pytest.raises(ValueError,match='Unknown excluded'):
        plan_openml_jobs(folder,budget=12,excluded=['unknown'])
    with pytest.raises(ValueError,match='Unknown excluded'):
        plan_openml_jobs(folder,budget=12,excluded=[[]])
    selected,_=plan_openml_jobs(folder,budget=12,identifiers=[11,41],excluded=['uci.glass-identification'])
    assert [job[1]['dataset']['openml_id'] for job in selected]==[11]
    for invalid in ([11,11],[999],['11'],[[]]):
        with pytest.raises(ValueError,match='reviewed OpenML'):plan_openml_jobs(folder,budget=12,identifiers=invalid)


def test_openml_input_checks_bytes_and_schema(tmp_path,monkeypatch):
    import hashlib
    import forge.openml_seed as public
    from paretosignal.automl.data import dataset_fingerprint
    import numpy as np
    import pandas as pd
    raw=b'@relation fixture\n@attribute x numeric\n@attribute class {a,b}\n@data\n1,a\n2,b\n'
    monkeypatch.setitem(public.CATALOGUE,1,{'sha256':hashlib.sha256(raw).hexdigest(),
        'fingerprint':dataset_fingerprint(pd.DataFrame({'x':[1.,2.]}),np.array(['a','b'])),
        'lineage':'fixture','target':'class','rows':2,'features':1})
    path=tmp_path/'openml_1.arff';path.write_bytes(raw)
    X,y=public.parse_checked(public.read_checked(tmp_path,1),1)
    assert X.shape==(2,1) and list(y)==['a','b']
    path.write_bytes(raw+b'x')
    with pytest.raises(ValueError,match='checksum'):public.read_checked(tmp_path,1)


def test_openml_receipt_binds_source_and_cannot_be_projected(tmp_path,monkeypatch,capsys):
    import forge.openml_seed as public
    from forge.cli import main
    from forge.queue import plan_openml_jobs,validate_receipt
    monkeypatch.setattr(public,'read_checked',lambda folder,identifier:b'fixture')
    monkeypatch.setattr(public,'parse_checked',lambda raw,identifier:None)
    workspace=tmp_path/'forge'
    jobs,_=plan_openml_jobs(tmp_path,budget=12,max_datasets=1)
    job_id,spec=jobs[0];item=public.CATALOGUE[61]
    receipt={'job_type':'openml_development','job_id':job_id,'openml_id':61,
        'lineage':item['lineage'],'source_sha256':item['sha256'],'training_fingerprint':item['fingerprint'],
        'seed':spec['seed'],'budget_s':spec['budget_s'],'source_digest':spec['source_digest'],
        'environment_digest':spec['environment_digest'],'registry_digest':spec['registry_digest'],
        'model_export_verified':True,'independent_test_used':False,'training_cv_accuracy':.8,
        'search_elapsed_s':2.,'trials':3,'selected':'classification.tabular.raw.logistic',
        'experience_sha256':'1'*64}
    assert validate_receipt(receipt,spec,job_id)
    for key in ('source_sha256','training_fingerprint','lineage'):
        with pytest.raises(ValueError):validate_receipt({**receipt,key:'tampered'},spec,job_id)
    q=Queue(workspace)
    assert q.enqueue_openml(tmp_path,budget=12,max_datasets=1)==1
    with q.db:q.db.execute("update jobs set status='succeeded' where job_id=?",(job_id,))
    q.close()
    assert main(['preview-job','--workspace',str(workspace),'--outbox',str(tmp_path/'outbox.sqlite3'),
                 '--job-id',job_id])==2
    assert 'local only' in json.loads(capsys.readouterr().out)['error']
    assert not (tmp_path/'outbox.sqlite3').exists()


def test_seed_dry_run_is_read_only_and_respects_exclusions(tmp_path,capsys):
    from forge.cli import main
    from forge.queue import plan_jobs
    manifest=json.loads(json.dumps(MANIFEST))
    manifest['datasets'].append({'catalogue_id':'dev.synthetic.002','generator':'sklearn_make_classification',
                                 'generator_seed':102,'rows':130,'features':6,'role':'development'})
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest))
    workspace=tmp_path/'not-created'
    assert main(['enqueue','--workspace',str(workspace),'--manifest',str(path),'--budget','12',
                 '--seeds','2','--exclude-catalogue-id','dev.synthetic.002','--dry-run'])==0
    result=json.loads(capsys.readouterr().out)
    assert result['dry_run'] and result['planned_jobs']==2 and result['catalogue_ids']==['dev.synthetic.001']
    assert result['total_declared_search_budget_s']==24 and not workspace.exists()
    assert len(plan_jobs(manifest,budget=12,max_datasets=1))==1
    with pytest.raises(ValueError,match='Unknown excluded'):
        plan_jobs(manifest,budget=12,excluded=['unknown'])


@pytest.mark.parametrize('tamper,reason',[('environment','environment_changed'),('source','source_changed'),('job','invalid_spec')])
def test_queue_rejects_changed_context_or_tampered_job(tmp_path,monkeypatch,tamper,reason):
    import forge.queue as module
    q=Queue(tmp_path/'forge');q.enqueue(MANIFEST,budget=12)
    if tamper=='environment':
        monkeypatch.setattr(module,'job_environment_identity',lambda:('0'*64,'1'*64))
    elif tamper=='source':
        monkeypatch.setattr(module,'source_digest',lambda:'0'*64)
    else:
        row=q.db.execute('select job_id,spec_json from jobs').fetchone();spec=json.loads(row['spec_json'])
        spec['seed']+=1
        with q.db:q.db.execute('update jobs set spec_json=? where job_id=?',(json.dumps(spec),row['job_id']))
    result=q.run(max_hours=.01,max_jobs=1)
    assert result['counts']=={'failed':1} and result['jobs'][0]['reason']==reason
    assert not (q.root/'runs').exists()
    q.close()


def test_worker_rejects_invalid_catalogue_job_before_creating_experience(tmp_path,monkeypatch):
    import sys
    from forge.queue import plan_jobs
    from forge.worker import main
    spec=plan_jobs(MANIFEST,budget=12)[0][1];spec['dataset']['generator_seed']=102
    job=tmp_path/'job.json';job.write_text(json.dumps(spec))
    destination=tmp_path/'output';destination.mkdir()
    monkeypatch.setattr(sys,'argv',['forge.worker','--job',str(job),'--out',str(destination)])
    with pytest.raises(ValueError,match='catalogue identity'):main()
    assert not (destination/'experience.sqlite3').exists()


def test_worker_rejects_job_identity_change_before_training(tmp_path,monkeypatch):
    import sys
    from forge.queue import plan_jobs
    from forge.worker import main
    spec=plan_jobs(MANIFEST,budget=12)[0][1]
    job=tmp_path/'job.json';job.write_text(json.dumps(spec))
    destination=tmp_path/'output';destination.mkdir()
    monkeypatch.setattr(sys,'argv',['forge.worker','--job',str(job),'--out',str(destination),'--job-id','0'*64])
    with pytest.raises(ValueError,match='changed after it was queued'):main()
    assert not (destination/'experience.sqlite3').exists()


def test_seed_receipt_must_match_frozen_job_and_approved_content():
    import copy
    from forge.queue import plan_jobs,validate_receipt
    from paretosignal.collective.public_data import approved_fingerprints
    job_id,spec=plan_jobs(MANIFEST,budget=12)[0]
    receipt={'job_type':'synthetic_development','job_id':job_id,'catalogue_id':spec['dataset']['catalogue_id'],
        'seed':spec['seed'],'budget_s':spec['budget_s'],'source_digest':spec['source_digest'],
        'environment_digest':spec['environment_digest'],'registry_digest':spec['registry_digest'],
        'training_fingerprint':next(iter(approved_fingerprints('dev.synthetic.001'))),
        'model_export_verified':True,'independent_test_used':False,'training_cv_accuracy':.8,
        'search_elapsed_s':2.,'trials':3,'selected':'classification.tabular.raw.logistic'}
    assert validate_receipt(receipt,spec,job_id)
    for key,value in (('job_id','0'*64),('training_fingerprint','0'*64),('independent_test_used',True),
                      ('training_cv_accuracy',float('nan')),('trials',8)):
        altered=copy.deepcopy(receipt);altered[key]=value
        with pytest.raises(ValueError):validate_receipt(altered,spec,job_id)


def test_real_seed_job_records_approved_train_only_evidence(tmp_path):
    import sqlite3
    from paretosignal.collective.public_data import approved_fingerprints
    q=Queue(tmp_path/'forge');assert q.enqueue(MANIFEST,budget=12)==1
    result=q.run(max_hours=.03,max_jobs=1)
    assert result['counts']=={'succeeded':1},result
    row=result['jobs'][0];folder=q.root/'runs'/row['job_id']/'attempt-1'
    receipt=json.loads((folder/'receipt.json').read_text())
    assert receipt['training_fingerprint'] in approved_fingerprints('dev.synthetic.001')
    assert receipt['model_export_verified'] and receipt['independent_test_used'] is False
    assert len(receipt['source_digest'])==len(receipt['environment_digest'])==len(receipt['registry_digest'])==64
    with sqlite3.connect(folder/'experience.sqlite3') as db:
        evidence={row[0] for row in db.execute('select distinct evidence_kind from trials')}
        assert evidence and evidence <= {'full_training_cv','not_evaluated','screening_cv','resource_only'}
        assert db.execute("select count(*) from runs where status='complete'").fetchone()[0]==1
    q.close()


def test_recover_never_closes_live_other_owner(tmp_path,monkeypatch):
    import forge.queue as module
    q=Queue(tmp_path/'forge');q.enqueue(MANIFEST,budget=12)
    job=q.db.execute('select job_id from jobs').fetchone()[0]
    with q.db:
        q.db.execute("update jobs set status='running',attempts=1,owner_pid=123,owner_created=1 where job_id=?",(job,))
        q.db.execute("insert into attempts(job_id,number,started_at,status) values(?,1,'now','running')",(job,))
    monkeypatch.setattr(module,'_alive',lambda *a:True);q.recover();assert q.status()['counts']=={'running':1}
    monkeypatch.setattr(module,'_alive',lambda *a:False);q.recover();assert q.status()['counts']=={'interrupted':1}
    assert q.db.execute('select status from attempts').fetchone()[0]=='interrupted';q.close()


def test_catalogue_copies_and_worker_digest_agree():
    import hashlib
    from paretosignal.collective.contracts import CATALOGUE_DIGEST
    root=Path(__file__).resolve().parents[1]
    for path in [root/'schemas/public_catalogue_v1.json',root/'nexus/src/public_catalogue_v1.json']:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==CATALOGUE_DIGEST
    assert CATALOGUE_DIGEST in (root/'nexus/src/contracts.ts').read_text()


def test_grouped_meta_validation_leaves_out_whole_public_lineages(tmp_path):
    from forge.meta_validation import validate_grouped
    from paretosignal.collective.outbox import Outbox
    from paretosignal.collective.privacy import project_run
    from test_collective_projection import fixture_run
    records=[]
    for i in range(1,4):
        box=Outbox(tmp_path/f'out{i}.sqlite3');box.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
        db=tmp_path/f'exp{i}.sqlite3';run=fixture_run(db,f'dev.synthetic.00{i}')
        batch=project_run(db,run,box,f'dev.synthetic.00{i}')[0];box.close()
        records.append({'seq':i,'installation_id':f'owner{i}','batch_id':batch['batch_id'],'source_tier':'public_dev','payload':batch})
    assert validate_grouped(records[:2])['status']=='insufficient_lineages'
    report=validate_grouped(records);assert report['status']=='complete' and len(report['results'])==3
    assert all(x['source_lineages']==2 for x in report['results'])
    assert 'training-CV' in report['evidence']
