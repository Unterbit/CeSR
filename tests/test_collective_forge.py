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
