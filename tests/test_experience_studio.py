import json
import time
from fastapi.testclient import TestClient
from paretosignal.studio.server import create_app


def wait(client, run):
    deadline=time.monotonic()+35
    while time.monotonic()<deadline:
        state=client.get('/api/runs/'+run).json()
        if state['status']!='running':return state
        time.sleep(.15)
    raise AssertionError('Timed out waiting for training')


def test_studio_frozen_snapshot_warm_start_and_tamper(tmp_path):
    root=tmp_path/'workspace'
    opts={'preset':'quick','time_budget_s':15,'trial_timeout_s':5,'max_trials':5,'folds':2,'symbolic':'off','experience_mode':'read_write','resume_mode':'warm_start','meta_routing':'neighbors','lineage_id':'demo-family-private'}
    with TestClient(create_app(root)) as client:
        data=client.get('/api/samples/homes').content
        response=client.post('/api/inspect',files={'dataset':('homes.csv',data)},data={'goal':'Predict sale_price.','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        first=response.json()
        assert first['ready'] and first['plan']['experience']['mode']=='read_write'
        assert first['plan']['settings']['experience_path'] is None
        assert first['plan']['experience']['trials']==0
        assert str(root) not in json.dumps(first)
        assert 'demo-family-private' not in json.dumps(first)
        start=client.post('/api/runs',json={'dataset_id':first['dataset_id'],'plan_token':first['plan_token']})
        assert start.status_code==200,start.text
        finished=wait(client,start.json()['run_id'])
        assert finished['status']=='complete', finished
        assert finished['result']['experience']['counts']['trial_starts']>0
        import hashlib
        db=root/'experience'/'experience.sqlite3'
        before=hashlib.sha256(db.read_bytes()).hexdigest()
        evaluated=client.post('/api/runs/'+start.json()['run_id']+'/evaluate',files={'dataset':('homes.csv',data)})
        assert evaluated.status_code==200,evaluated.text
        assert hashlib.sha256(db.read_bytes()).hexdigest()==before
        response=client.post('/api/interpret',json={'dataset_id':first['dataset_id'],'goal':'Predict sale_price.','options':opts})
        assert response.status_code==200,response.text
        second=response.json()
        assert second['plan']['experience']['trials']>0
        started=client.post('/api/runs',json={'dataset_id':second['dataset_id'],'plan_token':second['plan_token']})
        assert started.status_code==200,started.text
        finished=wait(client,started.json()['run_id'])
        assert finished['status']=='complete',finished
        assert finished['result']['experience']['counts']['warm_started']>=1
        plan_path=root/'datasets'/first['dataset_id']/'plan.json'
        internal=json.loads(plan_path.read_text())
        snapshot=internal['_settings']['experience_snapshot_path']
        with open(snapshot,'ab') as f:f.write(b'tamper')
        bad=client.post('/api/runs',json={'dataset_id':second['dataset_id'],'plan_token':second['plan_token']})
        assert bad.status_code==409
        malicious=client.post('/api/interpret',json={'dataset_id':first['dataset_id'],'goal':'Predict sale_price.','options':{**opts,'experience_path':'/tmp/steal.sqlite3'}})
        assert malicious.status_code==422


def test_experience_backup_and_clear_invalidates_plans_not_models(tmp_path):
    root=tmp_path/'workspace'
    opts={'preset':'quick','experience_mode':'read_write','resume_mode':'warm_start'}
    with TestClient(create_app(root)) as client:
        data=client.get('/api/samples/homes').content
        response=client.post('/api/inspect',files={'dataset':('homes.csv',data)},data={'goal':'Predict sale_price.','options':json.dumps(opts)})
        assert response.status_code==200,response.text
        plan=response.json()
        backup=client.get('/api/experience/backup')
        assert backup.status_code==200 and backup.content.startswith(b'SQLite format 3')
        assert client.post('/api/experience/clear',json={}).status_code==422
        marker=root/'runs'/'model-preserved';marker.mkdir();(marker/'bundle').write_text('model remains')
        checkpoints=root/'experience'/'experience.sqlite3.checkpoints'
        checkpoints.mkdir();(checkpoints/'sensitive').write_text('private predictions')
        cleared=client.post('/api/experience/clear',json={'confirm':True})
        assert cleared.status_code==200,cleared.text
        assert (marker/'bundle').read_text()=='model remains'
        assert not checkpoints.exists()
        start=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']})
        assert start.status_code==409


def test_cancelled_studio_job_closes_its_ledger(tmp_path):
    import sqlite3
    root=tmp_path/'workspace'; opts={'preset':'quick','time_budget_s':120,'trial_timeout_s':20,'max_trials':40,'folds':3,'symbolic':'off','experience_mode':'read_write','resume_mode':'off'}
    with TestClient(create_app(root)) as client:
        data=client.get('/api/samples/homes').content
        plan=client.post('/api/inspect',files={'dataset':('homes.csv',data)},data={'goal':'Predict sale_price.','options':json.dumps(opts)}).json()
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']});assert started.status_code==200
        run=started.json()['run_id'];db=root/'experience'/'experience.sqlite3';deadline=time.monotonic()+25; found=False
        while time.monotonic()<deadline:
            with sqlite3.connect(db) as conn:
                found=conn.execute("select count(*) from runs where status='running'").fetchone()[0]>0
            if found:break
            time.sleep(.1)
        assert found, 'The real training process did not begin recording before cancellation'
        cancelled=client.post('/api/runs/'+run+'/cancel');assert cancelled.status_code==200
        assert cancelled.json()['status']=='cancelled',cancelled.text
        with sqlite3.connect(db) as conn:
            assert conn.execute("select count(*) from runs where status='running'").fetchone()[0]==0
            assert conn.execute("select count(*) from runs where status='cancelled'").fetchone()[0]==1
            assert conn.execute("select count(*) from trials where status='running'").fetchone()[0]==0
