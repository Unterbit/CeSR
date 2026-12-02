from fastapi.testclient import TestClient
from forge.dashboard import create_app


def test_local_dashboard_requires_origin_and_token_and_previews_before_enqueue(tmp_path):
    app = create_app(tmp_path/'forge', 8768)
    with TestClient(app, base_url='http://127.0.0.1:8768') as client:
        home = client.get('/')
        assert home.status_code == 200
        token = home.text.split("const token='")[1].split("'")[0]
        item = {'kind':'synthetic','ids':['dev.synthetic.001'],'budget':5,'seeds':1,'threads':1,'data':''}
        assert client.post('/api/enqueue', json=item).status_code == 403
        headers = {'Origin':'http://127.0.0.1:8768','X-Forge-Token':token}
        assert client.post('/api/preview', json=item, headers={**headers,'Origin':'http://attacker.example'}).status_code == 403
        preview = client.post('/api/preview', json=item, headers=headers)
        assert preview.status_code == 200 and preview.json()['count'] == 1
        assert not (tmp_path/'forge').exists()
        assert client.post('/api/enqueue', json={**item,'preview_ticket':'bad'}, headers=headers).status_code == 400
        approved = {**item,'preview_ticket':preview.json()['preview_ticket']}
        assert client.post('/api/enqueue', json={**approved,'budget':6}, headers=headers).status_code == 400
        added = client.post('/api/enqueue', json=approved, headers=headers)
        assert added.status_code == 200 and added.json()['added'] == 1
        assert client.post('/api/enqueue', json=approved, headers=headers).json()['added'] == 0
        status = client.get('/api/status').json()
        assert status['counts'] == {'pending':1}
        assert client.get('/', headers={'Host':'evil.example'}).status_code == 403
        bad = {**item,'ids':['unknown']}
        assert client.post('/api/preview', json=bad, headers=headers).status_code == 400

def test_completed_evidence_requires_unchanged_receipt(tmp_path):
    import hashlib, json
    from forge.queue import Queue
    workspace=tmp_path/'workspace'; q=Queue(workspace)
    job='a'*64
    receipt=workspace/'runs'/job/'attempt-1'/'receipt.json'; receipt.parent.mkdir(parents=True)
    raw=json.dumps({'selected':'test-model','training_cv_accuracy':.8,'trials':3,'model_export_verified':True}).encode()
    receipt.write_bytes(raw)
    q.db.execute("INSERT INTO jobs(job_id,spec_json,status,attempts,receipt_sha256) VALUES(?,?,'succeeded',1,?)",(job,'{}',hashlib.sha256(raw).hexdigest()));q.db.commit();q.close()
    with TestClient(create_app(workspace,8768),base_url='http://127.0.0.1:8768') as client:
        assert client.get('/api/status').json()['jobs'][0]['evidence']['selected']=='test-model'
        receipt.write_bytes(b'{}')
        assert client.get('/api/status').json()['jobs'][0]['evidence']['error']=='Receipt unavailable or changed'

def test_study_controls_enforce_test_acknowledgement_and_safe_names(tmp_path):
    app=create_app(tmp_path/'forge',8768)
    with TestClient(app,base_url='http://127.0.0.1:8768') as client:
        token=client.get('/').text.split("const token='")[1].split("'")[0]
        headers={'Origin':'http://127.0.0.1:8768','X-Forge-Token':token}
        assert client.post('/api/study',json={'name':'../escape','action':'train'},headers=headers).status_code==422
        r=client.post('/api/study',json={'name':'trial','action':'evaluate'},headers=headers)
        assert r.status_code==400 and 'test data' in r.json()['detail']
        assert client.post('/api/study',json={'name':'trial','action':'train'},headers=headers).status_code==400
        assert client.post('/api/study',json={'name':'trial','action':'register','manifest':'x','experience':'y','cortex_package':'only'},headers=headers).status_code==400
        assert client.get('/api/study/trial').json()['registered'] is False
