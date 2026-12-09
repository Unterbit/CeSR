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


def test_policy_gate_controls_predeclare_thresholds_and_confirm_test(tmp_path,monkeypatch):
    import json
    captured=[];launched=[]
    def register(config,target):
        captured.append(config);target.mkdir(parents=True);(target/'protocol.json').write_text('{}')
        return {'protocol_sha256':'a'*64,'mode':config['mode'],'test_opened':False}
    class Completed:
        def poll(self):return 0
    monkeypatch.setattr('forge.promotion.register',register)
    monkeypatch.setattr('forge.dashboard.subprocess.Popen',lambda args,**kwargs:(launched.append(args) or Completed()))
    with TestClient(create_app(tmp_path/'forge',8768),base_url='http://127.0.0.1:8768') as client:
        page=client.get('/').text;assert 'gateRegister' in page and 'gateAssess' in page
        token=page.split("const token='")[1].split("'")[0]
        headers={'Origin':'http://127.0.0.1:8768','X-Forge-Token':token}
        assert client.post('/api/gate',json={'name':'../bad','action':'register'},headers=headers).status_code==422
        assert client.post('/api/gate',json={'name':'g','action':'assess'},headers=headers).status_code==400
        payload={'name':'g','action':'register','champion_study':'a','candidate_study':'b',
                 'champion_variant':'old','candidate_variant':'new','min_mean_gain':.01}
        response=client.post('/api/gate',json=payload,headers=headers)
        assert response.status_code==200 and captured[0]['criteria']['min_mean_gain']==.01
        assert captured[0]['criteria']['min_lineages']==3
        assert client.post('/api/gate',json={'name':'g','action':'assess','confirm_test':True},headers=headers).status_code==200
        assert 'gate-assess' in launched[0]


def test_dashboard_passes_local_research_policy_explicitly(tmp_path,monkeypatch):
    captured=[]
    class Completed:
        def poll(self):return 0
    def launch(args,**kwargs):
        captured.append(args);return Completed()
    monkeypatch.setattr('forge.dashboard.subprocess.Popen',launch)
    with TestClient(create_app(tmp_path/'forge',8768),base_url='http://127.0.0.1:8768') as client:
        page=client.get('/').text;assert 'studyResearch' in page
        token=page.split("const token='")[1].split("'")[0]
        headers={'Origin':'http://127.0.0.1:8768','X-Forge-Token':token}
        base={'name':'trial','action':'register','manifest':'data.json','experience':'history.sqlite3',
              'local_research_policy':True}
        assert client.post('/api/study',json=base,headers=headers).status_code==400
        result=client.post('/api/study',json={**base,'cortex_package':'research.json','cortex_keys':'keys.json'},headers=headers)
        assert result.status_code==200
        assert '--research-cortex-package' in captured[0] and '--research-cortex-keys' in captured[0]
        assert '--cortex-package' not in captured[0]

        result=client.post('/api/study',json={**base,'name':'learned','cortex_package':'research.json',
                                             'cortex_keys':'keys.json','learned_research_cortex':True},headers=headers)
        assert result.status_code==200 and '--learned-research-cortex' in captured[-1]


def test_dashboard_builds_local_research_policy_with_safe_controls(tmp_path,monkeypatch):
    import json
    captured=[]
    class Completed:
        def poll(self):return 0
    def launch(args,**kwargs):captured.append(args);return Completed()
    monkeypatch.setattr('forge.dashboard.subprocess.Popen',launch)
    workspace=tmp_path/'forge'
    with TestClient(create_app(workspace,8768),base_url='http://127.0.0.1:8768') as client:
        page=client.get('/').text;assert 'researchTrain' in page
        token=page.split("const token='")[1].split("'")[0]
        headers={'Origin':'http://127.0.0.1:8768','X-Forge-Token':token}
        assert client.post('/api/local-cortex',json={'name':'../unsafe','manifest':'x'},headers=headers).status_code==422
        assert client.post('/api/local-cortex',json={'name':'prior','manifest':'x'}).status_code==403
        result=client.post('/api/local-cortex',json={'name':'prior','manifest':'input.json','excluded_lineages':['family.example']},headers=headers)
        assert result.status_code==200 and 'train-local-cortex' in captured[0] and '--exclude-lineage' in captured[0]
        target=workspace/'research-policies'/'prior';target.mkdir()
        (target/'receipt.json').write_text(json.dumps({'source_counts':{'lineages':1,'events':3}}))
        status=client.get('/api/local-cortex/prior').json()
        assert status['ready'] and status['receipt']['source_counts']['lineages']==1
        assert client.post('/api/local-cortex',json={'name':'prior','manifest':'input.json'},headers=headers).status_code==400
