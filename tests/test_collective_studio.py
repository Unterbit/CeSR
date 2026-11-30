import base64,hashlib,json,time
from datetime import datetime,timedelta,timezone
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from paretosignal.studio.server import create_app
from paretosignal.cortex.empirical import fit
from paretosignal.cortex.packages import make_package
from paretosignal.cortex.activation import PackageStore,create_index
from test_collective_cortex import snapshot


def test_studio_verified_pilot_plan_and_changed_index(tmp_path):
    root=tmp_path/'workspace';intelligence=root/'intelligence';intelligence.mkdir(parents=True)
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    (intelligence/'trusted_keys.json').write_text(json.dumps({'local-test':base64.b64encode(pub).decode()}))
    policy=fit(snapshot(tmp_path));expiry=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
    def package(seq):return make_package(policy,key,sequence=seq,key_id='local-test',expires_at=expiry)
    def index(seq,raw):return create_index(key,revision=seq,sequence=seq,package_sha256=hashlib.sha256(raw).hexdigest(),revoked=[],key_id='local-test',expires_at=expiry)
    first=package(1);store=PackageStore(intelligence/'intelligence.sqlite3',{'local-test':pub});store.activate(index(1,first),first);store.close()
    X,y=make_classification(n_samples=100,n_features=5,n_informative=4,n_redundant=0,random_state=17)
    frame=pd.DataFrame(X,columns=['a','b','c','d','e']);frame['outcome']=y
    options={'preset':'quick','time_budget_s':15,'trial_timeout_s':5,'max_trials':5,'folds':2,'symbolic':'off','experience_mode':'off','resume_mode':'off','use_global_policy':True,'lineage_id':'dev.synthetic.003','target':'outcome','task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid'}
    with TestClient(create_app(root)) as client:
        response=client.post('/api/inspect',files={'dataset':('train.csv',frame.to_csv(index=False).encode())},data={'goal':'Predict outcome','options':json.dumps(options)})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['ready'] and plan['plan']['global_intelligence']['enabled']
        assert str(root) not in json.dumps(plan) and 'local-test' not in json.dumps(plan)
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']});assert started.status_code==200,started.text
        run=started.json()['run_id'];deadline=time.monotonic()+35
        while time.monotonic()<deadline:
            result=client.get('/api/runs/'+run).json()
            if result['status']!='running':break
            time.sleep(.15)
        assert result['status']=='complete',result
        assert result['result']['global_intelligence']['enabled']
        next_plan=client.post('/api/interpret',json={'dataset_id':plan['dataset_id'],'goal':'Predict outcome','options':options}).json()
        second=package(2);store=PackageStore(intelligence/'intelligence.sqlite3',{'local-test':pub});store.activate(index(2,second),second);store.close()
        rejected=client.post('/api/runs',json={'dataset_id':next_plan['dataset_id'],'plan_token':next_plan['plan_token']})
        assert rejected.status_code==409,rejected.text


def test_studio_consent_and_real_public_run_queues_without_network(tmp_path):
    from paretosignal.collective.outbox import Outbox
    from paretosignal.collective.public_data import csv_bytes
    root=tmp_path/'workspace';out=Outbox(root/'intelligence'/'outbox.sqlite3')
    out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True);out.close()
    options={'preset':'quick','time_budget_s':15,'trial_timeout_s':5,'max_trials':5,'folds':2,'symbolic':'off',
             'experience_mode':'read_write','resume_mode':'off','contribute_run':True,'public_catalogue_id':'dev.synthetic.001',
             'target':'outcome','task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid'}
    with TestClient(create_app(root)) as client:
        status=client.get('/api/collective/status').json();assert status['mode']=='contribute'
        data=csv_bytes('dev.synthetic.001')
        checked=client.post('/api/inspect',files={'dataset':('public.csv',data)},data={'goal':'Predict outcome','options':json.dumps(options)})
        assert checked.status_code==200,checked.text
        plan=checked.json();assert plan['ready'] and plan['plan']['collective_contribution']['enabled']
        assert plan['plan']['collective_contribution']['destination']=='http://127.0.0.1:8787'
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']});assert started.status_code==200,started.text
        run=started.json()['run_id'];deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            result=client.get('/api/runs/'+run).json()
            if result['status']!='running':break
            time.sleep(.15)
        assert result['status']=='complete',result
        assert result['result']['collective_contribution']['status']=='queued_locally',result
        preview=client.get('/api/collective/preview-next');assert preview.status_code==200,preview.text
        assert preview.json()['status']=='ready' and 'public.csv' not in preview.text and 'outcome' not in preview.text
        out=Outbox(root/'intelligence'/'outbox.sqlite3');pending=out.pending();assert len(pending)>=1
        assert preview.json()['payload']==pending[0][1]
        raw=json.dumps(pending);assert 'public.csv' not in raw and 'outcome' not in raw
        out.close()
        reviewed=client.post('/api/interpret',json={'dataset_id':plan['dataset_id'],'goal':'Predict outcome','options':options}).json()
        assert client.post('/api/collective/leave',json={'confirm':True}).status_code==200
        blocked=client.post('/api/runs',json={'dataset_id':reviewed['dataset_id'],'plan_token':reviewed['plan_token']})
        assert blocked.status_code==409,blocked.text
        out=Outbox(root/'intelligence'/'outbox.sqlite3');assert out.status()['counts']=={};out.close()
        wrong=client.post('/api/inspect',files={'dataset':('wrong.csv',csv_bytes('dev.synthetic.002'))},data={'goal':'Predict outcome','options':json.dumps(options)})
        assert wrong.status_code==422


def test_reviewed_private_run_requires_consent_and_queues_coarse_evidence(tmp_path):
    from paretosignal.collective.outbox import Outbox
    root=tmp_path/'workspace';out=Outbox(root/'intelligence'/'outbox.sqlite3')
    out.configure('contribute',authorized=True,private_authorized=True,unrestricted_confirmed=True,scope='reviewed_private_aggregate',endpoint='http://127.0.0.1:8787',allow_loopback_http=True);out.close()
    X,y=make_classification(n_samples=300,n_features=8,n_informative=4,n_redundant=0,random_state=918)
    frame=pd.DataFrame(X,columns=['sensitive_canary_'+str(i) for i in range(8)]);frame['private_outcome_canary']=y
    options={'preset':'quick','time_budget_s':16,'trial_timeout_s':6,'max_trials':5,'folds':2,'symbolic':'off',
             'experience_mode':'read_write','resume_mode':'off','contribute_run':True,'contribution_scope':'reviewed_private_aggregate',
             'private_authorized':True,'unrestricted_confirmed':True,'target':'private_outcome_canary',
             'task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid'}
    with TestClient(create_app(root)) as client:
        bad=client.post('/api/inspect',files={'dataset':('data.csv',frame.to_csv(index=False).encode())},data={'goal':'Predict outcome','options':json.dumps({**options,'private_authorized':False})})
        assert bad.status_code==422
        response=client.post('/api/inspect',files={'dataset':('data.csv',frame.to_csv(index=False).encode())},data={'goal':'Predict outcome','options':json.dumps(options)})
        assert response.status_code==200,response.text
        plan=response.json();assert plan['plan']['collective_contribution']['scope']=='reviewed_private_aggregate'
        started=client.post('/api/runs',json={'dataset_id':plan['dataset_id'],'plan_token':plan['plan_token']});assert started.status_code==200,started.text
        run=started.json()['run_id'];deadline=time.monotonic()+40
        while time.monotonic()<deadline:
            result=client.get('/api/runs/'+run).json()
            if result['status']!='running':break
            time.sleep(.15)
        assert result['status']=='complete',result
        assert result['result']['collective_contribution']['status']=='queued_locally',result
        out=Outbox(root/'intelligence'/'outbox.sqlite3');batches=out.pending();assert batches
        raw=json.dumps(batches)
        assert 'sensitive_canary' not in raw and 'private_outcome_canary' not in raw and 'data.csv' not in raw
        assert batches[0][1]['data_scope']=='reviewed_private_aggregate' and batches[0][1]['public_catalogue_id'] is None
        out.close()


def test_studio_join_credential_and_retry_withdrawal(tmp_path, monkeypatch):
    from paretosignal.collective.configuration import write_config
    from paretosignal.collective.credentials import get_credential
    from paretosignal.collective.outbox import Outbox
    import paretosignal.collective.client as transport
    root=tmp_path/'workspace'
    monkeypatch.setenv('CESR_CREDENTIAL_DIR',str(tmp_path/'credentials'))
    monkeypatch.setenv('CESR_LOCAL_NEXUS_TEST','1')
    write_config(root,'http://127.0.0.1:8787',None,allow_loopback_http=True)
    token='A'*43
    with TestClient(create_app(root)) as client:
        request={'token':token,'scope':'reviewed_private_aggregate','authorized':True,'unrestricted_confirmed':False}
        assert client.post('/api/collective/join',json=request).status_code==422
        request['unrestricted_confirmed']=True
        joined=client.post('/api/collective/join',json=request)
        assert joined.status_code==200,joined.text
        assert token not in joined.text and get_credential(root)==token
        credential=next((tmp_path/'credentials').glob('*.token'))
        if __import__('os').name=='posix':assert credential.stat().st_mode & 0o077==0
        assert not list(root.rglob('*.token'))
        real_withdraw=transport.withdraw
        attempts=[]
        class NoNetwork:
            def open(self,*a,**k):raise OSError('offline')
        def pending(*args,**kwargs):
            attempts.append(kwargs.get('request_id'))
            kwargs['opener']=NoNetwork()
            return real_withdraw(*args,**kwargs)
        monkeypatch.setattr(transport,'withdraw',pending)
        first=client.post('/api/collective/withdraw-all',json={'confirm':True}).json()
        second=client.post('/api/collective/withdraw-all',json={'confirm':True}).json()
        assert first['status']==second['status']=='pending'
        assert first['request_id']==second['request_id']==attempts[1]
        assert client.post('/api/collective/receive-only',json={'confirm':True}).json()['mode']=='receive_only'
        assert client.post('/api/collective/leave',json={'confirm':True}).json()['mode']=='offline'
