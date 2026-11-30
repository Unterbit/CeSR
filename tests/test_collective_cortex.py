import copy
from datetime import datetime,timedelta,timezone
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.collective.contracts import encode
from paretosignal.cortex.empirical import fit,recommend,validate_policy
from paretosignal.cortex.packages import make_package,verify_package
from paretosignal.automl.contracts import TaskSpec
from test_collective_projection import fixture_run


def snapshot(tmp_path):
    result=[]
    for i in (1,2):
        out=Outbox(tmp_path/f'out{i}.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
        p=tmp_path/f'exp{i}.sqlite3';r=fixture_run(p,f'dev.synthetic.00{i}')
        b=project_run(p,r,out,f'dev.synthetic.00{i}')[0]
        result.append({'seq':i,'installation_id':f'owner{i}','batch_id':b['batch_id'],'source_tier':'public_dev','payload':b});out.close()
    return result


def test_empirical_fit_deduplicates_and_filters(tmp_path):
    records=snapshot(tmp_path);policy=fit(records+[records[0]])
    assert policy['source_counts']['installations']==2
    assert policy['source_counts']['public_lineages']==2
    assert policy['source_counts']['events']==6
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    rec=recommend(policy,{'n_rows':128,'n_features':5,'missing_fraction':0,'class_imbalance':1},task,['classification.tabular.raw.decision_tree'],folds=2)
    assert rec['classification.tabular.raw.decision_tree']['support']==2
    assert rec['classification.tabular.raw.decision_tree']['priority_delta']>0
    assert not recommend(policy,{'n_rows':1000000,'n_features':5000},task,['classification.tabular.raw.decision_tree'],folds=2)
    assert not recommend(policy,{'n_rows':128,'n_features':5},task,['classification.tabular.raw.decision_tree'],folds=2,excluded_lineages=['dev.synthetic.001','dev.synthetic.002'])
    assert fit(records,exclusions=['dev.synthetic.001'])['source_counts']['public_lineages']==1
    # An academic contributor may use the approved public-development scope;
    # an operator/reader credential cannot contribute training evidence.
    academic=copy.deepcopy(records);academic[0]['source_tier']='academic';assert fit(academic)['source_counts']['installations']==2
    invalid=copy.deepcopy(records);invalid[0]['source_tier']='operator'
    with pytest.raises(ValueError):fit(invalid)
    conflicting=copy.deepcopy(records[0]);conflicting['payload']['trials'][0]['relative_quality_bin']=20
    with pytest.raises(ValueError,match='Conflicting'):fit(records+[conflicting])


def test_signed_package_rejects_tamper_wrong_key_and_replay(tmp_path):
    policy=fit(snapshot(tmp_path));key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    raw=make_package(policy,key,sequence=5,key_id='test',expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat())
    assert verify_package(raw,{'test':pub},minimum_sequence=5)['policy']==policy
    with pytest.raises(ValueError):verify_package(raw,{'test':pub},minimum_sequence=6)
    with pytest.raises(ValueError):verify_package(raw,{'wrong':pub})
    data=__import__('json').loads(raw);data['policy']['groups'][0]['lineages'][0]['pipelines'][0]['rank']=37
    with pytest.raises(ValueError):verify_package(encode(data),{'test':pub})
    with pytest.raises(ValueError):verify_package(raw.replace(b'"format":1',b'"format":1,"format":1',1),{'test':pub})


def test_signed_index_activation_rollback_and_persistent_revocation(tmp_path):
    import hashlib
    from paretosignal.cortex.activation import PackageStore, create_index
    policy=fit(snapshot(tmp_path));key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    expiry=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
    first=make_package(policy,key,sequence=1,key_id='test',expires_at=expiry)
    second=make_package(policy,key,sequence=2,key_id='test',expires_at=expiry)
    def index(rev,seq,raw,revoked=(),rollback=False):
        return create_index(key,revision=rev,sequence=seq,package_sha256=None if raw is None else hashlib.sha256(raw).hexdigest(),revoked=revoked,key_id='test',expires_at=expiry,rollback=rollback)
    store=PackageStore(tmp_path/'packages.sqlite3',{'test':pub})
    store.activate(index(1,1,first),first);assert store.active().sequence==1
    with pytest.raises(ValueError):store.activate(index(2,2,second),second+b'corrupt')
    assert store.active().sequence==1
    store.activate(index(2,2,second),second);assert store.active().sequence==2
    with pytest.raises(ValueError):store.activate(index(3,1,first),first)
    store.activate(index(3,1,first,rollback=True),first);assert store.active().sequence==1
    store.activate(index(4,0,None,revoked=[1,2]));assert store.active() is None
    with pytest.raises(ValueError):store.activate(index(5,2,second),second)
    with pytest.raises(ValueError):store.activate(index(1,1,first),first)
    store.close()


def test_release_requires_approval_and_fresh_accepted_snapshot(tmp_path):
    import base64,hashlib,json
    from forge.release import create_key,build
    from paretosignal.cortex.activation import PackageStore
    records=snapshot(tmp_path);source={'format':1,'watermark':{'privacy_epoch':0,'eligibility_epoch':2,'accepting':1,'change_seq':4,'batch_seq':2},'records':records}
    raw=encode(source);candidate=encode({'format':1,'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'exclusions':[],'policy':fit(records)})
    class Reader:
        stale=False
        def assert_current(self,s):
            if self.stale:raise ValueError('stale')
        def export(self):return source
    reader=Reader();key=tmp_path/'private.pem';public=tmp_path/'keys.json';password=b'test only strong passphrase'
    create_key(key,public,'test-key',password)
    args=dict(snapshot_raw=raw,candidate_raw=candidate,reader=reader,key_path=key,passphrase=password,key_id='test-key',sequence=1,revision=1,revoked=[],out=tmp_path/'release')
    with pytest.raises(ValueError,match='approval'):build(**args)
    reader.stale=True
    with pytest.raises(ValueError,match='stale'):build(**args,approved=True)
    assert not (tmp_path/'release').exists()
    reader.stale=False;result=build(**args,approved=True);assert result['published'] is False
    keyring={'test-key':base64.b64decode(json.loads(public.read_text())['test-key'])}
    store=PackageStore(tmp_path/'client.sqlite3',keyring)
    store.activate((tmp_path/'release/index.json').read_bytes(),(tmp_path/'release/cesr-intelligence-pilot-1.json').read_bytes())
    assert store.active().sequence==1;store.close()


def test_update_client_is_opt_in_and_verifies_before_activation(tmp_path):
    import hashlib,io
    from paretosignal.cortex.activation import PackageStore,create_index
    from paretosignal.cortex.update import check_update
    policy=fit(snapshot(tmp_path));key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    expires=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
    package=make_package(policy,key,sequence=1,key_id='test',expires_at=expires)
    index=create_index(key,revision=1,sequence=1,package_sha256=hashlib.sha256(package).hexdigest(),revoked=[],key_id='test',expires_at=expires)
    class Transport:
        calls=[]
        def open(self,req,timeout):
            self.calls.append(req.full_url);assert not req.has_header('Authorization')
            assert req.get_header('User-agent') == 'CeSR-Collective/1'
            return io.BytesIO(index if req.full_url.endswith('/index.json') else package)
    out=Outbox(tmp_path/'receive.sqlite3');store=PackageStore(tmp_path/'policy.sqlite3',{'test':pub});transport=Transport()
    with pytest.raises(ValueError,match='receive-only'):check_update(out,store,'http://127.0.0.1:9999',allow_loopback_http=True,opener=transport)
    assert transport.calls==[]
    out.configure('receive_only');check_update(out,store,'http://127.0.0.1:9999',allow_loopback_http=True,opener=transport)
    assert store.active().sequence==1 and len(transport.calls)==2
    store.close();out.close()


def test_package_store_rejects_foreign_database(tmp_path):
    import sqlite3
    from paretosignal.cortex.activation import PackageStore
    p=tmp_path/'foreign.sqlite3'
    with sqlite3.connect(p) as db:db.execute('create table user_data(x)')
    before=p.read_bytes()
    with pytest.raises(ValueError,match='Unrecognized'):PackageStore(p,{'test':b'x'*32})
    assert p.read_bytes()==before
