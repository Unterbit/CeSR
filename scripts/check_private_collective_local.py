#!/usr/bin/env python3
"""Exercise reviewed private-aggregate flow using synthetic development data only."""
from __future__ import annotations
import argparse,hashlib,json,os,pathlib,secrets,socket,subprocess,time,uuid
from datetime import datetime,timedelta,timezone
import pandas as pd
from sklearn.datasets import make_classification
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from paretosignal.automl.contracts import SearchSettings,TaskSpec
from paretosignal.automl.engine import AutoML
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.collective.client import sync_once,withdraw
from paretosignal.collective.contracts import encode
from paretosignal.cortex.empirical import fit
from paretosignal.cortex.packages import make_package,VerifiedPolicy
from forge.nexus_reader import NexusReader
from check_nexus_local import request

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args()
    if a.out.exists():raise ValueError('Output already exists')
    a.out.mkdir(parents=True);work=a.out.resolve();persist=work/'d1';nexus=ROOT/'nexus';wrangler=nexus/'node_modules/wrangler/bin/wrangler.js'
    if not wrangler.is_file():raise RuntimeError('Run npm ci in nexus first')
    env=os.environ.copy();env['NO_PROXY']='127.0.0.1,localhost';env['no_proxy']=env['NO_PROXY'];env['WRANGLER_SEND_METRICS']='false'
    if os.name == 'posix':
        env['NODE_OPTIONS']=(env.get('NODE_OPTIONS','')+' --require="'+str(ROOT/'scripts/local_node_network_fix.cjs')+'"').strip()
    def cmd(*parts):
        r=subprocess.run(['node',str(wrangler),*map(str,parts)],cwd=nexus,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=120)
        if r.returncode:raise RuntimeError('Local D1 setup failed')
    cmd('d1','migrations','apply','cesr-nexus-local','--local','--persist-to',persist)
    names=('P1','P2','operator','reader');tokens={n:secrets.token_urlsafe(32) for n in names};ids={n:str(uuid.uuid4()) for n in names};now=datetime.now(timezone.utc).isoformat()
    lines=[]
    for n in names:
        role='contributor' if n in ('P1','P2') else ('operator' if n=='operator' else 'forge_reader');tier='academic' if role=='contributor' else 'operator'
        lines.append("INSERT INTO installations(installation_id,token_hash,role,tier,active,expires_at,created_at) VALUES('%s','%s','%s','%s',1,NULL,'%s');"%(ids[n],hashlib.sha256(tokens[n].encode()).hexdigest(),role,tier,now))
    sql=work/'seed.sql';sql.write_text('\n'.join(lines));os.chmod(sql,0o600);cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close();url=f'http://127.0.0.1:{port}'
    log=(work/'worker.log').open('w');proc=subprocess.Popen(['node',str(wrangler),'dev','--local','--ip','127.0.0.1','--port',str(port),'--persist-to',str(persist)],cwd=nexus,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                if request(url+'/v1/health')[0]==200:break
            except OSError:pass
            if proc.poll() is not None:raise RuntimeError('Worker exited')
            time.sleep(.1)
        else:raise RuntimeError('Worker unavailable')
        outboxes={}
        for name in ('P1','P2'):
            folder=work/name;folder.mkdir();box=Outbox(folder/'outbox.sqlite3')
            box.configure('contribute',authorized=True,private_authorized=True,unrestricted_confirmed=True,scope='reviewed_private_aggregate',endpoint=url,allow_loopback_http=True);outboxes[name]=box
        task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
        runs=[];all_tokens=[]
        for i in range(5):
            name='P1' if i<3 else 'P2';folder=work/name;box=outboxes[name]
            X,y=make_classification(n_samples=300,n_features=8,n_informative=5,n_redundant=0,class_sep=1.2,random_state=201+i)
            X=pd.DataFrame(X,columns=['sensitive_canary_'+str(j) for j in range(8)])
            settings=SearchSettings(time_budget_s=18,trial_timeout_s=6,max_trials=7,shortlist_size=5,finalists=3,folds=2,seed=42,symbolic='off',signal_backends=False,ensemble=False,experience_mode='read_write',experience_path=str(folder/'experience.sqlite3'),lineage_id='local-sensitive-family-'+str(i),candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
            model=AutoML(task,settings).fit(X,y)
            batches=project_run(folder/'experience.sqlite3',model.experience_run_id_,box)
            if not batches or b'sensitive_canary' in b''.join(encode(b) for b in batches):raise RuntimeError('Private projection failed')
            all_tokens.extend(b['task_token'] for b in batches)
            for b in batches:
                box.enqueue(b);result=sync_once(box,url,tokens[name],allow_loopback_http=True)
                if result['status']!='acknowledged':raise RuntimeError('Private sync failed')
                code,_=request(url+'/v1/operator/moderate',tokens['operator'],{'installation_id':ids[name],'batch_id':b['batch_id'],'status':'accepted','reason':'reviewed'})
                if code!=200:raise RuntimeError('Moderation failed')
            runs.append({'installation':name,'seed':201+i,'training_cv':model.report_['validation_score'],'trials':model.report_['search']['n_trials'],'projected_trials':sum(len(b['trials']) for b in batches)})
        reader=NexusReader(url,tokens['reader'],allow_loopback_http=True);snapshot=reader.export();reader.assert_current(snapshot)
        if len(snapshot['records'])!=5:raise RuntimeError('Expected five accepted synthetic task records')
        policy=fit(snapshot['records'],include_private=True);reader.assert_current(snapshot)
        cells=[cell for group in policy['groups'] for cell in group.get('private_aggregates',[])]
        if not cells or not all(c['task_support']>=5 and c['source_support']>=2 for c in cells):raise RuntimeError('Private aggregate support missing')
        public_bytes=encode(policy)
        if any(t.encode() in public_bytes for t in all_tokens) or any(x.encode() in public_bytes for x in ids.values()) or b'sensitive_canary' in public_bytes or b'"params"' in public_bytes or b'"profile"' in public_bytes:raise RuntimeError('Private exemplar escaped into policy')
        key=Ed25519PrivateKey.generate();public=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
        package=make_package(policy,key,sequence=1,key_id='test-only',expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat());verified=VerifiedPolicy(package,{'test-only':public})
        CX,Cy=make_classification(n_samples=300,n_features=8,n_informative=5,n_redundant=0,class_sep=1.2,random_state=210);CX=pd.DataFrame(CX,columns=[f'x{i}' for i in range(8)])
        csettings=SearchSettings(time_budget_s=18,trial_timeout_s=6,max_trials=7,shortlist_size=5,finalists=3,folds=2,seed=42,symbolic='off',signal_backends=False,ensemble=False,candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
        cold=AutoML(task,csettings).fit(CX,Cy);guided=AutoML(task,csettings,policy_snapshot=verified).fit(CX,Cy)
        if not guided.report_['global_intelligence']['enabled']:raise RuntimeError('Private aggregate was not used')
        deleted=withdraw(outboxes['P2'],url,tokens['P2'],scope='all',allow_loopback_http=True)
        if deleted['status']!='complete':raise RuntimeError('Withdrawal failed')
        try:reader.assert_current(snapshot)
        except ValueError:pass
        else:raise RuntimeError('Private snapshot was not invalidated')
        remaining=reader.export()
        try:fit(remaining['records'],include_private=True)
        except ValueError:pass
        else:raise RuntimeError('Small private support was not suppressed')
        result={'scope':'synthetic test of reviewed private aggregates; not real user data','runs':runs,'accepted_batches':len(snapshot['records']),
                'contributing_installations':2,'private_cells':cells,'individual_profiles_or_recipes_exported':False,
                'policy_sha256':hashlib.sha256(package).hexdigest(),'fresh_cold_cv':cold.report_['validation_score'],'fresh_global_cv':guided.report_['validation_score'],
                'global_policy_used':guided.report_['global_intelligence']['enabled'],'withdrawal':'complete','stale_snapshot_rejected':True,'small_remainder_suppressed':True}
        (work/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
    finally:
        for box in locals().get('outboxes',{}).values():box.close()
        proc.terminate()
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()
if __name__=='__main__':main()
