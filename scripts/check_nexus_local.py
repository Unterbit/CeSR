#!/usr/bin/env python3
"""Real local Nexus and two bounded Core fits. This is an M2 check, not the full Cortex pilot."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, secrets, socket, sqlite3, subprocess, tempfile, time, urllib.request, urllib.error, uuid
from datetime import datetime, timezone
import pandas as pd
from sklearn.datasets import make_classification
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.engine import AutoML
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.collective.client import sync_once
from paretosignal.collective.contracts import encode

ROOT=pathlib.Path(__file__).resolve().parents[1]

def request(url,token=None,data=None):
    headers={}
    if token:headers['Authorization']='Bearer '+token
    if data is not None:headers['Content-Type']='application/json'
    req=urllib.request.Request(url,data=encode(data) if data is not None else None,headers=headers)
    try:
        with urllib.request.urlopen(req,timeout=10) as r:return r.status,json.load(r)
    except urllib.error.HTTPError as e:return e.code,json.load(e)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=pathlib.Path,required=True);args=p.parse_args()
    if args.out.exists(): raise ValueError('Output already exists')
    args.out.mkdir(parents=True)
    work=args.out.resolve();persist=work/'d1';nexus=ROOT/'nexus';wrangler=nexus/'node_modules/wrangler/bin/wrangler.js'
    if not wrangler.is_file():raise RuntimeError('Run npm ci in nexus first')
    env=os.environ.copy(); env['NO_PROXY']='127.0.0.1,localhost'; env['no_proxy']=env['NO_PROXY']
    if os.name == 'posix':
        env['NODE_OPTIONS'] = (env.get('NODE_OPTIONS','') + ' --require="' + str(ROOT/'scripts/local_node_network_fix.cjs') + '"').strip()
    env['WRANGLER_SEND_METRICS']='false'
    def cmd(*parts):
        res=subprocess.run(['node',str(wrangler),*map(str,parts)],cwd=nexus,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',timeout=120)
        if res.returncode:raise RuntimeError('Local Wrangler command failed: '+res.stdout[-2000:])
    cmd('d1','migrations','apply','cesr-nexus-local','--local','--persist-to',persist)
    tokens={role:secrets.token_urlsafe(32) for role in ('A','B','operator','reader','Q0','Q1','Q2','Q3','W',*[f'L{i:02}' for i in range(12)])}
    ids={role:str(uuid.uuid4()) for role in tokens}; now=datetime.now(timezone.utc).isoformat()
    statements=[]
    for name,token in tokens.items():
        role='contributor' if name in ('A','B','W') or name.startswith('L') or name.startswith('Q') else ('operator' if name=='operator' else 'forge_reader')
        tier='public_dev' if role=='contributor' else 'operator'
        statements.append("INSERT INTO installations(installation_id,token_hash,role,tier,active,expires_at,created_at) VALUES ('%s','%s','%s','%s',1,NULL,'%s');"%(ids[name],hashlib.sha256(token.encode()).hexdigest(),role,tier,now))
    sql=work/'seed-test-only.sql';sql.write_text('\n'.join(statements));os.chmod(sql,0o600)
    cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close();url=f'http://127.0.0.1:{port}'
    release_server=None
    log=(work/'worker.log').open('w');proc=subprocess.Popen(['node',str(wrangler),'dev','--local','--ip','127.0.0.1','--port',str(port),'--persist-to',str(persist)],cwd=nexus,env=env,stdout=log,stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                if request(url+'/v1/health')[0]==200:break
            except (OSError,urllib.error.URLError):pass
            if proc.poll() is not None:raise RuntimeError('Local Worker exited; inspect worker.log')
            time.sleep(.1)
        else:raise RuntimeError('Worker failed to start')
        runs=[];receipts=[];submitted=[]
        for i,name in enumerate(('A','B')):
            folder=work/name;folder.mkdir(); out=Outbox(folder/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint=url,allow_loopback_http=True)
            X,y=make_classification(n_samples=130,n_features=6,n_informative=4,n_redundant=0,class_sep=1.1,random_state=101+i)
            X=pd.DataFrame(X,columns=['private_canary_'+str(j) for j in range(6)])
            settings=SearchSettings(time_budget_s=22,trial_timeout_s=8,max_trials=7,shortlist_size=5,finalists=3,folds=2,seed=42,
                symbolic='off',signal_backends=False,ensemble=False,experience_mode='read_write',experience_path=str(folder/'experience.sqlite3'),lineage_id='synthetic-lineage-'+name,
                candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
            model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),settings).fit(X,y)
            with sqlite3.connect(folder/'experience.sqlite3') as db:run_id=db.execute('select run_id from runs').fetchone()[0]
            batches=project_run(folder/'experience.sqlite3',run_id,out,'dev.synthetic.00'+str(i+1))
            if not batches:raise RuntimeError('No valid projected trials')
            if b'private_canary' in b''.join(map(encode,batches)):raise RuntimeError('Private name leaked')
            for batch in batches:
                out.enqueue(batch);result=sync_once(out,url,tokens[name],allow_loopback_http=True)
                if result['status']!='acknowledged':raise RuntimeError('Synchronization failed: '+str(result))
                state=out.db.execute('select receipt from batches where batch_id=?',(batch['batch_id'],)).fetchone();receipt=json.loads(state[0]);receipts.append(receipt)
                code,repeat=request(url+'/v1/contributions',tokens[name],batch)
                if code!=200 or repeat['receipt_id']!=receipt['receipt_id']:raise RuntimeError('Duplicate retry failed')
                code,moderated=request(url+'/v1/operator/moderate',tokens['operator'],{'installation_id':ids[name],'batch_id':batch['batch_id'],'status':'accepted','reason':'reviewed'})
                if code!=200:raise RuntimeError('Moderation failed: '+str(moderated))
                submitted.append((name,batch))
            runs.append({'installation':name,'train_rows':130,'validation_score':model.report_['validation_score'],'selection':model.report_['selected_pipeline']['id'],
                         'trial_count':model.report_['search']['n_trials'],'projected_trials':sum(len(b['trials']) for b in batches),'quality_trials':sum(t['relative_quality_bin'] is not None for b in batches for t in b['trials'])})
            out.close()
        code,water=request(url+'/v1/forge/watermark',tokens['reader']);assert code==200
        code,export=request(url+f"/v1/forge/export?after_seq=0&through_seq={water['batch_seq']}&eligibility_epoch={water['eligibility_epoch']}&limit=20",tokens['reader']);assert code==200
        owners={r['installation_id'] for r in export['records']};assert owners=={ids['A'],ids['B']}
        from forge.nexus_reader import NexusReader
        reader=NexusReader(url,tokens['reader'],allow_loopback_http=True)
        forge_snapshot=reader.export();assert len(forge_snapshot['records'])==2
        reader.assert_current(forge_snapshot)
        from paretosignal.cortex.empirical import fit
        from paretosignal.cortex.packages import make_package,verify_package
        from cryptography.hazmat.primitives import serialization
        from datetime import timedelta
        import base64
        from forge.release import create_key,build
        policy=fit(forge_snapshot['records']);assert policy['source_counts']['installations']==2
        reader.assert_current(forge_snapshot)
        code,check=request(url+'/v1/forge/watermark',tokens['reader']);assert code==200 and check['eligibility_epoch']==water['eligibility_epoch']
        passphrase=secrets.token_bytes(32);keypath=work/'test-signing-key.pem';publicpath=work/'test-public-keys.json'
        create_key(keypath,publicpath,'ephemeral_test',passphrase)
        source=encode(forge_snapshot);candidate=encode({'format':1,'snapshot_sha256':hashlib.sha256(source).hexdigest(),'exclusions':[],'policy':policy})
        build(source,candidate,reader,keypath,passphrase,key_id='ephemeral_test',sequence=1,revision=1,revoked=[],out=work/'signed-pilot',approved=True)
        public=base64.b64decode(json.loads(publicpath.read_text())['ephemeral_test'])
        private=serialization.load_pem_private_key(keypath.read_bytes(),password=passphrase)
        expires=(datetime.now(timezone.utc)+timedelta(days=7)).isoformat()
        package=(work/'signed-pilot/cesr-intelligence-pilot-1.json').read_bytes()
        verified=verify_package(package,{'ephemeral_test':public});(work/'experimental_policy.json').write_bytes(package)
        from paretosignal.cortex.activation import PackageStore,create_index
        from hashlib import sha256
        idx1=(work/'signed-pilot/index.json').read_bytes()
        import http.server,threading,functools
        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self,*args):pass
        release_server=http.server.ThreadingHTTPServer(('127.0.0.1',0),functools.partial(QuietHandler,directory=str(work/'signed-pilot')))
        thread=threading.Thread(target=release_server.serve_forever,daemon=True);thread.start()
        source_url=f'http://127.0.0.1:{release_server.server_port}'
        from paretosignal.cortex.update import check_update
        receive=Outbox(work/'C-receive.sqlite3');receive.configure('receive_only')
        client_store=PackageStore(work/'C-intelligence.sqlite3',{'ephemeral_test':public})
        check_update(receive,client_store,source_url,allow_loopback_http=True)
        snapshot=client_store.active();assert snapshot and snapshot.sequence==1
        try:client_store.activate(idx1,package+b'corrupt')
        except ValueError:pass
        else:raise RuntimeError('Corrupt package unexpectedly accepted')
        assert client_store.active().sequence==1
        CX,Cy=make_classification(n_samples=130,n_features=6,n_informative=4,n_redundant=0,class_sep=1.1,random_state=103)
        CX=pd.DataFrame(CX,columns=['private_canary_'+str(j) for j in range(6)])
        csettings=SearchSettings(time_budget_s=22,trial_timeout_s=8,max_trials=7,shortlist_size=5,finalists=3,folds=2,seed=42,
            symbolic='off',signal_backends=False,ensemble=False,experience_mode='off',lineage_id='dev.synthetic.003',
            candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
        ctask=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
        cold=AutoML(ctask,csettings).fit(CX,Cy)
        active=AutoML(ctask,csettings,policy_snapshot=snapshot).fit(CX,Cy)
        import numpy as np
        from paretosignal.automl.artifacts import load_bundle
        cresults={}
        for name,model in [('cold',cold),('global',active)]:
            bundle_path=work/('C-'+name+'-model');model.save(bundle_path)
            if not np.array_equal(model.predict(CX),load_bundle(bundle_path).predict(CX)):raise RuntimeError('Bundle inference mismatch')
            cresults[name]={'validation_score':model.report_['validation_score'],'selection':model.report_['selected_pipeline']['id'],
                'search_elapsed_s':model.report_['search']['elapsed_s'],'trials':model.report_['search']['n_trials'],'export_inference_verified':True,
                'route':[r['id'] for r in model.report_['routing']],
                'evaluated':[{'pipeline_id':r['pipeline_id'],'params':r['params'],'status':r['status']} for r in model.leaderboard_],
                'global_intelligence':model.report_['global_intelligence']}
        assert cresults['global']['global_intelligence']['enabled']
        changed = cresults['cold']['route'] != cresults['global']['route'] or cresults['cold']['evaluated'] != cresults['global']['evaluated']
        cresults['traceable_decision_changed']=changed
        if not changed:raise RuntimeError('The global prior did not change a real evaluated decision')
        # Twelve synthetic, separately provisioned clients issue simultaneous
        # duplicate retries; these batches remain quarantined and do not train Cortex.
        import copy,concurrent.futures,statistics,math
        template=submitted[0][1]; jobs=[]
        for i in range(12):
            batch=copy.deepcopy(template)
            batch['batch_id']=str(uuid.uuid4());batch['run_token']=str(uuid.uuid4());batch['task_token']=str(uuid.uuid4())
            for trial in batch['trials']:trial['event_id']=str(uuid.uuid4())
            for _ in range(2):jobs.append((f'L{i:02}',batch))
        def send(job):
            started=time.monotonic();code,body=request(url+'/v1/contributions',tokens[job[0]],job[1]);return job[0],code,body,time.monotonic()-started
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:load_results=list(pool.map(send,jobs))
        errors=[x for x in load_results if x[1]!=200]
        if errors:raise RuntimeError('Local concurrency errors: '+str([(x[0],x[1],x[2]) for x in errors]))
        for i in range(12):
            values=[x[2]['receipt_id'] for x in load_results if x[0]==f'L{i:02}']
            if len(values)!=2 or len(set(values))!=1:raise RuntimeError('Duplicate receipt mismatch')
        latencies=sorted(x[3]*1000 for x in load_results)
        # Exercise actual server-side limits against the same local D1 instance.
        def fresh_batch():
            b=copy.deepcopy(template);b['batch_id']=str(uuid.uuid4());b['run_token']=str(uuid.uuid4());b['task_token']=str(uuid.uuid4())
            for t in b['trials']:t['event_id']=str(uuid.uuid4())
            return b
        qb=fresh_batch();code,first_q=request(url+'/v1/contributions',tokens['Q0'],qb);assert code==200
        day=datetime.now(timezone.utc).strftime('%Y-%m-%d')
        sql=work/'test-quotas.sql'
        sql.write_text("UPDATE daily_quota SET accepted_batches=100 WHERE installation_id='%s' AND utc_day='%s';\n"%(ids['Q0'],day)+
            "INSERT INTO daily_quota(installation_id,utc_day,accepted_batches,used_bytes,request_attempts) VALUES('%s','%s',0,3145720,0);\n"%(ids['Q1'],day)+
            "INSERT INTO daily_quota(installation_id,utc_day,accepted_batches,used_bytes,request_attempts) VALUES('%s','%s',0,0,500);\n"%(ids['Q2'],day))
        cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
        code,replay=request(url+'/v1/contributions',tokens['Q0'],qb);assert code==200 and replay['receipt_id']==first_q['receipt_id']
        assert request(url+'/v1/contributions',tokens['Q0'],fresh_batch())[0]==429
        assert request(url+'/v1/contributions',tokens['Q1'],fresh_batch())[0]==429
        assert request(url+'/v1/contributions',tokens['Q2'],fresh_batch())[0]==429
        assert request(url+'/v1/operator/maintenance',tokens['A'],{'action':'pause','limit':1})[0]==403
        code,before_storage=request(url+'/v1/operator/status',tokens['operator']);assert code==200
        assert request(url+'/v1/operator/maintenance',tokens['operator'],{'action':'pause','limit':1})[0]==200
        assert request(url+'/v1/contributions',tokens['Q3'],fresh_batch())[0]==503
        assert request(url+'/v1/operator/maintenance',tokens['operator'],{'action':'resume','limit':1})[0]==200
        sql=work/'test-storage.sql';sql.write_text('UPDATE service_state SET payload_limit_bytes=live_payload_bytes+1 WHERE singleton=1;')
        cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
        assert request(url+'/v1/contributions',tokens['Q3'],fresh_batch())[0]==503
        sql=work/'test-storage-reset.sql';sql.write_text('UPDATE service_state SET payload_limit_bytes=157286400 WHERE singleton=1;')
        cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
        old=(datetime.now(timezone.utc)-timedelta(days=91)).isoformat()
        sql=work/'test-expiry.sql';sql.write_text("UPDATE batches SET received_at='%s' WHERE installation_id='%s' AND batch_id='%s';"%(old,ids['Q0'],qb['batch_id']))
        cmd('d1','execute','cesr-nexus-local','--local','--persist-to',persist,'--file',sql);sql.unlink()
        code,purged=request(url+'/v1/operator/maintenance',tokens['operator'],{'action':'purge_expired','limit':20});assert code==200 and purged['affected']==1
        code,after_storage=request(url+'/v1/operator/status',tokens['operator']);assert code==200 and after_storage['live_payload_bytes']<before_storage['live_payload_bytes']
        code,expired=request(url+'/v1/contributions/'+qb['batch_id'],tokens['Q0']);assert code==200 and expired['status']=='withdrawn'
        wb=fresh_batch();assert request(url+'/v1/contributions',tokens['W'],wb)[0]==200
        all_request={'request_id':str(uuid.uuid4()),'scope':'all','token':'all'}
        assert request(url+'/v1/withdrawals',tokens['W'],all_request)[0]==200
        assert request(url+'/v1/withdrawals',tokens['W'],all_request)[0]==200
        assert request(url+'/v1/withdrawals/'+all_request['request_id'],tokens['W'])[0]==200
        assert request(url+'/v1/contributions',tokens['W'],wb)[0]==401
        load={'clients':12,'requests':len(load_results),'http_errors':len(errors),'distinct_receipts':len(set(x[2]['receipt_id'] for x in load_results)),
              'median_ms':statistics.median(latencies),'p95_ms':latencies[math.ceil(.95*len(latencies))-1],
              'worker_cpu_and_d1_row_usage':'not_available_in_local_check','quarantined_only':True}
        bbatch=next(b for n,b in submitted if n=='B')
        abatch=next(b for n,b in submitted if n=='A')
        assert request(url+'/v1/contributions/'+abatch['batch_id'],tokens['B'])[0]==404
        assert request(url+'/v1/forge/watermark',tokens['A'])[0]==403
        conflicting=copy.deepcopy(abatch);conflicting['trials'][0]['runtime_s_bin']=10 if conflicting['trials'][0]['runtime_s_bin']!=10 else 15
        assert request(url+'/v1/contributions',tokens['A'],conflicting)[0]==409
        from paretosignal.collective.client import withdraw
        bout=Outbox(work/'B'/'outbox.sqlite3');bout.configure('offline')
        deletion=withdraw(bout,url,tokens['B'],scope='task',scope_token=bbatch['task_token'],allow_loopback_http=True,allow_offline_request=True)
        assert deletion['status']=='complete'
        repeated=withdraw(bout,url,tokens['B'],request_id=deletion['request_id'],allow_loopback_http=True,allow_offline_request=True)
        assert repeated['status']=='complete';bout.close()
        delayed=copy.deepcopy(bbatch);delayed['batch_id']=str(uuid.uuid4())
        assert request(url+'/v1/contributions',tokens['B'],delayed)[0]==403
        code,stale=request(url+f"/v1/forge/export?after_seq=0&through_seq={water['batch_seq']}&eligibility_epoch={water['eligibility_epoch']}&limit=20",tokens['reader']);assert code==409
        try:reader.assert_current(forge_snapshot)
        except ValueError:pass
        else:raise RuntimeError('Forge did not detect stale snapshot')
        code,newwater=request(url+'/v1/forge/watermark',tokens['reader']);assert code==200
        code,newexport=request(url+f"/v1/forge/export?after_seq=0&through_seq={newwater['batch_seq']}&eligibility_epoch={newwater['eligibility_epoch']}&limit=20",tokens['reader']);assert code==200
        fresh=reader.export();reader.assert_current(fresh)
        rebuilt=fit(fresh['records']);assert rebuilt['source_counts']['installations']==1
        reader.assert_current(fresh)
        replacement=make_package(rebuilt,private,sequence=2,key_id='ephemeral_test',expires_at=expires)
        code,lastwater=request(url+'/v1/forge/watermark',tokens['reader']);assert code==200 and lastwater['eligibility_epoch']==newwater['eligibility_epoch']
        idx2=create_index(private,revision=2,sequence=2,package_sha256=sha256(replacement).hexdigest(),revoked=[1],key_id='ephemeral_test',expires_at=expires)
        (work/'signed-pilot/cesr-intelligence-pilot-2.json').write_bytes(replacement+b'corrupt')
        (work/'signed-pilot/index.json').write_bytes(idx2)
        try:check_update(receive,client_store,source_url,allow_loopback_http=True)
        except ValueError:pass
        else:raise RuntimeError('Corrupt downloaded package unexpectedly accepted')
        assert client_store.active().sequence==1
        (work/'signed-pilot/cesr-intelligence-pilot-2.json').write_bytes(replacement)
        check_update(receive,client_store,source_url,allow_loopback_http=True);assert client_store.active().sequence==2
        try:client_store.activate(idx1,package)
        except ValueError:pass
        else:raise RuntimeError('Revoked/replayed index unexpectedly accepted')
        client_store.close();receive.close()
        release_server.shutdown();release_server.server_close();release_server=None
        keypath.unlink()
        # Stop the actual local Worker, then perform another local search and
        # queue a contribution. A failed sync must not prevent fit/export.
        import psutil
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):child.terminate()
        except psutil.Error:pass
        proc.terminate();proc.wait(timeout=10)
        try:
            request(url+'/v1/health')
        except (OSError,urllib.error.URLError):pass
        else:raise RuntimeError('Worker unexpectedly remained reachable')
        offX,offy=make_classification(n_samples=130,n_features=6,n_informative=4,n_redundant=0,class_sep=1.1,random_state=101)
        offX=pd.DataFrame(offX,columns=['private_canary_'+str(j) for j in range(6)])
        offsettings=SearchSettings(time_budget_s=15,trial_timeout_s=5,max_trials=5,shortlist_size=4,finalists=2,folds=2,seed=42,symbolic='off',signal_backends=False,ensemble=False,
            experience_mode='read_write',experience_path=str(work/'A'/'experience.sqlite3'),lineage_id='synthetic-lineage-A',candidate_ids=['classification.tabular.raw.logistic','classification.tabular.raw.decision_tree','classification.tabular.raw.gaussian_nb'])
        offline=AutoML(ctask,offsettings).fit(offX,offy);offline.save(work/'A-offline-model')
        if not np.array_equal(offline.predict(offX),load_bundle(work/'A-offline-model').predict(offX)):raise RuntimeError('Offline export mismatch')
        with sqlite3.connect(work/'A'/'experience.sqlite3') as db:offrun=db.execute('select run_id from runs order by started_at desc limit 1').fetchone()[0]
        offbox=Outbox(work/'A'/'outbox.sqlite3');offbatches=project_run(work/'A'/'experience.sqlite3',offrun,offbox,'dev.synthetic.001')
        for b in offbatches:offbox.enqueue(b)
        outage=sync_once(offbox,url,tokens['A'],allow_loopback_http=True);offbox.close()
        if outage['status']!='retry_wait':raise RuntimeError('Outage did not leave a retryable contribution')
        # Restart the same service on its existing D1 state, then retry the
        # durable outbox batch and verify its original ID is acknowledged.
        proc=subprocess.Popen(['node',str(wrangler),'dev','--local','--ip','127.0.0.1','--port',str(port),'--persist-to',str(persist)],cwd=nexus,env=env,stdout=log,stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                if request(url+'/v1/health')[0]==200:break
            except (OSError,urllib.error.URLError):pass
            if proc.poll() is not None:raise RuntimeError('Restarted Worker exited')
            time.sleep(.1)
        else:raise RuntimeError('Restarted Worker unavailable')
        offbox=Outbox(work/'A'/'outbox.sqlite3')
        try:
            offbox.retry(offbatches[0]['batch_id'])
            restarted=sync_once(offbox,url,tokens['A'],allow_loopback_http=True)
        finally:offbox.close()
        if restarted['status']!='acknowledged':raise RuntimeError('Queued sync did not recover after restart')
        result={'scope':'M2 development check; not the complete collective pilot','runs':runs,'accepted_batches_before_withdrawal':len(export['records']),
                'distinct_contributors':len(owners),'same_batch_idempotent':True,'tenant_isolation_and_conflict_checked':True,'withdrawal':'complete','withdrawal_retry_idempotent':True,'delayed_withdrawn_scope_rejected':True,'stale_export_rejected':True,'receipt_count':len(receipts),
                'cortex_source_counts':policy['source_counts'],'policy_sha256':verified['sha256'],'signature_verified':True,'installation_C':cresults,'local_load':load,'replacement_source_counts':rebuilt['source_counts'],'revoked_package_rejected':True,'corrupt_package_preserved_previous':True,'http_policy_update':'passed','outage_local_search_and_export':'passed','outage_sync':outage['status'],'daily_attempt_batch_and_byte_quota':'passed','storage_pause_and_retention':'passed','full_withdrawal_retry_after_revocation':'passed',
                'restart_and_retry':'passed','worker':'Wrangler local D1','remote_deployment':'not_run'}
        (work/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:
        if release_server is not None:release_server.shutdown();release_server.server_close()
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        log.close()
if __name__=='__main__':main()
