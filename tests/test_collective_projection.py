import copy
import json
import sqlite3
import pytest
from paretosignal.automl.experience import ExperienceStore
from paretosignal.automl.contracts import SearchSettings, TaskSpec
from paretosignal.automl.registry import get_pipeline, default_parameters
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.collective.contracts import encode, strict_load, validate_batch


def fixture_run(path, catalogue_id='dev.synthetic.001'):
    db=ExperienceStore(path); task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    profile={'n_rows':128,'n_features':5,'missing_fraction':0.,'class_imbalance':1.}
    from paretosignal.collective.public_data import approved_fingerprints
    run=db.begin_run(fingerprint=next(iter(approved_fingerprints(catalogue_id))),profile=profile,task=task,metric='accuracy',split='iid',split_digest='s',evaluation_signature='e',environment_digest='v',registry_digest='r',seed=42,budget_s=20,settings=SearchSettings(folds=2).to_dict(),lineage_id='lineage')
    for i,family in enumerate(('baseline','logistic','decision_tree')):
        spec=get_pipeline('classification.tabular.raw.'+family)
        trial=db.begin_trial(run,i,spec,default_parameters(spec,profile),42,1,2,'anchor',5,'e','v')
        db.record_fold(trial,0,'a','f',.5+i*.1);db.record_fold(trial,1,'b','f',.5+i*.1)
        db.finish_trial(trial,{'status':'complete','score':.5+i*.1,'loss':-.5-i*.1,'export_verified':True})
    db.finish_run(run,1,'done');db.close();return run


def test_consent_projection_and_privacy(tmp_path):
    out=Outbox(tmp_path/'outbox.sqlite3')
    run=fixture_run(tmp_path/'experience.sqlite3')
    with pytest.raises(ValueError,match='consent'): project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')
    out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    with pytest.raises(ValueError,match='Pre-consent'):project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')
    with pytest.raises(ValueError,match='Protected'):project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001',allow_backfill=True,protected_lineages=['not-this',__import__('paretosignal.automl.experience',fromlist=['lineage_digest']).lineage_digest('lineage')])
    batches=project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001',allow_backfill=True)
    assert len(batches)==1 and len(batches[0]['trials'])==3
    assert sorted(t['relative_quality_bin'] for t in batches[0]['trials'])==[0,50,100]
    raw=encode(batches[0]); assert b'lineage' not in raw and b'a'*64 not in raw and b'loss' not in raw
    out.enqueue(batches[0]);out.enqueue(batches[0]);assert len(out.pending())==1
    out.configure('offline'); assert out.status()['counts']=={}
    with pytest.raises(ValueError):out.pending()
    out.close()


def test_strict_rejection_and_recipe_validation(tmp_path):
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    run=fixture_run(tmp_path/'experience.sqlite3'); batch=project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')[0]
    for mutate in (lambda b:b.update(patient_name='canary'), lambda b:b['trials'][0].update(test_score=.9), lambda b:b['trials'][1]['params'].update(C=float('nan')),lambda b:b['trials'][0].update(relative_quality_bin=101)):
        invalid=copy.deepcopy(batch);mutate(invalid)
        with pytest.raises(ValueError):validate_batch(invalid)
    with pytest.raises(ValueError):strict_load(b'{"x":1,"x":2}')
    with pytest.raises(ValueError):strict_load(b'{"x":NaN}')
    out.close()


def test_offline_never_sends_and_sync_auth_block(tmp_path):
    from paretosignal.collective.client import sync_once
    import urllib.error
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    run=fixture_run(tmp_path/'experience.sqlite3'); batch=project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')[0];out.enqueue(batch)
    class AuthFailure:
        def open(self,request,timeout):
            assert request.full_url=='http://127.0.0.1:8787/v1/contributions'
            assert request.get_header('User-agent') == 'CeSR-Collective/1'
            raise urllib.error.HTTPError(request.full_url,401,'bad',{},None)
    assert sync_once(out,'http://127.0.0.1:8787','a'*43,allow_loopback_http=True,opener=AuthFailure())['status']=='blocked_auth'
    out.configure('offline')
    class NoNetwork:
        def open(self,*args,**kwargs):raise AssertionError('network reached')
    with pytest.raises(ValueError,match='consent'):sync_once(out,'http://127.0.0.1:8787','a'*43,allow_loopback_http=True,opener=NoNetwork())
    with pytest.raises(ValueError,match='HTTPS'):sync_once(out,'http://evil.invalid','a'*43,opener=NoNetwork())
    out.close()


def test_exact_preview_is_required_and_invalidated_by_consent_change(tmp_path):
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    run=fixture_run(tmp_path/'experience.sqlite3')
    batches=project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')
    preview=out.save_preview(batches)
    assert out.approve_preview(preview)==1 and out.pending()[0][1]==batches[0]
    with pytest.raises(ValueError):out.approve_preview(preview)
    preview=out.save_preview(batches);out.configure('receive_only')
    out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    with pytest.raises(ValueError):out.approve_preview(preview)
    assert out.status()['counts']=={}
    out.close()


def test_shared_protocol_fixtures():
    from pathlib import Path
    fixtures=json.loads((Path(__file__).resolve().parents[1]/'schemas/fixtures/contribution_v1.json').read_text())
    for batch in fixtures['valid']:validate_batch(batch)
    for sample in fixtures['invalid']:
        with pytest.raises(ValueError):validate_batch(sample['batch'])


def test_public_catalogue_refuses_mismatched_training_fingerprint(tmp_path):
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    run=fixture_run(tmp_path/'experience.sqlite3','dev.synthetic.001')
    with pytest.raises(ValueError,match='does not match'):
        project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.002')
    out.close()


def test_sync_rejects_destination_changed_after_consent(tmp_path):
    from paretosignal.collective.client import sync_once
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    class NoNetwork:
        def open(self,*args,**kwargs):raise AssertionError('No network permitted')
    with pytest.raises(ValueError,match='Destination'):
        sync_once(out,'http://127.0.0.1:8788','a'*43,allow_loopback_http=True,opener=NoNetwork())
    out.close()


def test_outbox_rejects_foreign_database_without_mutating_it(tmp_path):
    path=tmp_path/'foreign.sqlite3'
    with sqlite3.connect(path) as db:db.execute('create table user_data(x)');db.execute('insert into user_data values (7)')
    before=path.read_bytes()
    with pytest.raises(ValueError,match='Unrecognized'):Outbox(path)
    assert path.read_bytes()==before


def test_repeated_network_failures_pause_and_can_be_manually_retried(tmp_path):
    from paretosignal.collective.client import sync_once
    import urllib.error
    out=Outbox(tmp_path/'outbox.sqlite3');out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True)
    run=fixture_run(tmp_path/'experience.sqlite3');batch=project_run(tmp_path/'experience.sqlite3',run,out,'dev.synthetic.001')[0];out.enqueue(batch)
    with out.db:out.db.execute('UPDATE batches SET attempts=7 WHERE batch_id=?',(batch['batch_id'],))
    class Failing:
        def open(self,*args,**kwargs):raise urllib.error.URLError('offline')
    result=sync_once(out,'http://127.0.0.1:8787','a'*43,allow_loopback_http=True,opener=Failing())
    assert result['status']=='paused_retry'
    out.retry(batch['batch_id']);assert out.pending()[0][0]==batch['batch_id']
    out.close()
