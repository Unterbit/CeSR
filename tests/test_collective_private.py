import copy,json,uuid
from pathlib import Path
import pytest
from paretosignal.collective.outbox import Outbox
from paretosignal.collective.privacy import project_run
from paretosignal.collective.contracts import validate_batch
from paretosignal.cortex.empirical import fit,recommend
from paretosignal.automl.contracts import TaskSpec
from test_collective_projection import fixture_run


def private_snapshot():
    f=json.loads((Path(__file__).resolve().parents[1]/'schemas/fixtures/contribution_v1.json').read_text())
    base=next(x for x in f['valid'] if x['data_scope']=='reviewed_private_aggregate');out=[]
    owners=[str(uuid.uuid4()),str(uuid.uuid4())]
    for i in range(5):
        b=copy.deepcopy(base);b['batch_id']=str(uuid.uuid4());b['run_token']=str(uuid.uuid4());b['task_token']=str(uuid.uuid4())
        b['trials'][0]['event_id']=str(uuid.uuid4());b['trials'][0]['relative_quality_bin']=80 if i<4 else 20
        out.append({'seq':i+1,'installation_id':owners[0 if i<4 else 1],'batch_id':b['batch_id'],'source_tier':'academic','payload':b})
    return out


def test_private_consent_threshold_projection_and_regrant(tmp_path):
    path=tmp_path/'outbox.sqlite3';out=Outbox(path)
    with pytest.raises(ValueError):out.configure('contribute',authorized=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True,scope='reviewed_private_aggregate')
    out.configure('contribute',authorized=True,private_authorized=True,unrestricted_confirmed=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True,scope='reviewed_private_aggregate')
    db=tmp_path/'experience.sqlite3';run=fixture_run(db)
    with pytest.raises(ValueError,match='at least 256'):project_run(db,run,out)
    import sqlite3
    with sqlite3.connect(db) as c:
        row=json.loads(c.execute('select meta_features_json from datasets').fetchone()[0]);row.update(n_rows=300,n_features=8,n_classes=2,class_imbalance=1)
        c.execute('update datasets set meta_features_json=?',(json.dumps(row),))
    batches=project_run(db,run,out);assert batches[0]['public_catalogue_id'] is None and batches[0]['consent_policy']==2
    out.enqueue(batches[0]);assert len(out.pending())==1
    out.configure('contribute',authorized=True,private_authorized=True,unrestricted_confirmed=True,endpoint='http://127.0.0.1:8787',allow_loopback_http=True,scope='reviewed_private_aggregate')
    assert out.status()['counts']=={}
    with pytest.raises(ValueError,match='Pre-consent'):project_run(db,run,out)
    out.close()


def test_private_policy_suppression_weighting_and_no_individual_exemplars():
    records=private_snapshot()
    with pytest.raises(ValueError,match='sufficiently supported'):fit(records[:4],include_private=True)
    one_source=copy.deepcopy(records)
    for r in one_source:r['installation_id']=one_source[0]['installation_id']
    with pytest.raises(ValueError,match='sufficiently supported'):fit(one_source,include_private=True)
    with pytest.raises(ValueError,match='overlap'):fit(records,include_private=True,exclusions=['dev.synthetic.001'])
    policy=fit(records,include_private=True);group=policy['groups'][0];assert group['lineages']==[]
    cell=group['private_aggregates'][0];assert cell['task_support']==5 and cell['source_support']==2
    assert cell['rank_bin']==50  # equal source weight: (80 + 20) / 2
    raw=json.dumps(policy)
    for record in records:
        assert record['installation_id'] not in raw and record['payload']['task_token'] not in raw
    assert 'params' not in raw and 'profile' not in raw
    task=TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid')
    rec=recommend(policy,{'n_rows':300,'n_features':8},task,[cell['pipeline_id']],folds=2)
    assert rec[cell['pipeline_id']]['params'] is None and rec[cell['pipeline_id']]['recipe_support']==0
    assert not recommend(policy,{'n_rows':100,'n_features':8},task,[cell['pipeline_id']],folds=2)
