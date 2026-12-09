import copy
import hashlib
from pathlib import Path
import numpy as np
import pytest
from paretosignal.automl import audit_protocol as audit
from forge import promotion


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def config_for(study,mode='development'):
    return {'format':1,'mode':mode,'champion':{'study':str(study),'variant':'cold'},
            'candidate':{'study':str(study),'variant':'candidate'},
            'criteria':{'min_lineages':3,'min_mean_gain':.01,'min_lower_gain':0.,
                        'max_lineage_regression':.05,'max_run_regression':.1,'max_runtime_ratio':100.}}


def register_study(tmp_path,*,test_files=True,evidence='synthetic_development'):
    rng=np.random.default_rng(918);datasets=[]
    for i in range(3):
        X=rng.normal(size=(100,5));y=(X[:,0]+.2*X[:,1]>0).astype(int)
        train=tmp_path/f'train{i}.npz';test=tmp_path/f'test{i}.npz'
        np.savez_compressed(train,X=X[:70],y=y[:70])
        if test_files:np.savez_compressed(test,X=X[70:],y=y[70:])
        datasets.append({'name':f'task{i}','task':'classification','metric':'accuracy','input_kind':'tabular','split':'iid',
            'lineage_id':f'synthetic.family{i}','evidence_class':evidence,'evaluation_unit':'iid_rows',
            'train':{'path':str(train),'sha256':sha(train)},
            'test':{'path':str(test),'sha256':sha(test) if test_files else chr(97+i)*64}})
    settings={'time_budget_s':15,'trial_timeout_s':7,'max_trials':2,'shortlist_size':2,
              'folds':2,'threads_per_trial':1,'ensemble':False,'symbolic':'off','signal_backends':False}
    study=tmp_path/'study';plan=audit.register({'datasets':datasets,
        'variants':[{'name':'cold','settings':settings},{'name':'candidate','settings':settings}],
        'seeds':[42]},study,repo=Path(__file__).resolve().parents[1])
    return study,plan


def test_gate_registers_without_opening_test_and_rejects_late_rules(tmp_path):
    study,plan=register_study(tmp_path,test_files=False)
    result=promotion.register(config_for(study),tmp_path/'gate')
    assert result['test_opened'] is False and not (tmp_path/'test0.npz').exists()
    with pytest.raises(audit.AuditProtocolError,match='seal'):
        promotion.assess(tmp_path/'gate')
    audit.write_json(study/'evaluation_started.json',{'seal_sha256':'x'})
    with pytest.raises(ValueError,match='before'):
        promotion.register(config_for(study),tmp_path/'late')
    with pytest.raises(ValueError,match='independent_holdout'):
        promotion.register(config_for(study,'heldout_review'),tmp_path/'unsafe')


def test_gate_rejects_mismatched_search_and_metric_mix(tmp_path):
    study,plan=register_study(tmp_path,test_files=False)
    candidate=tmp_path/'other';candidate.mkdir()
    changed=copy.deepcopy(plan);next(j for j in changed['jobs'] if j['variant']=='candidate')['settings']['time_budget_s']=999
    # Update the protocol digest; matching still catches an incompatible arm.
    changed['plan_sha256']=audit.digest({k:v for k,v in changed.items() if k!='plan_sha256'})
    audit.write_json(candidate/'protocol.json',changed)
    cfg=config_for(study);cfg['candidate']['study']=str(candidate)
    with pytest.raises(ValueError,match='same search'):
        promotion.register(cfg,tmp_path/'gate')


def test_sealed_gate_recomputes_scores_and_blocks_posthoc_registration(tmp_path):
    study,plan=register_study(tmp_path)
    config=config_for(study)
    config['criteria']['recall_guard']={'positive_label':'1','min_recall':1.,'max_regression':0.}
    gate=tmp_path/'gate';promotion.register(config,gate)
    receipts=audit.train_registered(study)
    assert len(receipts)==6 and all(r['status']=='complete' for r in receipts)
    audit.seal(study)
    result=promotion.assess(gate)
    assert result['status']=='development_only' and result['checks_passed'] is False
    assert result['checks']['all_pairs_complete'] and len(result['lineage_gains'])==3
    assert all('recall' in row['candidate_metrics'] for row in result['pairs'])
    assert result['checks']['recall_guard']==all(row['candidate_metrics']['recall']>=1. for row in result['pairs'])
    assert result['checks']['recall_guard'] is False
    assert result['activated'] is False and result['published'] is False
    assert (study/'evaluation_started.json').is_file()
    with pytest.raises(ValueError,match='before'):
        promotion.register(config_for(study),tmp_path/'posthoc')
    with pytest.raises(ValueError,match='already assessed'):
        promotion.assess(gate)
