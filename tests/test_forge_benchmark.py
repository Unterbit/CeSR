import json
from pathlib import Path
import numpy as np
import pytest
from paretosignal.automl.registry import list_pipelines, get_pipeline, build_pipeline, default_parameters
from paretosignal.automl.contracts import SearchSettings
from forge.benchmark import build_config, comparison


def test_conservative_cortex_arm_requires_research_package():
    manifest={'format':1,'datasets':[{'name':'test'}]}
    with pytest.raises(ValueError,match='requires a local research'):
        build_config(manifest,'prior.sqlite3',conservative_research_cortex=True)
    cfg=build_config(manifest,'prior.sqlite3',research_cortex_package='policy.json',
                     research_cortex_keys='keys.json',learned_research_cortex=True,conservative_research_cortex=True)
    arms={v['name']:v for v in cfg['variants']}
    assert arms['conservative_cortex']['cortex_mode']=='conservative_research'
    assert arms['conservative_cortex']['settings']==arms['learned_cortex']['settings']==arms['cold']['settings']


def test_experimental_families_are_opt_in_and_build():
    old={s.id for s in list_pipelines(task='classification',input_kind='tabular')}
    new={s.id for s in list_pipelines(task='classification',input_kind='tabular',include_experimental=True)}
    assert new-old==({f'classification.tabular.{rep}.{family}' for rep in ('raw','pca')
                    for family in ('bernoulli_nb','ridge_classifier','elastic_logistic','spline_logistic')}
                    | {f'classification.tabular.raw.{family}' for family in ('xgboost','lightgbm','catboost')})
    X=np.random.default_rng(2).normal(size=(50,4));y=np.tile([0,1],25)
    for family in ('bernoulli_nb','ridge_classifier','elastic_logistic','spline_logistic'):
        spec=get_pipeline(f'classification.tabular.raw.{family}')
        m=build_pipeline(spec,default_parameters(spec),profile={'n_rows':50,'n_features':4},seed=42)
        m.fit(X,y); assert len(m.predict(X))==50
    assert SearchSettings().experimental_models is False


def test_benchmark_creates_matched_arms_and_rejects_invalid_inputs():
    manifest={'format':1,'datasets':[{'name':'test'}],'excluded_lineages':['related.variant']}
    config=build_config(manifest,'prior.sqlite3',budget=30,max_trials=8,folds=3,threads=1,seeds=[42,43],experimental_models=True)
    cold, guided=(v['settings'] for v in config['variants'])
    assert {k:v for k,v in guided.items() if k not in ('experience_mode','meta_routing')}==cold
    assert guided['experience_mode']=='read' and guided['meta_routing']=='neighbors'
    assert config['excluded_lineages']==['related.variant']
    with pytest.raises(ValueError): build_config(manifest,'prior.sqlite3',seeds=[42,42])
    with pytest.raises(ValueError): build_config({**manifest,'excluded_lineages':['']},'prior.sqlite3')
    with pytest.raises((ValueError,OSError)): comparison(Path('nonexistent-study'))


def test_learned_research_arm_is_opt_in_and_keeps_symbolic_available():
    manifest = {'format': 1, 'datasets': [{'name': 'test'}]}
    config = build_config(manifest, 'prior.sqlite3', research_cortex_package='policy.json',
                          research_cortex_keys='keys.json', learned_research_cortex=True)
    arms = {item['name']: item for item in config['variants']}
    assert arms['cortex'].get('cortex_mode', 'empirical') == 'empirical'
    assert arms['learned_cortex']['cortex_mode'] == 'learned_research'
    assert all(v['settings']['symbolic'] == 'auto' for v in config['variants'])
    with pytest.raises(ValueError, match='requires a local'):
        build_config(manifest, 'prior.sqlite3', learned_research_cortex=True)

def test_experimental_models_complete_bounded_search_and_export(tmp_path):
    from sklearn.datasets import make_classification
    from paretosignal.automl import AutoML,TaskSpec,load_bundle
    X,y=make_classification(n_samples=100,n_features=6,n_informative=4,random_state=61)
    for family in ('bernoulli_nb','ridge_classifier'):
        identifier=f'classification.tabular.raw.{family}'
        cfg=SearchSettings(experimental_models=True,search_policy='fixed_portfolio',candidate_ids=[identifier],
            time_budget_s=20,trial_timeout_s=8,max_trials=3,shortlist_size=3,folds=2,ensemble=False,
            symbolic='off',signal_backends=False,threads_per_trial=1)
        model=AutoML(TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),cfg).fit(X,y)
        assert any(row.get('pipeline_id')==identifier and row.get('status')=='complete' and row.get('export_verified') for row in model.leaderboard_)
        out=tmp_path/family; model.save(out)
        assert np.array_equal(model.predict(X),load_bundle(out).predict(X))

def test_signed_cortex_study_freezes_policy_and_excludes_related_families(tmp_path):
    import base64, hashlib
    from datetime import datetime,timedelta,timezone
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
    from paretosignal.collective.contracts import CATALOGUE_DIGEST
    from paretosignal.cortex.packages import make_package
    from paretosignal.automl.experience import ExperienceStore
    from paretosignal.automl import audit_protocol
    from forge.benchmark import register
    X=np.arange(60,dtype=float).reshape(20,3); y=np.tile([0,1],10)
    train=tmp_path/'train.npz';np.savez(train,X=X,y=y)
    test=tmp_path/'not_opened.npz'
    manifest={'format':1,'excluded_lineages':['dev.synthetic.002'],'datasets':[{'name':'audit','task':'classification','metric':'accuracy','input_kind':'tabular','split':'iid','lineage_id':'dev.synthetic.001','evidence_class':'synthetic_development','evaluation_unit':'iid_rows','train':{'path':str(train),'sha256':hashlib.sha256(train.read_bytes()).hexdigest()},'test':{'path':str(test),'sha256':'b'*64}}]}
    store=ExperienceStore(tmp_path/'prior.sqlite3');store.close()
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    policy={'format':1,'type':'empirical_v1','feature_schema':1,'registry_digest':CATALOGUE_DIGEST,
      'groups':[{'task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid','folds':3,
      'lineages':[{'catalogue_id':'dev.synthetic.001','profile':{'rows_log2_bin':5,'features_log2_bin':2,'missing_bin':0,'imbalance_bin':0},
      'pipelines':[{'pipeline_id':'classification.tabular.raw.logistic','rank':80.,'runtime_s':1.,'params':{'C':1.,'class_weight':None,'scaler':'standard'}}]}]}],
      'source_counts':{'installations':1,'public_lineages':1,'events':1}}
    pkg=tmp_path/'policy.json';pkg.write_bytes(make_package(policy,key,sequence=1,key_id='test',expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()))
    keys=tmp_path/'keys.json';keys.write_text(json.dumps({'test':base64.b64encode(pub).decode()}))
    out=tmp_path/'study';result=register(manifest,tmp_path/'prior.sqlite3',out,repo=Path(__file__).resolve().parents[1],cortex_package=pkg,cortex_keys=keys)
    assert result['registered_runs']==3 and not test.exists()
    plan=audit_protocol._load_plan(out);cortex=next(j for j in plan['jobs'] if j['variant']=='cortex')
    assert cortex['use_cortex'] and set(cortex['settings']['excluded_lineages'])=={'dev.synthetic.001','dev.synthetic.002'}
    assert set(plan['experience_snapshot']['excluded_lineages'])=={'dev.synthetic.001','dev.synthetic.002'}
    (out/'cortex_package.json').write_text('{}')
    with pytest.raises(audit_protocol.AuditProtocolError,match='Cortex'):
        audit_protocol._load_plan(out)
    with pytest.raises(ValueError,match='both'):
        build_config(manifest,tmp_path/'prior.sqlite3',cortex_package=pkg)

def test_cortex_private_aggregate_rejected_before_blind_study(tmp_path):
    import base64,hashlib
    from datetime import datetime,timedelta,timezone
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
    from paretosignal.collective.contracts import CATALOGUE_DIGEST
    from paretosignal.cortex.packages import make_package
    from paretosignal.automl.experience import ExperienceStore
    from forge.benchmark import register
    tr=tmp_path/'train.npz';np.savez(tr,X=np.arange(60).reshape(20,3),y=np.tile([0,1],10))
    manifest={'format':1,'datasets':[{'name':'a','task':'classification','metric':'accuracy','lineage_id':'a','train':{'path':str(tr),'sha256':hashlib.sha256(tr.read_bytes()).hexdigest()},'test':{'path':str(tmp_path/'test.npz'),'sha256':'a'*64}}]}
    store=ExperienceStore(tmp_path/'source.db');store.close();key=Ed25519PrivateKey.generate()
    policy={'format':1,'type':'empirical_v1','feature_schema':1,'registry_digest':CATALOGUE_DIGEST,'source_counts':{'installations':2,'public_lineages':0,'events':5},'groups':[{'task':'classification','input_kind':'tabular','metric':'accuracy','split':'iid','folds':3,'lineages':[],'private_aggregates':[{'pipeline_id':'classification.tabular.raw.logistic','rank_bin':80,'task_support':5,'source_support':2}]}]}
    pkg=tmp_path/'policy';pkg.write_bytes(make_package(policy,key,sequence=1,key_id='k',expires_at=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()))
    keys=tmp_path/'keys';keys.write_text(json.dumps({'k':base64.b64encode(key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode()}))
    with pytest.raises(ValueError,match='private aggregate'):
        register(manifest,tmp_path/'source.db',tmp_path/'study',repo=Path(__file__).resolve().parents[1],cortex_package=pkg,cortex_keys=keys)
    assert not (tmp_path/'study'/'protocol.json').exists()

def test_comparison_retains_failed_pairs_and_checks_recorded_outcomes(monkeypatch,tmp_path):
    from forge import benchmark
    plan={'plan_sha256':'plan','datasets':[{'name':'d','metric':'rmse'}],'seeds':[7],
          'jobs':[{'run_id':'cold','dataset':'d','variant':'cold','settings':{'seed':7}},
                  {'run_id':'neighbors','dataset':'d','variant':'neighbors','settings':{'seed':7}}]}
    seal={'seal_sha256':'seal'}
    base={'dataset':'d','seed':7,'metric':'rmse','training_wall_s':3}
    cold={**base,'run_id':'cold','variant':'cold','status':'complete','score':2.0}
    guided={**base,'run_id':'neighbors','variant':'neighbors','status':'failed','score':None}
    summary={'plan_sha256':'plan','runs':[cold,guided]}
    details={r['run_id']:{**r,'plan_sha256':'plan','seal_sha256':'seal'} for r in [cold,guided]}
    monkeypatch.setattr(benchmark.audit,'verify_seal',lambda path:(plan,seal))
    monkeypatch.setattr(benchmark.audit,'read_json',lambda path:summary if Path(path).name=='summary.json' else details[Path(path).parent.name])
    pair=benchmark.comparison(tmp_path)['pairs'][0]
    assert pair['neighbors_status']=='failed' and pair['gain_in_metric_units'] is None
    details['cold']['score']=1.0
    with pytest.raises(ValueError,match='differs'):
        benchmark.comparison(tmp_path)
