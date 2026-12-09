import copy
import hashlib
import json
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
from paretosignal.automl.contracts import SearchSettings,TaskSpec
from paretosignal.automl.data import dataset_fingerprint
from paretosignal.automl.experience import ExperienceStore
from paretosignal.automl.registry import get_pipeline,default_parameters
from paretosignal.automl.validation import make_splits
from paretosignal.cortex.local_research import fit_sources,make_local_package,VerifiedLocalResearchPolicy
from paretosignal.cortex.packages import verify_package


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_source(tmp_path):
    rng=np.random.default_rng(44);X=rng.normal(size=(120,8));y=np.tile([0,1],60);groups=np.repeat(np.arange(12),10).astype(str)
    data=tmp_path/'training.npz';np.savez(data,X=X,y=y,groups=groups)
    _,split=make_splits(y,'classification',folds=3,seed=42,split='group',groups=groups)
    task=TaskSpec(task='classification',input_kind='tabular',metric='balanced_accuracy',split='group')
    profile={'n_rows':120,'n_features':8,'missing_fraction':0.,'class_imbalance':1.}
    ledger=tmp_path/'training.sqlite3';db=ExperienceStore(ledger)
    run=db.begin_run(fingerprint=dataset_fingerprint(X,y),profile=profile,task=task,metric=task.metric,split=task.split,
        split_digest=split['split_sha256'],evaluation_signature='x',environment_digest='e',registry_digest='r',
        seed=42,budget_s=10,settings=SearchSettings(folds=3).to_dict(),lineage_id='public.example')
    for i,family in enumerate(('baseline','logistic','decision_tree')):
        spec=get_pipeline('classification.tabular.raw.'+family)
        trial=db.begin_trial(run,i,spec,default_parameters(spec,profile),42,1,3,'anchor',5,'e','v')
        for fold in range(3):db.record_fold(trial,fold,str(fold),'f',.5+i*.1)
        db.finish_trial(trial,{'status':'complete','score':.5+i*.1,'loss':-.5-i*.1,'export_verified':True})
    db.finish_run(run,1,'done');db.close()
    entry={'lineage':'public.example','dataset_path':str(data),'dataset_sha256':sha(data),
        'ledger_path':str(ledger),'ledger_sha256':sha(ledger),'task':'classification','metric':'balanced_accuracy',
        'split':'group','folds':3,'source_url':'https://example.org/data','license_url':'https://example.org/license','frame_columns':False}
    return {'format':1,'sources':[entry]},(X,y,groups),task


def test_grouped_evidence_signature_and_exclusion(tmp_path):
    manifest,(X,y,groups),task=grouped_source(tmp_path);policy=fit_sources(manifest)
    assert policy['source_counts']=={'lineages':1,'events':3}
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    raw=make_local_package(policy,key);verified=VerifiedLocalResearchPolicy(raw,{'local-research':pub})
    profile={'n_rows':120,'n_features':8,'missing_fraction':0.,'class_imbalance':1.}
    ids=['classification.tabular.raw.logistic']
    assert verified.recommend(profile,task,ids,folds=3)[ids[0]]['support']==1
    assert not verified.recommend(profile,task,ids,folds=3,excluded_lineages=['public.example'])
    assert not verified.recommend(profile,TaskSpec(task='classification',input_kind='tabular',metric='accuracy',split='iid'),ids,folds=3)
    with pytest.raises(ValueError):VerifiedLocalResearchPolicy(raw,{'local-research':b'x'*32})
    doc=json.loads(raw);doc['body']['policy']['entries'][0]['pipelines'][0]['rank']=99
    with pytest.raises(ValueError):VerifiedLocalResearchPolicy(json.dumps(doc).encode(),{'local-research':pub})
    with pytest.raises(ValueError):verify_package(raw,{'local-research':pub})
    with pytest.raises(ValueError,match='No eligible'):fit_sources(manifest,excluded_lineages=['public.example'])


def test_learned_policy_uses_only_other_compatible_lineages(tmp_path):
    from paretosignal.cortex.learned_research import LearnedResearchPolicy
    manifest, _, task = grouped_source(tmp_path)
    policy = fit_sources(manifest)
    entry = policy['entries'][0]; prov = policy['provenance'][0]
    for i in range(1, 4):
        new = copy.deepcopy(entry); new['lineage'] = f'public.other{i}'
        new['profile']['rows_log2_bin'] += i
        for item in new['pipelines']:
            item['rank'] = max(0, min(100, item['rank'] + i * 3))
        policy['entries'].append(new)
        p = copy.deepcopy(prov); p['lineage'] = new['lineage']; policy['provenance'].append(p)
    policy['source_counts']['lineages'] = 4
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    verified = VerifiedLocalResearchPolicy(make_local_package(policy, key), {'local-research': public})
    learned = LearnedResearchPolicy(verified)
    profile = {'n_rows': 120, 'n_features': 8, 'missing_fraction': 0., 'class_imbalance': 1.}
    pid = 'classification.tabular.raw.logistic'
    result = learned.recommend(profile, task, [pid], folds=3, excluded_lineages=['public.example'])
    assert result[pid]['support'] == 3 and result[pid]['recipe_support'] == 0
    assert result[pid]['params'] is None and abs(result[pid]['priority_delta']) <= .5
    assert not learned.recommend(profile, task, [pid], folds=3, excluded_lineages=['public.example', 'public.other1'])
    assert not learned.recommend(profile, task, [pid], folds=2)
    assert verified.recommend(profile, task, [pid], folds=3)[pid]['support'] == 4


def test_regression_portfolio_protects_available_equation():
    from paretosignal.automl.scheduling import protected_portfolio
    from paretosignal.automl.registry import list_pipelines
    task = TaskSpec(task='regression', input_kind='tabular', metric='rmse', split='iid')
    available = list_pipelines('regression', 'tabular')
    result = protected_portfolio(available, task, limit=2)
    assert [item.family for item in result] == ['ridge', 'sparse_equation']
    # If symbolic search is disabled or incompatible, there is no fake anchor.
    no_equations = [s for s in available if s.family != 'sparse_equation']
    assert all(s.family != 'sparse_equation' for s in protected_portfolio(no_equations, task, limit=2))


def test_learned_policy_executes_in_a_sealed_study(tmp_path):
    import base64
    from pathlib import Path
    from paretosignal.automl import audit_protocol
    manifest, (X, y, groups), _ = grouped_source(tmp_path)
    policy = fit_sources(manifest)
    for i in range(1, 3):
        entry = copy.deepcopy(policy['entries'][0]); entry['lineage'] = f'source.{i}'
        provenance = copy.deepcopy(policy['provenance'][0]); provenance['lineage'] = entry['lineage']
        policy['entries'].append(entry); policy['provenance'].append(provenance)
    policy['source_counts']['lineages'] = 3
    key = Ed25519PrivateKey.generate(); public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    package = tmp_path/'learned.json'; package.write_bytes(make_local_package(policy, key))
    keys = tmp_path/'keys.json'; keys.write_text(json.dumps({'local-research':base64.b64encode(public).decode()}))
    train = tmp_path/'eval.npz'; np.savez(train, X=X[:80]+2, y=y[:80], groups=groups[:80])
    dataset={'name':'eval','task':'classification','input_kind':'tabular','metric':'balanced_accuracy','split':'group',
             'lineage_id':'eval.grouped','train':{'path':str(train),'sha256':sha(train)},
             'test':{'path':str(tmp_path/'not-opened.npz'),'sha256':'a'*64}}
    settings={'time_budget_s':15,'trial_timeout_s':8,'max_trials':4,'shortlist_size':4,'folds':3,
              'threads_per_trial':1,'ensemble':False,'symbolic':'off','signal_backends':False}
    config={'datasets':[dataset], 'variants':[{'name':'learned','use_cortex':True,
             'cortex_mode':'learned_research','settings':settings}], 'seeds':[42],
             'local_research_policy':{'package':str(package),'keys':str(keys)}}
    out=tmp_path/'study'; audit_protocol.register(config,out,repo=Path(__file__).resolve().parents[1])
    receipt=audit_protocol.train_registered(out)[0]
    assert receipt['status']=='complete'
    assert receipt['global_intelligence']['channel']=='local_research_learned_v1'
    assert receipt['global_intelligence']['support']==3 and receipt['global_intelligence']['research_anchor_cap']==2
    assert not (tmp_path/'not-opened.npz').exists()
    audit_protocol.seal(out)


def test_tampered_groups_and_ledger_are_rejected(tmp_path):
    manifest,(X,y,groups),_=grouped_source(tmp_path);entry=manifest['sources'][0];data=tmp_path/'training.npz'
    groups=np.roll(groups,1);np.savez(data,X=X,y=y,groups=groups);entry['dataset_sha256']=sha(data)
    with pytest.raises(ValueError,match='split or groups'):fit_sources(manifest)
    entry['ledger_sha256']='0'*64
    with pytest.raises(ValueError,match='checksum'):fit_sources(manifest)


def test_grouped_regression_and_symbolic_evidence_roundtrip(tmp_path):
    from paretosignal.automl.data import profile_data
    from paretosignal.cortex.local_research import validate
    from paretosignal.cortex.learned_research import LearnedResearchPolicy
    rng=np.random.default_rng(45); X=rng.normal(size=(120,4)); y=X[:,0]**2+.1*rng.normal(size=120)
    groups=np.repeat(np.arange(12),10).astype(str)
    data=tmp_path/'regression.npz'; np.savez(data,X=X,y=y,groups=groups)
    _,split=make_splits(y,'regression',folds=3,seed=42,split='group',groups=groups)
    task=TaskSpec(task='regression',input_kind='tabular',metric='rmse',split='group')
    profile=profile_data(X,y,'regression','tabular'); ledger=tmp_path/'regression.sqlite3'; db=ExperienceStore(ledger)
    run=db.begin_run(fingerprint=dataset_fingerprint(X,y),profile=profile,task=task,metric='rmse',split='group',
        split_digest=split['split_sha256'],evaluation_signature='x',environment_digest='e',registry_digest='r',
        seed=42,budget_s=10,settings=SearchSettings(folds=3).to_dict(),lineage_id='regression.source')
    for i,family in enumerate(('baseline','ridge','sparse_equation')):
        spec=get_pipeline('regression.tabular.raw.'+family)
        trial=db.begin_trial(run,i,spec,default_parameters(spec,profile),42,1,3,'anchor',5,'e','v')
        for fold in range(3):db.record_fold(trial,fold,str(fold),'f',1.0-i*.2)
        db.finish_trial(trial,{'status':'complete','score':1.0-i*.2,'loss':1.0-i*.2,'export_verified':True})
    db.finish_run(run,1,'done');db.close()
    source={'lineage':'regression.source','dataset_path':str(data),'dataset_sha256':sha(data),
        'ledger_path':str(ledger),'ledger_sha256':sha(ledger),'task':'regression','metric':'rmse',
        'split':'group','folds':3,'source_url':'https://example.org/data','license_url':'https://example.org/license','frame_columns':False}
    policy=fit_sources({'format':1,'sources':[source]})
    assert policy['format']==2 and policy['source_counts']['events']==3
    equation=next(item for item in policy['entries'][0]['pipelines'] if item['pipeline_id'].endswith('sparse_equation'))
    assert equation['rank']==100
    bad=copy.deepcopy(policy); bad['entries'][0]['pipelines'][-1]['params']['max_features']=1000000
    with pytest.raises(ValueError):validate(bad)
    for i in (1,2):
        entry=copy.deepcopy(policy['entries'][0]);entry['lineage']=f'regression.source.{i}'
        prov=copy.deepcopy(policy['provenance'][0]);prov['lineage']=entry['lineage']
        policy['entries'].append(entry);policy['provenance'].append(prov)
    policy['source_counts']['lineages']=3
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    learned=LearnedResearchPolicy(VerifiedLocalResearchPolicy(make_local_package(policy,key),{'local-research':pub}))
    pid='regression.tabular.raw.sparse_equation'
    assert learned.recommend(profile,task,[pid],folds=3)[pid]['support']==3
    assert not learned.recommend(profile,task,[pid],folds=3,excluded_lineages=['regression.source'])


def test_ecg_future_target_does_not_enter_feature_window(monkeypatch):
    from types import SimpleNamespace
    from scripts import prepare_grouped_ecg_expansion as prepare
    monkeypatch.setattr(prepare.wfdb,'rdheader',lambda path:SimpleNamespace(fs=1))
    beats=np.arange(0,501,dtype=float)
    def annotation(path, extension):
        if extension=='atr':return SimpleNamespace(sample=np.array([0]),symbol=['+'],aux_note=['(N'])
        return SimpleNamespace(sample=beats,symbol=['N']*len(beats))
    monkeypatch.setattr(prepare.wfdb,'rdann',annotation)
    first=prepare.rows_for_record('fake','afdb')[0]
    beats=np.r_[np.arange(0,301,dtype=float),np.arange(301,501,.75)]
    second=prepare.rows_for_record('fake','afdb')[0]
    assert np.allclose(first[0],second[0]) and first[1]==second[1]==0
    assert second[2]>first[2]+10


def test_local_v3_accepts_only_exact_reviewed_defaults():
    from paretosignal.cortex.local_research import _valid_local_recipe
    for family in ('hist_gradient_boosting','rbf_svm','gradient_boosting'):
        pid='classification.tabular.raw.'+family
        params=default_parameters(get_pipeline(pid))
        assert not _valid_local_recipe(pid,params)
        assert _valid_local_recipe(pid,params,extended=True)
        changed=copy.deepcopy(params);changed['scaler']='robust'
        assert not _valid_local_recipe(pid,changed,extended=True)


def test_recorded_fixed_portfolio_is_training_only_and_produces_full_cv(tmp_path):
    from paretosignal.automl import AutoML
    from paretosignal.automl import audit_protocol
    from pathlib import Path
    rng=np.random.default_rng(123);X=rng.normal(size=(120,4));y=np.tile([0,1],60)
    groups=np.repeat(np.arange(12),10).astype(str)
    data=tmp_path/'train.npz';np.savez(data,X=X,y=y,groups=groups)
    ids=['classification.tabular.raw.'+x for x in ('logistic','decision_tree','lda')]
    settings=SearchSettings(search_policy='fixed_portfolio',candidate_ids=ids,time_budget_s=20,
        trial_timeout_s=8,max_trials=4,shortlist_size=4,folds=3,ensemble=False,
        symbolic='off',signal_backends=False,experience_mode='read_write',
        experience_path=str(tmp_path/'experience.sqlite3'),lineage_id='training.portfolio',
        record_fixed_portfolio_training=True)
    task=TaskSpec(task='classification',input_kind='tabular',metric='balanced_accuracy',split='group')
    model=AutoML(task,settings).fit(X,y,groups=groups)
    assert model.experience_run_id_ and sum(r['status']=='complete' for r in model.leaderboard_)>=3
    entry={'lineage':'training.portfolio','dataset_path':str(data),'dataset_sha256':sha(data),
        'ledger_path':settings.experience_path,'ledger_sha256':sha(Path(settings.experience_path)),
        'task':'classification','metric':'balanced_accuracy','split':'group','folds':3,
        'source_url':'https://example.org/data','license_url':'https://example.org/license','frame_columns':False}
    assert fit_sources({'format':1,'sources':[entry]})['source_counts']['events']>=3
    with pytest.raises(ValueError,match='fresh fixed portfolio'):
        SearchSettings(**{**settings.to_dict(),'resume_mode':'warm_start'}).validate()
    dataset={'name':'audit','task':'classification','metric':'balanced_accuracy','split':'group',
        'lineage_id':'audit.group','train':{'path':str(data),'sha256':sha(data)},
        'test':{'path':str(tmp_path/'never.npz'),'sha256':'a'*64}}
    config={'datasets':[dataset],'variants':[{'name':'unsafe','settings':settings.to_dict()}],'seeds':[42]}
    with pytest.raises(ValueError,match='cannot record'):
        audit_protocol.register(config,tmp_path/'audit',repo=Path(__file__).resolve().parents[1])


def test_study_freezes_local_research_and_refuses_fingerprint_alias(tmp_path):
    from paretosignal.automl import audit_protocol
    from pathlib import Path
    repo=Path(__file__).resolve().parents[1]
    manifest,(X,y,groups),_=grouped_source(tmp_path);policy=fit_sources(manifest)
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    package=tmp_path/'policy.json';package.write_bytes(make_local_package(policy,key))
    import base64
    keys=tmp_path/'keys.json';keys.write_text(json.dumps({'local-research':base64.b64encode(pub).decode()}))
    train=tmp_path/'eval.npz';np.savez(train,X=X+1,y=y,groups=groups)
    dataset={'name':'eval','task':'classification','input_kind':'tabular','metric':'balanced_accuracy','split':'group',
             'lineage_id':'eval.other','train':{'path':str(train),'sha256':sha(train)},
             'test':{'path':str(tmp_path/'never-opened.npz'),'sha256':'a'*64}}
    config={'datasets':[dataset],'variants':[{'name':'cold'},{'name':'cortex','use_cortex':True}],
            'seeds':[42],'local_research_policy':{'package':str(package),'keys':str(keys)}}
    plan=audit_protocol.register(config,tmp_path/'study',repo=repo)
    assert plan['local_research_policy'] and not (tmp_path/'never-opened.npz').exists()
    job=next(j for j in plan['jobs'] if j['variant']=='cortex')
    assert job['settings']['excluded_lineages']==['eval.other']
    audit_protocol._load_plan(tmp_path/'study')
    tampered=tmp_path/'study/local_research_package.json';tampered.write_bytes(b'{}')
    with pytest.raises(audit_protocol.AuditProtocolError,match='Cortex'):audit_protocol._load_plan(tmp_path/'study')
    config=copy.deepcopy(config);config['datasets'][0]['train']={'path':manifest['sources'][0]['dataset_path'],'sha256':manifest['sources'][0]['dataset_sha256']}
    with pytest.raises(ValueError,match='fingerprint'):audit_protocol.register(config,tmp_path/'alias',repo=repo)


def test_grouped_research_policy_runs_through_sealed_study(tmp_path):
    import base64
    from pathlib import Path
    from paretosignal.automl import audit_protocol
    manifest,(X,y,groups),_=grouped_source(tmp_path);policy=fit_sources(manifest)
    key=Ed25519PrivateKey.generate();pub=key.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)
    package=tmp_path/'policy.json';package.write_bytes(make_local_package(policy,key))
    keys=tmp_path/'keys.json';keys.write_text(json.dumps({'local-research':base64.b64encode(pub).decode()}))
    train=tmp_path/'eval_train.npz';test=tmp_path/'eval_test.npz'
    np.savez(train,X=X[:80]+2,y=y[:80],groups=groups[:80]);np.savez(test,X=X[80:]+2,y=y[80:],groups=groups[80:])
    dataset={'name':'grouped','task':'classification','input_kind':'tabular','metric':'balanced_accuracy','split':'group',
             'lineage_id':'eval.grouped','train':{'path':str(train),'sha256':sha(train)},
             'test':{'path':str(test),'sha256':sha(test)}}
    settings={'time_budget_s':15,'trial_timeout_s':8,'max_trials':4,'shortlist_size':4,'folds':3,
              'threads_per_trial':1,'ensemble':False,'symbolic':'off','signal_backends':False}
    config={'datasets':[dataset],'variants':[{'name':'cortex','use_cortex':True,'settings':settings}],
            'seeds':[42],'local_research_policy':{'package':str(package),'keys':str(keys)}}
    out=tmp_path/'actual-study';audit_protocol.register(config,out,repo=Path(__file__).resolve().parents[1])
    result=audit_protocol.train_registered(out)
    assert result[0]['status']=='complete' and result[0]['global_intelligence']['enabled']
    assert result[0]['global_intelligence']['channel']=='local_research'
    audit_protocol.seal(out);summary=audit_protocol.evaluate_registered(out)
    assert summary['completed_outcomes']==1
