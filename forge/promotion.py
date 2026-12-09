"""Preregistered, fail-closed local comparison for policy review.

This produces evidence for a human reviewer. It never activates or publishes a
policy. Source and dataset declarations are not proof of independence.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
from paretosignal.automl import audit_protocol as audit

FORMAT='forge-policy-gate-1'
METRICS={'accuracy','balanced_accuracy','f1_macro','rmse','mae','r2'}


def _finite(value, name, *, minimum=None):
    if type(value) not in (int,float) or not math.isfinite(value) or (minimum is not None and value<minimum):
        raise ValueError(f'Invalid {name}.')
    return float(value)


def _matched(config, *, verify_source=True):
    if not isinstance(config,dict) or set(config)!={'format','mode','champion','candidate','criteria'} or type(config['format']) is not int or config['format']!=1:
        raise ValueError('Use a format 1 policy-gate configuration.')
    if config['mode'] not in ('development','heldout_review'):raise ValueError('Choose development or heldout_review.')
    criteria=config['criteria']
    required={'min_lineages','min_mean_gain','min_lower_gain','max_lineage_regression','max_run_regression','max_runtime_ratio'}
    if not isinstance(criteria,dict) or not required <= set(criteria) or set(criteria)-required-{'recall_guard'}:
        raise ValueError('Declare all policy-gate thresholds before testing.')
    guard=criteria.get('recall_guard')
    if guard is not None:
        if not isinstance(guard,dict) or set(guard)!={'positive_label','min_recall','max_regression'} or not isinstance(guard['positive_label'],str) or not guard['positive_label']:
            raise ValueError('Recall guard requires a positive label, minimum recall and maximum regression.')
        if _finite(guard['min_recall'],'minimum recall',minimum=0)>1 or _finite(guard['max_regression'],'recall regression',minimum=0)>1:
            raise ValueError('Recall guard thresholds must be between zero and one.')
    n=criteria['min_lineages']
    if type(n) is not int or n<3 or n>100:
        raise ValueError('Invalid minimum distinct lineage count.')
    min_mean=_finite(criteria['min_mean_gain'],'minimum mean gain',minimum=0)
    _finite(criteria['min_lower_gain'],'minimum lower confidence bound',minimum=0)
    if config['mode']=='heldout_review' and min_mean<=0:raise ValueError('Held-out review requires a positive minimum mean gain.')
    _finite(criteria['max_lineage_regression'],'maximum lineage regression',minimum=0)
    _finite(criteria['max_run_regression'],'maximum individual-run regression',minimum=0)
    _finite(criteria['max_runtime_ratio'],'maximum runtime ratio',minimum=1)
    plans={};paths={};jobs={}
    for side in ('champion','candidate'):
        spec=config[side]
        if not isinstance(spec,dict) or set(spec)!={'study','variant'} or not isinstance(spec['variant'],str) or not spec['variant']:
            raise ValueError('Each side needs a study path and variant name.')
        path=Path(spec['study']).expanduser().resolve()
        plan=audit._load_plan(path,verify_source=verify_source)
        selected=[j for j in plan['jobs'] if j['variant']==spec['variant']]
        if not selected or any(j['role']!='blind_search' for j in selected):
            raise ValueError('Select an existing blind-search variant for each side.')
        if config['mode']=='heldout_review':
            if any(j['settings'].get('experience_mode')!='off' or j['settings'].get('history_path') for j in selected):
                raise ValueError('Held-out policy review requires no unfrozen local history.')
            if any(d.get('evidence_class')!='independent_holdout' for d in plan['datasets']):
                raise ValueError('Held-out review requires every dataset to be declared independent_holdout.')
            if any(j.get('use_cortex') for j in selected):
                if not plan.get('local_research_policy'):
                    raise ValueError('Held-out policy review currently supports verified local research policies only.')
                from paretosignal.cortex.local_research import VerifiedLocalResearchPolicy
                from paretosignal.cortex.packages import read_bounded_file
                from paretosignal.cortex.trust import load_trusted_keys
                frozen=plan['local_research_policy']
                checked=VerifiedLocalResearchPolicy(read_bounded_file(audit._inside(path,frozen['package']['path'])),
                    load_trusted_keys(audit._inside(path,frozen['keys']['path'])))
                provenance=json.loads(checked._bytes)['provenance']
                if {d.get('lineage_id') for d in plan['datasets']} & {p['lineage'] for p in provenance}:
                    raise ValueError('A held-out lineage is present in policy training provenance.')
        plans[side]=plan;paths[side]=path
        jobs[side]={(j['dataset'],j['settings']['seed']):j for j in selected}
        if len(jobs[side])!=len(selected):raise ValueError('Duplicate dataset/seed job.')
    if plans['champion']['source_files']!=plans['candidate']['source_files'] or plans['champion']['environment']!=plans['candidate']['environment']:
        raise ValueError('Studies must freeze the same backend source and environment.')
    ds={side:{d['name']:d for d in p['datasets']} for side,p in plans.items()}
    if set(ds['champion'])!=set(ds['candidate']) or set(jobs['champion'])!=set(jobs['candidate']):
        raise ValueError('Studies must declare identical datasets and paired seeds.')
    metrics=set();lineages=set()
    fields=('task','metric','input_kind','split','lineage_id','evidence_class','evaluation_unit','target','group_column','time_column','gap','features')
    for name,a in ds['champion'].items():
        b=ds['candidate'][name]
        if any(a.get(k)!=b.get(k) for k in fields) or any(a[k]['sha256']!=b[k]['sha256'] for k in ('train','test')):
            raise ValueError('Dataset provenance, task, split or metric differs between studies.')
        if a['metric'] not in METRICS or not isinstance(a.get('lineage_id'),str) or not a['lineage_id'].strip():
            raise ValueError('Each dataset requires a supported metric and declared lineage.')
        if guard is not None and a['task']!='classification':raise ValueError('A recall guard requires binary classification tasks.')
        metrics.add(a['metric']);lineages.add(a['lineage_id'])
    if len(metrics)!=1:raise ValueError('A policy gate compares one metric at a time; do not average different metrics.')
    if len(lineages)<criteria['min_lineages']:raise ValueError('Not enough distinct declared lineages.')
    ignored={'lineage_id','excluded_lineages','excluded_fingerprints'}
    for key,a in jobs['champion'].items():
        b=jobs['candidate'][key]
        if {k:v for k,v in a['settings'].items() if k not in ignored}!={k:v for k,v in b['settings'].items() if k not in ignored}:
            raise ValueError('Paired jobs must use the same search, resources and seeds.')
        if a.get('use_cortex') and b.get('use_cortex') and a.get('cortex_mode','empirical')!=b.get('cortex_mode','empirical'):
            raise ValueError('Policy comparisons require the same Cortex scheduling mode.')
    return plans,paths,jobs,ds


def register(config, output):
    output=Path(output).expanduser().resolve()
    if output.exists():raise ValueError('Choose a new gate directory.')
    plans,paths,_,_=_matched(config)
    for path in paths.values():
        if (path/'evaluation_started.json').exists():raise ValueError('Register gate criteria before either study opens its test data.')
    frozen=json.loads(json.dumps(config))
    for side in ('champion','candidate'):frozen[side]['study']=str(paths[side])
    protocol={'format':FORMAT,'created_at':audit.now(),'config':frozen,
              'study_plan_sha256':{side:p['plan_sha256'] for side,p in plans.items()},
              'gate_source_sha256':audit.file_hash(Path(__file__)),
              'limitations':['Independence, source rights and lineage declarations require human review.',
                             'The interval resamples declared lineage means; it is not a patient-level confidence interval and can be unreliable with few lineages.',
                             'Averaging repeated seeds within a lineage does not create independent datasets.',
                             'Matched resource limits do not eliminate host load or run-order effects.',
                             'A passing gate is review evidence only; it never activates or publishes a policy.',
                             'Gate thresholds do not guarantee improvement on every future task.']}
    protocol['protocol_sha256']=audit.digest(protocol)
    output.mkdir(parents=True,exist_ok=False);audit.write_json(output/'protocol.json',protocol,exclusive=True)
    return {'protocol_sha256':protocol['protocol_sha256'],'mode':config['mode'],'test_opened':False}


def assess(output):
    from paretosignal.automl.artifacts import load_bundle
    from paretosignal.automl.data import load_dataset
    from paretosignal.automl.audits import overlap_diagnostic
    output=Path(output).expanduser().resolve();protocol=audit.read_json(output/'protocol.json')
    if protocol.get('format')!=FORMAT or protocol.get('protocol_sha256')!=audit.digest({k:v for k,v in protocol.items() if k!='protocol_sha256'}):
        raise ValueError('Policy-gate protocol changed.')
    if protocol['gate_source_sha256']!=audit.file_hash(Path(__file__)):raise ValueError('Policy-gate implementation changed after registration.')
    if (output/'result.json').exists():raise ValueError('Gate already assessed; create a new preregistered gate for another comparison.')
    config=protocol['config'];plans,paths,jobs,datasets=_matched(config)
    seals={}
    for side in ('champion','candidate'):
        plan,seal=audit.verify_seal(paths[side])
        if plan['plan_sha256']!=protocol['study_plan_sha256'][side]:raise ValueError('A registered study changed.')
        seals[side]=seal['seal_sha256']
    marker=output/'assessment_started.json'
    if not marker.exists():audit.write_json(marker,{'protocol_sha256':protocol['protocol_sha256'],'seals':seals,'started_at':audit.now()},exclusive=True)
    else:
        old=audit.read_json(marker)
        if old.get('protocol_sha256')!=protocol['protocol_sha256'] or old.get('seals')!=seals:raise ValueError('Assessment marker does not match the seals.')
    # Lock both studies against registering new post-hoc gates before any
    # evaluation data are opened. This marker is compatible with the study
    # runner, which may subsequently report the same frozen models.
    for side in ('champion','candidate'):
        test_marker=paths[side]/'evaluation_started.json'
        if test_marker.exists():
            if audit.read_json(test_marker).get('seal_sha256')!=seals[side]:raise ValueError('Study evaluation marker belongs to a different seal.')
        else:
            audit.write_json(test_marker,{'started_at':audit.now(),'plan_sha256':plans[side]['plan_sha256'],
                'seal_sha256':seals[side],'gate_protocol_sha256':protocol['protocol_sha256']},exclusive=True)
    data={};outcomes=[]
    for name,d in datasets['champion'].items():
        for kind in ('train','test'):
            if audit.file_hash(d[kind]['path'])!=d[kind]['sha256']:raise ValueError('Dataset changed after registration.')
        kwargs={'target':d.get('target'),'input_kind':d['input_kind'],'group_column':d.get('group_column'),
                'time_column':d.get('time_column'),'features':d.get('features')}
        train=load_dataset(d['train']['path'],**kwargs);test=load_dataset(d['test']['path'],**kwargs)
        overlap=overlap_diagnostic(train.X,train.y,test.X,test.y,train_groups=train.groups,test_groups=test.groups)
        if (overlap['matching_labelled_rows'] or overlap.get('group_overlap') or
                (config['mode']=='heldout_review' and overlap['matching_predictor_rows'])):
            raise ValueError('Held-out data overlap training examples or groups.')
        if d['split']=='group' and (train.groups is None or test.groups is None):raise ValueError('Group splits require groups in train and test.')
        if d['split']=='time' and (train.times is None or test.times is None or np.max(train.times)>=np.min(test.times)):
            raise ValueError('Chronological held-out data must follow training data.')
        data[name]=test
    for key in sorted(jobs['champion']):
        name,seed=key;d=datasets['champion'][name];row={'dataset':name,'lineage':d['lineage_id'],'seed':seed,'metric':d['metric']}
        for side in ('champion','candidate'):
            job=jobs[side][key];folder=paths[side]/'runs'/job['run_id'];receipt=audit.read_json(folder/'training_receipt.json')
            row[side+'_status']=receipt['status'];row[side+'_wall_s']=receipt.get('wall_s');row[side+'_score']=None
            row[side+'_metrics']=None
            if receipt['status']=='complete':
                bundle=load_bundle(audit._inside(folder,receipt['bundle']))
                guard=config['criteria'].get('recall_guard')
                if guard is not None:
                    labels=[str(x) for x in bundle.classes_] if bundle.classes_ is not None else []
                    positive=str(bundle.report.get('positive_label')) if bundle.report.get('positive_label') is not None else (labels[1] if len(labels)==2 else '')
                    if len(labels)!=2 or positive!=guard['positive_label']:
                        raise ValueError('Recall guard positive label does not match a binary model.')
                metrics=bundle.evaluate(data[name].X,data[name].y)['metrics']
                row[side+'_metrics']=metrics
                measured=metrics.get(d['metric'])
                row[side+'_score']=_finite(measured,'held-out score')
        if all(row[s+'_status']=='complete' for s in ('champion','candidate')):
            row['gain']=(row['champion_score']-row['candidate_score'] if d['metric'] in ('rmse','mae') else row['candidate_score']-row['champion_score'])
            a=_finite(row['champion_wall_s'],'champion runtime',minimum=0);b=_finite(row['candidate_wall_s'],'candidate runtime',minimum=0)
            row['runtime_ratio']=b/a if a>0 else None
        else:row['gain']=row['runtime_ratio']=None
        outcomes.append(row)
    incomplete=[r for r in outcomes if r['gain'] is None or r['runtime_ratio'] is None]
    per_lineage={}
    for row in outcomes:
        if row['gain'] is not None:per_lineage.setdefault(row['lineage'],[]).append(row['gain'])
    lineage_gains={k:float(np.mean(v)) for k,v in sorted(per_lineage.items())}
    criteria=config['criteria'];mean=float(np.mean(list(lineage_gains.values()))) if lineage_gains else None
    values=np.asarray(list(lineage_gains.values()),dtype=float)
    interval=None
    if len(values)>=3:
        rng=np.random.default_rng(1937); draws=rng.integers(0,len(values),size=(5000,len(values)))
        interval=[float(v) for v in np.quantile(values[draws].mean(axis=1),[.025,.975])]
    checks={'all_pairs_complete':not incomplete,'minimum_lineages':len(lineage_gains)>=criteria['min_lineages'],
            'minimum_mean_gain':mean is not None and mean>=criteria['min_mean_gain'],
            'lower_confidence_bound':interval is not None and interval[0]>=criteria['min_lower_gain'],
            'lineage_regression_limit':bool(lineage_gains) and min(lineage_gains.values())>=-criteria['max_lineage_regression'],
            'individual_regression_limit':not incomplete and all(r['gain']>=-criteria['max_run_regression'] for r in outcomes),
            'runtime_limit':not incomplete and all(r['runtime_ratio']<=criteria['max_runtime_ratio'] for r in outcomes)}
    guard=criteria.get('recall_guard')
    if guard is not None:
        def recall_ok(row):
            try:
                current=_finite((row['champion_metrics'] or {}).get('recall'),'champion recall')
                candidate=_finite((row['candidate_metrics'] or {}).get('recall'),'candidate recall')
                return candidate>=guard['min_recall'] and candidate-current>=-guard['max_regression']
            except ValueError:
                return False
        checks['recall_guard']=not incomplete and all(recall_ok(row) for row in outcomes)
    passed=all(checks.values())
    status=('eligible_for_review' if passed else 'not_eligible') if config['mode']=='heldout_review' else 'development_only'
    result={'format':FORMAT,'protocol_sha256':protocol['protocol_sha256'],'seals':seals,'mode':config['mode'],
            'status':status,'checks_passed':passed,'checks':checks,'metric':outcomes[0]['metric'],
            'mean_lineage_gain':mean,'lineage_bootstrap_95':interval,'lineage_gains':lineage_gains,'pairs':outcomes,
            'limitations':protocol['limitations'],'activated':False,'published':False}
    result['result_sha256']=audit.digest(result)
    audit.write_json(output/'result.json',result,exclusive=True)
    return result
