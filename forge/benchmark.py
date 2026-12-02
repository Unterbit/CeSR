"""Register matched cold versus neighbor-history studies using the sealed audit protocol.

Studies compare local experience routing and optionally a signed experimental
Cortex policy; learned research models remain subject to activation gates.
"""
from __future__ import annotations
import math
from pathlib import Path
from paretosignal.automl import audit_protocol as audit
from paretosignal.automl.contracts import SearchSettings


def build_config(manifest, snapshot, *, budget=30, max_trials=10, folds=3, threads=1,
                 seeds=(42,), experimental_models=False, cortex_package=None, cortex_keys=None):
    if not isinstance(manifest, dict) or set(manifest) not in ({'format','datasets'}, {'format','datasets','excluded_lineages'}) or type(manifest['format']) is not int or manifest['format'] != 1:
        raise ValueError('Manifest must contain format 1, datasets and optional excluded_lineages.')
    if not isinstance(manifest['datasets'],list) or not 1<=len(manifest['datasets'])<=100:
        raise ValueError('Declare between 1 and 100 datasets with TRAIN and TEST provenance.')
    exclusions=manifest.get('excluded_lineages',[])
    if not isinstance(exclusions,list) or len(exclusions)>10000 or any(not isinstance(x,str) or not x.strip() or len(x)>256 for x in exclusions):
        raise ValueError('Invalid related-lineage exclusions.')
    if not snapshot:
        raise ValueError('Provide a frozen local experience snapshot.')
    seeds = list(seeds)
    if not seeds or len(seeds)>10 or len(set(seeds))!=len(seeds) or any(type(s) is not int or s<0 for s in seeds):
        raise ValueError('Choose one to ten distinct nonnegative seeds.')
    if type(experimental_models) is not bool:
        raise ValueError('Experimental model setting must be boolean.')
    if bool(cortex_package) != bool(cortex_keys):
        raise ValueError('Provide both the signed Cortex package and trusted public keys.')
    common = {'time_budget_s':budget,'trial_timeout_s':min(30.,budget), 'max_trials':max_trials,
              'shortlist_size':12,'finalists':2,'folds':folds,'threads_per_trial':threads,
              'ensemble':False,'symbolic':'off','signal_backends':False,'search_policy':'coverage_first',
              'experimental_models':experimental_models}
    SearchSettings(**common).validate()
    config={'name':'Forge matched cold versus neighbor history', 'datasets':manifest['datasets'],
            'variants':[{'name':'cold','role':'blind_search','settings':dict(common)},
                        {'name':'neighbors','role':'blind_search','settings':{**common,'experience_mode':'read','meta_routing':'neighbors'}}],
            'seeds':seeds,'order_seed':2026,'max_concurrent_runs':1,'experience_snapshot':{'path':str(snapshot)},
            'excluded_lineages':exclusions}
    if cortex_package:
        config['cortex_policy']={'package':str(cortex_package),'keys':str(cortex_keys)}
        config['variants'].append({'name':'cortex','role':'blind_search','use_cortex':True,'settings':dict(common)})
    return config


def register(manifest, snapshot, output, *, repo, **options):
    config=build_config(manifest,snapshot,**options)
    plan=audit.register(config,output,repo=repo)
    return {'plan_sha256':plan['plan_sha256'],'registered_runs':len(plan['jobs']),
            'datasets':len(plan['datasets']),'seeds':plan['seeds'],'test_opened':False,
            'policy':'local neighbor experience' + (' and signed experimental Cortex' if plan.get('cortex_policy') else '; no Cortex policy'),
            'snapshot_sha256':plan['experience_snapshot']['sha256']}


def comparison(output):
    output=Path(output);plan,seal=audit.verify_seal(output)
    summary=audit.read_json(output/'summary.json')
    if summary.get('plan_sha256')!=plan['plan_sha256']:
        raise ValueError('Evaluation summary does not match the registered plan.')
    jobs={j['run_id']:j for j in plan['jobs']}
    runs=summary.get('runs')
    if not isinstance(runs,list) or len(runs)!=len(jobs):
        raise ValueError('The evaluation summary does not cover all registered runs.')
    seen={}
    for row in runs:
        job=jobs.get(row.get('run_id'))
        if not job or row['run_id'] in seen or any(row.get(k)!=job[k] for k in ('dataset','variant')) or row.get('seed')!=job['settings']['seed']:
            raise ValueError('Evaluation outcome does not match a unique registered run.')
        detail=audit.read_json(output/'runs'/job['run_id']/'evaluation.json')
        if (detail.get('plan_sha256')!=plan['plan_sha256'] or detail.get('seal_sha256')!=seal['seal_sha256'] or
                any(detail.get(k)!=row.get(k) for k in ('run_id','dataset','variant','seed','status','score','metric','training_wall_s'))):
            raise ValueError('Evaluation summary differs from its recorded outcome.')
        seen[row['run_id']]=row
    pairs=[]
    for dataset in plan['datasets']:
        metric=dataset['metric']
        for seed in plan['seeds']:
            records={j['variant']:seen[j['run_id']] for j in jobs.values() if j['dataset']==dataset['name'] and j['settings']['seed']==seed}
            cold=records['cold'];guided=records['neighbors'];scores=[cold.get('score'),guided.get('score')]
            valid=all(r.get('status')=='complete' for r in (cold,guided)) and all(type(s) in (float,int) and math.isfinite(s) for s in scores)
            gain=(scores[0]-scores[1] if metric in ('rmse','mae') else scores[1]-scores[0]) if valid else None
            pair={'dataset':dataset['name'],'seed':seed,'metric':metric,'cold_status':cold['status'],
                'neighbors_status':guided['status'],'cold_score':scores[0],'neighbors_score':scores[1],
                'gain_in_metric_units':gain,'cold_wall_s':cold.get('training_wall_s'),'neighbors_wall_s':guided.get('training_wall_s')}
            if 'cortex' in records:
                cortex=records['cortex'];value=cortex.get('score')
                valid_cortex=cold.get('status')=='complete' and cortex.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                cortex_receipt=audit.read_json(output/'runs'/cortex['run_id']/'training_receipt.json')
                evidence=cortex_receipt.get('global_intelligence') or {}
                pair.update(cortex_status=cortex['status'],cortex_score=value,cortex_wall_s=cortex.get('training_wall_s'),
                    cortex_prior_enabled=evidence.get('enabled',False),cortex_prior_reason=evidence.get('reason'),
                    cortex_prior_support=evidence.get('support',0),
                    cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid_cortex else None))
            pairs.append(pair)
    return {'plan_sha256':plan['plan_sha256'],'seal_sha256':seal['seal_sha256'],'pairs':pairs,
            'scope':('Local neighbor routing and signed experimental Cortex versus cold; not the disabled learned research policy.' if plan.get('cortex_policy') else 'Local neighbor routing versus cold; no signed Cortex policy was supplied.'),
            'limitations':['Summary is a local mutable evaluation report, not a signed attestation.',
              'Declared lineages and training fingerprints cannot detect every related dataset or subject.',
              'Matched limits do not prove equal physical compute. No cross-metric average is calculated.']}
