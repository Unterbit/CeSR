"""Register matched cold versus neighbor-history studies using the sealed audit protocol.

Studies compare local experience routing and optionally a signed experimental
Cortex policy; learned research models remain subject to activation gates.
"""
from __future__ import annotations
import math
from pathlib import Path
from paretosignal.automl import audit_protocol as audit
from paretosignal.automl.contracts import SearchSettings


def build_config(manifest, snapshot, *, budget=30, max_trials=None, folds=3, threads=1,
                 seeds=(42,), experimental_models=False, cortex_package=None, cortex_keys=None,
                 research_cortex_package=None, research_cortex_keys=None, learned_research_cortex=False,
                 conservative_research_cortex=False, validated_research_cortex=False, probe_research_cortex=False,
                 profiled_probe_research_cortex=False, guarded_probe_research_cortex=False, experimental_equations=False):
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
    if bool(research_cortex_package) != bool(research_cortex_keys):
        raise ValueError('Provide both the local research package and trusted public keys.')
    if cortex_package and research_cortex_package:
        raise ValueError('Choose either pilot Cortex or local research Cortex for a study.')
    if type(learned_research_cortex) is not bool or (learned_research_cortex and not research_cortex_package):
        raise ValueError('Learned research routing requires a local research Cortex package.')
    if type(conservative_research_cortex) is not bool or (conservative_research_cortex and not research_cortex_package):
        raise ValueError('Conservative research routing requires a local research Cortex package.')
    if type(validated_research_cortex) is not bool or (validated_research_cortex and not research_cortex_package):
        raise ValueError('Validated research routing requires a local research Cortex package.')
    if type(probe_research_cortex) is not bool or (probe_research_cortex and not research_cortex_package):
        raise ValueError('Probe research routing requires a local research Cortex package.')
    if type(profiled_probe_research_cortex) is not bool or (profiled_probe_research_cortex and not research_cortex_package):
        raise ValueError('Profiled probe routing requires a local research Cortex package.')
    if type(guarded_probe_research_cortex) is not bool or (guarded_probe_research_cortex and not research_cortex_package):
        raise ValueError('Guarded probe routing requires a local research Cortex package.')
    if type(experimental_equations) is not bool:
        raise ValueError('Experimental equation setting must be boolean.')
    if max_trials is None:
        if not isinstance(budget, (int, float)) or isinstance(budget, bool) or not math.isfinite(budget) or budget <= 0:
            raise ValueError('Budget must be a positive finite number.')
        max_trials = min(1000, max(120, math.ceil(budget * 4)))
    common = {'time_budget_s':budget,'trial_timeout_s':min(30.,budget), 'max_trials':max_trials,
              'shortlist_size':12,'finalists':2,'folds':folds,'threads_per_trial':threads,
              'ensemble':False,'symbolic':'auto','signal_backends':False,'search_policy':'coverage_first',
              'experimental_models':experimental_models,'experimental_equations':experimental_equations}
    SearchSettings(**common).validate()
    config={'name':'Forge matched cold versus neighbor history', 'datasets':manifest['datasets'],
            'variants':[{'name':'cold','role':'blind_search','settings':dict(common)},
                        {'name':'neighbors','role':'blind_search','settings':{**common,'experience_mode':'read','meta_routing':'neighbors'}}],
            'seeds':seeds,'order_seed':2026,'max_concurrent_runs':1,'experience_snapshot':{'path':str(snapshot)},
            'excluded_lineages':exclusions}
    if cortex_package:
        config['cortex_policy']={'package':str(cortex_package),'keys':str(cortex_keys)}
        config['variants'].append({'name':'cortex','role':'blind_search','use_cortex':True,'settings':dict(common)})
    if research_cortex_package:
        config['local_research_policy']={'package':str(research_cortex_package),'keys':str(research_cortex_keys)}
        config['variants'].append({'name':'cortex','role':'blind_search','use_cortex':True,'settings':dict(common)})
        if learned_research_cortex:
            config['variants'].append({'name':'learned_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'learned_research','settings':dict(common)})
        if conservative_research_cortex:
            config['variants'].append({'name':'conservative_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'conservative_research','settings':dict(common)})
        if validated_research_cortex:
            config['variants'].append({'name':'validated_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'validated_research','settings':dict(common)})
        if probe_research_cortex:
            config['variants'].append({'name':'probe_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'probe_research','settings':dict(common)})
        if profiled_probe_research_cortex:
            config['variants'].append({'name':'profiled_probe_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'profiled_probe_research','settings':dict(common)})
        if guarded_probe_research_cortex:
            config['variants'].append({'name':'guarded_probe_cortex','role':'blind_search','use_cortex':True,
                                       'cortex_mode':'guarded_probe_research','settings':dict(common)})
    return config


def register(manifest, snapshot, output, *, repo, **options):
    config=build_config(manifest,snapshot,**options)
    plan=audit.register(config,output,repo=repo)
    return {'plan_sha256':plan['plan_sha256'],'registered_runs':len(plan['jobs']),
            'datasets':len(plan['datasets']),'seeds':plan['seeds'],'test_opened':False,
            'policy':'local neighbor experience' + (' and local research Cortex' if plan.get('local_research_policy') else ' and signed experimental Cortex' if plan.get('cortex_policy') else '; no Cortex policy'),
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
            if 'learned_cortex' in records:
                learned=records['learned_cortex']; value=learned.get('score')
                valid_learned=cold.get('status')=='complete' and learned.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/learned['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(learned_cortex_status=learned['status'], learned_cortex_score=value,
                    learned_cortex_wall_s=learned.get('training_wall_s'), learned_cortex_prior_enabled=evidence.get('enabled',False),
                    learned_cortex_prior_support=evidence.get('support',0),
                    learned_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid_learned else None))
            if 'conservative_cortex' in records:
                candidate=records['conservative_cortex'];value=candidate.get('score')
                valid=cold.get('status')=='complete' and candidate.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/candidate['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(conservative_cortex_status=candidate['status'],conservative_cortex_score=value,
                    conservative_cortex_wall_s=candidate.get('training_wall_s'),conservative_cortex_prior_enabled=evidence.get('enabled',False),
                    conservative_cortex_prior_support=evidence.get('support',0),
                    conservative_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid else None))
            if 'validated_cortex' in records:
                candidate=records['validated_cortex'];value=candidate.get('score')
                valid=cold.get('status')=='complete' and candidate.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/candidate['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(validated_cortex_status=candidate['status'],validated_cortex_score=value,
                    validated_cortex_wall_s=candidate.get('training_wall_s'),validated_cortex_prior_enabled=evidence.get('enabled',False),
                    validated_cortex_prior_support=evidence.get('support',0),
                    validated_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid else None))
            if 'probe_cortex' in records:
                candidate=records['probe_cortex'];value=candidate.get('score')
                valid=cold.get('status')=='complete' and candidate.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/candidate['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(probe_cortex_status=candidate['status'],probe_cortex_score=value,
                    probe_cortex_wall_s=candidate.get('training_wall_s'),probe_cortex_prior_enabled=evidence.get('enabled',False),
                    probe_cortex_prior_reason=evidence.get('reason'),probe_cortex_prior_support=evidence.get('support',0),
                    probe_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid else None))
            if 'profiled_probe_cortex' in records:
                candidate=records['profiled_probe_cortex'];value=candidate.get('score')
                valid=cold.get('status')=='complete' and candidate.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/candidate['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(profiled_probe_cortex_status=candidate['status'],profiled_probe_cortex_score=value,
                    profiled_probe_cortex_wall_s=candidate.get('training_wall_s'),profiled_probe_cortex_prior_enabled=evidence.get('enabled',False),
                    profiled_probe_cortex_prior_reason=evidence.get('reason'),profiled_probe_cortex_prior_support=evidence.get('support',0),
                    profiled_probe_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid else None))
            if 'guarded_probe_cortex' in records:
                candidate=records['guarded_probe_cortex'];value=candidate.get('score')
                valid=cold.get('status')=='complete' and candidate.get('status')=='complete' and all(type(s) in (float,int) and math.isfinite(s) for s in (scores[0],value))
                receipt=audit.read_json(output/'runs'/candidate['run_id']/'training_receipt.json')
                evidence=receipt.get('global_intelligence') or {}
                pair.update(guarded_probe_cortex_status=candidate['status'],guarded_probe_cortex_score=value,
                    guarded_probe_cortex_wall_s=candidate.get('training_wall_s'),guarded_probe_cortex_prior_enabled=evidence.get('enabled',False),
                    guarded_probe_cortex_prior_reason=evidence.get('reason'),guarded_probe_cortex_prior_support=evidence.get('support',0),
                    guarded_probe_cortex_gain_in_metric_units=((scores[0]-value if metric in ('rmse','mae') else value-scores[0]) if valid else None))
            pairs.append(pair)
    return {'plan_sha256':plan['plan_sha256'],'seal_sha256':seal['seal_sha256'],'pairs':pairs,
            'scope':('Local neighbor routing and local research Cortex versus cold; not an activated policy.' if plan.get('local_research_policy') else 'Local neighbor routing and signed experimental Cortex versus cold; not the disabled learned research policy.' if plan.get('cortex_policy') else 'Local neighbor routing versus cold; no signed Cortex policy was supplied.'),
            'limitations':['Summary is a local mutable evaluation report, not a signed attestation.',
              'Declared lineages and training fingerprints cannot detect every related dataset or subject.',
              'Matched limits do not prove equal physical compute. No cross-metric average is calculated.']}
