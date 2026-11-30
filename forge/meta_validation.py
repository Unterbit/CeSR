"""Lineage-grouped, training-CV-only retrospective policy diagnostics."""
from __future__ import annotations
from collections import defaultdict
from statistics import median
from paretosignal.collective.contracts import validate_batch
from paretosignal.cortex.empirical import fit,recommend
from paretosignal.automl.contracts import TaskSpec
from paretosignal.automl.registry import get_pipeline
from paretosignal.automl.routing import rank_pipelines


def validate_grouped(records, *, seed=42):
    """Leave each approved public lineage out of policy fitting before scoring.

    The outcome is a previously observed training-CV rank, not a test score.
    Untried candidates are missing; this is not a causal performance estimate.
    Private data are excluded because their cross-source lineage is unknown.
    """
    if type(seed) is not int or seed<0:raise ValueError('Invalid seed')
    grouped=defaultdict(list);seen={}
    for record in records:
        if not isinstance(record,dict) or set(record)!={'seq','installation_id','batch_id','source_tier','payload'}:raise ValueError('Invalid snapshot record')
        b=validate_batch(record['payload'])
        if b['data_scope']!='public_development' or record['source_tier'] not in ('public_dev','academic'):continue
        if b['batch_id']!=record['batch_id']:raise ValueError('Snapshot mismatch')
        key=(b['public_catalogue_id'],b['task'],b['input_kind'],b['metric'],b['split_strategy'],b['fold_count'])
        for trial in b['trials']:
            identity=(record['installation_id'],trial['event_id'])
            if identity in seen:
                if seen[identity]!=trial:raise ValueError('Conflicting event')
                continue
            seen[identity]=trial
            if trial['status']=='complete' and trial['fidelity']=='full_cv' and trial['relative_quality_bin'] is not None:
                grouped[key].append((b['profile'],trial))
    lineages={key[0] for key in grouped}
    if len(lineages)<3:return {'status':'insufficient_lineages','lineages':len(lineages),'minimum':3,'results':[]}
    result=[]
    for key,items in sorted(grouped.items()):
        lineage,which,kind,metric,split,folds=key
        profile=items[0][0]
        if any(p!=profile for p,_ in items):raise ValueError('Conflicting held-out profile')
        scores=defaultdict(list)
        for _,trial in items:scores[trial['pipeline_id']].append(trial['relative_quality_bin'])
        if len(scores)<3:continue
        truth={pid:float(median(values)) for pid,values in scores.items()}
        task=TaskSpec(task=which,input_kind=kind,metric=metric,split=split)
        approximate={'n_rows':2**profile['rows_log2_bin'],'n_features':2**profile['features_log2_bin'],
                     'missing_fraction':None if profile['missing_bin'] is None else profile['missing_bin']/10,
                     'class_imbalance':None if profile['imbalance_bin'] in (None,0) else 10/profile['imbalance_bin']}
        specs=[get_pipeline(pid) for pid in sorted(truth)]
        baseline=rank_pipelines(specs,approximate,task,seed=seed)
        try:policy=fit(records,exclusions=[lineage])
        except ValueError:continue
        prior=recommend(policy,approximate,task,list(truth),folds=folds,excluded_lineages=[lineage])
        global_order=sorted(baseline,key=lambda r:(-(r['score']+prior.get(r['id'],{}).get('priority_delta',0)),r['cost'],r['id']))
        b,g=baseline[0]['id'],global_order[0]['id'];best=max(truth.values())
        result.append({'held_out_lineage':lineage,'task':which,'metric':metric,'observed_candidates':len(truth),
                       'heuristic_pipeline':b,'global_pipeline':g,'heuristic_rank_bin':truth[b],'global_rank_bin':truth[g],
                       'heuristic_top_observed':truth[b]==best,'global_top_observed':truth[g]==best,
                       'changed_priority':b!=g,'source_lineages':max((p['support'] for p in prior.values()),default=0)})
    return {'status':'complete' if result else 'no_comparable_portfolios','lineages':len(lineages),'results':result,
            'evidence':'retrospective training-CV ranks only; untried pipelines are missing; private data excluded'}
