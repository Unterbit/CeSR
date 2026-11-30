"""Fit and evaluate a small empirical policy on vetted public training records."""
from __future__ import annotations
from collections import defaultdict
import hashlib
import math
from statistics import median
from paretosignal.collective.contracts import CATALOGUE, CATALOGUE_DIGEST, encode, valid_recipe, validate_batch


def fit(records, *, exclusions=(), include_private=False):
    """Fit accepted training ranks, suppressing small private aggregate cells.

    Private tasks are not exported as profiles or recipes. They enter only if
    explicitly reviewed, with at least five scoped task groups and two sources
    in each pipeline cell. Private lineage equivalence across sources is unknown.
    """
    if not isinstance(records,list) or not records or len(records)>10000: raise ValueError('Invalid accepted snapshot')
    if type(include_private) is not bool:raise ValueError('Invalid private policy setting')
    excluded=set(exclusions)
    if include_private and excluded:
        raise ValueError('Private source lineage overlap cannot be verified for an excluded evaluation corpus')
    event_ids={};tasks={};private_tasks={};public_owners=set();public_events=set()
    for record in records:
        if not isinstance(record,dict) or set(record)!={'seq','installation_id','batch_id','source_tier','payload'}:raise ValueError('Invalid snapshot record')
        b=validate_batch(record['payload']);owner=record['installation_id']
        if b['batch_id']!=record['batch_id']:raise ValueError('Snapshot batch mismatch')
        private=b['data_scope']=='reviewed_private_aggregate'
        if private and record['source_tier']!='academic':raise ValueError('Private records require an academic source')
        if not private and record['source_tier'] not in ('public_dev','academic'):raise ValueError('Invalid public source tier')
        if private and not include_private:continue
        if not private and b['public_catalogue_id'] in excluded:continue
        group=(b['task'],b['input_kind'],b['metric'],b['split_strategy'],b['fold_count'])
        task_key=(*group,owner,b['task_token']) if private else (*group,b['public_catalogue_id'])
        registry=private_tasks if private else tasks
        task=registry.setdefault(task_key,{'profile':b['profile'],'trials':{},'events':set()})
        if task['profile']!=b['profile']:raise ValueError('Conflicting profile for a task')
        for t in b['trials']:
            key=(owner,t['event_id']);signature=hashlib.sha256(encode(t)).hexdigest()
            if key in event_ids:
                if event_ids[key]!=signature:raise ValueError('Conflicting source event')
                continue
            event_ids[key]=signature
            if not private:public_events.add(key)
            if t['status']!='complete' or t['fidelity']!='full_cv' or t['relative_quality_bin'] is None:continue
            if not private:public_owners.add(owner)
            task['events'].add(key)
            recipe=encode({'pipeline_id':t['pipeline_id'],'params':t['params']})
            task['trials'].setdefault(recipe,[]).append((t['relative_quality_bin'],t['runtime_s_bin'],t['params'],t['pipeline_id']))
    groups=defaultdict(list)
    for (task,kind,metric,split,folds,lineage),data in sorted(tasks.items()):
        per_pipeline=defaultdict(list)
        for samples in data['trials'].values():
            scores=[s[0] for s in samples];runtimes=[s[1] for s in samples if s[1] is not None]
            per_pipeline[samples[0][3]].append({'quality':median(scores),'runtime':median(runtimes) if runtimes else None,'params':samples[0][2]})
        if not per_pipeline:continue
        summaries=[]
        for pid,items in sorted(per_pipeline.items()):
            ranked=sorted(items,key=lambda x:(-x['quality'],encode(x['params'])))
            times=[x['runtime'] for x in items if x['runtime'] is not None]
            summaries.append({'pipeline_id':pid,'rank':float(median(x['quality'] for x in items)),'runtime_s':float(median(times)) if times else None,'params':ranked[0]['params']})
        groups[(task,kind,metric,split,folds)].append({'catalogue_id':lineage,'profile':data['profile'],'pipelines':summaries})
    # One vote per task/pipeline; then equal source weight regardless of how
    # many repeated jobs an installation contributed.
    cells=defaultdict(list)
    for key,data in private_tasks.items():
        *group,owner,task_token=key
        per_pipeline=defaultdict(list)
        for samples in data['trials'].values():
            per_pipeline[samples[0][3]].append(median(s[0] for s in samples))
        for pid,values in per_pipeline.items():cells[(*group,pid)].append((owner,task_token,median(values),data['events']))
    private_groups=defaultdict(list);private_owners=set();private_events=set()
    for key,rows in sorted(cells.items()):
        *group,pid=key;distinct={(r[0],r[1]) for r in rows};sources={r[0] for r in rows}
        if len(distinct)<5 or len(sources)<2:continue
        by_source=defaultdict(list)
        for owner,_,rank,events in rows:
            by_source[owner].append(rank);private_events.update(events)
        rank=round((sum(median(v) for v in by_source.values())/len(by_source))/5)*5
        private_groups[tuple(group)].append({'pipeline_id':pid,'rank_bin':int(rank),'task_support':len(distinct),'source_support':len(sources)})
        private_owners.update(sources)
    output=[]
    for group in sorted(set(groups)|set(private_groups)):
        task,kind,metric,split,folds=group;rows=groups[group]
        if len(rows)>1000:raise ValueError('Too many public development lineages')
        entry={'task':task,'input_kind':kind,'metric':metric,'split':split,'folds':folds,'lineages':rows}
        if private_groups[group]:entry['private_aggregates']=private_groups[group]
        output.append(entry)
    if not output:raise ValueError('No eligible training quality observations or sufficiently supported private aggregates')
    return {'format':1,'type':'empirical_v1','feature_schema':1,'registry_digest':CATALOGUE_DIGEST,
            'groups':output,'source_counts':{'installations':len(public_owners|private_owners),'public_lineages':sum(len(g['lineages']) for g in output),'events':len(public_events|private_events)}}


def validate_policy(policy):
    if not isinstance(policy,dict) or set(policy)!={'format','type','feature_schema','registry_digest','groups','source_counts'} or policy['format']!=1 or policy['type']!='empirical_v1' or policy['feature_schema']!=1 or policy['registry_digest']!=CATALOGUE_DIGEST:raise ValueError('Unsupported policy')
    if not isinstance(policy['groups'],list) or len(policy['groups'])>100:raise ValueError('Invalid groups')
    counts=policy['source_counts']
    if not isinstance(counts,dict) or set(counts)!={'installations','public_lineages','events'} or any(type(x) is not int or not 0<=x<=1000000 for x in counts.values()):raise ValueError('Invalid support')
    for group in policy['groups']:
        base={'task','input_kind','metric','split','folds','lineages'}
        if not isinstance(group,dict) or set(group) not in (base,base|{'private_aggregates'}) or group['task'] not in ('classification','regression') or group['input_kind']!='tabular' or group['split'] not in ('iid','group','time') or group['metric'] not in ('accuracy','balanced_accuracy','f1_macro','roc_auc','average_precision','log_loss','recall','precision','f2','rmse','mae','r2') or type(group['folds']) is not int or not 2<=group['folds']<=20 or not isinstance(group['lineages'],list) or len(group['lineages'])>1000:raise ValueError('Invalid group')
        if (group['task']=='classification') == (group['metric'] in ('rmse','mae','r2')):raise ValueError('Metric does not match task')
        private=group.get('private_aggregates',[])
        if not isinstance(private,list) or len(private)>100 or (private and group['split']!='iid'):raise ValueError('Invalid private aggregates')
        seen=set()
        for item in private:
            if not isinstance(item,dict) or set(item)!={'pipeline_id','rank_bin','task_support','source_support'}:raise ValueError('Invalid private cell')
            pid=item['pipeline_id']
            if not isinstance(pid,str) or pid in seen or pid not in CATALOGUE['pipelines'] or CATALOGUE['pipelines'][pid]['task']!=group['task']:raise ValueError('Invalid private pipeline')
            seen.add(pid)
            if type(item['rank_bin']) is not int or not 0<=item['rank_bin']<=100 or item['rank_bin']%5 or type(item['task_support']) is not int or not 5<=item['task_support']<=100000 or type(item['source_support']) is not int or not 2<=item['source_support']<=item['task_support']:raise ValueError('Insufficient private support')
        for line in group['lineages']:
            if not isinstance(line,dict) or set(line)!={'catalogue_id','profile','pipelines'} or line['catalogue_id'] not in CATALOGUE['public_catalogue_ids'] or not isinstance(line['pipelines'],list) or len(line['pipelines'])>100:raise ValueError('Invalid lineage')
            p=line['profile']
            if not isinstance(p,dict) or set(p)!={'rows_log2_bin','features_log2_bin','missing_bin','imbalance_bin'}:raise ValueError('Invalid profile')
            if type(p['rows_log2_bin']) is not int or not 0<=p['rows_log2_bin']<=30 or type(p['features_log2_bin']) is not int or not 0<=p['features_log2_bin']<=24 or any(p[k] is not None and (type(p[k]) is not int or not 0<=p[k]<=10) for k in ('missing_bin','imbalance_bin')):raise ValueError('Invalid profile bins')
            for item in line['pipelines']:
                if not isinstance(item,dict) or set(item)!={'pipeline_id','rank','runtime_s','params'} or not isinstance(item['pipeline_id'],str) or not valid_recipe(item['pipeline_id'],item['params']):raise ValueError('Invalid recipe')
                if CATALOGUE['pipelines'][item['pipeline_id']]['task'] != group['task']:raise ValueError('Recipe task mismatch')
                if type(item['rank']) not in (int,float) or not math.isfinite(item['rank']) or not 0<=item['rank']<=100 or (item['runtime_s'] is not None and (type(item['runtime_s']) not in (int,float) or not math.isfinite(item['runtime_s']) or not 0<=item['runtime_s']<=86400)):raise ValueError('Invalid prior')
    return policy


def recommend(policy, profile, task, candidate_ids, *, folds, excluded_lineages=()):
    """Return a conservative per-pipeline rank shift from comparable nearby tasks."""
    validate_policy(policy)
    from paretosignal.collective.privacy import _bin, _fraction
    query={'rows_log2_bin':_bin(profile.get('n_rows',1),30),'features_log2_bin':_bin(profile.get('n_features',1),24),
           'missing_bin':_fraction(profile.get('missing_fraction')),'imbalance_bin':_fraction(1/max(1,profile['class_imbalance'])) if profile.get('class_imbalance') else None}
    evidence=defaultdict(list);private_evidence={};exclude=set(excluded_lineages)
    for g in policy['groups']:
        if (g['task'],g['input_kind'],g['metric'],g['split'],g['folds'])!=(task.task,task.input_kind,task.metric,task.split,folds):continue
        if query['rows_log2_bin']>=8 and query['features_log2_bin']>=3:
            for item in g.get('private_aggregates',[]):
                if item['pipeline_id'] in candidate_ids:private_evidence[item['pipeline_id']]=item
        for line in g['lineages']:
            if line['catalogue_id'] in exclude:continue
            p=line['profile']; d=abs(query['rows_log2_bin']-p['rows_log2_bin'])+abs(query['features_log2_bin']-p['features_log2_bin'])
            if d>4:continue
            for item in line['pipelines']:
                if item['pipeline_id'] in candidate_ids:evidence[item['pipeline_id']].append((item['rank'],line['catalogue_id'],item['params'],d))
    result={}
    for pid,values in evidence.items():
        distinct=len({v[1] for v in values}); mean=sum(v[0]/(1+v[3]) for v in values)/sum(1/(1+v[3]) for v in values)
        weight=min(.6,distinct/(distinct+10));result[pid]={'priority_delta':weight*(mean-50)/100,'support':distinct,'recipe_support':distinct,'rank':mean,'params':min(values,key=lambda x:(x[3],-x[0]))[2]}
    for pid,item in private_evidence.items():
        weight=min(.25,item['task_support']/(item['task_support']+20))
        delta=weight*(item['rank_bin']-50)/100
        if pid not in result:result[pid]={'priority_delta':0.0,'support':0,'recipe_support':0,'rank':item['rank_bin'],'params':None}
        result[pid]['priority_delta']=max(-.6,min(.6,result[pid]['priority_delta']+delta))
        result[pid]['support']=max(result[pid]['support'],item['task_support'])
    return result
