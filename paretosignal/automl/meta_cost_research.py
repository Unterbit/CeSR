"""Inactive, grouped runtime/completion research on training-worker observations."""
from __future__ import annotations
import json
import math
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from .experience import lineage_digest, training_contract_digest
from .meta_research import _profile


def project_costs(store,task,*,folds,environment,excluded_lineages=(),excluded_fingerprints=()):
    """One newest compatible run per declared lineage; no prediction scores read."""
    blocked={lineage_digest(value) for value in excluded_lineages}
    fingerprints=set(excluded_fingerprints)
    rows=store.db.execute("""SELECT d.lineage_id,d.content_fingerprint,d.meta_features_json,r.run_id,
        c.pipeline_id,t.status,t.elapsed_s,t.allocated_timeout_s,t.fidelity_json,t.n_folds_completed,t.export_verified
        FROM datasets d JOIN runs r ON r.dataset_id=d.dataset_id
        JOIN trials t ON t.run_id=r.run_id JOIN configurations c ON c.config_id=t.config_id
        WHERE d.task=? AND d.input_kind=? AND r.metric=? AND r.split_strategy=? AND r.task_contract_digest=?
        AND r.environment_digest=? AND r.status='complete' AND d.lineage_id IS NOT NULL
        AND t.n_folds_expected=? AND t.stage NOT IN ('screen','ensemble','proposal','incumbent_reuse')
        AND t.evidence_kind='full_training_cv' AND t.status IN ('complete','timeout')
        ORDER BY r.started_at DESC,r.run_id DESC,t.attempt_no""",
        (task.task,task.input_kind,task.metric,task.split,training_contract_digest(task,task.metric,task.split),
         environment,folds)).fetchall()
    groups={}
    for row in rows:
        if row['lineage_id'] in blocked or row['content_fingerprint'] in fingerprints:continue
        fidelity=json.loads(row['fidelity_json'])
        if fidelity.get('resource')!=1.0 or fidelity.get('folds')!=folds:continue
        elapsed=row['elapsed_s'];limit=row['allocated_timeout_s']
        if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<=0:continue
        if not isinstance(limit,(int,float)) or not math.isfinite(limit) or limit<=0:continue
        if row['status']=='complete' and (row['n_folds_completed']!=folds or not row['export_verified']):continue
        key=(row['lineage_id'],row['run_id'])
        group=groups.setdefault(key,{'lineage':row['lineage_id'],'profile':json.loads(row['meta_features_json']),'observations':[]})
        group['observations'].append({'id':row['pipeline_id'],'status':row['status'],
                                     'elapsed_s':float(elapsed),'limit_s':float(limit)})
    by_lineage={}
    for (lineage,_),record in groups.items():
        by_lineage.setdefault(lineage,record)
    return list(by_lineage.values())


def censored_objective(beta,X,target,censored,weights,regularization=1.0):
    """Squared residual for completed fits; squared lower-bound hinge for timeouts."""
    residual=X@beta-target
    error=np.where(censored,np.minimum(residual,0),residual)
    return float(np.sum(weights*error**2)+regularization*np.dot(beta,beta))


def _fold(train,test):
    raw=np.vstack([_profile(record) for record in train]);med=[];scale=[]
    for column in raw.T:
        valid=column[np.isfinite(column)]
        med.append(float(np.median(valid)) if len(valid) else 0.)
        scale.append(max(float(np.percentile(valid,75)-np.percentile(valid,25)),.1) if len(valid) else 1.)
    med=np.asarray(med);scale=np.asarray(scale)
    candidates=sorted({o['id'] for row in train for o in row['observations']})
    if not candidates:return {'status':'insufficient_candidate_coverage'}
    def features(row,obs):
        profile=_profile(row);missing=~np.isfinite(profile)
        z=np.clip((np.where(missing,med,profile)-med)/scale,-10,10)
        context=np.concatenate(([1.],z,missing.astype(float)))
        hot=np.zeros(len(candidates));hot[candidates.index(obs['id'])]=1.
        return np.kron(hot,context)
    X=[];values=[];censored=[];weights=[];labels=[];limits=[]
    for record in train:
        obs=record['observations']
        if not obs:continue
        for item in obs:
            X.append(features(record,item));is_timeout=item['status']=='timeout'
            lower=min(item['elapsed_s'],item['limit_s']) if is_timeout else item['elapsed_s']
            values.append(math.log1p(lower));censored.append(is_timeout);labels.append(int(not is_timeout))
            limits.append(math.log1p(item['limit_s']));weights.append(1/len(obs))
    if not X or all(censored):return {'status':'insufficient_completed_costs'}
    X=np.asarray(X);values=np.asarray(values);censored=np.asarray(censored,dtype=bool);weights=np.asarray(weights)
    fitted=minimize(censored_objective,np.zeros(X.shape[1]),args=(X,values,censored,weights),method='L-BFGS-B')
    if not fitted.success:return {'status':'cost_fit_failed'}
    completion_X=np.column_stack((X,np.asarray(limits)))
    labels=np.asarray(labels)
    if len(set(labels.tolist()))==2:
        completion=LogisticRegression(C=1.,max_iter=1000,random_state=0).fit(completion_X,labels,sample_weight=weights)
        def probability(x,limit):return float(completion.predict_proba([np.append(x,math.log1p(limit))])[0,1])
        completion_kind='uncalibrated_logistic'
    else:
        smoothed=(float(np.dot(weights,labels))+1)/(float(weights.sum())+2)
        def probability(x,limit):return smoothed
        completion_kind='smoothed_constant_one_class'
    usable=[item for item in test['observations'] if item['id'] in candidates]
    if not usable:return {'status':'insufficient_held_out_coverage'}
    errors=[];baseline_errors=[];violations=[];brier=[];baseline_brier=[]
    median_cost=float(np.median(values[~censored]))
    completion_baseline=(float(np.dot(weights,labels))+1)/(float(weights.sum())+2)
    for obs in usable:
        x=features(test,obs);pred=float(np.clip(x@fitted.x,0,20))
        if obs['status']=='complete':
            actual=math.log1p(obs['elapsed_s'])
            errors.append(abs(pred-actual));baseline_errors.append(abs(median_cost-actual))
        else:violations.append(pred<math.log1p(min(obs['elapsed_s'],obs['limit_s'])))
        actual_complete=int(obs['status']=='complete')
        brier.append((probability(x,obs['limit_s'])-actual_complete)**2)
        baseline_brier.append((completion_baseline-actual_complete)**2)
    return {'status':'complete','observed':len(test['observations']),'known':len(usable),
            'completed':len(errors),'timeout_count':len(violations),
            'mean_absolute_log_runtime_error':float(np.mean(errors)) if errors else None,
            'median_baseline_log_runtime_error':float(np.mean(baseline_errors)) if baseline_errors else None,
            'timeout_lower_bound_violations':sum(violations),'completion_brier':float(np.mean(brier)),
            'completion_baseline_brier':float(np.mean(baseline_brier)),
            'completion_model':completion_kind}


def grouped_cost_diagnostic(records):
    lineages=[row.get('lineage') for row in records]
    if any(not isinstance(v,str) or not v for v in lineages) or len(lineages)!=len(set(lineages)):
        raise ValueError('Supply one portfolio per known lineage')
    for row in records:
        if not isinstance(row.get('profile'),dict) or not isinstance(row.get('observations'),list):
            raise ValueError('Each cost portfolio needs a profile and observation list')
        for observation in row['observations']:
            if (not isinstance(observation,dict) or not isinstance(observation.get('id'),str) or not observation['id'] or
                    observation.get('status') not in ('complete','timeout') or any(
                        isinstance(observation.get(key),bool) or not isinstance(observation.get(key),(int,float)) or
                        not math.isfinite(observation[key]) or observation[key]<=0 for key in ('elapsed_s','limit_s'))):
                raise ValueError('Invalid training-worker cost observation')
    folds=[]
    for index,row in enumerate(records):
        train=records[:index]+records[index+1:]
        result=_fold(train,row) if len(train)>=2 else {'status':'insufficient_training_lineages'}
        folds.append({'lineage':row['lineage'],**result})
    return {'kind':'research_only_runtime_completion','source_lineages':len(records),'folds':folds,
            'fold_status_counts':dict(Counter(row['status'] for row in folds)),'activated':False,
            'limitations':['Right-censored timeouts are lower bounds, not exact durations.',
                'Completion probabilities are uncalibrated; one-class folds use a smoothed constant.',
                'Recorded elapsed includes worker transport and cleanup; hardware and load vary.',
                'Candidate coverage and time limits are selected by prior searches, not randomized.',
                'No OOD fallback, calibrated uncertainty, saved model or activation is provided.']}
