"""Research-only grouped quality diagnostic; never used by the search router.

One portfolio per declared lineage is supplied by ExperienceStore's compatible
training-CV projection. No model is saved, activated, or treated as calibrated.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from .experience import PROFILE_KEYS


def _best(record):
    best = {}
    for result in record['results']:
        identifier, loss = result.get('id'), result.get('loss')
        if not isinstance(identifier,str) or not isinstance(loss,(float,int)) or not math.isfinite(loss):
            continue
        best[identifier] = min(best.get(identifier,float('inf')),float(loss))
    return best


def _profile(record):
    values = []
    for key in PROFILE_KEYS:
        value = record['profile'].get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value):
            value = np.nan
        elif key in {'n_rows','n_features','feature_sample_ratio','n_classes','class_imbalance'}:
            value = math.log1p(max(0,value))
        values.append(value)
    return np.asarray(values,dtype=float)


def _fold(train, target):
    # Fit every transformation and the candidate vocabulary on training groups only.
    values = np.vstack([_profile(record) for record in train])
    medians, scales = [], []
    for column in values.T:
        valid = column[np.isfinite(column)]
        if len(valid):
            medians.append(float(np.median(valid)))
            scales.append(max(float(np.percentile(valid,75)-np.percentile(valid,25)),.1))
        else:
            medians.append(0.0); scales.append(1.0)
    medians=np.asarray(medians);scales=np.asarray(scales)
    candidates=sorted({identifier for record in train for identifier in _best(record)})
    if len(candidates)<2:
        return {'status':'insufficient_candidate_coverage'}
    def features(record,identifier):
        raw=_profile(record);missing=~np.isfinite(raw)
        vec=np.clip((np.where(missing,medians,raw)-medians)/scales,-10,10)
        context=np.concatenate(([1.0],vec,missing.astype(float)))
        hot=np.zeros(len(candidates));hot[candidates.index(identifier)]=1.0
        return np.kron(hot,context)
    X=[];y=[];weights=[]
    for record in train:
        outcomes=_best(record)
        identifiers=sorted(outcomes)
        comparisons=[(a,b) for i,a in enumerate(identifiers) for b in identifiers[i+1:] if outcomes[a]!=outcomes[b]]
        if not comparisons:
            continue
        weight=1.0/(2*len(comparisons))
        for a,b in comparisons:
            difference=features(record,a)-features(record,b)
            X.extend((difference,-difference))
            target_label=int(outcomes[a]<outcomes[b])
            y.extend((target_label,1-target_label));weights.extend((weight,weight))
    if not X:
        return {'status':'insufficient_non_tied_comparisons'}
    model=LogisticRegression(C=1.0,max_iter=1000,random_state=0)
    model.fit(np.asarray(X),np.asarray(y),sample_weight=np.asarray(weights))
    observed=_best(target)
    usable=sorted(set(observed)&set(candidates))
    if len(usable)<2:
        return {'status':'insufficient_held_out_coverage','observed_candidates':len(observed),
                'known_candidates':len(usable)}
    # A linear pair model yields the same ordering as its candidate utility.
    predicted=min(usable,key=lambda identifier:(-float(model.decision_function([features(target,identifier)])[0]),identifier))
    best=min(observed.values())
    known_best=min(observed[identifier] for identifier in usable)
    # A source-only frequency baseline, with one fractional vote per lineage.
    votes=Counter()
    for record in train:
        outcomes=_best(record)
        if not outcomes:
            continue
        winners=[identifier for identifier,loss in outcomes.items() if loss==min(outcomes.values())]
        for identifier in winners:
            votes[identifier] += 1.0/len(winners)
    baseline=min(usable,key=lambda identifier:(-votes[identifier],identifier))
    return {'status':'complete','observed_candidates':len(observed),'known_candidates':len(usable),
            'top1_hit_known':observed[predicted]==known_best,
            'top1_hit_all_observed':observed[predicted]==best,
            'source_frequency_top1_hit_all_observed':observed[baseline]==best,
            'uniform_expected_top1_hit_all_observed':sum(observed[identifier]==best for identifier in usable)/len(usable),
            'coverage_complete':len(usable)==len(observed)}


def grouped_quality_diagnostic(records, *, minimum_activation_lineages=50):
    """Leave one declared lineage out; rank only candidates actually observed there."""
    if isinstance(minimum_activation_lineages,bool) or not isinstance(minimum_activation_lineages,int) or minimum_activation_lineages<50:
        raise ValueError('Activation support floor cannot be below 50 lineages')
    lineages=[record.get('lineage') for record in records]
    if any(not isinstance(v,str) or not v for v in lineages) or len(lineages)!=len(set(lineages)):
        raise ValueError('Supply at most one portfolio per known lineage')
    folds=[]
    for index,record in enumerate(records):
        train=records[:index]+records[index+1:]
        result=(_fold(train,record) if len(train)>=2 else {'status':'insufficient_training_lineages'})
        folds.append({'lineage':record['lineage'],**result})
    completed=[row for row in folds if row['status']=='complete']
    return {'kind':'research_only_candidate_conditioned_quality', 'source_lineages':len(records),
            'folds':folds, 'fold_status_counts':dict(Counter(row['status'] for row in folds)),
            'top1_hits_all_observed':sum(row.get('top1_hit_all_observed',False) for row in completed),
            'source_frequency_top1_hits':sum(row.get('source_frequency_top1_hit_all_observed',False) for row in completed),
            'uniform_expected_top1_hits':sum(row.get('uniform_expected_top1_hit_all_observed',0) for row in completed),
            'completed_folds':len(completed), 'activated':False,
            'activation_status':'not_eligible' if len(records)<minimum_activation_lineages else 'not_evaluated',
            'minimum_activation_lineages':minimum_activation_lineages,
            'limitations':['Declared lineages may conceal related data.',
                'Search coverage is non-random; untried candidates are not assigned losses.',
                'Within-run best observed loss per pipeline favors uneven tuning.',
                'Probabilities are not calibrated; runtime, censoring, completion, OOD and promotion are not implemented.',
                'No saved or deployable model is produced; more support alone cannot establish activation.']}
