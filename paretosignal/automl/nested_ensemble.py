"""Experimental nested confirmation for frozen ensemble recipes.

This worker primitive is not connected to search or model delivery. It never
uses outer-validation labels to select the blend for that fold.
"""
from __future__ import annotations

from itertools import combinations
import hashlib
import json

import numpy as np


def _indices(values, n):
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in 'iu' or not len(values)
            or np.any(values < 0) or np.any(values >= n) or len(np.unique(values)) != len(values)):
        raise ValueError('Outer fold indices must be unique in-range integers.')
    return values.astype(int, copy=False)


def _weight_options(count):
    options = [np.full(count, 1.0 / count)]
    for first, second in combinations(range(count), 2):
        for weight in (.25, .5, .75):
            weights = np.zeros(count)
            weights[first], weights[second] = weight, 1.0 - weight
            options.append(weights)
    return options


def _policy_digest(request, data):
    """Bind recorded evidence to the frozen recipes and scoring protocol."""
    policy = {'version':1, 'members':request['members'], 'seed':request.get('seed',42),
              'inner_folds':request.get('inner_folds',3), 'gap':request.get('gap',0),
              'task':data['task'], 'metric':data['metric'], 'split':data['split'],
              'n_classes':data.get('n_classes'), 'positive_index':data.get('positive_index',1)}
    encoded=json.dumps(policy,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _fit_training_weights(X, y, members, specs, *, task, metric, split, groups, times, gap,
                          folds, seed, model_seed, n_classes, positive, connection, outer_index):
    """Fit the blend on OOF predictions made entirely within the supplied data."""
    from .data import profile_data
    from .metrics import loss_from_score, prediction_outputs, score_predictions
    from .registry import build_pipeline
    from .validation import make_splits, take_rows
    inner, manifest = make_splits(y, task, folds=folds, seed=seed, split=split,
                                  groups=groups, times=times, gap=gap)
    if task == 'classification' and not np.array_equal(np.unique(y), np.arange(n_classes)):
        raise ValueError('Every encoded class must be present in training.')
    profiles = []
    for train, _ in inner:
        profile = profile_data(take_rows(X, train), y[train], task, specs[0].input_kind)
        profile['split'] = split
        profiles.append(profile)
    predictions = []
    for member_index, (member, spec) in enumerate(zip(members, specs)):
        shape = (len(y), n_classes) if task == 'classification' else (len(y),)
        oof = np.full(shape, np.nan)
        for fold, (train, valid) in enumerate(inner):
            connection.send({'event':'inner_fit', 'outer_fold':outer_index, 'member':member_index, 'fold':fold})
            model = build_pipeline(spec, member.get('params', {}), profile=profiles[fold],
                seed=int(member.get('seed', model_seed)), resource=1.0, cache_dir=None, split=split)
            model.fit(take_rows(X, train), y[train])
            pred, proba, _ = prediction_outputs(model, take_rows(X, valid), task=task, n_classes=n_classes)
            if task == 'classification' and proba is None:
                raise ValueError('Each classification ensemble member must provide probabilities.')
            oof[valid] = proba if task == 'classification' else pred
        predictions.append(oof)
    options, best, evidence = _weight_options(len(members)), None, []
    for weights in options:
        blend = np.average(predictions, axis=0, weights=weights)
        scores = []
        for _, valid in inner:
            values = blend[valid]
            if not np.isfinite(values).all():
                raise ValueError('Incomplete inner OOF evidence cannot select ensemble weights.')
            pred = np.argmax(values, axis=1) if task == 'classification' else values
            score = score_predictions(y[valid], pred, metric,
                proba=values if task == 'classification' else None, positive_index=positive)
            if not np.isfinite(score):
                raise ValueError('Inner ensemble score must be finite.')
            scores.append(score)
        key = (loss_from_score(float(np.mean(scores)), metric), int(np.count_nonzero(weights)))
        evidence.append({'weights':weights.tolist(), 'fold_scores':list(map(float, scores))})
        if best is None or key < best[0]:
            best = (key, weights, scores)
    return {'pairs':inner, 'manifest':manifest, 'weights':best[1], 'fold_scores':best[2],
            'weight_evidence':evidence, 'weight_configurations_evaluated':len(options)}


def confirm_frozen_ensemble(request, data, connection):
    """Fit weights on inner OOF only, then score the untouched outer fold.

    The caller freezes member recipes and supplies common outer folds. Results
    contain scores, weights and index memberships, not predictions or labels.
    BoundedWorker enforces the shared timeout, memory and thread limits.
    """
    from .contracts import PipelineSpec
    from .data import profile_data
    from .metrics import prediction_outputs, score_predictions
    from .registry import build_pipeline
    from .validation import take_rows

    members = request['members']
    if not isinstance(members, list) or not 2 <= len(members) <= 4:
        raise ValueError('A frozen ensemble needs two to four member recipes.')
    policy_digest = _policy_digest(request,data)
    specs = [PipelineSpec(**member['spec']) for member in members]
    task, metric = data['task'], data['metric']
    if task not in {'classification', 'regression'} or any(spec.task != task for spec in specs):
        raise ValueError('Ensemble member tasks must match the declared task.')
    input_kind = specs[0].input_kind
    if any(spec.input_kind != input_kind for spec in specs):
        raise ValueError('Ensemble member input kinds must match.')
    split = data['split']
    if split not in {'iid', 'group', 'time'}:
        raise ValueError('An explicit IID, group, or time split is required.')
    X, y = data['X'], np.asarray(data['y'])
    groups = None if data.get('groups') is None else np.asarray(data['groups'])
    times = None if data.get('times') is None else np.asarray(data['times'])
    n = len(y)
    if len(X) != n or (groups is not None and len(groups) != n) or (times is not None and len(times) != n):
        raise ValueError('Features, labels and split metadata must be aligned.')
    if (split == 'group' and groups is None) or (split != 'group' and groups is not None):
        raise ValueError('Group metadata must match the declared split.')
    if split == 'time' and times is None:
        raise ValueError('Chronological confirmation requires timestamps.')
    gap = request.get('gap', 0)
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise ValueError('Gap must be a nonnegative integer.')
    inner_folds = request.get('inner_folds', 3)
    if isinstance(inner_folds, bool) or not isinstance(inner_folds, int) or not 2 <= inner_folds <= 5:
        raise ValueError('Inner folds must be an integer from two to five.')
    seed = int(request.get('seed', 42))
    n_classes, positive = data.get('n_classes'), data.get('positive_index', 1)
    if task == 'classification' and (isinstance(n_classes, bool) or not isinstance(n_classes, int) or n_classes < 2):
        raise ValueError('Classification requires an encoded class count.')
    outer_pairs = data['splits']
    if not outer_pairs:
        raise ValueError('At least one outer fold is required.')
    output = []
    scored_rows = set()
    for outer_index, (raw_train, raw_valid) in enumerate(outer_pairs):
        train, valid = _indices(raw_train, n), _indices(raw_valid, n)
        if np.intersect1d(train, valid).size:
            raise ValueError('Outer training and validation rows overlap.')
        if scored_rows.intersection(valid.tolist()):
            raise ValueError('An outer validation row appears in multiple folds.')
        scored_rows.update(valid.tolist())
        if split == 'group' and set(groups[train]).intersection(groups[valid]):
            raise ValueError('Outer training and validation groups overlap.')
        if split == 'time' and (np.any(train[1:] <= train[:-1]) or np.any(valid[1:] <= valid[:-1])
                or train.max() + gap >= valid.min() or np.max(times[train]) >= np.min(times[valid])):
            raise ValueError('Outer chronological order or gap is invalid.')
        # No outer-validation targets, predictions or profile are available in
        # the weight-fitting phase. The inner coordinates are local to train.
        train_X, train_y = take_rows(X, train), y[train]
        train_groups = None if groups is None else groups[train]
        train_times = None if times is None else times[train]
        profile = profile_data(train_X, train_y, task, input_kind)
        profile['split'] = split
        fitted = _fit_training_weights(train_X, train_y, members, specs, task=task, metric=metric, split=split,
            groups=train_groups, times=train_times, gap=gap, folds=inner_folds, seed=seed + outer_index,
            model_seed=seed, n_classes=n_classes, positive=positive, connection=connection, outer_index=outer_index)
        inner, manifest, weights = fitted['pairs'], fitted['manifest'], fitted['weights']
        outer_predictions = []
        for member_index, (member, spec) in enumerate(zip(members, specs)):
            if weights[member_index] == 0:
                continue
            connection.send({'event':'outer_refit', 'outer_fold':outer_index, 'member':member_index})
            model = build_pipeline(spec, member.get('params', {}), profile=profile,
                seed=int(member.get('seed', seed)), resource=1.0, cache_dir=None, split=split)
            model.fit(train_X, train_y)
            pred, proba, _ = prediction_outputs(model, take_rows(X, valid), task=task, n_classes=n_classes)
            if task == 'classification' and proba is None:
                raise ValueError('Each classification ensemble member must provide probabilities.')
            outer_predictions.append((weights[member_index], proba if task == 'classification' else pred))
        blend = np.average([value for _, value in outer_predictions], axis=0,
                           weights=[weight for weight, _ in outer_predictions])
        pred = np.argmax(blend, axis=1) if task == 'classification' else blend
        score = score_predictions(y[valid], pred, metric,
            proba=blend if task == 'classification' else None, positive_index=positive)
        if not np.isfinite(score):
            raise ValueError('Outer ensemble score must be finite.')
        output.append({'fold':outer_index, 'score':float(score), 'weights':weights.tolist(),
            'inner_fold_scores':list(map(float, fitted['fold_scores'])), 'inner_folds':manifest['folds'],
            'weight_evidence':fitted['weight_evidence'],
            'weight_configurations_evaluated':fitted['weight_configurations_evaluated'],
            'inner_member_fits':len(members) * len(inner), 'outer_member_refits':len(outer_predictions),
            'inner_oof_rows':len({int(row) for _, indices in inner for row in indices}),
            'outer_train':train.tolist(), 'outer_validation':valid.tolist(),
            'inner_membership':[{'fold':i,'train':train[a].tolist(),'validation':train[b].tolist()}
                                for i,(a,b) in enumerate(inner)]})
        connection.send({'event':'fold','fold':outer_index,'score':float(score)})
    return {'status':'complete','score':float(np.mean([row['score'] for row in output])),
            'folds':output,'weight_selection':'inner_oof_only',
            'recipe_policy_sha256':policy_digest,
            'note':'Frozen recipes; training-only nested confirmation, not independent test evidence.'}


def refit_frozen_ensemble(request, data, connection):
    """Fit frozen ensemble weights on all TRAIN OOF, refit and verify export.

    This primitive does not select the ensemble or compare it with other models.
    The output score is the same OOF evidence used to fit the weights, not a
    confirmation score or independent performance estimate.
    """
    from .contracts import PipelineSpec
    from .data import profile_data
    from .ensembles import WeightedEnsemble
    from .registry import build_pipeline
    from .worker import _save_model
    members = request['members']
    if not isinstance(members,list) or not 2 <= len(members) <= 4:
        raise ValueError('A frozen ensemble needs two to four member recipes.')
    policy_digest = _policy_digest(request,data)
    specs = [PipelineSpec(**member['spec']) for member in members]
    task, metric, split = data['task'], data['metric'], data['split']
    if (task not in {'classification','regression'} or any(spec.task != task for spec in specs)
            or any(spec.input_kind != specs[0].input_kind for spec in specs)):
        raise ValueError('Ensemble member tasks and input kinds must match.')
    if split not in {'iid','group','time'}:
        raise ValueError('An explicit IID, group, or time split is required.')
    X,y = data['X'],np.asarray(data['y'])
    groups = None if data.get('groups') is None else np.asarray(data['groups'])
    times = None if data.get('times') is None else np.asarray(data['times'])
    if len(X) != len(y) or (groups is not None and len(groups) != len(y)) or (times is not None and len(times) != len(y)):
        raise ValueError('Features, labels and split metadata must be aligned.')
    if (split == 'group' and groups is None) or (split != 'group' and groups is not None):
        raise ValueError('Group metadata must match the declared split.')
    if split == 'time' and times is None:
        raise ValueError('Chronological refitting requires timestamps.')
    gap, folds = request.get('gap',0),request.get('inner_folds',3)
    if isinstance(gap,bool) or not isinstance(gap,int) or gap < 0:
        raise ValueError('Gap must be a nonnegative integer.')
    if isinstance(folds,bool) or not isinstance(folds,int) or not 2 <= folds <= 5:
        raise ValueError('Inner folds must be an integer from two to five.')
    seed, n_classes, positive = int(request.get('seed',42)),data.get('n_classes'),data.get('positive_index',1)
    if task == 'classification' and (isinstance(n_classes,bool) or not isinstance(n_classes,int) or n_classes < 2):
        raise ValueError('Classification requires an encoded class count.')
    fitted = _fit_training_weights(X,y,members,specs,task=task,metric=metric,split=split,groups=groups,times=times,
        gap=gap,folds=folds,seed=seed,model_seed=seed,n_classes=n_classes,positive=positive,
        connection=connection,outer_index=None)
    weights = fitted['weights']
    profile = profile_data(X,y,task,specs[0].input_kind);profile['split']=split
    models, model_weights = [],[]
    for index,(member,spec) in enumerate(zip(members,specs)):
        if weights[index] == 0:
            continue
        connection.send({'event':'refit','member':index})
        model = build_pipeline(spec,member.get('params',{}),profile=profile,
            seed=int(member.get('seed',seed)),resource=1.0,cache_dir=None,split=split)
        model.fit(X,y)
        models.append(model);model_weights.append(float(weights[index]))
    ensemble = WeightedEnsemble(models,task,n_classes,model_weights)
    connection.send({'event':'export'})
    saved = _save_model(ensemble,X,request['model_path'])
    return {'status':'complete',**saved,'weights':weights.tolist(), 'recipe_policy_sha256':policy_digest,
        'inner_folds':fitted['manifest']['folds'],'inner_membership':fitted['manifest']['membership'],
        'weight_evidence':fitted['weight_evidence'],'weight_configurations_evaluated':fitted['weight_configurations_evaluated'],
        'inner_member_fits':len(members)*len(fitted['pairs']),'full_member_refits':len(models),
        'inner_oof_rows':len({int(index) for _,indices in fitted['pairs'] for index in indices}),
        'weight_selection':'training_oof_only','weight_fit_fold_scores':list(map(float,fitted['fold_scores'])),
        'note':'Weights were fitted to these training OOF scores; they are not confirmation or independent test scores.'}


def audit_refit_evidence(result, request, data):
    """Recompute the recorded TRAIN split and blend choice, without loading a model."""
    from .metrics import loss_from_score
    from .validation import make_splits
    try:
        if (result.get('status') != 'complete' or result.get('export_verified') is not True
                or result.get('weight_selection') != 'training_oof_only'):
            raise ValueError('Refit or export did not complete.')
        if result.get('recipe_policy_sha256') != _policy_digest(request,data):
            raise ValueError('Frozen recipes or scoring policy do not match the refit evidence.')
        y=np.asarray(data['y']);split,task,metric=data['split'],data['task'],data['metric']
        groups=None if data.get('groups') is None else np.asarray(data['groups'])
        times=None if data.get('times') is None else np.asarray(data['times'])
        if split not in {'iid','group','time'} or (split=='group') != (groups is not None) or (split=='time' and times is None):
            raise ValueError('Split metadata do not match the declared policy.')
        members=request['members']
        if not isinstance(members,list) or not 2 <= len(members) <= 4:
            raise ValueError('Ensemble member count is invalid.')
        pairs,manifest=make_splits(y,task,folds=request.get('inner_folds',3),seed=int(request.get('seed',42)),
            split=split,groups=groups,times=times,gap=request.get('gap',0))
        if (result['inner_membership'] != manifest['membership'] or result['inner_folds'] != len(pairs)
                or result['inner_member_fits'] != len(members)*len(pairs)
                or result['inner_oof_rows'] != len({int(index) for _,indices in pairs for index in indices})):
            raise ValueError('Recorded training folds or fit accounting do not match the protocol.')
        options=_weight_options(len(members));evidence=result['weight_evidence']
        if len(evidence) != len(options) or result['weight_configurations_evaluated'] != len(options):
            raise ValueError('Weight option count is invalid.')
        ranked=[]
        for option,record in zip(options,evidence):
            scores=np.asarray(record['fold_scores'],dtype=float)
            if record['weights'] != option.tolist() or scores.shape != (len(pairs),) or not np.isfinite(scores).all():
                raise ValueError('Weight option evidence is invalid.')
            ranked.append((loss_from_score(float(scores.mean()),metric),int(np.count_nonzero(option))))
        winner=min(range(len(options)),key=lambda index:ranked[index])
        if (result['weights'] != options[winner].tolist() or result['weight_fit_fold_scores'] != evidence[winner]['fold_scores']
                or result['full_member_refits'] != int(np.count_nonzero(options[winner]))):
            raise ValueError('Recorded weights do not follow the declared training-OOF rule.')
        return {'status':'verified','scope':'Recorded TRAIN membership, fit counts and option ranking; model predictions and fits were not independently recomputed.'}
    except (KeyError,TypeError,ValueError,OverflowError,IndexError) as exc:
        return {'status':'failed','reason':str(exc)}


def audit_nested_evidence(result, request, data):
    """Recompute recorded boundaries and weight ranking, not the model fits.

    This verifies the recorded scores and provenance against supplied TRAIN
    metadata; it cannot prove predictions or fits were actually generated as
    claimed because raw prediction vectors and fitted models are not retained.
    """
    from .metrics import loss_from_score
    from .validation import make_splits
    try:
        if result.get('status') != 'complete' or result.get('weight_selection') != 'inner_oof_only':
            raise ValueError('Nested confirmation did not complete.')
        if result.get('recipe_policy_sha256') != _policy_digest(request,data):
            raise ValueError('Frozen recipes or scoring policy do not match the confirmation evidence.')
        y = np.asarray(data['y']); n = len(y)
        groups = None if data.get('groups') is None else np.asarray(data['groups'])
        times = None if data.get('times') is None else np.asarray(data['times'])
        split, task, metric = data['split'], data['task'], data['metric']
        pairs = data['splits']; folds = result['folds']; members = request['members']
        if len(folds) != len(pairs) or not folds or not 2 <= len(members) <= 4:
            raise ValueError('Outer fold or member count is invalid.')
        gap, seed = request.get('gap',0), int(request.get('seed',42))
        scored = set()
        for i, (row, pair) in enumerate(zip(folds, pairs)):
            train, valid = _indices(pair[0],n), _indices(pair[1],n)
            if (row['fold'] != i or row['outer_train'] != train.tolist() or row['outer_validation'] != valid.tolist()
                    or np.intersect1d(train,valid).size or scored.intersection(valid.tolist())):
                raise ValueError('Outer membership does not match the supplied disjoint folds.')
            scored.update(valid.tolist())
            if split == 'group' and (groups is None or set(groups[train]).intersection(groups[valid])):
                raise ValueError('Outer groups overlap or are unavailable.')
            if split == 'time' and (times is None or np.any(train[1:] <= train[:-1]) or np.any(valid[1:] <= valid[:-1])
                    or train.max()+gap >= valid.min() or np.max(times[train]) >= np.min(times[valid])):
                raise ValueError('Outer chronological boundaries are invalid.')
            inner, _ = make_splits(y[train],task,folds=request.get('inner_folds',3),seed=seed+i,split=split,
                groups=None if groups is None else groups[train],times=None if times is None else times[train],gap=gap)
            membership=[{'fold':j,'train':train[a].tolist(),'validation':train[b].tolist()} for j,(a,b) in enumerate(inner)]
            if (row['inner_membership'] != membership or row['inner_folds'] != len(inner)
                    or row['inner_oof_rows'] != len({int(index) for _, indices in inner for index in indices})
                    or row['inner_member_fits'] != len(inner)*len(members)):
                raise ValueError('Inner membership or fit accounting does not match the declared protocol.')
            options = _weight_options(len(members)); evidence = row['weight_evidence']
            if len(evidence) != len(options) or row['weight_configurations_evaluated'] != len(options):
                raise ValueError('Weight option count is invalid.')
            ranked=[]
            for option, record in zip(options,evidence):
                scores=np.asarray(record['fold_scores'],dtype=float)
                if (record['weights'] != option.tolist() or scores.shape != (len(inner),)
                        or not np.isfinite(scores).all()):
                    raise ValueError('Weight option evidence is invalid.')
                ranked.append((loss_from_score(float(scores.mean()),metric),int(np.count_nonzero(option))))
            winner=min(range(len(options)),key=lambda index:ranked[index])
            if (row['weights'] != options[winner].tolist() or row['inner_fold_scores'] != evidence[winner]['fold_scores']
                    or row['outer_member_refits'] != int(np.count_nonzero(options[winner]))):
                raise ValueError('Recorded weights do not follow the declared inner-OOF rule.')
            if not np.isfinite(float(row['score'])):
                raise ValueError('Outer score is not finite.')
        if not np.isclose(float(result['score']),np.mean([row['score'] for row in folds]),rtol=0,atol=1e-12):
            raise ValueError('Mean outer score does not match recorded folds.')
        return {'status':'verified','scope':'Recorded split membership, fit counts, option ranking and score aggregation; model predictions and fits were not independently recomputed.'}
    except (KeyError,TypeError,ValueError,OverflowError,IndexError) as exc:
        return {'status':'failed','reason':str(exc)}


def _audit_recorded_weight_choice(row, *, members, metric, parent, split, gap, refit):
    from .metrics import loss_from_score
    parent = list(parent); parent_set = set(parent); positions = {value:i for i,value in enumerate(parent)}
    folds = row['inner_membership']
    if len(folds) != row['inner_folds'] or len(folds) < 2:
        raise ValueError('Inner fold count is invalid.')
    seen = set()
    for index, fold in enumerate(folds):
        train, valid = fold['train'],fold['validation']
        if (fold['fold'] != index or len(train) < 2 or len(valid) < 2 or
                any(isinstance(v,bool) or not isinstance(v,int) or v not in parent_set for v in train+valid) or
                len(set(train)) != len(train) or len(set(valid)) != len(valid) or
                set(train).intersection(valid) or seen.intersection(valid)):
            raise ValueError('Inner fold membership is invalid.')
        seen.update(valid)
        if split in {'iid','group'} and set(train).union(valid) != parent_set:
            raise ValueError('Inner IID/group fold omits training rows.')
        if split == 'time' and (any(positions[a] >= positions[b] for a,b in zip(train,train[1:])) or
                any(positions[a] >= positions[b] for a,b in zip(valid,valid[1:])) or
                max(positions[v] for v in train)+gap >= min(positions[v] for v in valid)):
            raise ValueError('Inner chronological order or gap is invalid.')
    if row['inner_oof_rows'] != len(seen) or row['inner_member_fits'] != len(members)*len(folds):
        raise ValueError('Inner fit or coverage accounting is invalid.')
    options = _weight_options(len(members)); evidence = row['weight_evidence']
    if len(evidence) != len(options) or row['weight_configurations_evaluated'] != len(options):
        raise ValueError('Weight option count is invalid.')
    ranked=[]
    for option, record in zip(options,evidence):
        scores=np.asarray(record['fold_scores'],dtype=float)
        if record['weights'] != option.tolist() or scores.shape != (len(folds),) or not np.isfinite(scores).all():
            raise ValueError('Weight option evidence is invalid.')
        ranked.append((loss_from_score(float(scores.mean()),metric),int(np.count_nonzero(option))))
    winner=min(range(len(options)),key=lambda index:ranked[index])
    score_key='weight_fit_fold_scores' if refit else 'inner_fold_scores'
    count_key='full_member_refits' if refit else 'outer_member_refits'
    if (row['weights'] != options[winner].tolist() or row[score_key] != evidence[winner]['fold_scores'] or
            row[count_key] != int(np.count_nonzero(options[winner]))):
        raise ValueError('Recorded weights do not follow the inner-OOF rule.')


def audit_recorded_ensemble(result, request, data, *, outer_membership=None):
    """Check saved evidence without source labels; group/time identity needs source metadata."""
    try:
        refit = outer_membership is None
        expected_selection = 'training_oof_only' if refit else 'inner_oof_only'
        if (result.get('status') != 'complete' or result.get('weight_selection') != expected_selection or
                result.get('recipe_policy_sha256') != _policy_digest(request,data)):
            raise ValueError('Ensemble status, frozen recipes or policy do not match.')
        members=request['members']; n=data['n_rows']; split=data['split']; gap=request.get('gap',0)
        if not isinstance(members,list) or not 2 <= len(members) <= 4 or not isinstance(n,int) or n < 1:
            raise ValueError('Ensemble member or row count is invalid.')
        if refit:
            if result.get('export_verified') is not True:
                raise ValueError('The full training refit was not export verified.')
            _audit_recorded_weight_choice(result,members=members,metric=data['metric'],parent=range(n),split=split,gap=gap,refit=True)
        else:
            folds=result['folds']
            if len(folds) != len(outer_membership) or not folds:
                raise ValueError('Outer fold count is invalid.')
            for index,(row,outer) in enumerate(zip(folds,outer_membership)):
                if row['fold'] != index or row['outer_train'] != outer['train'] or row['outer_validation'] != outer['validation']:
                    raise ValueError('Nested ensemble did not use the declared common outer folds.')
                _audit_recorded_weight_choice(row,members=members,metric=data['metric'],parent=outer['train'],split=split,gap=gap,refit=False)
                if not np.isfinite(float(row['score'])):
                    raise ValueError('Outer score is invalid.')
            if not np.isclose(float(result['score']),np.mean([row['score'] for row in folds]),rtol=0,atol=1e-12):
                raise ValueError('Outer mean score is invalid.')
        return {'status':'verified','scope':'Recorded boundaries and weight ranking; group/time identity and model predictions require source metadata.'}
    except (KeyError,TypeError,ValueError,OverflowError,IndexError) as exc:
        return {'status':'failed','reason':str(exc)}
