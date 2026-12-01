"""Experimental nested confirmation for frozen ensemble recipes.

This worker primitive is not connected to search or model delivery. It never
uses outer-validation labels to select the blend for that fold.
"""
from __future__ import annotations

from itertools import combinations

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


def confirm_frozen_ensemble(request, data, connection):
    """Fit weights on inner OOF only, then score the untouched outer fold.

    The caller freezes member recipes and supplies common outer folds. Results
    contain scores, weights and index memberships, not predictions or labels.
    BoundedWorker enforces the shared timeout, memory and thread limits.
    """
    from .contracts import PipelineSpec
    from .data import profile_data
    from .metrics import loss_from_score, prediction_outputs, score_predictions
    from .registry import build_pipeline
    from .validation import make_splits, take_rows

    members = request['members']
    if not isinstance(members, list) or not 2 <= len(members) <= 4:
        raise ValueError('A frozen ensemble needs two to four member recipes.')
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
        inner, manifest = make_splits(train_y, task, folds=inner_folds, seed=seed + outer_index,
            split=split, groups=train_groups, times=train_times, gap=gap)
        if task == 'classification' and not np.array_equal(np.unique(train_y), np.arange(n_classes)):
            raise ValueError('Every encoded class must be present in outer training.')
        profile = profile_data(train_X, train_y, task, input_kind)
        profile['split'] = split
        inner_profiles = []
        for inner_train, _ in inner:
            inner_profile = profile_data(take_rows(train_X, inner_train), train_y[inner_train], task, input_kind)
            inner_profile['split'] = split
            inner_profiles.append(inner_profile)
        predictions = []
        for member_index, (member, spec) in enumerate(zip(members, specs)):
            shape = (len(train), n_classes) if task == 'classification' else (len(train),)
            oof = np.full(shape, np.nan)
            for fold, (inner_train, inner_valid) in enumerate(inner):
                connection.send({'event':'inner_fit', 'outer_fold':outer_index, 'member':member_index, 'fold':fold})
                model = build_pipeline(spec, member.get('params', {}), profile=inner_profiles[fold],
                    seed=int(member.get('seed', seed)), resource=1.0, cache_dir=None, split=split)
                model.fit(take_rows(train_X, inner_train), train_y[inner_train])
                pred, proba, _ = prediction_outputs(model, take_rows(train_X, inner_valid), task=task, n_classes=n_classes)
                if task == 'classification' and proba is None:
                    raise ValueError('Each classification ensemble member must provide probabilities.')
                oof[inner_valid] = proba if task == 'classification' else pred
            predictions.append(oof)
        options = _weight_options(len(members))
        best = None
        weight_evidence = []
        for weights in options:
            blend = np.average(predictions, axis=0, weights=weights)
            scores = []
            for _, inner_valid in inner:
                values = blend[inner_valid]
                if not np.isfinite(values).all():
                    raise ValueError('Incomplete inner OOF evidence cannot select ensemble weights.')
                pred = np.argmax(values, axis=1) if task == 'classification' else values
                score = score_predictions(train_y[inner_valid], pred, metric,
                    proba=values if task == 'classification' else None, positive_index=positive)
                if not np.isfinite(score):
                    raise ValueError('Inner ensemble score must be finite.')
                scores.append(score)
            key = (loss_from_score(float(np.mean(scores)), metric), int(np.count_nonzero(weights)))
            weight_evidence.append({'weights':weights.tolist(), 'fold_scores':list(map(float, scores))})
            if best is None or key < best[0]:
                best = (key, weights, scores)
        weights = best[1]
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
            'inner_fold_scores':list(map(float, best[2])), 'inner_folds':manifest['folds'],
            'weight_evidence':weight_evidence,
            'weight_configurations_evaluated':len(options),
            'inner_member_fits':len(members) * len(inner), 'outer_member_refits':len(outer_predictions),
            'inner_oof_rows':len({int(row) for _, indices in inner for row in indices}),
            'outer_train':train.tolist(), 'outer_validation':valid.tolist(),
            'inner_membership':[{'fold':i,'train':train[a].tolist(),'validation':train[b].tolist()}
                                for i,(a,b) in enumerate(inner)]})
        connection.send({'event':'fold','fold':outer_index,'score':float(score)})
    return {'status':'complete','score':float(np.mean([row['score'] for row in output])),
            'folds':output,'weight_selection':'inner_oof_only',
            'note':'Frozen recipes; training-only nested confirmation, not independent test evidence.'}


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
