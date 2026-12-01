"""Common training-only finalist confirmation; no independent test inputs."""
from __future__ import annotations

import math
import numpy as np
from .metrics import loss_from_score
from .validation import make_splits


def partition_signature(membership):
    """Identify a set of fold partitions independently of fold/row ordering."""
    return tuple(sorted((tuple(sorted(fold['train'])), tuple(sorted(fold['validation']))) for fold in membership))


def confirmation_protocol(y, task, *, split, folds, seed, repeats, groups=None, times=None, gap=0, exclude_digests=(), exclude_memberships=()):
    """Create repeat-specific common folds, suppressing duplicate protocols."""
    protocols, seen = [], set(exclude_digests)
    seen_partitions = {partition_signature(membership) for membership in exclude_memberships}
    default_time_block = len(y) // (folds + 1) if split == 'time' else None
    time_stride = max(1, default_time_block // (repeats + 1)) if default_time_block is not None else None
    for repeat in range(repeats):
        repeat_seed = (seed + 1009 + repeat) % (2**32 - 1)
        time_block = default_time_block - time_stride * (repeat + 1) if split == 'time' else None
        if time_block is not None and time_block < 2:
            continue
        shuffled_groups = split == 'group' and task == 'regression'
        split_groups = groups
        if split == 'group' and task == 'classification' and groups is not None:
            # Equal class distributions can yield identical partitions for
            # every seed. Relabel whole groups bijectively to vary tie order.
            _, inverse = np.unique(np.asarray(groups), return_inverse=True)
            split_groups = np.random.default_rng(repeat_seed).permutation(inverse.max() + 1)[inverse]
        try:
            pairs, info = make_splits(y, task, folds=folds, seed=repeat_seed, split=split,
                groups=split_groups, times=times, gap=gap, shuffle_regression_groups=shuffled_groups,
                time_test_size=time_block)
        except ValueError:
            # Invalid class coverage or an unaffordable time/group partition is
            # skipped, never repaired by weakening the validation boundary.
            continue
        if info['folds'] != folds:
            raise ValueError('Confirmation could not retain the discovery fold count.')
        partition = partition_signature(info['membership'])
        if info['split_sha256'] in seen or partition in seen_partitions:
            continue
        seen.add(info['split_sha256'])
        seen_partitions.add(partition)
        protocols.append({'repeat':len(protocols), 'seed':repeat_seed, 'pairs':pairs,
                          'split_sha256':info['split_sha256'], 'folds':info['folds'],
                          'rule':'rolling_origin' if split == 'time' else 'shuffled_groups' if shuffled_groups else 'seeded_folds',
                          'time_test_size':time_block})
    if not protocols:
        raise ValueError('No valid confirmation split was available.')
    return protocols


def freeze_finalists(candidates, *, limit, preferred_trial=None, ensemble_trial=None, incumbent_trial=None):
    """Freeze full-CV feasible recipes before any confirmation is evaluated."""
    eligible = [item for item in candidates if (item.get('spec') is not None or
                (ensemble_trial is not None and item['row'].get('trial') == ensemble_trial))
                and item['row'].get('status') == 'complete' and item['row'].get('feasible')
                and item['row'].get('stage') != 'screen' and item['row'].get('export_verified')]
    ranked = sorted(eligible, key=lambda item:(item['row']['loss'], item['row']['trial']))
    if ensemble_trial is not None:
        ensemble = next((item for item in ranked if item['row']['trial'] == ensemble_trial and item['row'].get('family') == 'ensemble'), None)
        if ensemble is None:
            raise ValueError('The frozen ensemble is not eligible for confirmation.')
        baseline = next((item for item in ranked if item['row'].get('family') == 'baseline'), None)
        best_single = next((item for item in ranked if item['row']['trial'] != ensemble_trial), None)
        ordered = ([best_single] if best_single is not None else []) + [ensemble] + ([baseline] if baseline is not None else []) + ranked
        chosen, seen = [], set()
        for item in ordered:
            trial = item['row']['trial']
            if trial not in seen and len(chosen) < limit:
                chosen.append(item); seen.add(trial)
        return chosen
    if preferred_trial is not None or incumbent_trial is not None:
        required = [ranked[0]] if ranked else []
        for trial in (preferred_trial,incumbent_trial):
            if trial is None:continue
            item = next((item for item in ranked if item['row']['trial'] == trial), None)
            if item is None:
                raise ValueError('The required discovery finalist is not eligible for confirmation.')
            if all(other['row']['trial'] != trial for other in required):
                required.append(item)
        if len(required)>limit:
            raise ValueError('Insufficient slots for required confirmation finalists.')
        ordered = list(required)
        baseline = next((item for item in ranked if item['row'].get('family') == 'baseline'), None)
        if baseline is not None:
            ordered.append(baseline)
        ordered.extend(ranked)
        chosen, seen = [], set()
        for item in ordered:
            trial = item['row']['trial']
            if trial not in seen and len(chosen) < limit:
                chosen.append(item)
                seen.add(trial)
        return chosen
    chosen = ranked[:limit]
    baseline = next((item for item in ranked if item['row'].get('family') == 'baseline'), None)
    if baseline is not None and all(item['row']['trial'] != baseline['row']['trial'] for item in chosen) and len(chosen) >= 2:
        chosen[-1] = baseline
    return chosen


def evaluate_confirmation(frozen, protocols, attempts, *, metric):
    """Validate complete paired evidence or return an explicit whole-pool fallback."""
    ids = [item['row']['trial'] for item in frozen]
    if len(ids) < 2 or len(ids) != len(set(ids)) or not protocols:
        return {'status':'fallback', 'reason':'insufficient_finalists_or_protocol', 'candidates':[]}
    table = {}
    for row in attempts:
        key = (row.get('trial'), row.get('repeat'))
        if key in table:
            return {'status':'fallback', 'reason':'duplicate_confirmation_record', 'candidates':[]}
        table[key] = row
    expected = {(ident, repeat['repeat']) for ident in ids for repeat in protocols}
    if set(table) != expected:
        return {'status':'fallback', 'reason':'incomplete_common_protocol', 'candidates':[]}
    candidates = []
    for item in frozen:
        trial = item['row']['trial']; folds = []
        for protocol in protocols:
            row = table[(trial,protocol['repeat'])]
            values = row.get('fold_scores')
            if (row.get('status') != 'complete' or row.get('split_sha256') != protocol['split_sha256'] or
                    not isinstance(values, list) or len(values) != protocol['folds'] or
                    any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values)):
                return {'status':'fallback', 'reason':'failed_or_incomparable_confirmation', 'candidates':[]}
            folds.extend(float(v) for v in values)
        score = sum(folds)/len(folds)
        if not math.isfinite(score):
            return {'status':'fallback', 'reason':'nonfinite_confirmation_aggregate', 'candidates':[]}
        candidates.append({'trial':trial, 'pipeline_id':item['row']['pipeline_id'],
                           'discovery_score':float(item['row']['score']), 'score':score,
                           'loss':loss_from_score(score,metric), 'fold_scores':folds})
    return {'status':'complete', 'reason':None, 'candidates':candidates}


def paired_loss_differences(candidates, selected_trial, *, metric):
    """Descriptive paired fold differences; repeats are not independent samples."""
    reference = next(row for row in candidates if row['trial'] == selected_trial)
    reference_folds = reference['fold_scores']
    result = []
    for row in candidates:
        if len(row['fold_scores']) != len(reference_folds) or not reference_folds:
            raise ValueError('Paired confirmation folds are not aligned.')
        values = [loss_from_score(score,metric) - loss_from_score(reference_score,metric)
                  for score,reference_score in zip(row['fold_scores'],reference_folds)]
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Paired confirmation differences are not finite.')
        result.append({'trial':row['trial'], 'mean_loss_difference':sum(values)/len(values),
                       'fold_difference_range':[min(values),max(values)], 'fold_count':len(values)})
    return result
