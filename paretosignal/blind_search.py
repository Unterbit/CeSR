"""Training-only, bounded model selection and separate frozen evaluation.

OOF scores are selection data, not unbiased performance estimates. Public test
partitions must not influence candidate definitions, metrics, or stopping rules.
"""
from __future__ import annotations
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, log_loss, mean_absolute_error, mean_squared_error,
    r2_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, KFold, StratifiedGroupKFold,
    StratifiedKFold, TimeSeriesSplit)
from sklearn.utils.multiclass import type_of_target
from .blind_models import candidates as _base_candidates, MiniRocketClassifier, FixedVotingClassifier

CLASSIFICATION_METRICS = ('accuracy', 'balanced_accuracy', 'f1_macro')
REGRESSION_METRICS = ('rmse', 'mae', 'r2')
SIGNAL_ENSEMBLES = {
    'vote_shape': ('raw_svm_c10', 'minirocket_ridge', 'multirocket_ridge'),
    'vote_views': ('raw_svm_c10', 'stats_svm_c10', 'fft_svm_c10'),
}

def candidates(kind, seed=42, include_rocket=True, task='classification', include_ensembles=True):
    models = list(_base_candidates(kind, seed, include_rocket, task=task))
    if include_ensembles and kind == 'signal_window' and task == 'classification':
        inventory = dict(models)
        for name, members in SIGNAL_ENSEMBLES.items():
            if all(m in inventory for m in members):
                models.append((name, FixedVotingClassifier(estimators=[(m, inventory[m]) for m in members])))
    return models

def infer_task(y):
    y = np.asarray(y)
    if y.dtype.kind in 'OUS':
        try:
            numeric = y.astype(float)
            if np.isfinite(numeric).all():
                y = numeric
        except (ValueError, TypeError):
            pass
    typ = type_of_target(y)
    if typ == 'continuous': return 'regression'
    if typ in ('binary', 'multiclass'):
        if np.issubdtype(y.dtype, np.number) and len(np.unique(y)) > max(20, np.sqrt(len(y))):
            return 'regression'
        return 'classification'
    raise ValueError('Only a one-dimensional classification or regression target is supported')

def _metrics(y, pred, task):
    if task == 'classification':
        return {'accuracy': float(accuracy_score(y, pred)),
                'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
                'f1_macro': float(f1_score(y, pred, average='macro', zero_division=0))}
    return {'rmse': float(np.sqrt(mean_squared_error(y, pred))),
            'mae': float(mean_absolute_error(y, pred)), 'r2': float(r2_score(y, pred))}

def _utility(value, metric):
    return -float(value) if metric in ('rmse', 'mae') else float(value)

def _splits(X, y, groups, folds, repeats, seed, task='classification', split='auto', gap=0):
    if folds < 2 or repeats < 1 or gap < 0:
        raise ValueError('folds must be >=2, repeats >=1, and gap >=0')
    if split not in ('auto', 'stratified', 'kfold', 'group', 'chronological'):
        raise ValueError('Unknown split policy')
    y = np.asarray(y)
    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(y) or pd.isna(groups).any():
            raise ValueError('Invalid groups')
    if split == 'group' and groups is None: raise ValueError('Group split requires group identifiers')
    if split == 'chronological':
        if repeats != 1: raise ValueError('Chronological validation requires repeats=1')
        if groups is not None:
            raise ValueError('Combined grouped chronological validation is not implemented')
        actual = min(folds, len(y)-1)
        out = [(0, i, tr, va) for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=actual, gap=gap).split(X))]
        if task == 'classification' and any(set(y[tr]) != set(y) or set(y[va]) != set(y) for _, _, tr, va in out):
            raise ValueError('A chronological fold lacks a class; more history or a different explicit protocol is needed')
        return out, actual
    if gap: raise ValueError('A gap is only valid for chronological splits')
    if task == 'classification':
        labels, counts = np.unique(y, return_counts=True)
        if len(labels) < 2: raise ValueError('At least two classes are required')
        if min(counts) < 2: raise ValueError('Each class needs at least two samples for cross-validation')
        available = min(len(np.unique(groups[y == c])) for c in labels) if groups is not None else min(counts)
    else: available = len(np.unique(groups)) if groups is not None else len(y)//2
    actual = min(folds, int(available))
    if actual < 2: raise ValueError('Need at least two independent groups or sufficient samples per class')
    if split == 'stratified' and task != 'classification': raise ValueError('Stratification requires classification')
    if split == 'kfold' and task == 'classification': raise ValueError('Use stratified, group, or chronological classification splits')
    out = []
    for rep in range(repeats):
        if task == 'classification':
            cv = (StratifiedKFold(actual, shuffle=True, random_state=seed+rep) if groups is None else
                  StratifiedGroupKFold(actual, shuffle=True, random_state=seed+rep))
        else:
            cv = (KFold(actual, shuffle=True, random_state=seed+rep) if groups is None else
                  GroupKFold(actual, shuffle=True, random_state=seed+rep))
        for fold, (tr, va) in enumerate(cv.split(X, y, groups)):
            if task == 'classification' and (set(y[tr]) != set(labels) or set(y[va]) != set(labels)):
                raise ValueError('A fold lacks a class; group/class distribution cannot support this protocol')
            if groups is not None and set(groups[tr]) & set(groups[va]): raise AssertionError('Group leakage')
            out.append((rep, fold, tr, va))
    return out, actual

def row_fingerprints(X):
    a = np.array(X, dtype='<f8', order='C', copy=True)
    a[a == 0] = 0.0
    a[np.isnan(a)] = np.nan
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in a]

def _candidate_summary(name, records, fold_metrics, elapsed, metric, task):
    rep_metrics = []
    for rep in sorted({r['repeat'] for r in records}):
        rr = [r for r in records if r['repeat'] == rep]
        rep_metrics.append(_metrics(np.asarray([r['truth'] for r in rr]),
                                    np.asarray([r['prediction'] for r in rr]), task))
    names = CLASSIFICATION_METRICS if task == 'classification' else REGRESSION_METRICS
    means = {m: float(np.mean([r[m] for r in rep_metrics])) for m in names}
    scores = [_utility(d[metric], metric) for d in fold_metrics]
    return {'candidate': name, 'mean_score': _utility(means[metric], metric), 'metric_value': means[metric],
        'fold_std': float(np.std(scores)), 'scores': scores, 'repeat_metrics': rep_metrics,
        'scores_per_metric': {m: [d[m] for d in fold_metrics] for m in names},
        'metrics': means, **{'mean_'+m: v for m,v in means.items()},
        'folds_completed': len(fold_metrics), 'wall_seconds': float(elapsed)}

def _vote(predictions, classes):
    votes = np.stack([np.sum(predictions == c, axis=0) for c in classes], axis=1)
    return classes[np.argmax(votes, axis=1)]

def _selection_stability(rows, ranking, y, metric, task, groups, seed, draws):
    if draws < 1: return {'method': 'disabled'}
    names = [r['candidate'] for r in ranking]
    covered = sorted(set(r['row'] for r in rows))
    lookup = {r:j for j,r in enumerate(covered)}
    utilities = np.zeros((len(names), len(covered)))
    by_name = {n:[] for n in names}
    for r in rows: by_name[r['candidate']].append(r)
    for i,name in enumerate(names):
        n = np.zeros(len(covered))
        for r in by_name[name]:
            j = lookup[r['row']]
            if task == 'classification': value = float(str(r['truth']) == str(r['prediction']))
            else:
                err = float(r['truth']) - float(r['prediction'])
                value = -(abs(err) if metric == 'mae' else err*err)
            utilities[i,j] += value; n[j] += 1
        utilities[i] /= np.maximum(n,1)
    proxy = metric
    if metric == 'f1_macro': proxy = 'accuracy (proxy for f1_macro)'
    if metric == 'r2': proxy = 'negative squared error (proxy for r2)'
    target = np.asarray(y)[covered]; weights = np.ones(len(covered))
    if metric == 'balanced_accuracy':
        for c in np.unique(target): weights[target == c] = 1.0 / np.sum(target == c)
    rng = np.random.default_rng(seed+2197); winners = np.zeros(len(names))
    blocks = None
    if groups is not None:
        g = np.asarray(groups)[covered]; blocks = [np.flatnonzero(g == u) for u in np.unique(g)]
    for _ in range(draws):
        ix = (rng.integers(0,len(covered),len(covered)) if blocks is None else
              np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),len(blocks))]))
        values = np.average(utilities[:,ix],axis=1,weights=weights[ix])
        tied = np.flatnonzero(np.isclose(values,values.max(),atol=1e-12,rtol=0))
        winners[tied] += 1.0/len(tied)
    return {'method':'conditional bootstrap of mean OOF row utility; group blocks when supplied',
        'draws':draws,'metric_or_proxy':proxy,'winner_share':{n:float(w/draws) for n,w in zip(names,winners)},
        'note':'Descriptive sensitivity only. Folds share training rows and models are not refitted. This is not the probability that a model is truly best.'}

def fit_search(X, y, kind='signal_window', metric='auto', groups=None, folds=5, repeats=2,
               seed=42, include_rocket=True, models=None, task='auto', split='auto', gap=0,
               include_ensembles=True, stability_draws=200):
    X = np.asarray(X,dtype=float); y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y) or not X.shape[1] or pd.isna(y).any():
        raise ValueError('Invalid training data: 2D X and aligned one-dimensional target required')
    if kind not in ('signal_window','tabular'): raise ValueError('Input kind must be signal_window or tabular')
    if np.isinf(X).any() or (kind == 'signal_window' and np.isnan(X).any()):
        raise ValueError('Signal input must be finite; tabular input cannot contain infinities')
    task_requested = task
    if task == 'auto': task = infer_task(y)
    if task not in ('classification','regression'): raise ValueError('Unknown task')
    if task == 'regression':
        y = y.astype(float)
        if not np.isfinite(y).all(): raise ValueError('Regression targets must be finite')
    elif type_of_target(y) not in ('binary','multiclass'): raise ValueError('Classification requires discrete labels')
    metric_requested = metric
    if metric == 'auto':
        counts = np.unique(y,return_counts=True)[1]
        metric = ('balanced_accuracy' if counts.max()/counts.min() >= 1.5 else 'accuracy') if task == 'classification' else 'rmse'
    if metric not in (CLASSIFICATION_METRICS if task == 'classification' else REGRESSION_METRICS):
        raise ValueError('Unsupported metric for task: '+metric)
    splits, actual = _splits(X,y,groups,folds,repeats,seed,task=task,split=split,gap=gap)
    custom = models is not None
    models = list(candidates(kind,seed,include_rocket,task,include_ensembles) if models is None else models)
    names = [n for n,_ in models]
    if not names or any(not isinstance(n,str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError('Candidate names must be nonempty and unique; duplicate names can refit the wrong model')
    results, rows, failures, oof = [], [], [], {}
    for name, model in models:
        start = time.perf_counter(); records, fm = [], []
        try:
            cached = (not custom and name in SIGNAL_ENSEMBLES)
            if cached:
                members = SIGNAL_ENSEMBLES[name]
                if not all(m in oof for m in members): raise ValueError('A required fixed ensemble member failed CV')
                predictions = np.asarray([[r['prediction'] for r in oof[m]] for m in members])
                # Match estimator tie-breaking in original label order, including numeric labels.
                pred = _vote(predictions,np.asarray([str(c) for c in np.unique(y)]))
                records = [{**r,'candidate':name,'prediction':str(p)} for r,p in zip(oof[members[0]],pred)]
                for rep,fold,_,_ in splits:
                    rr = [r for r in records if r['repeat'] == rep and r['fold'] == fold]
                    fm.append(_metrics([r['truth'] for r in rr],[r['prediction'] for r in rr],task))
            else:
                for rep,fold,tr,va in splits:
                    fitted = clone(model).fit(X[tr],y[tr]); pred = np.asarray(fitted.predict(X[va]))
                    if pred.shape != y[va].shape: raise ValueError('Prediction shape differs from target')
                    if task == 'regression' and not np.isfinite(pred).all(): raise ValueError('Nonfinite prediction')
                    if task == 'classification' and not set(pred).issubset(set(y)): raise ValueError('Unknown predicted class')
                    fm.append(_metrics(y[va],pred,task))
                    for i,truth,guess in zip(va,y[va],pred):
                        records.append({'candidate':name,'repeat':rep,'fold':fold,'row':int(i),
                            'truth':str(truth) if task == 'classification' else float(truth),
                            'prediction':str(guess) if task == 'classification' else float(guess)})
            summary = _candidate_summary(name,records,fm,time.perf_counter()-start,metric,task)
            if cached: summary.update(ensemble_members=list(SIGNAL_ENSEMBLES[name]),wall_seconds_note='Only aggregation; member CV costs recorded separately')
            results.append(summary); rows.extend(records); oof[name] = records
            print(f"{name}: {metric}={summary['metric_value']:.5f} ({len(fm)} folds)",flush=True)
        except Exception as exc:
            failures.append({'candidate':name,'stage':'cross_validation','folds_completed':len(fm),
                'wall_seconds':time.perf_counter()-start,'error':f'{type(exc).__name__}: {exc}'})
            print(f'{name}: FAILED: {type(exc).__name__}: {exc}',flush=True)
    if not results: raise RuntimeError('All candidates failed: '+str(failures))
    results.sort(key=lambda d:(-d['mean_score'],d['fold_std'],d['candidate']))
    refit_start = time.perf_counter(); final = None
    for result in results:
        try:
            final = clone(dict(models)[result['candidate']]).fit(X,y); winner = result['candidate']; break
        except Exception as exc:
            failures.append({'candidate':result['candidate'],'stage':'final_refit','error':f'{type(exc).__name__}: {exc}'})
    if final is None: raise RuntimeError('Every CV-complete candidate failed the full-training refit')
    refit_seconds = time.perf_counter()-refit_start
    warnings = []
    if actual < folds: warnings.append('Reduced folds because independent training support is limited')
    if task_requested == 'auto': warnings.append('Task inferred from target values; explicitly set task for ambiguous numeric labels')
    if task == 'classification':
        counts = np.unique(y,return_counts=True)[1]
        if min(counts)<10: warnings.append('Class support below 10: model selection is highly uncertain')
        if metric == 'accuracy' and counts.max()/counts.min() >= 1.5:
            warnings.append('Accuracy can hide minority-class failure; inspect balanced accuracy and per-class recall')
        selected_rows = [r for r in rows if r['candidate'] == winner]
        for label in np.unique(y):
            if not any(r['prediction'] == str(label) for r in selected_rows):
                warnings.append('Selected candidate never predicts class '+str(label)+' in out-of-fold data')
    hashes = row_fingerprints(X); duplicates = len(hashes)-len(set(hashes))
    if duplicates: warnings.append(f'{duplicates} repeated feature rows in training; verify whether grouping is needed')
    policy = 'chronological' if split == 'chronological' else ('group' if groups is not None else ('stratified' if task == 'classification' else 'kfold'))
    stability = ({'method':'disabled for temporal data; ordinary row bootstrap assumes independence'} if policy == 'chronological'
                 else _selection_stability(rows,results,y,metric,task,groups,seed,stability_draws))
    report = {'version':'0.12.0','scope':'bounded model search; not proof of global optimality',
        'task':task,'task_requested':task_requested,'kind':kind,'metric':metric,'metric_requested':metric_requested,
        'selected':winner,'selection_criterion':'mean repeat-pooled OOF metric; then fold SD and stable candidate name',
        'score_direction':'higher utility is better; RMSE/MAE utilities are negated',
        'folds_requested':folds,'folds_actual':actual,'repeats':repeats,'seed':seed,'training_rows':len(y),
        'features':X.shape[1],'grouped':groups is not None,'split':policy,'gap':gap,
        'candidate_count_requested':len(models),'candidate_count_completed':len(results),'ranking':results,
        'failed_candidates':failures,'warnings':warnings,'final_refit_seconds':refit_seconds,
        'selection_stability':stability,'duplicate_training_feature_rows':duplicates,
        'split_manifest':[{'repeat':r,'fold':f,'train':tr.tolist(),'validation':va.tolist()} for r,f,tr,va in splits],
        'candidate_specifications':[{'candidate':n,'estimator':repr(m)} for n,m in models],
        'note':'CV ranking is selection-biased; evaluate the frozen winner on untouched data. Repeated folds share observations. Row hashes and supplied groups do not prove independence.'}
    if task == 'classification': report['classes'] = {str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))}
    return final,report,pd.DataFrame(rows)

def read_data(path,target=None,groups=None,expected_features=None):
    path = Path(path)
    if path.suffix.lower() == '.ts':
        active,rows,labels = False,[],[]
        if target or groups: raise ValueError('TS format uses encoded labels and no group IDs')
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line=line.strip()
            if not active:
                if line.lower() == '@data': active=True
                continue
            if not line or line.startswith('#'): continue
            vals,label=line.rsplit(':',1)
            if ':' in vals: raise ValueError('Only fixed-length univariate TS without timestamps is supported')
            rows.append([float(v) for v in vals.split(',')]); labels.append(label.strip())
        if not rows: raise ValueError('No data rows')
        X,y=np.asarray(rows,dtype=float),np.asarray(labels)
        names,g=[f'sample_{i}' for i in range(X.shape[1])],None
    else:
        df=pd.read_csv(path)
        if target is None or target not in df: raise ValueError('Specify an existing --target column')
        if groups and (groups not in df or groups == target): raise ValueError('Group column missing or identical to target')
        reserved={'id','subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id'}
        suspect=[c for c in df.columns if c not in (target,groups) and (c.lower() in reserved or c.lower().endswith('_id')) and df[c].duplicated().any()]
        if suspect: raise ValueError('Repeated identifier columns need explicit --groups or removal: '+', '.join(suspect))
        names=expected_features if expected_features is not None else [c for c in df.columns if c not in (target,groups) and c.lower() not in reserved and not c.lower().endswith('_id')]
        if not names or len(set(names)) != len(names) or target in names or groups in names: raise ValueError('Invalid feature columns')
        X,y=df[names].to_numpy(dtype=float),df[target].to_numpy(); g=df[groups].to_numpy() if groups else None
        if any(df[c].equals(df[target]) for c in names): raise ValueError('Feature duplicates target')
    if expected_features is not None and names != expected_features: raise ValueError('Feature schema differs from training')
    return X,y,g,names

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _wilson(correct,n,z=1.959963984540054):
    p=correct/n; den=1+z*z/n; center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,center-half)),float(min(1,center+half))]

def evaluate(model,X,y,task=None):
    X,y=np.asarray(X,dtype=float),np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y) or pd.isna(y).any():
        raise ValueError('Invalid or missing test labels/features')
    task=task or ('classification' if is_classifier(model) else 'regression')
    pred=np.asarray(model.predict(X))
    if pred.shape != y.shape: raise ValueError('Prediction shape differs from target')
    if task == 'regression':
        y=y.astype(float)
        if not np.isfinite(y).all() or not np.isfinite(pred).all(): raise ValueError('Nonfinite regression target or prediction')
        residual=y-pred
        return {**_metrics(y,pred,task),'task':task,'n':len(y),'mean_residual':float(np.mean(residual)),
            'median_absolute_error':float(np.median(np.abs(residual))),
            'absolute_error_p90':float(np.quantile(np.abs(residual),.9)),
            'max_absolute_error':float(np.max(np.abs(residual))),'warnings':[]},pred
    labels=np.unique(np.concatenate([y,pred,np.asarray(getattr(model,'classes_',[]),dtype=y.dtype)]))
    correct=int(np.sum(y==pred))
    report={**_metrics(y,pred,task),'task':task,'n':len(y),'correct':correct,
        'accuracy_wilson_95':_wilson(correct,len(y)),'labels':[str(x) for x in labels],
        'confusion_matrix':confusion_matrix(y,pred,labels=labels).tolist(),
        'classification_report':classification_report(y,pred,labels=labels,output_dict=True,zero_division=0),
        'warnings':['No predictions for observed class '+str(c) for c in np.unique(y) if not np.any(pred==c)]}
    if hasattr(model,'predict_proba'):
        prob=np.asarray(model.predict_proba(X)); classes=np.asarray(model.classes_)
        if prob.shape == (len(y),len(classes)) and np.isfinite(prob).all() and set(y).issubset(set(classes)):
            report['log_loss']=float(log_loss(y,prob,labels=classes))
            if len(classes)==2:
                truth=(y==classes[1]).astype(float)
                report['brier_score']=float(np.mean((prob[:,1]-truth)**2)); report['positive_class']=str(classes[1])
                if len(np.unique(y))==2: report['roc_auc']=float(roc_auc_score(truth,prob[:,1]))
            elif len(np.unique(y))==len(classes):
                report['roc_auc_ovr_macro']=float(roc_auc_score(y,prob,labels=classes,multi_class='ovr',average='macro'))
            report['probability_note']='Native probabilities; calibration is not externally established'
    elif hasattr(model,'decision_function') and len(labels)==2 and len(np.unique(y))==2:
        try:
            score=np.asarray(model.decision_function(X))
        except AttributeError:
            report['probability_note']='Legacy artifact exposes predictions only; probability metrics are unavailable'
            return report,pred
        if score.ndim==2 and score.shape[1]==2: score=score[:,1]
        if score.ndim==1:
            report['positive_class']=str(model.classes_[1]); report['roc_auc']=float(roc_auc_score(y==model.classes_[1],score))
            report['probability_note']='Uncalibrated decision scores: AUC only, no probability losses'
    return report,pred
