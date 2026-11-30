"""Nested, family-balanced selection for CeSR v0.13.

The three selection procedures are evaluated in an outer CV. Family choice,
calibration and ensemble weights are learned exclusively inside each outer
training partition. Outer scores then choose a procedure, so they remain
selection data, not an unbiased final performance claim. A separate test is
required. No dataset identifiers, publication scores or test files enter here.
"""
from __future__ import annotations

import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .blind_search import (CLASSIFICATION_METRICS, REGRESSION_METRICS,
    _splits, _metrics, _utility, _candidate_summary, infer_task, row_fingerprints,
    read_data, evaluate, digest)

POLICIES = ('family_weighted', 'family_stacked', 'single_selected')


def candidates(kind='signal_window', seed=42, include_rocket=True,
               task='classification', iid=True):
    if kind == 'signal_window':
        if task == 'classification':
            from .strong_classification import classification_candidates
            roster = classification_candidates(seed=seed, iid=iid)
        else:
            from .strong_regression import regression_candidates
            roster = regression_candidates(seed=seed, ridge_cv=iid)
    else:
        from .blind_models import candidates as old_candidates
        roster = old_candidates(kind, seed=seed, include_rocket=include_rocket, task=task)
    if not include_rocket:
        roster = [(n, m) for n, m in roster if 'rocket' not in n.lower()]
    return list(roster)


def family_name(name):
    """One representative per modeling family avoids duplicate-variant voting."""
    s = name.lower()
    if 'dummy' in s or 'baseline' in s: return 'baseline'
    if 'rocket' in s or 'hydra' in s: return 'random_convolution'
    if 'weasel' in s or 'dictionary' in s or 'boss' in s: return 'dictionary'
    if 'rdst' in s or 'shapelet' in s or 'stc' in s: return 'shapelet'
    if 'drcif' in s or 'interval' in s or 'rstsf' in s: return 'interval'
    if 'rotation' in s: return 'rotation_forest'
    if 'svm' in s or 'svr' in s:
        return 'global_kernel'
    if 'logistic' in s or 'ridge' in s or 'elastic' in s or 'huber' in s:
        return 'linear'
    if 'trees' in s or 'forest' in s or 'boost' in s: return 'tree_ensemble'
    if 'dtw' in s or 'euclidean' in s or 'knn' in s or 'neighbor' in s:
        return 'distance'
    return s


def _evidence(model, X, classes):
    """Uncalibrated evidence only; the caller learns a labeled OOF calibrator."""
    actual = np.asarray(getattr(model, 'classes_', classes))
    if set(actual) != set(classes):
        raise ValueError('Candidate fit lacks a required class')
    order = [list(actual).index(c) for c in classes]
    if hasattr(model, 'decision_function'):
        try:
            a = np.asarray(model.decision_function(X), dtype=float)
            if a.ndim == 1 and len(actual) == 2: a = np.column_stack([-a, a])
            if a.shape == (len(X), len(actual)):
                if not np.isfinite(a).all(): raise ValueError('Nonfinite margins')
                return a[:, order], 'decision_margin'
        except (AttributeError, NotImplementedError):
            pass
    if hasattr(model, 'predict_proba'):
        p = np.asarray(model.predict_proba(X), dtype=float)
        if p.shape != (len(X), len(actual)) or not np.isfinite(p).all():
            raise ValueError('Malformed native probabilities')
        if (p < -1e-10).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise ValueError('Invalid native probabilities')
        return np.log(np.clip(p[:, order], 1e-7, 1)), 'log_native_probability'
    pred = np.asarray(model.predict(X))
    if not set(pred).issubset(set(classes)): raise ValueError('Unknown predicted class')
    return (pred[:, None] == classes[None, :]).astype(float), 'hard_label_indicator'


def _fit_calibrator(evidence, y, metric):
    # This supervised fit is confined to inner OOF rows. No arbitrary softmax
    # of raw margins is exposed as a probability estimate.
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, max_iter=2000, class_weight=None if metric == 'accuracy' else 'balanced',
        random_state=42)).fit(evidence, y)


def _calibrated(calibrator, evidence, classes):
    p = np.asarray(calibrator.predict_proba(evidence), dtype=float)
    order = [list(calibrator.classes_).index(c) for c in classes]
    return p[:, order]


def _fit_state(y, predictions, evidence, names, classes, task, metric, families):
    """Learn all procedure states from one training-only OOF matrix."""
    scores = {n: _utility(_metrics(y, predictions[n], task)[metric], metric) for n in names}
    ordered = sorted(names, key=lambda n: (-scores[n], n))
    representative = {}
    for n in ordered: representative.setdefault(families[n], n)
    baseline = representative.get('baseline')
    # Baseline remains a valid standalone selection. It does not automatically
    # gain an equal ensemble vote once a better non-baseline family exists.
    members = [n for f, n in representative.items() if f != 'baseline']
    if baseline is not None:
        members = [n for n in members if scores[n] >= scores[baseline] - 1e-12]
    if not members: members = [ordered[0]]
    if task == 'classification':
        quality = np.array([max(1e-6, scores[n]) ** 4 for n in members])
    else:
        loss = np.array([_metrics(y, predictions[n], task)['rmse'] for n in members])
        floor = max(float(np.std(y))*1e-6, 1e-12)
        quality = 1 / np.maximum(loss, floor) ** 2
    prior = quality / quality.sum()
    shrinkage = min(0.5, np.sqrt(len(members) / max(len(y), 1)))
    prior = (1-shrinkage)*prior + shrinkage/len(members)
    calibrators = {}
    if task == 'classification':
        for n in members: calibrators[n] = _fit_calibrator(evidence[n], y, metric)
        cube = np.stack([_calibrated(calibrators[n], evidence[n], classes) for n in members], axis=1)
        target = (np.asarray(y)[:, None] == classes[None, :]).astype(float)
        sw = np.ones(len(y))
        if metric != 'accuracy':
            for c in classes: sw[np.asarray(y) == c] = 1 / np.sum(np.asarray(y) == c)
        sw /= sw.sum()
        def objective(w):
            error = np.einsum('nmk,m->nk', cube, w) - target
            value = np.sum(sw[:, None] * error**2)
            gradient = 2*np.einsum('nmk,nk,n->m', cube, error, sw)
            return value + 0.05*np.sum((w-prior)**2), gradient + 0.1*(w-prior)
    else:
        matrix = np.column_stack([predictions[n] for n in members])
        scale = max(float(np.std(y)), 1e-12)
        matrix = (matrix-np.mean(y))/scale
        target = (np.asarray(y)-np.mean(y))/scale
        def objective(w):
            error = matrix @ w-target
            if metric == 'mae':
                smooth = np.sqrt(error**2+1e-8)
                value = smooth.mean(); gradient = matrix.T@(error/smooth)/len(y)
            else:
                value = np.mean(error**2); gradient = 2*matrix.T@error/len(y)
            return value + 0.05*np.sum((w-prior)**2), gradient + 0.1*(w-prior)
    result = minimize(lambda w: objective(w)[0], prior, jac=lambda w: objective(w)[1],
        method='SLSQP', bounds=[(0.0, 1.0)]*len(members),
        constraints=[{'type':'eq','fun':lambda w: np.sum(w)-1,'jac':lambda w: np.ones(len(w))}],
        options={'maxiter':300, 'ftol':1e-10})
    learned = np.clip(result.x, 0, 1) if result.success else prior.copy()
    learned /= learned.sum()
    return {'single_selected': ordered[0], 'members': members, 'prior': prior,
        'learned': learned, 'calibrators': calibrators, 'classes': classes,
        'scores': scores, 'shrinkage': float(shrinkage),
        'optimizer_success': bool(result.success), 'optimizer_message': str(result.message)}


def _state_predictions(state, policy, predictions, evidence, task):
    if policy == 'single_selected': return predictions[state['single_selected']]
    weights = state['prior'] if policy == 'family_weighted' else state['learned']
    if task == 'regression':
        return np.column_stack([predictions[n] for n in state['members']]) @ weights
    p = sum(w*_calibrated(state['calibrators'][n], evidence[n], state['classes'])
            for n, w in zip(state['members'], weights))
    return state['classes'][np.argmax(p, axis=1)]


def _state_report(state, families):
    return {'single_selected': state['single_selected'],
        'members': [{'candidate':n, 'family':families[n], 'weighted':float(w), 'stacked':float(v)}
                    for n,w,v in zip(state['members'],state['prior'],state['learned'])],
        'prior_uniform_shrinkage': state['shrinkage'],
        'stack_optimizer_success': state['optimizer_success'],
        'stack_optimizer_message': state['optimizer_message']}


class CalibratedFamilyClassifier(ClassifierMixin, BaseEstimator):
    """Fitted base models plus supervised training-OOF calibration and weights."""
    def __init__(self, estimators, weights, calibrators, classes):
        self.estimators = estimators; self.weights = weights
        self.calibrators = calibrators; self.classes = classes

    def fit(self, X, y):
        raise RuntimeError('Use fit_search; ensemble weights require nested training-only construction')

    def predict_proba(self, X):
        check_is_fitted(self, 'estimators_')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_: raise ValueError('Feature schema differs')
        p = sum(w*_calibrated(self.calibrators_[n], _evidence(m, X, self.classes_)[0], self.classes_)
                for (n,m),w in zip(self.estimators_,self.weights_))
        return p/p.sum(axis=1,keepdims=True)

    def predict(self, X): return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class FamilyRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimators, weights):
        self.estimators = estimators; self.weights = weights

    def fit(self, X, y):
        raise RuntimeError('Use fit_search; ensemble weights require nested training-only construction')

    def predict(self, X):
        check_is_fitted(self, 'estimators_')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_: raise ValueError('Feature schema differs')
        return np.column_stack([m.predict(X) for _,m in self.estimators_]) @ self.weights_


def fit_search(X, y, kind='signal_window', metric='auto', groups=None, folds=5,
               repeats=1, seed=42, include_rocket=True, models=None, task='auto',
               split='auto', gap=0, inner_folds=3, family_map=None, **unused):
    started = time.perf_counter()
    X = np.asarray(X, dtype=float); y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(y) != len(X) or not len(y) or not X.shape[1] or pd.isna(y).any():
        raise ValueError('Need a nonempty numeric feature matrix and aligned one-dimensional labels')
    if kind not in ('signal_window', 'tabular'): raise ValueError('Unsupported input kind')
    if np.isinf(X).any() or (kind == 'signal_window' and np.isnan(X).any()):
        raise ValueError('Signal windows must be finite; tables cannot contain infinities')
    requested_task = task
    if task == 'auto': task = infer_task(y)
    if task not in ('classification','regression'): raise ValueError('Unsupported task')
    if task == 'regression':
        y = y.astype(float)
        if not np.isfinite(y).all(): raise ValueError('Targets must be finite')
    classes = np.unique(y) if task == 'classification' else None
    if groups is not None: groups = np.asarray(groups)
    requested_metric = metric
    if metric == 'auto':
        counts = np.unique(y, return_counts=True)[1]
        metric = ('balanced_accuracy' if counts.max()/counts.min() >= 1.5 else 'accuracy') if task == 'classification' else 'rmse'
    if metric not in (CLASSIFICATION_METRICS if task=='classification' else REGRESSION_METRICS):
        raise ValueError('Metric does not match task')
    outer, actual = _splits(X,y,groups,folds,repeats,seed,task,split,gap)
    roster = list(models if models is not None else candidates(kind,seed,include_rocket,task,
        iid=groups is None and split != 'chronological'))
    names = [n for n,_ in roster]
    if not names or len(names)!=len(set(names)) or any(not isinstance(n,str) or not n for n in names) or set(names)&set(POLICIES):
        raise ValueError('Candidate names must be unique nonempty strings')
    if family_map is None and models is None and kind=='signal_window' and task=='classification':
        from .strong_classification import classification_family_map
        family_map=classification_family_map()
    families = {n:(family_map or {}).get(n,family_name(n)) for n in names}
    failed, blocked, caches, records = [], set(), [], []
    fit_count = 0
    for rep, fold, tr, va in outer:
        print(f'Outer repeat {rep+1}, fold {fold+1}/{actual}: {len(tr)} train, {len(va)} validation',flush=True)
        inside, _ = _splits(X[tr],y[tr],None if groups is None else groups[tr],
            inner_folds,1,seed+1009*(rep+1)+37*fold,task,split,gap)
        covered = np.array(sorted({int(i) for _,_,_,iv in inside for i in iv}))
        cache = {'repeat':rep,'fold':fold,'train':tr,'validation':va,'covered':covered,
            'inner_predictions':{},'inner_evidence':{},'outer_predictions':{},'outer_evidence':{},
            'inner_manifest':[{'train':tr[it].tolist(),'validation':tr[iv].tolist()} for _,_,it,iv in inside]}
        for name, estimator in roster:
            if name in blocked: continue
            begin = time.perf_counter()
            try:
                ip = np.empty(len(tr), dtype=y.dtype if task=='classification' else float)
                ie = np.zeros((len(tr),len(classes))) if task=='classification' else None
                for _,_,it,iv in inside:
                    fit_count += 1
                    fitted = clone(estimator).fit(X[tr[it]],y[tr[it]])
                    pred = np.asarray(fitted.predict(X[tr[iv]]))
                    if pred.shape != y[tr[iv]].shape: raise ValueError('Malformed prediction shape')
                    if task=='regression' and not np.isfinite(pred).all(): raise ValueError('Nonfinite predictions')
                    if task=='classification' and not set(pred).issubset(set(classes)): raise ValueError('Unknown predicted class')
                    ip[iv] = pred
                    if task=='classification': ie[iv] = _evidence(fitted,X[tr[iv]],classes)[0]
                fit_count += 1
                fitted = clone(estimator).fit(X[tr],y[tr])
                op = np.asarray(fitted.predict(X[va]))
                if op.shape != y[va].shape: raise ValueError('Malformed outer prediction shape')
                if task=='regression' and not np.isfinite(op).all(): raise ValueError('Nonfinite predictions')
                if task=='classification' and not set(op).issubset(set(classes)): raise ValueError('Unknown predicted class')
                cache['inner_predictions'][name] = ip[covered]
                cache['outer_predictions'][name] = op
                if task=='classification':
                    cache['inner_evidence'][name] = ie[covered]
                    cache['outer_evidence'][name] = _evidence(fitted,X[va],classes)[0]
                for row,t,p in zip(va,y[va],op): records.append({'candidate':name,'repeat':rep,'fold':fold,
                    'row':int(row),'truth':str(t) if task=='classification' else float(t),
                    'prediction':str(p) if task=='classification' else float(p),'level':'base_outer'})
                print(f'  {name}: outer {metric}={_metrics(y[va],op,task)[metric]:.5g}; {time.perf_counter()-begin:.1f}s',flush=True)
            except Exception as exc:
                blocked.add(name)
                failed.append({'candidate':name,'stage':'nested_cv','repeat':rep,'fold':fold,
                    'error':f'{type(exc).__name__}: {exc}'})
                print(f'  {name}: EXCLUDED after {type(exc).__name__}: {exc}',flush=True)
        caches.append(cache)
    names = [n for n in names if n not in blocked]
    if not names: raise RuntimeError('All candidates failed nested validation: '+str(failed))
    records = [r for r in records if r['candidate'] in names]
    outer_states = []
    for c in caches:
        train_y = y[c['train'][c['covered']]]
        state = _fit_state(train_y,c['inner_predictions'],c['inner_evidence'],names,classes,task,metric,families)
        outer_states.append({'repeat':c['repeat'],'fold':c['fold'],
            'training_global_rows':c['train'][c['covered']].tolist(),**_state_report(state,families)})
        for policy in POLICIES:
            pred = _state_predictions(state,policy,c['outer_predictions'],c['outer_evidence'],task)
            for row,t,p in zip(c['validation'],y[c['validation']],pred):
                records.append({'candidate':policy,'repeat':c['repeat'],'fold':c['fold'],
                    'row':int(row),'truth':str(t) if task=='classification' else float(t),
                    'prediction':str(p) if task=='classification' else float(p),'level':'procedure_outer'})
    ranking=[]; base_ranking=[]
    for n in names+list(POLICIES):
        rr=[r for r in records if r['candidate']==n]
        fm=[]
        for rep,fold,_,_ in outer:
            fold_rows=[r for r in rr if r['repeat']==rep and r['fold']==fold]
            fm.append(_metrics(np.array([r['truth'] for r in fold_rows]),
                               np.array([r['prediction'] for r in fold_rows]),task))
        entry=_candidate_summary(n,rr,fm,0.0,metric,task)
        entry['level']='procedure_outer' if n in POLICIES else 'base_outer'
        (ranking if n in POLICIES else base_ranking).append(entry)
    ranking.sort(key=lambda r:(-r['mean_score'],POLICIES.index(r['candidate'])))
    base_ranking.sort(key=lambda r:(-r['mean_score'],r['candidate']))
    policy=ranking[0]['candidate']
    # Final procedure parameters use all available base-model outer OOF rows.
    covered=np.array(sorted({int(i) for _,_,_,va in outer for i in va}))
    full_pred={}; full_evidence={}
    for n in names:
        if task=='classification':
            counts=np.zeros((len(y),len(classes))); ev=np.zeros_like(counts); seen=np.zeros(len(y))
            for c in caches:
                ix=c['validation']; counts[ix]+=(c['outer_predictions'][n][:,None]==classes[None,:])
                ev[ix]+=c['outer_evidence'][n]; seen[ix]+=1
            full_pred[n]=classes[np.argmax(counts[covered],axis=1)]
            full_evidence[n]=ev[covered]/seen[covered,None]
        else:
            pred=np.zeros(len(y)); seen=np.zeros(len(y))
            for c in caches: pred[c['validation']]+=c['outer_predictions'][n]; seen[c['validation']]+=1
            full_pred[n]=pred[covered]/seen[covered]
    final_state=_fit_state(y[covered],full_pred,full_evidence,names,classes,task,metric,families)
    final_members=[final_state['single_selected']] if policy=='single_selected' else final_state['members']
    chosen_weights=None if policy=='single_selected' else (final_state['prior'] if policy=='family_weighted' else final_state['learned'])
    if chosen_weights is not None:
        active=[i for i,w in enumerate(chosen_weights) if w>1e-10]
        final_members=[final_members[i] for i in active]
        chosen_weights=np.asarray(chosen_weights)[active];chosen_weights/=chosen_weights.sum()
    fitted_members=[]; refit_begin=time.perf_counter()
    for n in final_members:
        fit_count+=1
        # A failed mandatory final member aborts rather than quietly changing
        # the procedure that outer validation evaluated.
        fitted_members.append((n,clone(dict(roster)[n]).fit(X,y)))
    if policy=='single_selected':
        final=fitted_members[0][1];selected=final_members[0]
    elif task=='classification':
        final=CalibratedFamilyClassifier(fitted_members,chosen_weights,
            final_state['calibrators'],classes)
        final.estimators_=fitted_members;final.weights_=chosen_weights
        final.calibrators_=final_state['calibrators'];final.classes_=classes
        final.n_features_in_=X.shape[1];selected=policy
    else:
        final=FamilyRegressor(fitted_members,chosen_weights)
        final.estimators_=fitted_members;final.weights_=chosen_weights
        final.n_features_in_=X.shape[1];selected=policy
    messages=['Procedure choice uses outer CV and is still selection-biased; an independent test is required.',
        'Nested CV estimates procedures trained on smaller subsets; it cannot guarantee the best future method.']
    if models is None and kind=='signal_window' and task=='classification' and (groups is not None or split=='chronological'):
        messages.append('Convolution, WEASEL2 and RDST candidates with exchangeable-row internal ridge CV are excluded for grouped/chronological validation; the remaining fixed-configuration families are evaluated with the supplied splits.')
    if requested_task=='auto':messages.append('Task inference is heuristic; use an explicit task for ambiguous labels.')
    if task=='classification' and min(np.unique(y,return_counts=True)[1])<10:
        messages.append('At least one class has fewer than 10 training examples; ranking uncertainty is substantial.')
    split_policy='chronological' if split=='chronological' else ('group' if groups is not None else ('stratified' if task=='classification' else 'kfold'))
    report={'version':'0.13.0','engine':'nested_family','task':task,'task_requested':requested_task,
        'kind':kind,'metric':metric,'metric_requested':requested_metric,'selected':selected,
        'selected_policy':policy,'selection_criterion':'Best repeat-pooled outer-CV procedure score; fixed family-weighted, family-stacked, single tie order',
        'scope':'Training-only nested procedure selection; no guarantee of a published or global optimum',
        'folds_requested':folds,'folds_actual':actual,'inner_folds_requested':inner_folds,
        'repeats':repeats,'seed':seed,'training_rows':len(y),'features':X.shape[1],
        'grouped':groups is not None,'split':split_policy,'gap':gap,
        'candidate_count_requested':len(roster),'candidate_count_completed':len(names),
        'procedure_count':len(POLICIES),'ranking':ranking,'base_ranking':base_ranking,
        'failed_candidates':failed,'warnings':messages,'candidate_fit_calls':fit_count,
        'final_refit_seconds':time.perf_counter()-refit_begin,'total_wall_seconds':time.perf_counter()-started,
        'final_policy_state':_state_report(final_state,families),'final_members':final_members,
        'outer_policy_states':outer_states,
        'duplicate_training_feature_rows':len(y)-len(set(row_fingerprints(X))),
        'split_manifest':[{'repeat':c['repeat'],'fold':c['fold'],'train':c['train'].tolist(),
            'validation':c['validation'].tolist(),'inner':c['inner_manifest']} for c in caches],
        'candidate_specifications':[{'candidate':n,'family':families[n],'estimator':repr(m)} for n,m in roster],
        'calibration':'Supervised logistic calibration learned only from training-OOF evidence; no external calibration guarantee. Balanced objectives use class-weighted calibration.',
        'note':'No test labels, dataset names, published scores, or best-test seeds enter the selector.'}
    if task=='classification':report['classes']={str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))}
    return final,report,pd.DataFrame(records)
