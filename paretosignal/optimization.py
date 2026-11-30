"""Adaptive model-family and hyperparameter search with Optuna.

This module *uses* Optuna for parameter optimization; it does not implement a
homemade optimizer. Every objective fit includes its feature transform and uses
an internal split made exclusively from the training fold. The external
validation and test folds are NEVER visible to the optimizer.

A bounded search space is necessary; it does not predetermine a winning model.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import warnings
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit, KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.naive_bayes import GaussianNB
from .features import FeatureView


REGRESSION_FAMILIES = (
    'ridge','elastic_net','polynomial_ridge','decision_tree',
    'random_forest','extra_trees','hist_gradient_boosting',
    'gradient_boosting','knn','svr','mlp',
)
CLASSIFICATION_FAMILIES = (
    'logistic','gaussian_nb','decision_tree','random_forest','extra_trees',
    'hist_gradient_boosting','gradient_boosting','knn','svc','mlp',
)


def available_families(task, n_rows, n_features):
    """Remove expensive/unfit categories when sample count or width is extreme."""
    families=list(REGRESSION_FAMILIES if task=='regression' else CLASSIFICATION_FAMILIES)
    if n_rows < 25:
        families=[f for f in families if f not in ('mlp','hist_gradient_boosting')]
    if n_rows > 5000:
        families=[f for f in families if f not in ('svr','svc','knn')]
    if n_features > 150:
        families=[f for f in families if f not in ('polynomial_ridge','svr','svc','knn')]
    if (n_features > 12 or n_rows > 6000) and 'polynomial_ridge' in families:
        families.remove('polynomial_ridge')
    return tuple(families)


def _suggest(trial, family, task, seed, n_train, n_features):
    """Choose hyperparameters with explicit, documented, safe search bounds."""
    # Use family-specific names: Optuna requires a fixed distribution per key.
    c=lambda name, values: trial.suggest_categorical(f'{family}__{name}', values)
    f=lambda name, lo, hi: trial.suggest_float(f'{family}__{name}', lo, hi, log=True)
    max_leaf=max(1, min(16, n_train//15))
    depth=None
    leaf=None
    if family in ('decision_tree','random_forest','extra_trees','hist_gradient_boosting'):
        depth=c('max_depth',[3,6,12,None]) if family!='hist_gradient_boosting' else None
        leaf=c('min_samples_leaf',sorted(set([1,2,4,max_leaf])))
    if family=='ridge':
        return Pipeline([('scale',StandardScaler()),('est',Ridge(alpha=f('alpha',1e-4,1e3)))])
    if family=='elastic_net':
        return Pipeline([('scale',StandardScaler()),('est',ElasticNet(alpha=f('alpha',1e-5,1.),l1_ratio=trial.suggest_float(f'{family}__l1_ratio',0.05,1),max_iter=2000,random_state=seed))])
    if family=='polynomial_ridge':
        return Pipeline([('poly',PolynomialFeatures(degree=c('degree',[2,3]),include_bias=False)),
                         ('scale',StandardScaler()),('est',Ridge(alpha=f('alpha',1e-4,1e3)))])
    if family=='logistic':
        return Pipeline([('scale',StandardScaler()),('est',LogisticRegression(C=f('C',.001,100),max_iter=600,random_state=seed))])
    if family=='gaussian_nb':return GaussianNB(var_smoothing=f('var_smoothing',1e-12,1e-6))
    if family=='decision_tree':
        klass=DecisionTreeRegressor if task=='regression' else DecisionTreeClassifier
        return klass(max_depth=depth,min_samples_leaf=leaf,random_state=seed)
    if family in ('random_forest','extra_trees'):
        klass= (RandomForestRegressor if task=='regression' else RandomForestClassifier) if family=='random_forest' else (ExtraTreesRegressor if task=='regression' else ExtraTreesClassifier)
        return klass(n_estimators=c('n_estimators',[40,80,160,320]),max_depth=depth,
                     min_samples_leaf=leaf,max_features=c('max_features',[0.5,0.75,1.0]),n_jobs=1,random_state=seed)
    if family=='hist_gradient_boosting':
        klass=HistGradientBoostingRegressor if task=='regression' else HistGradientBoostingClassifier
        return klass(max_iter=c('max_iter',[50,100,200]),learning_rate=f('learning_rate',0.02,.3),
                     max_leaf_nodes=c('max_leaf_nodes',[7,15,31]),l2_regularization=f('l2_regularization',1e-8,10),
                     min_samples_leaf=leaf,early_stopping=False,random_state=seed)
    if family=='gradient_boosting':
        klass=GradientBoostingRegressor if task=='regression' else GradientBoostingClassifier
        return klass(n_estimators=c('n_estimators',[50,100,200]),max_depth=c('depth',[2,3,5]),
                     learning_rate=f('learning_rate',.02,.3),subsample=c('subsample',[.7,1.0]),random_state=seed)
    if family=='knn':
        klass=KNeighborsRegressor if task=='regression' else KNeighborsClassifier
        return Pipeline([('scale',StandardScaler()),('est',klass(n_neighbors=c('n_neighbors',[1,3,5,9,15]),
                                              weights=c('weights',['uniform','distance']),p=c('p',[1,2]),n_jobs=1))])
    if family in ('svr','svc'):
        klass=SVR if task=='regression' else SVC
        kwargs={'C':f('C',.01,100),'gamma':c('gamma',['scale','auto'])}
        if task=='regression':kwargs['epsilon']=f('epsilon',1e-3,1)
        return Pipeline([('scale',StandardScaler()),('est',klass(**kwargs))])
    if family=='mlp':
        klass=MLPRegressor if task=='regression' else MLPClassifier
        return Pipeline([('scale',StandardScaler()),('est',klass(
            hidden_layer_sizes=tuple(int(v) for v in c('hidden_arch',['16','32','64','32,16','64,32']).split(',')),
            alpha=f('alpha',1e-6,1),learning_rate_init=f('learning_rate_init',.0002,.01),
            max_iter=200,random_state=seed,early_stopping=False))])
    raise ValueError(f'Unknown family: {family}')


def training_validation_indices(Xtr,ytr,task,seed,groups=None,chronological=False,embargo_rows=0):
    n=len(ytr)
    if chronological:
        if groups is not None:
            groups=np.asarray(groups)
            unique=list(dict.fromkeys(groups.tolist()))
            if len(unique)<3: raise ValueError('At least 3 training groups required for chronological group tuning')
            cut=max(1,int(.8*len(unique)))
            return np.flatnonzero(np.isin(groups,unique[:cut])),np.flatnonzero(np.isin(groups,unique[cut:]))
        cut=max(8,int(.8*n))
        if cut>=n:cut=n-1
        end=cut-int(embargo_rows)
        if end<2: raise ValueError('Not enough inner training rows after embargo')
        return np.arange(end),np.arange(cut,n)
    if groups is not None:
        groups=np.asarray(groups)
        if len(np.unique(groups))<3:
            raise ValueError('At least 3 training groups required for group-isolated tuning')
        splitter=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+11)
        return next(splitter.split(Xtr,ytr,groups))
    strat=ytr if task=='classification' else None
    try:
        return train_test_split(np.arange(n),test_size=.25,random_state=seed+11,stratify=strat)
    except ValueError:  # classes too small for stratification
        return train_test_split(np.arange(n),test_size=.25,random_state=seed+11)


def training_cv_splits(X, y, task, seed, groups=None, chronological=False, embargo_rows=0, folds=3):
    """Train-only folds; never relax patient or chronological boundaries."""
    folds=int(folds)
    if folds<2: raise ValueError('At least two inner folds are required')
    n=len(y); indices=np.arange(n)
    if chronological and groups is not None:
        g=np.asarray(groups); unique=list(dict.fromkeys(g.tolist()))
        runs=g[np.r_[True,g[1:]!=g[:-1]]]
        if len(runs)!=len(unique): raise ValueError('Chronological groups must occupy contiguous blocks')
        if len(unique)<folds+1: raise ValueError('Not enough ordered groups for requested CV folds')
        if embargo_rows: raise ValueError('Chronological grouped folds do not support row embargo')
        splitter=TimeSeriesSplit(n_splits=folds)
        splits=[(np.flatnonzero(np.isin(g,[unique[i] for i in a])),
                 np.flatnonzero(np.isin(g,[unique[i] for i in b]))) for a,b in splitter.split(unique)]
    elif chronological:
        splits=list(TimeSeriesSplit(n_splits=folds,gap=int(embargo_rows)).split(indices))
    elif groups is not None:
        g=np.asarray(groups)
        if len(np.unique(g))<folds: raise ValueError('Not enough independent groups for requested CV folds')
        splitter=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed) if task=='classification' else GroupKFold(n_splits=folds)
        splits=list(splitter.split(X,y,g))
    else:
        splitter=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed) if task=='classification' else KFold(n_splits=folds,shuffle=True,random_state=seed)
        splits=list(splitter.split(X,y))
    if task=='classification':
        classes=set(np.asarray(y).tolist())
        for i,(a,b) in enumerate(splits):
            if set(np.asarray(y)[a].tolist())!=classes or set(np.asarray(y)[b].tolist())!=classes:
                raise ValueError(f'Inner fold {i+1} lacks a class; collect more independent groups or reduce folds')
    return splits


@dataclass
class SearchOutcome:
    finalists: list
    trials: list
    elapsed_s: float
    score: str
    suggested_families: tuple


def run_adaptive_search(*, Xtr,ytr,view,task,seed,score_function,
                        max_seconds=45,n_trials=35,top_k=5,
                        groups=None,chronological=False,embargo_rows=0,inner_folds=3,positive_label=None,requirements=None,impute_missing=False):
    try:import optuna
    except ImportError as exc:
        raise ImportError('Adaptive search requires Optuna. Install: pip install optuna>=4') from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_rows,n_features=Xtr.shape
    families=available_families(task,n_rows,n_features)
    if not families:raise ValueError('No compatible search families')
    splits=training_cv_splits(Xtr,ytr,task,seed,groups,chronological,embargo_rows,inner_folds)
    min_training_rows=min(len(a) for a,b in splits)
    # This is *inside* the outer training partition. Feature transforms fit only on it.
    study=optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=min(10,n_trials)))
    trials=[];start=perf_counter()
    # Mandatory initial exploration: every admissible family gets a chance if the
    # budget allows it. No specific parameter values are hard-coded as winners.
    for family in families:
        study.enqueue_trial({'family':family})

    def objective(trial):
        family=trial.suggest_categorical('family',families)
        try:
            model=_suggest(trial,family,task,seed+trial.number,min_training_rows,n_features)
            pca_mode=trial.suggest_categorical('pca_mode',['none','variance_90','variance_99'])
            prep='passthrough' if pca_mode=='none' else Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=.90 if pca_mode=='variance_90' else .99,svd_solver='full'))])
            pipe=Pipeline([('features',FeatureView(view,impute_missing=impute_missing)),('reduce',prep),('model',model)])
            from sklearn.base import clone
            t=perf_counter(); fold_errors=[]; fold_predictions=[]; score_parts=[]; score_mode=None
            from .threshold import positive_scores,choose_threshold
            for it,iv in splits:
                fitted=clone(pipe).fit(Xtr[it],ytr[it])
                fold_predictions.append(fitted.predict(Xtr[iv]))
                if task=='classification' and positive_label is not None:
                    scores,mode=positive_scores(fitted,Xtr[iv],positive_label,score_mode)
                    score_mode=mode;score_parts.append(scores)
            threshold_info=None
            if score_parts:
                y_oof=np.concatenate([ytr[iv] for _,iv in splits]);score_oof=np.concatenate(score_parts)
                threshold_info=choose_threshold(y_oof,score_oof,positive_label,score_mode,score_function,requirements or {})
                threshold_info['positive_label']=str(positive_label)
                trial.set_user_attr('threshold',threshold_info)
                negative=np.unique(ytr)[np.unique(ytr)!=positive_label][0]
                fold_predictions=[np.where(scores>=threshold_info['threshold'],positive_label,negative) for scores in score_parts]
            for (_,iv),pred in zip(splits,fold_predictions):
                err=float(score_function(ytr[iv],pred)[0])
                if not np.isfinite(err): raise ValueError('Nonfinite fold metric')
                fold_errors.append(err)
            fit_s=perf_counter()-t
            err=float(np.mean(fold_errors))
            penalty=threshold_info['constraint_shortfall'] if threshold_info else 0.
            trials.append({'trial':trial.number,'family':family,'view':view,'internal_validation_error':err,
                           'fold_errors':str(fold_errors),'fold_error_std':float(np.std(fold_errors)),
                           'fold_count':len(splits),'threshold':str(threshold_info) if threshold_info else '',
                           'constraint_shortfall':penalty,'optimizer_objective':err+penalty,'fit_s':fit_s,'state':'COMPLETE','params':str(trial.params)})
            return err+penalty
        except Exception as exc:
            trials.append({'trial':trial.number,'family':family,'view':view,
                           'internal_validation_error':float('nan'),'fit_s':float('nan'),
                           'state':'FAILED','reason':str(exc),'params':str(trial.params)})
            raise

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=UserWarning,module='sklearn')
        warnings.filterwarnings('ignore',category=RuntimeWarning)
        study.optimize(objective,n_trials=int(n_trials),timeout=float(max_seconds),n_jobs=1,
                       catch=(Exception,),show_progress_bar=False)
    # External validation has not been accessed. Select one best tuning trial per
    # family, then refit the top family representatives on full training data.
    completed=[t for t in study.trials if t.value is not None and np.isfinite(t.value)]
    best_per_family={}
    for trial in completed:
        family=trial.params['family']
        if family not in best_per_family or trial.value<best_per_family[family].value:
            best_per_family[family]=trial
    ranked=sorted(best_per_family.values(),key=lambda t:t.value)
    # Preserve variety: keep top performers, then take one representative from
    # any family not already selected if there's room.
    finalists=[]
    for trial in ranked[:max(1,int(top_k))]:
        family=trial.params['family']
        frozen=optuna.trial.FixedTrial(trial.params)
        model=_suggest(frozen,family,task,seed+trial.number,min_training_rows,n_features)
        pca_mode=trial.params['pca_mode']
        prep='passthrough' if pca_mode=='none' else Pipeline([('scale',StandardScaler()),('pca',PCA(n_components=.90 if pca_mode=='variance_90' else .99,svd_solver='full'))])
        threshold_info=trial.user_attrs.get('threshold')
        if threshold_info:
            from .threshold import ThresholdClassifier
            model=ThresholdClassifier(model,threshold_info['threshold'],positive_label,threshold_info['mode'])
        model=Pipeline([('reduce',prep),('estimator',model)])
        finalists.append((family,model,trial.number,float(trial.value),dict(trial.params) | ({'threshold':threshold_info} if threshold_info else {})))
    return SearchOutcome(finalists,trials,perf_counter()-start,'mean inner-fold prediction error',families)
