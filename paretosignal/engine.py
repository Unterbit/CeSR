"""Shared validation for sklearn, FLAML AutoML, and PySR symbolic candidates.

Selection uses validation only; test set is evaluated once after selection.
Runtime includes the feature transform and model prediction (batch throughput).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
from io import BytesIO
import json
import warnings
import importlib.util
import numpy as np
import pandas as pd
import sympy as sp
from joblib import dump
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, balanced_accuracy_score, f1_score
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier, RandomForestRegressor, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder
from .features import FeatureView

@dataclass
class Settings:
    task: str='regression'
    backend_names: tuple=('adaptive','flaml','pysr')
    views: tuple=('auto',)
    seed: int=42
    validation_fraction: float=.2
    test_fraction: float=.2
    flaml_seconds: int=20
    pysr_iterations: int=45
    pysr_seed_count: int=1
    pysr_maxsize: int=22
    pysr_operator_preset: str="general"
    pysr_timeout_seconds: int=120
    max_pysr_features: int=8
    max_latency_ms: float|None=None
    max_model_kb: float|None=None
    error_tolerance: float=.05  # relative to best val error; classification is 1-balanced-accuracy
    strict_backends: bool=False
    pysr_selection: str='external'  # external validation or native best
    adaptive_seconds: float=45.0  # total per representation (soft timeout between fits)
    adaptive_trials: int=35
    adaptive_top_k: int=5
    inner_folds: int=3
    classification_metric: str="balanced_accuracy"
    positive_label: object=None
    input_kind: str='auto'   # auto, tabular, signal_window
    max_auto_views: int=7
    impute_missing: bool=False


@dataclass
class Candidate:
    label: str
    backend: str
    view: str
    estimator: object
    val_error: float
    val_secondary: float
    latency_ms: float
    serialized_kb: float
    complexity_proxy: float
    train_s: float
    notes: str=''
    equation: str|None=None

class LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
    """Keep target encoding inside a portable estimator, fitted on train only.

    Avoids sklearn MLP early-stopping's numeric-label assumption while returning
    original labels at the deployment boundary.
    """
    def __init__(self, estimator):
        self.estimator=estimator

    def fit(self, X, y):
        self.label_encoder_=LabelEncoder().fit(y)
        self.classes_=self.label_encoder_.classes_
        self.estimator_=clone(self.estimator).fit(X,self.label_encoder_.transform(y))
        self.n_features_in_=self.estimator_.n_features_in_
        return self

    def predict(self, X):
        return self.label_encoder_.inverse_transform(self.estimator_.predict(X).astype(int))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def expression_risk_notes(expr):
    """Conservative structural warnings, not a proof of numerical instability."""
    notes=[]
    for part in sp.preorder_traversal(expr):
        if isinstance(part,sp.Pow) and part.exp.is_negative and part.base.free_symbols:
            notes.append('Variable-dependent denominator may approach zero, causing a pole or numerical instability.')
        if part.func==sp.exp and part.free_symbols:
            notes.append('Exponential may overflow or change rapidly outside the training range.')
        if part.func==sp.log and part.free_symbols:
            notes.append('Logarithm may be undefined outside its valid input domain.')
    return list(dict.fromkeys(notes))

class SympyEquation(BaseEstimator):
    """A small standalone NumPy predictor exported FROM a PySR-discovered expression.

    This does not implement symbolic search. It avoids shipping Julia search
    history with each discovered candidate and makes size/latency meaningful.
    """
    def __init__(self,expression,n_features):
        self.expression=sp.sympify(expression)
        self.n_features=int(n_features)
        self._fn=None

    def fit(self,X,y=None):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features:
            raise ValueError('Symbolic model input dimensionality mismatch')
        self.n_features_in_=self.n_features
        return self

    def __sklearn_is_fitted__(self):
        # PySR already discovered and fitted the expression; no separate .fit is necessary.
        return True

    def predict(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features:
            raise ValueError('Feature count mismatch')
        if self._fn is None:
            variables=sp.symbols(f'x0:{self.n_features}')
            self._fn=sp.lambdify(variables,self.expression,modules='numpy')
        result=np.asarray(self._fn(*[X[:,i] for i in range(self.n_features)]),dtype=float)
        if result.ndim==0:
            return np.full(len(X),float(result))
        return result.reshape(-1)

    def __getstate__(self):
        state=self.__dict__.copy();state['_fn']=None
        return state

class SearchEngine:
    def __init__(self,settings:Settings):
        if settings.task not in ('regression','classification'):
            raise ValueError('Supported tasks: regression, classification')
        self.s=settings
        self.candidates=[]
        self.errors=[]

    def _split(self,X,y,groups=None):
        n=len(y); s=self.s
        if groups is not None:
            groups=np.asarray(groups)
            if len(groups)!=n: raise ValueError('Group length mismatch')
            # Random grouped splits can accidentally omit a class. Try a bounded,
            # deterministic sequence of splits based ONLY on class presence, not
            # candidate predictions or test metrics. Never split one group.
            expected=set(np.asarray(y).tolist()) if s.task=='classification' else None
            attempts=64 if expected is not None else 1
            for attempt in range(attempts):
                try:
                    gss=GroupShuffleSplit(n_splits=1,test_size=s.test_fraction,random_state=s.seed+2*attempt)
                    trval,te=next(gss.split(X,y,groups))
                    gss2=GroupShuffleSplit(n_splits=1,test_size=s.validation_fraction/(1-s.test_fraction),random_state=s.seed+2*attempt+1)
                    a,b=next(gss2.split(X[trval],y[trval],groups[trval]))
                    tr,va=trval[a],trval[b]
                except ValueError as exc:
                    raise ValueError('Not enough independent groups for train/validation/test splits') from exc
                if expected is not None and any(set(y[idx].tolist())!=expected for idx in (tr,va,te)):
                    continue
                assert not (set(groups[tr])&set(groups[va]) or set(groups[tr])&set(groups[te]) or set(groups[va])&set(groups[te]))
                self.group_split_attempts_=attempt+1
                return tr,va,te
            raise ValueError('Could not form group-isolated train/validation/test splits containing every class; collect more independent subjects or change the split design')
        else:
            ids=np.arange(n)
            strat=y if s.task=='classification' else None
            trval,te=train_test_split(ids,test_size=s.test_fraction,random_state=s.seed,stratify=strat)
            strat2=y[trval] if s.task=='classification' else None
            tr,va=train_test_split(trval,test_size=s.validation_fraction/(1-s.test_fraction),
                                  random_state=s.seed+1,stratify=strat2)
        return tr,va,te

    def _scores(self,y,pred):
        y=np.asarray(y); p=np.asarray(pred).reshape(-1)
        if len(p)!=len(y):
            raise ValueError('Prediction size invalid')
        if self.s.task=='regression':
            if not np.isfinite(np.asarray(p,dtype=float)).all():
                raise ValueError('Nonfinite regression predictions')
        else:
            if pd.isna(p).any():
                raise ValueError('Classification predictions contain missing labels')
        if self.s.task=='regression':
            rmse=float(np.sqrt(mean_squared_error(y,p)))
            return rmse,float(mean_absolute_error(y,p))
        metric=self.s.classification_metric
        if metric=='balanced_accuracy': score=balanced_accuracy_score(y,p)
        elif metric=='accuracy': score=accuracy_score(y,p)
        elif metric=='f1_macro': score=f1_score(y,p,average='macro',zero_division=0)
        elif metric in ('sensitivity','specificity'):
            pos=self.positive_label_
            mask=(y==pos) if metric=='sensitivity' else (y!=pos)
            if not np.any(mask): raise ValueError(f'{metric} undefined: required class absent')
            score=float(np.mean(p[mask]==y[mask]))
        else: raise ValueError(f'Unknown classification metric {metric}')
        return float(1-score),float(f1_score(y,p,average='macro',zero_division=0))

    @staticmethod
    def _model_size_kb(estimator):
        try:
            stream=BytesIO()
            dump(estimator,stream,compress=0)
            return len(stream.getvalue())/1024
        except Exception:
            return float('nan')

    @staticmethod
    def _complexity(estimator):
        from .complexity import _base_estimator
        est=_base_estimator(estimator)
        if isinstance(est,Pipeline): return SearchEngine._complexity(est.named_steps[list(est.named_steps)[-1]])
        if isinstance(est,SympyEquation): return float(sp.count_ops(est.expression))
        if hasattr(est,'coef_'): return float(np.count_nonzero(est.coef_)+np.size(est.intercept_))
        if hasattr(est,'coefs_'): return float(sum(np.size(a) for a in est.coefs_)+sum(np.size(b) for b in est.intercepts_))
        if hasattr(est,'estimators_'):
            trees=np.ravel(est.estimators_)
            return float(sum(t.tree_.node_count for t in trees if hasattr(t,'tree_')))
        if hasattr(est,'tree_'): return float(est.tree_.node_count)
        # Fallback: model size in bytes is a proxy; no claim of comparable FLOPs.
        size=SearchEngine._model_size_kb(est)
        return float(size*1024) if np.isfinite(size) else float('inf')

    @staticmethod
    def _latency_ms(estimator,X,reps=7):
        # Warm up and use median end-to-end *batch* latency / sample.
        estimator.predict(X[:min(len(X),16)])
        samples=X[:min(len(X),128)]
        t=[]
        for _ in range(reps):
            start=perf_counter(); estimator.predict(samples); t.append(perf_counter()-start)
        return float(1000*np.median(t)/len(samples))

    def _record(self,estimator,label,backend,view,Xtr,ytr,Xva,yva,train_s,equation=None,complexity=None):
        pred=estimator.predict(Xva)
        err,sec=self._scores(yva,pred)
        latency=self._latency_ms(estimator,Xva)
        size=self._model_size_kb(estimator)
        comp=float(complexity) if complexity is not None else self._complexity(estimator)
        cand=Candidate(label,backend,view,estimator,err,sec,latency,size,comp,train_s,equation=equation)
        self.candidates.append(cand)

    def _sklearn_models(self):
        if self.s.task=='regression':
            return [('ridge',Ridge()),
                    ('polynomial_deg2',Pipeline([('polynomial',PolynomialFeatures(degree=2,include_bias=False)),('ridge',Ridge(alpha=0.001))])),
                    ('decision_tree',DecisionTreeRegressor(max_depth=7,min_samples_leaf=3,random_state=self.s.seed)),
                    ('extra_trees',ExtraTreesRegressor(n_estimators=70,min_samples_leaf=2,n_jobs=1,random_state=self.s.seed)),
                    ('random_forest',RandomForestRegressor(n_estimators=70,min_samples_leaf=2,n_jobs=1,random_state=self.s.seed)),
                    ('small_mlp',Pipeline([('scale',StandardScaler()),('mlp',MLPRegressor(hidden_layer_sizes=(16,8),alpha=.01,max_iter=200,random_state=self.s.seed,early_stopping=True))]))]
        return [('logistic',LogisticRegression(max_iter=600)),
                ('decision_tree',DecisionTreeClassifier(max_depth=7,min_samples_leaf=3,random_state=self.s.seed)),
                ('extra_trees',ExtraTreesClassifier(n_estimators=70,min_samples_leaf=2,n_jobs=1,random_state=self.s.seed)),
                ('random_forest',RandomForestClassifier(n_estimators=70,min_samples_leaf=2,n_jobs=1,random_state=self.s.seed)),
                ('small_mlp',Pipeline([('scale',StandardScaler()),('mlp',LabelEncodedClassifier(MLPClassifier(hidden_layer_sizes=(16,8),alpha=.01,max_iter=200,random_state=self.s.seed,early_stopping=True)))]))]

    def _sklearn(self,Xtr,ytr,Xva,yva,view):
        for name,model in self._sklearn_models():
            pipe=Pipeline([('features',FeatureView(view,impute_missing=self.s.impute_missing)),('model',model)])
            t=perf_counter()
            try:
                pipe.fit(Xtr,ytr)
                self._record(pipe,name,'sklearn',view,Xtr,ytr,Xva,yva,perf_counter()-t)
            except Exception as exc:
                self.errors.append(f'sklearn {name}/{view}: {exc}')


    def _adaptive(self,Xtr,ytr,Xva,yva,view):
        """Optuna chooses model family AND parameters using a TRAIN-ONLY inner split.

        The outer validation split ranks trained finalists, including FLAML/PySR;
        final test stays untouched until the overall winner is selected.
        """
        from .optimization import run_adaptive_search
        from sklearn.pipeline import Pipeline
        from .features import FeatureView
        result=run_adaptive_search(
            Xtr=Xtr,ytr=ytr,view=view,task=self.s.task,seed=self.s.seed,
            score_function=self._scores,max_seconds=self.s.adaptive_seconds,
            n_trials=self.s.adaptive_trials,top_k=self.s.adaptive_top_k,
            groups=getattr(self,'_train_groups',None),
            chronological=getattr(self.s,'split_strategy','random')=='chronological',
            embargo_rows=getattr(self.s,'embargo_rows',0),inner_folds=self.s.inner_folds,impute_missing=self.s.impute_missing,
            positive_label=getattr(self,'positive_label_',None),requirements={
                'accuracy':getattr(self.s,'min_accuracy',None),
                'balanced_accuracy':getattr(self.s,'min_balanced_accuracy',None),
                'sensitivity':getattr(self.s,'min_sensitivity',None),
                'specificity':getattr(self.s,'min_specificity',None)})
        self.adaptive_trials_.extend(result.trials)
        self.adaptive_runs_.append({'view':view,'search_wall_s':result.elapsed_s,
                                    'requested_trials':self.s.adaptive_trials,'inner_folds':self.s.inner_folds,
                                    'completed_trials':sum(t['state']=='COMPLETE' for t in result.trials),
                                    'families_available':list(result.suggested_families)})
        if not result.finalists:
            self.errors.append(f'Adaptive/{view}: all inner tuning trials failed')
        for family,model,trial_num,inner_error,params in result.finalists:
            pipe=Pipeline([('features',FeatureView(view,impute_missing=self.s.impute_missing)),('model',model)])
            try:
                t=perf_counter();pipe.fit(Xtr,ytr);refit_s=perf_counter()-t
                # Account for the ENTIRE optimizer search when reporting acquisition cost;
                # multiple finalists share this search, so do not sum their train_s.
                self._record(pipe,f'tuned:{family}','adaptive',view,Xtr,ytr,Xva,yva,result.elapsed_s+refit_s)
                self.candidates[-1].notes=(f'Optuna trial {trial_num}; inner-CV objective (including any threshold-constraint penalty)={inner_error:.6g}; '
                      f'search wall time shared across finalist candidates={result.elapsed_s:.3f}s; hyperparameters={params}')
            except Exception as exc:
                self.errors.append(f'Adaptive finalist {family}/{view}: {exc}')

    def _symbolic(self,Xtr,ytr,Xva,yva,view):
        # Bounded dictionary search, with train-only selection of regularization.
        from .symbolic import polynomial_model, equation_text
        from .optimization import training_validation_indices
        if self.s.task=='classification' and len(np.unique(ytr))!=2:
            raise ValueError('Built-in symbolic classification currently supports exactly two classes')
        a,b=training_validation_indices(Xtr,ytr,self.s.task,self.s.seed,
            getattr(self,'_train_groups',None),getattr(self.s,'split_strategy','random')=='chronological',
            getattr(self.s,'embargo_rows',0))
        inner_transform=FeatureView(view,impute_missing=self.s.impute_missing).fit(Xtr[a])
        Xa=inner_transform.transform(Xtr[a]); Xb=inner_transform.transform(Xtr[b])
        if Xa.shape[1]>self.s.max_pysr_features:
            raise ValueError(f'Symbolic skipped: {Xa.shape[1]} transformed features exceed max {self.s.max_pysr_features}')
        start=perf_counter(); ranked=[]
        strengths=([0.0001,0.001,0.01,0.1] if self.s.task=='regression' else [0.1,1.,10.])
        for degree in (1,2,3):
            for strength in strengths:
                try:
                    m=polynomial_model(self.s.task,degree,strength,self.s.seed).fit(Xa,ytr[a])
                    err=self._scores(ytr[b],m.predict(Xb))[0]
                    if np.isfinite(err): ranked.append((err,degree,strength))
                except Exception as exc: self.errors.append(f'symbolic degree={degree} strength={strength}: {exc}')
        if not ranked: raise ValueError('No symbolic polynomial candidates completed')
        transform=FeatureView(view,impute_missing=self.s.impute_missing).fit(Xtr)
        Xt=transform.transform(Xtr)
        for degree in (1,2,3):
            ranked_degree=[x for x in ranked if x[1]==degree]
            if not ranked_degree: continue
            err,_,strength=min(ranked_degree)
            model=polynomial_model(self.s.task,degree,strength,self.s.seed).fit(Xt,ytr)
            pipe=Pipeline([('features',transform),('model',model)])
            equation=equation_text(model,view,Xtr.shape[1])
            self._record(pipe,f'sparse polynomial degree {degree}','symbolic',view,Xtr,ytr,Xva,yva,
                         perf_counter()-start,equation=equation)
            self.candidates[-1].notes=f'Train-only tuning error {err:.6g}; regularization={strength}; bounded polynomial search'

    def _oscillator(self,Xtr,ytr,Xva,yva,view):
        if self.s.impute_missing:raise ValueError('Oscillator template is not enabled with median imputation')
        if self.s.task!='regression' or view!='raw':
            raise ValueError('Oscillator template is available for regression on one raw independent variable')
        from .oscillator import fit_damped_oscillator
        start=perf_counter()
        expr,params=fit_damped_oscillator(Xtr,ytr)
        transform=FeatureView('raw').fit(Xtr)
        model=SympyEquation(expr,1)
        pipe=Pipeline([('features',transform),('model',model)])
        pipe.fit(Xtr,ytr)
        self._record(pipe,'fitted damped oscillation','oscillator',view,Xtr,ytr,Xva,yva,
                     perf_counter()-start,equation=str(expr),complexity=float(sp.count_ops(expr)))
        self.candidates[-1].notes='Predefined damped-oscillator template; fitted from training data only. '+json.dumps(params)+'; Warnings: '+json.dumps(expression_risk_notes(expr))

    def _flaml(self,Xtr,ytr,Xva,yva,view):
        if self.s.impute_missing and np.isnan(Xtr).any():
            raise ValueError('FLAML skipped: its internal split cannot fit median imputation inside each fold')
        if getattr(self,'_train_groups',None) is not None or getattr(self.s,'split_strategy','random')=='chronological':
            raise ValueError('FLAML skipped: its internal holdout is not configured for group/time isolation; use adaptive or sklearn')
        try:
            from flaml import AutoML
        except ImportError as exc:
            raise ImportError('FLAML not installed: pip install "flaml[automl]"') from exc
        # Validation is external to the FLAML *internal* AutoML tuning split;
        # FLAML never sees our external held-out validation or test set.
        transform=FeatureView(view,impute_missing=self.s.impute_missing).fit(Xtr)
        Xt=transform.transform(Xtr)
        automl=AutoML()
        start=perf_counter()
        estimator_list=['rf','extra_tree','histgb','kneighbor']
        if self.s.task=='classification':estimator_list.extend(['lrl1','lrl2'])
        if importlib.util.find_spec('lightgbm') is not None: estimator_list.append('lgbm')
        if importlib.util.find_spec('xgboost') is not None: estimator_list.extend(['xgboost','xgb_limitdepth'])
        if importlib.util.find_spec('catboost') is not None: estimator_list.append('catboost')
        automl.fit(X_train=Xt,y_train=ytr, task=self.s.task,
                    time_budget=self.s.flaml_seconds,
                    metric='rmse' if self.s.task=='regression' else 'macro_f1',
                    estimator_list=estimator_list,
                    seed=self.s.seed, n_jobs=1, verbose=0,
                    eval_method='holdout',mlflow_logging=False)
        # Internal FLAML multiclass tuning optimizes macro-F1; our common external
        # score for all candidates remains 1 - balanced accuracy.
        # The FeatureView is part of deployed pipeline and included in latency.
        pipe=Pipeline([('features',transform),('model',automl)])
        label=f'FLAML:{automl.best_estimator}'
        self._record(pipe,label,'flaml',view,Xtr,ytr,Xva,yva,perf_counter()-start)
        self.candidates[-1].notes='FLAML best_config: '+json.dumps(getattr(automl,'best_config',{}),default=str)

    def _pysr(self,Xtr,ytr,Xva,yva,view):
        if self.s.task!='regression':
            raise ValueError('PySR symbolic search supports regression only; classification requires another backend')
        if not 1<=int(self.s.pysr_seed_count)<=20:raise ValueError('pysr_seed_count must be in [1,20]')
        if not 5<=int(self.s.pysr_maxsize)<=50:raise ValueError('pysr_maxsize must be in [5,50]')
        presets={'general':(['+','-','*','/'],['sin','cos','exp']), 'polynomial':(['+','-','*'],[])}
        if self.s.pysr_operator_preset not in presets:raise ValueError('Unknown PySR operator preset')
        binary_ops,unary_ops=presets[self.s.pysr_operator_preset]
        t=perf_counter()
        try:from pysr import PySRRegressor
        except ImportError as exc:raise ImportError('PySR not installed: pip install pysr (Julia runtime required)') from exc
        transform=FeatureView(view,impute_missing=self.s.impute_missing).fit(Xtr)
        Xt=transform.transform(Xtr)
        if Xt.shape[1]>self.s.max_pysr_features:
            self.errors.append(f'PySR skipped {view}: {Xt.shape[1]} features > max {self.s.max_pysr_features}');return
        initial=len(self.candidates)
        for attempt in range(int(self.s.pysr_seed_count)):
            seed=int(self.s.seed+attempt*9973);begin=len(self.candidates);run_start=perf_counter()
            try:
                symbolic=PySRRegressor(niterations=self.s.pysr_iterations,timeout_in_seconds=self.s.pysr_timeout_seconds,
                    binary_operators=binary_ops,unary_operators=unary_ops,
                    maxsize=int(self.s.pysr_maxsize),populations=6,model_selection='best',progress=False,verbosity=0,
                    random_state=seed,deterministic=True,parallelism='serial')
                symbolic.fit(Xt,ytr);eq=symbolic.equations_
                native=self.s.pysr_selection=='native'
                positions=[None] if native else range(len(eq))
                for rowpos in positions:
                    try:
                        row_s=symbolic.get_best() if native else eq.iloc[rowpos]
                        text_eq=str(row_s['equation']);comp=float(row_s['complexity']);expr=symbolic.sympy(index=rowpos)
                        model=SympyEquation(expr,Xt.shape[1]);pipe=Pipeline([('features',transform),('model',model)])
                        pipe.fit(Xtr,ytr)
                        if hasattr(symbolic,'predict'):
                            with np.errstate(all='ignore'):
                                vendor=np.asarray(symbolic.predict(Xt[:min(32,len(Xt))],index=rowpos),dtype=float).reshape(-1)
                                portable=np.asarray(model.predict(Xt[:min(32,len(Xt))]),dtype=float).reshape(-1)
                            if not np.isfinite(vendor).all() or not np.allclose(vendor,portable,rtol=2e-5,atol=2e-6):
                                raise ValueError('Portable equation disagrees with PySR predictions on training samples')
                        # A finite grid is diagnostic only, never a proof of global safety.
                        grid_warning=[]
                        if Xt.shape[1]==1:
                            lo,hi=float(Xt[:,0].min()),float(Xt[:,0].max())
                            grid=np.linspace(lo,hi,257).reshape(-1,1)
                            with np.errstate(all='ignore'): values=np.asarray(model.predict(grid),dtype=float)
                            if not np.isfinite(values).all():grid_warning.append('Nonfinite output on 257-point training-domain grid')
                            finite=np.abs(values[np.isfinite(values)])
                            limit=max(1e6,1e4*float(np.max(np.abs(ytr))))
                            if len(finite) and np.max(finite)>limit:grid_warning.append('Large output on training-domain grid; inspect for instability')
                        self._record(pipe,'PySR '+text_eq[:75],'pysr',view,Xtr,ytr,Xva,yva,perf_counter()-run_start,
                                     equation=text_eq,complexity=comp)
                        self.candidates[-1].notes='PySR seed '+str(seed)+'; expression warnings: '+json.dumps(expression_risk_notes(expr)+grid_warning)+'; grid is a screening check, not proof.'
                    except Exception as exc:self.errors.append(f'PySR seed {seed} equation {rowpos}/{view}: {exc}')
                found=self.candidates[begin:]
                if not found:raise RuntimeError('PySR search produced no usable candidates')
                best=min(found,key=lambda c:c.val_error)
                self.symbolic_runs_.append({'view':view,'seed':seed,'status':'COMPLETED','operator_preset':self.s.pysr_operator_preset,'maxsize':self.s.pysr_maxsize,'n_candidates':len(found),
                    'best_validation_error':best.val_error,'best_equation':best.equation,'search_and_profile_s':perf_counter()-run_start})
            except Exception as exc:
                self.symbolic_runs_.append({'view':view,'seed':seed,'status':'FAILED','reason':str(exc),'search_and_profile_s':perf_counter()-run_start})
                if self.s.strict_backends:raise
                self.errors.append(f'PySR seed {seed}/{view}: {exc}')
        total=perf_counter()-t
        for candidate in self.candidates[initial:]:
            candidate.train_s=total
            candidate.notes+='; total multiseed search and profiling time shared across candidates: '+str(round(total,4))+' s'
        if len(self.candidates)==initial:raise RuntimeError('All PySR seed searches failed; inspect backend errors')

    @staticmethod
    def _dominates(a,b):
        # Pareto objective: prediction error, per-sample latency, memory size.
        va=np.array([a.val_error,a.latency_ms,a.serialized_kb])
        vb=np.array([b.val_error,b.latency_ms,b.serialized_kb])
        if not (np.isfinite(va).all() and np.isfinite(vb).all()): return False
        return bool(np.all(va<=vb) and np.any(va<vb))

    def _select(self):
        s=self.s
        feasible=[c for c in self.candidates if
                  (s.max_latency_ms is None or c.latency_ms<=s.max_latency_ms) and
                  (s.max_model_kb is None or (np.isfinite(c.serialized_kb) and c.serialized_kb<=s.max_model_kb))]
        if not feasible:
            raise RuntimeError('No candidate satisfies constraints. Increase latency/memory budget.')
        best_err=min(c.val_error for c in feasible)
        # Relative slack plus a small absolute floor for near-zero errors.
        cutoff=best_err*(1+s.error_tolerance)+1e-8
        acceptable=[c for c in feasible if c.val_error<=cutoff]
        # Select measured latency first; file size is a tie-breaker. Structural
        # complexity is reported separately and NOT compared across families.
        selected=min(acceptable,key=lambda c:(c.latency_ms,c.serialized_kb))
        pareto=[c for c in self.candidates if not any(self._dominates(d,c) for d in self.candidates if d is not c)]
        return selected,pareto,feasible

    def fit(self,X,y,groups=None):
        X=np.asarray(X,dtype=float); y=np.asarray(y)
        if X.ndim!=2 or len(X)!=len(y) or np.isinf(X).any() or (np.isnan(X).any() and not self.s.impute_missing):
            raise ValueError('X must be 2D and contain no infinities; missing values require --impute-missing')
        if self.s.impute_missing and (self.s.input_kind!='tabular' or any(v not in ('auto','raw') for v in self.s.views)):
            raise ValueError('Median imputation is restricted to tabular raw features; do not impute waveform gaps this way')
        if y.ndim!=1 or pd.isna(y).any(): raise ValueError('Target must be one-dimensional with no missing values')
        if self.s.task=='regression' and not np.isfinite(np.asarray(y,dtype=float)).all():
            raise ValueError('Regression target contains nonfinite values')
        if groups is not None and pd.isna(groups).any():raise ValueError('Group identifiers cannot be missing')
        if self.s.task=='classification':
            if np.issubdtype(y.dtype,np.number) and not np.isfinite(y).all(): raise ValueError('Classification labels cannot be infinite')
            classes=np.unique(y)
            if len(classes)<2: raise ValueError('Classification requires at least two classes')
            self.positive_label_=None
            if self.s.positive_label is not None:
                matches=[v for v in classes if str(v)==str(self.s.positive_label)]
                if len(classes)!=2 or len(matches)!=1: raise ValueError('Positive label must identify one of exactly two classes')
                self.positive_label_=matches[0]
            if self.s.classification_metric in ('sensitivity','specificity') and self.positive_label_ is None:
                raise ValueError('Provide positive_label for sensitivity or specificity')
        tr,va,te=self._split(X,y,groups)
        if self.s.task=='classification':
            all_classes=set(y.tolist())
            for name,idx in (('train',tr),('validation',va),('test',te)):
                if set(y[idx].tolist())!=all_classes:
                    raise ValueError(f'{name} split lacks a class; use more independent groups/data or review the split design')
        if np.isnan(X[tr]).all(axis=0).any(): raise ValueError('A training feature is entirely missing')
        self.test_missing_fraction_=float(np.mean(np.isnan(X[te]).any(axis=1)))
        self.training_input_min_=np.nanmin(X[tr],axis=0)
        self.training_input_max_=np.nanmax(X[tr],axis=0)
        self.test_outside_training_range_fraction_=float(np.mean(np.any((X[te]<self.training_input_min_) | (X[te]>self.training_input_max_),axis=1)))
        self.split_indices_={'train':tr,'validation':va,'test':te}
        self.candidates=[];self.errors=[]
        self.adaptive_trials_=[];self.adaptive_runs_=[];self.symbolic_runs_=[]
        self._train_groups=np.asarray(groups)[tr] if groups is not None else None
        if 'auto' in self.s.views:
            from .auto_views import recommend_views
            self.effective_views_,self.auto_view_analysis_=recommend_views(X[tr],input_kind=self.s.input_kind,max_views=self.s.max_auto_views)
            # A mixed explicit+auto request is interpreted as a union.
            self.effective_views_=tuple(dict.fromkeys(self.effective_views_+tuple(v for v in self.s.views if v!='auto')))
        else:
            self.effective_views_=tuple(self.s.views)
            self.auto_view_analysis_={'reason':'Representations explicitly provided','input_kind':self.s.input_kind}
        for view in self.effective_views_:
            for backend in self.s.backend_names:
                try:
                    if backend=='sklearn': self._sklearn(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='adaptive': self._adaptive(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='oscillator': self._oscillator(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='symbolic': self._symbolic(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='flaml': self._flaml(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='pysr': self._pysr(X[tr],y[tr],X[va],y[va],view)
                    elif backend=='dtw': self._dtw(X[tr],y[tr],X[va],y[va],view)
                    else: raise ValueError(f'Unknown backend: {backend}')
                except Exception as exc:
                    if self.s.strict_backends: raise
                    warnings.warn(f'{backend}/{view}: {exc}',stacklevel=2)
                    self.errors.append(f'{backend}/{view}: {exc}')
        if not self.candidates:
            raise RuntimeError('No model trained. Check optional dependencies and selected views.')
        self.selected_,self.pareto_,self.feasible_=self._select()
        self.test_predictions_=self.selected_.estimator.predict(X[te])
        self.test_error_,self.test_secondary_=self._scores(y[te],self.test_predictions_)
        self.test_count_=len(te)
        self.test_targets_=y[te]
        return self

    def _dtw(self,Xtr,ytr,Xva,yva,view):
        if self.s.impute_missing:raise ValueError('DTW requires complete signal windows; tabular median imputation is not applicable')
        if self.s.task!='classification' or view!='raw': return
        try:
            from tslearn.neighbors import KNeighborsTimeSeriesClassifier
        except ImportError as exc:
            raise ImportError('DTW optional: pip install tslearn') from exc
        # Use the established tslearn implementation, NOT a homegrown DTW.
        dtw=KNeighborsTimeSeriesClassifier(n_neighbors=3,metric='dtw',n_jobs=1)
        t=perf_counter();dtw.fit(Xtr,ytr)
        self._record(dtw,'DTW+kNN','dtw','raw',Xtr,ytr,Xva,yva,perf_counter()-t)

    def summary(self):
        sel=self.selected_
        return {
            'selected':sel.label,'backend':sel.backend,'view':sel.view,
            'selected_equation':sel.equation,
            'validation_error':sel.val_error,'test_error':self.test_error_,
            'test_secondary':self.test_secondary_,
            'missing_values': {'method':'training-fold median' if self.s.impute_missing else 'reject', 'imputation_enabled':self.s.impute_missing, 'test_rows_with_missing_fraction':self.test_missing_fraction_, 'range_comparison':'Only observed values are compared with training ranges.'},
            'training_input_min':self.training_input_min_.tolist(),
            'training_input_max':self.training_input_max_.tolist(),
            'test_outside_training_range_fraction':self.test_outside_training_range_fraction_,
            'metric': 'RMSE (lower better)' if self.s.task=='regression' else '1 - '+self.s.classification_metric+' (lower better)',
            'test_secondary_metric':'MAE' if self.s.task=='regression' else 'macro-F1',
            'latency_ms_per_sample_batched':sel.latency_ms,
            'serialized_model_kb':sel.serialized_kb,
            'complexity_proxy':sel.complexity_proxy,
            'n_candidates':len(self.candidates),'n_pareto':len(self.pareto_),
            'n_test':self.test_count_,'errors_and_skips':self.errors,
            'auto_view_analysis':self.auto_view_analysis_,
            'effective_views':list(self.effective_views_),
            'adaptive_runs':self.adaptive_runs_, 'symbolic_runs':self.symbolic_runs_}

    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        records=[]
        for c in self.candidates:
            records.append({k:getattr(c,k) for k in ('label','backend','view','val_error','val_secondary','latency_ms','serialized_kb','complexity_proxy','train_s','equation','notes')}
                           | {'pareto':any(p is c for p in self.pareto_)})
        pd.DataFrame(records).to_csv(folder/'candidate_scores.csv',index=False)
        if self.adaptive_trials_:
            pd.DataFrame(self.adaptive_trials_).to_csv(folder/'adaptive_tuning_trials.csv',index=False)
            (folder/'adaptive_search_summary.json').write_text(json.dumps(self.adaptive_runs_,indent=2))
        if self.symbolic_runs_:
            (folder/'symbolic_search_runs.json').write_text(json.dumps(self.symbolic_runs_,indent=2))
        with (folder/'summary.json').open('w') as f:json.dump(self.summary(),f,indent=2)
        pd.DataFrame({'truth':self.test_targets_,'prediction':self.test_predictions_}).to_csv(folder/'test_predictions.csv',index=False)
        try:
            dump(self.selected_.estimator,folder/'selected_model.joblib')
        except Exception as exc:
            self.errors.append(f'Could not serialize selected model: {exc}')
            (folder/'model_serialization_error.txt').write_text(str(exc))
        equation_candidates=[c for c in self.candidates if c.equation is not None and np.isfinite(c.val_error)]
        if equation_candidates:
            best_equation=min(equation_candidates,key=lambda c:c.val_error)
            dump(best_equation.estimator,folder/'best_equation_model.joblib')
            (folder/'best_equation.txt').write_text(best_equation.equation,encoding='utf-8')
            (folder/'best_equation_metadata.json').write_text(json.dumps({
                'backend':best_equation.backend,'view':best_equation.view,
                'validation_error':best_equation.val_error,'selected_overall':best_equation is self.selected_,
                'feasible':any(c is best_equation for c in self.feasible_),
                'notes':best_equation.notes,
                'notice':'Ranked by validation error; no separate test evaluation. Input coordinates are FeatureView output.'},indent=2))
        for backend in ('pysr','symbolic','oscillator'):
            equations=[c for c in equation_candidates if c.backend==backend]
            if not equations: continue
            candidate=min(equations,key=lambda c:c.val_error)
            dump(candidate.estimator,folder/f'best_{backend}_model.joblib')
            (folder/f'best_{backend}_equation.txt').write_text(candidate.equation,encoding='utf-8')
            (folder/f'best_{backend}_metadata.json').write_text(json.dumps({
                'backend':backend,'view':candidate.view,'validation_error':candidate.val_error,
                'feasible':any(c is candidate for c in self.feasible_),
                'selected_overall':candidate is self.selected_, 'notes':candidate.notes,
                'notice':'Ranked by validation error; no separate test evaluation. Input coordinates are FeatureView output.'},indent=2))
        if self.selected_.backend=='symbolic':
            (folder/'selected_symbolic_equation.txt').write_text(self.selected_.equation,encoding='utf-8')
        if self.selected_.backend in ('pysr','oscillator'):
            sym=self.selected_.estimator.named_steps['model']
            expr=sym.expression
            cvars='\n'.join(f'    const double x{i} = X[{i}];' for i in range(sym.n_features))
            ccode='#include <math.h>\n\ndouble predict_symbolic(const double *X) {\n' + cvars + '\n    return ' + sp.ccode(expr) + ';\n}\n'
            (folder/'selected_symbolic_equation.c').write_text(ccode)
            (folder/'selected_symbolic_equation.txt').write_text(str(expr))
        # Selection rationale includes units and meaning of proxy metrics.
        (folder/'READ_ME_FIRST.txt').write_text(
            'Selection uses VALIDATION data only. Test results are for the single selected model.\n'
            'Latency = median batch prediction time divided by number of samples; includes features;\n'
            'benchmark timing on target device before claiming deployment speed.\n'
            'Size = joblib serialized estimator (not a real peak RAM measurement).\n'
            'Complexity proxies differ by family: coefficient count, tree nodes or PySR equation nodes.\n'
            'Do not compare these complexity values numerically across families.\n'
            'FLAML/PySR train in the training split; PySR candidate equations ranked on external validation.\n'
            'Adaptive Optuna tuning uses inner TRAIN-only cross-validation folds.\n'
            'Adaptive train_s includes shared search wall time + individual refit time: DO NOT SUM across finalists.\n'
            'Consult adaptive_tuning_trials.csv and adaptive_search_summary.json for optimization compute.\n'
            'Untrusted joblib/pickle files should never be loaded.\n')
        return folder
