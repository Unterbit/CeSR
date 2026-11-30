"""Leakage-aware, repeated-CV classification search and independent evaluation.

The test partition is never an input to `fit_search`. This is a bounded search,
not a guarantee of the globally best model. For trusted artifacts only.
"""
from __future__ import annotations
import json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator,ClassifierMixin,clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,classification_report
from .features import FeatureView

class MiniRocketClassifier(ClassifierMixin,BaseEstimator):
    """sktime's fixed-length univariate MiniRocket/Ridge pipeline."""
    def __init__(self,num_kernels=10000,random_state=42):
        self.num_kernels=num_kernels;self.random_state=random_state
    def fit(self,X,y):
        from sktime.classification.kernel_based import RocketClassifier
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or not np.isfinite(X).all():raise ValueError('MiniRocket requires finite fixed-length windows')
        self.n_features_in_=X.shape[1]
        self.model_=RocketClassifier(num_kernels=self.num_kernels,rocket_transform='minirocket',n_jobs=1,random_state=self.random_state)
        self.model_.fit(X[:,None,:],y);self.classes_=self.model_.classes_;return self
    def predict(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_:raise ValueError('Wrong input dimensions')
        return self.model_.predict(X[:,None,:])

def candidates(kind,seed=42,include_rocket=True):
    if kind not in ('signal_window','tabular'):raise ValueError('Input kind must be signal_window or tabular')
    model=lambda name: {'logistic':LogisticRegression(max_iter=1000,random_state=seed),
      'svm':SVC(C=1.0,kernel='rbf'), 'extra_trees':ExtraTreesClassifier(n_estimators=100,min_samples_leaf=2,n_jobs=1,random_state=seed),
      'random_forest':RandomForestClassifier(n_estimators=100,min_samples_leaf=2,n_jobs=1,random_state=seed)}[name]
    found=[]
    if kind=='tabular':
        for name in ('logistic','svm','extra_trees','random_forest'):
            found.append((f'tabular_{name}',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler()),('model',model(name))])))
    else:
        for view in ('raw','stats','fft','wavelet','autocorr','timefreq'):
            for name in (('logistic','svm','extra_trees') if view=='raw' else ('logistic','svm')):
                found.append((f'{view}_{name}',Pipeline([('view',FeatureView(view)),('scale',StandardScaler()),('model',model(name))])))
        if include_rocket:found.append(('minirocket_ridge',MiniRocketClassifier(random_state=seed)))
    return found

def _splits(X,y,groups,folds,repeats,seed):
    labels,counts=np.unique(y,return_counts=True)
    if len(labels)<2:raise ValueError('At least two classes are required')
    if min(counts)<2:raise ValueError('Each class needs at least two samples for cross-validation')
    if folds<2 or repeats<1:raise ValueError('folds must be >=2 and repeats >=1')
    if groups is not None:
        groups=np.asarray(groups)
        if len(groups)!=len(y) or pd.isna(groups).any():raise ValueError('Invalid groups')
        supports=[len(np.unique(groups[y==c])) for c in labels]
        available=min(supports)
    else:available=int(min(counts))
    actual=min(folds,available)
    if actual<2:raise ValueError('Each class needs samples in at least two independent groups')
    out=[]
    for repeat in range(repeats):
        if groups is None:cv=StratifiedKFold(actual,shuffle=True,random_state=seed+repeat);gen=cv.split(X,y)
        else:cv=StratifiedGroupKFold(actual,shuffle=True,random_state=seed+repeat);gen=cv.split(X,y,groups)
        for fold,(tr,va) in enumerate(gen):
            if set(y[tr])!=set(labels) or set(y[va])!=set(labels):
                raise ValueError('A fold lacks a class; group/class distribution cannot support this split. Supply more independent groups or change the protocol.')
            if groups is not None and set(groups[tr]) & set(groups[va]):raise AssertionError('Group leakage')
            out.append((repeat,fold,tr,va))
    return out,actual

def fit_search(X,y,kind='signal_window',metric='accuracy',groups=None,folds=5,repeats=2,seed=42,include_rocket=True,models=None):
    X=np.asarray(X,dtype=float);y=np.asarray(y)
    if X.ndim!=2 or len(X)!=len(y) or len(y)==0 or pd.isna(y).any():raise ValueError('Invalid training data')
    if np.isinf(X).any() or (kind=='signal_window' and np.isnan(X).any()):raise ValueError('Signal input must be finite; tabular input cannot contain infinities')
    if metric not in ('accuracy','balanced_accuracy','f1_macro'):raise ValueError('Unsupported classification metric')
    scorer={'accuracy':accuracy_score,'balanced_accuracy':balanced_accuracy_score,'f1_macro':lambda a,b:f1_score(a,b,average='macro',zero_division=0)}[metric]
    splits,actual=_splits(X,y,groups,folds,repeats,seed)
    models=candidates(kind,seed,include_rocket) if models is None else models
    results=[];rows=[];failures=[]
    for name,model in models:
        scores=[];start=time.perf_counter()
        try:
            for rep,fold,tr,va in splits:
                fitted=clone(model).fit(X[tr],y[tr]); pred=fitted.predict(X[va]);score=float(scorer(y[va],pred));scores.append(score)
                for i,truth,guess in zip(va,y[va],pred):rows.append({'candidate':name,'repeat':rep,'fold':fold,'row':int(i),'truth':str(truth),'prediction':str(guess)})
            results.append({'candidate':name,'mean_score':float(np.mean(scores)),'fold_std':float(np.std(scores)),'scores':scores,'folds_completed':len(scores),'wall_seconds':time.perf_counter()-start})
            print(f'{name}: {np.mean(scores):.4f} ({len(scores)} folds)',flush=True)
        except Exception as exc:
            failures.append({'candidate':name,'error':f'{type(exc).__name__}: {exc}'})
            rows=[r for r in rows if r['candidate']!=name]
            print(f'{name}: FAILED: {exc}',flush=True)
    if not results:raise RuntimeError('All candidates failed: '+str(failures))
    # Use the same folds for every candidate. Never prefer a measured latency in
    # an accuracy tie: CV variance and stable candidate order resolve ties.
    results.sort(key=lambda d:(-d['mean_score'],d['fold_std'],d['candidate']))
    winner=results[0]['candidate'];estimator=dict(models)[winner]
    final=clone(estimator).fit(X,y)
    report={'scope':'bounded classification search; not proof of global optimality','kind':kind,'metric':metric,'selected':winner,
       'folds_requested':folds,'folds_actual':actual,'repeats':repeats,'seed':seed,'training_rows':len(y),'features':X.shape[1],
       'classes':{str(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))},'grouped':groups is not None,
       'ranking':results,'failed_candidates':failures,'warnings':(['Reduced folds because a class has limited support'] if actual<folds else [])+(['Class support below 10: model selection is highly uncertain'] if min(np.unique(y,return_counts=True)[1])<10 else []),
       'note':'CV ranking is selection-biased; evaluate the frozen winner on untouched data. Repeated folds are correlated. No time-series chronological split is provided here.'}
    counts=np.unique(y,return_counts=True)[1]
    if metric=='accuracy' and min(counts)/len(y)<0.3:report['warnings'].append('Class imbalance: accuracy can hide failure on minority classes; inspect per-class recall and consider balanced_accuracy or f1_macro')
    return final,report,pd.DataFrame(rows)

def read_data(path,target=None,groups=None,expected_features=None):
    path=Path(path)
    if path.suffix.lower()=='.ts':
        active=False;rows=[];labels=[]
        if target or groups:raise ValueError('TS format uses encoded labels and no group IDs')
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            line=line.strip()
            if not active:
                if line.lower()=='@data':active=True
                continue
            if not line or line.startswith('#'):continue
            vals,label=line.rsplit(':',1);rows.append([float(v) for v in vals.split(',')]);labels.append(label.strip())
        if not rows:raise ValueError('No data rows')
        X=np.asarray(rows,dtype=float);y=np.asarray(labels);names=[f'sample_{i}' for i in range(X.shape[1])];g=None
    else:
        df=pd.read_csv(path)
        if target is None or target not in df:raise ValueError('Specify an existing --target column')
        if groups and groups not in df:raise ValueError('Group column not found')
        reserved={'id','subject','subject_id','patient','patient_id','participant_id','group','group_id','recording_id'}
        suspect=[c for c in df.columns if c!=groups and (c.lower() in reserved or c.lower().endswith('_id')) and df[c].duplicated().any()]
        if suspect:raise ValueError('Repeated identifier columns need explicit --groups or removal: '+', '.join(suspect))
        names=expected_features or [c for c in df.columns if c not in (target,groups) and c.lower() not in reserved and not c.lower().endswith('_id')]
        if not names or len(set(names))!=len(names) or target in names or groups in names:raise ValueError('Invalid feature columns')
        X=df[names].to_numpy(dtype=float);y=df[target].to_numpy();g=df[groups].to_numpy() if groups else None
        if any(df[c].equals(df[target]) for c in names):raise ValueError('Feature duplicates target')
    if expected_features is not None and names!=expected_features:raise ValueError('Feature schema differs from training')
    return X,y,g,names

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def evaluate(model,X,y):
    if pd.isna(y).any():raise ValueError('Missing test labels')
    pred=model.predict(X);labels=np.unique(np.concatenate([np.asarray(y),np.asarray(pred)]))
    return {'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
       'f1_macro':float(f1_score(y,pred,average='macro',zero_division=0)),'n':len(y),
       'correct':int(np.sum(np.asarray(y)==pred)),'labels':[str(x) for x in labels],
       'confusion_matrix':confusion_matrix(y,pred,labels=labels).tolist(),
       'classification_report':classification_report(y,pred,labels=labels,output_dict=True,zero_division=0),
       'warnings':(['No predictions for observed class '+str(c) for c in np.unique(y) if not np.any(pred==c)])},pred
