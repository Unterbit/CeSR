"""Training-only binary decision-threshold tuning, with a portable fitted wrapper."""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator,ClassifierMixin,clone
from sklearn.metrics import accuracy_score,balanced_accuracy_score


def positive_scores(estimator,X,positive,mode=None):
    classes=np.asarray(estimator.classes_)
    if len(classes)!=2 or positive not in classes:raise ValueError('Threshold tuning needs two classes and a valid positive label')
    if mode in (None,'probability'):
        try:
            probs=np.asarray(estimator.predict_proba(X),dtype=float)
            out=probs[:,int(np.flatnonzero(classes==positive)[0])]
            if not np.isfinite(out).all():raise ValueError('Nonfinite probability')
            return out,'probability'
        except (AttributeError,NotImplementedError):
            if mode=='probability':raise
    if mode in (None,'decision'):
        values=np.asarray(estimator.decision_function(X),dtype=float).reshape(-1)
        if classes[0]==positive:values=-values
        if not np.isfinite(values).all():raise ValueError('Nonfinite decision scores')
        return values,'decision'
    raise ValueError('Estimator cannot supply binary scores')


class ThresholdClassifier(ClassifierMixin,BaseEstimator):
    def __init__(self,estimator,threshold,positive_label,mode):
        self.estimator=estimator;self.threshold=threshold;self.positive_label=positive_label;self.mode=mode
    def fit(self,X,y):
        self.estimator_=clone(self.estimator).fit(X,y);self.classes_=self.estimator_.classes_
        self.n_features_in_=self.estimator_.n_features_in_
        return self
    def predict(self,X):
        score,_=positive_scores(self.estimator_,X,self.positive_label,self.mode)
        neg=self.classes_[self.classes_!=self.positive_label][0]
        return np.where(score>=self.threshold,self.positive_label,neg)
    def predict_proba(self,X):return self.estimator_.predict_proba(X)


def choose_threshold(y,scores,positive,mode,score_function,requirements):
    y=np.asarray(y);scores=np.asarray(scores,dtype=float);classes=np.unique(y)
    if len(classes)!=2 or positive not in classes:raise ValueError('Binary positive label required')
    negative=classes[classes!=positive][0]
    # Search up to 201 quantiles plus both extremes and default; validation is
    # selected on these same out-of-fold values and is therefore optimistic.
    default=.5 if mode=='probability' else 0.
    candidates=np.unique(np.r_[np.quantile(scores,np.linspace(0,1,min(len(scores),201))),
                               np.nextafter(scores.min(),-np.inf),np.nextafter(scores.max(),np.inf),default])
    best=None
    for threshold in candidates:
        pred=np.where(scores>=threshold,positive,negative)
        pos=y==positive;neg=~pos
        actual={'sensitivity':float(np.mean(pred[pos]==y[pos])),
                'specificity':float(np.mean(pred[neg]==y[neg])),
                'accuracy':float(accuracy_score(y,pred)),
                'balanced_accuracy':float(balanced_accuracy_score(y,pred))}
        violation=sum(max(0.,limit-actual[name]) for name,limit in requirements.items() if limit is not None)
        err=float(score_function(y,pred)[0])
        order=(violation,err,abs(float(threshold)-default))
        if best is None or order<best[0]: best=(order,float(threshold),actual)
    return {'threshold':best[1],'mode':mode,'constraint_shortfall':best[0][0],
            'oof_metrics':best[2]}
