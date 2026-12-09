"""Training-only selection of a binary threshold under explicit constraints.

Out-of-fold scores must be supplied by the caller; this module never fits a
model, reads test data, or claims a constraint will hold on new patients.
"""
from __future__ import annotations

import numpy as np


def select_threshold(y, probability, groups, *, min_specificity, min_sensitivity,
                     grid=tuple(i/20 for i in range(1,20))):
    y=np.asarray(y);probability=np.asarray(probability,dtype=float);groups=np.asarray(groups)
    if y.ndim!=1 or probability.ndim!=1 or groups.ndim!=1 or not (len(y)==len(probability)==len(groups)):
        raise ValueError('Labels, probabilities, and patient groups must align.')
    if len(np.unique(groups))<3 or set(np.unique(y))!={0,1} or not np.isfinite(probability).all() or np.any((probability<0)|(probability>1)):
        raise ValueError('Require binary labels, finite probabilities and at least three groups.')
    if any(not np.isfinite(float(x)) or not 0<=float(x)<=1 for x in (min_specificity,min_sensitivity)):
        raise ValueError('Constraints must be finite fractions between zero and one.')
    thresholds=np.asarray(grid,dtype=float)
    if thresholds.ndim!=1 or not len(thresholds) or not np.isfinite(thresholds).all() or np.any((thresholds<0)|(thresholds>1)) or len(np.unique(thresholds))!=len(thresholds):
        raise ValueError('Threshold grid must contain unique finite probabilities.')
    outcomes=[]
    for threshold in thresholds:
        pred=probability>=threshold
        specificity=float(np.mean(~pred[y==0]));sensitivity=float(np.mean(pred[y==1]))
        outcomes.append({'threshold':float(threshold),'specificity':specificity,'sensitivity':sensitivity,
                         'feasible':specificity>=min_specificity and sensitivity>=min_sensitivity})
    eligible=[r for r in outcomes if r['feasible']]
    if not eligible:
        return {'status':'infeasible','threshold':None,'outcomes':outcomes,
                'reason':'No threshold met both training-only constraints; no model is activated.'}
    # Maximize sensitivity among candidates satisfying the specificity floor;
    # tie-break toward higher specificity, then toward the higher threshold.
    best=max(eligible,key=lambda r:(r['sensitivity'],r['specificity'],r['threshold']))
    return {'status':'selected','threshold':best['threshold'],'specificity':best['specificity'],
            'sensitivity':best['sensitivity'],'outcomes':outcomes,
            'reason':'Specificity and sensitivity constraints were measured only on provided training predictions.'}
