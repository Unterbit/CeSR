import numpy as np
import pytest
from paretosignal.automl.threshold_constraints import select_threshold


def test_selects_best_recall_under_specificity_constraint():
    y=[0,0,0,0,1,1,1,1];p=[.1,.2,.5,.6,.4,.6,.8,.9];g=[1,1,2,2,3,3,4,4]
    result=select_threshold(y,p,g,min_specificity=.75,min_sensitivity=.5,grid=[.2,.5,.7])
    assert result['threshold']==.7 and result['specificity']==1 and result['sensitivity']==.5


def test_infeasible_does_not_silently_choose_a_threshold():
    result=select_threshold([0,0,1,1],[.7,.8,.1,.2],[1,2,3,4],min_specificity=.9,min_sensitivity=.5,grid=[.5])
    assert result['status']=='infeasible' and result['threshold'] is None


def test_invalid_or_insufficient_groups_rejected():
    with pytest.raises(ValueError):select_threshold([0,1],[.1,np.nan],[1,2],min_specificity=.8,min_sensitivity=.5)
