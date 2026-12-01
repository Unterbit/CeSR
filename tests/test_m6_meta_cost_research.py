"""Synthetic mechanics only; these fixtures are not performance evidence."""
import copy
import numpy as np
import pytest

from paretosignal.automl.meta_cost_research import censored_objective,grouped_cost_diagnostic


def portfolio(index,*,mixed=True):
    obs=[{'id':'a','status':'complete','elapsed_s':1.+index/10,'limit_s':3.}]
    obs.append({'id':'b','status':'timeout' if mixed else 'complete',
                'elapsed_s':3. if mixed else 1.5,'limit_s':3.})
    return {'lineage':f'family-{index}','profile':{'n_rows':100+index,'n_features':4},'observations':obs}


def test_timeout_is_lower_bound_not_exact_runtime():
    X=np.array([[1.]]);target=np.array([1.]);weights=np.array([1.]);censored=np.array([True])
    assert censored_objective(np.array([2.]),X,target,censored,weights,0)==0
    assert censored_objective(np.array([0.]),X,target,censored,weights,0)==1
    assert censored_objective(np.array([2.]),X,target,np.array([False]),weights,0)==1


def test_grouped_cost_diagnostic_is_inactive_and_ignores_test_fields():
    records=[portfolio(i) for i in range(4)]
    result=grouped_cost_diagnostic(records)
    assert result['activated'] is False and result['fold_status_counts']=={'complete':4}
    assert all(fold['timeout_count']==1 and fold['completion_model']=='uncalibrated_logistic' for fold in result['folds'])
    altered=copy.deepcopy(records)
    for row in altered:
        row['test_score']=999
        for obs in row['observations']:obs['test_score']=-999
    assert grouped_cost_diagnostic(altered)==result
    with pytest.raises(ValueError,match='one portfolio'):
        grouped_cost_diagnostic(records+[records[0]])
    invalid=copy.deepcopy(records);invalid[0]['observations'][0]['status']='failed'
    with pytest.raises(ValueError,match='Invalid training-worker'):
        grouped_cost_diagnostic(invalid)


def test_one_class_and_unknown_candidates_are_reported():
    rows=[portfolio(i,mixed=False) for i in range(3)]
    rows[0]['observations'].append({'id':'never-seen','status':'complete','elapsed_s':1.,'limit_s':3.})
    fold=grouped_cost_diagnostic(rows)['folds'][0]
    assert fold['status']=='complete' and fold['known']==2 and fold['observed']==3
    assert fold['completion_model']=='smoothed_constant_one_class'
    assert grouped_cost_diagnostic(rows[:2])['fold_status_counts']=={'insufficient_training_lineages':2}
