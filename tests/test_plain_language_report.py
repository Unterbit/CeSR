import numpy as np
import pandas as pd
from paretosignal.automl.intake import infer_task
from paretosignal.studio.job import readable_report
import pytest


def test_seizure_goal_proposes_one_label_and_warns_about_horizon():
    frame=pd.DataFrame({'measurement':np.arange(24), 'seizure_status':[0,1]*12})
    task=infer_task('I wanna predict when seizures happen, use this data',frame)
    assert task.target=='seizure_status'
    assert task.task=='classification'
    assert any('future seizure' in warning for warning in task.warnings)


def test_ambiguous_seizure_labels_are_not_silently_chosen():
    frame=pd.DataFrame({'measurement':np.arange(24),'seizure_status':[0,1]*12,'seizure_label':[1,0]*12})
    task=infer_task('predict when seizures happen',frame)
    assert task.target is None
    assert task.questions


def test_report_distinguishes_training_comparisons_from_independent_test():
    report=readable_report({'selected':{'name':'Ridge'},'metric_label':'Prediction error',
        'score':2.3,'score_kind':'selection_cv','explanation':'Selected by the configured rule.',
        'leaderboard':[{'name':'Baseline','status':'complete','score':3.0},
                       {'name':'Ridge','status':'complete','score':2.3},
                       {'name':'Slow model','status':'timeout'}], 'warnings':['Limited budget']},
        {'goal':'Predict a number','target':'outcome'})
    assert 'Baseline | complete | 3.0' in report
    assert 'Slow model | timeout | not available' in report
    assert 'not an independent test score' in report
    assert 'No external competitor results' in report


@pytest.mark.parametrize('goal,target', [
    ('can you tell me sale price based on size and age', 'sale_price'),
    ('i wanna guess the risk score using these measurements', 'risk_score'),
    ('figure out outcome from income and age', 'outcome'),
])
def test_informal_target_uses_named_outcome_before_input_phrase(goal, target):
    frame=pd.DataFrame({target:np.arange(30), 'size':np.arange(30), 'age':np.arange(30), 'income':np.arange(30)})
    assert infer_task(goal,frame).target == target


def test_ambiguous_informal_names_require_user_choice():
    frame=pd.DataFrame({'price':np.arange(30),'sale_price':np.arange(30), 'size':np.arange(30)})
    task=infer_task('tell me sale price based on size',frame)
    assert task.target is None and task.questions


def test_negated_outcome_is_not_guessed():
    frame=pd.DataFrame({'risk_score':np.arange(30),'value':np.arange(30)})
    task=infer_task('do not predict risk score',frame)
    assert task.target is None and task.questions
