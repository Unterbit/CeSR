import json
import numpy as np
import pytest
from joblib import load
from sklearn.datasets import load_breast_cancer
from paretosignal.workbench import Workbench, WorkbenchSettings
from paretosignal.optimization import training_validation_indices
from paretosignal.goal_cli import parse_goal


def test_goal_interpretation_rejects_unsupported_metric():
    assert parse_goal('I need a 95% accurate classifier')['min_accuracy']==.95
    assert parse_goal('classifier with 95% sensitivity')['min_sensitivity']==.95
    with pytest.raises(ValueError): parse_goal('classifier with sensitivity')


def test_group_chronology_and_embargo():
    X=np.zeros((80,3));y=np.arange(80);g=np.repeat(np.arange(10),8)
    a,b=training_validation_indices(X,y,'regression',1,g,True)
    assert not set(g[a]) & set(g[b]) and max(a)<min(b)
    a,b=training_validation_indices(X,y,'regression',1,None,True,5)
    assert min(b)-max(a)==6


def test_exported_equation_matches_predictor(tmp_path):
    rng=np.random.default_rng(23); X=rng.normal(size=(150,2)); y=2*X[:,0]**2+X[:,1]
    e=Workbench(WorkbenchSettings(backend_names=('symbolic',),views=('raw',),selection_policy='best_accuracy',profile_repeats=3)).fit(X,y,feature_columns=['a','b'])
    e.save(tmp_path)
    assert e.test_error_<.1
    f=(tmp_path/'selected_symbolic_equation.txt').read_text().split('prediction = ')[1]
    # Controlled generated formula and variables only; this is a test, not user input.
    z0,z1=X[:,0],X[:,1]
    assert np.allclose(eval(f,{'__builtins__':{}},{'z0':z0,'z1':z1}),load(tmp_path/'selected_model.joblib').predict(X))


def test_classifier_goal_and_saved_model(tmp_path):
    d=load_breast_cancer(); X=d.data;y=d.target
    e=Workbench(WorkbenchSettings(task='classification',backend_names=('adaptive','sklearn'),views=('raw',),min_accuracy=.95,
        adaptive_trials=5,adaptive_seconds=25,adaptive_top_k=2,profile_repeats=3,selection_policy='best_accuracy')).fit(X,y,feature_columns=list(d.feature_names))
    e.save(tmp_path)
    result=json.loads((tmp_path/'summary.json').read_text())
    assert result['requirements']['min_accuracy']==.95
    assert result['test_goal_met']==(result['test_metrics']['accuracy']>=.95)
    assert 1<=len(e.adaptive_trials_)<=5  # per-search timeout is best effort
    assert all('pca_mode' in row['params'] for row in e.adaptive_trials_ if row['state']=='COMPLETE')
    assert np.array_equal(load(tmp_path/'selected_model.joblib').predict(X[e.split_indices_['test']]),e.test_predictions_)


def test_failed_goal_is_not_feasible():
    rng=np.random.default_rng(5);X=rng.normal(size=(100,3));y=rng.integers(0,2,100)
    e=Workbench(WorkbenchSettings(task='classification',backend_names=('symbolic',),views=('raw',),min_accuracy=1.,profile_repeats=3)).fit(X,y)
    assert e.selection_status=='NO_FEASIBLE_MODEL'
    assert any('validation accuracy' in v for v in e.summary()['selected_violations'])


def test_binary_equation_matches_classifier():
    rng=np.random.default_rng(4);X=rng.normal(size=(140,2));y=np.where(X[:,0]+.4*X[:,1]>0,'positive','negative')
    e=Workbench(WorkbenchSettings(task='classification',backend_names=('symbolic',),views=('raw',),selection_policy='best_accuracy',profile_repeats=3)).fit(X,y)
    text=e.selected_.equation
    formula=text.split('score = ')[1]
    z0,z1=X[:,0],X[:,1]
    scores=eval(formula,{'__builtins__':{}},{'z0':z0,'z1':z1})
    assert np.array_equal(np.where(scores>0,'positive','negative'),e.selected_.estimator.predict(X))
