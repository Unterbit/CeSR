import numpy as np
import pandas as pd
from paretosignal.advanced_benchmarks import ODE_CASES,generate_ode_case

def test_all_ode_derivative_truths():
    for name,case in ODE_CASES.items():
        data=generate_ode_case(name,n=90,seed=13)
        states=data[case['state']].to_numpy()
        expected=np.array([case['f'](0,state)[case['target']] for state in states])
        np.testing.assert_allclose(data.ground_truth_target,expected,rtol=1e-12,atol=1e-12)
        assert data.trajectory_id.nunique()==6

def test_ground_truth_changes_do_not_change_fits_or_validation():
    from paretosignal.workbench import Workbench,WorkbenchSettings
    from sklearn.linear_model import Ridge
    class Fixed(Workbench):
        def _sklearn_models(self):return [('ridge',Ridge())]
    rng=np.random.default_rng(9);X=rng.normal(size=(90,2));y=X[:,0]+2*X[:,1]
    setting=WorkbenchSettings(backend_names=('sklearn',),selection_policy='best_accuracy',profile_repeats=5)
    a=Fixed(setting).fit(X,y,ground_truth=y)
    b=Fixed(setting).fit(X,y,ground_truth=np.full(len(y),99999.))
    assert a.selected_.val_error==b.selected_.val_error
    np.testing.assert_array_equal(a.test_predictions_,b.test_predictions_)
    assert a.test_metrics_['rmse_vs_noiseless_truth'] != b.test_metrics_['rmse_vs_noiseless_truth']

def test_scaler_fits_only_training_rows():
    from paretosignal.workbench import Workbench,WorkbenchSettings
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    class Fixed(Workbench):
        def _sklearn_models(self):return [('scaled',Pipeline([('scale',StandardScaler()),('ridge',Ridge())]))]
    X=np.arange(120,dtype=float)[:,None];y=X[:,0]**2
    e=Fixed(WorkbenchSettings(backend_names=('sklearn',),split_strategy='chronological',embargo_rows=3)).fit(X,y)
    scaler=e.selected_.estimator.named_steps['model'].named_steps['scale']
    np.testing.assert_allclose(scaler.mean_,X[e.split_indices_['train']].mean(axis=0))
    assert not np.allclose(scaler.mean_,X.mean(axis=0))

def test_mlp_string_labels_and_portable_encoding(tmp_path):
    from paretosignal.engine import LabelEncodedClassifier
    from sklearn.neural_network import MLPClassifier
    from joblib import dump,load
    rng=np.random.default_rng(5);X=rng.normal(size=(120,3));y=np.where(X[:,0]>0,'ventricular','normal')
    model=LabelEncodedClassifier(MLPClassifier(hidden_layer_sizes=(8,),early_stopping=True,max_iter=10,random_state=42)).fit(X,y)
    pred=model.predict(X[:8]);assert set(pred)<=set(y)
    assert model.predict_proba(X[:8]).shape==(8,2)
    dump(model,tmp_path/'model.joblib')
    np.testing.assert_array_equal(load(tmp_path/'model.joblib').predict(X[:8]),pred)
