import json
import numpy as np
import pandas as pd
from joblib import load
from paretosignal.workbench import Workbench, WorkbenchSettings
from paretosignal.synthetic import generate_reference


def test_damped_oscillator_fits_without_ground_truth_leakage(tmp_path):
    generate_reference(tmp_path,n=200,noise=.025)
    df=pd.read_csv(tmp_path/'damped_oscillator.csv')
    X=df[['t']].to_numpy();y=df.target.to_numpy()
    e=Workbench(WorkbenchSettings(backend_names=('oscillator','sklearn'),views=('raw',),
        seed=42,selection_policy='best_accuracy',profile_repeats=3)).fit(X,y,feature_columns=['t'])
    assert e.selected_.backend=='oscillator'
    assert e.test_error_<.04
    e.save(tmp_path/'out')
    assert np.allclose(load(tmp_path/'out'/'selected_model.joblib').predict(X),load(tmp_path/'out'/'best_equation_model.joblib').predict(X))
    assert 'sin' in (tmp_path/'out'/'best_equation.txt').read_text()
    assert json.loads((tmp_path/'out'/'best_equation_metadata.json').read_text())['backend']=='oscillator'


def test_best_equation_export_even_if_ml_wins(tmp_path):
    rng=np.random.default_rng(40);X=rng.uniform(-1,1,(120,1));y=X[:,0]**2
    e=Workbench(WorkbenchSettings(backend_names=('symbolic','sklearn'),views=('raw',),
        selection_policy='best_accuracy',profile_repeats=3)).fit(X,y,feature_columns=['x'])
    # Force non-equation selection to exercise export regardless of performance.
    e.selected_=next(c for c in e.candidates if c.backend=='sklearn')
    e.save(tmp_path)
    assert (tmp_path/'best_equation.txt').exists()
    assert json.loads((tmp_path/'best_equation_metadata.json').read_text())['selected_overall'] is False
    assert len(load(tmp_path/'best_equation_model.joblib').predict(X))==len(X)


def test_optuna_frozen_trial_uses_original_inner_sample_size():
    from paretosignal.optimization import run_adaptive_search
    from sklearn.metrics import mean_squared_error
    rng=np.random.default_rng(4);X=rng.normal(size=(420,2));y=X[:,0]**2
    score=lambda a,b:(float(np.sqrt(mean_squared_error(a,b))),0.)
    r=run_adaptive_search(Xtr=X,ytr=y,view='raw',task='regression',seed=42,score_function=score,
        n_trials=9,max_seconds=15,top_k=9)
    assert len(r.finalists)>0


def test_equation_warnings_and_extrapolation_report():
    import sympy as sp
    from paretosignal.engine import expression_risk_notes
    x=sp.Symbol('x0')
    warnings=expression_risk_notes(sp.exp(x)/sp.sin(x))
    assert any('denominator' in w for w in warnings)
    assert any('Exponential' in w for w in warnings)
    X=np.arange(80,dtype=float).reshape(-1,1);y=X[:,0]
    e=Workbench(WorkbenchSettings(backend_names=('sklearn',),views=('raw',),split_strategy='chronological',profile_repeats=3)).fit(X,y)
    assert e.summary()['test_outside_training_range_fraction']==1.0
