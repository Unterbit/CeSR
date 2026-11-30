import numpy as np
import pandas as pd
from pathlib import Path
from paretosignal.synthetic import generate_reference
from paretosignal.workbench import Workbench,WorkbenchSettings
from paretosignal.geometry import fit_circle
from paretosignal.complexity import describe
from paretosignal.workbench_cli import main


def test_reference_datasets_include_noiseless_target(tmp_path):
    meta=generate_reference(tmp_path,n=130,seed=3)
    assert len(meta)>=7
    df=pd.read_csv(tmp_path/'quadratic.csv')
    assert {'x','target','ground_truth_target'}<=set(df.columns)
    assert np.sqrt(np.mean((df.target-df.ground_truth_target)**2))<.05
    assert meta['implicit_fixed_circle']['target'] is None


def test_quadratic_end_to_end_ground_truth_no_leakage(tmp_path):
    generate_reference(tmp_path,n=230,seed=12)
    df=pd.read_csv(tmp_path/'quadratic.csv')
    eng=Workbench(WorkbenchSettings(backend_names=('sklearn',),seed=9,
              profile_repeats=5,error_tolerance=.15)).fit(
                   df[['x']].to_numpy(),df.target.to_numpy(),
                   ground_truth=df.ground_truth_target.to_numpy(),feature_columns=['x'])
    assert eng.selected_.label=='polynomial_deg2'
    assert eng.selection_status=='FEASIBLE_MODEL_SELECTED'
    assert eng.test_metrics_['rmse_vs_noiseless_truth']<.03
    assert eng.splits['test_rows']>0
    tbl=eng.candidate_table()
    assert {'validation_error','batch_ms_per_row','single_p95_ms','inference_big_o','train_peak_rss_mb','model_kib'}<=set(tbl.columns)
    assert tbl.selected.sum()==1
    assert (tbl.feasible).sum()>=1
    files=eng.save(tmp_path/'output')
    for fname in ['candidate_comparison.csv','summary.json','complexity_analysis.json',
                  'selected_latency_scaling.csv','test_vs_ground_truth.csv']:
        assert (files/fname).exists(),fname
    assert 'O(d^2)' in eng.summary()['selected_complexity']['feature_time_big_o']


def test_unachievable_constraints_marked_not_feasible():
    rng=np.random.default_rng(2);X=rng.normal(size=(100,1));y=X[:,0]**2
    eng=Workbench(WorkbenchSettings(backend_names=('sklearn',),max_validation_error=1e-15,
                                    profile_repeats=5)).fit(X,y)
    assert eng.selection_status=='NO_FEASIBLE_MODEL'
    assert len(eng.feasible_)==0
    assert eng.summary()['selected_violations']


def test_classification_string_labels_and_feature_processing(tmp_path):
    rng=np.random.default_rng(4)
    X=rng.normal(size=(120,20));y=np.where(X[:,0]>0,'active','rest')
    eng=Workbench(WorkbenchSettings(task='classification',backend_names=('sklearn',),
        views=('raw','stats','fft'),seed=13,profile_repeats=5)).fit(X,y)
    assert eng.summary()['test_metrics']['balanced_accuracy']>.65
    assert all(np.isfinite(eng.candidate_table().validation_error))
    assert eng.summary()['metric'].startswith('1 - balanced')


def test_group_splits_and_circle_geometry(tmp_path):
    generate_reference(tmp_path,n=200,seed=5)
    circle=pd.read_csv(tmp_path/'implicit_fixed_circle.csv')
    ans=fit_circle(circle.x,circle.y)
    assert abs(ans['radius']-1.5)<.04
    assert ans['radial_rmse']<.07
    df=pd.read_csv(tmp_path/'synthetic_emg.csv')
    feature_cols=[x for x in df.columns if x.startswith('s_')]
    eng=Workbench(WorkbenchSettings(task='classification',backend_names=('sklearn',),
          views=('stats','fft'),seed=7,profile_repeats=5)).fit(df[feature_cols].values,df.target.values,groups=df.subject_id.values)
    ids=eng.split_indices_
    assert set(df.subject_id.values[ids['train']]).isdisjoint(set(df.subject_id.values[ids['test']]))


def test_headless_cli_generation_and_benchmark(tmp_path):
    b=tmp_path/'dat'
    assert main(['generate','--out',str(b),'--n','125'])==0
    output=tmp_path/'run'
    assert main(['run','--data',str(b/'quadratic.csv'),'--features','x','--truth','ground_truth_target',
                 '--out',str(output),'--backends','sklearn','--seed','7'])==0
    assert (output/'seed_7'/'summary.json').exists()
    assert (output/'run_summary.csv').exists()


def test_chronological_split_with_purge_gap():
    x=np.arange(180,dtype=float); X=x[:,None]
    y=.5*x**2
    e=Workbench(WorkbenchSettings(backend_names=('sklearn',),split_strategy='chronological',
      embargo_rows=3,profile_repeats=5)).fit(X,y)
    ix=e.split_indices_
    assert max(ix['train'])+3<min(ix['validation'])
    assert max(ix['validation'])+3<min(ix['test'])
    assert np.all(np.diff(ix['train'])==1)
    assert e.splits['split_strategy']=='chronological'


def test_stress_windowed_signals(tmp_path):
    from paretosignal.stress import stress_selected,fft_lowpass,dominant_frequency_band
    generate_reference(tmp_path,n=150,seed=5)
    df=pd.read_csv(tmp_path/'synthetic_emg.csv')
    cols=[x for x in df.columns if x.startswith('s_')]
    e=Workbench(WorkbenchSettings(task='classification',backend_names=('sklearn',),
      views=('fft',),profile_repeats=5)).fit(df[cols].values,df.target.values)
    results,band=stress_selected(e,sampling_hz=128)
    assert len(results)==10
    assert band['nyquist_hz']==64
    assert results.error.notna().all()
    assert fft_lowpass(e.X_test_,.5).shape==e.X_test_.shape


def test_integrations_via_documented_api_mocks(tmp_path,monkeypatch):
    """Exercises FLAML+PySR adapters using API-compatible fakes; NOT vendor integration tests."""
    import sys,types,sympy as sp
    from sklearn.linear_model import Ridge
    from sklearn.base import BaseEstimator, RegressorMixin
    from paretosignal.workbench import Workbench,WorkbenchSettings
    class FakeAutoML(RegressorMixin,BaseEstimator):
        def fit(self,X_train,y_train,**kwargs):
            self.est=Ridge().fit(X_train,y_train)
            self.est_=self.est  # sklearn fitted-state marker for API fake
            self.best_estimator='ridge_fake'
            self.model=types.SimpleNamespace(estimator=self.est)
            return self
        def predict(self,X):return self.est.predict(X)
    class FakePySR:
        def __init__(self,**kwargs):self.kwargs=kwargs
        def fit(self,X,y):
            self.equations_=pd.DataFrame({'equation':['x0**2 + x1**2','x0 + x1'],
                         'complexity':[5,3]})
            return self
        def sympy(self,index=None):
            x0,x1=sp.symbols('x0 x1')
            return x0**2+x1**2 if index==0 else x0+x1
    monkeypatch.setitem(sys.modules,'flaml',types.SimpleNamespace(AutoML=FakeAutoML))
    monkeypatch.setitem(sys.modules,'pysr',types.SimpleNamespace(PySRRegressor=FakePySR))
    rng=np.random.default_rng(9);x=rng.normal(size=(200,2))
    y=x[:,0]**2+x[:,1]**2+rng.normal(0,.01,len(x))
    e=Workbench(WorkbenchSettings(backend_names=('flaml','pysr'),
           profile_repeats=5,pysr_iterations=3,pysr_timeout_seconds=15)).fit(x,y)
    assert e.errors==[]
    assert any(c.backend=='flaml' for c in e.candidates)
    assert any(c.backend=='pysr' for c in e.candidates)
    assert e.selected_.backend=='pysr'
    out=e.save(tmp_path/'testvendor')
    assert (out/'selected_symbolic_equation.c').exists()
    assert (out/'selected_model.joblib').exists()
