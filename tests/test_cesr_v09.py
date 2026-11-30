import numpy as np
import pandas as pd
import pytest
from joblib import load
from paretosignal.features import FeatureView
from paretosignal.rankings import candidate_rankings
from paretosignal.workbench import Workbench,WorkbenchSettings


def test_medians_are_learned_from_training_only():
    view=FeatureView('raw',impute_missing=True).fit([[1.,10.],[3.,20.],[np.nan,30.]])
    assert np.array_equal(view.transform([[np.nan,1000.]]),[[2.,1000.]])
    with pytest.raises(ValueError,match='entirely missing'):FeatureView('raw',impute_missing=True).fit([[np.nan,1.],[np.nan,2.]])
    with pytest.raises(ValueError,match='only for tabular'):FeatureView('fft',impute_missing=True).fit([[1.,2.]])


def test_imputation_roundtrip_and_folds(tmp_path):
    rng=np.random.default_rng(10);X=rng.normal(size=(140,3));y=(X[:,0]+X[:,1]>.1).astype(int)
    X[rng.choice(len(X),30,replace=False),1]=np.nan
    s=WorkbenchSettings(task='classification',backend_names=('adaptive','sklearn'),views=('auto',),input_kind='tabular',
        impute_missing=True,adaptive_trials=3,adaptive_seconds=25,profile_repeats=3,inner_folds=3)
    e=Workbench(s).fit(X,y,feature_columns=['x','y','z']);e.save(tmp_path)
    assert e.summary()['missing_values']['method']=='training-fold median'
    assert np.array_equal(load(tmp_path/'selected_model.joblib').predict(e.X_test_),e.test_predictions_)
    assert (tmp_path/'separate_candidate_rankings.csv').exists()
    with pytest.raises(ValueError,match='tabular raw'):Workbench(WorkbenchSettings(impute_missing=True,input_kind='signal_window')).fit(X,y)


def test_rankings_metric_direction_ties_missing_and_feasibility():
    df=pd.DataFrame([
      dict(id=1,label='model',backend='a',view='raw',validation_error=3.,batch_ms_per_row=1.,model_kib=20.,feasible=True,selected=False),
      dict(id=2,label='model',backend='b',view='raw',validation_error=1.,batch_ms_per_row=1.,model_kib=np.nan,feasible=False,selected=True),
      dict(id=3,label='other',backend='c',view='fft',validation_error=2.,batch_ms_per_row=np.nan,model_kib=5.,feasible=True,selected=False)])
    rankings=candidate_rankings(df)
    assert rankings[rankings.criterion=='validation_error'].candidate_id.tolist()==[2,3,1]
    assert rankings[rankings.criterion=='batch_ms_per_row'].candidate_id.tolist()==[1,2]
    assert rankings[rankings.criterion=='model_kib'].candidate_id.tolist()==[3,1]
    assert bool(rankings.iloc[0].feasible)==False
    assert not any('test' in str(c) for c in rankings.columns)


def test_symbolic_inner_median_fit_precedes_final_training_fit(monkeypatch):
    from paretosignal.optimization import training_validation_indices
    rng=np.random.default_rng(33);X=rng.normal(size=(150,2));y=X[:,0]**2+.3*X[:,1]
    X[::7,0]=np.nan
    s=WorkbenchSettings(backend_names=('symbolic',),views=('raw',),input_kind='tabular',impute_missing=True,profile_repeats=3)
    observed=[];orig=FeatureView.fit
    def track(self,data,y=None):
        observed.append(len(data));return orig(self,data,y)
    monkeypatch.setattr(FeatureView,'fit',track)
    e=Workbench(s).fit(X,y)
    tr=e.split_indices_['train'];a,_=training_validation_indices(X[tr],y[tr],'regression',s.seed)
    assert observed[0]==len(a) and observed[1]==len(tr)
    assert len(e.candidates)>0


def test_imputation_not_applied_to_signal_windows():
    X=np.arange(400,dtype=float).reshape(20,20);X[0,0]=np.nan;y=np.arange(20,dtype=float)
    e=Workbench(WorkbenchSettings(input_kind='signal_window',impute_missing=True,backend_names=('sklearn',)))
    with pytest.raises(ValueError,match='tabular raw'):e.fit(X,y)


def test_missing_target_and_group_are_rejected():
    X=np.ones((50,2));y=np.arange(50,dtype=float);y[2]=np.nan
    with pytest.raises(ValueError,match='Target'):
        Workbench(WorkbenchSettings(backend_names=('sklearn',))).fit(X,y)
    y[2]=0;g=np.arange(50,dtype=float);g[3]=np.nan
    with pytest.raises(ValueError,match='Group identifiers'):
        Workbench(WorkbenchSettings(backend_names=('sklearn',))).fit(X,y,groups=g)


def test_infinite_classification_labels_are_rejected():
    X=np.ones((30,2));y=np.arange(30,dtype=float)%2;y[0]=np.inf
    with pytest.raises(ValueError,match='labels cannot be infinite'):
        Workbench(WorkbenchSettings(task='classification',backend_names=('sklearn',))).fit(X,y)
